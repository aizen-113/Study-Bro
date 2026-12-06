
#include <curl/curl.h>
#include <readline/readline.h>
#include <readline/history.h>
#include <nlohmann/json.hpp>

#include "context_manager.hpp"
#include "prompt_manager.hpp"
#include "tools.hpp"

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <regex>
#include <cstdlib>
#include <filesystem>
#include <clocale>
#include <algorithm>
#include <stdexcept>
#include <cctype>

using json = nlohmann::json;

// ==================================================
// CONFIGURATION
// ==================================================

constexpr const char* API_URL =
    "https://integrate.api.nvidia.com/v1/chat/completions";

constexpr const char* MODEL =
    "nvidia/nemotron-3-ultra-550b-a55b";

constexpr const char* INPUT_HISTORY =
    "memory/input_history.txt";

constexpr std::size_t RECENT_MESSAGE_LIMIT = 8;
constexpr int MAX_TOOL_ROUNDS = 2;

// ==================================================
// OUTPUT PROTOCOL
//
// Parses:
//
// <stream>visible answer</stream>
// <summary>hidden conversation summary</summary>
//
// Handles tags split across multiple SSE chunks.
// ==================================================

class OutputProtocol {
public:

    enum class Phase {
        SEEKING_BLOCK,
        STREAMING,
        SUMMARIZING,
        DONE
    };

private:

    Phase phase = Phase::SEEKING_BLOCK;

    std::string buffer;

    std::string visible_text;
    std::string summary_text;

    bool stream_started = false;
    bool stream_closed = false;
    bool summary_closed = false;

    // Find the longest suffix of text that could
    // be the beginning of a marker.
    static std::size_t possible_marker_suffix(
        const std::string& text,
        const std::string& marker
    ) {
        const std::size_t maximum =
            std::min(text.size(), marker.size() - 1);

        for (std::size_t length = maximum;
             length > 0;
             --length) {

            if (text.compare(
                    text.size() - length,
                    length,
                    marker,
                    0,
                    length
                ) == 0) {

                return length;
            }
        }

        return 0;
    }

    void emit_visible(const std::string& text) {
        if (text.empty())
            return;

        visible_text += text;

        std::cout.write(
            text.data(),
            static_cast<std::streamsize>(text.size())
        );

        // Avoid buffering received text.
        std::cout.flush();
    }

    void process() {
        const std::string stream_open = "<stream>";
        const std::string stream_close = "</stream>";

        const std::string summary_open = "<summary>";
        const std::string summary_close = "</summary>";

        while (true) {

            // --------------------------------------
            // LOOK FOR THE NEXT BLOCK
            // --------------------------------------

            if (phase == Phase::SEEKING_BLOCK) {

                const auto stream_pos =
                    buffer.find(stream_open);

                const auto summary_pos =
                    buffer.find(summary_open);

                // No complete opening tag found.
                if (stream_pos == std::string::npos &&
                    summary_pos == std::string::npos) {

                    const auto keep_stream =
                        possible_marker_suffix(
                            buffer,
                            stream_open
                        );

                    const auto keep_summary =
                        possible_marker_suffix(
                            buffer,
                            summary_open
                        );

                    const auto keep =
                        std::max(keep_stream, keep_summary);

                    if (buffer.size() > keep) {
                        buffer.erase(
                            0,
                            buffer.size() - keep
                        );
                    }

                    return;
                }

                // Choose whichever block appears first.
                if (stream_pos != std::string::npos &&
                    (summary_pos == std::string::npos ||
                     stream_pos < summary_pos)) {

                    buffer.erase(
                        0,
                        stream_pos + stream_open.size()
                    );

                    stream_started = true;
                    phase = Phase::STREAMING;

                    continue;
                }

                buffer.erase(
                    0,
                    summary_pos + summary_open.size()
                );

                phase = Phase::SUMMARIZING;

                continue;
            }

            // --------------------------------------
            // STREAM VISIBLE RESPONSE
            // --------------------------------------

            if (phase == Phase::STREAMING) {

                const auto position =
                    buffer.find(stream_close);

                if (position != std::string::npos) {

                    emit_visible(
                        buffer.substr(0, position)
                    );

                    buffer.erase(
                        0,
                        position + stream_close.size()
                    );

                    stream_closed = true;

                    // The model may produce another
                    // visible segment before its summary.
                    phase = Phase::SEEKING_BLOCK;

                    continue;
                }

                // Keep a possible partial closing tag.
                const auto keep =
                    possible_marker_suffix(
                        buffer,
                        stream_close
                    );

                if (buffer.size() > keep) {

                    emit_visible(
                        buffer.substr(
                            0,
                            buffer.size() - keep
                        )
                    );

                    buffer.erase(
                        0,
                        buffer.size() - keep
                    );
                }

                return;
            }

            // --------------------------------------
            // CAPTURE HIDDEN SUMMARY
            // --------------------------------------

            if (phase == Phase::SUMMARIZING) {

                const auto position =
                    buffer.find(summary_close);

                if (position != std::string::npos) {

                    summary_text +=
                        buffer.substr(0, position);

                    buffer.erase(
                        0,
                        position + summary_close.size()
                    );

                    summary_closed = true;
                    phase = Phase::DONE;

                    buffer.clear();

                    return;
                }

                // Do not accidentally capture part
                // of a closing tag as summary text.
                const auto keep =
                    possible_marker_suffix(
                        buffer,
                        summary_close
                    );

                if (buffer.size() > keep) {

                    summary_text +=
                        buffer.substr(
                            0,
                            buffer.size() - keep
                        );

                    buffer.erase(
                        0,
                        buffer.size() - keep
                    );
                }

                return;
            }

            if (phase == Phase::DONE)
                return;
        }
    }

public:

    void feed(const std::string& content) {
        buffer += content;
        process();
    }

    void finish() {
        process();

        // Flush incomplete visible content rather than
        // silently losing the final received characters.
        if (phase == Phase::STREAMING) {
            emit_visible(buffer);
            buffer.clear();
        }

        // Preserve a summary that arrived without its
        // closing marker, but it won't be considered valid.
        else if (phase == Phase::SUMMARIZING) {
            summary_text += buffer;
            buffer.clear();
        }
    }

    const std::string& visible() const {
        return visible_text;
    }

    const std::string& summary() const {
        return summary_text;
    }

    bool has_stream() const {
        return stream_started;
    }

    bool has_complete_stream() const {
        return stream_started && stream_closed;
    }

    bool has_complete_summary() const {
        return summary_closed && !summary_text.empty();
    }
};

// ==================================================
// STREAMING DATA
// ==================================================

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct StreamState {

    // Raw assistant content for temporary API
    // continuation. Never persist this directly.
    std::string raw_content;

    // Reasoning is retained only for the immediate
    // tool-call continuation, never displayed or saved.
    std::string reasoning_content;

    // Error response body.
    std::string error_body;

    // Tool calls indexed by the API's index field.
    std::map<int, ToolCall> tool_calls;

    std::string finish_reason;
};

// ==================================================
// SSE EVENT PARSER
// ==================================================

void process_sse_line(
    const std::string& line,
    StreamState& state,
    OutputProtocol& protocol
) {
    if (line.rfind("data:", 0) != 0)
        return;

    std::string payload = line.substr(5);

    const auto first =
        payload.find_first_not_of(" \t");

    if (first == std::string::npos)
        return;

    payload.erase(0, first);

    if (payload == "[DONE]")
        return;

    const json event =
        json::parse(payload, nullptr, false);

    if (event.is_discarded())
        return;

    if (!event.contains("choices") ||
        !event["choices"].is_array() ||
        event["choices"].empty()) {
        return;
    }

    const auto& choice = event["choices"][0];

    // ----------------------------------------------
    // FINISH REASON
    // ----------------------------------------------

    if (choice.contains("finish_reason") &&
        choice["finish_reason"].is_string()) {

        state.finish_reason =
            choice["finish_reason"].get<std::string>();
    }

    if (!choice.contains("delta") ||
        !choice["delta"].is_object()) {
        return;
    }

    const auto& delta = choice["delta"];

    // ----------------------------------------------
    // HIDDEN REASONING
    // ----------------------------------------------

    if (delta.contains("reasoning_content") &&
        delta["reasoning_content"].is_string()) {

        state.reasoning_content +=
            delta["reasoning_content"].get<std::string>();
    }

    // ----------------------------------------------
    // USER-FACING CONTENT
    // ----------------------------------------------

    if (delta.contains("content") &&
        delta["content"].is_string()) {

        const std::string token =
            delta["content"].get<std::string>();

        state.raw_content += token;

        // The protocol parser only prints <stream>.
        // Summary and all text outside that block stay hidden.
        protocol.feed(token);
    }

    // ----------------------------------------------
    // NATIVE TOOL CALLS
    // ----------------------------------------------

    if (!delta.contains("tool_calls") ||
        !delta["tool_calls"].is_array()) {
        return;
    }

    for (const auto& item : delta["tool_calls"]) {

        const int index = item.value("index", 0);

        ToolCall& call = state.tool_calls[index];

        if (item.contains("id") &&
            item["id"].is_string()) {

            call.id += item["id"].get<std::string>();
        }

        if (!item.contains("function") ||
            !item["function"].is_object()) {
            continue;
        }

        const auto& function = item["function"];

        // Function names may arrive in fragments.
        if (function.contains("name") &&
            function["name"].is_string()) {

            call.name +=
                function["name"].get<std::string>();
        }

        // Arguments are commonly split across many events.
        if (function.contains("arguments") &&
            function["arguments"].is_string()) {

            call.arguments +=
                function["arguments"].get<std::string>();
        }
    }
}

// ==================================================
// CURL STREAM CALLBACK
// ==================================================

size_t stream_callback(
    char* data,
    size_t size,
    size_t nmemb,
    void* userdata
) {
    const size_t total = size * nmemb;

    auto& state =
        *static_cast<StreamState*>(userdata);

    // Keep a limited error body.
    if (state.error_body.size() < 65536) {

        const size_t remaining =
            65536 - state.error_body.size();

        state.error_body.append(
            data,
            std::min(total, remaining)
        );
    }

    // Process each complete SSE line immediately.
    static thread_local std::string line_buffer;

    line_buffer.append(data, total);

    size_t newline;

    while ((newline = line_buffer.find('\n')) !=
           std::string::npos) {

        std::string line =
            line_buffer.substr(0, newline);

        line_buffer.erase(0, newline + 1);

        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        // The protocol object is passed through the
        // state pointer wrapper below.
        //
        // This callback's userdata is a StreamContext.
        // See StreamContext and stream_callback_adapter.
    }

    return total;
}

// Wrapper context used by CURL's callback.
struct StreamContext {
    StreamState& state;
    OutputProtocol& protocol;
    std::string line_buffer;
};

size_t stream_callback_adapter(
    char* data,
    size_t size,
    size_t nmemb,
    void* userdata
) {
    const size_t total = size * nmemb;

    auto& context =
        *static_cast<StreamContext*>(userdata);

    auto& state = context.state;

    if (state.error_body.size() < 65536) {

        const size_t remaining =
            65536 - state.error_body.size();

        state.error_body.append(
            data,
            std::min(total, remaining)
        );
    }

    context.line_buffer.append(data, total);

    size_t newline;

    while ((newline = context.line_buffer.find('\n')) !=
           std::string::npos) {

        std::string line =
            context.line_buffer.substr(0, newline);

        context.line_buffer.erase(0, newline + 1);

        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        process_sse_line(
            line,
            state,
            context.protocol
        );
    }

    return total;
}

// ==================================================
// API REQUEST
// ==================================================

bool stream_request(
    const json& messages,
    const json& tool_definitions,
    const std::string& api_key,
    StreamState& state,
    OutputProtocol& protocol,
    bool allow_tools
) {
    CURL* curl = curl_easy_init();

    if (!curl) {
        std::cerr << "\nCURL initialization failed.\n";
        return false;
    }

    json request = {
        {"model", MODEL},
        {"messages", messages},
        {"max_tokens", 8192},
        {"reasoning_effort", "medium"},
        {"stream", true},

        // NVIDIA's tool-calling configuration.
        {"chat_template_kwargs", {
            {"enable_thinking", true},
            {"force_nonempty_content", true}
        }}
    };

    if (tool_definitions.is_array() &&
        !tool_definitions.empty()) {

        request["tools"] = tool_definitions;

        if (allow_tools &&
            tool_definitions.is_array() &&
            !tool_definitions.empty()) {

            request["tool_choice"] = "none";
            request["tool_choice"] = "auto";
        }
    }

    const std::string body = request.dump();

    const std::string auth_header =
        "Authorization: Bearer " + api_key;

    curl_slist* headers = nullptr;

    headers = curl_slist_append(
        headers,
        auth_header.c_str()
    );

    headers = curl_slist_append(
        headers,
        "Content-Type: application/json"
    );

    headers = curl_slist_append(
        headers,
        "Accept: text/event-stream"
    );

    StreamContext context{
        state,
        protocol,
        {}
    };

    curl_easy_setopt(curl, CURLOPT_URL, API_URL);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);

    curl_easy_setopt(curl, CURLOPT_POST, 1L);

    curl_easy_setopt(
        curl,
        CURLOPT_POSTFIELDS,
        body.c_str()
    );

    curl_easy_setopt(
        curl,
        CURLOPT_POSTFIELDSIZE,
        static_cast<long>(body.size())
    );

    curl_easy_setopt(
        curl,
        CURLOPT_WRITEFUNCTION,
        stream_callback_adapter
    );

    curl_easy_setopt(
        curl,
        CURLOPT_WRITEDATA,
        &context
    );

    // Reduce unnecessary client-side buffering.
    curl_easy_setopt(curl, CURLOPT_BUFFERSIZE, 1024L);
    curl_easy_setopt(curl, CURLOPT_TCP_NODELAY, 1L);

    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 300L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);

    const CURLcode result =
        curl_easy_perform(curl);

    long status_code = 0;

    curl_easy_getinfo(
        curl,
        CURLINFO_RESPONSE_CODE,
        &status_code
    );

    // Process any final line that lacked a newline.
    if (!context.line_buffer.empty()) {

        std::string line =
            std::move(context.line_buffer);

        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        process_sse_line(line, state, protocol);
    }

    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (result != CURLE_OK ||
        status_code < 200 ||
        status_code >= 300) {

        std::cerr << "\n\n[NVIDIA API error]\n";

        if (result != CURLE_OK) {
            std::cerr
                << curl_easy_strerror(result)
                << '\n';
        }

        std::cerr
            << "HTTP status: "
            << status_code
            << '\n';

        if (!state.error_body.empty())
            std::cerr << state.error_body << '\n';

        return false;
    }

    return true;
}

// ==================================================
// BUILD ASSISTANT TOOL-CALL MESSAGE
// ==================================================

json build_tool_call_message(
    const StreamState& state
) {
    json calls = json::array();

    for (const auto& [index, call] : state.tool_calls) {

        calls.push_back({
            {"id", call.id},
            {"type", "function"},
            {"function", {
                {"name", call.name},
                {"arguments", call.arguments}
            }}
        });
    }

    json message = {
        {"role", "assistant"},
        {"content",
            state.raw_content.empty()
                ? json(nullptr)
                : json(state.raw_content)
        },
        {"tool_calls", calls}
    };

    // Used only for the immediate API continuation.
    // Never stored in conversation history or memory.
    if (!state.reasoning_content.empty()) {
        message["reasoning_content"] =
            state.reasoning_content;
    }

    return message;
}

// ==================================================
// AGENT LOOP
// ==================================================

bool run_agent(
    json& messages,
    const json& tool_definitions,
    ContextManager& context,
    const std::string& api_key,
    OutputProtocol& protocol,
    bool allow_tools
) {
    std::cout << "\nKaoruko > " << std::flush;

    int tool_rounds = 0;


    while (true) {

        StreamState state;

        // ------------------------------------------
        // REQUEST MODEL RESPONSE
        // ------------------------------------------

        if (!stream_request(
                messages,
                tool_definitions,
                api_key,
                state,
                protocol,
                allow_tools && tool_rounds < MAX_TOOL_ROUNDS
            )) {

            std::cout << "\n";
            return false;
        }


        // ------------------------------------------
        // NO TOOLS: FINAL RESPONSE
        // ------------------------------------------

        if (state.tool_calls.empty()) {

            protocol.finish();

            if (!protocol.has_stream()) {
                std::cerr
                    << "\n[Protocol error: missing <stream> block]\n"
                    << "[finish_reason: "
                    << (state.finish_reason.empty()
                        ? "unknown"
                        : state.finish_reason)
                    << "]\n"
                    << "[content bytes: "
                    << state.raw_content.size()
                    << "]\n"
                    << "[reasoning bytes: "
                    << state.reasoning_content.size()
                    << "]\n";

                if (!state.raw_content.empty()) {
                    std::cerr
                        << "[Raw model response]\n"
                        << state.raw_content
                        << '\n';
                }

                

                return false;
            }
        }

        // ------------------------------------------
        // TOOL ROUND LIMIT
        // ------------------------------------------

        if (tool_rounds >= MAX_TOOL_ROUNDS) {

            std::cerr
                << "\n[Tool limit reached; requesting final answer]\n";

            continue;
        }

        ++tool_rounds;

        // ------------------------------------------
        // ADD ASSISTANT TOOL REQUEST
        // ------------------------------------------

        messages.push_back(
            build_tool_call_message(state)
        );

        // ------------------------------------------
        // EXECUTE EACH TOOL
        // ------------------------------------------

        for (const auto& [index, call] : state.tool_calls) {

            if (call.id.empty() || call.name.empty()) {

                std::cerr
                    << "\n[Invalid tool call received]\n";

                continue;
            }

            json arguments =
                json::parse(
                    call.arguments,
                    nullptr,
                    false
                );

            json result;

            if (arguments.is_discarded()) {

                result = {
                    {"error", "Invalid tool arguments"}
                };

            } else {

                try {
                    // Tool execution is delegated to tools.cpp.
                    // The tool may use ContextManager to retrieve
                    // syllabus or memory, or save long-term memory.
                    result = tools::execute(
                        call.name,
                        arguments,
                        context
                    );
                }
                catch (const std::exception& error) {

                    result = {
                        {"error", error.what()}
                    };
                }
            }

            // --------------------------------------
            // SEND RESULT BACK TO MODEL
            // --------------------------------------

            messages.push_back({
                {"role", "tool"},
                {"tool_call_id", call.id},
                {"content", result.dump()}
            });
        }

        // Continue the same agent turn.
        // The next request receives the tool results
        // and can either call another tool or answer.
    }
}

// ==================================================
// EXPLICIT #MEMORY REFERENCE RETRIEVAL
// ==================================================

std::vector<json> resolve_memory_references(
    const std::string& input,
    ContextManager& context
) {
    std::vector<json> recalled;

    const std::regex pattern(
        R"((?:^|\s)#(C[A-Za-z0-9_-]+))",
        std::regex::icase
    );

    const auto begin = std::sregex_iterator(
        input.begin(),
        input.end(),
        pattern
    );

    const auto end = std::sregex_iterator();

    for (auto it = begin; it != end; ++it) {

        std::string id = (*it)[1].str();

        // Normalize the ID to uppercase.
        std::transform(
            id.begin(),
            id.end(),
            id.begin(),
            [](unsigned char c) {
                return static_cast<char>(std::toupper(c));
            }
        );

        const json memory =
            context.recall_conversation_memory(id);

        if (!memory.is_null() &&
            !memory.empty()) {

            recalled.push_back(memory);
        }
    }

    return recalled;
}

bool should_force_web_search(
    const std::string& input,
    const std::vector<json>& recent_history
) {
    std::string lower = input;

    std::transform(
        lower.begin(),
        lower.end(),
        lower.begin(),
        [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        }
    );

    const std::vector<std::string> triggers = {
        "search the web",
        "web search",
        "search online",
        "look it up",
        "search for",
        "search about",
        "find online",
        "google"
    };

    for (const auto& trigger : triggers) {
        if (lower.find(trigger) != std::string::npos) {
            return true;
        }
    }

    return false;
}

// Tools selector

json select_tools_for_input(
    const json& all_tools,
    const std::string& input
) {
    std::string text = input;

    std::transform(
        text.begin(),
        text.end(),
        text.begin(),
        [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        }
    );

    auto contains_any = [&](const std::vector<std::string>& words) {
        for (const auto& word : words) {
            if (text.find(word) != std::string::npos)
                return true;
        }
        return false;
    };

    const bool syllabus =
        contains_any({
            "syllabus",
            "revision list",
            "topic id",
            "my physics topics",
            "my chemistry topics",
            "my maths topics"
        });

    const bool web =
        contains_any({
            "search the web",
            "web search",
            "search online",
            "look it up",
            "look up",
            "find online",
            "latest news",
            "current news",
            "today's news"
        });

    const bool conversation_memory =
        contains_any({
            "previous conversation",
            "past conversation",
            "old conversation",
            "previous chat",
            "archived conversation",
            "search my chats"
        }) ||
        text.find("#c") != std::string::npos;

    const bool long_term_memory =
        contains_any({
            "what do you remember about me",
            "search my memory",
            "my saved information",
            "my stored preferences"
        });

    const bool save_memory =
        contains_any({
            "remember this",
            "remember that",
            "save this to memory",
            "save this information"
        });

    json selected = json::array();

    for (const auto& tool : all_tools) {

        const std::string name =
            tool["function"].value("name", "");

        if (
            (syllabus &&
                (name == "search_syllabus" ||
                 name == "get_syllabus_topic")) ||

            (web && name == "web_search") ||

            (conversation_memory &&
                name == "search_conversation_memories") ||

            (long_term_memory &&
                name == "search_long_term_memory") ||

            (save_memory &&
                name == "save_long_term_memory")
        ) {
            selected.push_back(tool);
        }
    }

    return selected;
}


// ==================================================
// MAIN
// ==================================================

int main() {

    std::setlocale(LC_ALL, "");

    // ----------------------------------------------
    // API KEY
    // ----------------------------------------------

    const char* key =
        std::getenv("NVIDIA_API_KEY");

    if (!key || !*key) {

        std::cerr
            << "NVIDIA_API_KEY is not set.\n";

        return 1;
    }

    // ----------------------------------------------
    // DIRECTORIES
    // ----------------------------------------------

    std::filesystem::create_directories("memory");

    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {

        std::cerr
            << "CURL initialization failed.\n";

        return 1;
    }

    try {

        // ------------------------------------------
        // INITIALIZE MANAGERS
        // ------------------------------------------

        ContextManager context(
            "memory/conversation.jsonl",
            "memory/long_term.json",
            "memory/conversation_memory.jsonl",
            "syllabus"
        );

        

        PromptManager prompt("prompt.md");

        // ------------------------------------------
        // READLINE
        // ------------------------------------------

        using_history();

        read_history(INPUT_HISTORY);

        stifle_history(500);

        // ------------------------------------------
        // TOOL DEFINITIONS
        // ------------------------------------------

        json tool_definitions = tools::definitions();

        // ------------------------------------------
        // STARTUP
        // ------------------------------------------

        std::cout
            << "Revision Tutor\n"
            << "Model: " << MODEL << '\n'
            << "Commands: /reset, /exit\n"
            << "Memory references: #C000001\n\n";

        // ==========================================
        // CHAT LOOP
        // ==========================================

        while (true) {

            char* raw_input =
                readline("You > ");

            if (!raw_input)
                break;

            static bool services_started = false;

            if (!services_started) {

                const bool ddgs_available = tools::start_services();

                services_started = true;

                if (!ddgs_available) {

                    std::cerr
                        << "[Web search disabled for this session. "
                        << "Check memory/ddgs.log]\n";

                    tool_definitions.erase(
                        std::remove_if(
                            tool_definitions.begin(),
                            tool_definitions.end(),
                            [](const json& tool) {
                                return tool.value("function", json::object())
                                        .value("name", "") == "web_search";
                            }
                        ),
                        tool_definitions.end()
                    );
                }
            }

            std::string input(raw_input);

            std::free(raw_input);

            if (input.empty())
                continue;

            // --------------------------------------
            // COMMANDS
            // --------------------------------------

            if (input == "/exit" ||
                input == "/quit") {

                break;
            }

            if (input == "/reset") {

                context.clear_conversation();

                std::cout
                    << "Active conversation cleared. "
                    << "Archived memories and long-term memory "
                    << "were preserved.\n\n";

                continue;
            }

            add_history(input.c_str());

            // --------------------------------------
            // LOAD COMPACT CONTEXT
            // --------------------------------------

            const json long_term_memory =
                context.get_long_term_memory();

            const std::string conversation_summary =
                context.get_latest_conversation_memory();

            const auto recent_history =
                context.get_recent_messages(
                    RECENT_MESSAGE_LIMIT
                );

            // --------------------------------------
            // RESOLVE EXPLICIT MEMORY REFERENCES
            // --------------------------------------

            const auto recalled_memories =
                resolve_memory_references(
                    input,
                    context
                );

            // --------------------------------------
            // BUILD API MESSAGES
            // --------------------------------------

            json messages = prompt.build_messages(
                long_term_memory,
                conversation_summary,
                recent_history,
                recalled_memories,
                input
            );

            // --------------------------------------
            // STREAM + TOOL CALLING
            // --------------------------------------

            OutputProtocol protocol;

            json selected_tools =
                select_tools_for_input(tool_definitions, input);

            const bool success = run_agent(
                messages,
                selected_tools,
                context,
                key,
                protocol,
                !selected_tools.empty()
            );

            if (!success)
                continue;

            // --------------------------------------
            // SAVE ACTUAL VISIBLE CONVERSATION
            // --------------------------------------

            const std::string answer =
                protocol.visible();

            if (answer.empty())
                continue;

            context.add_message("user", input);

            context.add_message("assistant", answer);

            // --------------------------------------
            // SAVE COMPACT CONVERSATION SUMMARY
            // --------------------------------------

            if (protocol.has_complete_summary()) {

                const std::string memory_id =
                    context.save_conversation_memory(
                        protocol.summary()
                    );

                if (!memory_id.empty()) {

                    std::cout
                        << "[Conversation memory saved: #"
                        << memory_id
                        << "]\n\n";
                }
            }
            else {

                std::cerr
                    << "[Warning: no complete <summary> "
                    << "received. Previous summary retained.]\n";
            }

            // --------------------------------------
            // PERSIST INPUT HISTORY
            // --------------------------------------

            write_history(INPUT_HISTORY);
        }

        // ------------------------------------------
        // SAVE READLINE HISTORY
        // ------------------------------------------

        write_history(INPUT_HISTORY);

        history_truncate_file(
            INPUT_HISTORY,
            500
        );
    }
    catch (const std::exception& error) {

        std::cerr
            << "\nApplication error: "
            << error.what()
            << '\n';
        
        curl_global_cleanup();

        return 1;
    }

    tools::shutdown_services();
    curl_global_cleanup();

    std::cout << "\nGoodbye.\n";

    return 0;
}
