
#include "context_manager.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

// Current UTC timestamp in ISO 8601 format.
std::string current_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t time = std::chrono::system_clock::to_time_t(now);

    std::tm tm{};

#ifdef _WIN32
    gmtime_s(&tm, &time);
#else
    gmtime_r(&time, &tm);
#endif

    std::ostringstream output;
    output << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
    return output.str();
}

// Creates the parent directory if necessary.
void ensure_parent_directory(const std::string& path) {
    const fs::path parent = fs::path(path).parent_path();

    if (!parent.empty()) {
        fs::create_directories(parent);
    }
}

// Writes a file to a temporary path before replacing the original.
void write_atomically(
    const std::string& path,
    const std::string& contents
) {
    ensure_parent_directory(path);

    const std::string temporary_path = path + ".tmp";

    {
        std::ofstream file(temporary_path, std::ios::trunc);

        if (!file) {
            throw std::runtime_error(
                "Could not open temporary file: " + temporary_path
            );
        }

        file << contents;

        if (!file) {
            throw std::runtime_error(
                "Could not write temporary file: " + temporary_path
            );
        }
    }

    std::error_code error;
    fs::rename(temporary_path, path, error);

    if (error) {
        fs::remove(temporary_path);
        throw std::runtime_error(
            "Could not replace file: " + path + " (" + error.message() + ")"
        );
    }
}

// Converts a vector of JSON objects into JSONL.
std::string to_jsonl(const std::vector<json>& entries) {
    std::ostringstream output;

    for (const auto& entry : entries) {
        output << entry.dump() << '\n';
    }

    return output.str();
}

// Checks whether a JSON value is a primitive.
bool is_primitive(const json& value) {
    return value.is_string()
        || value.is_number()
        || value.is_boolean()
        || value.is_null();
}

} // namespace


ContextManager::ContextManager(
    const std::string& conversation_path,
    const std::string& long_term_path,
    const std::string& conversation_memory_path,
    const std::string& syllabus_directory
)
    : conversation_path(conversation_path),
      long_term_path(long_term_path),
      conversation_memory_path(conversation_memory_path),
      syllabus_directory(syllabus_directory) {

    ensure_parent_directory(conversation_path);
    ensure_parent_directory(long_term_path);
    ensure_parent_directory(conversation_memory_path);
    fs::create_directories(syllabus_directory);

    load_conversation();
    load_long_term_memory();
    load_conversation_memories();
}


// --------------------------------------------------
// Loading
// --------------------------------------------------

void ContextManager::load_conversation() {
    conversation_history.clear();

    std::ifstream file(conversation_path);

    if (!file) {
        return;
    }

    std::string line;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        try {
            json entry = json::parse(line);

            if (entry.is_object()
                && entry.contains("role")
                && entry.contains("content")) {
                conversation_history.push_back(std::move(entry));
            }
        }
        catch (const json::exception&) {
            std::cerr << "[Context] Skipping invalid conversation entry.\n";
        }
    }
}


void ContextManager::load_long_term_memory() {
    long_term_memory = {
        {"memories", json::array()}
    };

    std::ifstream file(long_term_path);

    if (!file) {
        return;
    }

    try {
        json loaded;
        file >> loaded;

        if (loaded.is_object()
            && loaded.contains("memories")
            && loaded["memories"].is_array()) {
            long_term_memory = std::move(loaded);
        }
        else {
            std::cerr
                << "[Context] Unrecognized long-term memory format. "
                << "Starting with an empty memory store.\n";
        }
    }
    catch (const json::exception&) {
        std::cerr
            << "[Context] Could not parse long-term memory. "
            << "Starting with an empty memory store.\n";
    }
}


void ContextManager::load_conversation_memories() {
    conversation_memories.clear();

    std::ifstream file(conversation_memory_path);

    if (!file) {
        return;
    }

    std::string line;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        try {
            json entry = json::parse(line);

            if (entry.is_object()
                && entry.contains("id")
                && entry.contains("summary")) {
                conversation_memories.push_back(std::move(entry));
            }
        }
        catch (const json::exception&) {
            std::cerr
                << "[Context] Skipping invalid conversation-memory entry.\n";
        }
    }
}


// --------------------------------------------------
// Saving
// --------------------------------------------------

void ContextManager::save_conversation() const {
    write_atomically(
        conversation_path,
        to_jsonl(conversation_history)
    );
}


void ContextManager::save_long_term_memory_file() const {
    write_atomically(
        long_term_path,
        long_term_memory.dump(2) + '\n'
    );
}


void ContextManager::save_conversation_memories_file() const {
    write_atomically(
        conversation_memory_path,
        to_jsonl(conversation_memories)
    );
}


// --------------------------------------------------
// Active conversation
// --------------------------------------------------

std::vector<json> ContextManager::get_recent_messages(
    std::size_t limit
) const {
    if (limit == 0 || conversation_history.empty()) {
        return {};
    }

    const std::size_t count = std::min(
        limit,
        conversation_history.size()
    );

    const auto start = conversation_history.end() - count;

    return {
        start,
        conversation_history.end()
    };
}


void ContextManager::add_message(
    const std::string& role,
    const std::string& content
) {
    conversation_history.push_back({
        {"role", role},
        {"content", content}
    });

    save_conversation();
}


void ContextManager::clear_conversation() {
    conversation_history.clear();
    save_conversation();
}


// --------------------------------------------------
// Long-term memory
// --------------------------------------------------

json ContextManager::get_long_term_memory() const {
    return long_term_memory;
}


json ContextManager::search_long_term_memory(
    const std::string& query
) const {
    const std::string needle = normalize(query);

    json matches = json::array();

    if (needle.empty()) {
        return {
            {"matches", matches},
            {"count", 0}
        };
    }

    if (!long_term_memory.contains("memories")
        || !long_term_memory["memories"].is_array()) {
        return {
            {"matches", matches},
            {"count", 0}
        };
    }

    for (const auto& memory : long_term_memory["memories"]) {
        const std::string searchable = normalize(memory.dump());

        if (searchable.find(needle) != std::string::npos) {
            matches.push_back(memory);
        }
    }

    return {
        {"matches", matches},
        {"count", matches.size()}
    };
}


json ContextManager::save_long_term_memory(
    const std::string& category,
    const std::string& key,
    const std::string& value
) {
    static const std::vector<std::string> allowed_categories = {
        "learning_preference",
        "academic_goal",
        "weak_topic",
        "revision_progress",
        "stable_fact"
    };

    if (std::find(
        allowed_categories.begin(),
        allowed_categories.end(),
        category
    ) == allowed_categories.end()) {
        return {
            {"success", false},
            {"error", "Invalid memory category."}
        };
    }

    if (key.empty() || value.empty()) {
        return {
            {"success", false},
            {"error", "Memory key and value cannot be empty."}
        };
    }

    // Update an existing memory with the same category and key.
    for (auto& memory : long_term_memory["memories"]) {
        if (memory.value("category", "") == category
            && memory.value("key", "") == key) {

            memory["value"] = value;
            memory["updated_at"] = current_timestamp();

            save_long_term_memory_file();

            return {
                {"success", true},
                {"action", "updated"},
                {"category", category},
                {"key", key}
            };
        }
    }

    // Otherwise create a new memory.
    long_term_memory["memories"].push_back({
        {"category", category},
        {"key", key},
        {"value", value},
        {"updated_at", current_timestamp()}
    });

    save_long_term_memory_file();

    return {
        {"success", true},
        {"action", "created"},
        {"category", category},
        {"key", key}
    };
}


// --------------------------------------------------
// Conversation summaries
// --------------------------------------------------

std::string ContextManager::get_latest_conversation_memory() const {
    if (conversation_memories.empty()) {
        return "";
    }

    return conversation_memories.back().value("summary", "");
}


std::string ContextManager::generate_conversation_id() const {
    unsigned long long highest_id = 0;

    for (const auto& memory : conversation_memories) {
        const std::string id = memory.value("id", "");

        if (id.size() < 2 || id[0] != 'C') {
            continue;
        }

        try {
            const unsigned long long number =
                std::stoull(id.substr(1));

            highest_id = std::max(highest_id, number);
        }
        catch (const std::exception&) {
            continue;
        }
    }

    std::ostringstream output;
    output << 'C'
           << std::setfill('0')
           << std::setw(6)
           << highest_id + 1;

    return output.str();
}


std::string ContextManager::save_conversation_memory(
    const std::string& summary
) {
    if (summary.empty()) {
        return "";
    }

    const std::string id = generate_conversation_id();

    conversation_memories.push_back({
        {"id", id},
        {"summary", summary},
        {"created_at", current_timestamp()}
    });

    save_conversation_memories_file();

    return id;
}


json ContextManager::recall_conversation_memory(
    const std::string& id
) const {
    for (const auto& memory : conversation_memories) {
        if (memory.value("id", "") == id) {
            return memory;
        }
    }

    return nullptr;
}


json ContextManager::search_conversation_memories(
    const std::string& query
) const {
    const std::string needle = normalize(query);

    json matches = json::array();

    if (needle.empty()) {
        return {
            {"matches", matches},
            {"count", 0}
        };
    }

    for (const auto& memory : conversation_memories) {
        const std::string searchable = normalize(memory.dump());

        if (searchable.find(needle) != std::string::npos) {
            matches.push_back(memory);
        }
    }

    return {
        {"matches", matches},
        {"count", matches.size()}
    };
}


// --------------------------------------------------
// Syllabus
// --------------------------------------------------

std::string ContextManager::get_syllabus_path(
    const std::string& subject
) const {
    if (subject != "Physics"
        && subject != "Chemistry"
        && subject != "Maths") {
        throw std::invalid_argument("Invalid syllabus subject.");
    }

    return (fs::path(syllabus_directory) / (subject + ".json")).string();
}


json ContextManager::search_syllabus(
    const std::string& subject,
    const std::string& query
) const {
    const std::string needle = normalize(query);

    if (needle.empty()) {
        return {
            {"error", "Search query cannot be empty."}
        };
    }

    json syllabus;

    try {
        std::ifstream file(get_syllabus_path(subject));

        if (!file) {
            return {
                {"error", "Could not open syllabus file."},
                {"subject", subject}
            };
        }

        file >> syllabus;
    }
    catch (const std::exception& error) {
        return {
            {"error", error.what()},
            {"subject", subject}
        };
    }

    json matches = json::array();

    // Search direct fields on each object, then recurse into nested data.
    std::function<void(const json&, const std::string&)> visit;

    visit = [&](const json& node, const std::string& path) {
        if (matches.size() >= 20) {
            return;
        }

        if (node.is_object()) {
            bool direct_match = false;

            for (auto it = node.begin(); it != node.end(); ++it) {
                if (normalize(it.key()).find(needle)
                    != std::string::npos) {
                    direct_match = true;
                    break;
                }

                if (is_primitive(it.value())) {
                    std::string value;

                    if (it.value().is_string()) {
                        value = it.value().get<std::string>();
                    }
                    else {
                        value = it.value().dump();
                    }

                    if (normalize(value).find(needle)
                        != std::string::npos) {
                        direct_match = true;
                        break;
                    }
                }
            }

            if (direct_match) {
                matches.push_back({
                    {"path", path},
                    {"data", node}
                });
            }

            for (auto it = node.begin(); it != node.end(); ++it) {
                if (it.value().is_object() || it.value().is_array()) {
                    const std::string child_path =
                        path.empty()
                            ? it.key()
                            : path + "." + it.key();

                    visit(it.value(), child_path);
                }
            }
        }
        else if (node.is_array()) {
            for (std::size_t i = 0; i < node.size(); ++i) {
                visit(
                    node[i],
                    path + "[" + std::to_string(i) + "]"
                );

                if (matches.size() >= 20) {
                    break;
                }
            }
        }
        else if (is_primitive(node)) {
            std::string value = node.is_string()
                ? node.get<std::string>()
                : node.dump();

            if (normalize(value).find(needle) != std::string::npos) {
                matches.push_back({
                    {"path", path},
                    {"data", node}
                });
            }
        }
    };

    visit(syllabus, "");

    return {
        {"subject", subject},
        {"query", query},
        {"matches", matches},
        {"count", matches.size()}
    };
}


json ContextManager::get_syllabus_topic(
    const std::string& subject,
    const std::string& topic_id
) const {
    if (topic_id.empty()) {
        return {
            {"error", "Topic ID cannot be empty."}
        };
    }

    json syllabus;

    try {
        std::ifstream file(get_syllabus_path(subject));

        if (!file) {
            return {
                {"error", "Could not open syllabus file."},
                {"subject", subject}
            };
        }

        file >> syllabus;
    }
    catch (const std::exception& error) {
        return {
            {"error", error.what()},
            {"subject", subject}
        };
    }

    json found_topic;
    std::string found_path;
    bool found = false;

    const std::string target = normalize(topic_id);

    std::function<void(const json&, const std::string&)> visit;

    visit = [&](const json& node, const std::string& path) {
        if (found) {
            return;
        }

        if (node.is_object()) {
            // First check whether this object has a matching ID field.
            for (const auto& field : {
                "id",
                "topic_id",
                "topicId"
            }) {
                if (node.contains(field) && node[field].is_primitive()) {
                    std::string value = node[field].is_string()
                        ? node[field].get<std::string>()
                        : node[field].dump();

                    if (normalize(value) == target) {
                        found_topic = node;
                        found_path = path;
                        found = true;
                        return;
                    }
                }
            }

            // Also support JSON structured as { "ID": { ... } }.
            for (auto it = node.begin(); it != node.end(); ++it) {
                if (normalize(it.key()) == target) {
                    found_topic = it.value();
                    found_path = path.empty()
                        ? it.key()
                        : path + "." + it.key();
                    found = true;
                    return;
                }
            }

            // Continue into nested objects and arrays.
            for (auto it = node.begin(); it != node.end(); ++it) {
                if (it.value().is_object() || it.value().is_array()) {
                    const std::string child_path =
                        path.empty()
                            ? it.key()
                            : path + "." + it.key();

                    visit(it.value(), child_path);

                    if (found) {
                        return;
                    }
                }
            }
        }
        else if (node.is_array()) {
            for (std::size_t i = 0; i < node.size(); ++i) {
                visit(
                    node[i],
                    path + "[" + std::to_string(i) + "]"
                );

                if (found) {
                    return;
                }
            }
        }
    };

    visit(syllabus, "");

    if (!found) {
        return {
            {"error", "Topic not found."},
            {"subject", subject},
            {"topic_id", topic_id}
        };
    }

    return {
        {"subject", subject},
        {"topic_id", topic_id},
        {"path", found_path},
        {"topic", found_topic}
    };
}


// --------------------------------------------------
// Utilities
// --------------------------------------------------

std::string ContextManager::normalize(
    const std::string& text
) {
    std::string result;
    result.reserve(text.size());

    for (unsigned char character : text) {
        result.push_back(
            static_cast<char>(std::tolower(character))
        );
    }

    return result;
}
