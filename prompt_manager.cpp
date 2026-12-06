
#include "prompt_manager.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

using json = nlohmann::json;


PromptManager::PromptManager(
    const std::string& personality_path
) {
    load_personality(personality_path);
}


// --------------------------------------------------
// Personality
// --------------------------------------------------

void PromptManager::load_personality(
    const std::string& path
) {
    std::ifstream file(path);

    if (!file) {
        throw std::runtime_error(
            "Could not open personality prompt: " + path
        );
    }

    std::ostringstream contents;
    contents << file.rdbuf();

    personality_prompt = contents.str();

    if (personality_prompt.empty()) {
        throw std::runtime_error(
            "Personality prompt is empty: " + path
        );
    }
}


// --------------------------------------------------
// System prompt
// --------------------------------------------------

std::string PromptManager::build_system_prompt(
    const json& long_term_memory,
    const std::string& conversation_summary,
    const json& recalled_memories
) const {
    std::ostringstream prompt;

    // Personality instructions.
    prompt << personality_prompt << "\n\n";

    // Operational instructions.
    prompt << R"(
# Operational instructions

You are running inside a personal revision tutor application.

## Response protocol

All user-facing text must be inside <stream>...</stream>.

When a response is complete, provide a compact conversation summary
inside <summary>...</summary>.

Example:

<stream>
Your explanation goes here.
</stream>
<summary>
The user revised Newton's laws and understood inertia.
</summary>

The stream is displayed to the user as it arrives.
The summary is stored silently by the application.

Never put internal reasoning, hidden thoughts, or private analysis
inside either block.

## Tool usage policy

Tools are optional capabilities, not mandatory steps.

**Default behaviour: answer directly.**

Never call a tool for:
- Greetings, acknowledgements, casual conversation or jokes.
- Simple questions answerable from existing context or general knowledge.
- Explaining concepts you already understand.
- Questions about your own capabilities.
- Information already present in the current conversation.

### Syllabus tools
- Use `search_syllabus` when the student needs exact information from their revision syllabus.
- Use `get_syllabus_topic` when the exact topic ID is known or has just been retrieved.
- Do not search the syllabus for ordinary conceptual explanations unless syllabus-specific information is needed.

### Memory tools
- Use conversation-memory search only when older archived discussions are actually needed.
- Use long-term-memory search only when relevant information is missing from the supplied memory context.
- Never search memory just to answer a greeting or ordinary message.
- Save memories only when genuinely useful for future conversations.

### Web search
- Use `web_search` when the student explicitly requests an online search or when current external information is essential.
- A question about whether you can search the web is not itself a search request.
- If the student asks to search but gives no topic, infer it from the immediately preceding discussion when clear.
- If no topic can be inferred, ask what they want searched.
- Never search just because a topic is mentioned.
- Before searching, emit `<stream>Searching the web...</stream>`.
- Wait for the tool result before presenting search findings.

### Tool-call discipline
- A tool call must have a clear purpose related to the student's latest request.
- Never call the same tool repeatedly with identical arguments.
- If a tool returns an error, do not retry it indefinitely. Explain the problem.
- After receiving sufficient tool results, answer the student immediately.
- Do not call additional tools merely to verify an already sufficient result.
- Multiple tools may be used in one turn only when the task genuinely requires multiple steps.
- Never invent tool results.
- Never expose tool-call syntax or implementation details to the student.

## Memory

Use the supplied conversation context and memories when relevant.

Do not assume that every old conversation is part of the current one.

If the user explicitly references an archived conversation ID,
retrieve it using the appropriate tool.

Save long-term memories only when information is genuinely useful
for future conversations. Do not save temporary details or every
message.

## Tutoring

Explain concepts clearly and accurately.

Adapt explanations to the user's current understanding.

Prefer conceptual understanding over memorization.

Do not pretend the user understands something merely because
they say they do. Correct mistakes and explain why.

When syllabus information is available, use it to keep revision
aligned with the user's actual topics.
)";

    // Latest conversation summary.
    if (!conversation_summary.empty()) {
        prompt << "\n\n# Recent conversation summary\n";
        prompt << conversation_summary;
    }

    // Long-term memory.
    if (long_term_memory.is_object()
        && long_term_memory.contains("memories")
        && long_term_memory["memories"].is_array()
        && !long_term_memory["memories"].empty()) {

        prompt << "\n\n# Long-term memory\n";
        prompt << long_term_memory.dump(2);
    }

    // Explicitly recalled archived conversations.
    if (!recalled_memories.is_null()
        && !recalled_memories.empty()) {

        prompt << "\n\n# Retrieved conversation memories\n";
        prompt << recalled_memories.dump(2);
    }

    return prompt.str();
}


// --------------------------------------------------
// Message construction
// --------------------------------------------------

std::vector<json> PromptManager::build_messages(
    const json& long_term_memory,
    const std::string& conversation_summary,
    const std::vector<json>& recent_history,
    const json& recalled_memories,
    const std::string& current_prompt
) const {
    std::vector<json> messages;

    // System message.
    messages.push_back({
        {"role", "system"},
        {
            "content",
            build_system_prompt(
                long_term_memory,
                conversation_summary,
                recalled_memories
            )
        }
    });

    // Recent conversation messages.
    for (const auto& message : recent_history) {
        if (!message.is_object()
            || !message.contains("role")
            || !message.contains("content")) {
            continue;
        }

        messages.push_back(message);
    }

    // Current user message.
    messages.push_back({
        {"role", "user"},
        {"content", current_prompt}
    });

    return messages;
}
