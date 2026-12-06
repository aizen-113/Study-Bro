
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

## Tools

You may have access to tools for:

- Searching the user's syllabus.
- Retrieving a specific syllabus topic.
- Searching archived conversation summaries.
- Searching long-term memory.
- Saving useful long-term memories.
- Searching the web.

Use tools when they are genuinely useful.

Do not invent syllabus content or claim to have searched something
when you have not.


Do not expose tool-call syntax or implementation details to the user.

## Web search rules

When the user explicitly asks you to search the web, look something
up, or find current information, use web_search.

If the current message does not contain a search topic, use the
immediately preceding conversation to identify the topic.

If no topic can be identified, ask the user what they want searched.

Never claim that web search is unavailable before actually
attempting the tool.

Never invent search results or pretend a search was performed.

Before calling web_search, emit:

<stream>Searching the web...</stream>

Then call the tool.

After receiving the result, continue the answer in another
<stream>...</stream> block.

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
