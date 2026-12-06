
#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

class PromptManager {
public:
    explicit PromptManager(const std::string& personality_path);

    std::vector<nlohmann::json> build_messages(
        const nlohmann::json& long_term_memory,
        const std::string& conversation_summary,
        const std::vector<nlohmann::json>& recent_history,
        const nlohmann::json& recalled_memories,
        const std::string& current_prompt
    ) const;

private:
    std::string personality_prompt;

    void load_personality(const std::string& path);
    std::string build_system_prompt(
        const nlohmann::json& long_term_memory,
        const std::string& conversation_summary,
        const nlohmann::json& recalled_memories
    ) const;
};
