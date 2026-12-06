
#pragma once

#include <nlohmann/json.hpp>

#include <string>
#include <vector>
#include <cstddef>

class ContextManager {

public:

    // ==============================================
    // CONSTRUCTOR
    // ==============================================

    ContextManager(
        const std::string& conversation_path,
        const std::string& long_term_path,
        const std::string& conversation_memory_path,
        const std::string& syllabus_directory
    );


    // ==============================================
    // CONVERSATION HISTORY
    // ==============================================

    // Get the latest messages from the active conversation.
    std::vector<nlohmann::json> get_recent_messages(
        std::size_t limit
    ) const;

    // Add a user or assistant message to active history.
    void add_message(
        const std::string& role,
        const std::string& content
    );

    // Clear active conversation history.
    // Archived conversation memories remain untouched.
    void clear_conversation();


    // ==============================================
    // LONG-TERM MEMORY
    // ==============================================

    // Retrieve all long-term memory.
    nlohmann::json get_long_term_memory() const;

    // Search long-term memory using a query.
    nlohmann::json search_long_term_memory(
        const std::string& query
    ) const;

    // Save or update a long-term memory entry.
    nlohmann::json save_long_term_memory(
        const std::string& category,
        const std::string& key,
        const std::string& value
    );


    // ==============================================
    // ARCHIVED CONVERSATION MEMORY
    // ==============================================

    // Get the latest compact conversation summary.
    std::string get_latest_conversation_memory() const;

    // Save a new compact summary and return its ID.
    // Example ID: C000001
    std::string save_conversation_memory(
        const std::string& summary
    );

    // Retrieve an archived conversation by ID.
    nlohmann::json recall_conversation_memory(
        const std::string& id
    ) const;

    // Search archived conversation summaries.
    nlohmann::json search_conversation_memories(
        const std::string& query
    ) const;


    // ==============================================
    // SYLLABUS
    // ==============================================

    // Search a subject's syllabus JSON.
    nlohmann::json search_syllabus(
        const std::string& subject,
        const std::string& query
    ) const;

    // Retrieve a specific topic using its ID.
    nlohmann::json get_syllabus_topic(
        const std::string& subject,
        const std::string& topic_id
    ) const;


private:

    // ==============================================
    // FILE PATHS
    // ==============================================

    std::string conversation_path;
    std::string long_term_path;
    std::string conversation_memory_path;
    std::string syllabus_directory;


    // ==============================================
    // LOADED DATA
    // ==============================================

    std::vector<nlohmann::json> conversation_history;

    nlohmann::json long_term_memory;

    std::vector<nlohmann::json> conversation_memories;


    // ==============================================
    // INTERNAL HELPERS
    // ==============================================

    void load_conversation();

    void load_long_term_memory();

    void load_conversation_memories();

    void save_conversation() const;

    void save_long_term_memory_file() const;

    void save_conversation_memories_file() const;

    std::string generate_conversation_id() const;

    std::string get_syllabus_path(
        const std::string& subject
    ) const;

    static std::string normalize(
        const std::string& text
    );

};
