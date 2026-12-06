
#pragma once

#include <nlohmann/json.hpp>
#include <string>

class ContextManager;

namespace tools {

    // Definitions sent to the NVIDIA API.
    nlohmann::json definitions();

    // Start the local DDGS server once.
    bool start_services();

    // Stop the DDGS process if this application started it.
    void shutdown_services();

    // Execute a requested model tool.
    nlohmann::json execute(
        const std::string& name,
        const nlohmann::json& arguments,
        ContextManager& context
    );

}
