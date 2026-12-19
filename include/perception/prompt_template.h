#pragma once

#include "perception/tokenizer_config.h"
#include <string>
#include <vector>

namespace opengp {
namespace perception {

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string tool_call_id;
    std::string name;
    std::vector<ToolCallSpec> tool_calls;
};

class PromptTemplate {
public:
    // Format raw user prompt into model-appropriate conversation frame
    static std::string format(const TokenizerConfig & config, 
                              const std::string & user_prompt, 
                              const std::string & system_prompt = "");

    // Format multi-turn conversation history into model-appropriate prompt frame
    static std::string format_messages(const TokenizerConfig &          config,
                                       const std::vector<ChatMessage> & messages);

    // Format multi-turn conversation history + OpenAI tool definitions
    static std::string format_messages(const TokenizerConfig &          config,
                                       const std::vector<ChatMessage> & messages,
                                       const std::vector<std::string> & tools_json,
                                       bool                             enable_thinking = true);
};

} // namespace perception
} // namespace opengp
