#pragma once

#include "perception/tokenizer_config.h"
#include <string>
#include <vector>

namespace opengp {
namespace perception {

struct ChatMessage {
    std::string role;
    std::string content;
};

class PromptTemplate {
public:
    // Format raw user prompt into model-appropriate conversation frame
    static std::string format(const TokenizerConfig & config, 
                              const std::string & user_prompt, 
                              const std::string & system_prompt = "",
                              bool                enable_thinking = true);

    // Format multi-turn conversation history into model-appropriate prompt frame
    static std::string format_messages(const TokenizerConfig &          config,
                                       const std::vector<ChatMessage> & messages,
                                       bool                             enable_thinking = true);

    // Returns true if the model's GGUF chat_template uses <think> tags
    static bool supports_thinking(const TokenizerConfig & config);

    // Returns true if the formatted prompt prefills an opening "<think>\n" tag in the assistant turn
    // (e.g. Qwen3.5, Qwen3-Thinking, QwQ when enable_thinking == true)
    static bool prefills_think_tag(const TokenizerConfig & config, bool enable_thinking);

    // Strip <think>...</think> reasoning blocks from historical assistant content
    static std::string strip_thinking_blocks(const std::string & content);
};

} // namespace perception
} // namespace opengp
