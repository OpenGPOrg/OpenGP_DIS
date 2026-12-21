#include "perception/prompt_template.h"

namespace opengp {
namespace perception {

std::string PromptTemplate::format(const TokenizerConfig & config,
                                   const std::string & user_prompt,
                                   const std::string & system_prompt) {
    std::vector<ChatMessage> messages;
    if (!system_prompt.empty()) {
        messages.push_back({ "system", system_prompt });
    }
    messages.push_back({ "user", user_prompt });
    return format_messages(config, messages);
}

std::string PromptTemplate::format_messages(const TokenizerConfig &          config,
                                            const std::vector<ChatMessage> & messages,
                                            bool                             enable_thinking) {
    // 1. Qwen / ChatML format
    if (config.pre_tokenizer == "qwen2" || config.pre_tokenizer == "qwen35" ||
        config.chat_template.find("<|im_start|>") != std::string::npos) {
        std::string out;
        for (const auto & msg : messages) {
            out += "<|im_start|>" + msg.role + "\n" + msg.content + "<|im_end|>\n";
        }
        out += enable_thinking ? "<|im_start|>assistant\n"
                               : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        return out;
    }

    // 2. LLaMA-3 Header format
    if (config.pre_tokenizer == "llama3" ||
        config.chat_template.find("<|start_header_id|>") != std::string::npos) {
        std::string out = "<|begin_of_text|>";
        for (const auto & msg : messages) {
            out += "<|start_header_id|>" + msg.role + "<|end_header_id|>\n\n" + msg.content + "<|eot_id|>";
        }
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return out;
    }

    // 3. Gemma 4 Turn format (<|turn>role\n...<turn|>\n<|turn>model\n)
    if (config.general_architecture == "gemma4" || config.model_architecture == "gemma4" ||
        config.chat_template.find("<|turn>") != std::string::npos) {
        std::string out;
        for (const auto & msg : messages) {
            const std::string role = (msg.role == "assistant") ? "model" : msg.role;
            out += "<|turn>" + role + "\n" + msg.content + "<turn|>\n";
        }
        out += "<|turn>model\n";
        return out;
    }

    // 4. Gemma 2/3 Turn format (<start_of_turn>role\n...<end_of_turn>\n<start_of_turn>model\n)
    if (config.chat_template.find("<start_of_turn>") != std::string::npos) {
        std::string out;
        std::string pending_sys;
        for (const auto & msg : messages) {
            if (msg.role == "system") {
                pending_sys += msg.content;
                continue;
            }
            const std::string role = (msg.role == "assistant") ? "model" : msg.role;
            out += "<start_of_turn>" + role + "\n";
            if (!pending_sys.empty() && role != "model") {
                out += pending_sys + "\n\n";
                pending_sys.clear();
            }
            out += msg.content + "<end_of_turn>\n";
        }
        out += "<start_of_turn>model\n";
        return out;
    }

    // 5. Raw / Fallback completion mode (e.g. Stories-15M or base foundation models)
    std::string out;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (i > 0) out += "\n";
        out += messages[i].content;
    }
    return out;
}

} // namespace perception
} // namespace opengp
