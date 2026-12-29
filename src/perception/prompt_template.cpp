#include "perception/prompt_template.h"

namespace opengp {
namespace perception {

namespace {

bool is_closed_empty_think(const std::string & tmpl, size_t after_open) {
    // Matches immediate closing tags in raw or Jinja-escaped form:
    //   </think>, \n</think>, \n\n</think>, \\n</think>, \\n\\n</think>
    size_t p = after_open;
    while (p < tmpl.size()) {
        if (tmpl[p] == '\n' || tmpl[p] == '\r') {
            p += 1;
        } else if (p + 1 < tmpl.size() && tmpl[p] == '\\' && (tmpl[p + 1] == 'n' || tmpl[p + 1] == 'r')) {
            p += 2;
        } else {
            break;
        }
    }
    return tmpl.compare(p, 8, "</think>") == 0;
}

bool is_chatml_template(const TokenizerConfig & config) {
    return config.pre_tokenizer == "qwen2" || config.pre_tokenizer == "qwen35" ||
           config.chat_template.find("<|im_start|>") != std::string::npos;
}

} // namespace

bool PromptTemplate::supports_thinking(const TokenizerConfig & config) {
    return config.chat_template.find("<think>") != std::string::npos;
}

bool PromptTemplate::prefills_think_tag(const TokenizerConfig & config, bool enable_thinking) {
    if (!enable_thinking || !supports_thinking(config)) {
        return false;
    }

    // Inspect only the add_generation_prompt block so historical-turn '<think>\n' formatting
    // (present in Qwen3's message loop) is not confused with a generation-prompt prefill.
    const std::string & tmpl = config.chat_template;
    size_t search_start = tmpl.rfind("add_generation_prompt");
    if (search_start == std::string::npos) {
        search_start = 0;
    }

    size_t pos = tmpl.find("<think>", search_start);
    while (pos != std::string::npos) {
        if (!is_closed_empty_think(tmpl, pos + 7)) {
            return true;
        }
        pos = tmpl.find("<think>", pos + 7);
    }
    return false;
}

std::string PromptTemplate::strip_thinking_blocks(const std::string & content) {
    const size_t close_pos = content.rfind("</think>");
    if (close_pos == std::string::npos) {
        return content;
    }
    // Strip everything through the last </think> (handles both "<think>...</think>..."
    // and prefilled-think outputs that only contain "...reasoning...</think>..."),
    // plus any immediately following newlines per Qwen3/3.5 chat_template.
    size_t after = close_pos + 8;
    while (after < content.size() && (content[after] == '\n' || content[after] == '\r')) {
        ++after;
    }
    return content.substr(after);
}

std::string PromptTemplate::format(const TokenizerConfig & config,
                                   const std::string & user_prompt,
                                   const std::string & system_prompt,
                                   bool                enable_thinking) {
    std::vector<ChatMessage> messages;
    if (!system_prompt.empty()) {
        messages.push_back({ "system", system_prompt });
    }
    messages.push_back({ "user", user_prompt });
    return format_messages(config, messages, enable_thinking);
}

std::string PromptTemplate::format_messages(const TokenizerConfig &          config,
                                            const std::vector<ChatMessage> & messages,
                                            bool                             enable_thinking) {
    // 1. Qwen / ChatML format
    if (is_chatml_template(config)) {
        const bool has_think = supports_thinking(config);

        // Locate the last user message so historical assistant turns before it have
        // their <think>...</think> blocks stripped (matching Qwen3/3.5 Jinja templates).
        size_t last_user_idx = std::string::npos;
        for (size_t i = messages.size(); i > 0; --i) {
            if (messages[i - 1].role == "user") {
                last_user_idx = i - 1;
                break;
            }
        }

        std::string out;
        for (size_t i = 0; i < messages.size(); ++i) {
            const auto & msg = messages[i];
            std::string body = msg.content;
            if (has_think && msg.role == "assistant" &&
                last_user_idx != std::string::npos && i < last_user_idx) {
                body = strip_thinking_blocks(body);
            }
            out += "<|im_start|>" + msg.role + "\n" + body + "<|im_end|>\n";
        }

        out += "<|im_start|>assistant\n";
        if (has_think) {
            if (!enable_thinking) {
                out += "<think>\n\n</think>\n\n";
            } else if (prefills_think_tag(config, true)) {
                out += "<think>\n";
            }
        }
        return out;
    }

    // 2. LLaMA-3 Header format
    if (config.pre_tokenizer == "llama3" || config.pre_tokenizer == "llama-bpe" ||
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
