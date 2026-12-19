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

namespace {

std::string build_tools_system_block(const std::vector<std::string> & tools_json) {
    if (tools_json.empty()) return "";
    std::string out =
        "\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n";
    for (const auto & tj : tools_json) {
        out += tj + "\n";
    }
    out +=
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        "</tool_call>";
    return out;
}

std::string format_tool_calls_block(const std::vector<ToolCallSpec> & calls) {
    std::string out;
    for (const auto & tc : calls) {
        if (!out.empty()) out += "\n";
        out += "<tool_call>\n{\"name\": \"" + tc.name + "\", \"arguments\": " +
               (tc.arguments_json.empty() ? "{}" : tc.arguments_json) +
               "}\n</tool_call>";
    }
    return out;
}

} // namespace

std::string PromptTemplate::format_messages(const TokenizerConfig &          config,
                                            const std::vector<ChatMessage> & messages) {
    return format_messages(config, messages, {});
}

std::string PromptTemplate::format_messages(const TokenizerConfig &          config,
                                            const std::vector<ChatMessage> & messages,
                                            const std::vector<std::string> & tools_json,
                                            bool                             enable_thinking) {
    const std::string tools_block = build_tools_system_block(tools_json);

    // 1. Qwen / ChatML format
    if (config.pre_tokenizer == "qwen2" || config.pre_tokenizer == "qwen35" ||
        config.chat_template.find("<|im_start|>") != std::string::npos) {
        std::string out;
        bool injected_tools = tools_block.empty();
        if (!injected_tools && (messages.empty() || messages[0].role != "system")) {
            out += "<|im_start|>system\nYou are a helpful assistant." + tools_block + "<|im_end|>\n";
            injected_tools = true;
        }
        for (const auto & msg : messages) {
            if (msg.role == "tool") {
                out += "<|im_start|>user\n<tool_response>\n" + msg.content + "\n</tool_response><|im_end|>\n";
                continue;
            }
            std::string content = msg.content;
            if (msg.role == "system" && !injected_tools) {
                content += tools_block;
                injected_tools = true;
            }
            if (msg.role == "assistant" && !msg.tool_calls.empty()) {
                if (!content.empty()) content += "\n";
                content += format_tool_calls_block(msg.tool_calls);
            }
            out += "<|im_start|>" + msg.role + "\n" + content + "<|im_end|>\n";
        }
        out += enable_thinking ? "<|im_start|>assistant\n"
                               : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        return out;
    }

    // 2. LLaMA-3 Header format
    if (config.pre_tokenizer == "llama3" ||
        config.chat_template.find("<|start_header_id|>") != std::string::npos) {
        std::string out = "<|begin_of_text|>";
        bool injected_tools = tools_block.empty();
        if (!injected_tools && (messages.empty() || messages[0].role != "system")) {
            out += "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant." + tools_block + "<|eot_id|>";
            injected_tools = true;
        }
        for (const auto & msg : messages) {
            if (msg.role == "tool") {
                out += "<|start_header_id|>ipython<|end_header_id|>\n\n" + msg.content + "<|eot_id|>";
                continue;
            }
            std::string content = msg.content;
            if (msg.role == "system" && !injected_tools) {
                content += tools_block;
                injected_tools = true;
            }
            if (msg.role == "assistant" && !msg.tool_calls.empty()) {
                if (!content.empty()) content += "\n";
                content += format_tool_calls_block(msg.tool_calls);
            }
            out += "<|start_header_id|>" + msg.role + "<|end_header_id|>\n\n" + content + "<|eot_id|>";
        }
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return out;
    }

    // 3. Raw / Fallback completion mode (e.g. Stories-15M or base foundation models)
    std::string out;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (i > 0) out += "\n";
        out += messages[i].content;
    }
    return out;
}

} // namespace perception
} // namespace opengp
