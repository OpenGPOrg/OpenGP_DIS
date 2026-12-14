#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace opengp {
namespace server {

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ToolParseDelta {
    std::string content;
    std::string reasoning;
    std::vector<ParsedToolCall> tool_calls;
};

// Streaming state-machine parser for <think>...</think> and <tool_call>...</tool_call> tags.
class StreamToolParser {
public:
    explicit StreamToolParser(std::string call_id_prefix, bool parse_tools = true);

    ToolParseDelta feed(const std::string & piece);
    ToolParseDelta flush();

    size_t tool_call_count() const { return next_idx_; }

private:
    enum class State {
        TEXT,
        THINK,
        TOOL_CALL,
        BARE_TOOL_CALL,
    };

    void process(ToolParseDelta & out, bool is_flush);
    bool try_emit_tool_call(const std::string & raw_inner,
                            ParsedToolCall &    out_call,
                            bool                require_arguments = false);

    std::string call_id_prefix_;
    bool        parse_tools_ = true;
    State       state_       = State::TEXT;
    std::string buf_;
    std::string inner_;
    size_t      next_idx_    = 0;
    int         brace_depth_ = 0;
    bool        in_str_      = false;
    bool        esc_         = false;
};

} // namespace server
} // namespace opengp
