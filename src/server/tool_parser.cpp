#include "server/tool_parser.h"
#include "server/mini_json.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace opengp {
namespace server {

namespace {

std::string trim_copy(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

size_t suffix_prefix_overlap(const std::string & text, const std::string & tag) {
    const size_t max_k = std::min(text.size(), tag.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (text.compare(text.size() - k, k, tag, 0, k) == 0) {
            return k;
        }
    }
    return 0;
}

} // namespace

StreamToolParser::StreamToolParser(std::string call_id_prefix, bool parse_tools)
    : call_id_prefix_(std::move(call_id_prefix)), parse_tools_(parse_tools) {}

ToolParseDelta StreamToolParser::feed(const std::string & piece) {
    ToolParseDelta out;
    if (piece.empty()) return out;
    buf_ += piece;
    process(out, false);
    return out;
}

ToolParseDelta StreamToolParser::flush() {
    ToolParseDelta out;
    process(out, true);
    return out;
}

bool StreamToolParser::try_emit_tool_call(const std::string & raw_inner, ParsedToolCall & out_call) {
    std::string trimmed = trim_copy(raw_inner);
    if (trimmed.empty()) return false;

    JsonValue parsed;
    std::string err;
    if (!JsonValue::parse(trimmed, parsed, err) || !parsed.is_object()) {
        return false;
    }

    const JsonValue * name_v = parsed.find("name");
    if (!name_v || !name_v->is_string() || name_v->as_string().empty()) {
        return false;
    }

    std::string args_json = "{}";
    if (const JsonValue * args_v = parsed.find("arguments")) {
        if (args_v->is_string()) {
            args_json = args_v->as_string().empty() ? "{}" : args_v->as_string();
        } else if (args_v->is_object() || args_v->is_array()) {
            args_json = args_v->dump();
        }
    }

    out_call.id             = call_id_prefix_ + "_" + std::to_string(next_idx_++);
    out_call.name           = name_v->as_string();
    out_call.arguments_json = std::move(args_json);
    return true;
}

void StreamToolParser::process(ToolParseDelta & out, bool is_flush) {
    static const std::string kThinkOpen  = "<think>";
    static const std::string kThinkClose = "</think>";
    static const std::string kToolOpen   = "<tool_call>";
    static const std::string kToolClose  = "</tool_call>";

    while (!buf_.empty()) {
        if (state_ == State::TEXT) {
            size_t p_think = buf_.find(kThinkOpen);
            size_t p_tool  = parse_tools_ ? buf_.find(kToolOpen) : std::string::npos;

            if (p_think != std::string::npos || p_tool != std::string::npos) {
                bool use_tool = (p_tool != std::string::npos) &&
                                (p_think == std::string::npos || p_tool < p_think);
                size_t pos = use_tool ? p_tool : p_think;
                if (pos > 0) {
                    out.content += buf_.substr(0, pos);
                }
                buf_.erase(0, pos + (use_tool ? kToolOpen.size() : kThinkOpen.size()));
                state_ = use_tool ? State::TOOL_CALL : State::THINK;
                inner_.clear();
                continue;
            }

            if (is_flush) {
                out.content += buf_;
                buf_.clear();
                break;
            }

            size_t hold = suffix_prefix_overlap(buf_, kThinkOpen);
            if (parse_tools_) {
                hold = std::max(hold, suffix_prefix_overlap(buf_, kToolOpen));
            }
            if (buf_.size() > hold) {
                out.content += buf_.substr(0, buf_.size() - hold);
                buf_.erase(0, buf_.size() - hold);
            }
            break;
        }

        if (state_ == State::THINK) {
            size_t p_close = buf_.find(kThinkClose);
            if (p_close != std::string::npos) {
                out.reasoning += buf_.substr(0, p_close);
                buf_.erase(0, p_close + kThinkClose.size());
                state_ = State::TEXT;
                continue;
            }
            if (is_flush) {
                out.reasoning += buf_;
                buf_.clear();
                state_ = State::TEXT;
                break;
            }
            size_t hold = suffix_prefix_overlap(buf_, kThinkClose);
            if (buf_.size() > hold) {
                out.reasoning += buf_.substr(0, buf_.size() - hold);
                buf_.erase(0, buf_.size() - hold);
            }
            break;
        }

        // State::TOOL_CALL
        size_t p_close = buf_.find(kToolClose);
        if (p_close != std::string::npos) {
            inner_ += buf_.substr(0, p_close);
            buf_.erase(0, p_close + kToolClose.size());
            ParsedToolCall tc;
            if (try_emit_tool_call(inner_, tc)) {
                out.tool_calls.push_back(std::move(tc));
            } else {
                out.content += kToolOpen + inner_ + kToolClose;
            }
            inner_.clear();
            state_ = State::TEXT;
            continue;
        }
        if (is_flush) {
            inner_ += buf_;
            buf_.clear();
            ParsedToolCall tc;
            if (try_emit_tool_call(inner_, tc)) {
                out.tool_calls.push_back(std::move(tc));
            } else {
                out.content += kToolOpen + inner_;
            }
            inner_.clear();
            state_ = State::TEXT;
            break;
        }
        size_t hold = suffix_prefix_overlap(buf_, kToolClose);
        if (buf_.size() > hold) {
            inner_ += buf_.substr(0, buf_.size() - hold);
            buf_.erase(0, buf_.size() - hold);
        }
        break;
    }
}

} // namespace server
} // namespace opengp
