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

// Converts JS-like unquoted object keys (e.g. {name: "x", arguments: {url: "y"}}) into valid JSON.
std::string quote_unquoted_json_keys(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    bool in_str     = false;
    bool esc        = false;
    bool expect_key = false;

    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            out.push_back(c);
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }

        if (c == '"') {
            in_str     = true;
            expect_key = false;
            out.push_back(c);
            continue;
        }
        if (c == '{' || c == ',') {
            expect_key = true;
            out.push_back(c);
            continue;
        }
        if (expect_key) {
            if (std::isspace(static_cast<unsigned char>(c))) {
                out.push_back(c);
                continue;
            }
            if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
                size_t j = i;
                while (j < s.size() && (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_')) {
                    ++j;
                }
                size_t k = j;
                while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) {
                    ++k;
                }
                if (k < s.size() && s[k] == ':') {
                    out.push_back('"');
                    out.append(s, i, j - i);
                    out.push_back('"');
                    out.append(s, j, k - j + 1);
                    i          = k;
                    expect_key = false;
                    continue;
                }
            }
            expect_key = false;
        }
        out.push_back(c);
    }
    return out;
}

// Returns: 1 = matches {"name": or {name:, 0 = definitely not, -1 = need more bytes
int match_bare_tool_prefix(const std::string & buf, size_t brace_pos, bool is_flush) {
    size_t i = brace_pos + 1;
    while (i < buf.size() && std::isspace(static_cast<unsigned char>(buf[i]))) ++i;
    if (i >= buf.size()) return is_flush ? 0 : -1;

    static const std::string kQuoted   = "\"name\"";
    static const std::string kUnquoted = "name";
    const std::string * target         = (buf[i] == '"') ? &kQuoted : &kUnquoted;

    const size_t avail = buf.size() - i;
    if (avail < target->size()) {
        if (target->compare(0, avail, buf, i, avail) == 0) {
            return is_flush ? 0 : -1;
        }
        return 0;
    }
    if (buf.compare(i, target->size(), *target) != 0) {
        return 0;
    }
    i += target->size();
    while (i < buf.size() && std::isspace(static_cast<unsigned char>(buf[i]))) ++i;
    if (i >= buf.size()) return is_flush ? 0 : -1;
    return (buf[i] == ':') ? 1 : 0;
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

bool StreamToolParser::try_emit_tool_call(const std::string & raw_inner,
                                          ParsedToolCall &    out_call,
                                          bool                require_arguments) {
    std::string trimmed = trim_copy(raw_inner);
    if (trimmed.empty()) return false;

    JsonValue parsed;
    std::string err;
    if (!JsonValue::parse(trimmed, parsed, err) || !parsed.is_object()) {
        std::string fixed = quote_unquoted_json_keys(trimmed);
        if (!JsonValue::parse(fixed, parsed, err) || !parsed.is_object()) {
            return false;
        }
    }

    const JsonValue * name_v = parsed.find("name");
    if (!name_v || !name_v->is_string() || name_v->as_string().empty()) {
        return false;
    }

    const JsonValue * args_v = parsed.find("arguments");
    if (require_arguments && !args_v) {
        return false;
    }

    std::string args_json = "{}";
    if (args_v) {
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
            size_t p_brace = parse_tools_ ? buf_.find('{') : std::string::npos;

            size_t earliest = p_think;
            if (p_tool != std::string::npos && (earliest == std::string::npos || p_tool < earliest)) {
                earliest = p_tool;
            }
            if (p_brace != std::string::npos && (earliest == std::string::npos || p_brace < earliest)) {
                earliest = p_brace;
            }

            if (earliest != std::string::npos) {
                if (earliest == p_brace) {
                    int m = match_bare_tool_prefix(buf_, p_brace, is_flush);
                    if (m < 0) {
                        if (p_brace > 0) {
                            out.content += buf_.substr(0, p_brace);
                            buf_.erase(0, p_brace);
                        }
                        break;
                    }
                    if (m == 0) {
                        out.content += buf_.substr(0, p_brace + 1);
                        buf_.erase(0, p_brace + 1);
                        continue;
                    }
                    if (p_brace > 0) {
                        out.content += buf_.substr(0, p_brace);
                        buf_.erase(0, p_brace);
                    }
                    state_       = State::BARE_TOOL_CALL;
                    brace_depth_ = 0;
                    in_str_      = false;
                    esc_         = false;
                    inner_.clear();
                    continue;
                }

                bool use_tool = (earliest == p_tool);
                if (earliest > 0) {
                    out.content += buf_.substr(0, earliest);
                }
                buf_.erase(0, earliest + (use_tool ? kToolOpen.size() : kThinkOpen.size()));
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

        if (state_ == State::BARE_TOOL_CALL) {
            size_t consumed = 0;
            bool closed     = false;
            for (; consumed < buf_.size(); ++consumed) {
                char c = buf_[consumed];
                inner_.push_back(c);
                if (in_str_) {
                    if (esc_) {
                        esc_ = false;
                    } else if (c == '\\') {
                        esc_ = true;
                    } else if (c == '"') {
                        in_str_ = false;
                    }
                    continue;
                }
                if (c == '"') {
                    in_str_ = true;
                } else if (c == '{') {
                    ++brace_depth_;
                } else if (c == '}') {
                    --brace_depth_;
                    if (brace_depth_ == 0) {
                        ++consumed;
                        closed = true;
                        break;
                    }
                }
            }
            buf_.erase(0, consumed);
            if (closed) {
                ParsedToolCall tc;
                if (try_emit_tool_call(inner_, tc, true)) {
                    out.tool_calls.push_back(std::move(tc));
                } else {
                    out.content += inner_;
                }
                inner_.clear();
                state_ = State::TEXT;
                continue;
            }
            if (is_flush) {
                out.content += inner_;
                inner_.clear();
                state_ = State::TEXT;
            }
            break;
        }

        // State::TOOL_CALL
        size_t p_close = buf_.find(kToolClose);
        if (p_close != std::string::npos) {
            inner_ += buf_.substr(0, p_close);
            buf_.erase(0, p_close + kToolClose.size());
            ParsedToolCall tc;
            if (try_emit_tool_call(inner_, tc, false)) {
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
            if (try_emit_tool_call(inner_, tc, false)) {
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
