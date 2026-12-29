#pragma once

#include <algorithm>
#include <string>

namespace opengp {
namespace server {

// Incremental streaming parser that separates <think>...</think> reasoning blocks
// into reasoning_content vs content for OpenAI-compatible HTTP endpoints.
class ThinkParser {
public:
    explicit ThinkParser(bool enabled = false, bool starts_in_think = false) {
        if (!enabled) {
            state_ = State::PASSTHROUGH;
        } else if (starts_in_think) {
            state_ = State::IN_THINK;
        } else {
            state_ = State::DETECT_OPEN;
        }
    }

    // Feed a decoded text chunk; appends emitted deltas to out_reasoning and out_content.
    void feed(const std::string & chunk, std::string & out_reasoning, std::string & out_content) {
        if (chunk.empty()) return;

        if (state_ == State::PASSTHROUGH) {
            out_content += chunk;
            return;
        }

        buf_ += chunk;
        process(out_reasoning, out_content);
    }

    // Flush any remaining buffered bytes at end of generation.
    void flush(std::string & out_reasoning, std::string & out_content) {
        if (buf_.empty()) return;

        if (state_ == State::IN_THINK) {
            out_reasoning += buf_;
        } else if (state_ == State::DETECT_OPEN) {
            out_content += buf_;
        }
        buf_.clear();
    }

private:
    enum class State {
        DETECT_OPEN,
        IN_THINK,
        TRIM_AFTER_CLOSE,
        PASSTHROUGH,
    };

    static constexpr const char * kOpenTag  = "<think>";
    static constexpr size_t       kOpenLen  = 7;
    static constexpr const char * kCloseTag = "</think>";
    static constexpr size_t       kCloseLen = 8;

    // Length of the longest suffix of s that is a proper prefix of tag.
    static size_t partial_suffix_match(const std::string & s, const char * tag, size_t tag_len) {
        const size_t max_k = std::min(s.size(), tag_len - 1);
        for (size_t k = max_k; k > 0; --k) {
            if (s.compare(s.size() - k, k, tag, k) == 0) {
                return k;
            }
        }
        return 0;
    }

    void process(std::string & out_reasoning, std::string & out_content) {
        while (!buf_.empty()) {
            if (state_ == State::PASSTHROUGH) {
                out_content += buf_;
                buf_.clear();
                return;
            }

            if (state_ == State::TRIM_AFTER_CLOSE) {
                size_t i = 0;
                while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == '\r')) {
                    ++i;
                }
                if (i == buf_.size()) {
                    buf_.clear();
                    return;
                }
                out_content.append(buf_, i, buf_.size() - i);
                buf_.clear();
                state_ = State::PASSTHROUGH;
                return;
            }

            if (state_ == State::DETECT_OPEN) {
                // Skip optional leading newlines before checking for opening "<think>"
                size_t lead = 0;
                while (lead < buf_.size() && (buf_[lead] == '\n' || buf_[lead] == '\r')) {
                    ++lead;
                }
                if (lead == buf_.size()) {
                    // Only newlines seen so far; wait for next token
                    return;
                }
                const size_t rem = buf_.size() - lead;
                const size_t cmp_len = std::min(rem, kOpenLen);
                if (buf_.compare(lead, cmp_len, kOpenTag, cmp_len) != 0) {
                    // Does not start with <think> — emit all buffered text as regular content
                    out_content += buf_;
                    buf_.clear();
                    state_ = State::PASSTHROUGH;
                    return;
                }
                if (rem < kOpenLen) {
                    // Partial prefix of "<think>" — wait for more bytes
                    return;
                }
                // Matched full "<think>" tag
                buf_.erase(0, lead + kOpenLen);
                state_ = State::IN_THINK;
                continue;
            }

            if (state_ == State::IN_THINK) {
                const size_t close_pos = buf_.find(kCloseTag);
                if (close_pos != std::string::npos) {
                    if (close_pos > 0) {
                        out_reasoning.append(buf_, 0, close_pos);
                    }
                    buf_.erase(0, close_pos + kCloseLen);
                    state_ = State::TRIM_AFTER_CLOSE;
                    continue;
                }

                const size_t keep = partial_suffix_match(buf_, kCloseTag, kCloseLen);
                const size_t safe = buf_.size() - keep;
                if (safe > 0) {
                    out_reasoning.append(buf_, 0, safe);
                    buf_.erase(0, safe);
                }
                return;
            }
        }
    }

    State       state_ = State::PASSTHROUGH;
    std::string buf_;
};

} // namespace server
} // namespace opengp
