#pragma once

#include "perception/tokenizer_config.h"
#include "perception/regex_patterns.h"
#include <string>
#include <vector>

namespace opengp {
namespace perception {

class DynamicRegex {
public:
    DynamicRegex();
    explicit DynamicRegex(RegexPatternType pattern_type);

    // Configure dynamically from pre-tokenizer string (e.g. "qwen2", "qwen35", "llama3", "llama-bpe", "default")
    void configure_from_pre(const std::string & pre_tokenizer);

    // Splits input text into isolated semantic chunks (words, numbers, punctuation)
    std::vector<std::string> split(const std::string & text) const;

    // Splits a plain-text span (no special-token scanning) into pre-tokenized chunks
    void split_plain(const std::string & text, std::vector<std::string> & out_chunks) const;

    RegexPatternType pattern_type() const { return pattern_type_; }

private:
    RegexPatternType pattern_type_ = RegexPatternType::CLASSIC_WHITESPACE;
};

} // namespace perception
} // namespace opengp
