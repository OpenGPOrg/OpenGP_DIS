#include "perception/dynamic_regex.h"
#include "unicode_tables.h"

#include <cstdint>

namespace opengp {
namespace perception {

namespace {

struct Utf8Cp {
    uint32_t cp;
    size_t   offset;
    size_t   len;
};

constexpr uint32_t kInvalidCp = 0xFFFFFFFFu;

void decode_utf8_codepoints(const std::string & text, std::vector<Utf8Cp> & out) {
    out.clear();
    out.reserve(text.size());

    const size_t n = text.size();
    const auto * s = reinterpret_cast<const uint8_t *>(text.data());
    size_t i = 0;

    while (i < n) {
        const uint8_t b0 = s[i];
        if (b0 < 0x80) {
            out.push_back({ b0, i, 1 });
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < n && (s[i + 1] & 0xC0) == 0x80) {
            const uint32_t cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(s[i + 1] & 0x3F);
            if (cp >= 0x80) {
                out.push_back({ cp, i, 2 });
                i += 2;
            } else {
                out.push_back({ kInvalidCp, i, 1 });
                i += 1;
            }
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n &&
                   (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80) {
            const uint32_t cp = ((uint32_t)(b0 & 0x0F) << 12) |
                                ((uint32_t)(s[i + 1] & 0x3F) << 6) |
                                (uint32_t)(s[i + 2] & 0x3F);
            if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
                out.push_back({ cp, i, 3 });
                i += 3;
            } else {
                out.push_back({ kInvalidCp, i, 1 });
                i += 1;
            }
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n &&
                   (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80 &&
                   (s[i + 3] & 0xC0) == 0x80) {
            const uint32_t cp = ((uint32_t)(b0 & 0x07) << 18) |
                                ((uint32_t)(s[i + 1] & 0x3F) << 12) |
                                ((uint32_t)(s[i + 2] & 0x3F) << 6) |
                                (uint32_t)(s[i + 3] & 0x3F);
            if (cp >= 0x10000 && cp <= 0x10FFFF) {
                out.push_back({ cp, i, 4 });
                i += 4;
            } else {
                out.push_back({ kInvalidCp, i, 1 });
                i += 1;
            }
        } else {
            out.push_back({ kInvalidCp, i, 1 });
            i += 1;
        }
    }
}

inline uint32_t ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (cp + ('a' - 'A')) : cp;
}

inline bool is_other(uint32_t cp) {
    return !unicode::is_space(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
}

size_t match_contraction(const std::vector<Utf8Cp> & cps, size_t i, bool case_insensitive) {
    const size_t n = cps.size();
    if (i + 1 >= n || cps[i].cp != '\'') return 0;

    const uint32_t c1 = case_insensitive ? ascii_lower(cps[i + 1].cp) : cps[i + 1].cp;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2;
    }
    if (i + 2 < n) {
        const uint32_t c2 = case_insensitive ? ascii_lower(cps[i + 2].cp) : cps[i + 2].cp;
        if ((c1 == 'r' && c2 == 'e') ||
            (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

// Exact UTF-8 state machine for Qwen2/Qwen3/Qwen3.5 (max_digits=1) and LLaMA-3 (max_digits=3):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,K}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
void split_modern_bpe(const std::string & text,
                      const std::vector<Utf8Cp> & cps,
                      size_t max_digits,
                      std::vector<std::string> & out_chunks) {
    const size_t n = cps.size();
    size_t i = 0;

    auto emit = [&](size_t start_idx, size_t end_idx) {
        const size_t byte_start = cps[start_idx].offset;
        const size_t byte_end   = (end_idx < n) ? cps[end_idx].offset : text.size();
        out_chunks.emplace_back(text.data() + byte_start, byte_end - byte_start);
    };

    while (i < n) {
        const uint32_t c0 = cps[i].cp;

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (const size_t clen = match_contraction(cps, i, /*case_insensitive=*/true)) {
            emit(i, i + clen);
            i += clen;
            continue;
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (unicode::is_letter(c0)) {
            size_t j = i + 1;
            while (j < n && unicode::is_letter(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }
        if (c0 != '\r' && c0 != '\n' && !unicode::is_number(c0) &&
            i + 1 < n && unicode::is_letter(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < n && unicode::is_letter(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // 3. \p{N}{1,max_digits}
        if (unicode::is_number(c0)) {
            size_t j = i + 1;
            while (j < n && (j - i) < max_digits && unicode::is_number(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            size_t j = i;
            if (c0 == ' ' && i + 1 < n && is_other(cps[i + 1].cp)) {
                j = i + 1;
            }
            if (is_other(cps[j].cp)) {
                ++j;
                while (j < n && is_other(cps[j].cp)) ++j;
                while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
                emit(i, j);
                i = j;
                continue;
            }
        }

        // 5-7. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (unicode::is_space(c0)) {
            size_t k = i;
            size_t last_nl = n;
            while (k < n && unicode::is_space(cps[k].cp)) {
                if (cps[k].cp == '\r' || cps[k].cp == '\n') {
                    last_nl = k;
                }
                ++k;
            }
            if (last_nl != n) {
                // 5. \s*[\r\n]+
                emit(i, last_nl + 1);
                i = last_nl + 1;
            } else if (k < n && (k - i) > 1) {
                // 6. \s+(?!\S): leave final space for next token
                emit(i, k - 1);
                i = k - 1;
            } else {
                // 6 (end-of-string) or 7. \s+
                emit(i, k);
                i = k;
            }
            continue;
        }

        // Total-partition safety fallback (unreachable)
        emit(i, i + 1);
        i += 1;
    }
}

// Exact UTF-8 state machine for classic GPT-2 BPE:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
void split_classic_gpt2(const std::string & text,
                        const std::vector<Utf8Cp> & cps,
                        std::vector<std::string> & out_chunks) {
    const size_t n = cps.size();
    size_t i = 0;

    auto emit = [&](size_t start_idx, size_t end_idx) {
        const size_t byte_start = cps[start_idx].offset;
        const size_t byte_end   = (end_idx < n) ? cps[end_idx].offset : text.size();
        out_chunks.emplace_back(text.data() + byte_start, byte_end - byte_start);
    };

    while (i < n) {
        const uint32_t c0 = cps[i].cp;

        // 1. 's|'t|'re|'ve|'m|'ll|'d
        if (const size_t clen = match_contraction(cps, i, /*case_insensitive=*/false)) {
            emit(i, i + clen);
            i += clen;
            continue;
        }

        // 2.  ?\p{L}+
        if (unicode::is_letter(c0) || (c0 == ' ' && i + 1 < n && unicode::is_letter(cps[i + 1].cp))) {
            size_t j = (c0 == ' ') ? (i + 2) : (i + 1);
            while (j < n && unicode::is_letter(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // 3.  ?\p{N}+
        if (unicode::is_number(c0) || (c0 == ' ' && i + 1 < n && unicode::is_number(cps[i + 1].cp))) {
            size_t j = (c0 == ' ') ? (i + 2) : (i + 1);
            while (j < n && unicode::is_number(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+
        if (is_other(c0) || (c0 == ' ' && i + 1 < n && is_other(cps[i + 1].cp))) {
            size_t j = (c0 == ' ') ? (i + 2) : (i + 1);
            while (j < n && is_other(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // 5-6. \s+(?!\S) | \s+
        if (unicode::is_space(c0)) {
            size_t k = i;
            while (k < n && unicode::is_space(cps[k].cp)) ++k;
            if (k < n && (k - i) > 1) {
                emit(i, k - 1);
                i = k - 1;
            } else {
                emit(i, k);
                i = k;
            }
            continue;
        }

        emit(i, i + 1);
        i += 1;
    }
}

} // namespace

DynamicRegex::DynamicRegex() = default;

DynamicRegex::DynamicRegex(RegexPatternType pattern_type) : pattern_type_(pattern_type) {}

void DynamicRegex::configure_from_pre(const std::string & pre_tokenizer) {
    // Model-Agnostic Pattern Matching:
    // Models with single-digit number tokens (like Qwen2/3/3.5) use SINGLE_DIGIT_CONTRACTION
    // Models with 1-3 digit number tokens (like LLaMA-3) use MULTI_DIGIT_CONTRACTION
    if (pre_tokenizer == "llama3" || pre_tokenizer == "llama-bpe") {
        pattern_type_ = RegexPatternType::MULTI_DIGIT_CONTRACTION;
    } else if (pre_tokenizer == "qwen2" || pre_tokenizer == "qwen35") {
        pattern_type_ = RegexPatternType::SINGLE_DIGIT_CONTRACTION;
    } else {
        pattern_type_ = RegexPatternType::CLASSIC_WHITESPACE;
    }
}

void DynamicRegex::split_plain(const std::string & text, std::vector<std::string> & out_chunks) const {
    if (text.empty()) return;

    std::vector<Utf8Cp> cps;
    decode_utf8_codepoints(text, cps);

    switch (pattern_type_) {
        case RegexPatternType::MULTI_DIGIT_CONTRACTION:
            split_modern_bpe(text, cps, /*max_digits=*/3, out_chunks);
            break;
        case RegexPatternType::SINGLE_DIGIT_CONTRACTION:
            split_modern_bpe(text, cps, /*max_digits=*/1, out_chunks);
            break;
        case RegexPatternType::CLASSIC_WHITESPACE:
        default:
            split_classic_gpt2(text, cps, out_chunks);
            break;
    }
}

std::vector<std::string> DynamicRegex::split(const std::string & text) const {
    std::vector<std::string> chunks;
    if (text.empty()) return chunks;

    size_t pos = 0;
    while (pos < text.size()) {
        // Detect special tag delimiter '<|'
        if (text.compare(pos, 2, "<|") == 0) {
            size_t tag_end = text.find("|>", pos + 2);
            if (tag_end != std::string::npos) {
                size_t tag_len = (tag_end + 2) - pos;
                chunks.push_back(text.substr(pos, tag_len));
                pos = tag_end + 2;
                continue;
            }
        }

        size_t next_tag = text.find("<|", pos);
        size_t seg_len = (next_tag == std::string::npos) ? (text.size() - pos) : (next_tag - pos);
        split_plain(text.substr(pos, seg_len), chunks);

        pos += seg_len;
    }

    return chunks;
}

} // namespace perception
} // namespace opengp
