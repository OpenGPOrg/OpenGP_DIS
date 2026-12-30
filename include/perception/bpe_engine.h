#pragma once

#include "perception/tokenizer_config.h"
#include <array>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

struct gguf_context;

namespace opengp {
namespace perception {

class DynamicRegex;

class BpeEngine {
public:
    BpeEngine();
    ~BpeEngine();

    // Load vocabulary, merges, and byte mappings from GGUF
    bool load_from_gguf(const struct gguf_context * gctx, const TokenizerConfig & config);

    // Partition GGUF special tokens (CONTROL / USER_DEFINED, e.g. <|im_start|>, <think>, </think>)
    // before running pre-tokenization and byte-level BPE on plain-text spans.
    std::vector<int32_t> tokenize_bpe(const std::string &        text,
                                      const DynamicRegex &       chunker,
                                      std::vector<std::string> * out_chunks = nullptr) const;

    // Tokenize pre-tokenized chunks into final Token IDs (Byte-Level BPE)
    std::vector<int32_t> tokenize_chunks(const std::vector<std::string> & chunks) const;

    // SentencePiece (SPM / Unigram) full-text tokenizer using GGUF token scores
    std::vector<int32_t> tokenize_spm(const std::string & text, bool add_space_prefix) const;

    // SentencePiece-style escaped-whitespace BPE tokenizer (Gemma 4: ' ' -> '▁', raw UTF-8 + BPE merges)
    std::vector<int32_t> tokenize_escaped_bpe(const std::string & text, bool add_space_prefix) const;

    // Direct string lookup
    int32_t token_to_id(const std::string & token) const;
    std::string id_to_token(int32_t id) const;
    const std::vector<std::string> & vocab_tokens() const { return id_to_vocab_; }

    const std::unordered_map<uint8_t, std::string> & byte_to_unicode() const { return byte_to_unicode_; }
    const std::unordered_map<std::string, uint8_t> & unicode_to_byte() const { return unicode_to_byte_; }

private:
    void init_byte_mappings();

    std::unordered_map<uint8_t, std::string> byte_to_unicode_;
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    std::unordered_map<std::string, int32_t> vocab_map_;
    std::vector<std::string> id_to_vocab_;
    std::vector<float>       token_scores_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::unordered_map<std::string, int32_t>     special_token_map_;
    std::array<std::vector<std::pair<std::string, int32_t>>, 256> special_by_first_byte_;

    // 64-bit integer merge map: ((uint64_t)id1 << 32) | id2 -> rank & merged_id
    struct MergeResult {
        int32_t rank;
        int32_t merged_id;
    };
    std::unordered_map<uint64_t, MergeResult> merges_map_;

    TokenizerType type_ = TokenizerType::BPE;

    // Helper: BPE tournament on a single chunk or pre-mapped initial IDs
    void bpe_merge_ids(const std::vector<int32_t> & initial_ids, std::vector<int32_t> & out_ids) const;
    void bpe_tournament(const std::string & chunk, std::vector<int32_t> & out_ids) const;
    void spm_tokenize_segment(const std::string & escaped_text, std::vector<int32_t> & out_ids) const;
};

} // namespace perception
} // namespace opengp
