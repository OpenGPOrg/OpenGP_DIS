#include "perception/bpe_engine.h"
#include "perception/dynamic_regex.h"
#include "gguf.h"
#include <queue>
#include <climits>
#include <algorithm>
#include <iostream>

namespace opengp {
namespace perception {

BpeEngine::BpeEngine() {
    init_byte_mappings();
}

BpeEngine::~BpeEngine() = default;

static std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

void BpeEngine::init_byte_mappings() {
    byte_to_unicode_.clear();
    unicode_to_byte_.clear();

    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);

    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n += 1;
        }
    }

    for (size_t i = 0; i < bs.size(); ++i) {
        uint8_t byte_val = static_cast<uint8_t>(bs[i]);
        std::string u_str = codepoint_to_utf8(static_cast<uint32_t>(cs[i]));
        byte_to_unicode_[byte_val] = u_str;
        unicode_to_byte_[u_str] = byte_val;
    }
}

bool BpeEngine::load_from_gguf(const struct gguf_context * gctx, const TokenizerConfig & config) {
    if (!gctx) return false;

    type_ = config.tokenizer_type;
    vocab_map_.clear();
    id_to_vocab_.clear();
    token_scores_.clear();
    special_tokens_.clear();
    special_token_map_.clear();
    for (auto & bucket : special_by_first_byte_) {
        bucket.clear();
    }
    merges_map_.clear();

    // 1. Load vocabulary entries (+ optional token scores & control-token tags for SPM)
    int64_t tokens_key  = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    if (tokens_key < 0) return false;

    int64_t scores_key  = gguf_find_key(gctx, "tokenizer.ggml.scores");
    const float * scores_arr = (scores_key >= 0) ? (const float *)gguf_get_arr_data(gctx, scores_key) : nullptr;
    const size_t  n_scores   = (scores_key >= 0) ? gguf_get_arr_n(gctx, scores_key) : 0;

    int64_t toktype_key = gguf_find_key(gctx, "tokenizer.ggml.token_type");
    const int32_t * tok_types = (toktype_key >= 0) ? (const int32_t *)gguf_get_arr_data(gctx, toktype_key) : nullptr;
    const size_t    n_types   = (toktype_key >= 0) ? gguf_get_arr_n(gctx, toktype_key) : 0;

    int n_tokens = (int)gguf_get_arr_n(gctx, tokens_key);
    id_to_vocab_.resize(n_tokens);
    token_scores_.assign(n_tokens, 0.0f);

    for (int i = 0; i < n_tokens; ++i) {
        std::string piece = gguf_get_arr_str(gctx, tokens_key, i);
        id_to_vocab_[i] = piece;
        vocab_map_[piece] = i;
        if (scores_arr && static_cast<size_t>(i) < n_scores) {
            token_scores_[i] = scores_arr[i];
        } else {
            token_scores_[i] = -static_cast<float>(i);
        }
        // Track CONTROL (3) and USER_DEFINED (4) special strings (len >= 2, excluding <0x..> byte tokens).
        // When token_type metadata is absent in legacy GGUFs, fall back to standard delimiter/think tags.
        bool is_special = false;
        if (tok_types && static_cast<size_t>(i) < n_types) {
            is_special = (tok_types[i] == 3 || tok_types[i] == 4);
        } else if (piece.size() >= 3) {
            is_special = (piece.compare(0, 2, "<|") == 0 && piece.compare(piece.size() - 2, 2, "|>") == 0) ||
                         piece == "<s>" || piece == "</s>" ||
                         piece == "<think>" || piece == "</think>";
        }
        if (is_special) {
            const bool is_hex_byte = (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>');
            if (piece.size() >= 2 && !is_hex_byte) {
                special_tokens_.emplace_back(piece, i);
                special_token_map_.emplace(piece, i);
            }
        }
    }

    // Match longer special tokens first (e.g. "<|end_of_text|>" before "<|")
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
    for (const auto & sp : special_tokens_) {
        special_by_first_byte_[static_cast<uint8_t>(sp.first[0])].push_back(sp);
    }

    // 2. Load merge rules
    int64_t merges_key = gguf_find_key(gctx, "tokenizer.ggml.merges");
    if (merges_key >= 0) {
        int n_merges = (int)gguf_get_arr_n(gctx, merges_key);
        for (int i = 0; i < n_merges; ++i) {
            std::string rule = gguf_get_arr_str(gctx, merges_key, i);
            size_t space_pos = rule.find(' ');
            if (space_pos != std::string::npos) {
                std::string p1 = rule.substr(0, space_pos);
                std::string p2 = rule.substr(space_pos + 1);

                auto it1 = vocab_map_.find(p1);
                auto it2 = vocab_map_.find(p2);
                auto it_merged = vocab_map_.find(p1 + p2);

                if (it1 != vocab_map_.end() && it2 != vocab_map_.end() && it_merged != vocab_map_.end()) {
                    uint64_t key = ((uint64_t)(uint32_t)it1->second << 32) | (uint32_t)it2->second;
                    merges_map_.emplace(key, MergeResult{ i, it_merged->second });
                }
            }
        }
    }

    return true;
}

int32_t BpeEngine::token_to_id(const std::string & token) const {
    auto it = vocab_map_.find(token);
    if (it != vocab_map_.end()) return it->second;
    return -1;
}

std::string BpeEngine::id_to_token(int32_t id) const {
    if (id >= 0 && id < (int32_t)id_to_vocab_.size()) {
        return id_to_vocab_[id];
    }
    return "<UNK>";
}

struct BpeNode {
    int32_t token_id;
    int index;
    BpeNode * prev;
    BpeNode * next;
    bool deleted;
};

struct BpeCandidate {
    int32_t rank;
    int32_t merged_id;
    int32_t left_id;
    int32_t right_id;
    BpeNode * left;
    BpeNode * right;

    bool operator>(const BpeCandidate & other) const {
        if (rank != other.rank) return rank > other.rank; // min-heap by rank
        return left->index > other.left->index;           // tie-break left-to-right
    }
};

void BpeEngine::bpe_merge_ids(const std::vector<int32_t> & initial_ids, std::vector<int32_t> & out_ids) const {
    if (initial_ids.empty()) return;
    if (initial_ids.size() == 1) {
        out_ids.push_back(initial_ids[0]);
        return;
    }

    // Step B: Build Doubly Linked List
    std::vector<BpeNode> nodes(initial_ids.size());
    for (size_t i = 0; i < initial_ids.size(); ++i) {
        nodes[i].token_id = initial_ids[i];
        nodes[i].index = (int)i;
        nodes[i].prev = (i > 0) ? &nodes[i - 1] : nullptr;
        nodes[i].next = (i + 1 < initial_ids.size()) ? &nodes[i + 1] : nullptr;
        nodes[i].deleted = false;
    }

    // Step C: Min-Heap of merge candidates
    std::priority_queue<BpeCandidate, std::vector<BpeCandidate>, std::greater<BpeCandidate>> min_heap;

    for (size_t i = 0; i < initial_ids.size() - 1; ++i) {
        uint64_t key = ((uint64_t)(uint32_t)nodes[i].token_id << 32) | (uint32_t)nodes[i + 1].token_id;
        auto it = merges_map_.find(key);
        if (it != merges_map_.end()) {
            min_heap.push({ it->second.rank, it->second.merged_id,
                            nodes[i].token_id, nodes[i + 1].token_id,
                            &nodes[i], &nodes[i + 1] });
        }
    }

    // Step D: Merge Tournament Loop
    while (!min_heap.empty()) {
        BpeCandidate top = min_heap.top();
        min_heap.pop();

        BpeNode * left = top.left;
        BpeNode * right = top.right;

        // Lazy deletion & token-version verification (prevents stale candidates clobbering merged nodes)
        if (left->deleted || right->deleted || left->next != right ||
            left->token_id != top.left_id || right->token_id != top.right_id) {
            continue;
        }

        // O(1) Splicing
        left->token_id = top.merged_id;
        right->deleted = true;
        left->next = right->next;
        if (right->next) {
            right->next->prev = left;
        }

        // O(log N) Neighbor updates
        if (left->prev && !left->prev->deleted) {
            uint64_t l_key = ((uint64_t)(uint32_t)left->prev->token_id << 32) | (uint32_t)left->token_id;
            auto it_l = merges_map_.find(l_key);
            if (it_l != merges_map_.end()) {
                min_heap.push({ it_l->second.rank, it_l->second.merged_id,
                                left->prev->token_id, left->token_id,
                                left->prev, left });
            }
        }

        if (left->next && !left->next->deleted) {
            uint64_t r_key = ((uint64_t)(uint32_t)left->token_id << 32) | (uint32_t)left->next->token_id;
            auto it_r = merges_map_.find(r_key);
            if (it_r != merges_map_.end()) {
                min_heap.push({ it_r->second.rank, it_r->second.merged_id,
                                left->token_id, left->next->token_id,
                                left, left->next });
            }
        }
    }

    // Step E: Emit final tokens from linked list
    BpeNode * curr = &nodes[0];
    while (curr) {
        if (!curr->deleted) {
            out_ids.push_back(curr->token_id);
        }
        curr = curr->next;
    }
}

void BpeEngine::bpe_tournament(const std::string & chunk, std::vector<int32_t> & out_ids) const {
    // Step A: Convert chunk bytes to initial base Unicode pieces and Token IDs
    // (Special tokens are partitioned prior to pre-tokenization so literal GPT-2 sentinel
    // characters like 'Ġ' or 'Ċ' in user text cannot collide with vocab entries.)
    std::vector<int32_t> initial_ids;
    initial_ids.reserve(chunk.size());
    for (unsigned char c : chunk) {
        auto it_u = byte_to_unicode_.find(c);
        std::string u_str = (it_u != byte_to_unicode_.end()) ? it_u->second : std::string(1, (char)c);
        auto it_v = vocab_map_.find(u_str);
        if (it_v != vocab_map_.end()) {
            initial_ids.push_back(it_v->second);
        } else {
            // Byte fallback token if directly formatted as <0x..>
            char hex_buf[16];
            std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", c);
            auto it_hex = vocab_map_.find(hex_buf);
            if (it_hex != vocab_map_.end()) {
                initial_ids.push_back(it_hex->second);
            }
        }
    }

    bpe_merge_ids(initial_ids, out_ids);
}

std::vector<int32_t> BpeEngine::tokenize_bpe(const std::string &        text,
                                             const DynamicRegex &       chunker,
                                             std::vector<std::string> * out_chunks) const {
    std::vector<int32_t> all_ids;
    if (out_chunks) out_chunks->clear();
    if (text.empty()) return all_ids;

    std::vector<std::string> span_chunks;
    auto flush_plain = [&](size_t start, size_t len) {
        if (len == 0) return;
        span_chunks.clear();
        chunker.split_plain(text.substr(start, len), span_chunks);
        for (const auto & chunk : span_chunks) {
            if (chunk.empty()) continue;
            if (out_chunks) out_chunks->push_back(chunk);
            bpe_tournament(chunk, all_ids);
        }
    };

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
        int32_t matched_id  = -1;
        size_t  matched_len = 0;
        const auto & bucket = special_by_first_byte_[static_cast<uint8_t>(text[pos])];
        for (const auto & sp : bucket) {
            if (pos + sp.first.size() <= text.size() &&
                text.compare(pos, sp.first.size(), sp.first) == 0) {
                matched_id  = sp.second;
                matched_len = sp.first.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                flush_plain(seg_start, pos - seg_start);
            }
            if (out_chunks) {
                out_chunks->emplace_back(text.data() + pos, matched_len);
            }
            all_ids.push_back(matched_id);
            pos += matched_len;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (seg_start < text.size()) {
        flush_plain(seg_start, text.size() - seg_start);
    }

    return all_ids;
}

std::vector<int32_t> BpeEngine::tokenize_chunks(const std::vector<std::string> & chunks) const {
    std::vector<int32_t> all_ids;
    for (const auto & chunk : chunks) {
        if (chunk.empty()) continue;
        auto it_sp = special_token_map_.find(chunk);
        if (it_sp != special_token_map_.end()) {
            all_ids.push_back(it_sp->second);
        } else {
            bpe_tournament(chunk, all_ids);
        }
    }
    return all_ids;
}

namespace {

static size_t spm_utf8_len(char c) {
    const uint8_t b = static_cast<uint8_t>(c);
    if ((b & 0x80) == 0x00) return 1;
    if ((b & 0xE0) == 0xC0) return 2;
    if ((b & 0xF0) == 0xE0) return 3;
    if ((b & 0xF8) == 0xF0) return 4;
    return 1;
}

struct SpmSymbol {
    const char * text;
    size_t       n;
    int          prev;
    int          next;
};

struct SpmBigram {
    int    left;
    int    right;
    float  score;
    size_t size;

    // Max-heap by score; tie-break left-to-right (smaller left index first)
    bool operator<(const SpmBigram & other) const {
        if (score != other.score) return score < other.score;
        return left > other.left;
    }
};

} // namespace

void BpeEngine::spm_tokenize_segment(const std::string & escaped_text, std::vector<int32_t> & out_ids) const {
    if (escaped_text.empty()) return;

    std::vector<SpmSymbol> symbols;
    symbols.reserve(escaped_text.size());

    int index = 0;
    size_t offs = 0;
    while (offs < escaped_text.size()) {
        const size_t len = std::min(spm_utf8_len(escaped_text[offs]), escaped_text.size() - offs);
        SpmSymbol sym;
        sym.text = escaped_text.c_str() + offs;
        sym.n    = len;
        offs    += len;
        sym.prev = index - 1;
        sym.next = (offs == escaped_text.size()) ? -1 : (index + 1);
        symbols.push_back(sym);
        ++index;
    }

    std::priority_queue<SpmBigram> work_queue;
    std::unordered_map<std::string, std::pair<int, int>> rev_merge;

    auto try_add_bigram = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        std::string merged(symbols[left].text, symbols[left].n + symbols[right].n);
        auto it = vocab_map_.find(merged);
        if (it == vocab_map_.end()) return;
        const int32_t tid = it->second;
        if (tid < 0 || static_cast<size_t>(tid) >= token_scores_.size()) return;
        work_queue.push({ left, right, token_scores_[tid], merged.size() });
        rev_merge[std::move(merged)] = { left, right };
    };

    for (int i = 1; i < static_cast<int>(symbols.size()); ++i) {
        try_add_bigram(i - 1, i);
    }

    while (!work_queue.empty()) {
        SpmBigram bg = work_queue.top();
        work_queue.pop();

        SpmSymbol & lsym = symbols[bg.left];
        SpmSymbol & rsym = symbols[bg.right];
        if (lsym.n == 0 || rsym.n == 0 || lsym.n + rsym.n != bg.size) {
            continue;
        }

        lsym.n += rsym.n;
        rsym.n  = 0;
        lsym.next = rsym.next;
        if (rsym.next >= 0) {
            symbols[rsym.next].prev = bg.left;
        }

        try_add_bigram(lsym.prev, bg.left);
        try_add_bigram(bg.left, lsym.next);
    }

    auto emit_byte = [&](uint8_t b) {
        char hex_buf[16];
        std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", b);
        auto it_hex = vocab_map_.find(hex_buf);
        if (it_hex != vocab_map_.end()) {
            out_ids.push_back(it_hex->second);
        }
    };

    for (int i = 0; i != -1; i = symbols[i].next) {
        std::vector<const SpmSymbol *> todo = { &symbols[i] };
        while (!todo.empty()) {
            const SpmSymbol & cur = *todo.back();
            todo.pop_back();

            std::string piece(cur.text, cur.n);
            auto it = vocab_map_.find(piece);
            if (it != vocab_map_.end()) {
                out_ids.push_back(it->second);
                continue;
            }
            auto rm = rev_merge.find(piece);
            if (rm != rev_merge.end()) {
                todo.push_back(&symbols[rm->second.second]);
                todo.push_back(&symbols[rm->second.first]);
                continue;
            }
            for (size_t j = 0; j < cur.n; ++j) {
                emit_byte(static_cast<uint8_t>(cur.text[j]));
            }
        }
    }
}

std::vector<int32_t> BpeEngine::tokenize_spm(const std::string & text, bool add_space_prefix) const {
    std::vector<int32_t> out_ids;
    if (text.empty()) return out_ids;

    static const std::string kSpmSpace = "\xE2\x96\x81"; // U+2581 '▁'

    auto flush_raw = [&](const std::string & raw, bool prepend_space) {
        if (raw.empty()) return;
        std::string escaped;
        escaped.reserve(raw.size() + 16);
        if (prepend_space && raw[0] != ' ') {
            escaped += kSpmSpace;
        }
        for (char c : raw) {
            if (c == ' ') {
                escaped += kSpmSpace;
            } else {
                escaped.push_back(c);
            }
        }
        spm_tokenize_segment(escaped, out_ids);
    };

    bool prepend_next = add_space_prefix;
    size_t pos = 0;
    size_t seg_start = 0;

    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t  matched_len = 0;
        const auto & bucket = special_by_first_byte_[static_cast<uint8_t>(text[pos])];
        for (const auto & sp : bucket) {
            if (pos + sp.first.size() <= text.size() &&
                text.compare(pos, sp.first.size(), sp.first) == 0) {
                matched_id  = sp.second;
                matched_len = sp.first.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                flush_raw(text.substr(seg_start, pos - seg_start), prepend_next);
            }
            out_ids.push_back(matched_id);
            pos += matched_len;
            seg_start = pos;
            prepend_next = add_space_prefix;
        } else {
            ++pos;
        }
    }
    if (seg_start < text.size()) {
        flush_raw(text.substr(seg_start), prepend_next);
    }

    return out_ids;
}

std::vector<int32_t> BpeEngine::tokenize_escaped_bpe(const std::string & text, bool add_space_prefix) const {
    std::vector<int32_t> out_ids;
    if (text.empty()) return out_ids;

    static const std::string kSpmSpace = "\xE2\x96\x81"; // U+2581 '▁'

    auto run_bpe_on_utf8 = [&](const std::string & piece) {
        if (piece.empty()) return;
        std::vector<int32_t> initial_ids;
        size_t offs = 0;
        while (offs < piece.size()) {
            const size_t len = std::min(spm_utf8_len(piece[offs]), piece.size() - offs);
            std::string ch = piece.substr(offs, len);
            auto it = vocab_map_.find(ch);
            if (it != vocab_map_.end()) {
                initial_ids.push_back(it->second);
            } else {
                for (size_t b = 0; b < len; ++b) {
                    char hex_buf[16];
                    std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", static_cast<uint8_t>(piece[offs + b]));
                    auto it_hex = vocab_map_.find(hex_buf);
                    if (it_hex != vocab_map_.end()) {
                        initial_ids.push_back(it_hex->second);
                    }
                }
            }
            offs += len;
        }
        bpe_merge_ids(initial_ids, out_ids);
    };

    auto flush_raw = [&](const std::string & raw, bool prepend_space) {
        if (raw.empty()) return;
        // Match llama.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4: split into [^\n]+ and [\n]+ runs
        size_t i = 0;
        bool first_run = true;
        while (i < raw.size()) {
            if (raw[i] == '\n') {
                size_t j = i;
                while (j < raw.size() && raw[j] == '\n') ++j;
                std::string nl_run = raw.substr(i, j - i);
                auto it_direct = vocab_map_.find(nl_run);
                if (it_direct != vocab_map_.end()) {
                    out_ids.push_back(it_direct->second);
                } else {
                    run_bpe_on_utf8(nl_run);
                }
                i = j;
                first_run = false;
            } else {
                size_t j = i;
                while (j < raw.size() && raw[j] != '\n') ++j;
                std::string escaped;
                escaped.reserve((j - i) + 16);
                if (first_run && prepend_space && raw[i] != ' ') {
                    escaped += kSpmSpace;
                }
                for (size_t k = i; k < j; ++k) {
                    if (raw[k] == ' ') {
                        escaped += kSpmSpace;
                    } else {
                        escaped.push_back(raw[k]);
                    }
                }
                run_bpe_on_utf8(escaped);
                i = j;
                first_run = false;
            }
        }
    };

    bool prepend_next = add_space_prefix;
    size_t pos = 0;
    size_t seg_start = 0;

    while (pos < text.size()) {
        int32_t matched_id  = -1;
        size_t  matched_len = 0;
        const auto & bucket = special_by_first_byte_[static_cast<uint8_t>(text[pos])];
        for (const auto & sp : bucket) {
            if (pos + sp.first.size() <= text.size() &&
                text.compare(pos, sp.first.size(), sp.first) == 0) {
                matched_id  = sp.second;
                matched_len = sp.first.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                flush_raw(text.substr(seg_start, pos - seg_start), prepend_next);
            }
            out_ids.push_back(matched_id);
            pos += matched_len;
            seg_start = pos;
            prepend_next = add_space_prefix;
        } else {
            ++pos;
        }
    }
    if (seg_start < text.size()) {
        flush_raw(text.substr(seg_start), prepend_next);
    }

    return out_ids;
}

} // namespace perception
} // namespace opengp
