#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "reasoner/model_config.h"
#include "reasoner/weight_store.h"

#include <cstddef>
#include <vector>

namespace opengp {
namespace reasoner {

// Fixed-capacity sparse KV Cache (allocates tensors ONLY for Attention layers)
class KVCache {
public:
    KVCache();
    ~KVCache();

    KVCache(const KVCache &) = delete;
    KVCache & operator=(const KVCache &) = delete;

    bool init(const ModelConfig &            config,
              const std::vector<LayerKind> & layer_kinds,
              ggml_backend_t                 backend,
              KVPrecision                    precision,
              int                            layer_start = 0);

    // Pre-allocates fixed KV cache capacity [d_head * n_kv_heads, capacity] for each Attention layer
    bool allocate(size_t capacity);

    // Raw fixed-base KV tensors [d_head * n_kv_heads, capacity] for ggml_set_rows (graph-invariant writes)
    struct ggml_tensor * raw_k(int local_layer_idx) const { return k_layers_[local_layer_idx]; }
    struct ggml_tensor * raw_v(int local_layer_idx) const { return v_layers_[local_layer_idx]; }

    // Graph views for writing current token slice [n_past .. n_past + n_tokens - 1]
    struct ggml_tensor * write_view_k(struct ggml_context * ctx, int local_layer_idx, size_t n_past, size_t n_tokens) const;
    struct ggml_tensor * write_view_v(struct ggml_context * ctx, int local_layer_idx, size_t n_past, size_t n_tokens) const;

    // Graph views for reading historical KV slice [0 .. n_total - 1] shaped as [d_head, n_kv_heads, n_total]
    struct ggml_tensor * read_view_k(struct ggml_context * ctx, int local_layer_idx, size_t n_total) const;
    struct ggml_tensor * read_view_v(struct ggml_context * ctx, int local_layer_idx, size_t n_total) const;

    void advance(size_t n_tokens) { n_past_ += n_tokens; }
    void truncate(size_t new_n_past) { if (new_n_past < n_past_) n_past_ = new_n_past; }
    void reset() { n_past_ = 0; }
    void release() { cleanup(); }

    int    get_n_local_layers() const { return n_local_layers_; }
    int    get_n_attn_layers() const { return n_attn_layers_; }
    size_t get_n_past() const { return n_past_; }
    size_t get_capacity() const { return capacity_; }
    size_t total_bytes() const;
    size_t bytes_per_token() const;
    enum ggml_type get_dtype() const { return dtype_; }

private:
    void cleanup();

    ModelConfig            config_;
    std::vector<LayerKind> layer_kinds_;
    int                    layer_start_    = 0;
    int                    n_local_layers_ = 0;
    int                    n_attn_layers_  = 0;
    ggml_backend_t         backend_        = nullptr;
    enum ggml_type         dtype_          = GGML_TYPE_F16;

    std::vector<int32_t>   d_head_k_;
    std::vector<int32_t>   d_head_v_;
    std::vector<int32_t>   n_kv_heads_;

    size_t n_past_   = 0;
    size_t capacity_ = 0;

    struct ggml_context * ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;

    std::vector<struct ggml_tensor *> k_layers_; // [d_head_k * n_kv_heads, capacity] or nullptr for SSM layers
    std::vector<struct ggml_tensor *> v_layers_; // [d_head_v * n_kv_heads, capacity] or nullptr for SSM layers
};

} // namespace reasoner
} // namespace opengp
