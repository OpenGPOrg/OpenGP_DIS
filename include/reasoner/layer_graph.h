#pragma once

#include "ggml.h"
#include "reasoner/model_config.h"
#include "reasoner/weight_store.h"
#include "reasoner/kv_cache.h"
#include "reasoner/recurrent_cache.h"

#include <vector>

namespace opengp {
namespace reasoner {

struct LayerGraphIO {
    struct ggml_tensor * H_in       = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_tensor * pos_ids    = nullptr; // [n_tokens] (I32)
    struct ggml_tensor * kv_row_idx = nullptr; // [n_tokens] (I64, optional: populated when use_set_rows=true)
    struct ggml_tensor * kq_mask    = nullptr; // [n_total, n_tokens] (F32 or F16)
    struct ggml_tensor * H_out      = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_cgraph * graph      = nullptr;
};

// Safe node/tensor arena sizing for dense, hybrid SSM, and sparse MoE computation graphs
struct GraphBudget {
    size_t graph_nodes = 0;
    size_t ctx_bytes   = 0;
};

GraphBudget estimate_graph_budget(const ModelConfig & cfg, size_t n_layers_in_graph);

// Build computation graph for one block (Standard Attention, Gated Attention, or Gated DeltaNet SSM)
LayerGraphIO build_layer_graph(struct ggml_context *      ctx,
                               const ModelConfig &        cfg,
                               const LayerWeights &       w,
                               const struct ggml_tensor * rope_freqs,
                               KVCache &                  kv,
                               RecurrentStateCache *      recurrent_cache,
                               int                        layer_idx,
                               int                        n_tokens,
                               int                        n_past);

// Build final RMSNorm graph (output_norm.weight) applied to residual stream H_{L}
struct FinalNormGraphIO {
    struct ggml_tensor * H_in  = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_tensor * H_out = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_cgraph * graph = nullptr;
};

FinalNormGraphIO build_final_norm_graph(struct ggml_context *      ctx,
                                        const ModelConfig &        cfg,
                                        const struct ggml_tensor * output_norm,
                                        int                        n_tokens);

// Phase 2 split Stage 1: Attention/SSM + KV/SSM update + FFN RMSNorm + MoE Router + Optional Shared Expert
struct PreMoEGraphIO {
    struct ggml_tensor * H_in            = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_tensor * pos_ids         = nullptr; // [n_tokens] (I32, attn layers)
    struct ggml_tensor * kq_mask         = nullptr; // [n_total, n_tokens] (F32, attn layers)
    struct ggml_tensor * H_base          = nullptr; // [d_model, n_tokens] (F32): H_mid (+ shared_expert)
    struct ggml_tensor * ffn_in          = nullptr; // [d_model, n_tokens] (F32): normalized FFN input
    struct ggml_tensor * selected_ids    = nullptr; // [K, n_tokens] (I32, contiguous)
    struct ggml_tensor * routing_weights = nullptr; // [1, K, n_tokens] (F32, contiguous)
    struct ggml_cgraph * graph           = nullptr;
};

PreMoEGraphIO build_layer_pre_moe_graph(struct ggml_context *      ctx,
                                        const ModelConfig &        cfg,
                                        const LayerWeights &       w,
                                        const struct ggml_tensor * rope_freqs,
                                        KVCache &                  kv,
                                        RecurrentStateCache *      recurrent_cache,
                                        int                        layer_idx,
                                        int                        n_tokens,
                                        int                        n_past,
                                        bool                       use_swiglu);

// Phase 2 split Stage 2: Stateless indexed routed-expert SwiGLU + canonical reduction
// Works identically over host mmap banks (HOST_CPU) or bounded GPU slot banks (GPU_CACHE waves).
struct RoutedExpertsGraphIO {
    struct ggml_tensor * ffn_in          = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_tensor * expert_ids      = nullptr; // [k_len, n_tokens] (I32)
    struct ggml_tensor * routing_weights = nullptr; // [1, k_len, n_tokens] (F32)
    struct ggml_tensor * moe_out         = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_cgraph * graph           = nullptr;
};

RoutedExpertsGraphIO build_routed_experts_graph(struct ggml_context *      ctx,
                                                const ModelConfig &        cfg,
                                                const struct ggml_tensor * gate_bank,
                                                const struct ggml_tensor * up_bank,
                                                const struct ggml_tensor * down_bank,
                                                int                        k_len,
                                                int                        n_tokens,
                                                bool                       use_swiglu);

// Options for multi-layer fused graph construction (used by GPU backends: CUDA, Vulkan, Metal)
struct FusedGraphOptions {
    bool use_flash_attn   = false; // Use ggml_flash_attn_ext (eliminates V transpose + KQ buffer)
    bool use_swiglu       = false; // Use fused ggml_swiglu_split instead of silu + mul
    bool use_set_rows     = false; // Write KV via ggml_set_rows (RoPE+KV fusion + CUDA Graph invariance)
    bool apply_final_norm = false; // Fuse output_norm RMSNorm at the tail of the graph
    int  pad_kv_stride    = 0;     // Pad FlashAttention KV read length to multiple (e.g. 256 for CUDA fast path)
};

// Build a single computation graph chaining consecutive layers [0 .. layers.size()-1]
// (Standard Attention, Gated Attention, and/or Gated DeltaNet SSM + optional final RMSNorm).
// When n_tokens == 1 and unpadded, io.kq_mask is nullptr.
// Otherwise io.kq_mask has width n_kv_read and type GGML_TYPE_F16 (if use_flash_attn) or F32.
LayerGraphIO build_fused_layers_graph(struct ggml_context *                     ctx,
                                      const ModelConfig &                       cfg,
                                      const std::vector<const LayerWeights *> & layers,
                                      const struct ggml_tensor *                rope_freqs,
                                      const struct ggml_tensor *                output_norm,
                                      KVCache &                                 kv,
                                      RecurrentStateCache *                     recurrent_cache,
                                      int                                       n_tokens,
                                      int                                       n_past,
                                      const FusedGraphOptions &                 opts);

} // namespace reasoner
} // namespace opengp
