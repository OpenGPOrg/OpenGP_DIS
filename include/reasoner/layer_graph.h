#pragma once

#include "ggml.h"
#include "reasoner/model_config.h"
#include "reasoner/weight_store.h"
#include "reasoner/kv_cache.h"
#include "reasoner/recurrent_cache.h"

#include <utility>
#include <vector>

namespace opengp {
namespace reasoner {

struct LayerGraphIO {
    struct ggml_tensor * H_in        = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_tensor * pos_ids     = nullptr; // [n_tokens] (I32)
    struct ggml_tensor * kv_row_idx  = nullptr; // [n_tokens] (I64, optional: populated when use_set_rows=true)
    struct ggml_tensor * kq_mask     = nullptr; // [n_kv_read, n_tokens] (F32 or F16, global causal mask)
    struct ggml_tensor * kq_mask_swa = nullptr; // [n_kv_read, n_tokens] (F32 or F16, sliding-window causal mask)
    struct ggml_tensor * H_out       = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_cgraph * graph       = nullptr;
#ifdef OPENGP_ENABLE_DIAGNOSTICS
    // Optional post-layer residual output tensors (global_layer_idx, tensor) marked ggml_set_output()
    std::vector<std::pair<int, struct ggml_tensor *>> captured_layers;
#endif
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
                               int                        n_past,
                               int                        global_layer_idx = -1);

// Options for optimized/fused graph construction (used by GPU backends: CUDA, Vulkan, Metal)
struct FusedGraphOptions {
    bool use_flash_attn      = false; // Use ggml_flash_attn_ext (eliminates V transpose + KQ buffer)
    bool use_swiglu          = false; // Use fused ggml_swiglu_split / ggml_geglu_split
    bool use_set_rows        = false; // Write KV via ggml_set_rows (RoPE+KV fusion + CUDA Graph invariance)
    bool apply_final_norm    = false; // Fuse output_norm RMSNorm at the tail of the graph
    int  pad_kv_stride       = 0;     // Pad FlashAttention KV read length to multiple (e.g. 256 for CUDA fast path)
    int  global_layer_offset = 0;     // layer_range.start for per-layer SWA/head_dim lookup on sliced stages
#ifdef OPENGP_ENABLE_DIAGNOSTICS
    std::vector<int> capture_global_layers; // Optional global layer indices to expose via ggml_set_output()
#endif
};

// Build final RMSNorm graph (output_norm.weight) applied to residual stream H_{L}
struct FinalNormGraphIO {
    struct ggml_tensor * H_in  = nullptr; // [d_model, n_tokens] (F32, null if ext_H_in provided)
    struct ggml_tensor * H_out = nullptr; // [d_model, n_tokens] (F32)
    struct ggml_cgraph * graph = nullptr;
};

FinalNormGraphIO build_final_norm_graph(struct ggml_context *      ctx,
                                        const ModelConfig &        cfg,
                                        const struct ggml_tensor * output_norm,
                                        int                        n_tokens,
                                        struct ggml_tensor *       ext_H_in = nullptr);

// Optional persistent device tensors to keep activations on GPU across Stage 1 <-> Stage 2
struct PreMoEExternalIO {
    struct ggml_tensor * H_in       = nullptr; // [d_model, n_tokens] (F32) external GPU view
    struct ggml_tensor * pos_ids    = nullptr; // [n_tokens] (I32) external GPU view
    struct ggml_tensor * kv_row_idx = nullptr; // [n_tokens] (I64) external GPU view (when use_set_rows)
    struct ggml_tensor * kq_mask    = nullptr; // [n_kv_read, n_tokens] (F16 or F32) external GPU view
    struct ggml_tensor * H_base_dst = nullptr; // [d_model, n_tokens] (F32) persistent GPU dst (H_mid+sh_out, or cur_mlp for dual-branch MoE)
    struct ggml_tensor * H_mid_dst  = nullptr; // [d_model, n_tokens] (F32) optional persistent GPU dst (residual H_mid for dual-branch MoE)
    struct ggml_tensor * ffn_in_dst = nullptr; // [d_model, n_tokens] (F32) persistent GPU dst
    struct ggml_tensor * w_dst      = nullptr; // [1, K, n_tokens] (F32) persistent GPU dst
};

// Phase 2 split Stage 1: Attention/SSM + KV/SSM update + FFN RMSNorm + MoE Router + Optional Shared/Parallel MLP
struct PreMoEGraphIO {
    struct ggml_tensor * H_in            = nullptr; // [d_model, n_tokens] (F32, null if ext->H_in)
    struct ggml_tensor * pos_ids         = nullptr; // [n_tokens] (I32, null if SSM or ext->pos_ids)
    struct ggml_tensor * kv_row_idx      = nullptr; // [n_tokens] (I64, null if !use_set_rows or ext->kv_row_idx)
    struct ggml_tensor * kq_mask         = nullptr; // [n_kv_read, n_tokens] (F16/F32, null if unmasked or ext->kq_mask)
    struct ggml_tensor * H_base          = nullptr; // [d_model, n_tokens] (F32, null if ext->H_base_dst)
    struct ggml_tensor * H_mid           = nullptr; // [d_model, n_tokens] (F32, populated only for dual-branch MoE when !ext->H_mid_dst)
    struct ggml_tensor * ffn_in          = nullptr; // [d_model, n_tokens] (F32, null if ext->ffn_in_dst)
    struct ggml_tensor * selected_ids    = nullptr; // [K, n_tokens] (I32, contiguous non-view output)
    struct ggml_tensor * routing_weights = nullptr; // [1, K, n_tokens] (F32, null if ext->w_dst)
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
                                        const FusedGraphOptions &  opts,
                                        const PreMoEExternalIO *   ext = nullptr);

// Optional persistent device tensors for zero-bounce Stage 2 routed-expert GPU execution
struct RoutedExpertsExternalIO {
    struct ggml_tensor *       ffn_in          = nullptr; // [d_model, n_tokens] (F32) external GPU view
    struct ggml_tensor *       weights         = nullptr; // [1, k_len, n_tokens] (F32) external GPU view
    struct ggml_tensor *       H_base          = nullptr; // [d_model, n_tokens] (F32) external GPU view (H_mid+sh_out, or cur_mlp for dual-branch)
    struct ggml_tensor *       H_mid           = nullptr; // [d_model, n_tokens] (F32) optional GPU residual H_mid (dual-branch Gemma 4 MoE)
    const struct ggml_tensor * ffn_post_norm_2 = nullptr; // [d_model] optional post-MoE norm (Gemma 4 MoE)
    const struct ggml_tensor * ffn_post_norm   = nullptr; // [d_model] optional combined post-FFN norm (Gemma 4 MoE)
    const struct ggml_tensor * layer_out_scale = nullptr; // [1] optional layer output scalar (Gemma 4)
    struct ggml_tensor *       H_out_dst       = nullptr; // [d_model, n_tokens] (F32) persistent GPU dst (next layer H_in)
};

// Phase 2 split Stage 2: Stateless indexed routed-expert SwiGLU + canonical reduction
// Works identically over host mmap banks (HOST_CPU) or bounded GPU slot banks (GPU_CACHE waves).
struct RoutedExpertsGraphIO {
    struct ggml_tensor * ffn_in          = nullptr; // [d_model, n_tokens] (F32, null if ext->ffn_in)
    struct ggml_tensor * expert_ids      = nullptr; // [k_len, n_tokens] (I32)
    struct ggml_tensor * routing_weights = nullptr; // [1, k_len, n_tokens] (F32, null if ext->weights)
    struct ggml_tensor * moe_out         = nullptr; // [d_model, n_tokens] (F32, null if ext->H_out_dst)
    struct ggml_cgraph * graph           = nullptr;
};

// Routed expert bank view (supports either fused gate_up or separate gate + up banks)
struct ExpertBankView {
    const struct ggml_tensor * gate_up = nullptr; // [d_model, 2*d_ff_exp, N] (fused, optional)
    const struct ggml_tensor * gate    = nullptr; // [d_model, d_ff_exp, N]   (split)
    const struct ggml_tensor * up      = nullptr; // [d_model, d_ff_exp, N]   (split)
    const struct ggml_tensor * down    = nullptr; // [d_ff_exp, d_model, N]
};

RoutedExpertsGraphIO build_routed_experts_graph(struct ggml_context *           ctx,
                                                const ModelConfig &             cfg,
                                                const ExpertBankView &          banks,
                                                int                             k_len,
                                                int                             n_tokens,
                                                bool                            use_swiglu,
                                                const RoutedExpertsExternalIO * ext = nullptr);

// Single dense layer (Attention or SSM + dense SwiGLU) reading/writing persistent GPU ping-pong views
// (supports mixed dense + sparse MoE architectures without bouncing activations through host RAM)
struct ggml_cgraph * build_dense_layer_ext_graph(struct ggml_context *      ctx,
                                                 const ModelConfig &        cfg,
                                                 const LayerWeights &       w,
                                                 const struct ggml_tensor * rope_freqs,
                                                 KVCache &                  kv,
                                                 RecurrentStateCache *      recurrent_cache,
                                                 int                        layer_idx,
                                                 int                        n_tokens,
                                                 int                        n_past,
                                                 const FusedGraphOptions &  opts,
                                                 struct ggml_tensor *       ext_H_in,
                                                 struct ggml_tensor *       ext_pos_ids,
                                                 struct ggml_tensor *       ext_kv_row_idx,
                                                 struct ggml_tensor *       ext_kq_mask,
                                                 struct ggml_tensor *       ext_H_out_dst);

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
