#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "reasoner/backend_selector.h"
#include "reasoner/kv_cache.h"
#include "reasoner/layer_graph.h"
#include "reasoner/model_config.h"
#include "reasoner/moe_expert_cache.h"
#include "reasoner/recurrent_cache.h"
#include "reasoner/weight_store.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace opengp {
namespace reasoner {

// Executes constrained sparse MoE blocks using Stage-1 (fixed resident weights + router)
// followed by Stage-2 routed expert execution via either:
//   - MoEExecutionMode::GPU_CACHE (bounded per-layout LRU slot pools + zero-bounce GPU handoff)
//   - MoEExecutionMode::HOST_CPU  (0-VRAM zero-copy mmap expert execution on CPU threadpool)
// Architecture-agnostic across Standard Attention, Gated Attention, and Gated DeltaNet SSM
// (supports Qwen2-MoE, Qwen3-MoE, Qwen3.5-MoE, Qwen4-MoE, and mixed dense+MoE blocks).
class ConstrainedMoEExecutor {
public:
    ConstrainedMoEExecutor();
    ~ConstrainedMoEExecutor();

    ConstrainedMoEExecutor(const ConstrainedMoEExecutor &) = delete;
    ConstrainedMoEExecutor & operator=(const ConstrainedMoEExecutor &) = delete;

    bool init(const ModelConfig &      cfg,
              const WeightStore &      weights,
              ggml_backend_t           primary_backend,
              bool                     is_gpu,
              const ReasoningOptions & opts,
              int                      cpu_threads);

    void release();

    bool is_active() const { return active_; }
    MoEExecutionMode get_active_mode() const { return active_mode_; }
    const MoECacheStats & get_cache_stats() const { return cache_.get_stats(); }
    void reset_cache_stats() { cache_.reset_stats(); }

    bool is_flash_attn_active() const { return stage1_opts_.use_flash_attn; }
    bool is_swiglu_active() const { return stage1_opts_.use_swiglu || use_swiglu_experts_; }
    bool is_set_rows_active() const { return stage1_opts_.use_set_rows; }

    // Probe backend support for FlashAttention (with 256/64 KV stride padding), fused SwiGLU,
    // and ggml_set_rows on both Stage-1 and Stage-2 constrained graphs.
    void probe_ops(const ModelConfig &   cfg,
                   const WeightStore &   weights,
                   ggml_backend_t        primary_backend,
                   GpuBackendKind        backend_kind,
                   KVCache &             kv,
                   RecurrentStateCache * recurrent_cache,
                   int                   max_probe_tokens);

    // Preflight op support for both Stage-1 (pre-MoE) and Stage-2 (routed experts) graphs
    bool preflight(const ModelConfig &   cfg,
                   const WeightStore &   weights,
                   ggml_backend_t        primary_backend,
                   KVCache &             kv,
                   RecurrentStateCache * recurrent_cache,
                   int                   max_probe_tokens,
                   std::string &         unsupported_desc) const;

    // Execute all owned layers [0 .. n_local) (+ optional final RMSNorm) keeping hidden states,
    // FFN inputs, and routing weights resident on GPU across layers & Stage 1 <-> Stage 2.
    bool forward_batch(const ModelConfig &   cfg,
                       WeightStore &         weights,
                       KVCache &             kv,
                       RecurrentStateCache * recurrent_cache,
                       ggml_backend_t        primary_backend,
                       ggml_gallocr_t        primary_gallocr,
                       bool                  need_final_norm,
                       const float *         H_0,
                       const int32_t *       pos_ids,
                       size_t                n_tokens,
                       size_t                n_past,
                       float *               H_out,
                       size_t &              peak_scratch_bytes);

    // Execute a single constrained sparse MoE layer (host-IO entry point for forward_layer())
    bool forward_layer(int                        local_layer_idx,
                       const ModelConfig &        cfg,
                       const LayerWeights &       active_w,
                       const LayerWeights &       host_w,
                       const struct ggml_tensor * rope_freqs,
                       KVCache &                  kv,
                       RecurrentStateCache *      recurrent_cache,
                       ggml_backend_t             primary_backend,
                       ggml_gallocr_t             primary_gallocr,
                       const float *              H_in,
                       const int32_t *            pos_ids,
                       const float *              kq_mask,
                       size_t                     n_tokens,
                       size_t                     n_past,
                       float *                    H_out,
                       size_t &                   peak_scratch_bytes);

private:
    bool init_cpu_expert_backend(int n_threads);
    bool ensure_cpu_expert_backend();
    void release_handoff_buffers();
    bool ensure_handoff_buffers(ggml_backend_t primary_backend,
                                int64_t        d_model,
                                int64_t        k_used,
                                size_t         n_tokens,
                                size_t         n_kv_read,
                                size_t         kv_capacity,
                                enum ggml_type mask_type,
                                bool           need_swa_mask,
                                bool           need_h_mid);

    bool run_stage2_host_cpu(int                  local_layer_idx,
                             const ModelConfig &  cfg,
                             const LayerWeights & host_w,
                             size_t               n_tokens,
                             float *              H_out);

    bool run_stage2_gpu_cache_multiwave(int                  local_layer_idx,
                                        const ModelConfig &  cfg,
                                        const LayerWeights & host_w,
                                        ggml_backend_t       primary_backend,
                                        ggml_gallocr_t       primary_gallocr,
                                        size_t               n_tokens,
                                        float *              H_out,
                                        size_t &             peak_scratch_bytes);

    bool              active_             = false;
    bool              is_gpu_             = false;
    int               cpu_threads_req_    = 0;
    MoEExecutionMode  active_mode_        = MoEExecutionMode::RESIDENT;
    FusedGraphOptions stage1_opts_;
    bool              use_swiglu_experts_ = false;
    int               layer_start_        = 0;
    bool              has_swa_            = false;
    bool              has_dual_branch_    = false;

    // Used when active_mode_ == GPU_CACHE
    MoEExpertCache cache_;

    // Used when active_mode_ == HOST_CPU (persistent across tokens; 0 per-layer setup overhead)
    ggml_backend_t           cpu_backend_    = nullptr;
    struct ggml_threadpool * cpu_threadpool_ = nullptr;
    ggml_gallocr_t           cpu_gallocr_    = nullptr;
    int                      cpu_threads_    = 1;

    // Persistent device handoff buffers (eliminates Stage 1 <-> Stage 2 and inter-layer PCIe bounces)
    struct ggml_context * handoff_ctx_        = nullptr;
    ggml_backend_buffer_t handoff_buf_        = nullptr;
    struct ggml_tensor *  dev_h_a_            = nullptr; // [d_model, cap_tok] (F32)
    struct ggml_tensor *  dev_h_b_            = nullptr; // [d_model, cap_tok] (F32)
    struct ggml_tensor *  dev_h_base_         = nullptr; // [d_model, cap_tok] (F32)
    struct ggml_tensor *  dev_h_mid_          = nullptr; // [d_model, cap_tok] (F32, optional dual-branch Gemma 4 MoE)
    struct ggml_tensor *  dev_ffn_in_         = nullptr; // [d_model, cap_tok] (F32)
    struct ggml_tensor *  dev_weights_        = nullptr; // [1, k_used, cap_tok] (F32)
    struct ggml_tensor *  dev_pos_ids_        = nullptr; // [cap_tok] (I32)
    struct ggml_tensor *  dev_kv_row_idx_     = nullptr; // [cap_tok] (I64)
    struct ggml_tensor *  dev_kq_mask_        = nullptr; // [cap_kv * cap_tok] flat (F16 or F32)
    struct ggml_tensor *  dev_kq_mask_swa_    = nullptr; // [cap_kv * cap_tok] flat (F16 or F32, optional SWA)
    size_t                handoff_cap_tokens_ = 0;
    size_t                handoff_cap_kv_     = 0;
    enum ggml_type        handoff_mask_type_  = GGML_TYPE_F32;
    size_t                warmed_tokens_      = 0; // Sync before gallocr_alloc when shape grows across layers
    size_t                warmed_kv_          = 0;
    bool                  warmed_decode_      = false; // Also sync on first T=1 decode step (CUDA VMM safety)

    // Reusable host staging vectors (avoid per-layer/per-token heap churn)
    std::vector<int32_t>     pos_ids_buf_;
    std::vector<int64_t>     kv_row_idx_buf_;
    std::vector<ggml_fp16_t> mask_f16_buf_;
    std::vector<float>       mask_f32_buf_;
    std::vector<ggml_fp16_t> mask_swa_f16_buf_;
    std::vector<float>       mask_swa_f32_buf_;
    std::vector<float>       h_base_buf_;
    std::vector<float>       h_mid_buf_;
    std::vector<float>       ffn_in_buf_;
    std::vector<int32_t>     ids_buf_;
    std::vector<float>       weights_buf_;
    std::vector<float>       moe_accum_buf_;
    std::vector<float>       h_out_tmp_;
    std::vector<float>       wave_ffn_in_;
    std::vector<float>       wave_weights_;
    std::vector<float>       wave_out_buf_;
    std::vector<int32_t>     wave_slot_ids_;
    std::vector<MoEWave>     waves_;
};

} // namespace reasoner
} // namespace opengp
