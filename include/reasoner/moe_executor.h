#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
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
//   - MoEExecutionMode::GPU_CACHE (bounded per-layout LRU slot pools + wave execution)
//   - MoEExecutionMode::HOST_CPU  (0-VRAM zero-copy mmap expert execution on CPU threadpool)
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

    // Preflight op support for both Stage-1 (pre-MoE) and Stage-2 (routed experts) graphs
    bool preflight(const ModelConfig &   cfg,
                   const WeightStore &   weights,
                   ggml_backend_t        primary_backend,
                   KVCache &             kv,
                   RecurrentStateCache * recurrent_cache,
                   bool                  use_swiglu,
                   int                   max_probe_tokens,
                   std::string &         unsupported_desc) const;

    // Execute one constrained sparse MoE layer [local_layer_idx]
    bool forward_layer(int                        local_layer_idx,
                       const ModelConfig &        cfg,
                       const LayerWeights &       active_w,
                       const LayerWeights &       host_w,
                       const struct ggml_tensor * rope_freqs,
                       KVCache &                  kv,
                       RecurrentStateCache *      recurrent_cache,
                       ggml_backend_t             primary_backend,
                       ggml_gallocr_t             primary_gallocr,
                       bool                       use_swiglu,
                       const float *              H_in,
                       const int32_t *            pos_ids,
                       const float *              kq_mask,
                       size_t                     n_tokens,
                       size_t                     n_past,
                       float *                    H_out,
                       size_t &                   peak_scratch_bytes);

private:
    bool init_cpu_expert_backend(int n_threads);

    bool             active_      = false;
    MoEExecutionMode active_mode_ = MoEExecutionMode::RESIDENT;

    // Used when active_mode_ == GPU_CACHE
    MoEExpertCache cache_;

    // Used when active_mode_ == HOST_CPU (persistent across tokens; 0 per-layer setup overhead)
    ggml_backend_t           cpu_backend_    = nullptr;
    struct ggml_threadpool * cpu_threadpool_ = nullptr;
    ggml_gallocr_t           cpu_gallocr_    = nullptr;
    int                      cpu_threads_    = 1;

    // Reusable host staging vectors (avoid per-layer/per-token heap churn)
    std::vector<float>   h_base_buf_;
    std::vector<float>   ffn_in_buf_;
    std::vector<int32_t> ids_buf_;
    std::vector<float>   weights_buf_;
    std::vector<float>   moe_accum_buf_;
    std::vector<float>   wave_ffn_in_;
    std::vector<float>   wave_weights_;
    std::vector<float>   wave_out_buf_;
    std::vector<int32_t> wave_slot_ids_;
    std::vector<MoEWave> waves_;
};

} // namespace reasoner
} // namespace opengp
