#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "reasoner/weight_store.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace opengp {
namespace reasoner {

// Distinct routed-expert tensor signature (supports mixed quantizations & fused/split gate+up across layers)
struct ExpertLayoutKey {
    int64_t        d_model       = 0;
    int64_t        d_ff_exp      = 0;
    bool           fused_gate_up = false; // True when layer uses fused ffn_gate_up_exps [d_model, 2*d_ff_exp, E]
    enum ggml_type type_gate     = GGML_TYPE_COUNT; // gate_exps or fused gate_up_exps
    enum ggml_type type_up       = GGML_TYPE_COUNT; // up_exps (GGML_TYPE_COUNT when fused_gate_up)
    enum ggml_type type_down     = GGML_TYPE_COUNT;

    bool operator==(const ExpertLayoutKey & o) const {
        return d_model == o.d_model && d_ff_exp == o.d_ff_exp &&
               fused_gate_up == o.fused_gate_up &&
               type_gate == o.type_gate && type_up == o.type_up && type_down == o.type_down;
    }
};

struct MoECachePoolSummary {
    size_t n_layers      = 0;
    int    n_slots       = 0;
    size_t max_experts   = 0;
    size_t vram_bytes    = 0;
    bool   fused_gate_up = false;
};

struct MoECacheStats {
    uint64_t hits              = 0;
    uint64_t misses            = 0;
    uint64_t evictions         = 0;
    uint64_t waves             = 0;
    uint64_t bytes_uploaded    = 0;
    uint64_t cpu_bypass_layers = 0;
    size_t   prewarmed_layers  = 0;
    size_t   prewarmed_experts = 0;
    size_t   total_slots       = 0;
    size_t   total_experts     = 0;
    size_t   num_pools         = 0;
    size_t   vram_bytes        = 0;
    std::vector<MoECachePoolSummary> pools;
};

// One bounded execution wave guaranteed to touch <= pool.n_slots unique experts
// with strictly valid, duplicate-free slot IDs for every token in the wave.
struct MoEWave {
    int                  k_start = 0; // Inclusive top-k slot offset [0 .. K)
    int                  k_len   = 0; // Number of top-k slots in this wave (1 <= k_len <= min(K, n_slots))
    std::vector<int>     token_indices;   // Subset of [0 .. T-1] processed in this wave
    std::vector<int32_t> unique_experts;  // Distinct model expert IDs needed by this wave (<= n_slots)
    std::vector<int32_t> model_ids;       // [k_len * token_indices.size()] model expert IDs (token-major)
};

// Fixed-address per-layout-signature LRU expert slot cache on any GGML backend
class MoEExpertCache {
public:
    MoEExpertCache();
    ~MoEExpertCache();

    MoEExpertCache(const MoEExpertCache &) = delete;
    MoEExpertCache & operator=(const MoEExpertCache &) = delete;

    // Allocate bounded slot pools across constrained sparse MoE layers in `host_layers`.
    // Returns false cleanly (leaving 0 allocations) if budget cannot admit `min_slots_per_pool`.
    bool init(const std::vector<LayerWeights> & host_layers,
              const std::vector<bool> &         layer_constrained,
              ggml_backend_t                    backend,
              size_t                            budget_bytes,
              int                               forced_slots_per_pool = 0,
              int                               min_slots_per_pool    = 1);

    void release();
    bool is_initialized() const { return initialized_; }

    int    pool_index_for_layer(int local_layer_idx) const;
    int    slots_for_layer(int local_layer_idx) const;
    size_t slot_bytes_for_layer(int local_layer_idx) const;
    size_t vram_bytes() const { return stats_.vram_bytes; }

    // Pre-populate as many complete leading MoE layers as fit in each pool's allocated slots
    // using contiguous bulk H2D transfers (0 extra VRAM, 0 extra host RAM, monotonic file reads).
    bool prewarm(const std::vector<LayerWeights> & host_layers,
                 const std::vector<bool> &         layer_constrained,
                 ggml_backend_t                    backend);

    // Read-only O(K*T) lookup counting distinct selected experts and cache misses for a layer.
    bool count_misses(int             local_layer_idx,
                      const int32_t * selected_ids,
                      int             k_used,
                      int             n_tokens,
                      int             n_experts,
                      size_t &        out_unique,
                      size_t &        out_misses) const;

    // Partition [K, T] model expert selections into bounded waves fitting in the layer's pool.
    bool plan_waves(int                  local_layer_idx,
                    const int32_t *      selected_ids,
                    int                  k_used,
                    int                  n_tokens,
                    int                  n_experts,
                    std::vector<MoEWave> & out_waves) const;

    // Pin hits, fence before any eviction, atomically upload misses for `wave`, and emit
    // remapped slot IDs [wave.k_len * wave.token_indices.size()] in [0 .. n_slots - 1].
    bool prepare_wave(ggml_backend_t         backend,
                      int                    local_layer_idx,
                      const LayerWeights &   host_layer,
                      const MoEWave &        wave,
                      std::vector<int32_t> & out_slot_ids);

    // Fixed-address slot bank tensors for `local_layer_idx` (stable for lifetime of cache)
    struct BankTensors {
        struct ggml_tensor * gate_up = nullptr; // [d_model, 2*d_ff_exp, n_slots] when fused_gate_up
        struct ggml_tensor * gate    = nullptr; // [d_model, d_ff_exp, n_slots]   when split
        struct ggml_tensor * up      = nullptr; // [d_model, d_ff_exp, n_slots]   when split
        struct ggml_tensor * down    = nullptr; // [d_ff_exp, d_model, n_slots]
        int                  n_slots = 0;

        bool valid() const {
            return down != nullptr && n_slots > 0 &&
                   (gate_up != nullptr || (gate != nullptr && up != nullptr));
        }
    };
    BankTensors get_bank_for_layer(int local_layer_idx) const;

    const MoECacheStats & get_stats() const { return stats_; }
    void record_cpu_bypass() { stats_.cpu_bypass_layers++; }
    void reset_stats() {
        stats_.hits              = 0;
        stats_.misses            = 0;
        stats_.evictions         = 0;
        stats_.waves             = 0;
        stats_.bytes_uploaded    = 0;
        stats_.cpu_bypass_layers = 0;
    }

private:
    struct SlotEntry {
        int      local_layer = -1;
        int32_t  expert_id   = -1;
        bool     valid       = false;
        bool     pinned      = false;
        uint64_t last_use    = 0;
    };

    struct LayoutPool {
        ExpertLayoutKey              key;
        int                          n_slots     = 0;
        size_t                       slot_bytes  = 0; // Unaligned sum of 3 expert slices
        struct ggml_context *        ctx          = nullptr;
        ggml_backend_buffer_t        buf          = nullptr;
        struct ggml_tensor *         gate_up_bank = nullptr;
        struct ggml_tensor *         gate_bank    = nullptr;
        struct ggml_tensor *         up_bank      = nullptr;
        struct ggml_tensor *         down_bank    = nullptr;
        std::vector<SlotEntry>       slots;
        std::vector<int32_t>         free_slots; // O(1) free-slot stack (ascending slots popped from back)
        std::unordered_map<uint64_t, int32_t> key_to_slot;
        uint64_t                     clock       = 0;
    };

    static uint64_t make_slot_key(int local_layer, int32_t expert_id) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(local_layer)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert_id));
    }

    bool                    initialized_ = false;
    std::vector<LayoutPool> pools_;
    std::vector<int>        layer_to_pool_;
    MoECacheStats           stats_;
};

} // namespace reasoner
} // namespace opengp
