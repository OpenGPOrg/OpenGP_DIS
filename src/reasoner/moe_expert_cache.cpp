#include "reasoner/moe_expert_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace opengp {
namespace reasoner {

namespace {

size_t pad_up(size_t val, size_t align) {
    if (align == 0) return val;
    return ((val + align - 1) / align) * align;
}

ExpertLayoutKey layout_key_of(const LayerWeights & lw) {
    ExpertLayoutKey k;
    if (lw.ffn_gate_up_exps) {
        k.d_model       = lw.ffn_gate_up_exps->ne[0];
        k.d_ff_exp      = lw.ffn_gate_up_exps->ne[1] / 2;
        k.fused_gate_up = true;
        k.type_gate     = lw.ffn_gate_up_exps->type;
        k.type_up       = GGML_TYPE_COUNT;
        k.type_down     = lw.ffn_down_exps->type;
    } else {
        k.d_model       = lw.ffn_gate_exps->ne[0];
        k.d_ff_exp      = lw.ffn_gate_exps->ne[1];
        k.fused_gate_up = false;
        k.type_gate     = lw.ffn_gate_exps->type;
        k.type_up       = lw.ffn_up_exps->type;
        k.type_down     = lw.ffn_down_exps->type;
    }
    return k;
}

size_t exact_pool_alloc_bytes(ggml_backend_buffer_type_t buft,
                              const ExpertLayoutKey &    key,
                              int                        n_slots) {
    const size_t align = ggml_backend_buft_get_alignment(buft);
    const size_t meta_bytes = ggml_tensor_overhead() * 4 + 1024;
    struct ggml_context * tmp = ggml_init({ meta_bytes, nullptr, true });
    if (!tmp) return std::numeric_limits<size_t>::max();

    size_t total = align;
    if (key.fused_gate_up) {
        struct ggml_tensor * gu = ggml_new_tensor_3d(tmp, key.type_gate, key.d_model,  key.d_ff_exp * 2, n_slots);
        struct ggml_tensor * d  = ggml_new_tensor_3d(tmp, key.type_down, key.d_ff_exp, key.d_model,      n_slots);
        total += pad_up(ggml_backend_buft_get_alloc_size(buft, gu), align);
        total += pad_up(ggml_backend_buft_get_alloc_size(buft, d),  align);
    } else {
        struct ggml_tensor * g = ggml_new_tensor_3d(tmp, key.type_gate, key.d_model,  key.d_ff_exp, n_slots);
        struct ggml_tensor * u = ggml_new_tensor_3d(tmp, key.type_up,   key.d_model,  key.d_ff_exp, n_slots);
        struct ggml_tensor * d = ggml_new_tensor_3d(tmp, key.type_down, key.d_ff_exp, key.d_model,  n_slots);
        total += pad_up(ggml_backend_buft_get_alloc_size(buft, g), align);
        total += pad_up(ggml_backend_buft_get_alloc_size(buft, u), align);
        total += pad_up(ggml_backend_buft_get_alloc_size(buft, d), align);
    }
    ggml_free(tmp);
    return total;
}

void prefetch_expert_range(const struct ggml_tensor * src_bank, int32_t src_expert_start, int32_t count) {
#ifdef __linux__
    if (!src_bank || !src_bank->data || count <= 0 || src_expert_start < 0) return;
    if (src_expert_start > src_bank->ne[2] || count > src_bank->ne[2] - src_expert_start) return;
    if (!ggml_is_contiguous(src_bank)) return;
    const size_t src_total = ggml_nbytes(src_bank);
    const size_t slice_sz  = src_bank->nb[2];
    if (slice_sz == 0) return;
    const size_t src_off   = static_cast<size_t>(src_expert_start) * slice_sz;
    const size_t range_sz  = static_cast<size_t>(count) * slice_sz;
    if (src_off > src_total || range_sz > src_total - src_off) return;

    static const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t addr        = reinterpret_cast<uintptr_t>(src_bank->data) + src_off;
    const uintptr_t aligned     = addr & ~(page_sz - 1);
    const size_t    len         = range_sz + static_cast<size_t>(addr - aligned);
    (void) madvise(reinterpret_cast<void *>(aligned), len, MADV_WILLNEED);
#else
    (void) src_bank;
    (void) src_expert_start;
    (void) count;
#endif
}

void prefetch_expert_slice(const struct ggml_tensor * src_bank, int32_t src_expert) {
    prefetch_expert_range(src_bank, src_expert, 1);
}

bool upload_expert_range(struct ggml_tensor *       dst_bank,
                         int                        dst_slot_start,
                         const struct ggml_tensor * src_bank,
                         int32_t                    src_expert_start,
                         int32_t                    count,
                         size_t &                   out_bytes) {
    if (!dst_bank || !src_bank || !src_bank->data || count <= 0) return false;
    if (dst_slot_start < 0 || dst_slot_start > dst_bank->ne[2] || count > dst_bank->ne[2] - dst_slot_start) return false;
    if (src_expert_start < 0 || src_expert_start > src_bank->ne[2] || count > src_bank->ne[2] - src_expert_start) return false;
    if (dst_bank->type != src_bank->type ||
        dst_bank->ne[0] != src_bank->ne[0] ||
        dst_bank->ne[1] != src_bank->ne[1]) {
        return false;
    }
    if (!ggml_is_contiguous(dst_bank) || !ggml_is_contiguous(src_bank)) return false;

    const size_t src_total = ggml_nbytes(src_bank);
    const size_t dst_total = ggml_nbytes(dst_bank);
    const size_t slice_sz  = src_bank->nb[2];
    if (slice_sz == 0 || dst_bank->nb[2] != slice_sz) return false;

    const size_t src_off   = static_cast<size_t>(src_expert_start) * slice_sz;
    const size_t dst_off   = static_cast<size_t>(dst_slot_start) * slice_sz;
    const size_t range_sz  = static_cast<size_t>(count) * slice_sz;
    if (src_off > src_total || range_sz > src_total - src_off) return false;
    if (dst_off > dst_total || range_sz > dst_total - dst_off) return false;

    prefetch_expert_range(src_bank, src_expert_start, count);
    const uint8_t * src_ptr = static_cast<const uint8_t *>(src_bank->data) + src_off;
    ggml_backend_tensor_set(dst_bank, src_ptr, dst_off, range_sz);
    out_bytes = range_sz;
    return true;
}

bool upload_expert_slice(ggml_backend_t             backend,
                         struct ggml_tensor *       dst_bank,
                         int                        dst_slot,
                         const struct ggml_tensor * src_bank,
                         int32_t                    src_expert,
                         size_t &                   out_bytes) {
    if (!backend || !dst_bank || !src_bank || !src_bank->data) return false;
    if (dst_slot < 0 || dst_slot >= dst_bank->ne[2]) return false;
    if (src_expert < 0 || src_expert >= src_bank->ne[2]) return false;
    if (dst_bank->type != src_bank->type ||
        dst_bank->ne[0] != src_bank->ne[0] ||
        dst_bank->ne[1] != src_bank->ne[1]) {
        return false;
    }
    if (!ggml_is_contiguous(dst_bank) || !ggml_is_contiguous(src_bank)) return false;

    const size_t src_total = ggml_nbytes(src_bank);
    const size_t dst_total = ggml_nbytes(dst_bank);
    const size_t slice_sz  = src_bank->nb[2];
    if (slice_sz == 0 || dst_bank->nb[2] != slice_sz) return false;

    const size_t src_off = static_cast<size_t>(src_expert) * slice_sz;
    const size_t dst_off = static_cast<size_t>(dst_slot) * slice_sz;
    if (src_off > src_total || slice_sz > src_total - src_off) return false;
    if (dst_off > dst_total || slice_sz > dst_total - dst_off) return false;

    // Source points into immutable read-only mmap memory (alive for WeightStore lifetime),
    // so async stream-ordered H2D copies eliminate per-slice host-device stalls.
    const uint8_t * src_ptr = static_cast<const uint8_t *>(src_bank->data) + src_off;
    ggml_backend_tensor_set_async(backend, dst_bank, src_ptr, dst_off, slice_sz);
    out_bytes = slice_sz;
    return true;
}

} // namespace

MoEExpertCache::MoEExpertCache() = default;

MoEExpertCache::~MoEExpertCache() {
    release();
}

void MoEExpertCache::release() {
    for (auto & p : pools_) {
        if (p.buf) {
            ggml_backend_buffer_free(p.buf);
            p.buf = nullptr;
        }
        if (p.ctx) {
            ggml_free(p.ctx);
            p.ctx = nullptr;
        }
        p.gate_up_bank = nullptr;
        p.gate_bank    = nullptr;
        p.up_bank      = nullptr;
        p.down_bank    = nullptr;
        p.slots.clear();
        p.free_slots.clear();
        p.key_to_slot.clear();
    }
    pools_.clear();
    layer_to_pool_.clear();
    stats_       = MoECacheStats{};
    initialized_ = false;
}

bool MoEExpertCache::init(const std::vector<LayerWeights> & host_layers,
                          const std::vector<bool> &         layer_constrained,
                          ggml_backend_t                    backend,
                          size_t                            budget_bytes,
                          int                               forced_slots_per_pool,
                          int                               min_slots_per_pool) {
    release();
    if (!backend || host_layers.size() != layer_constrained.size() || min_slots_per_pool < 1) {
        return false;
    }

    const size_t n_layers = host_layers.size();
    layer_to_pool_.assign(n_layers, -1);

    // 1. Discover distinct ExpertLayoutKeys and count total unique experts & layers per layout pool
    std::vector<size_t> pool_max_experts;
    std::vector<size_t> pool_layer_counts;
    for (size_t l = 0; l < n_layers; ++l) {
        if (!layer_constrained[l]) continue;
        const LayerWeights & lw = host_layers[l];
        const bool has_experts =
            lw.ffn_kind == FFNKind::SPARSE_MOE && lw.ffn_down_exps != nullptr &&
            (lw.ffn_gate_up_exps != nullptr || (lw.ffn_gate_exps != nullptr && lw.ffn_up_exps != nullptr));
        if (!has_experts) {
            continue;
        }

        const ExpertLayoutKey key = layout_key_of(lw);
        int found = -1;
        for (size_t p = 0; p < pools_.size(); ++p) {
            if (pools_[p].key == key) {
                found = static_cast<int>(p);
                break;
            }
        }
        if (found < 0) {
            LayoutPool lp;
            lp.key = key;
            lp.slot_bytes = key.fused_gate_up
                                ? (lw.ffn_gate_up_exps->nb[2] + lw.ffn_down_exps->nb[2])
                                : (lw.ffn_gate_exps->nb[2] + lw.ffn_up_exps->nb[2] + lw.ffn_down_exps->nb[2]);
            pools_.push_back(std::move(lp));
            pool_max_experts.push_back(0);
            pool_layer_counts.push_back(0);
            found = static_cast<int>(pools_.size()) - 1;
        }
        layer_to_pool_[l] = found;
        pool_max_experts[found] += static_cast<size_t>(lw.ffn_down_exps->ne[2]);
        pool_layer_counts[found] += 1;
    }

    if (pools_.empty()) {
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);

    // 2. Compute bounded slot counts per pool within budget_bytes
    std::vector<int> pool_slots(pools_.size(), 0);
    if (forced_slots_per_pool > 0) {
        size_t total_req = 0;
        for (size_t p = 0; p < pools_.size(); ++p) {
            pool_slots[p] = forced_slots_per_pool;
            const size_t need = exact_pool_alloc_bytes(buft, pools_[p].key, pool_slots[p]);
            if (need == std::numeric_limits<size_t>::max()) {
                release();
                return false;
            }
            total_req += need;
        }
        if (budget_bytes > 0 && total_req > budget_bytes) {
            std::fprintf(stderr,
                         "[-] MoEExpertCache: Forced %d slots/pool requires %.1f MB > budget %.1f MB\n",
                         forced_slots_per_pool, total_req / (1024.0 * 1024.0),
                         budget_bytes / (1024.0 * 1024.0));
            release();
            return false;
        }
    } else {
        if (budget_bytes == 0) {
            release();
            return false;
        }
        // Step A: Admit minimum floor slots per pool first (strict OOM admission check)
        std::vector<int>    pool_caps(pools_.size(), 1);
        std::vector<size_t> pool_bytes(pools_.size(), 0);
        size_t used = 0;
        for (size_t p = 0; p < pools_.size(); ++p) {
            pool_caps[p] = static_cast<int>(std::min<size_t>(
                pool_max_experts[p], static_cast<size_t>(std::numeric_limits<int>::max())));
            const int init_s = std::min(min_slots_per_pool, std::max(1, pool_caps[p]));
            const size_t need = exact_pool_alloc_bytes(buft, pools_[p].key, init_s);
            if (need == std::numeric_limits<size_t>::max() || used + need > budget_bytes) {
                release();
                return false;
            }
            pool_slots[p] = init_s;
            pool_bytes[p] = need;
            used += need;
        }

        // Step B: Closed-form equal-coverage proportional jump (binary-searched scale factor `f`)
        // Ensures mixed-quant pools (e.g. UD-Q4_K_M Q6_K + Q4_K) receive equal expert coverage %
        // instead of letting a smaller high-quant pool saturate to 100% and starve the main pool.
        double lo = 0.0;
        double hi = 1.0;
        std::vector<int>    best_slots = pool_slots;
        std::vector<size_t> best_bytes = pool_bytes;
        size_t              best_used  = used;

        for (int iter = 0; iter < 14; ++iter) {
            const double mid = (iter == 0) ? 1.0 : 0.5 * (lo + hi);
            std::vector<int>    cand_slots(pools_.size(), 0);
            std::vector<size_t> cand_bytes(pools_.size(), 0);
            size_t              cand_used = 0;
            bool                fits      = true;

            for (size_t p = 0; p < pools_.size(); ++p) {
                const int target = static_cast<int>(mid * static_cast<double>(pool_max_experts[p]));
                cand_slots[p] = std::clamp(target, pool_slots[p], pool_caps[p]);
                cand_bytes[p] = exact_pool_alloc_bytes(buft, pools_[p].key, cand_slots[p]);
                if (cand_bytes[p] == std::numeric_limits<size_t>::max() ||
                    cand_bytes[p] > budget_bytes ||
                    cand_used > budget_bytes - cand_bytes[p]) {
                    fits = false;
                    break;
                }
                cand_used += cand_bytes[p];
            }

            if (fits) {
                best_slots = std::move(cand_slots);
                best_bytes = std::move(cand_bytes);
                best_used  = cand_used;
                lo = mid;
                if (iter == 0) break; // Entire model fits at 100% coverage!
            } else {
                hi = mid;
            }
        }

        pool_slots = std::move(best_slots);
        pool_bytes = std::move(best_bytes);
        used       = best_used;

        // Step C: Pack any remaining budget greedily by lowest coverage fraction (pool_slots / max_experts)
        while (used < budget_bytes) {
            int    best_p     = -1;
            double best_cov   = std::numeric_limits<double>::max();
            size_t best_next  = 0;
            size_t best_delta = std::numeric_limits<size_t>::max();

            for (size_t p = 0; p < pools_.size(); ++p) {
                if (pool_slots[p] >= pool_caps[p]) continue;
                const size_t next_sz = exact_pool_alloc_bytes(buft, pools_[p].key, pool_slots[p] + 1);
                if (next_sz == std::numeric_limits<size_t>::max()) continue;
                const size_t delta = (next_sz > pool_bytes[p]) ? (next_sz - pool_bytes[p]) : 0;
                if (delta > budget_bytes || used > budget_bytes - delta) continue;

                const double cov = static_cast<double>(pool_slots[p]) /
                                   static_cast<double>(std::max<size_t>(1, pool_max_experts[p]));
                if (cov < best_cov - 1e-12 ||
                    (std::abs(cov - best_cov) <= 1e-12 && delta < best_delta)) {
                    best_p     = static_cast<int>(p);
                    best_cov   = cov;
                    best_next  = next_sz;
                    best_delta = delta;
                }
            }
            if (best_p < 0) break;
            pool_slots[best_p] += 1;
            pool_bytes[best_p]  = best_next;
            used               += best_delta;
        }
    }

    // 3. Allocate fixed-address slot bank tensors & backend buffers per pool
    size_t total_vram    = 0;
    size_t total_slots   = 0;
    size_t total_experts = 0;
    stats_.pools.clear();
    stats_.pools.reserve(pools_.size());
    for (size_t p = 0; p < pools_.size(); ++p) {
        LayoutPool & lp = pools_[p];
        lp.n_slots = pool_slots[p];
        lp.slots.assign(static_cast<size_t>(lp.n_slots), SlotEntry{});
        lp.free_slots.resize(static_cast<size_t>(lp.n_slots));
        for (int s = 0; s < lp.n_slots; ++s) {
            lp.free_slots[static_cast<size_t>(s)] = static_cast<int32_t>(lp.n_slots - 1 - s);
        }

        const size_t meta_bytes = ggml_tensor_overhead() * 4 + 1024;
        lp.ctx = ggml_init({ meta_bytes, nullptr, true });
        if (!lp.ctx) {
            release();
            return false;
        }

        if (lp.key.fused_gate_up) {
            lp.gate_up_bank = ggml_new_tensor_3d(lp.ctx, lp.key.type_gate, lp.key.d_model,  lp.key.d_ff_exp * 2, lp.n_slots);
            lp.down_bank    = ggml_new_tensor_3d(lp.ctx, lp.key.type_down, lp.key.d_ff_exp, lp.key.d_model,      lp.n_slots);
            ggml_set_name(lp.gate_up_bank, "moe_cache_gate_up");
            ggml_set_name(lp.down_bank,    "moe_cache_down");
        } else {
            lp.gate_bank = ggml_new_tensor_3d(lp.ctx, lp.key.type_gate, lp.key.d_model,  lp.key.d_ff_exp, lp.n_slots);
            lp.up_bank   = ggml_new_tensor_3d(lp.ctx, lp.key.type_up,   lp.key.d_model,  lp.key.d_ff_exp, lp.n_slots);
            lp.down_bank = ggml_new_tensor_3d(lp.ctx, lp.key.type_down, lp.key.d_ff_exp, lp.key.d_model,  lp.n_slots);
            ggml_set_name(lp.gate_bank, "moe_cache_gate");
            ggml_set_name(lp.up_bank,   "moe_cache_up");
            ggml_set_name(lp.down_bank, "moe_cache_down");
        }

        lp.buf = ggml_backend_alloc_ctx_tensors(lp.ctx, backend);
        if (!lp.buf) {
            std::fprintf(stderr, "[-] MoEExpertCache: Failed to allocate slot pool %zu (%d slots)\n",
                         p, lp.n_slots);
            release();
            return false;
        }
        ggml_backend_buffer_set_usage(lp.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t pool_vram = ggml_backend_buffer_get_size(lp.buf);
        total_vram    += pool_vram;
        total_slots   += static_cast<size_t>(lp.n_slots);
        total_experts += pool_max_experts[p];

        MoECachePoolSummary ps;
        ps.n_layers      = pool_layer_counts[p];
        ps.n_slots       = lp.n_slots;
        ps.max_experts   = pool_max_experts[p];
        ps.vram_bytes    = pool_vram;
        ps.fused_gate_up = lp.key.fused_gate_up;
        stats_.pools.push_back(ps);
    }

    stats_.num_pools     = pools_.size();
    stats_.total_slots   = total_slots;
    stats_.total_experts = total_experts;
    stats_.vram_bytes    = total_vram;
    initialized_         = true;
    return true;
}

int MoEExpertCache::pool_index_for_layer(int local_layer_idx) const {
    if (local_layer_idx < 0 || static_cast<size_t>(local_layer_idx) >= layer_to_pool_.size()) {
        return -1;
    }
    return layer_to_pool_[static_cast<size_t>(local_layer_idx)];
}

int MoEExpertCache::slots_for_layer(int local_layer_idx) const {
    const int pi = pool_index_for_layer(local_layer_idx);
    return (pi >= 0) ? pools_[static_cast<size_t>(pi)].n_slots : 0;
}

size_t MoEExpertCache::slot_bytes_for_layer(int local_layer_idx) const {
    const int pi = pool_index_for_layer(local_layer_idx);
    return (pi >= 0) ? pools_[static_cast<size_t>(pi)].slot_bytes : 0;
}

MoEExpertCache::BankTensors MoEExpertCache::get_bank_for_layer(int local_layer_idx) const {
    BankTensors b;
    const int pi = pool_index_for_layer(local_layer_idx);
    if (pi < 0) return b;
    const LayoutPool & lp = pools_[static_cast<size_t>(pi)];
    b.gate_up = lp.gate_up_bank;
    b.gate    = lp.gate_bank;
    b.up      = lp.up_bank;
    b.down    = lp.down_bank;
    b.n_slots = lp.n_slots;
    return b;
}

bool MoEExpertCache::prewarm(const std::vector<LayerWeights> & host_layers,
                             const std::vector<bool> &         layer_constrained,
                             ggml_backend_t                    backend) {
    if (!initialized_ || !backend || host_layers.size() != layer_constrained.size()) {
        return false;
    }

    const size_t n_layers = host_layers.size();
    for (size_t l = 0; l < n_layers; ++l) {
        if (!layer_constrained[l]) continue;
        const int pi = pool_index_for_layer(static_cast<int>(l));
        if (pi < 0) continue;

        const LayerWeights & lw = host_layers[l];
        if (!lw.ffn_down_exps || lw.ffn_down_exps->ne[2] <= 0) continue;
        const int32_t n_exp = static_cast<int32_t>(lw.ffn_down_exps->ne[2]);

        LayoutPool & lp = pools_[static_cast<size_t>(pi)];
        // Only pre-warm complete layers so prefill gets 100% GPU hits on leading layers
        // without triggering multi-wave thrashing on partial boundary layers.
        if (lp.free_slots.size() < static_cast<size_t>(n_exp)) {
            continue;
        }

        // Verify the top `n_exp` free slots form a strictly contiguous ascending range [base .. base + n_exp - 1]
        const int32_t base_slot = lp.free_slots.back();
        bool contiguous = (base_slot >= 0 && n_exp <= lp.n_slots - base_slot);
        for (int32_t i = 0; contiguous && i < n_exp; ++i) {
            const size_t idx = lp.free_slots.size() - 1 - static_cast<size_t>(i);
            if (lp.free_slots[idx] != base_slot + i || lp.slots[static_cast<size_t>(base_slot + i)].valid) {
                contiguous = false;
            }
        }
        if (!contiguous) {
            continue;
        }

        size_t b_gate = 0, b_up = 0, b_down = 0;
        bool ok = false;
        try {
            if (lp.key.fused_gate_up) {
                ok = upload_expert_range(lp.gate_up_bank, base_slot, lw.ffn_gate_up_exps, 0, n_exp, b_gate) &&
                     upload_expert_range(lp.down_bank,    base_slot, lw.ffn_down_exps,    0, n_exp, b_down);
            } else {
                ok = upload_expert_range(lp.gate_bank, base_slot, lw.ffn_gate_exps, 0, n_exp, b_gate) &&
                     upload_expert_range(lp.up_bank,   base_slot, lw.ffn_up_exps,   0, n_exp, b_up) &&
                     upload_expert_range(lp.down_bank, base_slot, lw.ffn_down_exps, 0, n_exp, b_down);
            }
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "[-] MoEExpertCache::prewarm: Upload exception at local layer %zu: %s\n",
                         l, ex.what());
            ok = false;
        } catch (...) {
            ok = false;
        }

        if (!ok) {
            // Stop prewarming cleanly on upload error; already-committed layers remain valid.
            return false;
        }

        // Atomic commit of the entire prewarmed layer
        lp.free_slots.resize(lp.free_slots.size() - static_cast<size_t>(n_exp));
        for (int32_t e = 0; e < n_exp; ++e) {
            const int32_t slot = base_slot + e;
            SlotEntry & se = lp.slots[static_cast<size_t>(slot)];
            se.local_layer = static_cast<int>(l);
            se.expert_id   = e;
            se.valid       = true;
            se.pinned      = false;
            se.last_use    = ++lp.clock;
            lp.key_to_slot[make_slot_key(static_cast<int>(l), e)] = slot;
        }
        stats_.prewarmed_layers  += 1;
        stats_.prewarmed_experts += static_cast<size_t>(n_exp);
    }

    return true;
}

bool MoEExpertCache::count_misses(int             local_layer_idx,
                                  const int32_t * selected_ids,
                                  int             k_used,
                                  int             n_tokens,
                                  int             n_experts,
                                  size_t &        out_unique,
                                  size_t &        out_misses) const {
    out_unique = 0;
    out_misses = 0;
    if (!initialized_ || !selected_ids || k_used <= 0 || n_tokens <= 0 || n_experts <= 0) {
        return false;
    }
    const int pi = pool_index_for_layer(local_layer_idx);
    if (pi < 0) return false;
    const LayoutPool & lp = pools_[static_cast<size_t>(pi)];

    std::vector<uint8_t> seen(static_cast<size_t>(n_experts), 0);
    const size_t total = static_cast<size_t>(k_used) * static_cast<size_t>(n_tokens);
    for (size_t i = 0; i < total; ++i) {
        const int32_t eid = selected_ids[i];
        if (eid < 0 || eid >= n_experts) return false;
        if (!seen[static_cast<size_t>(eid)]) {
            seen[static_cast<size_t>(eid)] = 1;
            ++out_unique;
            if (lp.key_to_slot.find(make_slot_key(local_layer_idx, eid)) == lp.key_to_slot.end()) {
                ++out_misses;
            }
        }
    }
    return true;
}

bool MoEExpertCache::plan_waves(int                    local_layer_idx,
                                const int32_t *        selected_ids,
                                int                    k_used,
                                int                    n_tokens,
                                int                    n_experts,
                                std::vector<MoEWave> & out_waves) const {
    out_waves.clear();
    if (!initialized_ || !selected_ids || k_used <= 0 || n_tokens <= 0 || n_experts <= 0) {
        return false;
    }
    const int n_slots = slots_for_layer(local_layer_idx);
    if (n_slots <= 0) {
        std::fprintf(stderr, "[-] MoEExpertCache::plan_waves: invalid n_slots=%d at local layer %d\n",
                     n_slots, local_layer_idx);
        return false;
    }

    // Validate IDs are strictly in range and duplicate-free per token
    for (int t = 0; t < n_tokens; ++t) {
        const int32_t * row = selected_ids + static_cast<size_t>(t) * k_used;
        for (int k = 0; k < k_used; ++k) {
            if (row[k] < 0 || row[k] >= n_experts) {
                std::fprintf(stderr,
                             "[-] MoEExpertCache::plan_waves: out-of-range expert id=%d (E=%d) at layer=%d, tok=%d/%d, k=%d/%d\n",
                             row[k], n_experts, local_layer_idx, t, n_tokens, k, k_used);
                return false;
            }
            for (int prev = 0; prev < k; ++prev) {
                if (row[prev] == row[k]) {
                    std::fprintf(stderr,
                                 "[-] MoEExpertCache::plan_waves: duplicate expert id=%d at layer=%d, tok=%d/%d (k=%d and k=%d; row=[",
                                 row[k], local_layer_idx, t, n_tokens, prev, k);
                    for (int j = 0; j < k_used; ++j) {
                        std::fprintf(stderr, "%s%d", (j > 0 ? "," : ""), row[j]);
                    }
                    std::fprintf(stderr, "])\n");
                    return false;
                }
            }
        }
    }

    const int k_step = std::min(k_used, n_slots);
    std::vector<uint8_t> in_wave(static_cast<size_t>(n_experts), 0);

    for (int k_start = 0; k_start < k_used; k_start += k_step) {
        const int k_len = std::min(k_step, k_used - k_start);

        MoEWave cur;
        cur.k_start = k_start;
        cur.k_len   = k_len;

        auto flush_wave = [&]() {
            if (cur.token_indices.empty()) return;
            for (int32_t e : cur.unique_experts) {
                in_wave[static_cast<size_t>(e)] = 0;
            }
            out_waves.push_back(std::move(cur));
            cur = MoEWave{};
            cur.k_start = k_start;
            cur.k_len   = k_len;
        };

        for (int t = 0; t < n_tokens; ++t) {
            const int32_t * row = selected_ids + static_cast<size_t>(t) * k_used + k_start;

            int new_needed = 0;
            for (int j = 0; j < k_len; ++j) {
                if (!in_wave[static_cast<size_t>(row[j])]) {
                    ++new_needed;
                }
            }

            if (static_cast<int>(cur.unique_experts.size()) + new_needed > n_slots) {
                flush_wave();
            }

            cur.token_indices.push_back(t);
            for (int j = 0; j < k_len; ++j) {
                const int32_t eid = row[j];
                cur.model_ids.push_back(eid);
                if (!in_wave[static_cast<size_t>(eid)]) {
                    in_wave[static_cast<size_t>(eid)] = 1;
                    cur.unique_experts.push_back(eid);
                }
            }
        }
        flush_wave();
    }

    return !out_waves.empty();
}

bool MoEExpertCache::prepare_wave(ggml_backend_t         backend,
                                  int                    local_layer_idx,
                                  const LayerWeights &   host_layer,
                                  const MoEWave &        wave,
                                  std::vector<int32_t> & out_slot_ids) {
    if (!initialized_ || !backend) return false;
    const int pi = pool_index_for_layer(local_layer_idx);
    if (pi < 0) return false;

    LayoutPool & lp = pools_[static_cast<size_t>(pi)];
    if (static_cast<int>(wave.unique_experts.size()) > lp.n_slots) {
        return false;
    }

    // Clear pins from previous wave
    for (auto & s : lp.slots) {
        s.pinned = false;
    }

    // Pass 1: Pin all hits for this wave so they cannot be evicted by misses in the same wave
    std::vector<int32_t> misses;
    misses.reserve(wave.unique_experts.size());
    for (int32_t eid : wave.unique_experts) {
        const uint64_t skey = make_slot_key(local_layer_idx, eid);
        auto it = lp.key_to_slot.find(skey);
        if (it != lp.key_to_slot.end()) {
            const int32_t slot = it->second;
            lp.slots[static_cast<size_t>(slot)].pinned   = true;
            lp.slots[static_cast<size_t>(slot)].last_use = ++lp.clock;
            stats_.hits++;
        } else {
            misses.push_back(eid);
        }
    }

    // Pass 2: Sort misses by ascending expert ID (monotonic file offsets for HDD/readahead),
    // prefetch, and batch-upload misses (fencing GPU once before any eviction overwrites a live slot).
    if (!misses.empty()) {
        if (misses.size() >= 2) {
            std::sort(misses.begin(), misses.end());
            for (int32_t eid : misses) {
                if (lp.key.fused_gate_up) {
                    prefetch_expert_slice(host_layer.ffn_gate_up_exps, eid);
                    prefetch_expert_slice(host_layer.ffn_down_exps,    eid);
                } else {
                    prefetch_expert_slice(host_layer.ffn_gate_exps, eid);
                    prefetch_expert_slice(host_layer.ffn_up_exps,   eid);
                    prefetch_expert_slice(host_layer.ffn_down_exps, eid);
                }
            }
        }

        if (misses.size() > lp.free_slots.size()) {
            ggml_backend_synchronize(backend);
        }

        for (int32_t eid : misses) {
            int victim = -1;
            bool popped_free = false;
            if (!lp.free_slots.empty()) {
                victim = lp.free_slots.back();
                lp.free_slots.pop_back();
                popped_free = true;
            } else {
                uint64_t oldest = std::numeric_limits<uint64_t>::max();
                for (int s = 0; s < lp.n_slots; ++s) {
                    const SlotEntry & e = lp.slots[static_cast<size_t>(s)];
                    if (e.pinned) continue;
                    if (!e.valid) {
                        victim = s;
                        break;
                    }
                    if (e.last_use < oldest) {
                        oldest = e.last_use;
                        victim = s;
                    }
                }
            }
            if (victim < 0) return false;

            SlotEntry & v = lp.slots[static_cast<size_t>(victim)];
            if (v.valid) {
                lp.key_to_slot.erase(make_slot_key(v.local_layer, v.expert_id));
                v.valid       = false;
                v.local_layer = -1;
                v.expert_id   = -1;
                stats_.evictions++;
            }

            size_t b_gate = 0, b_up = 0, b_down = 0;
            bool ok = false;
            try {
                if (lp.key.fused_gate_up) {
                    ok = upload_expert_slice(backend, lp.gate_up_bank, victim, host_layer.ffn_gate_up_exps, eid, b_gate) &&
                         upload_expert_slice(backend, lp.down_bank,    victim, host_layer.ffn_down_exps,    eid, b_down);
                } else {
                    ok = upload_expert_slice(backend, lp.gate_bank, victim, host_layer.ffn_gate_exps, eid, b_gate) &&
                         upload_expert_slice(backend, lp.up_bank,   victim, host_layer.ffn_up_exps,   eid, b_up) &&
                         upload_expert_slice(backend, lp.down_bank, victim, host_layer.ffn_down_exps, eid, b_down);
                }
            } catch (const std::exception & ex) {
                std::fprintf(stderr, "[-] MoEExpertCache: Upload exception (layer=%d, expert=%d): %s\n",
                             local_layer_idx, eid, ex.what());
                ok = false;
            } catch (...) {
                ok = false;
            }

            if (!ok) {
                // Rollback: leave victim marked invalid (never publish partial projections)
                v.valid       = false;
                v.pinned      = false;
                v.local_layer = -1;
                v.expert_id   = -1;
                if (popped_free || !v.valid) {
                    lp.free_slots.push_back(static_cast<int32_t>(victim));
                }
                return false;
            }

            // Atomic commit after all 3 projections succeeded
            v.local_layer = local_layer_idx;
            v.expert_id   = eid;
            v.valid       = true;
            v.pinned      = true;
            v.last_use    = ++lp.clock;
            lp.key_to_slot[make_slot_key(local_layer_idx, eid)] = victim;

            stats_.misses++;
            stats_.bytes_uploaded += (b_gate + b_up + b_down);
        }
    }

    // Pass 3: Remap model IDs to strictly valid local slot IDs [0 .. lp.n_slots - 1]
    out_slot_ids.resize(wave.model_ids.size());
    for (size_t i = 0; i < wave.model_ids.size(); ++i) {
        const uint64_t skey = make_slot_key(local_layer_idx, wave.model_ids[i]);
        auto it = lp.key_to_slot.find(skey);
        if (it == lp.key_to_slot.end()) return false;
        out_slot_ids[i] = it->second;
    }

    stats_.waves++;
    return true;
}

} // namespace reasoner
} // namespace opengp
