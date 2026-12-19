#include "reasoner/moe_executor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>

namespace opengp {
namespace reasoner {

namespace {

bool check_graph_ops(ggml_backend_t       backend,
                     struct ggml_cgraph * gf,
                     const char *         tag,
                     std::string *        unsupported_desc) {
    const int n_nodes = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n_nodes; ++i) {
        struct ggml_tensor * node = ggml_graph_node(gf, i);
        if (!node) continue;
        if (!ggml_backend_supports_op(backend, node)) {
            if (unsupported_desc) {
                std::string types;
                if (node->src[0]) {
                    types += ggml_type_name(node->src[0]->type);
                    if (node->src[1]) {
                        types += " x ";
                        types += ggml_type_name(node->src[1]->type);
                    }
                    types += " -> ";
                }
                types += ggml_type_name(node->type);
                *unsupported_desc = std::string(tag) + ": op " + ggml_op_desc(node) + " (" + types + ") unsupported";
            }
            return false;
        }
    }
    return true;
}

int compute_kv_read_len(const KVCache & kv, size_t n_total, const FusedGraphOptions & opts) {
    int n_kv_read = static_cast<int>(n_total);
    if (opts.use_flash_attn && opts.pad_kv_stride > 0) {
        const int padded = ((static_cast<int>(n_total) + opts.pad_kv_stride - 1) / opts.pad_kv_stride) *
                           opts.pad_kv_stride;
        if (static_cast<size_t>(padded) <= kv.get_capacity()) {
            n_kv_read = padded;
        }
    }
    return n_kv_read;
}

float read_host_tensor_elem(const struct ggml_tensor * t, size_t idx) {
    if (!t || !t->data) return 1.0f;
    switch (t->type) {
        case GGML_TYPE_F32:  return static_cast<const float *>(t->data)[idx];
        case GGML_TYPE_F16:  return ggml_fp16_to_fp32(static_cast<const ggml_fp16_t *>(t->data)[idx]);
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(static_cast<const ggml_bf16_t *>(t->data)[idx]);
        default:             return 1.0f;
    }
}

void apply_rms_norm_host(float * vec, const struct ggml_tensor * weight, size_t D, float eps) {
    double sum_sq = 0.0;
    for (size_t d = 0; d < D; ++d) {
        const double v = static_cast<double>(vec[d]);
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(D)) + eps);
    if (weight && weight->data) {
        for (size_t d = 0; d < D; ++d) {
            vec[d] = vec[d] * inv_rms * read_host_tensor_elem(weight, d);
        }
    } else {
        for (size_t d = 0; d < D; ++d) {
            vec[d] *= inv_rms;
        }
    }
}

void finalize_moe_host(const ModelConfig &        cfg,
                       const LayerWeights &       host_w,
                       size_t                     n_tokens,
                       const std::vector<float> & moe_accum,
                       const std::vector<float> & h_base,
                       const std::vector<float> & h_mid,
                       float *                    H_out) {
    const size_t D = static_cast<size_t>(cfg.d_model);
    if (!host_w.has_dual_branch_moe()) {
        const size_t n_elems = n_tokens * D;
        for (size_t i = 0; i < n_elems; ++i) {
            H_out[i] = h_base[i] + moe_accum[i];
        }
        if (host_w.layer_out_scale) {
            const float s = read_host_tensor_elem(host_w.layer_out_scale, 0);
            for (size_t i = 0; i < n_elems; ++i) {
                H_out[i] *= s;
            }
        }
        return;
    }

    // Dual-branch Gemma 4 MoE finalize:
    //   cur_moe = post_ffw_norm_2(moe_accum)
    //   combined = post_ffw_norm(cur_mlp + cur_moe)   [h_base holds cur_mlp]
    //   H_out = (h_mid + combined) * layer_out_scale
    const float out_scale = host_w.layer_out_scale ? read_host_tensor_elem(host_w.layer_out_scale, 0) : 1.0f;
    std::vector<float> cur_moe(D);
    for (size_t t = 0; t < n_tokens; ++t) {
        const size_t off = t * D;
        std::memcpy(cur_moe.data(), moe_accum.data() + off, D * sizeof(float));
        if (host_w.ffn_post_norm_2) {
            apply_rms_norm_host(cur_moe.data(), host_w.ffn_post_norm_2, D, cfg.rms_norm_eps);
        }
        float * out_row = H_out + off;
        for (size_t d = 0; d < D; ++d) {
            out_row[d] = h_base[off + d] + cur_moe[d];
        }
        if (host_w.ffn_post_norm) {
            apply_rms_norm_host(out_row, host_w.ffn_post_norm, D, cfg.rms_norm_eps);
        }
        for (size_t d = 0; d < D; ++d) {
            out_row[d] = (h_mid[off + d] + out_row[d]) * out_scale;
        }
    }
}

} // namespace

ConstrainedMoEExecutor::ConstrainedMoEExecutor() = default;

ConstrainedMoEExecutor::~ConstrainedMoEExecutor() {
    release();
}

void ConstrainedMoEExecutor::release_handoff_buffers() {
    if (handoff_buf_) {
        ggml_backend_buffer_free(handoff_buf_);
        handoff_buf_ = nullptr;
    }
    if (handoff_ctx_) {
        ggml_free(handoff_ctx_);
        handoff_ctx_ = nullptr;
    }
    dev_h_a_            = nullptr;
    dev_h_b_            = nullptr;
    dev_h_base_         = nullptr;
    dev_h_mid_          = nullptr;
    dev_ffn_in_         = nullptr;
    dev_weights_        = nullptr;
    dev_pos_ids_        = nullptr;
    dev_kv_row_idx_     = nullptr;
    dev_kq_mask_        = nullptr;
    dev_kq_mask_swa_    = nullptr;
    handoff_cap_tokens_ = 0;
    handoff_cap_kv_     = 0;
}

void ConstrainedMoEExecutor::release() {
    release_handoff_buffers();
    cache_.release();
    if (cpu_gallocr_) {
        ggml_gallocr_free(cpu_gallocr_);
        cpu_gallocr_ = nullptr;
    }
    if (cpu_backend_) {
        ggml_backend_free(cpu_backend_);
        cpu_backend_ = nullptr;
    }
    if (cpu_threadpool_) {
        ggml_threadpool_free(cpu_threadpool_);
        cpu_threadpool_ = nullptr;
    }
    active_             = false;
    is_gpu_             = false;
    cpu_threads_req_    = 0;
    active_mode_        = MoEExecutionMode::RESIDENT;
    stage1_opts_        = FusedGraphOptions{};
    use_swiglu_experts_ = false;
    layer_start_        = 0;
    has_swa_            = false;
    has_dual_branch_    = false;
    warmed_tokens_      = 0;
    warmed_kv_          = 0;
    warmed_decode_      = false;
}

bool ConstrainedMoEExecutor::init_cpu_expert_backend(int n_threads) {
    if (cpu_backend_ && cpu_gallocr_) return true;

    ggml_backend_t           be  = ggml_backend_cpu_init();
    struct ggml_threadpool * tp  = nullptr;
    ggml_gallocr_t           gal = nullptr;
    if (!be) {
        std::fprintf(stderr, "[-] ConstrainedMoEExecutor: ggml_backend_cpu_init failed\n");
        return false;
    }
    const int threads = (n_threads > 0) ? n_threads : detect_optimal_cpu_threads();
    ggml_backend_cpu_set_n_threads(be, threads);

    struct ggml_threadpool_params tp_params = ggml_threadpool_params_default(threads);
    tp_params.poll = 0;
    tp = ggml_threadpool_new(&tp_params);
    if (tp) {
        ggml_backend_cpu_set_threadpool(be, tp);
    }

    gal = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!gal) {
        std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Failed to create CPU expert gallocr\n");
        ggml_backend_free(be);
        if (tp) ggml_threadpool_free(tp);
        return false;
    }

    cpu_backend_    = be;
    cpu_threadpool_ = tp;
    cpu_gallocr_    = gal;
    cpu_threads_    = threads;
    return true;
}

bool ConstrainedMoEExecutor::ensure_cpu_expert_backend() {
    if (cpu_backend_ && cpu_gallocr_) return true;
    return init_cpu_expert_backend(cpu_threads_req_);
}

bool ConstrainedMoEExecutor::init(const ModelConfig &      cfg,
                                  const WeightStore &      weights,
                                  ggml_backend_t           primary_backend,
                                  bool                     is_gpu,
                                  const ReasoningOptions & opts,
                                  int                      cpu_threads) {
    release();
    if (!cfg.is_moe() || !weights.has_constrained_moe_layers()) {
        return true; // Inactive: Phase 1 resident path handles execution
    }
    if (!primary_backend) return false;

    const auto & host_layers = weights.get_host_layers();
    std::vector<bool> layer_constrained(host_layers.size(), false);
    bool any_constrained = false;
    bool any_dual_branch = false;
    for (size_t l = 0; l < host_layers.size(); ++l) {
        if (host_layers[l].ffn_kind == FFNKind::SPARSE_MOE) {
            layer_constrained[l] = true;
            any_constrained      = true;
            if (host_layers[l].has_dual_branch_moe()) {
                any_dual_branch = true;
            }
        }
    }
    if (!any_constrained) return true;

    is_gpu_          = is_gpu;
    cpu_threads_req_ = cpu_threads;
    layer_start_     = weights.get_layer_range().start;
    has_swa_         = cfg.has_swa();
    has_dual_branch_ = any_dual_branch;
    stage1_opts_.global_layer_offset = layer_start_;

    if (opts.moe_mode == MoEExecutionMode::HOST_CPU) {
        if (!init_cpu_expert_backend(cpu_threads)) {
            release();
            return false;
        }
        active_mode_ = MoEExecutionMode::HOST_CPU;
        active_      = true;
        return true;
    }

    // Compute bounded cache budget (never exceed WeightStore's remaining VRAM allowance on GPU)
    size_t cache_budget = 0;
    if (is_gpu) {
        const size_t avail = weights.get_remaining_vram_budget();
        cache_budget = (opts.moe_cache_bytes > 0) ? std::min(opts.moe_cache_bytes, avail) : avail;
    } else {
        cache_budget = opts.moe_cache_bytes; // 0 allowed when moe_cache_slots > 0 on CPU test path
    }

    const int min_slots = (opts.moe_mode == MoEExecutionMode::AUTO)
                              ? std::max<int>(1, cfg.n_experts_used)
                              : 1;

    if (cache_.init(host_layers, layer_constrained, primary_backend, cache_budget,
                    opts.moe_cache_slots, min_slots)) {
        // In AUTO mode on GPU, avoid severe PCIe eviction thrashing during decode when VRAM can
        // only hold a tiny fraction of experts (< 25% coverage or < 2 tokens' working set across
        // all owned MoE layers). Falling back to HOST_CPU keeps all fixed weights/KV/SSM resident
        // on GPU while executing experts in-place from zero-copy mmap host RAM.
        if (opts.moe_mode == MoEExecutionMode::AUTO && is_gpu && opts.moe_cache_slots == 0) {
            size_t n_moe_layers = 0;
            for (bool c : layer_constrained) {
                if (c) ++n_moe_layers;
            }
            const auto & cs = cache_.get_stats();
            const double coverage = (cs.total_experts > 0)
                                        ? (static_cast<double>(cs.total_slots) / static_cast<double>(cs.total_experts))
                                        : 0.0;
            const size_t min_working_set =
                n_moe_layers * static_cast<size_t>(std::max<int>(1, cfg.n_experts_used)) * 2ULL;
            constexpr double kAutoMinGpuCacheCoverage = 0.25;

            if (coverage < kAutoMinGpuCacheCoverage ||
                (cs.total_experts > min_working_set && cs.total_slots < min_working_set)) {
                std::fprintf(stderr,
                             "[!] ConstrainedMoEExecutor: GPU_CACHE coverage %.1f%% (%zu/%zu slots, %.1f MB) "
                             "is below AUTO thrash threshold (%.0f%% / %zu slots) — "
                             "using HOST_CPU zero-VRAM expert execution\n",
                             coverage * 100.0, cs.total_slots, cs.total_experts,
                             cs.vram_bytes / (1024.0 * 1024.0),
                             kAutoMinGpuCacheCoverage * 100.0, min_working_set);
                cache_.release();
                if (!init_cpu_expert_backend(cpu_threads)) {
                    release();
                    return false;
                }
                active_mode_ = MoEExecutionMode::HOST_CPU;
                active_      = true;
                return true;
            }
        }

        // Pre-warm complete leading MoE layers into VRAM at init via contiguous bulk H2D copies
        // (eliminates cold-cache PCIe uploads during first prefill and sequentializes disk reads).
        // Skip when forced_slots_per_pool > 0 or !is_gpu (synthetic CPU cache eviction tests).
        if (is_gpu && opts.moe_cache_slots == 0) {
            (void) cache_.prewarm(host_layers, layer_constrained, primary_backend);
        }
        active_mode_ = MoEExecutionMode::GPU_CACHE;
        active_      = true;
        return true;
    }

    if (opts.moe_mode == MoEExecutionMode::AUTO) {
        std::fprintf(stderr,
                     "[!] ConstrainedMoEExecutor: Remaining VRAM (%.1f MB) below GPU cache threshold — "
                     "using HOST_CPU zero-VRAM expert execution\n",
                     cache_budget / (1024.0 * 1024.0));
        if (!init_cpu_expert_backend(cpu_threads)) {
            release();
            return false;
        }
        active_mode_ = MoEExecutionMode::HOST_CPU;
        active_      = true;
        return true;
    }

    std::fprintf(stderr,
                 "[-] ConstrainedMoEExecutor: Requested GPU_CACHE mode cannot fit within %.1f MB budget\n",
                 cache_budget / (1024.0 * 1024.0));
    release();
    return false;
}

void ConstrainedMoEExecutor::probe_ops(const ModelConfig &   cfg,
                                       const WeightStore &   weights,
                                       ggml_backend_t        primary_backend,
                                       GpuBackendKind        backend_kind,
                                       KVCache &             kv,
                                       RecurrentStateCache * recurrent_cache,
                                       int                   max_probe_tokens) {
    stage1_opts_                     = FusedGraphOptions{};
    stage1_opts_.global_layer_offset = layer_start_;
    use_swiglu_experts_              = false;
    if (!active_ || !primary_backend) return;

    const int n_local = weights.get_n_local_layers();
    std::vector<int> probe_moe_layers;
    auto add_probe = [&](int l) {
        if (std::find(probe_moe_layers.begin(), probe_moe_layers.end(), l) == probe_moe_layers.end()) {
            probe_moe_layers.push_back(l);
        }
    };
    bool found_global_attn = false;
    bool found_swa_attn    = !cfg.has_swa();
    bool any_attn          = false;
    bool all_dhead_mult8   = true;
    int  first_moe         = -1;
    for (int l = 0; l < n_local; ++l) {
        const LayerWeights & hw       = weights.get_host_layer(l);
        const int            global_l = layer_start_ + l;
        if (hw.kind != LayerKind::GATED_DELTANET_SSM) {
            any_attn = true;
            if ((cfg.layer_d_head_k(global_l) % 8 != 0) || (cfg.layer_d_head_v(global_l) % 8 != 0)) {
                all_dhead_mult8 = false;
            }
        }
        if (hw.ffn_kind != FFNKind::SPARSE_MOE) continue;
        if (first_moe < 0) first_moe = l;
        if (hw.kind != LayerKind::GATED_DELTANET_SSM) {
            const bool is_swa = cfg.has_swa() && cfg.layer_is_swa(global_l);
            if (is_swa && !found_swa_attn) {
                add_probe(l);
                found_swa_attn = true;
            } else if (!is_swa && !found_global_attn) {
                add_probe(l);
                found_global_attn = true;
            }
        }
    }
    if (probe_moe_layers.empty() && first_moe >= 0) {
        add_probe(first_moe);
    }
    if (probe_moe_layers.empty()) return;

    const int sample_moe = probe_moe_layers.front();
    const LayerWeights & host_w = weights.get_host_layer(sample_moe);
    const GraphBudget budget    = estimate_graph_budget(cfg, 1);

    auto probe_stage1 = [&](bool try_fa, bool try_swiglu, bool try_set_rows) -> bool {
        FusedGraphOptions fopts;
        fopts.use_flash_attn      = try_fa;
        fopts.use_swiglu          = try_swiglu;
        fopts.use_set_rows        = try_set_rows;
        fopts.global_layer_offset = layer_start_;
        fopts.pad_kv_stride       = (backend_kind == GpuBackendKind::CUDA && try_fa)
                                        ? 256
                                        : ((backend_kind == GpuBackendKind::VULKAN && try_fa && try_set_rows) ? 64 : 0);
        for (int pl : probe_moe_layers) {
            const LayerWeights & active_w = const_cast<WeightStore &>(weights).prepare_layer(pl);
            for (int n_tok = 1; n_tok <= max_probe_tokens; ++n_tok) {
                struct ggml_context * gctx = ggml_init({ budget.ctx_bytes, nullptr, true });
                if (!gctx) return false;
                PreMoEGraphIO pre = build_layer_pre_moe_graph(
                    gctx, cfg, active_w, weights.get_rope_freqs(), kv, recurrent_cache,
                    pl, n_tok, 0, fopts, nullptr);
                const bool ok = check_graph_ops(primary_backend, pre.graph, "constrained stage1 probe", nullptr);
                ggml_free(gctx);
                if (!ok) return false;
            }
        }
        return true;
    };

    try {
        bool use_fa = false;
        if (any_attn && all_dhead_mult8) {
            use_fa = probe_stage1(/*try_fa=*/true, /*try_swiglu=*/false, /*try_set_rows=*/false);
        }
        const bool use_s1_swiglu = probe_stage1(use_fa, /*try_swiglu=*/true, /*try_set_rows=*/false);
        const bool use_set_rows  = any_attn
                                       ? probe_stage1(use_fa, use_s1_swiglu, /*try_set_rows=*/true)
                                       : false;

        stage1_opts_.use_flash_attn      = use_fa;
        stage1_opts_.use_swiglu          = use_s1_swiglu;
        stage1_opts_.use_set_rows        = use_set_rows;
        stage1_opts_.global_layer_offset = layer_start_;
        stage1_opts_.pad_kv_stride       = (backend_kind == GpuBackendKind::CUDA && use_fa)
                                               ? 256
                                               : ((backend_kind == GpuBackendKind::VULKAN && use_fa && use_set_rows) ? 64 : 0);

        // Probe fused SwiGLU/GeGLU (ggml_swiglu / ggml_geglu -> CUDA MMVQ/MMQ+GLU fusion) on Stage-2 expert backend
        if (active_mode_ == MoEExecutionMode::GPU_CACHE) {
            auto bank = cache_.get_bank_for_layer(sample_moe);
            if (bank.valid()) {
                ExpertBankView bv{ bank.gate_up, bank.gate, bank.up, bank.down };
                const int k_probe = std::min(cfg.n_experts_used, bank.n_slots);
                bool ok = true;
                for (int n_tok = 1; n_tok <= max_probe_tokens && ok; ++n_tok) {
                    struct ggml_context * gctx = ggml_init({ budget.ctx_bytes, nullptr, true });
                    if (!gctx) { ok = false; break; }
                    RoutedExpertsGraphIO exp = build_routed_experts_graph(
                        gctx, cfg, bv, k_probe, n_tok, /*use_swiglu=*/true, nullptr);
                    ok = check_graph_ops(primary_backend, exp.graph, "constrained stage2 glu probe", nullptr);
                    ggml_free(gctx);
                }
                use_swiglu_experts_ = ok;
            }
        } else {
            // On HOST_CPU, fused gate_up_exps uses ggml_swiglu / ggml_geglu directly (avoids 2 cont copies)
            use_swiglu_experts_ = host_w.has_fused_gate_up_exps();
        }
    } catch (...) {
        stage1_opts_                     = FusedGraphOptions{};
        stage1_opts_.global_layer_offset = layer_start_;
        use_swiglu_experts_              = false;
    }
}

bool ConstrainedMoEExecutor::preflight(const ModelConfig &   cfg,
                                       const WeightStore &   weights,
                                       ggml_backend_t        primary_backend,
                                       KVCache &             kv,
                                       RecurrentStateCache * recurrent_cache,
                                       int                   max_probe_tokens,
                                       std::string &         unsupported_desc) const {
    if (!active_) return true;

    const int n_local = weights.get_n_local_layers();
    std::vector<int> sample_layers;
    auto add_sample = [&](int l) {
        if (std::find(sample_layers.begin(), sample_layers.end(), l) == sample_layers.end()) {
            sample_layers.push_back(l);
        }
    };
    bool found_ssm_moe         = false;
    bool found_global_attn_moe = false;
    bool found_swa_attn_moe    = !cfg.has_swa();
    std::vector<int> seen_pools;
    for (int l = 0; l < n_local; ++l) {
        const LayerWeights & hw = weights.get_host_layer(l);
        if (hw.ffn_kind != FFNKind::SPARSE_MOE) continue;
        if (hw.kind == LayerKind::GATED_DELTANET_SSM && !found_ssm_moe) {
            add_sample(l);
            found_ssm_moe = true;
        } else if (hw.kind != LayerKind::GATED_DELTANET_SSM) {
            const bool is_swa = cfg.has_swa() && cfg.layer_is_swa(layer_start_ + l);
            if (is_swa && !found_swa_attn_moe) {
                add_sample(l);
                found_swa_attn_moe = true;
            } else if (!is_swa && !found_global_attn_moe) {
                add_sample(l);
                found_global_attn_moe = true;
            }
        }
        if (active_mode_ == MoEExecutionMode::GPU_CACHE) {
            const int pi = cache_.pool_index_for_layer(l);
            if (pi >= 0 && std::find(seen_pools.begin(), seen_pools.end(), pi) == seen_pools.end()) {
                seen_pools.push_back(pi);
                add_sample(l);
            }
        }
    }
    for (int l = n_local - 1; l >= 0; --l) {
        if (weights.get_host_layer(l).ffn_kind == FFNKind::SPARSE_MOE) {
            add_sample(l);
            break;
        }
    }

    const GraphBudget budget = estimate_graph_budget(cfg, 1);

    for (int local_l : sample_layers) {
        const LayerWeights & active_w = const_cast<WeightStore &>(weights).prepare_layer(local_l);
        const LayerWeights & host_w   = weights.get_host_layer(local_l);

        for (int n_tok = 1; n_tok <= max_probe_tokens; ++n_tok) {
            struct ggml_context * ctx1 = ggml_init({ budget.ctx_bytes, nullptr, true });
            if (!ctx1) {
                unsupported_desc = "constrained pre-MoE ggml_init failed";
                return false;
            }
            PreMoEGraphIO pre = build_layer_pre_moe_graph(
                ctx1, cfg, active_w, weights.get_rope_freqs(), kv, recurrent_cache,
                local_l, n_tok, 0, stage1_opts_, nullptr);
            const bool ok1 = check_graph_ops(primary_backend, pre.graph, "pre-MoE graph", &unsupported_desc);
            ggml_free(ctx1);
            if (!ok1) return false;

            ggml_backend_t exp_backend = (active_mode_ == MoEExecutionMode::HOST_CPU) ? cpu_backend_ : primary_backend;
            ExpertBankView bv;
            int k_probe = cfg.n_experts_used;
            if (active_mode_ == MoEExecutionMode::GPU_CACHE) {
                auto bank = cache_.get_bank_for_layer(local_l);
                bv.gate_up = bank.gate_up;
                bv.gate    = bank.gate;
                bv.up      = bank.up;
                bv.down    = bank.down;
                k_probe    = std::min(cfg.n_experts_used, bank.n_slots);
            } else {
                bv.gate_up = host_w.ffn_gate_up_exps;
                bv.gate    = host_w.ffn_gate_exps;
                bv.up      = host_w.ffn_up_exps;
                bv.down    = host_w.ffn_down_exps;
            }

            struct ggml_context * ctx2 = ggml_init({ budget.ctx_bytes, nullptr, true });
            if (!ctx2) {
                unsupported_desc = "constrained routed-experts ggml_init failed";
                return false;
            }
            RoutedExpertsGraphIO exp = build_routed_experts_graph(
                ctx2, cfg, bv, k_probe, n_tok, use_swiglu_experts_, nullptr);
            const bool ok2 = check_graph_ops(exp_backend, exp.graph, "routed-experts graph", &unsupported_desc);
            ggml_free(ctx2);
            if (!ok2) return false;
        }
    }

    return true;
}

bool ConstrainedMoEExecutor::ensure_handoff_buffers(ggml_backend_t primary_backend,
                                                    int64_t        d_model,
                                                    int64_t        k_used,
                                                    size_t         n_tokens,
                                                    size_t         n_kv_read,
                                                    size_t         kv_capacity,
                                                    enum ggml_type mask_type,
                                                    bool           need_swa_mask,
                                                    bool           need_h_mid) {
    if (handoff_buf_ &&
        n_tokens <= handoff_cap_tokens_ &&
        n_kv_read <= handoff_cap_kv_ &&
        mask_type == handoff_mask_type_ &&
        (!need_swa_mask || dev_kq_mask_swa_ != nullptr) &&
        (!need_h_mid || dev_h_mid_ != nullptr)) {
        return true;
    }

    const size_t prev_cap_tok = handoff_cap_tokens_;
    const size_t prev_cap_kv  = handoff_cap_kv_;
    // Fence backend before releasing any existing persistent handoff buffer
    if (handoff_buf_) {
        ggml_backend_synchronize(primary_backend);
    }
    release_handoff_buffers();

    const size_t new_cap_tok = std::max<size_t>(prev_cap_tok, std::max<size_t>(n_tokens, 1));
    size_t new_cap_kv = std::max<size_t>(prev_cap_kv, std::max<size_t>(n_kv_read, 1));
    if (kv_capacity > 0) {
        // Round up to 256-token bucket (capped at kv_capacity) to avoid reallocations across decode steps
        const size_t rounded = ((new_cap_kv + 255) / 256) * 256;
        new_cap_kv = std::min(kv_capacity, std::max(new_cap_kv, rounded));
    }

    const size_t meta_bytes = ggml_tensor_overhead() * 16 + 2048;
    handoff_ctx_ = ggml_init({ meta_bytes, nullptr, true });
    if (!handoff_ctx_) return false;

    dev_h_a_        = ggml_new_tensor_2d(handoff_ctx_, GGML_TYPE_F32, d_model, static_cast<int64_t>(new_cap_tok));
    dev_h_b_        = ggml_new_tensor_2d(handoff_ctx_, GGML_TYPE_F32, d_model, static_cast<int64_t>(new_cap_tok));
    dev_h_base_     = ggml_new_tensor_2d(handoff_ctx_, GGML_TYPE_F32, d_model, static_cast<int64_t>(new_cap_tok));
    if (need_h_mid) {
        dev_h_mid_  = ggml_new_tensor_2d(handoff_ctx_, GGML_TYPE_F32, d_model, static_cast<int64_t>(new_cap_tok));
    }
    dev_ffn_in_     = ggml_new_tensor_2d(handoff_ctx_, GGML_TYPE_F32, d_model, static_cast<int64_t>(new_cap_tok));
    dev_weights_    = ggml_new_tensor_3d(handoff_ctx_, GGML_TYPE_F32, 1, k_used, static_cast<int64_t>(new_cap_tok));
    dev_pos_ids_    = ggml_new_tensor_1d(handoff_ctx_, GGML_TYPE_I32, static_cast<int64_t>(new_cap_tok));
    dev_kv_row_idx_ = ggml_new_tensor_1d(handoff_ctx_, GGML_TYPE_I64, static_cast<int64_t>(new_cap_tok));
    dev_kq_mask_    = ggml_new_tensor_1d(handoff_ctx_, mask_type, static_cast<int64_t>(new_cap_kv * new_cap_tok));
    if (need_swa_mask) {
        dev_kq_mask_swa_ = ggml_new_tensor_1d(handoff_ctx_, mask_type, static_cast<int64_t>(new_cap_kv * new_cap_tok));
    }

    handoff_buf_ = ggml_backend_alloc_ctx_tensors(handoff_ctx_, primary_backend);
    if (!handoff_buf_) {
        release_handoff_buffers();
        return false;
    }

    handoff_cap_tokens_ = new_cap_tok;
    handoff_cap_kv_     = new_cap_kv;
    handoff_mask_type_  = mask_type;
    return true;
}

bool ConstrainedMoEExecutor::run_stage2_host_cpu(int                  local_layer_idx,
                                                 const ModelConfig &  cfg,
                                                 const LayerWeights & host_w,
                                                 size_t               n_tokens,
                                                 float *              H_out) {
    const size_t D = static_cast<size_t>(cfg.d_model);
    const size_t K = static_cast<size_t>(cfg.n_experts_used);
    const GraphBudget budget = estimate_graph_budget(cfg, 1);

    struct ggml_context * ctx2 = ggml_init({ budget.ctx_bytes, nullptr, true });
    if (!ctx2) return false;

    ExpertBankView bv{ host_w.ffn_gate_up_exps, host_w.ffn_gate_exps, host_w.ffn_up_exps, host_w.ffn_down_exps };
    RoutedExpertsGraphIO exp = build_routed_experts_graph(
        ctx2, cfg, bv,
        static_cast<int>(K), static_cast<int>(n_tokens),
        /*use_swiglu=*/host_w.has_fused_gate_up_exps(), nullptr);

    if (!ggml_gallocr_alloc_graph(cpu_gallocr_, exp.graph)) {
        std::fprintf(stderr, "[-] ConstrainedMoEExecutor: HOST_CPU gallocr alloc failed at local layer %d\n",
                     local_layer_idx);
        ggml_free(ctx2);
        return false;
    }

    moe_accum_buf_.resize(n_tokens * D);
    try {
        ggml_backend_tensor_set(exp.ffn_in,          ffn_in_buf_.data(),  0, ffn_in_buf_.size()  * sizeof(float));
        ggml_backend_tensor_set(exp.expert_ids,      ids_buf_.data(),     0, ids_buf_.size()     * sizeof(int32_t));
        ggml_backend_tensor_set(exp.routing_weights, weights_buf_.data(), 0, weights_buf_.size() * sizeof(float));

        if (ggml_backend_graph_compute(cpu_backend_, exp.graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[-] ConstrainedMoEExecutor: HOST_CPU compute failed at local layer %d\n",
                         local_layer_idx);
            ggml_free(ctx2);
            return false;
        }
        ggml_backend_tensor_get(exp.moe_out, moe_accum_buf_.data(), 0, moe_accum_buf_.size() * sizeof(float));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[-] ConstrainedMoEExecutor: HOST_CPU exception at layer %d: %s\n",
                     local_layer_idx, e.what());
        ggml_free(ctx2);
        return false;
    } catch (...) {
        ggml_free(ctx2);
        return false;
    }
    ggml_free(ctx2);

    finalize_moe_host(cfg, host_w, n_tokens, moe_accum_buf_, h_base_buf_, h_mid_buf_, H_out);
    return true;
}

bool ConstrainedMoEExecutor::run_stage2_gpu_cache_multiwave(int                  local_layer_idx,
                                                            const ModelConfig &  cfg,
                                                            const LayerWeights & host_w,
                                                            ggml_backend_t       primary_backend,
                                                            ggml_gallocr_t       primary_gallocr,
                                                            size_t               n_tokens,
                                                            float *              H_out,
                                                            size_t &             peak_scratch_bytes) {
    const size_t D = static_cast<size_t>(cfg.d_model);
    const size_t K = static_cast<size_t>(cfg.n_experts_used);
    const GraphBudget budget = estimate_graph_budget(cfg, 1);

    const MoEExpertCache::BankTensors bank = cache_.get_bank_for_layer(local_layer_idx);
    if (!bank.valid()) {
        return false;
    }
    const ExpertBankView bv{ bank.gate_up, bank.gate, bank.up, bank.down };

    moe_accum_buf_.assign(n_tokens * D, 0.0f);

    for (const MoEWave & wave : waves_) {
        if (!cache_.prepare_wave(primary_backend, local_layer_idx, host_w, wave, wave_slot_ids_)) {
            std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Cache wave preparation failed at local layer %d\n",
                         local_layer_idx);
            return false;
        }

        const size_t T_wave = wave.token_indices.size();
        const size_t k_len  = static_cast<size_t>(wave.k_len);
        const bool   full_passthrough = (T_wave == n_tokens && k_len == K && wave.k_start == 0);

        const float * ffn_ptr = ffn_in_buf_.data();
        const float * w_ptr   = weights_buf_.data();
        if (!full_passthrough) {
            wave_ffn_in_.resize(T_wave * D);
            wave_weights_.resize(T_wave * k_len);
            for (size_t wi = 0; wi < T_wave; ++wi) {
                const size_t tok = static_cast<size_t>(wave.token_indices[wi]);
                std::memcpy(wave_ffn_in_.data() + wi * D, ffn_in_buf_.data() + tok * D, D * sizeof(float));
                for (size_t j = 0; j < k_len; ++j) {
                    wave_weights_[wi * k_len + j] =
                        weights_buf_[tok * K + static_cast<size_t>(wave.k_start) + j];
                }
            }
            ffn_ptr = wave_ffn_in_.data();
            w_ptr   = wave_weights_.data();
        }

        struct ggml_context * ctx2 = ggml_init({ budget.ctx_bytes, nullptr, true });
        if (!ctx2) return false;

        RoutedExpertsGraphIO exp = build_routed_experts_graph(
            ctx2, cfg, bv,
            static_cast<int>(k_len), static_cast<int>(T_wave), use_swiglu_experts_, nullptr);

        if (!ggml_gallocr_alloc_graph(primary_gallocr, exp.graph)) {
            std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Wave gallocr alloc failed at local layer %d\n",
                         local_layer_idx);
            ggml_free(ctx2);
            return false;
        }
        peak_scratch_bytes = std::max(peak_scratch_bytes, ggml_gallocr_get_buffer_size(primary_gallocr, 0));

        wave_out_buf_.resize(T_wave * D);
        try {
            ggml_backend_tensor_set_async(primary_backend, exp.ffn_in,          ffn_ptr,               0, T_wave * D     * sizeof(float));
            ggml_backend_tensor_set_async(primary_backend, exp.expert_ids,      wave_slot_ids_.data(), 0, T_wave * k_len * sizeof(int32_t));
            ggml_backend_tensor_set_async(primary_backend, exp.routing_weights, w_ptr,                 0, T_wave * k_len * sizeof(float));

            if (ggml_backend_graph_compute_async(primary_backend, exp.graph) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Wave compute failed at local layer %d\n",
                             local_layer_idx);
                ggml_free(ctx2);
                return false;
            }
            ggml_backend_tensor_get_async(primary_backend, exp.moe_out, wave_out_buf_.data(),
                                          0, wave_out_buf_.size() * sizeof(float));
            ggml_backend_synchronize(primary_backend);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Wave exception at layer %d: %s\n",
                         local_layer_idx, e.what());
            ggml_free(ctx2);
            return false;
        } catch (...) {
            ggml_free(ctx2);
            return false;
        }
        ggml_free(ctx2);

        for (size_t wi = 0; wi < T_wave; ++wi) {
            const size_t tok = static_cast<size_t>(wave.token_indices[wi]);
            float *       dst = moe_accum_buf_.data() + tok * D;
            const float * src = wave_out_buf_.data()  + wi * D;
            for (size_t d = 0; d < D; ++d) {
                dst[d] += src[d];
            }
        }
    }

    finalize_moe_host(cfg, host_w, n_tokens, moe_accum_buf_, h_base_buf_, h_mid_buf_, H_out);
    return true;
}

bool ConstrainedMoEExecutor::forward_batch(const ModelConfig &   cfg,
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
                                           size_t &              peak_scratch_bytes) {
    if (!active_ || !primary_backend || !primary_gallocr || !H_0 || !pos_ids || !H_out || n_tokens == 0) {
        return false;
    }

    const int    n_local = weights.get_n_local_layers();
    const size_t D       = static_cast<size_t>(cfg.d_model);
    const size_t K       = static_cast<size_t>(cfg.n_experts_used);
    const size_t n_total = n_past + n_tokens;
    const int    n_kv_read = compute_kv_read_len(kv, n_total, stage1_opts_);
    const enum ggml_type mask_type = stage1_opts_.use_flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const bool need_padded_mask =
        (stage1_opts_.use_flash_attn && stage1_opts_.pad_kv_stride > 0 &&
         (n_kv_read % stage1_opts_.pad_kv_stride == 0));
    const bool need_mask = (n_tokens > 1 || need_padded_mask || !stage1_opts_.use_flash_attn);

    if (!ensure_handoff_buffers(primary_backend, cfg.d_model, cfg.n_experts_used,
                                n_tokens, static_cast<size_t>(n_kv_read),
                                kv.get_capacity(), mask_type, has_swa_, has_dual_branch_)) {
        std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Failed to allocate device handoff buffers\n");
        return false;
    }

    // Upload batch inputs ONCE to persistent GPU handoff buffers
    pos_ids_buf_.assign(pos_ids, pos_ids + n_tokens);
    ggml_backend_tensor_set_async(primary_backend, dev_h_a_,     H_0,                0, n_tokens * D * sizeof(float));
    ggml_backend_tensor_set_async(primary_backend, dev_pos_ids_, pos_ids_buf_.data(), 0, n_tokens * sizeof(int32_t));

    if (stage1_opts_.use_set_rows) {
        kv_row_idx_buf_.resize(n_tokens);
        for (size_t i = 0; i < n_tokens; ++i) {
            kv_row_idx_buf_[i] = static_cast<int64_t>(n_past + i);
        }
        ggml_backend_tensor_set_async(primary_backend, dev_kv_row_idx_, kv_row_idx_buf_.data(), 0, n_tokens * sizeof(int64_t));
    }

    if (need_mask) {
        const size_t mask_elems = static_cast<size_t>(n_kv_read) * n_tokens;
        if (mask_type == GGML_TYPE_F16) {
            const ggml_fp16_t zero_h    = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t neg_inf_h = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
            mask_f16_buf_.assign(mask_elems, neg_inf_h);
            for (size_t i = 0; i < n_tokens; ++i) {
                const size_t unmasked = std::min<size_t>(static_cast<size_t>(n_kv_read), n_past + i + 1);
                std::fill_n(mask_f16_buf_.data() + i * static_cast<size_t>(n_kv_read), unmasked, zero_h);
            }
            ggml_backend_tensor_set_async(primary_backend, dev_kq_mask_, mask_f16_buf_.data(), 0, mask_elems * sizeof(ggml_fp16_t));
        } else {
            mask_f32_buf_.assign(mask_elems, -std::numeric_limits<float>::infinity());
            for (size_t i = 0; i < n_tokens; ++i) {
                const size_t unmasked = std::min<size_t>(static_cast<size_t>(n_kv_read), n_past + i + 1);
                std::fill_n(mask_f32_buf_.data() + i * static_cast<size_t>(n_kv_read), unmasked, 0.0f);
            }
            ggml_backend_tensor_set_async(primary_backend, dev_kq_mask_, mask_f32_buf_.data(), 0, mask_elems * sizeof(float));
        }
    }

    if (has_swa_ && dev_kq_mask_swa_) {
        const size_t mask_elems = static_cast<size_t>(n_kv_read) * n_tokens;
        const size_t swa_win    = static_cast<size_t>(std::max<int32_t>(1, cfg.sliding_window));
        if (mask_type == GGML_TYPE_F16) {
            const ggml_fp16_t zero_h    = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t neg_inf_h = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
            mask_swa_f16_buf_.assign(mask_elems, neg_inf_h);
            for (size_t i = 0; i < n_tokens; ++i) {
                const size_t end_j   = std::min<size_t>(static_cast<size_t>(n_kv_read), n_past + i + 1);
                const size_t start_j = (n_past + i + 1 > swa_win) ? (n_past + i + 1 - swa_win) : 0;
                if (end_j > start_j) {
                    std::fill_n(mask_swa_f16_buf_.data() + i * static_cast<size_t>(n_kv_read) + start_j,
                                end_j - start_j, zero_h);
                }
            }
            ggml_backend_tensor_set_async(primary_backend, dev_kq_mask_swa_, mask_swa_f16_buf_.data(),
                                          0, mask_elems * sizeof(ggml_fp16_t));
        } else {
            mask_swa_f32_buf_.assign(mask_elems, -std::numeric_limits<float>::infinity());
            for (size_t i = 0; i < n_tokens; ++i) {
                const size_t end_j   = std::min<size_t>(static_cast<size_t>(n_kv_read), n_past + i + 1);
                const size_t start_j = (n_past + i + 1 > swa_win) ? (n_past + i + 1 - swa_win) : 0;
                if (end_j > start_j) {
                    std::fill_n(mask_swa_f32_buf_.data() + i * static_cast<size_t>(n_kv_read) + start_j,
                                end_j - start_j, 0.0f);
                }
            }
            ggml_backend_tensor_set_async(primary_backend, dev_kq_mask_swa_, mask_swa_f32_buf_.data(),
                                          0, mask_elems * sizeof(float));
        }
    }

    const GraphBudget budget = estimate_graph_budget(cfg, 1);
    const size_t mask_elem_sz = (mask_type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);
    const bool needs_alloc_sync =
        (n_tokens > warmed_tokens_ ||
         static_cast<size_t>(n_kv_read) > warmed_kv_ ||
         (n_tokens == 1 && !warmed_decode_));
    ids_buf_.resize(n_tokens * K);

    // Keep any async-submitted graph's ggml_context alive until the backend synchronizes
    // (ggml-vulkan holds raw ggml_tensor* pointers in unsynced_nodes_* until sync).
    struct ggml_context * pending_async_ctx = nullptr;
    auto release_pending_after_sync = [&]() {
        if (pending_async_ctx) {
            ggml_free(pending_async_ctx);
            pending_async_ctx = nullptr;
        }
    };
    struct PendingCtxGuard {
        ggml_backend_t         backend;
        struct ggml_context *& ctx;
        ~PendingCtxGuard() {
            if (ctx) {
                if (backend) ggml_backend_synchronize(backend);
                ggml_free(ctx);
                ctx = nullptr;
            }
        }
    } pending_guard{ primary_backend, pending_async_ctx };

    for (int local_l = 0; local_l < n_local; ++local_l) {
        const LayerWeights & active_w = weights.prepare_layer(local_l);
        const LayerWeights & host_w   = weights.get_host_layer(local_l);
        const int            global_l = layer_start_ + local_l;
        const bool           is_swa   = has_swa_ && cfg.layer_is_swa(global_l);
        struct ggml_tensor * dev_curr = (local_l % 2 == 0) ? dev_h_a_ : dev_h_b_;
        struct ggml_tensor * dev_next = (local_l % 2 == 0) ? dev_h_b_ : dev_h_a_;

        // Dense layer inside a mixed dense+MoE model: runs 100% on GPU ping-pong buffers
        if (active_w.ffn_kind == FFNKind::DENSE_SWIGLU || active_w.experts_on_gpu) {
            struct ggml_context * ctx = ggml_init({ budget.ctx_bytes, nullptr, true });
            if (!ctx) return false;

            struct ggml_tensor * v_in   = ggml_view_2d(ctx, dev_curr, cfg.d_model, static_cast<int64_t>(n_tokens), dev_curr->nb[1], 0);
            struct ggml_tensor * v_out  = ggml_view_2d(ctx, dev_next, cfg.d_model, static_cast<int64_t>(n_tokens), dev_next->nb[1], 0);
            struct ggml_tensor * v_pos  = ggml_view_1d(ctx, dev_pos_ids_, static_cast<int64_t>(n_tokens), 0);
            struct ggml_tensor * v_row  = stage1_opts_.use_set_rows
                                              ? ggml_view_1d(ctx, dev_kv_row_idx_, static_cast<int64_t>(n_tokens), 0)
                                              : nullptr;
            struct ggml_tensor * mask_src = is_swa ? dev_kq_mask_swa_ : (need_mask ? dev_kq_mask_ : nullptr);
            struct ggml_tensor * v_mask = mask_src
                                              ? ggml_view_2d(ctx, mask_src, n_kv_read, static_cast<int64_t>(n_tokens),
                                                             static_cast<size_t>(n_kv_read) * mask_elem_sz, 0)
                                              : nullptr;

            struct ggml_cgraph * gf = build_dense_layer_ext_graph(
                ctx, cfg, active_w, weights.get_rope_freqs(), kv, recurrent_cache,
                local_l, static_cast<int>(n_tokens), static_cast<int>(n_past), stage1_opts_,
                v_in, v_pos, v_row, v_mask, v_out);

            ggml_backend_synchronize(primary_backend);
            release_pending_after_sync();
            if (!ggml_gallocr_alloc_graph(primary_gallocr, gf)) {
                ggml_free(ctx);
                return false;
            }
            peak_scratch_bytes = std::max(peak_scratch_bytes, ggml_gallocr_get_buffer_size(primary_gallocr, 0));
            const bool ok = (ggml_backend_graph_compute_async(primary_backend, gf) == GGML_STATUS_SUCCESS);
            if (!ok) {
                ggml_free(ctx);
                return false;
            }
            pending_async_ctx = ctx;
            continue;
        }

        // ---------------------------------------------------------------------
        // Constrained Sparse MoE Stage 1 (GPU): keep H_base/H_mid/ffn_in/weights on GPU,
        // read back ONLY selected_ids [K, T] (32 bytes at T=1!).
        // ---------------------------------------------------------------------
        {
            struct ggml_context * ctx1 = ggml_init({ budget.ctx_bytes, nullptr, true });
            if (!ctx1) return false;

            PreMoEExternalIO ext1;
            ext1.H_in       = ggml_view_2d(ctx1, dev_curr,    cfg.d_model, static_cast<int64_t>(n_tokens), dev_curr->nb[1],    0);
            ext1.pos_ids    = ggml_view_1d(ctx1, dev_pos_ids_, static_cast<int64_t>(n_tokens), 0);
            ext1.kv_row_idx = stage1_opts_.use_set_rows
                                  ? ggml_view_1d(ctx1, dev_kv_row_idx_, static_cast<int64_t>(n_tokens), 0)
                                  : nullptr;
            struct ggml_tensor * mask_src = is_swa ? dev_kq_mask_swa_ : (need_mask ? dev_kq_mask_ : nullptr);
            ext1.kq_mask    = mask_src
                                  ? ggml_view_2d(ctx1, mask_src, n_kv_read, static_cast<int64_t>(n_tokens),
                                                 static_cast<size_t>(n_kv_read) * mask_elem_sz, 0)
                                  : nullptr;
            ext1.H_base_dst = ggml_view_2d(ctx1, dev_h_base_, cfg.d_model, static_cast<int64_t>(n_tokens), dev_h_base_->nb[1], 0);
            if (active_w.has_dual_branch_moe() && dev_h_mid_) {
                ext1.H_mid_dst = ggml_view_2d(ctx1, dev_h_mid_, cfg.d_model, static_cast<int64_t>(n_tokens), dev_h_mid_->nb[1], 0);
            }
            ext1.ffn_in_dst = ggml_view_2d(ctx1, dev_ffn_in_, cfg.d_model, static_cast<int64_t>(n_tokens), dev_ffn_in_->nb[1], 0);
            ext1.w_dst      = ggml_view_3d(ctx1, dev_weights_, 1, cfg.n_experts_used, static_cast<int64_t>(n_tokens),
                                           dev_weights_->nb[1], dev_weights_->nb[2], 0);

            PreMoEGraphIO pre = build_layer_pre_moe_graph(
                ctx1, cfg, active_w, weights.get_rope_freqs(), kv, recurrent_cache,
                local_l, static_cast<int>(n_tokens), static_cast<int>(n_past), stage1_opts_, &ext1);

            if (needs_alloc_sync) {
                ggml_backend_synchronize(primary_backend);
                release_pending_after_sync();
            }
            if (!ggml_gallocr_alloc_graph(primary_gallocr, pre.graph)) {
                std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Stage-1 gallocr alloc failed at local layer %d\n", local_l);
                ggml_free(ctx1);
                return false;
            }
            peak_scratch_bytes = std::max(peak_scratch_bytes, ggml_gallocr_get_buffer_size(primary_gallocr, 0));

            bool ok = true;
            try {
                if (ggml_backend_graph_compute_async(primary_backend, pre.graph) != GGML_STATUS_SUCCESS) {
                    ok = false;
                } else {
                    // Stream-ordered D2H copy + backend sync guarantees pre.graph (on non-blocking CUDA
                    // stream) and prior async Stage-2 wave both finished before CPU inspects ids_buf_.
                    ggml_backend_tensor_get_async(primary_backend, pre.selected_ids, ids_buf_.data(),
                                                  0, ids_buf_.size() * sizeof(int32_t));
                    ggml_backend_synchronize(primary_backend);
                    release_pending_after_sync();
                }
            } catch (const std::exception & e) {
                std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Stage-1 exception at layer %d: %s\n", local_l, e.what());
                ok = false;
            } catch (...) {
                ok = false;
            }
            ggml_free(ctx1);
            if (!ok) return false;
        }

        // ---------------------------------------------------------------------
        // Constrained Sparse MoE Stage 2
        // ---------------------------------------------------------------------
        auto execute_host_cpu_stage2 = [&]() -> bool {
            h_base_buf_.resize(n_tokens * D);
            ffn_in_buf_.resize(n_tokens * D);
            weights_buf_.resize(n_tokens * K);
            h_out_tmp_.resize(n_tokens * D);

            ggml_backend_tensor_get_async(primary_backend, dev_h_base_,  h_base_buf_.data(),  0, h_base_buf_.size()  * sizeof(float));
            if (active_w.has_dual_branch_moe() && dev_h_mid_) {
                h_mid_buf_.resize(n_tokens * D);
                ggml_backend_tensor_get_async(primary_backend, dev_h_mid_, h_mid_buf_.data(), 0, h_mid_buf_.size() * sizeof(float));
            }
            ggml_backend_tensor_get_async(primary_backend, dev_ffn_in_,  ffn_in_buf_.data(),  0, ffn_in_buf_.size()  * sizeof(float));
            ggml_backend_tensor_get_async(primary_backend, dev_weights_, weights_buf_.data(), 0, weights_buf_.size() * sizeof(float));
            ggml_backend_synchronize(primary_backend);

            if (!run_stage2_host_cpu(local_l, cfg, host_w, n_tokens, h_out_tmp_.data())) {
                return false;
            }
            ggml_backend_tensor_set_async(primary_backend, dev_next, h_out_tmp_.data(), 0, h_out_tmp_.size() * sizeof(float));
            return true;
        };

        if (active_mode_ == MoEExecutionMode::HOST_CPU) {
            if (!execute_host_cpu_stage2()) {
                return false;
            }
            continue;
        }

        // GPU_CACHE mode: plan waves
        if (!cache_.plan_waves(local_l, ids_buf_.data(),
                               static_cast<int>(K), static_cast<int>(n_tokens), cfg.n_experts, waves_)) {
            std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Wave planning failed at local layer %d\n", local_l);
            return false;
        }

        // Hybrid Prefill CPU Bypass:
        // During multi-token prefill on GPU, overflow layers with heavy cache-miss transfer volume
        // (>=32 MiB uncached AND >=50% miss ratio, or multi-wave pressure >=8 MiB) would otherwise
        // stream hundreds of MB over PCIe AND evict pre-warmed/hot experts needed for decode.
        // Running those overflow prefill layers directly on the zero-copy mmap CPU threadpool avoids
        // both PCIe upload latency and cache thrash, while keeping decode (n_tokens == 1) and
        // pre-warmed GPU layers 100% on GPU.
        constexpr size_t kPrefillCpuBypassMinTokens      = 8;
        constexpr size_t kPrefillCpuBypassMinBytes       = 32ULL * 1024ULL * 1024ULL;
        constexpr size_t kPrefillCpuBypassMultiWaveBytes =  8ULL * 1024ULL * 1024ULL;
        if (is_gpu_ && n_tokens >= kPrefillCpuBypassMinTokens) {
            size_t n_unique = 0;
            size_t n_misses = 0;
            if (cache_.count_misses(local_l, ids_buf_.data(),
                                    static_cast<int>(K), static_cast<int>(n_tokens), cfg.n_experts,
                                    n_unique, n_misses)) {
                const size_t miss_bytes = n_misses * cache_.slot_bytes_for_layer(local_l);
                const bool high_miss_overflow =
                    (miss_bytes >= kPrefillCpuBypassMinBytes && n_misses * 2 >= n_unique);
                const bool heavy_multi_wave =
                    (waves_.size() > 1 && miss_bytes >= kPrefillCpuBypassMultiWaveBytes);
                if ((heavy_multi_wave || high_miss_overflow) && ensure_cpu_expert_backend()) {
                    if (!execute_host_cpu_stage2()) {
                        return false;
                    }
                    cache_.record_cpu_bypass();
                    continue;
                }
            }
        }

        const bool single_wave_fast =
            (waves_.size() == 1 &&
             waves_[0].token_indices.size() == n_tokens &&
             static_cast<size_t>(waves_[0].k_len) == K &&
             waves_[0].k_start == 0);

        if (single_wave_fast) {
            // ZERO-BOUNCE FAST PATH: ffn_in, weights, H_base, H_mid, and H_out stay 100% on GPU!
            // Only wave_slot_ids_ (K * T * 4 bytes = 32 bytes at T=1) crosses PCIe!
            if (!cache_.prepare_wave(primary_backend, local_l, host_w, waves_[0], wave_slot_ids_)) {
                std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Cache wave preparation failed at local layer %d\n", local_l);
                return false;
            }
            const MoEExpertCache::BankTensors bank = cache_.get_bank_for_layer(local_l);
            if (!bank.valid()) return false;
            const ExpertBankView bv{ bank.gate_up, bank.gate, bank.up, bank.down };

            struct ggml_context * ctx2 = ggml_init({ budget.ctx_bytes, nullptr, true });
            if (!ctx2) return false;

            RoutedExpertsExternalIO ext2;
            ext2.ffn_in          = ggml_view_2d(ctx2, dev_ffn_in_, cfg.d_model, static_cast<int64_t>(n_tokens), dev_ffn_in_->nb[1], 0);
            ext2.weights         = ggml_view_3d(ctx2, dev_weights_, 1, cfg.n_experts_used, static_cast<int64_t>(n_tokens),
                                                dev_weights_->nb[1], dev_weights_->nb[2], 0);
            ext2.H_base          = ggml_view_2d(ctx2, dev_h_base_, cfg.d_model, static_cast<int64_t>(n_tokens), dev_h_base_->nb[1], 0);
            if (active_w.has_dual_branch_moe() && dev_h_mid_) {
                ext2.H_mid           = ggml_view_2d(ctx2, dev_h_mid_, cfg.d_model, static_cast<int64_t>(n_tokens), dev_h_mid_->nb[1], 0);
                ext2.ffn_post_norm_2 = active_w.ffn_post_norm_2;
                ext2.ffn_post_norm   = active_w.ffn_post_norm;
            }
            ext2.layer_out_scale = active_w.layer_out_scale;
            ext2.H_out_dst       = ggml_view_2d(ctx2, dev_next,    cfg.d_model, static_cast<int64_t>(n_tokens), dev_next->nb[1],    0);

            RoutedExpertsGraphIO exp = build_routed_experts_graph(
                ctx2, cfg, bv,
                static_cast<int>(K), static_cast<int>(n_tokens), use_swiglu_experts_, &ext2);

            if (needs_alloc_sync) {
                ggml_backend_synchronize(primary_backend);
                release_pending_after_sync();
            }
            if (!ggml_gallocr_alloc_graph(primary_gallocr, exp.graph)) {
                std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Stage-2 gallocr alloc failed at local layer %d\n", local_l);
                ggml_free(ctx2);
                return false;
            }
            peak_scratch_bytes = std::max(peak_scratch_bytes, ggml_gallocr_get_buffer_size(primary_gallocr, 0));

            bool ok = true;
            try {
                ggml_backend_tensor_set_async(primary_backend, exp.expert_ids, wave_slot_ids_.data(),
                                              0, wave_slot_ids_.size() * sizeof(int32_t));
                if (ggml_backend_graph_compute_async(primary_backend, exp.graph) != GGML_STATUS_SUCCESS) {
                    ok = false;
                }
            } catch (const std::exception & e) {
                std::fprintf(stderr, "[-] ConstrainedMoEExecutor: Stage-2 exception at layer %d: %s\n", local_l, e.what());
                ok = false;
            } catch (...) {
                ok = false;
            }
            if (!ok) {
                ggml_free(ctx2);
                return false;
            }
            pending_async_ctx = ctx2;
        } else {
            // Multi-wave fallback (tight N_slots < K or large prefill touching > N_slots unique experts)
            h_base_buf_.resize(n_tokens * D);
            ffn_in_buf_.resize(n_tokens * D);
            weights_buf_.resize(n_tokens * K);
            h_out_tmp_.resize(n_tokens * D);

            ggml_backend_tensor_get_async(primary_backend, dev_h_base_,  h_base_buf_.data(),  0, h_base_buf_.size()  * sizeof(float));
            if (active_w.has_dual_branch_moe() && dev_h_mid_) {
                h_mid_buf_.resize(n_tokens * D);
                ggml_backend_tensor_get_async(primary_backend, dev_h_mid_, h_mid_buf_.data(), 0, h_mid_buf_.size() * sizeof(float));
            }
            ggml_backend_tensor_get_async(primary_backend, dev_ffn_in_,  ffn_in_buf_.data(),  0, ffn_in_buf_.size()  * sizeof(float));
            ggml_backend_tensor_get_async(primary_backend, dev_weights_, weights_buf_.data(), 0, weights_buf_.size() * sizeof(float));
            ggml_backend_synchronize(primary_backend);

            if (!run_stage2_gpu_cache_multiwave(local_l, cfg, host_w, primary_backend, primary_gallocr,
                                                n_tokens, h_out_tmp_.data(), peak_scratch_bytes)) {
                return false;
            }
            ggml_backend_tensor_set_async(primary_backend, dev_next, h_out_tmp_.data(), 0, h_out_tmp_.size() * sizeof(float));
        }
    }

    // Tail: apply final RMSNorm directly on GPU if tail stage, then download H_L ONCE
    struct ggml_tensor * dev_final = (n_local % 2 == 0) ? dev_h_a_ : dev_h_b_;
    bool tail_ok = true;
    if (need_final_norm) {
        const size_t final_ctx_bytes = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        struct ggml_context * gctx = ggml_init({ final_ctx_bytes, nullptr, true });
        if (!gctx) return false;

        struct ggml_tensor * v_fin = ggml_view_2d(gctx, dev_final, cfg.d_model, static_cast<int64_t>(n_tokens), dev_final->nb[1], 0);
        FinalNormGraphIO f_io = build_final_norm_graph(
            gctx, cfg, weights.get_output_norm(), static_cast<int>(n_tokens), v_fin);

        if (needs_alloc_sync) {
            ggml_backend_synchronize(primary_backend);
            release_pending_after_sync();
        }
        if (!ggml_gallocr_alloc_graph(primary_gallocr, f_io.graph)) {
            ggml_free(gctx);
            return false;
        }
        try {
            if (ggml_backend_graph_compute_async(primary_backend, f_io.graph) != GGML_STATUS_SUCCESS) {
                tail_ok = false;
            } else {
                ggml_backend_tensor_get_async(primary_backend, f_io.H_out, H_out, 0, n_tokens * D * sizeof(float));
                ggml_backend_synchronize(primary_backend);
                release_pending_after_sync();
            }
        } catch (...) {
            tail_ok = false;
        }
        ggml_free(gctx);
    } else {
        ggml_backend_tensor_get_async(primary_backend, dev_final, H_out, 0, n_tokens * D * sizeof(float));
        ggml_backend_synchronize(primary_backend);
        release_pending_after_sync();
    }

    if (tail_ok) {
        warmed_tokens_ = std::max(warmed_tokens_, n_tokens);
        warmed_kv_     = std::max(warmed_kv_, static_cast<size_t>(n_kv_read));
        if (n_tokens == 1) warmed_decode_ = true;
    }
    return tail_ok;
}

bool ConstrainedMoEExecutor::forward_layer(int                        local_layer_idx,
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
                                           size_t &                   peak_scratch_bytes) {
    if (!active_ || !primary_backend || !primary_gallocr || !H_in || !pos_ids || !kq_mask || !H_out || n_tokens == 0) {
        return false;
    }

    const size_t D       = static_cast<size_t>(cfg.d_model);
    const size_t K       = static_cast<size_t>(cfg.n_experts_used);
    const size_t n_total = n_past + n_tokens;
    const GraphBudget budget = estimate_graph_budget(cfg, 1);

    FusedGraphOptions single_opts;
    single_opts.use_swiglu          = stage1_opts_.use_swiglu;
    single_opts.global_layer_offset = layer_start_;

    struct ggml_context * ctx1 = ggml_init({ budget.ctx_bytes, nullptr, true });
    if (!ctx1) return false;

    PreMoEGraphIO pre = build_layer_pre_moe_graph(
        ctx1, cfg, active_w, rope_freqs, kv, recurrent_cache,
        local_layer_idx, static_cast<int>(n_tokens), static_cast<int>(n_past), single_opts, nullptr);

    if (!ggml_gallocr_alloc_graph(primary_gallocr, pre.graph)) {
        ggml_free(ctx1);
        return false;
    }
    peak_scratch_bytes = std::max(peak_scratch_bytes, ggml_gallocr_get_buffer_size(primary_gallocr, 0));

    h_base_buf_.resize(n_tokens * D);
    if (pre.H_mid) h_mid_buf_.resize(n_tokens * D);
    ffn_in_buf_.resize(n_tokens * D);
    ids_buf_.resize(n_tokens * K);
    weights_buf_.resize(n_tokens * K);

    try {
        ggml_backend_tensor_set(pre.H_in, H_in, 0, n_tokens * D * sizeof(float));
        if (pre.pos_ids) {
            ggml_backend_tensor_set(pre.pos_ids, pos_ids, 0, n_tokens * sizeof(int32_t));
        }
        if (pre.kq_mask) {
            ggml_backend_tensor_set(pre.kq_mask, kq_mask, 0, n_total * n_tokens * sizeof(float));
        }
        if (ggml_backend_graph_compute(primary_backend, pre.graph) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx1);
            return false;
        }
        ggml_backend_tensor_get(pre.H_base,          h_base_buf_.data(),  0, h_base_buf_.size()  * sizeof(float));
        if (pre.H_mid) {
            ggml_backend_tensor_get(pre.H_mid,       h_mid_buf_.data(),   0, h_mid_buf_.size()   * sizeof(float));
        }
        ggml_backend_tensor_get(pre.ffn_in,          ffn_in_buf_.data(),  0, ffn_in_buf_.size()  * sizeof(float));
        ggml_backend_tensor_get(pre.selected_ids,    ids_buf_.data(),     0, ids_buf_.size()     * sizeof(int32_t));
        ggml_backend_tensor_get(pre.routing_weights, weights_buf_.data(), 0, weights_buf_.size() * sizeof(float));
    } catch (...) {
        ggml_free(ctx1);
        return false;
    }
    ggml_free(ctx1);

    if (active_mode_ == MoEExecutionMode::HOST_CPU) {
        return run_stage2_host_cpu(local_layer_idx, cfg, host_w, n_tokens, H_out);
    }

    if (!cache_.plan_waves(local_layer_idx, ids_buf_.data(),
                           static_cast<int>(K), static_cast<int>(n_tokens), cfg.n_experts, waves_)) {
        return false;
    }
    return run_stage2_gpu_cache_multiwave(local_layer_idx, cfg, host_w, primary_backend, primary_gallocr,
                                          n_tokens, H_out, peak_scratch_bytes);
}

} // namespace reasoner
} // namespace opengp
