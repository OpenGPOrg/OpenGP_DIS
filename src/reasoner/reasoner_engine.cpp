#include "reasoner/reasoner_engine.h"
#include "reasoner/layer_graph.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <thread>

namespace opengp {
namespace reasoner {

namespace {

float compute_l2_norm(const float * vec, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
    }
    return static_cast<float>(std::sqrt(sum));
}

bool graph_ops_supported(ggml_backend_t       backend,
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

} // namespace

ReasoningEngine::ReasoningEngine() = default;

ReasoningEngine::~ReasoningEngine() {
    cleanup();
}

int ReasoningEngine::active_pad_kv_stride() const {
    if (!gpu_use_flash_attn_) return 0;
    if (backend_kind_ == GpuBackendKind::CUDA) return 256;
    if (backend_kind_ == GpuBackendKind::VULKAN && gpu_use_set_rows_) return 64;
    return 0;
}

void ReasoningEngine::invalidate_decode_cache() {
    if (decode_cache_.gctx) {
        ggml_free(decode_cache_.gctx);
        decode_cache_.gctx = nullptr;
    }
    decode_cache_.io               = LayerGraphIO{};
    decode_cache_.n_fused          = 0;
    decode_cache_.apply_final_norm = false;
    decode_cache_.n_kv_read        = 0;
    decode_cache_.allocated        = false;
}

void ReasoningEngine::cleanup() {
    invalidate_decode_cache();
    if (gallocr_) {
        ggml_gallocr_free(gallocr_);
        gallocr_ = nullptr;
    }
    // Release backend-owned buffers before freeing the backend itself
    constrained_moe_.release();
    recurrent_cache_.release();
    kv_cache_.release();
    weights_.release();
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    if (cpu_threadpool_) {
        ggml_threadpool_free(cpu_threadpool_);
        cpu_threadpool_ = nullptr;
    }
    if (gctx_) {
        gguf_free(gctx_);
        gctx_ = nullptr;
    }
    backend_kind_       = GpuBackendKind::NONE;
    is_gpu_             = false;
    is_igpu_            = false;
    all_standard_attn_  = true;
    gpu_use_flash_attn_ = false;
    gpu_use_swiglu_     = false;
    gpu_use_set_rows_   = false;
    is_initialized_            = false;
    active_ctx_size_           = 0;
    active_prefill_chunk_size_ = 512;
    peak_scratch_bytes_        = 0;
}

bool ReasoningEngine::init_backend() {
    const bool want_gpu = (options_.device == DevicePreference::GPU || options_.device == DevicePreference::AUTO);

    if (want_gpu) {
        const bool allow_slow_igpu = (options_.device == DevicePreference::GPU);
        GpuBackendSelection sel = select_gpu_backend(options_.gpu_device_id, options_.n_threads, allow_slow_igpu);
        if (sel.backend) {
            backend_      = sel.backend;
            backend_kind_ = sel.kind;
            backend_name_ = sel.label;
            is_gpu_       = true;
            is_igpu_      = sel.is_igpu;
            return true;
        }

        if (options_.device == DevicePreference::GPU) {
            const char * reason = sel.fail_reason.empty()
                                      ? "no CUDA, Metal, or Vulkan GPU device available"
                                      : sel.fail_reason.c_str();
            std::fprintf(stderr, "[-] ReasoningEngine: GPU requested, but no GPU backend available (%s)\n",
                         reason);
            return false;
        }

        if (!sel.fail_reason.empty()) {
            std::fprintf(stderr, "[!] ReasoningEngine: %s — falling back to CPU\n",
                         sel.fail_reason.c_str());
        }
    }

    // Multi-threaded CPU backend (primary when CPU-only, automatic fallback when no GPU)
    backend_ = ggml_backend_cpu_init();
    if (!backend_) {
        std::fprintf(stderr, "[-] ReasoningEngine: ggml_backend_cpu_init failed\n");
        return false;
    }
    active_threads_ = (options_.n_threads > 0) ? options_.n_threads : detect_optimal_cpu_threads();
    ggml_backend_cpu_set_n_threads(backend_, active_threads_);
    {
        struct ggml_threadpool_params tp_params = ggml_threadpool_params_default(active_threads_);
        tp_params.poll                          = 0; // Sleep on condvar between graph computes (no cross-pool spin contention)
        cpu_threadpool_                         = ggml_threadpool_new(&tp_params);
        if (cpu_threadpool_) {
            ggml_backend_cpu_set_threadpool(backend_, cpu_threadpool_);
        }
    }

    backend_kind_ = GpuBackendKind::NONE;
    backend_name_ = "CPU (" + std::to_string(active_threads_) + " threads)";
    is_gpu_       = false;
    is_igpu_      = false;
    return true;
}

void ReasoningEngine::probe_gpu_fused_ops() {
    gpu_use_flash_attn_ = false;
    gpu_use_swiglu_     = false;
    gpu_use_set_rows_   = false;
    if (constrained_moe_.is_active()) {
        const int max_probe_tokens = (active_ctx_size_ >= 2) ? 2 : 1;
        constrained_moe_.probe_ops(
            config_, weights_, backend_, backend_kind_, kv_cache_, &recurrent_cache_, max_probe_tokens);
        gpu_use_flash_attn_ = constrained_moe_.is_flash_attn_active();
        gpu_use_swiglu_     = constrained_moe_.is_swiglu_active();
        gpu_use_set_rows_   = constrained_moe_.is_set_rows_active();
        return;
    }
    const int n_fused_candidates = is_gpu_ ? weights_.get_n_resident_layers() : layer_range_.count();
    if (!backend_ || layer_range_.count() <= 0 || n_fused_candidates <= 0) {
        return;
    }

    const int max_probe_tokens = (active_ctx_size_ >= 2) ? 2 : 1;

    // Include prefix covering the first global attention layer, first SWA attention layer (if any),
    // and first sparse MoE layer (if any) so all distinct layer layouts/head dims are probed.
    int probe_count = 1;
    bool found_global_attn = false;
    bool found_swa_attn    = !config_.has_swa();
    bool found_moe         = !config_.is_moe();
    bool all_dhead_mult8   = true;
    for (int l = 0; l < n_fused_candidates; ++l) {
        const LayerWeights & lw       = weights_.prepare_layer(l);
        const int            global_l = layer_range_.start + l;
        if (lw.kind != LayerKind::GATED_DELTANET_SSM) {
            if ((config_.layer_d_head_k(global_l) % 8 != 0) || (config_.layer_d_head_v(global_l) % 8 != 0)) {
                all_dhead_mult8 = false;
            }
            const bool is_swa = config_.has_swa() && config_.layer_is_swa(global_l);
            if (is_swa && !found_swa_attn) {
                probe_count    = std::max(probe_count, l + 1);
                found_swa_attn = true;
            } else if (!is_swa && !found_global_attn) {
                probe_count       = std::max(probe_count, l + 1);
                found_global_attn = true;
            }
        }
        if (!found_moe && lw.ffn_kind == FFNKind::SPARSE_MOE) {
            probe_count = std::max(probe_count, l + 1);
            found_moe   = true;
        }
    }
    std::vector<const LayerWeights *> probe_layers;
    probe_layers.reserve(static_cast<size_t>(probe_count));
    for (int l = 0; l < probe_count; ++l) {
        probe_layers.push_back(&weights_.prepare_layer(l));
    }

    const GraphBudget probe_budget = estimate_graph_budget(config_, static_cast<size_t>(probe_count));
    const size_t probe_ctx_bytes   = probe_budget.ctx_bytes;

    auto probe_fused_variant = [&](bool try_fa, bool try_swiglu, bool try_set_rows) -> bool {
        for (int n_tok = 1; n_tok <= max_probe_tokens; ++n_tok) {
            struct ggml_context * gctx = ggml_init({ probe_ctx_bytes, nullptr, true });
            if (!gctx) return false;
            FusedGraphOptions fopts;
            fopts.use_flash_attn      = try_fa;
            fopts.use_swiglu          = try_swiglu;
            fopts.use_set_rows        = try_set_rows;
            fopts.apply_final_norm    = false;
            fopts.global_layer_offset = layer_range_.start;
            fopts.pad_kv_stride       = (backend_kind_ == GpuBackendKind::CUDA && try_fa)
                                            ? 256
                                            : ((backend_kind_ == GpuBackendKind::VULKAN && try_fa && try_set_rows) ? 64 : 0);
            LayerGraphIO io = build_fused_layers_graph(
                gctx, config_, probe_layers, weights_.get_rope_freqs(), nullptr, kv_cache_,
                &recurrent_cache_, n_tok, 0, fopts);
            const bool ok = graph_ops_supported(backend_, io.graph, "gpu fused probe", nullptr);
            ggml_free(gctx);
            if (!ok) return false;
        }
        return true;
    };

    try {
        if (all_dhead_mult8) {
            gpu_use_flash_attn_ = probe_fused_variant(/*try_fa=*/true, /*try_swiglu=*/false, /*try_set_rows=*/false);
        }
        gpu_use_swiglu_   = probe_fused_variant(gpu_use_flash_attn_, /*try_swiglu=*/true, /*try_set_rows=*/false);
        gpu_use_set_rows_ = probe_fused_variant(gpu_use_flash_attn_, gpu_use_swiglu_, /*try_set_rows=*/true);
    } catch (...) {
        gpu_use_flash_attn_ = false;
        gpu_use_swiglu_     = false;
        gpu_use_set_rows_   = false;
    }
}

bool ReasoningEngine::preflight_gpu_ops(std::string & unsupported_desc) {
    if (!backend_) {
        return true;
    }
    if (constrained_moe_.is_active()) {
        const int max_probe_tokens = (active_ctx_size_ >= 2) ? 2 : 1;
        return constrained_moe_.preflight(
            config_, weights_, backend_, kv_cache_, &recurrent_cache_,
            max_probe_tokens, unsupported_desc);
    }
    if (!is_gpu_) {
        return true;
    }
    // Always preflight Vulkan (driver-dependent op/quant coverage) and any GPU backend running MoE
    if (backend_kind_ != GpuBackendKind::VULKAN && !config_.is_moe()) {
        return true;
    }

    try {
        std::vector<int> layers_to_check;
        const int n_local = layer_range_.count();
        auto add_unique_layer = [&](int l) {
            if (std::find(layers_to_check.begin(), layers_to_check.end(), l) == layers_to_check.end()) {
                layers_to_check.push_back(l);
            }
        };
        if (n_local > 0) {
            add_unique_layer(0);
            if (config_.has_swa()) {
                bool saw_swa    = config_.layer_is_swa(layer_range_.start);
                bool saw_global = !saw_swa;
                for (int l = 1; l < n_local && (!saw_swa || !saw_global); ++l) {
                    const bool is_swa = config_.layer_is_swa(layer_range_.start + l);
                    if (is_swa && !saw_swa) {
                        add_unique_layer(l);
                        saw_swa = true;
                    } else if (!is_swa && !saw_global) {
                        add_unique_layer(l);
                        saw_global = true;
                    }
                }
            }
            if (config_.is_moe()) {
                for (int l = 1; l < n_local; ++l) {
                    if (weights_.prepare_layer(l).ffn_kind == FFNKind::SPARSE_MOE) {
                        add_unique_layer(l);
                        break;
                    }
                }
            }
            if (n_local > 1) {
                add_unique_layer(n_local - 1);
            }
        }

        const int max_probe_tokens = (active_ctx_size_ >= 2) ? 2 : 1;
        const GraphBudget layer_budget = estimate_graph_budget(config_, 1);

        for (int local_l : layers_to_check) {
            const LayerWeights & lw = weights_.prepare_layer(local_l);
            for (int n_tok = 1; n_tok <= max_probe_tokens; ++n_tok) {
                struct ggml_context * gctx = ggml_init({ layer_budget.ctx_bytes, nullptr, true });
                if (!gctx) {
                    unsupported_desc = "preflight ggml_init failed";
                    return false;
                }
                LayerGraphIO io = build_layer_graph(
                    gctx, config_, lw, weights_.get_rope_freqs(), kv_cache_, &recurrent_cache_,
                    local_l, n_tok, 0, layer_range_.start + local_l);
                const bool ok = graph_ops_supported(backend_, io.graph, "layer graph", &unsupported_desc);
                ggml_free(gctx);
                if (!ok) return false;
            }
        }

        if (layer_range_.should_apply_final_norm(config_.n_layers)) {
            const size_t ctx_bytes = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
            struct ggml_context * gctx = ggml_init({ ctx_bytes, nullptr, true });
            if (!gctx) {
                unsupported_desc = "preflight final_norm ggml_init failed";
                return false;
            }
            FinalNormGraphIO f_io = build_final_norm_graph(gctx, config_, weights_.get_output_norm(), 1);
            const bool ok = graph_ops_supported(backend_, f_io.graph, "final_norm graph", &unsupported_desc);
            ggml_free(gctx);
            if (!ok) return false;
        }
        return true;
    } catch (const std::exception & e) {
        unsupported_desc = std::string("preflight exception: ") + e.what();
        return false;
    } catch (...) {
        unsupported_desc = "preflight unknown exception";
        return false;
    }
}

void ReasoningEngine::warmup_gpu_backend() {
    if (backend_kind_ != GpuBackendKind::CUDA || !is_initialized_ ||
        constrained_moe_.is_active() || weights_.get_n_resident_layers() <= 0 || active_ctx_size_ < 1) {
        return;
    }

    std::vector<float> zero_h(static_cast<size_t>(config_.d_model), 0.0f);
    std::vector<float> dummy_out(static_cast<size_t>(config_.d_model), 0.0f);
    const int32_t      pos0  = 0;
    const float        mask0 = 0.0f;

    forward_gpu_fused_prefix(1, /*apply_final_norm=*/false, zero_h.data(), &pos0, &mask0,
                             1, 0, dummy_out.data());

    reset_kv_cache();
    peak_scratch_bytes_ = 0;
}

bool ReasoningEngine::initialize(const std::string &      gguf_filepath,
                                 const ReasoningOptions & options) {
    return initialize_impl(gguf_filepath, options, options.device == DevicePreference::AUTO);
}

bool ReasoningEngine::initialize_impl(const std::string &      gguf_filepath,
                                      const ReasoningOptions & options,
                                      bool                     allow_gpu_fallback) {
    cleanup();
    options_ = options;

    struct gguf_init_params gparams = { /*no_alloc=*/true, /*ctx=*/nullptr };
    gctx_ = gguf_init_from_file(gguf_filepath.c_str(), gparams);
    if (!gctx_) {
        std::fprintf(stderr, "[-] ReasoningEngine: Failed to open GGUF '%s'\n", gguf_filepath.c_str());
        return false;
    }

    if (!config_.load_from_gguf(gctx_, options_)) {
        cleanup();
        return false;
    }

    // Resolve and validate owned layer slice [start, end)
    layer_range_ = options_.layers;
    if (layer_range_.end < 0) {
        layer_range_.end = config_.n_layers;
    }
    if (layer_range_.start < 0 || layer_range_.end > config_.n_layers || layer_range_.start >= layer_range_.end) {
        std::fprintf(stderr, "[-] ReasoningEngine: Invalid layer range [%d, %d) for n_layers=%d\n",
                     layer_range_.start, layer_range_.end, config_.n_layers);
        cleanup();
        return false;
    }
    layer_range_.apply_final_norm = layer_range_.should_apply_final_norm(config_.n_layers) ? 1 : 0;

    if (!init_backend()) {
        cleanup();
        return false;
    }

    auto fallback_to_cpu = [&](const std::string & reason) -> bool {
        if (allow_gpu_fallback && is_gpu_) {
            std::fprintf(stderr, "[!] ReasoningEngine: %s — re-initializing on CPU\n", reason.c_str());
            ReasoningOptions cpu_opts = options;
            cpu_opts.device = DevicePreference::CPU;
            return initialize_impl(gguf_filepath, cpu_opts, /*allow_gpu_fallback=*/false);
        }
        cleanup();
        return false;
    };

    try {
        const std::vector<LayerKind> layer_kinds = WeightStore::detect_layer_kinds(gctx_, config_, layer_range_);
        all_standard_attn_ = std::all_of(layer_kinds.begin(), layer_kinds.end(), [](LayerKind k) {
            return k == LayerKind::STANDARD_ATTENTION;
        });

        // 1. Fixed O(1) recurrent states for SSM layers (no-op if pure Attention)
        if (!recurrent_cache_.init(config_, layer_kinds, backend_)) {
            return fallback_to_cpu("Vulkan recurrent cache init failed");
        }

        // 2. Sparse KV cache for Attention layers only
        if (!kv_cache_.init(config_, layer_kinds, backend_, options_.kv_precision, layer_range_.start)) {
            return fallback_to_cpu("Vulkan KV cache init failed");
        }

        // Allocate fixed KV cache upfront (default 512 tokens), halving by 2 if memory is insufficient
        const size_t requested_ctx = (options_.ctx_size > 0) ? options_.ctx_size : 512;
        size_t       target_ctx    = requested_ctx;

        const float util = std::clamp(options_.vram_utilization, 0.10f, 0.95f);
        size_t max_kv_vram        = 0;
        size_t igpu_total_budget  = 0;
        const bool is_vulkan_igpu = (backend_kind_ == GpuBackendKind::VULKAN && is_igpu_);

        if (is_gpu_) {
            size_t free_vram = 0, total_vram = 0;
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
            if (dev) {
                ggml_backend_dev_memory(dev, &free_vram, &total_vram);
            }
            size_t usable_vram = static_cast<size_t>(static_cast<double>(free_vram) * util);
            if (is_vulkan_igpu) {
                // On integrated GPUs, Vulkan heaps are shared system RAM already used by the OS and mmap
                igpu_total_budget = std::min(usable_vram, free_vram / 2);
                usable_vram       = igpu_total_budget;
                std::fprintf(stderr,
                             "[!] ReasoningEngine: Vulkan iGPU detected (shared system memory) — "
                             "capping GPU budget to %.1f MB (of %.1f MB reported free)\n",
                             usable_vram / (1024.0 * 1024.0),
                             free_vram / (1024.0 * 1024.0));
            }
            size_t min_non_kv = 512ULL * 1024ULL * 1024ULL; // Reserve headroom for staging layer + scratch
            max_kv_vram       = (usable_vram > min_non_kv) ? (usable_vram - min_non_kv) : (usable_vram / 2);
        }

        while (target_ctx >= 1) {
            if (is_gpu_ && kv_cache_.bytes_per_token() * target_ctx > max_kv_vram) {
                target_ctx /= 2;
                continue;
            }
            if (kv_cache_.allocate(target_ctx)) {
                break;
            }
            target_ctx /= 2;
        }

        if (target_ctx == 0) {
            std::fprintf(stderr, "[-] ReasoningEngine: Unable to allocate KV cache even for 1 token\n");
            return fallback_to_cpu("Vulkan KV cache allocation failed");
        }
        if (target_ctx < requested_ctx) {
            std::printf("[!] ReasoningEngine: Insufficient memory for ctx_size=%zu, halved to ctx_size=%zu (%.2f MB KV)\n",
                        requested_ctx, target_ctx, kv_cache_.total_bytes() / (1024.0 * 1024.0));
        }
        active_ctx_size_ = target_ctx;

        // Query remaining VRAM after KV allocation so WeightStore assigns resident vs streamed layers cleanly
        size_t weight_vram_budget = 0;
        if (is_gpu_) {
            size_t free_vram = 0, total_vram = 0;
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
            if (dev) {
                ggml_backend_dev_memory(dev, &free_vram, &total_vram);
            }

            size_t usable_vram = static_cast<size_t>(static_cast<double>(free_vram) * util);
            if (is_vulkan_igpu) {
                const size_t state_bytes = kv_cache_.total_bytes() + recurrent_cache_.total_bytes();
                size_t remaining_cap = (igpu_total_budget > state_bytes)
                                           ? (igpu_total_budget - state_bytes)
                                           : 0;
                usable_vram = std::min(usable_vram, remaining_cap);
            }
            // Reserve scratch headroom (128 MB on Vulkan iGPU where fused FA scratch is ~64-70 MB
            // and the 50% UMA cap already protects host RAM; 256 MB on discrete GPUs).
            const size_t scratch_reserve = is_vulkan_igpu
                                               ? (128ULL * 1024ULL * 1024ULL)
                                               : (256ULL * 1024ULL * 1024ULL);
            weight_vram_budget           = (usable_vram > scratch_reserve) ? (usable_vram - scratch_reserve) : (usable_vram / 2);
        }

        if (!weights_.init(gguf_filepath, gctx_, config_, layer_range_, backend_, is_gpu_,
                           weight_vram_budget, options_.moe_mode)) {
            return fallback_to_cpu("GPU weight allocation failed");
        }

        if (!constrained_moe_.init(config_, weights_, backend_, is_gpu_, options_, options_.n_threads)) {
            return fallback_to_cpu("Constrained MoE executor init failed");
        }

        probe_gpu_fused_ops();

        // Preflight check all ops on the actual model graph before committing to GPU
        std::string unsupported_desc;
        if (!preflight_gpu_ops(unsupported_desc)) {
            if (is_gpu_ && options_.device == DevicePreference::GPU) {
                std::fprintf(stderr, "[-] ReasoningEngine: GPU preflight failed (%s)\n",
                             unsupported_desc.c_str());
                cleanup();
                return false;
            }
            return fallback_to_cpu("GPU preflight failed (" + unsupported_desc + ")");
        }

        gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        if (!gallocr_) {
            std::fprintf(stderr, "[-] ReasoningEngine: Failed to create ggml_gallocr\n");
            return fallback_to_cpu("Vulkan gallocr creation failed");
        }
        reserve_fused_scratch();
    } catch (const std::exception & e) {
        return fallback_to_cpu(std::string("Vulkan init exception: ") + e.what());
    } catch (...) {
        return fallback_to_cpu("Vulkan init unknown exception");
    }

    is_initialized_ = true;
    warmup_gpu_backend();
    return true;
}

void ReasoningEngine::reserve_fused_scratch() {
    if (!gallocr_ || !backend_ || constrained_moe_.is_active()) return;
    const int n_fused = is_gpu_ ? weights_.get_n_resident_layers() : layer_range_.count();
    if (n_fused <= 0) return;

    std::vector<const LayerWeights *> resident_layers;
    resident_layers.reserve(static_cast<size_t>(n_fused));
    for (int l = 0; l < n_fused; ++l) {
        resident_layers.push_back(&weights_.prepare_layer(l));
    }

    const bool apply_final_norm =
        (n_fused == layer_range_.count()) && layer_range_.should_apply_final_norm(config_.n_layers);
    const GraphBudget budget = estimate_graph_budget(config_, static_cast<size_t>(n_fused));
    const size_t ctx_bytes   = budget.ctx_bytes;

    // Try reserving worst-case chunked prefill scratchpad first; step down smoothly if memory is tight
    const size_t candidates[4] = {
        std::min<size_t>(active_ctx_size_, 512),
        std::min<size_t>(active_ctx_size_, 128),
        std::min<size_t>(active_ctx_size_, 32),
        1
    };
    size_t last_tried = 0;
    for (size_t n_tok : candidates) {
        if (n_tok == 0 || n_tok == last_tried) continue;
        last_tried = n_tok;
        struct ggml_context * gctx = ggml_init({ ctx_bytes, nullptr, true });
        if (!gctx) continue;

        FusedGraphOptions fopts;
        fopts.use_flash_attn      = gpu_use_flash_attn_;
        fopts.use_swiglu          = gpu_use_swiglu_;
        fopts.use_set_rows        = gpu_use_set_rows_;
        fopts.apply_final_norm    = apply_final_norm;
        fopts.pad_kv_stride       = active_pad_kv_stride();
        fopts.global_layer_offset = layer_range_.start;

        LayerGraphIO io = build_fused_layers_graph(
            gctx, config_, resident_layers, weights_.get_rope_freqs(),
            apply_final_norm ? weights_.get_output_norm() : nullptr,
            kv_cache_, &recurrent_cache_, static_cast<int>(n_tok), 0, fopts);

        const bool ok = ggml_gallocr_reserve(gallocr_, io.graph);
        if (ok) {
            peak_scratch_bytes_        = std::max(peak_scratch_bytes_, ggml_gallocr_get_buffer_size(gallocr_, 0));
            active_prefill_chunk_size_ = n_tok;
        }
        ggml_free(gctx);
        if (ok) return;
    }
}

void ReasoningEngine::reset_kv_cache() {
    kv_cache_.reset();
    recurrent_cache_.reset();
}

bool ReasoningEngine::forward_layer(int             local_layer_idx,
                                    const float *   H_in,
                                    const int32_t * pos_ids,
                                    const float *   kq_mask,
                                    size_t          n_tokens,
                                    size_t          n_past,
                                    float *         H_out) {
    if (!is_initialized_ || local_layer_idx < 0 || local_layer_idx >= layer_range_.count() ||
        !H_in || !pos_ids || !kq_mask || !H_out || n_tokens == 0) {
        return false;
    }

    const LayerWeights & lw = weights_.prepare_layer(local_layer_idx);
    if (constrained_moe_.is_active() && lw.ffn_kind == FFNKind::SPARSE_MOE && !lw.experts_on_gpu) {
        decode_cache_.allocated = false;
        return constrained_moe_.forward_layer(
            local_layer_idx, config_, lw, weights_.get_host_layer(local_layer_idx),
            weights_.get_rope_freqs(), kv_cache_, &recurrent_cache_,
            backend_, gallocr_,
            H_in, pos_ids, kq_mask, n_tokens, n_past, H_out, peak_scratch_bytes_);
    }

    const GraphBudget layer_budget = estimate_graph_budget(config_, 1);
    struct ggml_context * gctx = ggml_init({ layer_budget.ctx_bytes, nullptr, true });
    if (!gctx) return false;

    LayerGraphIO io = build_layer_graph(
        gctx, config_, lw, weights_.get_rope_freqs(), kv_cache_, &recurrent_cache_, local_layer_idx,
        static_cast<int>(n_tokens), static_cast<int>(n_past), layer_range_.start + local_layer_idx);

    decode_cache_.allocated = false;
    if (!ggml_gallocr_alloc_graph(gallocr_, io.graph)) {
        std::fprintf(stderr, "[-] ReasoningEngine: ggml_gallocr_alloc_graph failed at local layer %d (global %d)\n",
                     local_layer_idx, layer_range_.start + local_layer_idx);
        ggml_gallocr_free(gallocr_);
        gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        ggml_free(gctx);
        return false;
    }
    peak_scratch_bytes_ = std::max(peak_scratch_bytes_, ggml_gallocr_get_buffer_size(gallocr_, 0));

    const size_t d_model = static_cast<size_t>(config_.d_model);
    const size_t n_total = n_past + n_tokens;

    try {
        ggml_backend_tensor_set(io.H_in, H_in, 0, n_tokens * d_model * sizeof(float));
        if (io.pos_ids) {
            ggml_backend_tensor_set(io.pos_ids, pos_ids, 0, n_tokens * sizeof(int32_t));
        }
        if (io.kq_mask) {
            ggml_backend_tensor_set(io.kq_mask, kq_mask, 0, n_total * n_tokens * sizeof(float));
        }

        if (ggml_backend_graph_compute(backend_, io.graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[-] ReasoningEngine: Graph execution failed at local layer %d (global %d)\n",
                         local_layer_idx, layer_range_.start + local_layer_idx);
            ggml_free(gctx);
            return false;
        }

        ggml_backend_tensor_get(io.H_out, H_out, 0, n_tokens * d_model * sizeof(float));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[-] ReasoningEngine: Backend exception at local layer %d (global %d): %s\n",
                     local_layer_idx, layer_range_.start + local_layer_idx, e.what());
        ggml_free(gctx);
        return false;
    } catch (...) {
        std::fprintf(stderr, "[-] ReasoningEngine: Unknown backend exception at local layer %d (global %d)\n",
                     local_layer_idx, layer_range_.start + local_layer_idx);
        ggml_free(gctx);
        return false;
    }
    ggml_free(gctx);
    return true;
}

bool ReasoningEngine::forward_gpu_fused_prefix(int             n_fused,
                                                 bool            apply_final_norm,
                                                 const float *   H_in,
                                                 const int32_t * pos_ids,
                                                 const float *   kq_mask_f32,
                                                 size_t          n_tokens,
                                                 size_t          n_past,
                                                 float *         H_out) {
    if (!is_initialized_ || n_fused <= 0 || !H_in || !pos_ids || !H_out || n_tokens == 0) {
        return false;
    }

    const size_t d_model = static_cast<size_t>(config_.d_model);
    const size_t n_total = n_past + n_tokens;
    (void) kq_mask_f32;

    FusedGraphOptions fopts;
    fopts.use_flash_attn      = gpu_use_flash_attn_;
    fopts.use_swiglu          = gpu_use_swiglu_;
    fopts.use_set_rows        = gpu_use_set_rows_;
    fopts.apply_final_norm    = apply_final_norm;
    fopts.pad_kv_stride       = active_pad_kv_stride();
    fopts.global_layer_offset = layer_range_.start;
#ifdef OPENGP_ENABLE_DIAGNOSTICS
    if (diag_req_ && diag_req_->enabled && diag_res_) {
        for (int gl : diag_req_->global_layers) {
            if (gl >= layer_range_.start && gl < layer_range_.start + n_fused) {
                fopts.capture_global_layers.push_back(gl);
            }
        }
    }
#endif

    int desired_n_kv_read = static_cast<int>(n_total);
    if (fopts.use_flash_attn && fopts.pad_kv_stride > 0) {
        const int padded = ((static_cast<int>(n_total) + fopts.pad_kv_stride - 1) / fopts.pad_kv_stride) *
                           fopts.pad_kv_stride;
        if (static_cast<size_t>(padded) <= kv_cache_.get_capacity()) {
            desired_n_kv_read = padded;
        }
    }

    // Reuse cached 1-token decode graph when topology & KV read length are invariant (CUDA Graphs / Vulkan)
    bool can_cache_decode = (n_tokens == 1 && fopts.use_set_rows && fopts.pad_kv_stride > 0);
#ifdef OPENGP_ENABLE_DIAGNOSTICS
    if (!fopts.capture_global_layers.empty()) {
        can_cache_decode = false;
    }
#endif

    struct ggml_context * temp_gctx = nullptr;
    LayerGraphIO *        io_ptr    = nullptr;
    LayerGraphIO          temp_io;

    auto build_resident_list = [&]() {
        std::vector<const LayerWeights *> resident_layers;
        resident_layers.reserve(static_cast<size_t>(n_fused));
        for (int l = 0; l < n_fused; ++l) {
            resident_layers.push_back(&weights_.prepare_layer(l));
        }
        return resident_layers;
    };

    const GraphBudget budget = estimate_graph_budget(config_, static_cast<size_t>(n_fused));
    const size_t ctx_bytes   = budget.ctx_bytes;

    if (can_cache_decode) {
        const bool shape_match =
            decode_cache_.gctx != nullptr &&
            decode_cache_.n_fused == n_fused &&
            decode_cache_.apply_final_norm == apply_final_norm &&
            decode_cache_.n_kv_read == desired_n_kv_read;

        if (!shape_match) {
            invalidate_decode_cache();
            decode_cache_.gctx = ggml_init({ ctx_bytes, nullptr, true });
            if (!decode_cache_.gctx) return false;

            std::vector<const LayerWeights *> resident_layers = build_resident_list();
            decode_cache_.io = build_fused_layers_graph(
                decode_cache_.gctx, config_, resident_layers, weights_.get_rope_freqs(),
                apply_final_norm ? weights_.get_output_norm() : nullptr,
                kv_cache_, &recurrent_cache_, 1, static_cast<int>(n_past), fopts);
            decode_cache_.n_fused          = n_fused;
            decode_cache_.apply_final_norm = apply_final_norm;
            decode_cache_.n_kv_read        = desired_n_kv_read;
            decode_cache_.allocated        = false;
        }

        if (!decode_cache_.allocated) {
            if (!ggml_gallocr_alloc_graph(gallocr_, decode_cache_.io.graph)) {
                std::fprintf(stderr, "[-] ReasoningEngine: ggml_gallocr_alloc_graph failed for cached decode graph (%d layers)\n",
                             n_fused);
                invalidate_decode_cache();
                ggml_gallocr_free(gallocr_);
                gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
                return false;
            }
            peak_scratch_bytes_     = std::max(peak_scratch_bytes_, ggml_gallocr_get_buffer_size(gallocr_, 0));
            decode_cache_.allocated = true;
        }
        io_ptr = &decode_cache_.io;
    } else {
        decode_cache_.allocated = false;
        temp_gctx = ggml_init({ ctx_bytes, nullptr, true });
        if (!temp_gctx) return false;

        std::vector<const LayerWeights *> resident_layers = build_resident_list();
        temp_io = build_fused_layers_graph(
            temp_gctx, config_, resident_layers, weights_.get_rope_freqs(),
            apply_final_norm ? weights_.get_output_norm() : nullptr,
            kv_cache_, &recurrent_cache_, static_cast<int>(n_tokens), static_cast<int>(n_past), fopts);

        if (!ggml_gallocr_alloc_graph(gallocr_, temp_io.graph)) {
            std::fprintf(stderr, "[-] ReasoningEngine: ggml_gallocr_alloc_graph failed for fused graph (%d layers)\n",
                         n_fused);
            ggml_gallocr_free(gallocr_);
            gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
            ggml_free(temp_gctx);
            return false;
        }
        peak_scratch_bytes_ = std::max(peak_scratch_bytes_, ggml_gallocr_get_buffer_size(gallocr_, 0));
        io_ptr = &temp_io;
    }

    LayerGraphIO & io = *io_ptr;

    try {
        ggml_backend_tensor_set_async(backend_, io.H_in, H_in, 0, n_tokens * d_model * sizeof(float));
        if (io.pos_ids) {
            ggml_backend_tensor_set_async(backend_, io.pos_ids, pos_ids, 0, n_tokens * sizeof(int32_t));
        }

        if (io.kv_row_idx) {
            kv_row_idx_buf_.resize(n_tokens);
            for (size_t i = 0; i < n_tokens; ++i) {
                kv_row_idx_buf_[i] = static_cast<int64_t>(n_past + i);
            }
            ggml_backend_tensor_set_async(
                backend_, io.kv_row_idx, kv_row_idx_buf_.data(), 0, n_tokens * sizeof(int64_t));
        }

        if (io.kq_mask) {
            const size_t n_kv_read  = static_cast<size_t>(io.kq_mask->ne[0]);
            const size_t mask_elems = n_kv_read * n_tokens;
            if (io.kq_mask->type == GGML_TYPE_F16) {
                const ggml_fp16_t zero_h    = ggml_fp32_to_fp16(0.0f);
                const ggml_fp16_t neg_inf_h = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
                mask_f16_buf_.assign(mask_elems, neg_inf_h);
                for (size_t i = 0; i < n_tokens; ++i) {
                    const size_t unmasked = std::min(n_kv_read, n_past + i + 1);
                    std::fill_n(mask_f16_buf_.data() + i * n_kv_read, unmasked, zero_h);
                }
                ggml_backend_tensor_set_async(
                    backend_, io.kq_mask, mask_f16_buf_.data(), 0, mask_elems * sizeof(ggml_fp16_t));
            } else {
                mask_f32_buf_.assign(mask_elems, -std::numeric_limits<float>::infinity());
                for (size_t i = 0; i < n_tokens; ++i) {
                    const size_t unmasked = std::min(n_kv_read, n_past + i + 1);
                    std::fill_n(mask_f32_buf_.data() + i * n_kv_read, unmasked, 0.0f);
                }
                ggml_backend_tensor_set_async(
                    backend_, io.kq_mask, mask_f32_buf_.data(), 0, mask_elems * sizeof(float));
            }
        }

        if (io.kq_mask_swa) {
            const size_t n_kv_read  = static_cast<size_t>(io.kq_mask_swa->ne[0]);
            const size_t mask_elems = n_kv_read * n_tokens;
            const size_t swa_win    = static_cast<size_t>(std::max<int32_t>(1, config_.sliding_window));
            if (io.kq_mask_swa->type == GGML_TYPE_F16) {
                const ggml_fp16_t zero_h    = ggml_fp32_to_fp16(0.0f);
                const ggml_fp16_t neg_inf_h = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
                mask_swa_f16_buf_.assign(mask_elems, neg_inf_h);
                for (size_t i = 0; i < n_tokens; ++i) {
                    const size_t end_j   = std::min(n_kv_read, n_past + i + 1);
                    const size_t start_j = (n_past + i + 1 > swa_win) ? (n_past + i + 1 - swa_win) : 0;
                    if (end_j > start_j) {
                        std::fill_n(mask_swa_f16_buf_.data() + i * n_kv_read + start_j, end_j - start_j, zero_h);
                    }
                }
                ggml_backend_tensor_set_async(
                    backend_, io.kq_mask_swa, mask_swa_f16_buf_.data(), 0, mask_elems * sizeof(ggml_fp16_t));
            } else {
                mask_swa_f32_buf_.assign(mask_elems, -std::numeric_limits<float>::infinity());
                for (size_t i = 0; i < n_tokens; ++i) {
                    const size_t end_j   = std::min(n_kv_read, n_past + i + 1);
                    const size_t start_j = (n_past + i + 1 > swa_win) ? (n_past + i + 1 - swa_win) : 0;
                    if (end_j > start_j) {
                        std::fill_n(mask_swa_f32_buf_.data() + i * n_kv_read + start_j, end_j - start_j, 0.0f);
                    }
                }
                ggml_backend_tensor_set_async(
                    backend_, io.kq_mask_swa, mask_swa_f32_buf_.data(), 0, mask_elems * sizeof(float));
            }
        }

        if (ggml_backend_graph_compute_async(backend_, io.graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[-] ReasoningEngine: Fused graph execution failed (%d layers)\n", n_fused);
            if (temp_gctx) ggml_free(temp_gctx);
            return false;
        }

        ggml_backend_tensor_get_async(backend_, io.H_out, H_out, 0, n_tokens * d_model * sizeof(float));
        ggml_backend_synchronize(backend_);
#ifdef OPENGP_ENABLE_DIAGNOSTICS
        if (diag_req_ && diag_req_->enabled && diag_res_ && !io.captured_layers.empty()) {
            std::vector<size_t> matched_idx;
            for (size_t i = 0; i < n_tokens; ++i) {
                if (diag_req_->batch_positions.empty()) {
                    matched_idx.push_back(i);
                } else {
                    const size_t abs_p = static_cast<size_t>(pos_ids[i]);
                    if (std::find(diag_req_->batch_positions.begin(),
                                  diag_req_->batch_positions.end(), abs_p) != diag_req_->batch_positions.end()) {
                        matched_idx.push_back(i);
                    }
                }
            }
            if (!matched_idx.empty()) {
                std::vector<float> tmp_layer(n_tokens * d_model);
                diag_res_->d_model = d_model;
                for (const auto & kv : io.captured_layers) {
                    ggml_backend_tensor_get(kv.second, tmp_layer.data(), 0, n_tokens * d_model * sizeof(float));
                    auto & dst = diag_res_->layer_outputs[kv.first];
                    for (size_t idx : matched_idx) {
                        const float * row = tmp_layer.data() + idx * d_model;
                        dst.insert(dst.end(), row, row + d_model);
                    }
                }
            }
        }
#endif
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[-] ReasoningEngine: Fused graph exception: %s\n", e.what());
        if (temp_gctx) ggml_free(temp_gctx);
        return false;
    } catch (...) {
        std::fprintf(stderr, "[-] ReasoningEngine: Unknown fused graph exception\n");
        if (temp_gctx) ggml_free(temp_gctx);
        return false;
    }

    if (temp_gctx) ggml_free(temp_gctx);
    return true;
}

bool ReasoningEngine::forward(const float *     H_0,
                              const int32_t *   pos_ids,
                              size_t            n_tokens,
                              ReasoningOutput & output) {
    if (!is_initialized_ || !H_0 || !pos_ids || n_tokens == 0) {
        return false;
    }

    const size_t n_past = kv_cache_.get_n_past();
    if (n_past + n_tokens > kv_cache_.get_capacity()) {
        std::fprintf(stderr, "[-] ReasoningEngine: Context limit reached (%zu > %zu tokens)\n",
                     n_past + n_tokens, kv_cache_.get_capacity());
        return false;
    }

    const size_t kPrefillChunkSize = std::max<size_t>(1, active_prefill_chunk_size_);
    if (n_tokens <= kPrefillChunkSize) {
        return forward_batch(H_0, pos_ids, n_tokens, output);
    }

    auto t_start = std::chrono::high_resolution_clock::now();
    const size_t d_model = static_cast<size_t>(config_.d_model);
    output.H_L.resize(n_tokens * d_model);
    output.layer_l2_norms.clear();

    for (size_t offset = 0; offset < n_tokens; offset += kPrefillChunkSize) {
        const size_t chunk = std::min(kPrefillChunkSize, n_tokens - offset);
        ReasoningOutput chunk_out;
        if (!forward_batch(H_0 + offset * d_model, pos_ids + offset, chunk, chunk_out)) {
            return false;
        }
        std::memcpy(output.H_L.data() + offset * d_model,
                    chunk_out.H_L.data(),
                    chunk * d_model * sizeof(float));
        if (offset + chunk == n_tokens) {
            output.layer_l2_norms = std::move(chunk_out.layer_l2_norms);
        }
    }

    auto t_end        = std::chrono::high_resolution_clock::now();
    output.n_tokens   = n_tokens;
    output.d_model    = d_model;
    output.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return true;
}

bool ReasoningEngine::forward_batch(const float *     H_0,
                                    const int32_t *   pos_ids,
                                    size_t            n_tokens,
                                    ReasoningOutput & output) {
    if (!is_initialized_ || !H_0 || !pos_ids || n_tokens == 0) {
        return false;
    }

    auto t_start = std::chrono::high_resolution_clock::now();

    const size_t n_past  = kv_cache_.get_n_past();
    const size_t n_total = n_past + n_tokens;
    const size_t d_model = static_cast<size_t>(config_.d_model);
    const int    n_local = layer_range_.count();

    if (n_total > kv_cache_.get_capacity()) {
        std::fprintf(stderr, "[-] ReasoningEngine: Context limit reached (%zu > %zu tokens)\n",
                     n_total, kv_cache_.get_capacity());
        return false;
    }

    const bool need_final_norm = layer_range_.should_apply_final_norm(config_.n_layers);

    // Phase 2.2 constrained MoE zero-bounce fast path (GPU_CACHE + HOST_CPU)
    if (constrained_moe_.is_active()) {
        output.H_L.resize(n_tokens * d_model);
        output.layer_l2_norms.clear();

        decode_cache_.allocated = false;
        if (!constrained_moe_.forward_batch(config_, weights_, kv_cache_, &recurrent_cache_,
                                            backend_, gallocr_, need_final_norm,
                                            H_0, pos_ids, n_tokens, n_past,
                                            output.H_L.data(), peak_scratch_bytes_)) {
            return false;
        }
#ifdef OPENGP_ENABLE_DIAGNOSTICS
        if (diag_req_ && diag_req_->enabled && diag_res_) {
            diag_res_->d_model = d_model;
            for (size_t i = 0; i < n_tokens; ++i) {
                const bool take = diag_req_->batch_positions.empty() ||
                    std::find(diag_req_->batch_positions.begin(),
                              diag_req_->batch_positions.end(),
                              static_cast<size_t>(pos_ids[i])) != diag_req_->batch_positions.end();
                if (take) {
                    diag_res_->n_captured++;
                    if (need_final_norm && diag_req_->capture_final_norm) {
                        const float * row = output.H_L.data() + i * d_model;
                        diag_res_->final_norm.insert(diag_res_->final_norm.end(), row, row + d_model);
                    }
                }
            }
        }
#endif

        kv_cache_.advance(n_tokens);

        auto t_end        = std::chrono::high_resolution_clock::now();
        output.n_tokens   = n_tokens;
        output.d_model    = d_model;
        output.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return true;
    }

    // Unified fused fast path (CUDA / Vulkan / Metal / CPU): fuse all consecutive resident
    // layers (Standard Attention, Gated Attention, and/or Gated DeltaNet SSM + final norm)
    // into a single graph compute to eliminate per-layer fence waits, graph rebuilds, and
    // ping-pong copies. Streamed GPU tail layers use forward_layer() below.
    const int n_gpu_fused = is_gpu_ ? weights_.get_n_resident_layers() : n_local;
    if (n_gpu_fused > 0 && n_gpu_fused == n_local) {
        output.H_L.resize(n_tokens * d_model);
        output.layer_l2_norms.clear();

        if (!forward_gpu_fused_prefix(n_gpu_fused, need_final_norm, H_0, pos_ids,
                                      nullptr, n_tokens, n_past, output.H_L.data())) {
            return false;
        }
#ifdef OPENGP_ENABLE_DIAGNOSTICS
        if (diag_req_ && diag_req_->enabled && diag_res_) {
            diag_res_->d_model = d_model;
            for (size_t i = 0; i < n_tokens; ++i) {
                const bool take = diag_req_->batch_positions.empty() ||
                    std::find(diag_req_->batch_positions.begin(),
                              diag_req_->batch_positions.end(),
                              static_cast<size_t>(pos_ids[i])) != diag_req_->batch_positions.end();
                if (take) {
                    diag_res_->n_captured++;
                    if (need_final_norm && diag_req_->capture_final_norm) {
                        const float * row = output.H_L.data() + i * d_model;
                        diag_res_->final_norm.insert(diag_res_->final_norm.end(), row, row + d_model);
                    }
                }
            }
        }
#endif

        kv_cache_.advance(n_tokens);

        auto t_end        = std::chrono::high_resolution_clock::now();
        output.n_tokens   = n_tokens;
        output.d_model    = d_model;
        output.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return true;
    }

    // Build causal attention mask [n_total, n_tokens]: j <= n_past + i -> 0.0f, else -INFINITY
    std::vector<float> kq_mask(n_total * n_tokens, 0.0f);
    for (size_t i = 0; i < n_tokens; ++i) {
        const size_t limit = n_past + i;
        float * row = kq_mask.data() + i * n_total;
        for (size_t j = limit + 1; j < n_total; ++j) {
            row[j] = -std::numeric_limits<float>::infinity();
        }
    }

    // Optional sliding-window causal mask for streamed SWA layers
    std::vector<float> kq_mask_swa;
    if (config_.has_swa()) {
        const size_t swa_win = static_cast<size_t>(std::max<int32_t>(1, config_.sliding_window));
        kq_mask_swa.assign(n_total * n_tokens, -std::numeric_limits<float>::infinity());
        for (size_t i = 0; i < n_tokens; ++i) {
            const size_t end_j   = std::min(n_total, n_past + i + 1);
            const size_t start_j = (n_past + i + 1 > swa_win) ? (n_past + i + 1 - swa_win) : 0;
            if (end_j > start_j) {
                std::fill_n(kq_mask_swa.data() + i * n_total + start_j, end_j - start_j, 0.0f);
            }
        }
    }

    // Ping-pong FP32 activation buffers across owned layer slice
    std::vector<float> buf_a(n_tokens * d_model);
    std::vector<float> buf_b(n_tokens * d_model);

    std::vector<float> * H_curr = &buf_a;
    std::vector<float> * H_next = &buf_b;

    int start_layer = 0;
    if (n_gpu_fused > 0) {
        // Hybrid GPU streaming: fuse resident prefix [0 .. n_gpu_fused), then stream remainder
        if (!forward_gpu_fused_prefix(n_gpu_fused, /*apply_final_norm=*/false, H_0, pos_ids,
                                      kq_mask.data(), n_tokens, n_past, buf_a.data())) {
            return false;
        }
        start_layer = n_gpu_fused;
        output.layer_l2_norms.assign(n_local, 0.0f);
    } else {
        std::memcpy(buf_a.data(), H_0, n_tokens * d_model * sizeof(float));
        output.layer_l2_norms.resize(n_local);
    }

    const size_t last_token_off = (n_tokens - 1) * d_model;

    for (int local_l = start_layer; local_l < n_local; ++local_l) {
        const float * layer_mask =
            (config_.has_swa() && config_.layer_is_swa(layer_range_.start + local_l))
                ? kq_mask_swa.data()
                : kq_mask.data();
        if (!forward_layer(local_l, H_curr->data(), pos_ids, layer_mask,
                           n_tokens, n_past, H_next->data())) {
            return false;
        }
        output.layer_l2_norms[local_l] = compute_l2_norm(H_next->data() + last_token_off, d_model);
#ifdef OPENGP_ENABLE_DIAGNOSTICS
        if (diag_req_ && diag_req_->enabled && diag_res_) {
            const int global_l = layer_range_.start + local_l;
            if (diag_req_->wants_layer(global_l)) {
                diag_res_->d_model = d_model;
                auto & dst = diag_res_->layer_outputs[global_l];
                for (size_t i = 0; i < n_tokens; ++i) {
                    const bool take = diag_req_->batch_positions.empty() ||
                        std::find(diag_req_->batch_positions.begin(),
                                  diag_req_->batch_positions.end(),
                                  static_cast<size_t>(pos_ids[i])) != diag_req_->batch_positions.end();
                    if (take) {
                        const float * row = H_next->data() + i * d_model;
                        dst.insert(dst.end(), row, row + d_model);
                    }
                }
            }
        }
#endif
        std::swap(H_curr, H_next);
    }

    // Apply final output_norm only if this node owns the tail (or apply_final_norm == 1)
    if (need_final_norm) {
        output.H_L.resize(n_tokens * d_model);
        const size_t final_ctx_bytes = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        struct ggml_context * gctx = ggml_init({ final_ctx_bytes, nullptr, true });
        if (!gctx) return false;

        FinalNormGraphIO f_io = build_final_norm_graph(
            gctx, config_, weights_.get_output_norm(), static_cast<int>(n_tokens));

        decode_cache_.allocated = false;
        if (!ggml_gallocr_alloc_graph(gallocr_, f_io.graph)) {
            ggml_free(gctx);
            return false;
        }
        try {
            ggml_backend_tensor_set(f_io.H_in, H_curr->data(), 0, H_curr->size() * sizeof(float));
            if (ggml_backend_graph_compute(backend_, f_io.graph) != GGML_STATUS_SUCCESS) {
                ggml_free(gctx);
                return false;
            }
            ggml_backend_tensor_get(f_io.H_out, output.H_L.data(), 0, output.H_L.size() * sizeof(float));
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[-] ReasoningEngine: Backend exception in final RMSNorm: %s\n", e.what());
            ggml_free(gctx);
            return false;
        } catch (...) {
            std::fprintf(stderr, "[-] ReasoningEngine: Unknown backend exception in final RMSNorm\n");
            ggml_free(gctx);
            return false;
        }
        ggml_free(gctx);
    } else {
        output.H_L = std::move(*H_curr);
    }

#ifdef OPENGP_ENABLE_DIAGNOSTICS
    if (diag_req_ && diag_req_->enabled && diag_res_) {
        diag_res_->d_model = d_model;
        for (size_t i = 0; i < n_tokens; ++i) {
            const bool take = diag_req_->batch_positions.empty() ||
                std::find(diag_req_->batch_positions.begin(),
                          diag_req_->batch_positions.end(),
                          static_cast<size_t>(pos_ids[i])) != diag_req_->batch_positions.end();
            if (take) {
                diag_res_->n_captured++;
                if (need_final_norm && diag_req_->capture_final_norm) {
                    const float * row = output.H_L.data() + i * d_model;
                    diag_res_->final_norm.insert(diag_res_->final_norm.end(), row, row + d_model);
                }
            }
        }
    }
#endif

    kv_cache_.advance(n_tokens);

    auto t_end        = std::chrono::high_resolution_clock::now();
    output.n_tokens   = n_tokens;
    output.d_model    = d_model;
    output.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return true;
}

bool ReasoningEngine::forward_packet(const ActivationPacket & in,
                                     ActivationPacket &       out,
                                     ReasoningOutput *        telemetry) {
    if (!is_initialized_ || in.final_norm_applied || in.n_tokens == 0) {
        std::fprintf(stderr, "[-] ReasoningEngine::forward_packet: invalid input packet\n");
        return false;
    }
    if (in.d_model != static_cast<size_t>(config_.d_model) ||
        in.hidden_states.size() != in.n_tokens * in.d_model ||
        in.pos_ids.size() != in.n_tokens) {
        std::fprintf(stderr, "[-] ReasoningEngine::forward_packet: packet dimension mismatch\n");
        return false;
    }
    if (in.next_layer != layer_range_.start) {
        std::fprintf(stderr, "[-] ReasoningEngine::forward_packet: expected next_layer=%d, got %d\n",
                     layer_range_.start, in.next_layer);
        return false;
    }

    ReasoningOutput r_out;
    if (!forward(in.hidden_states.data(), in.pos_ids.data(), in.n_tokens, r_out)) {
        return false;
    }

    out.pos_ids            = in.pos_ids;
    out.n_tokens           = in.n_tokens;
    out.d_model            = in.d_model;
    out.next_layer         = layer_range_.end;
    out.final_norm_applied = layer_range_.should_apply_final_norm(config_.n_layers);

    if (telemetry) {
        *telemetry = r_out;
    }
    out.hidden_states = std::move(r_out.H_L);
    return true;
}

bool ReasoningEngine::compute_logits_for_vector(const float *        hidden_vec,
                                                std::vector<float> & out_logits) const {
    const struct ggml_tensor * lm_head = weights_.get_lm_head();
    if (!is_initialized_ || !hidden_vec || !lm_head) return false;

    // Run lightweight 1-row CPU projection directly against mmap'd output.weight (0 VRAM cost)
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) return false;
    ggml_backend_cpu_set_n_threads(cpu, active_threads_ > 1 ? active_threads_ : 4);

    const size_t logits_ctx_bytes = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    struct ggml_context * ctx = ggml_init({ logits_ctx_bytes, nullptr, true });
    struct ggml_tensor * x    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config_.d_model);
    ggml_set_input(x);

    struct ggml_tensor * logits = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(lm_head), x);
    if (config_.final_logit_softcapping > 0.0f) {
        logits = ggml_scale(ctx, logits, 1.0f / config_.final_logit_softcapping);
        logits = ggml_tanh(ctx, logits);
        logits = ggml_scale(ctx, logits, config_.final_logit_softcapping);
    }
    ggml_set_output(logits);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, logits);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    bool ok = ggml_gallocr_alloc_graph(alloc, gf);
    if (ok) {
        ggml_backend_tensor_set(x, hidden_vec, 0, static_cast<size_t>(config_.d_model) * sizeof(float));
        ok = (ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        if (ok) {
            out_logits.resize(static_cast<size_t>(lm_head->ne[1]));
            ggml_backend_tensor_get(logits, out_logits.data(), 0, out_logits.size() * sizeof(float));
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return ok;
}

} // namespace reasoner
} // namespace opengp
