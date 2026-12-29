#include "distributed/node_benchmark.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace opengp {
namespace distributed {

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_ms_since(const SteadyClock::time_point & t0) {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
}

bool env_skip_benchmark() {
    const char * val = std::getenv("OPENGP_SKIP_BENCHMARK");
    if (!val || !*val) return false;
    return std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0 || std::strcmp(val, "TRUE") == 0;
}

// Build a valid Q4_K matrix of shape [K, M] by quantizing 1 row and tiling M times.
std::vector<uint8_t> make_tiled_q4k_weights(int64_t K, int64_t M) {
    std::vector<float> row_f32(static_cast<size_t>(K));
    for (int64_t i = 0; i < K; ++i) {
        row_f32[static_cast<size_t>(i)] = 0.2f * std::sin(static_cast<float>(i + 1) * 0.13f);
    }
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, K);
    std::vector<uint8_t> row_q4k(row_bytes);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, row_f32.data(), row_q4k.data(), 0, 1, K, nullptr);

    std::vector<uint8_t> w_q4k(row_bytes * static_cast<size_t>(M));
    for (int64_t r = 0; r < M; ++r) {
        std::memcpy(w_q4k.data() + static_cast<size_t>(r) * row_bytes, row_q4k.data(), row_bytes);
    }
    return w_q4k;
}

struct KernelBenchStats {
    bool   ok        = false;
    double median_ms = 0.0;
    size_t w_bytes   = 0;
    size_t x_bytes   = 0;
    size_t y_bytes   = 0;
};

// Runs a Q4_K ggml_mul_mat benchmark: W[K, M] (Q4_K) * X[K, B] (F32) -> Y[M, B] (F32).
// Performs an adaptive warmup (to ramp GPU P-state / CPU Turbo clocks) followed by
// an adaptive timed loop returning the median per-iteration kernel latency in ms.
KernelBenchStats bench_q4k_mul_mat(ggml_backend_t backend,
                                   int64_t        K,
                                   int64_t        M,
                                   int64_t        B,
                                   double         min_warmup_ms,
                                   int            min_warmup_iters,
                                   int            max_warmup_iters,
                                   double         target_timed_ms,
                                   double         hard_cap_timed_ms,
                                   int            min_timed_iters,
                                   int            max_timed_iters) {
    KernelBenchStats out;
    if (!backend || K <= 0 || M <= 0 || B <= 0) return out;

    struct ggml_context *  wctx  = nullptr;
    ggml_backend_buffer_t  wbuf  = nullptr;
    struct ggml_context *  gctx  = nullptr;
    ggml_gallocr_t         alloc = nullptr;

    auto cleanup = [&]() {
        if (alloc) ggml_gallocr_free(alloc);
        if (gctx)  ggml_free(gctx);
        if (wbuf)  ggml_backend_buffer_free(wbuf);
        if (wctx)  ggml_free(wctx);
    };

    try {
        std::vector<uint8_t> w_q4k = make_tiled_q4k_weights(K, M);
        std::vector<float> x_f32(static_cast<size_t>(K) * static_cast<size_t>(B));
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = 0.3f * std::cos(static_cast<float>((i % static_cast<size_t>(K)) + 1) * 0.17f);
        }

        wctx = ggml_init({ ggml_tensor_overhead() * 4 + 1024, nullptr, true });
        if (!wctx) { cleanup(); return out; }

        struct ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, M);
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        if (!wbuf) { cleanup(); return out; }
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w, w_q4k.data(), 0, w_q4k.size());

        gctx = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true });
        if (!gctx) { cleanup(); return out; }

        struct ggml_tensor * x = (B == 1)
            ? ggml_new_tensor_1d(gctx, GGML_TYPE_F32, K)
            : ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, B);
        ggml_set_input(x);

        struct ggml_tensor * y = ggml_mul_mat(gctx, w, x);
        ggml_set_output(y);

        if (!ggml_backend_supports_op(backend, y)) {
            cleanup();
            return out;
        }

        struct ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);

        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
            cleanup();
            return out;
        }

        const size_t x_bytes = x_f32.size() * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(B) * sizeof(float);

        // Upload X once before timing so GPU kernel timing is not skewed by repeated PCIe transfers.
        ggml_backend_tensor_set(x, x_f32.data(), 0, x_bytes);
        ggml_backend_synchronize(backend);

        // Adaptive warmup to ramp GPU P-state / CPU Turbo clocks
        const auto w_t0 = SteadyClock::now();
        for (int i = 0; i < max_warmup_iters; ++i) {
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                cleanup();
                return out;
            }
            ggml_backend_synchronize(backend);
            if (i + 1 >= min_warmup_iters && elapsed_ms_since(w_t0) >= min_warmup_ms) {
                break;
            }
        }

        // Adaptive timed iterations
        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<size_t>(std::min(max_timed_iters, 256)));
        const auto loop_t0 = SteadyClock::now();
        for (int i = 0; i < max_timed_iters; ++i) {
            const auto it_t0 = SteadyClock::now();
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                cleanup();
                return out;
            }
            ggml_backend_synchronize(backend);
            samples_ms.push_back(elapsed_ms_since(it_t0));

            const double total_elapsed = elapsed_ms_since(loop_t0);
            const int n_done = static_cast<int>(samples_ms.size());
            if (n_done >= min_timed_iters && total_elapsed >= target_timed_ms) {
                break;
            }
            if (n_done >= 2 && total_elapsed >= hard_cap_timed_ms) {
                break;
            }
        }

        if (samples_ms.empty()) {
            cleanup();
            return out;
        }

        std::sort(samples_ms.begin(), samples_ms.end());
        const size_t mid = samples_ms.size() / 2;
        double median_ms = (samples_ms.size() % 2 == 1)
            ? samples_ms[mid]
            : 0.5 * (samples_ms[mid - 1] + samples_ms[mid]);

        // Read back a single element to ensure optimizer/driver cannot elide output
        float sink = 0.0f;
        ggml_backend_tensor_get(y, &sink, 0, sizeof(float));
        (void)sink;

        cleanup();
        out.ok        = (median_ms > 0.0);
        out.median_ms = median_ms;
        out.w_bytes   = w_q4k.size();
        out.x_bytes   = x_bytes;
        out.y_bytes   = y_bytes;
        return out;
    } catch (...) {
        cleanup();
        return out;
    }
}

} // namespace

NodeBenchmarkResult run_node_benchmark(ggml_backend_t      backend,
                                       bool                is_discrete_gpu,
                                       uint64_t            free_vram_bytes,
                                       const std::string & device_label,
                                       bool                verbose) {
    NodeBenchmarkResult res;
    if (!backend) return res;

    if (env_skip_benchmark()) {
        if (verbose) {
            std::cout << "[Benchmark] Skipped via OPENGP_SKIP_BENCHMARK=1\n" << std::flush;
        }
        return res;
    }

    const auto total_t0 = SteadyClock::now();

    if (verbose) {
        std::cout << "[Benchmark] Running startup hardware calibration on " << device_label << "...\n"
                  << std::flush;
    }

    // 1) Decode bandwidth benchmark: Q4_K matvec (batch=1)
    //    Discrete GPUs with >= 2 GiB free VRAM use ~113 MB (4096 x 49152) to spill large L2 caches
    //    (e.g. RTX 4070 Ti SUPER 48 MB L2, RTX 4090 72 MB L2).
    //    CPU / iGPU / small GPU use ~37.7 MB (4096 x 16384) to spill L3 caches (or ~18.9 MB if VRAM < 512 MB).
    constexpr int64_t kDecodeK = 4096;
    int64_t decode_m = 16384;
    if (is_discrete_gpu && free_vram_bytes >= (2ULL * 1024ULL * 1024ULL * 1024ULL)) {
        decode_m = 49152;
    } else if (is_discrete_gpu && free_vram_bytes < (512ULL * 1024ULL * 1024ULL)) {
        decode_m = 8192;
    }

    KernelBenchStats dec = bench_q4k_mul_mat(
        backend,
        kDecodeK, decode_m, /*B=*/1,
        /*min_warmup_ms=*/50.0, /*min_warmup_iters=*/2, /*max_warmup_iters=*/200,
        /*target_timed_ms=*/160.0, /*hard_cap_timed_ms=*/320.0,
        /*min_timed_iters=*/6, /*max_timed_iters=*/300);

    // Fallback to smaller matrix if discrete GPU allocation failed (e.g. fragmented VRAM)
    if (!dec.ok && decode_m > 8192) {
        decode_m = 8192;
        dec = bench_q4k_mul_mat(
            backend,
            kDecodeK, decode_m, /*B=*/1,
            /*min_warmup_ms=*/40.0, /*min_warmup_iters=*/2, /*max_warmup_iters=*/150,
            /*target_timed_ms=*/140.0, /*hard_cap_timed_ms=*/280.0,
            /*min_timed_iters=*/6, /*max_timed_iters=*/250);
    }

    // 2) Prefill compute benchmark: Q4_K GEMM (4096 x 4096, batch=32 -> 1.0737 GFLOP/iter)
    constexpr int64_t kPrefillK = 4096;
    constexpr int64_t kPrefillM = 4096;
    constexpr int64_t kPrefillB = 32;

    KernelBenchStats pre = bench_q4k_mul_mat(
        backend,
        kPrefillK, kPrefillM, kPrefillB,
        /*min_warmup_ms=*/35.0, /*min_warmup_iters=*/1, /*max_warmup_iters=*/150,
        /*target_timed_ms=*/140.0, /*hard_cap_timed_ms=*/300.0,
        /*min_timed_iters=*/4, /*max_timed_iters=*/250);

    res.elapsed_ms = elapsed_ms_since(total_t0);

    if (dec.ok && dec.median_ms > 0.0) {
        const double total_bytes = static_cast<double>(dec.w_bytes + dec.x_bytes + dec.y_bytes);
        res.decode_bw_gbps      = total_bytes / (dec.median_ms * 1e6); // bytes / ms = KB/s -> /1e6 = GB/s
        res.decode_iter_ms      = dec.median_ms;
        res.decode_matrix_bytes = dec.w_bytes;
        res.ok                  = true;
    }

    if (pre.ok && pre.median_ms > 0.0) {
        const double flops  = 2.0 * static_cast<double>(kPrefillK) * static_cast<double>(kPrefillM) * static_cast<double>(kPrefillB);
        res.prefill_gflops  = flops / (pre.median_ms * 1e6); // FLOPs / ms -> /1e6 = GFLOP/s
        res.prefill_iter_ms = pre.median_ms;
    }

    if (verbose) {
        if (res.ok) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "[Benchmark] Done in %.0f ms | decode_bw=%.1f GB/s (Q4_K matvec %.1f MB: %.2f ms) | prefill=%.1f GFLOP/s (batch=32: %.2f ms)\n",
                          res.elapsed_ms,
                          res.decode_bw_gbps,
                          static_cast<double>(res.decode_matrix_bytes) / (1024.0 * 1024.0),
                          res.decode_iter_ms,
                          res.prefill_gflops,
                          res.prefill_iter_ms);
            std::cout << buf << std::flush;
        } else {
            std::cout << "[Benchmark] Calibration unavailable on " << device_label
                      << " (falling back to static planner heuristics)\n" << std::flush;
        }
    }

    return res;
}

} // namespace distributed
} // namespace opengp
