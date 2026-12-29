#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace opengp {
namespace distributed {

// Empirical one-time startup hardware calibration results measured via GGML.
// Reported to the Coordinator during REGISTER so bandwidth-aware planners
// ('greedy' and 'optimal') can replace static hardware-tier guesses with real
// device throughput measurements.
struct NodeBenchmarkResult {
    bool   ok                  = false;
    double decode_bw_gbps      = 0.0; // Effective Q4_K decode memory bandwidth (GB/s)
    double prefill_gflops      = 0.0; // Effective Q4_K prefill GEMM throughput (GFLOP/s)
    double decode_iter_ms      = 0.0; // Median single Q4_K matvec latency (ms)
    double prefill_iter_ms     = 0.0; // Median single Q4_K GEMM (batch=32) latency (ms)
    double elapsed_ms          = 0.0; // Total wall-clock calibration time (ms)
    size_t decode_matrix_bytes = 0;   // Weight matrix size used in decode benchmark
};

// Runs a short (~300-800 ms) GGML Q4_K decode matvec + prefill GEMM calibration
// on an already-initialized backend and frees all temporary buffers before return.
// Set OPENGP_SKIP_BENCHMARK=1 in the environment to skip calibration.
NodeBenchmarkResult run_node_benchmark(ggml_backend_t      backend,
                                       bool                is_discrete_gpu,
                                       uint64_t            free_vram_bytes,
                                       const std::string & device_label,
                                       bool                verbose = true);

} // namespace distributed
} // namespace opengp
