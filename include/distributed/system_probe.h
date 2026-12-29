#pragma once

#include "reasoner/model_config.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace opengp {
namespace distributed {

struct HardwareProfile {
    std::string backend_kind            = "CPU"; // "CUDA", "METAL", "VULKAN", "CPU"
    std::string device_name             = "CPU";
    bool        is_gpu                  = false;
    bool        is_igpu                 = false;
    uint64_t    free_vram_bytes         = 0;
    uint64_t    total_vram_bytes        = 0;
    uint64_t    free_ram_bytes          = 0;
    uint64_t    total_ram_bytes         = 0;
    int32_t     cpu_threads             = 1;
    double      measured_bw_gbps        = 0.0; // Empirical Q4_K decode bandwidth (GB/s), 0 if unavailable
    double      measured_prefill_gflops = 0.0; // Empirical Q4_K prefill throughput (GFLOP/s), 0 if unavailable
    double      benchmark_elapsed_ms    = 0.0; // Startup calibration wall time (ms)
};

struct ModelInspection {
    bool                  ok                    = false;
    std::string           error;
    std::string           model_id;
    std::string           arch;
    int32_t               n_layers              = 0;
    int32_t               d_model               = 0;
    int32_t               d_ff                  = 0;
    int32_t               n_heads               = 0;
    int32_t               n_kv_heads            = 0;
    int32_t               d_head_k              = 0;
    int32_t               d_head_v              = 0;
    int32_t               context_length        = 0;
    bool                  is_hybrid_ssm         = false;
    bool                  tied_embeddings       = true;
    uint64_t              file_size_bytes       = 0;
    uint64_t              embed_bytes           = 0;
    uint64_t              lm_head_bytes         = 0;
    uint64_t              output_norm_bytes     = 0;
    uint64_t              total_layer_bytes     = 0;
    uint64_t              kv_bytes_per_tok_f16  = 0;
    uint64_t              kv_bytes_per_tok_f32  = 0;
    uint64_t              kv_bytes_per_tok_q8_0 = 0;
    uint64_t              kv_bytes_per_tok_q4_0 = 0;
    std::vector<uint64_t> layer_weight_bytes;
    std::vector<bool>     layer_is_ssm;
};

// Probes backend + memory without holding any GPU VRAM allocation afterward.
HardwareProfile probe_hardware(reasoner::DevicePreference pref   = reasoner::DevicePreference::AUTO,
                               int                        gpu_id = -1,
                               int                        threads = 0);

// Scans a directory (non-recursive) for *.gguf files, returning model_id -> full_path.
std::map<std::string, std::string> scan_models_dir(const std::string & models_dir);

// Inspects GGUF header metadata and per-layer tensor byte sizes without loading weights.
ModelInspection inspect_model(const std::string & gguf_filepath, const std::string & model_id = "");

} // namespace distributed
} // namespace opengp
