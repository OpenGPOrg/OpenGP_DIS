#include "distributed/system_probe.h"
#include "distributed/node_benchmark.h"
#include "reasoner/backend_selector.h"
#include "reasoner/weight_store.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <thread>

namespace opengp {
namespace distributed {

namespace {

void read_linux_meminfo(uint64_t & out_free_bytes, uint64_t & out_total_bytes) {
    out_free_bytes  = 0;
    out_total_bytes = 0;
    std::ifstream ifs("/proc/meminfo");
    if (!ifs) return;
    std::string line;
    uint64_t mem_free = 0;
    uint64_t mem_avail = 0;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        std::string key;
        uint64_t kb = 0;
        if (!(iss >> key >> kb)) continue;
        if (key == "MemTotal:") {
            out_total_bytes = kb * 1024ULL;
        } else if (key == "MemAvailable:") {
            mem_avail = kb * 1024ULL;
        } else if (key == "MemFree:") {
            mem_free = kb * 1024ULL;
        }
    }
    out_free_bytes = (mem_avail > 0) ? mem_avail : mem_free;
}

const char * backend_kind_str(reasoner::GpuBackendKind kind) {
    switch (kind) {
        case reasoner::GpuBackendKind::CUDA:   return "CUDA";
        case reasoner::GpuBackendKind::METAL:  return "METAL";
        case reasoner::GpuBackendKind::VULKAN: return "VULKAN";
        default:                               return "CPU";
    }
}

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

uint64_t calc_kv_bytes_for_type(enum ggml_type dtype,
                                int n_attn_layers,
                                int d_head_k,
                                int d_head_v,
                                int n_kv_heads) {
    if (n_attn_layers <= 0 || n_kv_heads <= 0) return 0;
    enum ggml_type eff = dtype;
    if (eff == GGML_TYPE_Q8_0 || eff == GGML_TYPE_Q4_0) {
        if (d_head_k % 32 != 0 || d_head_v % 32 != 0) {
            eff = GGML_TYPE_F16;
        }
    }
    const size_t k_row = ggml_row_size(eff, static_cast<int64_t>(d_head_k) * n_kv_heads);
    const size_t v_row = ggml_row_size(eff, static_cast<int64_t>(d_head_v) * n_kv_heads);
    return static_cast<uint64_t>(n_attn_layers) * (k_row + v_row);
}

} // namespace

HardwareProfile probe_hardware(reasoner::DevicePreference pref, int gpu_id, int threads) {
    HardwareProfile hp;
    read_linux_meminfo(hp.free_ram_bytes, hp.total_ram_bytes);

    int n_cpu      = (threads > 0) ? threads : reasoner::detect_optimal_cpu_threads();
    hp.cpu_threads = n_cpu;

    if (pref != reasoner::DevicePreference::CPU) {
        const bool allow_slow_igpu = (pref == reasoner::DevicePreference::GPU);
        reasoner::GpuBackendSelection sel = reasoner::select_gpu_backend(gpu_id, n_cpu, allow_slow_igpu);
        if (sel.backend) {
            size_t free_vram = 0, total_vram = 0;
            ggml_backend_dev_t dev = ggml_backend_get_device(sel.backend);
            if (dev) {
                ggml_backend_dev_memory(dev, &free_vram, &total_vram);
            }
            hp.backend_kind     = backend_kind_str(sel.kind);
            hp.device_name      = sel.label;
            hp.is_gpu           = true;
            hp.is_igpu          = sel.is_igpu;
            hp.free_vram_bytes  = free_vram;
            hp.total_vram_bytes = total_vram;

            NodeBenchmarkResult bench = run_node_benchmark(
                sel.backend, !sel.is_igpu, free_vram, sel.label, /*verbose=*/true);
            if (bench.ok) {
                hp.measured_bw_gbps        = bench.decode_bw_gbps;
                hp.measured_prefill_gflops = bench.prefill_gflops;
                hp.benchmark_elapsed_ms    = bench.elapsed_ms;
            }

            // Free temporary probe handle immediately so 0 MB VRAM remains locked while idle
            ggml_backend_free(sel.backend);
            return hp;
        }
    }

    hp.backend_kind = "CPU";
    hp.device_name  = "CPU (" + std::to_string(n_cpu) + " threads)";
    hp.is_gpu       = false;
    hp.is_igpu      = false;

    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (cpu) {
        ggml_backend_cpu_set_n_threads(cpu, n_cpu);
        NodeBenchmarkResult bench = run_node_benchmark(
            cpu, /*is_discrete_gpu=*/false, /*free_vram_bytes=*/0, hp.device_name, /*verbose=*/true);
        if (bench.ok) {
            hp.measured_bw_gbps        = bench.decode_bw_gbps;
            hp.measured_prefill_gflops = bench.prefill_gflops;
            hp.benchmark_elapsed_ms    = bench.elapsed_ms;
        }
        ggml_backend_free(cpu);
    }
    return hp;
}

std::map<std::string, std::string> scan_models_dir(const std::string & models_dir) {
    std::map<std::string, std::string> models;
    DIR * dir = opendir(models_dir.c_str());
    if (!dir) return models;

    struct dirent * ent = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        std::string name = ent->d_name;
        if (name == "." || name == "..") continue;
        if (!ends_with(name, ".gguf")) continue;
        std::string full_path = models_dir;
        if (!full_path.empty() && full_path.back() != '/') full_path += '/';
        full_path += name;

        struct stat sb;
        if (stat(full_path.c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
            models[name] = full_path;
        }
    }
    closedir(dir);
    return models;
}

ModelInspection inspect_model(const std::string & gguf_filepath, const std::string & model_id) {
    ModelInspection info;
    info.model_id = model_id;
    if (info.model_id.empty()) {
        size_t pos = gguf_filepath.find_last_of('/');
        info.model_id = (pos == std::string::npos) ? gguf_filepath : gguf_filepath.substr(pos + 1);
    }

    struct stat sb;
    if (stat(gguf_filepath.c_str(), &sb) != 0) {
        info.error = "Model file not found: " + gguf_filepath;
        return info;
    }
    info.file_size_bytes = static_cast<uint64_t>(sb.st_size);

    struct ggml_context * tmp_ctx = nullptr;
    struct gguf_init_params params = { /*no_alloc=*/true, &tmp_ctx };
    struct gguf_context * gctx = gguf_init_from_file(gguf_filepath.c_str(), params);
    if (!gctx || !tmp_ctx) {
        if (tmp_ctx) ggml_free(tmp_ctx);
        if (gctx) gguf_free(gctx);
        info.error = "Failed to open GGUF header: " + gguf_filepath;
        return info;
    }

    reasoner::ModelConfig cfg;
    reasoner::ReasoningOptions opts;
    opts.verbose = false;
    if (!cfg.load_from_gguf(gctx, opts)) {
        ggml_free(tmp_ctx);
        gguf_free(gctx);
        info.error = "Unsupported or invalid GGUF metadata in: " + gguf_filepath;
        return info;
    }

    info.arch           = cfg.arch;
    info.n_layers       = cfg.n_layers;
    info.d_model        = cfg.d_model;
    info.d_ff           = cfg.d_ff;
    info.n_heads        = cfg.n_heads;
    info.n_kv_heads     = cfg.n_kv_heads;
    info.d_head_k       = cfg.d_head_k;
    info.d_head_v       = cfg.d_head_v;
    info.context_length = cfg.context_length;
    info.is_hybrid_ssm  = cfg.is_hybrid_ssm();

    reasoner::LayerRange full_range;
    full_range.start = 0;
    full_range.end   = cfg.n_layers;
    auto kinds = reasoner::WeightStore::detect_layer_kinds(gctx, cfg, full_range);

    info.layer_weight_bytes.assign(cfg.n_layers, 0);
    info.layer_is_ssm.assign(cfg.n_layers, false);
    int n_attn_layers = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        if (l < static_cast<int>(kinds.size()) && kinds[l] == reasoner::LayerKind::GATED_DELTANET_SSM) {
            info.layer_is_ssm[l] = true;
        } else {
            ++n_attn_layers;
        }
    }

    bool has_explicit_output = false;
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(gctx, i);
        if (!cname) continue;
        struct ggml_tensor * t = ggml_get_tensor(tmp_ctx, cname);
        if (!t) continue;
        const uint64_t nbytes = static_cast<uint64_t>(ggml_nbytes(t));
        std::string name(cname);

        if (name == "token_embd.weight") {
            info.embed_bytes = nbytes;
        } else if (name == "output.weight") {
            info.lm_head_bytes = nbytes;
            has_explicit_output = true;
        } else if (name == "output_norm.weight") {
            info.output_norm_bytes = nbytes;
        } else if (name.rfind("blk.", 0) == 0) {
            size_t dot2 = name.find('.', 4);
            if (dot2 != std::string::npos) {
                int blk = std::atoi(name.substr(4, dot2 - 4).c_str());
                if (blk >= 0 && blk < cfg.n_layers) {
                    info.layer_weight_bytes[blk] += nbytes;
                    info.total_layer_bytes += nbytes;
                }
            }
        }
    }

    info.tied_embeddings = !has_explicit_output;
    if (info.tied_embeddings) {
        info.lm_head_bytes = info.embed_bytes;
    }

    info.kv_bytes_per_tok_f16  = calc_kv_bytes_for_type(GGML_TYPE_F16,  n_attn_layers, cfg.d_head_k, cfg.d_head_v, cfg.n_kv_heads);
    info.kv_bytes_per_tok_f32  = calc_kv_bytes_for_type(GGML_TYPE_F32,  n_attn_layers, cfg.d_head_k, cfg.d_head_v, cfg.n_kv_heads);
    info.kv_bytes_per_tok_q8_0 = calc_kv_bytes_for_type(GGML_TYPE_Q8_0, n_attn_layers, cfg.d_head_k, cfg.d_head_v, cfg.n_kv_heads);
    info.kv_bytes_per_tok_q4_0 = calc_kv_bytes_for_type(GGML_TYPE_Q4_0, n_attn_layers, cfg.d_head_k, cfg.d_head_v, cfg.n_kv_heads);

    ggml_free(tmp_ctx);
    gguf_free(gctx);
    info.ok = true;
    return info;
}

} // namespace distributed
} // namespace opengp
