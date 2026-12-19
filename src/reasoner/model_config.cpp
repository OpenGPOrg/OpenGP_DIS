#include "reasoner/model_config.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>

namespace opengp {
namespace reasoner {

namespace {

constexpr int32_t kRopeTypeNorm = 0;
constexpr int32_t kRopeTypeNeox = 2;

int32_t read_gguf_int(const struct gguf_context * gctx, const std::string & key, int32_t fallback) {
    int64_t idx = gguf_find_key(gctx, key.c_str());
    if (idx < 0) return fallback;

    switch (gguf_get_kv_type(gctx, idx)) {
        case GGUF_TYPE_UINT32: return static_cast<int32_t>(gguf_get_val_u32(gctx, idx));
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(gctx, idx);
        case GGUF_TYPE_UINT64: return static_cast<int32_t>(gguf_get_val_u64(gctx, idx));
        case GGUF_TYPE_INT64:  return static_cast<int32_t>(gguf_get_val_i64(gctx, idx));
        case GGUF_TYPE_UINT16: return static_cast<int32_t>(gguf_get_val_u16(gctx, idx));
        case GGUF_TYPE_INT16:  return static_cast<int32_t>(gguf_get_val_i16(gctx, idx));
        default:               return fallback;
    }
}

float read_gguf_float(const struct gguf_context * gctx, const std::string & key, float fallback) {
    int64_t idx = gguf_find_key(gctx, key.c_str());
    if (idx < 0) return fallback;

    switch (gguf_get_kv_type(gctx, idx)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(gctx, idx);
        case GGUF_TYPE_FLOAT64: return static_cast<float>(gguf_get_val_f64(gctx, idx));
        case GGUF_TYPE_UINT32:  return static_cast<float>(gguf_get_val_u32(gctx, idx));
        case GGUF_TYPE_INT32:   return static_cast<float>(gguf_get_val_i32(gctx, idx));
        default:                return fallback;
    }
}

bool read_gguf_bool(const struct gguf_context * gctx, const std::string & key, bool fallback, bool * found = nullptr) {
    int64_t idx = gguf_find_key(gctx, key.c_str());
    if (idx < 0) {
        if (found) *found = false;
        return fallback;
    }
    if (found) *found = true;
    switch (gguf_get_kv_type(gctx, idx)) {
        case GGUF_TYPE_BOOL:   return gguf_get_val_bool(gctx, idx);
        case GGUF_TYPE_UINT8:  return gguf_get_val_u8(gctx, idx) != 0;
        case GGUF_TYPE_INT8:   return gguf_get_val_i8(gctx, idx) != 0;
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(gctx, idx) != 0;
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(gctx, idx) != 0;
        default:               return fallback;
    }
}

int32_t read_gguf_int_or_uniform_arr(const struct gguf_context * gctx,
                                     const std::string &         key,
                                     int32_t                     n_layers,
                                     int32_t                     fallback,
                                     bool *                      non_uniform = nullptr) {
    if (non_uniform) *non_uniform = false;
    int64_t idx = gguf_find_key(gctx, key.c_str());
    if (idx < 0) return fallback;

    enum gguf_type kv_type = gguf_get_kv_type(gctx, idx);
    if (kv_type != GGUF_TYPE_ARRAY) {
        return read_gguf_int(gctx, key, fallback);
    }

    const size_t n = gguf_get_arr_n(gctx, idx);
    if (n == 0) return fallback;
    const size_t check_n = (n_layers > 0 && static_cast<size_t>(n_layers) < n)
                               ? static_cast<size_t>(n_layers)
                               : n;

    enum gguf_type arr_type = gguf_get_arr_type(gctx, idx);
    const void *   raw      = gguf_get_arr_data(gctx, idx);
    if (!raw) return fallback;

    auto read_elem = [&](size_t i, int32_t & out) -> bool {
        switch (arr_type) {
            case GGUF_TYPE_UINT32: out = static_cast<int32_t>(static_cast<const uint32_t *>(raw)[i]); return true;
            case GGUF_TYPE_INT32:  out = static_cast<const int32_t *>(raw)[i]; return true;
            case GGUF_TYPE_UINT64: out = static_cast<int32_t>(static_cast<const uint64_t *>(raw)[i]); return true;
            case GGUF_TYPE_INT64:  out = static_cast<int32_t>(static_cast<const int64_t *>(raw)[i]); return true;
            case GGUF_TYPE_UINT16: out = static_cast<int32_t>(static_cast<const uint16_t *>(raw)[i]); return true;
            case GGUF_TYPE_INT16:  out = static_cast<int32_t>(static_cast<const int16_t *>(raw)[i]); return true;
            default:               return false;
        }
    };

    int32_t first = fallback;
    if (!read_elem(0, first)) return fallback;
    for (size_t i = 1; i < check_n; ++i) {
        int32_t val = 0;
        if (!read_elem(i, val)) return fallback;
        if (val != first) {
            if (non_uniform) *non_uniform = true;
            return first;
        }
    }
    return first;
}

bool read_gguf_int_arr(const struct gguf_context * gctx,
                       const std::string &         key,
                       int32_t                     n_layers,
                       std::vector<int32_t> &      out_arr) {
    out_arr.clear();
    int64_t idx = gguf_find_key(gctx, key.c_str());
    if (idx < 0 || gguf_get_kv_type(gctx, idx) != GGUF_TYPE_ARRAY) return false;

    const size_t n = gguf_get_arr_n(gctx, idx);
    if (n == 0) return false;
    const size_t count = (n_layers > 0 && static_cast<size_t>(n_layers) < n)
                             ? static_cast<size_t>(n_layers)
                             : n;

    enum gguf_type arr_type = gguf_get_arr_type(gctx, idx);
    const void *   raw      = gguf_get_arr_data(gctx, idx);
    if (!raw) return false;

    out_arr.resize(count, 0);
    for (size_t i = 0; i < count; ++i) {
        switch (arr_type) {
            case GGUF_TYPE_UINT32: out_arr[i] = static_cast<int32_t>(static_cast<const uint32_t *>(raw)[i]); break;
            case GGUF_TYPE_INT32:  out_arr[i] = static_cast<const int32_t *>(raw)[i]; break;
            case GGUF_TYPE_UINT64: out_arr[i] = static_cast<int32_t>(static_cast<const uint64_t *>(raw)[i]); break;
            case GGUF_TYPE_INT64:  out_arr[i] = static_cast<int32_t>(static_cast<const int64_t *>(raw)[i]); break;
            case GGUF_TYPE_UINT16: out_arr[i] = static_cast<int32_t>(static_cast<const uint16_t *>(raw)[i]); break;
            case GGUF_TYPE_INT16:  out_arr[i] = static_cast<int32_t>(static_cast<const int16_t *>(raw)[i]); break;
            default:
                out_arr.clear();
                return false;
        }
    }
    return true;
}

bool read_gguf_bool_arr(const struct gguf_context * gctx,
                        const std::string &         key,
                        int32_t                     n_layers,
                        std::vector<uint8_t> &      out_arr) {
    out_arr.clear();
    int64_t idx = gguf_find_key(gctx, key.c_str());
    if (idx < 0 || gguf_get_kv_type(gctx, idx) != GGUF_TYPE_ARRAY) return false;

    const size_t n = gguf_get_arr_n(gctx, idx);
    if (n == 0) return false;
    const size_t count = (n_layers > 0 && static_cast<size_t>(n_layers) < n)
                             ? static_cast<size_t>(n_layers)
                             : n;

    enum gguf_type arr_type = gguf_get_arr_type(gctx, idx);
    const void *   raw      = gguf_get_arr_data(gctx, idx);
    if (!raw) return false;

    out_arr.resize(count, 0);
    for (size_t i = 0; i < count; ++i) {
        switch (arr_type) {
            case GGUF_TYPE_BOOL:   out_arr[i] = static_cast<const uint8_t *>(raw)[i] ? 1 : 0; break;
            case GGUF_TYPE_UINT8:  out_arr[i] = static_cast<const uint8_t *>(raw)[i] ? 1 : 0; break;
            case GGUF_TYPE_INT8:   out_arr[i] = static_cast<const int8_t *>(raw)[i] ? 1 : 0; break;
            case GGUF_TYPE_UINT32: out_arr[i] = static_cast<const uint32_t *>(raw)[i] ? 1 : 0; break;
            case GGUF_TYPE_INT32:  out_arr[i] = static_cast<const int32_t *>(raw)[i] ? 1 : 0; break;
            default:
                out_arr.clear();
                return false;
        }
    }
    return true;
}

std::string to_lower_ascii(const std::string & s) {
    std::string lower = s;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lower;
}

bool arch_uses_neox_rope(const std::string & arch) {
    const std::string lower = to_lower_ascii(arch);
    return lower == "qwen2"    || lower == "qwen2moe" ||
           lower == "qwen3"    || lower == "qwen3moe" ||
           lower == "qwen35"   || lower == "qwen35moe" ||
           lower == "gemma"    || lower == "gemma2"   || lower == "gemma3" || lower == "gemma4" ||
           lower == "phi3"     || lower == "falcon"   || lower == "starcoder2" ||
           lower == "olmo2"    || lower == "internlm2";
}

bool arch_uses_geglu(const std::string & arch) {
    const std::string lower = to_lower_ascii(arch);
    return lower == "gemma" || lower == "gemma2" || lower == "gemma3" || lower == "gemma4";
}

bool arch_default_expert_weights_norm(const std::string & arch) {
    const std::string lower = to_lower_ascii(arch);
    if (lower == "qwen2moe") {
        return false; // Matches llama.cpp qwen2moe.cpp (norm_w = false)
    }
    // Qwen3-MoE, Qwen3.5-MoE, Mixtral, OLMoE, etc. renormalize selected top-k weights
    return true;
}

const char * expert_gating_func_name(ExpertGatingFunc fn) {
    switch (fn) {
        case ExpertGatingFunc::SOFTMAX:        return "softmax";
        case ExpertGatingFunc::SIGMOID:        return "sigmoid";
        case ExpertGatingFunc::SOFTMAX_WEIGHT: return "softmax_weight";
    }
    return "unknown";
}

} // namespace

bool ModelConfig::load_from_gguf(const struct gguf_context * gctx, const ReasoningOptions & opts) {
    if (!gctx) return false;
    *this = ModelConfig{};

    int64_t arch_key = gguf_find_key(gctx, "general.architecture");
    if (arch_key < 0 || gguf_get_kv_type(gctx, arch_key) != GGUF_TYPE_STRING) {
        std::fprintf(stderr, "[-] ModelConfig: 'general.architecture' missing in GGUF\n");
        return false;
    }
    arch = gguf_get_val_str(gctx, arch_key);

    n_layers       = read_gguf_int(gctx, arch + ".block_count", 0);
    d_model        = read_gguf_int(gctx, arch + ".embedding_length", 0);
    n_heads        = read_gguf_int(gctx, arch + ".attention.head_count", 0);
    context_length = read_gguf_int(gctx, arch + ".context_length", 0);

    // feed_forward_length & attention.head_count_kv may be scalar or per-layer arrays (e.g. Gemma 4)
    if (read_gguf_int_arr(gctx, arch + ".feed_forward_length", n_layers, d_ff_per_layer) && !d_ff_per_layer.empty()) {
        d_ff = *std::max_element(d_ff_per_layer.begin(), d_ff_per_layer.end());
    } else {
        d_ff = read_gguf_int(gctx, arch + ".feed_forward_length", 0);
    }

    if (read_gguf_int_arr(gctx, arch + ".attention.head_count_kv", n_layers, n_kv_heads_per_layer) && !n_kv_heads_per_layer.empty()) {
        n_kv_heads = *std::max_element(n_kv_heads_per_layer.begin(), n_kv_heads_per_layer.end());
    } else {
        n_kv_heads = read_gguf_int(gctx, arch + ".attention.head_count_kv", n_heads);
    }

    if (n_layers <= 0 || d_model <= 0 || n_heads <= 0 || n_kv_heads <= 0) {
        std::fprintf(stderr, "[-] ModelConfig: Invalid core dimensions for arch '%s'\n", arch.c_str());
        return false;
    }

    int32_t default_head_dim = d_model / n_heads;
    d_head_k = read_gguf_int(gctx, arch + ".attention.key_length", default_head_dim);
    d_head_v = read_gguf_int(gctx, arch + ".attention.value_length", d_head_k);

    rms_norm_eps   = read_gguf_float(gctx, arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
    rope_dim       = read_gguf_int(gctx, arch + ".rope.dimension_count", -1);
    if (rope_dim <= 0) {
        // Fallback for IMRoPE/MRoPE architectures (e.g. qwen35moe) that store rope.dimension_sections
        int64_t sec_idx = gguf_find_key(gctx, (arch + ".rope.dimension_sections").c_str());
        if (sec_idx >= 0 && gguf_get_kv_type(gctx, sec_idx) == GGUF_TYPE_ARRAY) {
            const size_t n_sec    = gguf_get_arr_n(gctx, sec_idx);
            const auto   arr_type = gguf_get_arr_type(gctx, sec_idx);
            const void * raw      = gguf_get_arr_data(gctx, sec_idx);
            int32_t      sec_sum  = 0;
            for (size_t i = 0; raw && i < n_sec; ++i) {
                switch (arr_type) {
                    case GGUF_TYPE_UINT32: sec_sum += static_cast<int32_t>(static_cast<const uint32_t *>(raw)[i]); break;
                    case GGUF_TYPE_INT32:  sec_sum += static_cast<const int32_t *>(raw)[i]; break;
                    case GGUF_TYPE_UINT64: sec_sum += static_cast<int32_t>(static_cast<const uint64_t *>(raw)[i]); break;
                    case GGUF_TYPE_INT64:  sec_sum += static_cast<int32_t>(static_cast<const int64_t *>(raw)[i]); break;
                    default: break;
                }
            }
            if (sec_sum > 0 && sec_sum * 2 <= d_head_k) {
                rope_dim = sec_sum * 2;
            }
        }
    }
    if (rope_dim <= 0) {
        rope_dim = d_head_k;
    }
    rope_freq_base = read_gguf_float(gctx, arch + ".rope.freq_base", 10000.0f);

    // Optional Hybrid SSM / Gated DeltaNet fields
    ssm_conv_kernel         = read_gguf_int(gctx, arch + ".ssm.conv_kernel", 0);
    ssm_state_size          = read_gguf_int(gctx, arch + ".ssm.state_size", 0);
    ssm_group_count         = read_gguf_int(gctx, arch + ".ssm.group_count", 0);
    ssm_time_step_rank      = read_gguf_int(gctx, arch + ".ssm.time_step_rank", 0);
    ssm_inner_size          = read_gguf_int(gctx, arch + ".ssm.inner_size", 0);
    full_attention_interval = read_gguf_int(gctx, arch + ".full_attention_interval", 0);
    nextn_predict_layers    = read_gguf_int(gctx, arch + ".nextn_predict_layers", 0);

    // Exclude trailing MTP (multi-token prediction / NextN) blocks so only trunk layers run.
    // Handles both GGUFs that omit MTP tensors and GGUFs (like qwen35moe) that include full MTP blocks.
    while (nextn_predict_layers > 0 && n_layers > 1) {
        const std::string pfx               = "blk." + std::to_string(n_layers - 1) + ".";
        const bool        missing_attn_norm = gguf_find_tensor(gctx, (pfx + "attn_norm.weight").c_str()) < 0;
        const bool        is_nextn_block    = gguf_find_tensor(gctx, (pfx + "nextn.eh_proj.weight").c_str()) >= 0 ||
                                              gguf_find_tensor(gctx, (pfx + "nextn.enorm.weight").c_str()) >= 0;
        if (missing_attn_norm || is_nextn_block) {
            n_layers--;
            nextn_predict_layers--;
        } else {
            break;
        }
    }

    // Optional Mixture-of-Experts (MoE) metadata
    n_experts = read_gguf_int(gctx, arch + ".expert_count", 0);
    if (n_experts < 0 || n_experts > 1024) {
        std::fprintf(stderr, "[-] ModelConfig: Invalid expert_count=%d for arch '%s'\n",
                     n_experts, arch.c_str());
        return false;
    }

    if (n_experts > 0) {
        bool non_uniform_k   = false;
        bool non_uniform_dff = false;
        n_experts_used     = read_gguf_int_or_uniform_arr(gctx, arch + ".expert_used_count", n_layers, 0, &non_uniform_k);
        d_ff_expert        = read_gguf_int_or_uniform_arr(gctx, arch + ".expert_feed_forward_length", n_layers, 0, &non_uniform_dff);
        d_ff_shared_expert = read_gguf_int(gctx, arch + ".expert_shared_feed_forward_length", 0);
        n_expert_shared    = read_gguf_int(gctx, arch + ".expert_shared_count", 0);
        n_expert_groups    = read_gguf_int(gctx, arch + ".expert_group_count", 0);

        if (non_uniform_k) {
            std::fprintf(stderr, "[-] ModelConfig: Per-layer varying expert_used_count is not yet supported (arch '%s')\n",
                         arch.c_str());
            return false;
        }
        if (non_uniform_dff) {
            // Allow per-layer validation against actual tensor shapes in WeightStore
            d_ff_expert = 0;
        }
        if (n_experts_used < 1 || n_experts_used > n_experts) {
            std::fprintf(stderr, "[-] ModelConfig: Invalid expert_used_count=%d for expert_count=%d (arch '%s')\n",
                         n_experts_used, n_experts, arch.c_str());
            return false;
        }
        if (n_expert_groups > 1) {
            std::fprintf(stderr, "[-] ModelConfig: Grouped MoE routing (expert_group_count=%d) is not yet supported\n",
                         n_expert_groups);
            return false;
        }

        expert_weights_scale = read_gguf_float(gctx, arch + ".expert_weights_scale", 1.0f);
        if (expert_weights_scale == 0.0f) {
            expert_weights_scale = 1.0f;
        }

        bool has_norm_key = false;
        bool norm_default = arch_default_expert_weights_norm(arch);
        expert_weights_norm = read_gguf_bool(gctx, arch + ".expert_weights_norm", norm_default, &has_norm_key);
        (void) has_norm_key;

        int32_t gating_raw = read_gguf_int(gctx, arch + ".expert_gating_func", 0);
        switch (gating_raw) {
            case 0:
            case 1:
                expert_gating_func = ExpertGatingFunc::SOFTMAX;
                break;
            case 2:
                expert_gating_func = ExpertGatingFunc::SIGMOID;
                break;
            case 3:
                expert_gating_func = ExpertGatingFunc::SOFTMAX_WEIGHT;
                break;
            default:
                std::fprintf(stderr, "[-] ModelConfig: Unsupported expert_gating_func=%d for arch '%s'\n",
                             gating_raw, arch.c_str());
                return false;
        }
    }

    if (opts.rope_type == RopeTypeOverride::NEOX) {
        rope_mode = kRopeTypeNeox;
    } else if (opts.rope_type == RopeTypeOverride::NORM) {
        rope_mode = kRopeTypeNorm;
    } else {
        rope_mode = arch_uses_neox_rope(arch) ? kRopeTypeNeox : kRopeTypeNorm;
    }

    // Activation, logit softcapping, and interleaved SWA / heterogeneous attention fields
    ffn_activation          = arch_uses_geglu(arch) ? FFNActivation::GEGLU : FFNActivation::SWIGLU;
    attention_scale         = read_gguf_float(gctx, arch + ".attention.scale", 0.0f);
    attn_logit_softcapping  = read_gguf_float(gctx, arch + ".attn_logit_softcapping", 0.0f);
    final_logit_softcapping = read_gguf_float(gctx, arch + ".final_logit_softcapping", 0.0f);
    sliding_window          = read_gguf_int(gctx, arch + ".attention.sliding_window", 0);
    read_gguf_bool_arr(gctx, arch + ".attention.sliding_window_pattern", n_layers, is_swa_layer);
    if (!is_swa_layer.empty() && static_cast<int32_t>(is_swa_layer.size()) > n_layers) {
        is_swa_layer.resize(static_cast<size_t>(n_layers));
    }
    if (!n_kv_heads_per_layer.empty() && static_cast<int32_t>(n_kv_heads_per_layer.size()) > n_layers) {
        n_kv_heads_per_layer.resize(static_cast<size_t>(n_layers));
    }
    if (!d_ff_per_layer.empty() && static_cast<int32_t>(d_ff_per_layer.size()) > n_layers) {
        d_ff_per_layer.resize(static_cast<size_t>(n_layers));
    }

    d_head_k_swa       = read_gguf_int(gctx, arch + ".attention.key_length_swa", d_head_k);
    d_head_v_swa       = read_gguf_int(gctx, arch + ".attention.value_length_swa", d_head_k_swa);
    rope_dim_swa       = read_gguf_int(gctx, arch + ".rope.dimension_count_swa", -1);
    if (rope_dim_swa <= 0) {
        rope_dim_swa = (rope_dim <= d_head_k_swa) ? rope_dim : d_head_k_swa;
    }
    rope_freq_base_swa = read_gguf_float(gctx, arch + ".rope.freq_base_swa", rope_freq_base);

    const std::string lower_arch = to_lower_ascii(arch);
    if (lower_arch == "gemma2") {
        // Gemma 2 alternates SWA on even layers (0, 2, 4, ...) and global attention on odd layers
        if (sliding_window > 0 && is_swa_layer.empty()) {
            is_swa_layer.resize(static_cast<size_t>(n_layers), 0);
            for (int32_t l = 0; l < n_layers; ++l) {
                is_swa_layer[static_cast<size_t>(l)] = ((l % 2) == 0) ? 1 : 0;
            }
        }
        // Gemma 2 27B (d_model=4608) uses query_pre_attn_scalar = d_model / n_heads (144) instead of d_head (128)
        if (attention_scale <= 0.0f && d_model == 4608 && n_heads > 0) {
            attention_scale = 1.0f / std::sqrt(static_cast<float>(d_model / n_heads));
        }
    } else if (lower_arch == "gemma4") {
        attention_scale = 1.0f; // Gemma 4 uses self.scaling = 1.0 (no 1/sqrt(d_head) scaling)
        attn_v_norm     = true; // Weightless RMSNorm on V before KV cache write

        const int32_t shared_kv_layers = read_gguf_int(gctx, arch + ".attention.shared_kv_layers", 0);
        if (shared_kv_layers > 0) {
            std::fprintf(stderr,
                         "[-] ModelConfig: Gemma 4 shared KV layers (shared_kv_layers=%d, e.g. E2B/E4B) "
                         "are not yet supported (Tier 1 Dense 12B/31B supported)\n",
                         shared_kv_layers);
            return false;
        }
        const int32_t ple_dim = read_gguf_int(gctx, arch + ".embedding_length_per_layer_input", 0);
        if (ple_dim > 0) {
            std::fprintf(stderr,
                         "[-] ModelConfig: Gemma 4 per-layer input embeddings (dim=%d, e.g. E2B/E4B) "
                         "are not yet supported (Tier 1 Dense 12B/31B and Tier 2 MoE 26B-A4B supported)\n",
                         ple_dim);
            return false;
        }
    }

    return true;
}

void ModelConfig::print_summary() const {
    const char * attn_type = (n_kv_heads == n_heads) ? "MHA" : (n_kv_heads == 1 ? "MQA" : "GQA");
    std::printf("[ModelConfig] Arch=%s | Layers=%d | d_model=%d | d_ff=%d%s\n",
                arch.c_str(), n_layers, d_model, d_ff,
                (ffn_activation == FFNActivation::GEGLU ? " (GeGLU)" : ""));
    std::printf("[ModelConfig] Attn=%s (Q_heads=%d, KV_heads=%d, d_head=%d/%d) | rms_eps=%.1e\n",
                attn_type, n_heads, n_kv_heads, d_head_k, d_head_v, rms_norm_eps);
    std::printf("[ModelConfig] RoPE: dim=%d, freq_base=%.1f, mode=%s | GGUF train_ctx=%d (uncapped)\n",
                rope_dim, rope_freq_base, (rope_mode == kRopeTypeNeox ? "NEOX" : "NORM"), context_length);
    if (has_swa()) {
        int n_swa_cnt = 0;
        for (uint8_t f : is_swa_layer) {
            if (f != 0) ++n_swa_cnt;
        }
        std::printf("[ModelConfig] SWA : window=%d (%d SWA / %d Global layers) | d_head_swa=%d/%d | rope_swa=(dim=%d, base=%.1f)",
                    sliding_window, n_swa_cnt, n_layers - n_swa_cnt,
                    d_head_k_swa, d_head_v_swa, rope_dim_swa, rope_freq_base_swa);
        if (attn_logit_softcapping > 0.0f) {
            std::printf(" | attn_softcap=%.1f", attn_logit_softcapping);
        }
        if (final_logit_softcapping > 0.0f) {
            std::printf(" | softcap=%.1f", final_logit_softcapping);
        }
        std::printf("\n");
    } else if (attn_logit_softcapping > 0.0f || final_logit_softcapping > 0.0f) {
        std::printf("[ModelConfig] Softcap: attn=%.1f, final=%.1f\n",
                    attn_logit_softcapping, final_logit_softcapping);
    }
    if (is_hybrid_ssm()) {
        std::printf("[ModelConfig] SSM : DeltaNet (conv=%d, d_state=%d, groups=%d, dt_rank=%d, inner=%d, attn_interval=%d)\n",
                    ssm_conv_kernel, ssm_state_size, ssm_group_count,
                    ssm_time_step_rank, ssm_inner_size, full_attention_interval);
    }
    if (is_moe()) {
        std::printf("[ModelConfig] MoE : E=%d, K=%d, d_ff_exp=%d, d_ff_shexp=%d | gate=%s, norm_w=%s, scale=%.3f\n",
                    n_experts, n_experts_used, d_ff_expert, d_ff_shared_expert,
                    expert_gating_func_name(expert_gating_func),
                    expert_weights_norm ? "true" : "false",
                    expert_weights_scale);
    }
}

} // namespace reasoner
} // namespace opengp
