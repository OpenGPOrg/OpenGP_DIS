#include "reasoner/weight_store.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace opengp {
namespace reasoner {

namespace {

size_t pad_up(size_t val, size_t align) {
    if (align == 0) return val;
    return ((val + align - 1) / align) * align;
}

// Uniform tensor visitor supporting Attention/SSM combined with Dense or Sparse MoE FFN layers
template <typename Fn>
void visit_layer_tensors_impl(const LayerWeights & w, Fn && fn) {
    const bool is_ssm   = (w.kind == LayerKind::GATED_DELTANET_SSM);
    const bool is_moe   = (w.ffn_kind == FFNKind::SPARSE_MOE);
    const bool is_dense = !is_moe;

    // Core shared norms & optional Gemma post-norms / layer output scale
    fn("attn_norm",          w.attn_norm,          true);
    fn("attn_post_norm",     w.attn_post_norm,     false);
    fn("ffn_norm",           w.ffn_norm,           true);
    fn("ffn_post_norm",      w.ffn_post_norm,      false);
    fn("layer_out_scale",    w.layer_out_scale,    false);

    // Dense SwiGLU/GeGLU FFN tensors (required when dense)
    fn("w_gate",             w.w_gate,             is_dense);
    fn("w_up",               w.w_up,               is_dense);
    fn("w_down",             w.w_down,             is_dense);

    // Sparse MoE FFN tensors (required when sparse MoE: either fused gate_up_exps or split gate_exps + up_exps)
    const bool has_fused_gu = (w.ffn_gate_up_exps != nullptr);
    fn("ffn_gate_inp",       w.ffn_gate_inp,       is_moe);
    fn("ffn_gate_inp_b",     w.ffn_gate_inp_b,     false);
    fn("ffn_gate_inp_s",     w.ffn_gate_inp_s,     false);
    fn("ffn_gate_up_exps",   w.ffn_gate_up_exps,   false);
    fn("ffn_gate_exps",      w.ffn_gate_exps,      is_moe && !has_fused_gu);
    fn("ffn_up_exps",        w.ffn_up_exps,        is_moe && !has_fused_gu);
    fn("ffn_down_exps",      w.ffn_down_exps,      is_moe);
    fn("ffn_down_exps_s",    w.ffn_down_exps_s,    false);
    fn("ffn_pre_norm_2",     w.ffn_pre_norm_2,     false);
    fn("ffn_post_norm_1",    w.ffn_post_norm_1,    false);
    fn("ffn_post_norm_2",    w.ffn_post_norm_2,    false);

    // Optional Shared Expert FFN tensors (validated as all-or-nothing triple in init)
    fn("ffn_gate_inp_shexp", w.ffn_gate_inp_shexp, false);
    fn("ffn_gate_shexp",     w.ffn_gate_shexp,     false);
    fn("ffn_up_shexp",       w.ffn_up_shexp,       false);
    fn("ffn_down_shexp",     w.ffn_down_shexp,     false);

    // Attention tensors (required when not SSM; supports optional fused wqkv or Gemma 4 K=V layers)
    const bool has_fused_qkv = (!is_ssm && w.wqkv != nullptr);
    fn("wqkv",               w.wqkv,               false);
    fn("wq",                 w.wq,                 !is_ssm && !has_fused_qkv);
    fn("wk",                 w.wk,                 !is_ssm && !has_fused_qkv);
    fn("wv",                 w.wv,                 !is_ssm && !has_fused_qkv && !w.k_equals_v);
    fn("wo",                 w.wo,                 !is_ssm);
    fn("attn_q_norm",        w.attn_q_norm,        false);
    fn("attn_k_norm",        w.attn_k_norm,        false);
    fn("bq",                 w.bq,                 false);
    fn("bk",                 w.bk,                 false);
    fn("bv",                 w.bv,                 false);
    fn("bo",                 w.bo,                 false);

    // Gated DeltaNet SSM tensors (required when SSM)
    fn("attn_qkv",           w.attn_qkv,           is_ssm);
    fn("attn_gate",          w.attn_gate,          is_ssm);
    fn("ssm_conv1d",         w.ssm_conv1d,         is_ssm);
    fn("ssm_alpha",          w.ssm_alpha,          is_ssm);
    fn("ssm_beta",           w.ssm_beta,           is_ssm);
    fn("ssm_a",              w.ssm_a,              is_ssm);
    fn("ssm_dt_bias",        w.ssm_dt_bias,        is_ssm);
    fn("ssm_norm",           w.ssm_norm,           is_ssm);
    fn("ssm_out",            w.ssm_out,            is_ssm);
}

// Uniform pair-wise tensor mapping for cloning or staging a LayerWeights struct
template <typename CopyFn>
void transform_layer_tensors(const LayerWeights & src, LayerWeights & dst, CopyFn && copy_fn) {
    dst.kind         = src.kind;
    dst.ffn_kind     = src.ffn_kind;
    dst.k_equals_v   = src.k_equals_v;
    dst.fixed_bytes  = src.fixed_bytes;
    dst.expert_bytes = src.expert_bytes;
    dst.total_bytes  = src.total_bytes;

    copy_fn(dst.attn_norm,          src.attn_norm);
    copy_fn(dst.attn_post_norm,     src.attn_post_norm);
    copy_fn(dst.ffn_norm,           src.ffn_norm);
    copy_fn(dst.ffn_post_norm,      src.ffn_post_norm);
    copy_fn(dst.layer_out_scale,    src.layer_out_scale);
    copy_fn(dst.w_gate,             src.w_gate);
    copy_fn(dst.w_up,               src.w_up);
    copy_fn(dst.w_down,             src.w_down);
    copy_fn(dst.ffn_gate_inp,       src.ffn_gate_inp);
    copy_fn(dst.ffn_gate_inp_b,     src.ffn_gate_inp_b);
    copy_fn(dst.ffn_gate_inp_s,     src.ffn_gate_inp_s);
    copy_fn(dst.ffn_gate_up_exps,   src.ffn_gate_up_exps);
    copy_fn(dst.ffn_gate_exps,      src.ffn_gate_exps);
    copy_fn(dst.ffn_up_exps,        src.ffn_up_exps);
    copy_fn(dst.ffn_down_exps,      src.ffn_down_exps);
    copy_fn(dst.ffn_down_exps_s,    src.ffn_down_exps_s);
    copy_fn(dst.ffn_pre_norm_2,     src.ffn_pre_norm_2);
    copy_fn(dst.ffn_post_norm_1,    src.ffn_post_norm_1);
    copy_fn(dst.ffn_post_norm_2,    src.ffn_post_norm_2);
    copy_fn(dst.ffn_gate_inp_shexp, src.ffn_gate_inp_shexp);
    copy_fn(dst.ffn_gate_shexp,     src.ffn_gate_shexp);
    copy_fn(dst.ffn_up_shexp,       src.ffn_up_shexp);
    copy_fn(dst.ffn_down_shexp,     src.ffn_down_shexp);
    copy_fn(dst.wqkv,               src.wqkv);
    copy_fn(dst.wq,                 src.wq);
    copy_fn(dst.wk,                 src.wk);
    copy_fn(dst.wv,                 src.wv);
    copy_fn(dst.wo,                 src.wo);
    copy_fn(dst.attn_q_norm,        src.attn_q_norm);
    copy_fn(dst.attn_k_norm,        src.attn_k_norm);
    copy_fn(dst.bq,                 src.bq);
    copy_fn(dst.bk,                 src.bk);
    copy_fn(dst.bv,                 src.bv);
    copy_fn(dst.bo,                 src.bo);
    copy_fn(dst.attn_qkv,           src.attn_qkv);
    copy_fn(dst.attn_gate,          src.attn_gate);
    copy_fn(dst.ssm_conv1d,         src.ssm_conv1d);
    copy_fn(dst.ssm_alpha,          src.ssm_alpha);
    copy_fn(dst.ssm_beta,           src.ssm_beta);
    copy_fn(dst.ssm_a,              src.ssm_a);
    copy_fn(dst.ssm_dt_bias,        src.ssm_dt_bias);
    copy_fn(dst.ssm_norm,           src.ssm_norm);
    copy_fn(dst.ssm_out,            src.ssm_out);
}

struct ggml_tensor * clone_tensor_meta(struct ggml_context * ctx, const struct ggml_tensor * src) {
    if (!src) return nullptr;
    struct ggml_tensor * dst = ggml_dup_tensor(ctx, src);
    ggml_set_name(dst, ggml_get_name(src));
    return dst;
}

} // namespace

WeightStore::WeightStore() = default;

WeightStore::~WeightStore() {
    cleanup();
}

void WeightStore::cleanup() {
    if (stage_buf_) {
        ggml_backend_buffer_free(stage_buf_);
        stage_buf_ = nullptr;
    }
    if (stage_ctx_) {
        ggml_free(stage_ctx_);
        stage_ctx_ = nullptr;
    }
    if (resident_buf_) {
        ggml_backend_buffer_free(resident_buf_);
        resident_buf_ = nullptr;
    }
    if (resident_ctx_) {
        ggml_free(resident_ctx_);
        resident_ctx_ = nullptr;
    }
    if (global_buf_) {
        ggml_backend_buffer_free(global_buf_);
        global_buf_ = nullptr;
    }
    if (global_ctx_) {
        ggml_free(global_ctx_);
        global_ctx_ = nullptr;
    }
    if (host_ctx_) {
        ggml_free(host_ctx_);
        host_ctx_ = nullptr;
    }
    if (mmap_addr_ && mmap_addr_ != MAP_FAILED) {
        munmap(mmap_addr_, mmap_size_);
        mmap_addr_ = nullptr;
        mmap_size_ = 0;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
    host_output_norm_  = nullptr;
    host_rope_freqs_   = nullptr;
    host_lm_head_      = nullptr;
    output_norm_       = nullptr;
    rope_freqs_        = nullptr;
    lm_head_           = nullptr;
    n_local_layers_             = 0;
    n_resident_layers_          = 0;
    n_streamed_layers_          = 0;
    max_layer_bytes_            = 0;
    total_weight_bytes_         = 0;
    total_fixed_bytes_          = 0;
    total_expert_bytes_         = 0;
    vram_used_bytes_            = 0;
    remaining_vram_budget_      = 0;
    has_constrained_moe_layers_ = false;
    host_layers_.clear();
    active_layers_.clear();
}

std::vector<LayerKind> WeightStore::detect_layer_kinds(const struct gguf_context * gctx,
                                                         const ModelConfig &         config,
                                                         const LayerRange &          range) {
    const int n_local = range.count();
    std::vector<LayerKind> kinds(n_local, LayerKind::STANDARD_ATTENTION);
    if (!gctx || n_local <= 0) return kinds;

    for (int local_l = 0; local_l < n_local; ++local_l) {
        const int global_l = range.start + local_l;
        const std::string prefix = "blk." + std::to_string(global_l) + ".";
        const int64_t expected_q_dim = static_cast<int64_t>(config.n_heads) * config.layer_d_head_k(global_l);

        if (gguf_find_tensor(gctx, (prefix + "ssm_out.weight").c_str()) >= 0) {
            kinds[local_l] = LayerKind::GATED_DELTANET_SSM;
        } else {
            int64_t q_idx = gguf_find_tensor(gctx, (prefix + "attn_q.weight").c_str());
            if (q_idx >= 0) {
                const int64_t * ne = gguf_get_tensor_ne(gctx, q_idx);
                if (ne[1] == expected_q_dim * 2) {
                    kinds[local_l] = LayerKind::GATED_ATTENTION;
                }
            }
        }
    }
    return kinds;
}

std::vector<LayerKind> WeightStore::get_layer_kinds() const {
    std::vector<LayerKind> kinds;
    kinds.reserve(host_layers_.size());
    for (const auto & lw : host_layers_) {
        kinds.push_back(lw.kind);
    }
    return kinds;
}

bool WeightStore::init(const std::string &   gguf_filepath,
                       struct gguf_context * gctx,
                       const ModelConfig &   config,
                       const LayerRange &    range,
                       ggml_backend_t        backend,
                       bool                  is_gpu,
                       size_t                available_vram_bytes,
                       MoEExecutionMode      moe_mode) {
    cleanup();
    is_gpu_         = is_gpu;
    range_          = range;
    n_local_layers_ = range.count();

    if (!gctx || !backend || n_local_layers_ <= 0) return false;

    const bool need_output_norm = range_.should_apply_final_norm(config.n_layers);

    // 1. Parse tensor metadata via gguf_init_from_file(no_alloc=true) to build host ggml_tensors
    struct gguf_init_params params = { /*no_alloc=*/true, &host_ctx_ };
    struct gguf_context * tensor_gctx = gguf_init_from_file(gguf_filepath.c_str(), params);
    if (!tensor_gctx || !host_ctx_) {
        if (tensor_gctx) gguf_free(tensor_gctx);
        std::fprintf(stderr, "[-] WeightStore: Failed to initialize tensor metadata from '%s'\n",
                     gguf_filepath.c_str());
        return false;
    }

    // 2. mmap the GGUF file read-only for zero-copy host tensor data pointers
    fd_ = open(gguf_filepath.c_str(), O_RDONLY);
    if (fd_ < 0) {
        gguf_free(tensor_gctx);
        cleanup();
        return false;
    }
    struct stat sb;
    if (fstat(fd_, &sb) < 0) {
        gguf_free(tensor_gctx);
        cleanup();
        return false;
    }
    mmap_size_ = static_cast<size_t>(sb.st_size);
    mmap_addr_ = mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mmap_addr_ == MAP_FAILED) {
        mmap_addr_ = nullptr;
        gguf_free(tensor_gctx);
        cleanup();
        return false;
    }

    const size_t data_offset = gguf_get_data_offset(tensor_gctx);
    if (data_offset > mmap_size_) {
        std::fprintf(stderr, "[-] WeightStore: GGUF data offset (%zu) exceeds file size (%zu)\n",
                     data_offset, mmap_size_);
        gguf_free(tensor_gctx);
        cleanup();
        return false;
    }
    const size_t data_avail = mmap_size_ - data_offset;
    uint8_t *    data_base  = static_cast<uint8_t *>(mmap_addr_) + data_offset;
    const int64_t n_tensors = gguf_get_n_tensors(tensor_gctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(tensor_gctx, i);
        struct ggml_tensor * t = ggml_get_tensor(host_ctx_, name);
        if (t) {
            const size_t t_off   = gguf_get_tensor_offset(tensor_gctx, i);
            const size_t t_bytes = ggml_nbytes(t);
            if (t_off > data_avail || t_bytes > data_avail - t_off) {
                std::fprintf(stderr, "[-] WeightStore: Tensor '%s' (offset=%zu, bytes=%zu) exceeds GGUF data region (%zu bytes)\n",
                             name ? name : "?", t_off, t_bytes, data_avail);
                gguf_free(tensor_gctx);
                cleanup();
                return false;
            }
            t->data = data_base + t_off;
        }
    }
    gguf_free(tensor_gctx);

    // 3. Resolve optional global tensors and owned blk.<global_l>.* slice
    if (need_output_norm) {
        host_output_norm_ = ggml_get_tensor(host_ctx_, "output_norm.weight");
        if (!host_output_norm_) {
            std::fprintf(stderr, "[-] WeightStore: Required tensor 'output_norm.weight' missing\n");
            cleanup();
            return false;
        }
    }
    host_rope_freqs_ = ggml_get_tensor(host_ctx_, "rope_freqs.weight");
    host_lm_head_    = ggml_get_tensor(host_ctx_, "output.weight");
    if (!host_lm_head_) {
        host_lm_head_ = ggml_get_tensor(host_ctx_, "token_embd.weight");
    }

    host_layers_.resize(n_local_layers_);
    const size_t global_bytes = (host_output_norm_ ? ggml_nbytes(host_output_norm_) : 0) +
                                (host_rope_freqs_ ? ggml_nbytes(host_rope_freqs_) : 0);
    total_fixed_bytes_  = global_bytes;
    total_expert_bytes_ = 0;
    total_weight_bytes_ = global_bytes;
    max_layer_bytes_    = 0;

    for (int local_l = 0; local_l < n_local_layers_; ++local_l) {
        const int    global_l = range_.start + local_l;
        std::string  prefix   = "blk." + std::to_string(global_l) + ".";
        LayerWeights & lw     = host_layers_[local_l];
        const int64_t expected_q_dim = static_cast<int64_t>(config.n_heads) * config.layer_d_head_k(global_l);

        // Fail closed on unsupported MoE biases/routing bias tensors so we never silently miscompute
        static const char * kUnsupportedMoETensors[] = {
            "ffn_gate_up_exps.bias",
            "ffn_gate_exps.bias",
            "ffn_up_exps.bias",
            "ffn_down_exps.bias",
            "ffn_exp_probs_b.weight",
            "ffn_exp_probs_b"
        };
        for (const char * bad_suffix : kUnsupportedMoETensors) {
            std::string full_name = prefix + bad_suffix;
            if (ggml_get_tensor(host_ctx_, full_name.c_str()) != nullptr) {
                std::fprintf(stderr, "[-] WeightStore: Unsupported MoE tensor '%s' in global layer %d\n",
                             full_name.c_str(), global_l);
                cleanup();
                return false;
            }
        }

        // Shared norms: disambiguate Gemma 4-norm sandwich (ffn_norm + post_attention_norm)
        // from Qwen3.5 hybrid convention (no ffn_norm; post_attention_norm acts as pre-FFN norm).
        lw.attn_norm = ggml_get_tensor(host_ctx_, (prefix + "attn_norm.weight").c_str());
        lw.ffn_norm  = ggml_get_tensor(host_ctx_, (prefix + "ffn_norm.weight").c_str());
        struct ggml_tensor * post_attn = ggml_get_tensor(host_ctx_, (prefix + "post_attention_norm.weight").c_str());
        if (lw.ffn_norm) {
            lw.attn_post_norm = post_attn;
        } else {
            lw.ffn_norm = post_attn;
        }
        lw.ffn_post_norm   = ggml_get_tensor(host_ctx_, (prefix + "post_ffw_norm.weight").c_str());
        lw.layer_out_scale = ggml_get_tensor(host_ctx_, (prefix + "layer_output_scale.weight").c_str());

        // Per-layer FFN kind detection (Dense SwiGLU vs Sparse MoE + optional Shared Expert)
        lw.ffn_gate_inp     = ggml_get_tensor(host_ctx_, (prefix + "ffn_gate_inp.weight").c_str());
        lw.ffn_gate_inp_b   = ggml_get_tensor(host_ctx_, (prefix + "ffn_gate_inp.bias").c_str());
        lw.ffn_gate_up_exps = ggml_get_tensor(host_ctx_, (prefix + "ffn_gate_up_exps.weight").c_str());
        lw.ffn_gate_exps    = ggml_get_tensor(host_ctx_, (prefix + "ffn_gate_exps.weight").c_str());
        lw.ffn_up_exps      = ggml_get_tensor(host_ctx_, (prefix + "ffn_up_exps.weight").c_str());
        lw.ffn_down_exps    = ggml_get_tensor(host_ctx_, (prefix + "ffn_down_exps.weight").c_str());

        if (lw.ffn_gate_inp || lw.ffn_gate_up_exps || lw.ffn_gate_exps || lw.ffn_up_exps || lw.ffn_down_exps) {
            lw.ffn_kind           = FFNKind::SPARSE_MOE;
            lw.ffn_gate_inp_s     = ggml_get_tensor(host_ctx_, (prefix + "ffn_gate_inp.scale").c_str());
            lw.ffn_down_exps_s    = ggml_get_tensor(host_ctx_, (prefix + "ffn_down_exps.scale").c_str());
            lw.ffn_pre_norm_2     = ggml_get_tensor(host_ctx_, (prefix + "pre_ffw_norm_2.weight").c_str());
            lw.ffn_post_norm_1    = ggml_get_tensor(host_ctx_, (prefix + "post_ffw_norm_1.weight").c_str());
            lw.ffn_post_norm_2    = ggml_get_tensor(host_ctx_, (prefix + "post_ffw_norm_2.weight").c_str());
            lw.ffn_gate_inp_shexp = ggml_get_tensor(host_ctx_, (prefix + "ffn_gate_inp_shexp.weight").c_str());
            lw.ffn_gate_shexp     = ggml_get_tensor(host_ctx_, (prefix + "ffn_gate_shexp.weight").c_str());
            lw.ffn_up_shexp       = ggml_get_tensor(host_ctx_, (prefix + "ffn_up_shexp.weight").c_str());
            lw.ffn_down_shexp     = ggml_get_tensor(host_ctx_, (prefix + "ffn_down_shexp.weight").c_str());
            // Optional parallel dense MLP branch (Gemma 4 Tier 2 MoE 26B-A4B)
            lw.w_gate             = ggml_get_tensor(host_ctx_, (prefix + "ffn_gate.weight").c_str());
            lw.w_up               = ggml_get_tensor(host_ctx_, (prefix + "ffn_up.weight").c_str());
            lw.w_down             = ggml_get_tensor(host_ctx_, (prefix + "ffn_down.weight").c_str());

            if (!config.is_moe()) {
                std::fprintf(stderr, "[-] WeightStore: Found sparse MoE tensors in global layer %d, but GGUF metadata has expert_count=0\n",
                             global_l);
                cleanup();
                return false;
            }
        } else {
            lw.ffn_kind = FFNKind::DENSE_SWIGLU;
            lw.w_gate   = ggml_get_tensor(host_ctx_, (prefix + "ffn_gate.weight").c_str());
            lw.w_up     = ggml_get_tensor(host_ctx_, (prefix + "ffn_up.weight").c_str());
            lw.w_down   = ggml_get_tensor(host_ctx_, (prefix + "ffn_down.weight").c_str());
        }

        // Data-driven Attention / SSM block kind detection from present tensors
        struct ggml_tensor * ssm_out = ggml_get_tensor(host_ctx_, (prefix + "ssm_out.weight").c_str());
        if (ssm_out) {
            lw.kind        = LayerKind::GATED_DELTANET_SSM;
            lw.attn_qkv    = ggml_get_tensor(host_ctx_, (prefix + "attn_qkv.weight").c_str());
            lw.attn_gate   = ggml_get_tensor(host_ctx_, (prefix + "attn_gate.weight").c_str());
            lw.ssm_conv1d  = ggml_get_tensor(host_ctx_, (prefix + "ssm_conv1d.weight").c_str());
            lw.ssm_alpha   = ggml_get_tensor(host_ctx_, (prefix + "ssm_alpha.weight").c_str());
            lw.ssm_beta    = ggml_get_tensor(host_ctx_, (prefix + "ssm_beta.weight").c_str());
            lw.ssm_a       = ggml_get_tensor(host_ctx_, (prefix + "ssm_a").c_str());
            lw.ssm_dt_bias = ggml_get_tensor(host_ctx_, (prefix + "ssm_dt.bias").c_str());
            lw.ssm_norm    = ggml_get_tensor(host_ctx_, (prefix + "ssm_norm.weight").c_str());
            lw.ssm_out     = ssm_out;
        } else {
            lw.wqkv        = ggml_get_tensor(host_ctx_, (prefix + "attn_qkv.weight").c_str());
            if (!lw.wqkv) {
                lw.wq      = ggml_get_tensor(host_ctx_, (prefix + "attn_q.weight").c_str());
                lw.wk      = ggml_get_tensor(host_ctx_, (prefix + "attn_k.weight").c_str());
                lw.wv      = ggml_get_tensor(host_ctx_, (prefix + "attn_v.weight").c_str());
                if (config.arch == "gemma4" && !lw.wv) {
                    lw.k_equals_v = true;
                }
            }
            lw.wo          = ggml_get_tensor(host_ctx_, (prefix + "attn_output.weight").c_str());
            lw.attn_q_norm = ggml_get_tensor(host_ctx_, (prefix + "attn_q_norm.weight").c_str());
            lw.attn_k_norm = ggml_get_tensor(host_ctx_, (prefix + "attn_k_norm.weight").c_str());
            lw.bq          = ggml_get_tensor(host_ctx_, (prefix + "attn_q.bias").c_str());
            lw.bk          = ggml_get_tensor(host_ctx_, (prefix + "attn_k.bias").c_str());
            lw.bv          = ggml_get_tensor(host_ctx_, (prefix + "attn_v.bias").c_str());
            lw.bo          = ggml_get_tensor(host_ctx_, (prefix + "attn_output.bias").c_str());

            lw.kind = (lw.wq && lw.wq->ne[1] == expected_q_dim * 2)
                          ? LayerKind::GATED_ATTENTION
                          : LayerKind::STANDARD_ATTENTION;
        }

        bool missing_req = false;
        lw.fixed_bytes  = 0;
        lw.expert_bytes = 0;
        lw.total_bytes  = 0;
        visit_layer_tensors_impl(lw, [&](const char * field, const struct ggml_tensor * t, bool required) {
            if (required && !t) {
                std::fprintf(stderr, "[-] WeightStore: Missing required weight '%s' in global layer %d\n",
                             field, global_l);
                missing_req = true;
            }
            if (t) {
                const size_t nbytes = ggml_nbytes(t);
                lw.total_bytes += nbytes;
                if (t == lw.ffn_gate_up_exps || t == lw.ffn_gate_exps ||
                    t == lw.ffn_up_exps      || t == lw.ffn_down_exps) {
                    lw.expert_bytes += nbytes;
                } else {
                    lw.fixed_bytes += nbytes;
                }
            }
        });
        if (missing_req) {
            cleanup();
            return false;
        }

        // Strict shape validation for sparse MoE & optional shared expert tensors
        if (lw.ffn_kind == FFNKind::SPARSE_MOE) {
            const int64_t D = config.d_model;
            const int64_t E = config.n_experts;

            if (lw.ffn_gate_inp->ne[0] != D || lw.ffn_gate_inp->ne[1] != E ||
                lw.ffn_gate_inp->ne[2] != 1 || lw.ffn_gate_inp->ne[3] != 1) {
                std::fprintf(stderr, "[-] WeightStore: Invalid ffn_gate_inp shape [%lld, %lld, %lld] in global layer %d (expected [%lld, %lld, 1])\n",
                             (long long) lw.ffn_gate_inp->ne[0], (long long) lw.ffn_gate_inp->ne[1],
                             (long long) lw.ffn_gate_inp->ne[2], global_l, (long long) D, (long long) E);
                cleanup();
                return false;
            }
            if (lw.ffn_gate_inp_b && (lw.ffn_gate_inp_b->ne[0] != E || lw.ffn_gate_inp_b->ne[1] != 1)) {
                std::fprintf(stderr, "[-] WeightStore: Invalid ffn_gate_inp.bias shape [%lld, %lld] in global layer %d (expected [%lld, 1])\n",
                             (long long) lw.ffn_gate_inp_b->ne[0], (long long) lw.ffn_gate_inp_b->ne[1],
                             global_l, (long long) E);
                cleanup();
                return false;
            }
            if (lw.ffn_gate_inp_s && (lw.ffn_gate_inp_s->ne[0] != D || lw.ffn_gate_inp_s->ne[1] != 1)) {
                std::fprintf(stderr, "[-] WeightStore: Invalid ffn_gate_inp.scale shape [%lld, %lld] in global layer %d (expected [%lld, 1])\n",
                             (long long) lw.ffn_gate_inp_s->ne[0], (long long) lw.ffn_gate_inp_s->ne[1],
                             global_l, (long long) D);
                cleanup();
                return false;
            }
            if (lw.ffn_down_exps_s && (lw.ffn_down_exps_s->ne[0] != E || lw.ffn_down_exps_s->ne[1] != 1)) {
                std::fprintf(stderr, "[-] WeightStore: Invalid ffn_down_exps.scale shape [%lld, %lld] in global layer %d (expected [%lld, 1])\n",
                             (long long) lw.ffn_down_exps_s->ne[0], (long long) lw.ffn_down_exps_s->ne[1],
                             global_l, (long long) E);
                cleanup();
                return false;
            }
            const bool any_dual_mlp = lw.w_gate || lw.w_up || lw.w_down;
            if (any_dual_mlp) {
                if (!lw.has_dual_branch_moe()) {
                    std::fprintf(stderr, "[-] WeightStore: Incomplete parallel dense MLP branch on MoE global layer %d\n", global_l);
                    cleanup();
                    return false;
                }
                const int64_t F_mlp = lw.w_gate->ne[1];
                if (F_mlp <= 0 ||
                    lw.w_gate->ne[0] != D || lw.w_gate->ne[2] != 1 ||
                    lw.w_up->ne[0]   != D || lw.w_up->ne[1]   != F_mlp || lw.w_up->ne[2]   != 1 ||
                    lw.w_down->ne[0] != F_mlp || lw.w_down->ne[1] != D || lw.w_down->ne[2] != 1) {
                    std::fprintf(stderr, "[-] WeightStore: Invalid parallel dense MLP shapes on MoE global layer %d (D=%lld, F_mlp=%lld)\n",
                                 global_l, (long long) D, (long long) F_mlp);
                    cleanup();
                    return false;
                }
            }

            int64_t F_exp = 0;
            if (lw.ffn_gate_up_exps) {
                if (lw.ffn_gate_exps || lw.ffn_up_exps) {
                    std::fprintf(stderr, "[-] WeightStore: Ambiguous fused + split expert gate/up tensors in global layer %d\n",
                                 global_l);
                    cleanup();
                    return false;
                }
                if ((lw.ffn_gate_up_exps->ne[1] % 2) != 0) {
                    std::fprintf(stderr, "[-] WeightStore: Fused ffn_gate_up_exps ne[1]=%lld is odd in global layer %d\n",
                                 (long long) lw.ffn_gate_up_exps->ne[1], global_l);
                    cleanup();
                    return false;
                }
                F_exp = lw.ffn_gate_up_exps->ne[1] / 2;
                if (F_exp <= 0 ||
                    lw.ffn_gate_up_exps->ne[0] != D || lw.ffn_gate_up_exps->ne[2] != E || lw.ffn_gate_up_exps->ne[3] != 1 ||
                    lw.ffn_down_exps->ne[0] != F_exp || lw.ffn_down_exps->ne[1] != D || lw.ffn_down_exps->ne[2] != E || lw.ffn_down_exps->ne[3] != 1) {
                    std::fprintf(stderr, "[-] WeightStore: Invalid fused routed expert tensor shapes in global layer %d (D=%lld, E=%lld, F_exp=%lld)\n",
                                 global_l, (long long) D, (long long) E, (long long) F_exp);
                    cleanup();
                    return false;
                }
            } else {
                F_exp = lw.ffn_gate_exps->ne[1];
                if (F_exp <= 0 ||
                    lw.ffn_gate_exps->ne[0] != D || lw.ffn_gate_exps->ne[2] != E || lw.ffn_gate_exps->ne[3] != 1 ||
                    lw.ffn_up_exps->ne[0]   != D || lw.ffn_up_exps->ne[1]   != F_exp || lw.ffn_up_exps->ne[2]   != E || lw.ffn_up_exps->ne[3]   != 1 ||
                    lw.ffn_down_exps->ne[0] != F_exp || lw.ffn_down_exps->ne[1] != D || lw.ffn_down_exps->ne[2] != E || lw.ffn_down_exps->ne[3] != 1) {
                    std::fprintf(stderr, "[-] WeightStore: Invalid routed expert tensor shapes in global layer %d (D=%lld, E=%lld, F_exp=%lld)\n",
                                 global_l, (long long) D, (long long) E, (long long) F_exp);
                    cleanup();
                    return false;
                }
            }
            if (config.d_ff_expert > 0 && F_exp != config.d_ff_expert) {
                std::fprintf(stderr, "[-] WeightStore: Expert FFN width mismatch in global layer %d (tensor=%lld, metadata=%d)\n",
                             global_l, (long long) F_exp, config.d_ff_expert);
                cleanup();
                return false;
            }

            const bool any_shexp = lw.ffn_gate_inp_shexp || lw.ffn_gate_shexp || lw.ffn_up_shexp || lw.ffn_down_shexp;
            if (any_shexp) {
                if (!lw.has_shared_expert()) {
                    std::fprintf(stderr, "[-] WeightStore: Incomplete shared expert tensor set in global layer %d\n", global_l);
                    cleanup();
                    return false;
                }
                const int64_t F_sh = lw.ffn_gate_shexp->ne[1];
                if (F_sh <= 0 ||
                    lw.ffn_gate_shexp->ne[0] != D || lw.ffn_gate_shexp->ne[2] != 1 ||
                    lw.ffn_up_shexp->ne[0]   != D || lw.ffn_up_shexp->ne[1]   != F_sh || lw.ffn_up_shexp->ne[2] != 1 ||
                    lw.ffn_down_shexp->ne[0] != F_sh || lw.ffn_down_shexp->ne[1] != D || lw.ffn_down_shexp->ne[2] != 1) {
                    std::fprintf(stderr, "[-] WeightStore: Invalid shared expert tensor shapes in global layer %d (D=%lld, F_sh=%lld)\n",
                                 global_l, (long long) D, (long long) F_sh);
                    cleanup();
                    return false;
                }
                if (lw.ffn_gate_inp_shexp &&
                    (lw.ffn_gate_inp_shexp->ne[0] != D || lw.ffn_gate_inp_shexp->ne[1] != 1 || lw.ffn_gate_inp_shexp->ne[2] != 1)) {
                    std::fprintf(stderr, "[-] WeightStore: Invalid ffn_gate_inp_shexp shape [%lld, %lld] in global layer %d (expected [%lld, 1])\n",
                                 (long long) lw.ffn_gate_inp_shexp->ne[0], (long long) lw.ffn_gate_inp_shexp->ne[1],
                                 global_l, (long long) D);
                    cleanup();
                    return false;
                }
            }
        }

        total_fixed_bytes_  += lw.fixed_bytes;
        total_expert_bytes_ += lw.expert_bytes;
        total_weight_bytes_ += lw.total_bytes;
        max_layer_bytes_ = std::max(max_layer_bytes_, lw.total_bytes);
    }

    // Keep lm_head pointing directly to mmap host memory (0 VRAM cost)
    lm_head_ = host_lm_head_;

    bool has_any_moe = false;
    for (int l = 0; l < n_local_layers_; ++l) {
        if (host_layers_[l].ffn_kind == FFNKind::SPARSE_MOE) {
            has_any_moe = true;
            break;
        }
    }

    // 4. CPU Backend: zero-copy mmap pointers directly
    if (!is_gpu_) {
        active_layers_     = host_layers_;
        output_norm_       = host_output_norm_;
        rope_freqs_        = host_rope_freqs_;
        n_resident_layers_ = 0;
        n_streamed_layers_ = 0;
        vram_used_bytes_   = 0;
        remaining_vram_budget_ = 0;
        has_constrained_moe_layers_ =
            has_any_moe && (moe_mode == MoEExecutionMode::GPU_CACHE || moe_mode == MoEExecutionMode::HOST_CPU);
        return true;
    }

    // 5. GPU Backend: Global weights uploaded once + hybrid resident / constrained-MoE / streaming plan
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    size_t align = ggml_backend_buft_get_alignment(buft);

    // Compute exact padded backend alloc size & actual tensor counts (full vs fixed-only) per local layer
    std::vector<size_t> layer_alloc_bytes(n_local_layers_, 0);
    std::vector<size_t> layer_fixed_alloc_bytes(n_local_layers_, 0);
    std::vector<size_t> layer_tensor_counts(n_local_layers_, 0);
    std::vector<size_t> layer_fixed_tensor_counts(n_local_layers_, 0);
    size_t max_layer_alloc   = 0;
    size_t max_layer_tensors = 0;
    size_t all_fixed_alloc   = 0;
    for (int l = 0; l < n_local_layers_; ++l) {
        const LayerWeights & lw = host_layers_[l];
        size_t alloc       = align;
        size_t fixed_alloc = align;
        size_t cnt         = 0;
        size_t fixed_cnt   = 0;
        visit_layer_tensors_impl(lw, [&](const char *, const struct ggml_tensor * t, bool) {
            if (!t) return;
            const size_t sz = pad_up(ggml_backend_buft_get_alloc_size(buft, t), align);
            alloc += sz;
            ++cnt;
            const bool is_routed_exp =
                (t == lw.ffn_gate_up_exps || t == lw.ffn_gate_exps ||
                 t == lw.ffn_up_exps      || t == lw.ffn_down_exps);
            if (!is_routed_exp) {
                fixed_alloc += sz;
                ++fixed_cnt;
            }
        });
        layer_alloc_bytes[l]         = alloc;
        layer_fixed_alloc_bytes[l]   = fixed_alloc;
        layer_tensor_counts[l]       = cnt;
        layer_fixed_tensor_counts[l] = fixed_cnt;
        max_layer_alloc              = std::max(max_layer_alloc, alloc);
        max_layer_tensors            = std::max(max_layer_tensors, cnt);
        all_fixed_alloc             += fixed_alloc;
    }

    // Upload needed global weights (output_norm / rope_freqs) to GPU
    size_t global_alloc = 0;
    size_t n_global = (host_output_norm_ ? 1 : 0) + (host_rope_freqs_ ? 1 : 0);
    if (n_global > 0) {
        global_ctx_ = ggml_init({ ggml_tensor_overhead() * n_global + 1024, nullptr, true });
        if (!global_ctx_) {
            std::fprintf(stderr, "[-] WeightStore: Failed to initialize GPU global metadata context\n");
            cleanup();
            return false;
        }
        if (host_output_norm_) output_norm_ = clone_tensor_meta(global_ctx_, host_output_norm_);
        if (host_rope_freqs_)  rope_freqs_  = clone_tensor_meta(global_ctx_, host_rope_freqs_);

        global_buf_ = ggml_backend_alloc_ctx_tensors(global_ctx_, backend);
        if (!global_buf_) {
            std::fprintf(stderr, "[-] WeightStore: Failed to allocate GPU global weights buffer\n");
            cleanup();
            return false;
        }
        ggml_backend_buffer_set_usage(global_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (output_norm_) ggml_backend_tensor_set(output_norm_, host_output_norm_->data, 0, ggml_nbytes(host_output_norm_));
        if (rope_freqs_)  ggml_backend_tensor_set(rope_freqs_,  host_rope_freqs_->data,  0, ggml_nbytes(host_rope_freqs_));
        global_alloc = ggml_backend_buffer_get_size(global_buf_);
    }

    // Plan how many leading owned layers fit permanently in available VRAM
    size_t budget = (available_vram_bytes > global_alloc) ? (available_vram_bytes - global_alloc) : 0;
    size_t all_layers_alloc = 0;
    for (int l = 0; l < n_local_layers_; ++l) all_layers_alloc += layer_alloc_bytes[l];

    // Phase 2 Constrained MoE residency: keep all fixed weights (attn/SSM/norms/router/shared expert)
    // resident on GPU and leave packed routed experts on zero-copy host mmap for bounded cache / CPU offload.
    const bool force_constrained =
        has_any_moe && (moe_mode == MoEExecutionMode::GPU_CACHE || moe_mode == MoEExecutionMode::HOST_CPU);
    const bool auto_constrained =
        has_any_moe && (moe_mode == MoEExecutionMode::AUTO) && (all_layers_alloc > budget);

    if (force_constrained || auto_constrained) {
        if (all_fixed_alloc > budget) {
            std::fprintf(stderr,
                         "[-] WeightStore: Fixed MoE weights (%.1f MB) exceed available GPU weight budget (%.1f MB)\n",
                         all_fixed_alloc / (1024.0 * 1024.0), budget / (1024.0 * 1024.0));
            cleanup();
            return false;
        }

        n_resident_layers_          = n_local_layers_;
        n_streamed_layers_          = 0;
        has_constrained_moe_layers_ = true;
        active_layers_.resize(n_local_layers_);
        vram_used_bytes_ = global_alloc;

        size_t total_fixed_tensors = 0;
        for (int l = 0; l < n_local_layers_; ++l) {
            total_fixed_tensors += layer_fixed_tensor_counts[l];
        }
        size_t meta_bytes = ggml_tensor_overhead() * (total_fixed_tensors + 4) + 4096;
        resident_ctx_ = ggml_init({ meta_bytes, nullptr, true });
        if (!resident_ctx_) {
            std::fprintf(stderr, "[-] WeightStore: Failed to initialize GPU fixed-weights metadata context\n");
            cleanup();
            return false;
        }

        std::vector<std::pair<struct ggml_tensor *, const struct ggml_tensor *>> copies;
        copies.reserve(total_fixed_tensors);

        for (int l = 0; l < n_local_layers_; ++l) {
            const LayerWeights & src = host_layers_[l];
            LayerWeights &       dst = active_layers_[l];
            dst.is_gpu_resident = true;
            dst.experts_on_gpu  = (src.ffn_kind != FFNKind::SPARSE_MOE);

            transform_layer_tensors(src, dst,
                                    [&](struct ggml_tensor *& out_ptr, const struct ggml_tensor * in_ptr) {
                                        if (!in_ptr) return;
                                        const bool is_routed_exp =
                                            (in_ptr == src.ffn_gate_up_exps ||
                                             in_ptr == src.ffn_gate_exps    ||
                                             in_ptr == src.ffn_up_exps      ||
                                             in_ptr == src.ffn_down_exps);
                                        if (is_routed_exp) {
                                            // Keep zero-copy host mmap pointer (0 VRAM)
                                            out_ptr = const_cast<struct ggml_tensor *>(in_ptr);
                                        } else {
                                            out_ptr = clone_tensor_meta(resident_ctx_, in_ptr);
                                            copies.push_back({ out_ptr, in_ptr });
                                        }
                                    });
        }

        resident_buf_ = ggml_backend_alloc_ctx_tensors(resident_ctx_, backend);
        if (!resident_buf_) {
            std::fprintf(stderr, "[-] WeightStore: Failed to allocate GPU fixed-weights buffer\n");
            cleanup();
            return false;
        }
        ggml_backend_buffer_set_usage(resident_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t res_bytes = ggml_backend_buffer_get_size(resident_buf_);
        vram_used_bytes_      += res_bytes;
        remaining_vram_budget_ = (budget > res_bytes) ? (budget - res_bytes) : 0;

        for (const auto & pair : copies) {
            ggml_backend_tensor_set(pair.first, pair.second->data, 0, ggml_nbytes(pair.second));
        }
        return true;
    }

    size_t total_resident_sum = 0;
    int resident_count = 0;

    if (all_layers_alloc <= budget) {
        resident_count = n_local_layers_;
    } else {
        // Explicitly admit the single-layer staging minimum before committing to GPU streaming
        if (max_layer_alloc > budget) {
            std::fprintf(stderr, "[-] WeightStore: Largest layer (%.1f MB) exceeds available GPU weight budget (%.1f MB)\n",
                         max_layer_alloc / (1024.0 * 1024.0), budget / (1024.0 * 1024.0));
            cleanup();
            return false;
        }
        size_t res_budget = budget - max_layer_alloc;
        for (int l = 0; l < n_local_layers_; ++l) {
            if (total_resident_sum + layer_alloc_bytes[l] <= res_budget) {
                total_resident_sum += layer_alloc_bytes[l];
                resident_count++;
            } else {
                break;
            }
        }
    }

    n_resident_layers_ = resident_count;
    n_streamed_layers_ = n_local_layers_ - resident_count;
    active_layers_.resize(n_local_layers_);
    vram_used_bytes_ = global_alloc;

    // Allocate and upload GPU resident layers (sized from actual tensor inventory)
    if (n_resident_layers_ > 0) {
        size_t total_resident_tensors = 0;
        for (int l = 0; l < n_resident_layers_; ++l) {
            total_resident_tensors += layer_tensor_counts[l];
        }
        size_t meta_bytes = ggml_tensor_overhead() * (total_resident_tensors + 4) + 4096;
        resident_ctx_ = ggml_init({ meta_bytes, nullptr, true });
        if (!resident_ctx_) {
            std::fprintf(stderr, "[-] WeightStore: Failed to initialize GPU resident metadata context\n");
            cleanup();
            return false;
        }

        std::vector<std::pair<struct ggml_tensor *, const struct ggml_tensor *>> copies;
        copies.reserve(total_resident_tensors);

        for (int l = 0; l < n_resident_layers_; ++l) {
            active_layers_[l].is_gpu_resident = true;
            active_layers_[l].experts_on_gpu  = true;
            transform_layer_tensors(host_layers_[l], active_layers_[l],
                                    [&](struct ggml_tensor *& out_ptr, const struct ggml_tensor * in_ptr) {
                                        if (in_ptr) {
                                            out_ptr = clone_tensor_meta(resident_ctx_, in_ptr);
                                            copies.push_back({ out_ptr, in_ptr });
                                        }
                                    });
        }

        resident_buf_ = ggml_backend_alloc_ctx_tensors(resident_ctx_, backend);
        if (!resident_buf_) {
            std::fprintf(stderr, "[-] WeightStore: Failed to allocate resident GPU buffer\n");
            cleanup();
            return false;
        }
        ggml_backend_buffer_set_usage(resident_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        vram_used_bytes_ += ggml_backend_buffer_get_size(resident_buf_);

        for (const auto & pair : copies) {
            ggml_backend_tensor_set(pair.first, pair.second->data, 0, ggml_nbytes(pair.second));
        }
    }

    // Allocate reusable single-layer GPU staging buffer if any layers stream
    if (n_streamed_layers_ > 0) {
        size_t stage_meta_bytes = ggml_tensor_overhead() * (max_layer_tensors + 4) + 2048;
        stage_ctx_ = ggml_init({ stage_meta_bytes, nullptr, true });
        stage_buf_ = ggml_backend_alloc_buffer(backend, max_layer_alloc);
        if (!stage_ctx_ || !stage_buf_) {
            std::fprintf(stderr, "[-] WeightStore: Failed to allocate single-layer GPU staging buffer (%zu bytes)\n",
                         max_layer_alloc);
            cleanup();
            return false;
        }
        ggml_backend_buffer_set_usage(stage_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        vram_used_bytes_ += ggml_backend_buffer_get_size(stage_buf_);
    }

    return true;
}

const LayerWeights & WeightStore::prepare_layer(int local_layer_idx) {
    if (!is_gpu_ || active_layers_[local_layer_idx].is_gpu_resident) {
        return active_layers_[local_layer_idx];
    }

    const LayerWeights & src = host_layers_[local_layer_idx];
    ggml_reset(stage_ctx_);
    ggml_backend_buffer_reset(stage_buf_);
    struct ggml_tallocr talloc = ggml_tallocr_new(stage_buf_);

    stage_weights_ = LayerWeights{};
    stage_weights_.is_gpu_resident = false;

    transform_layer_tensors(src, stage_weights_,
                            [&](struct ggml_tensor *& out_ptr, const struct ggml_tensor * in_ptr) {
                                if (!in_ptr) return;
                                out_ptr = clone_tensor_meta(stage_ctx_, in_ptr);
                                ggml_tallocr_alloc(&talloc, out_ptr);
                                ggml_backend_tensor_set(out_ptr, in_ptr->data, 0, ggml_nbytes(in_ptr));
                            });

    return stage_weights_;
}

} // namespace reasoner
} // namespace opengp
