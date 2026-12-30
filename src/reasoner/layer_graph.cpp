#include "reasoner/layer_graph.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace opengp {
namespace reasoner {

namespace {

struct ggml_tensor * rms_norm_weighted(struct ggml_context *      ctx,
                                       struct ggml_tensor *       x,
                                       const struct ggml_tensor * weight,
                                       float                      eps) {
    struct ggml_tensor * norm = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, norm, const_cast<struct ggml_tensor *>(weight));
}

struct ggml_tensor * linear_proj(struct ggml_context *      ctx,
                                 struct ggml_tensor *       x,
                                 const struct ggml_tensor * w,
                                 const struct ggml_tensor * bias) {
    struct ggml_tensor * y = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w), x);
    if (bias) {
        y = ggml_add(ctx, y, const_cast<struct ggml_tensor *>(bias));
    }
    return y;
}

// Dense SwiGLU/GeGLU FFN on already-normalized input `ffn_in` (preserves exact op order for CPU/CUDA fusion)
struct ggml_tensor * build_dense_ffn(struct ggml_context * ctx,
                                     struct ggml_cgraph *  graph,
                                     const ModelConfig &   cfg,
                                     const LayerWeights &  w,
                                     struct ggml_tensor *  ffn_in,
                                     bool                  use_fused_glu) {
    struct ggml_tensor * gate_proj = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.w_gate), ffn_in);
    struct ggml_tensor * up_proj   = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.w_up), ffn_in);
    ggml_build_forward_expand(graph, gate_proj);
    ggml_build_forward_expand(graph, up_proj);
    struct ggml_tensor * ffn_act = nullptr;
    if (cfg.ffn_activation == FFNActivation::GEGLU) {
        ffn_act = use_fused_glu
                      ? ggml_geglu_split(ctx, gate_proj, up_proj)
                      : ggml_mul(ctx, ggml_gelu(ctx, gate_proj), up_proj);
    } else {
        ffn_act = use_fused_glu
                      ? ggml_swiglu_split(ctx, gate_proj, up_proj)
                      : ggml_mul(ctx, ggml_silu(ctx, gate_proj), up_proj);
    }
    return ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.w_down), ffn_act);
}

struct MoERouteTensors {
    struct ggml_tensor * selected_experts = nullptr; // [K, n_tokens] (I32)
    struct ggml_tensor * weights          = nullptr; // [1, K, n_tokens] (F32)
};

// Shared MoE router: logits -> gating -> top-k -> gather -> optional renorm, global scale, & per-expert scale
MoERouteTensors build_moe_router(struct ggml_context * ctx,
                                 struct ggml_cgraph *  graph,
                                 const ModelConfig &   cfg,
                                 const LayerWeights &  w,
                                 struct ggml_tensor *  router_in,
                                 int                   n_tokens) {
    const int64_t E = cfg.n_experts;
    const int64_t K = cfg.n_experts_used;

    // 1. Router logits [E, n_tokens]
    // Gemma 4 MoE router operates on weightless RMSNorm(H_mid) * (1/sqrt(d_model)) * ffn_gate_inp.scale
    struct ggml_tensor * r_in = router_in;
    if (w.ffn_gate_inp_s) {
        r_in = ggml_rms_norm(ctx, r_in, cfg.rms_norm_eps);
        r_in = ggml_scale(ctx, r_in, 1.0f / std::sqrt(static_cast<float>(cfg.d_model)));
        r_in = ggml_mul(ctx, r_in, const_cast<struct ggml_tensor *>(w.ffn_gate_inp_s));
    }
    struct ggml_tensor * logits = linear_proj(ctx, r_in, w.ffn_gate_inp, w.ffn_gate_inp_b);

    // 2. Gating function
    struct ggml_tensor * probs = nullptr;
    switch (cfg.expert_gating_func) {
        case ExpertGatingFunc::SOFTMAX:
            probs = ggml_soft_max(ctx, logits);
            break;
        case ExpertGatingFunc::SIGMOID:
            probs = ggml_sigmoid(ctx, logits);
            break;
        case ExpertGatingFunc::SOFTMAX_WEIGHT:
            probs = logits;
            break;
    }

    // 3. Top-K expert selection [K, n_tokens] (I32, distinct in-range IDs; enables backend topk_moe fusion)
    struct ggml_tensor * selected_experts = ggml_argsort_top_k(ctx, probs, static_cast<int>(K));

    // 4. Gather routing weights [1, K, n_tokens]
    struct ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, E, n_tokens);
    struct ggml_tensor * weights  = ggml_get_rows(ctx, probs_3d, selected_experts);

    if (cfg.expert_gating_func == ExpertGatingFunc::SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx, weights, K, n_tokens);
        weights = ggml_soft_max(ctx, weights);
        weights = ggml_reshape_3d(ctx, weights, 1, K, n_tokens);
    }

    if (cfg.expert_weights_norm) {
        weights = ggml_reshape_2d(ctx, weights, K, n_tokens);
        struct ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights); // [1, n_tokens]
        // Clamp denominator to smallest positive normal F16 value (exact llama.cpp behavior)
        weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5f, std::numeric_limits<float>::infinity());
        weights     = ggml_div(ctx, weights, weights_sum);
        weights     = ggml_reshape_3d(ctx, weights, 1, K, n_tokens);
    }

    if (cfg.expert_weights_scale != 0.0f && cfg.expert_weights_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, cfg.expert_weights_scale);
    }

    // Optional per-expert scalar (Gemma 4 blk.l.ffn_down_exps.scale [E]): mathematically equivalent
    // to scaling down_exps[e] output and commutes cleanly across GPU_CACHE slot remapping.
    if (w.ffn_down_exps_s) {
        struct ggml_tensor * scale_2d = ggml_reshape_2d(
            ctx, const_cast<struct ggml_tensor *>(w.ffn_down_exps_s), 1, E);
        struct ggml_tensor * ids_flat = ggml_cont_1d(ctx, selected_experts, K * n_tokens);
        struct ggml_tensor * exp_s    = ggml_get_rows(ctx, scale_2d, ids_flat); // [1, K * n_tokens]
        exp_s   = ggml_reshape_3d(ctx, exp_s, 1, K, n_tokens);
        weights = ggml_mul(ctx, weights, exp_s);
    }

    // Expand weights early so backend topk_moe fusion patterns can match cleanly
    ggml_build_forward_expand(graph, weights);

    MoERouteTensors r;
    r.selected_experts = selected_experts;
    r.weights          = weights;
    return r;
}

// Shared indexed routed-expert SwiGLU/GeGLU + weighted canonical reduction over [k_len, n_tokens]
// Supports both fused gate_up_exps ([d_model, 2*F_exp, N]) and separate gate_exps + up_exps.
struct ggml_tensor * build_routed_experts_core(struct ggml_context *  ctx,
                                               struct ggml_cgraph *   graph,
                                               const ModelConfig &    cfg,
                                               const ExpertBankView & banks,
                                               struct ggml_tensor *   ffn_in,
                                               struct ggml_tensor *   expert_ids,
                                               struct ggml_tensor *   weights,
                                               int64_t                k_len,
                                               int                    n_tokens,
                                               bool                   use_fused_glu) {
    const int64_t d_model = cfg.d_model;
    const bool    is_geglu = (cfg.ffn_activation == FFNActivation::GEGLU);
    struct ggml_tensor * cur_3d = ggml_reshape_3d(ctx, ffn_in, d_model, 1, n_tokens);
    struct ggml_tensor * act    = nullptr;

    if (banks.gate_up) {
        struct ggml_tensor * gate_up = ggml_mul_mat_id(
            ctx, const_cast<struct ggml_tensor *>(banks.gate_up), cur_3d, expert_ids);
        ggml_build_forward_expand(graph, gate_up);
        if (use_fused_glu) {
            act = is_geglu ? ggml_geglu(ctx, gate_up) : ggml_swiglu(ctx, gate_up);
        } else {
            const int64_t f_exp = gate_up->ne[0] / 2;
            struct ggml_tensor * gate = ggml_cont(ctx, ggml_view_3d(
                ctx, gate_up, f_exp, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], 0));
            struct ggml_tensor * up   = ggml_cont(ctx, ggml_view_3d(
                ctx, gate_up, f_exp, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], static_cast<size_t>(f_exp) * gate_up->nb[0]));
            act = is_geglu
                      ? ggml_mul(ctx, ggml_gelu(ctx, gate), up)
                      : ggml_mul(ctx, ggml_silu(ctx, gate), up);
        }
    } else {
        struct ggml_tensor * up   = ggml_mul_mat_id(ctx, const_cast<struct ggml_tensor *>(banks.up),   cur_3d, expert_ids);
        struct ggml_tensor * gate = ggml_mul_mat_id(ctx, const_cast<struct ggml_tensor *>(banks.gate), cur_3d, expert_ids);
        ggml_build_forward_expand(graph, up);
        ggml_build_forward_expand(graph, gate);

        if (is_geglu) {
            act = use_fused_glu
                      ? ggml_geglu_split(ctx, gate, up)
                      : ggml_mul(ctx, ggml_gelu(ctx, gate), up);
        } else {
            act = use_fused_glu
                      ? ggml_swiglu_split(ctx, gate, up)
                      : ggml_mul(ctx, ggml_silu(ctx, gate), up);
        }
    }

    struct ggml_tensor * experts = ggml_mul_mat_id(
        ctx, const_cast<struct ggml_tensor *>(banks.down), act, expert_ids);

    // Weight and reduce across k_len selected slots in canonical slot order
    experts = ggml_mul(ctx, experts, weights);
    ggml_build_forward_expand(graph, experts);

    std::vector<struct ggml_tensor *> cur_experts(static_cast<size_t>(k_len), nullptr);
    for (int64_t i = 0; i < k_len; ++i) {
        cur_experts[i] = ggml_view_2d(ctx, experts, d_model, n_tokens,
                                      experts->nb[2], static_cast<size_t>(i) * experts->nb[1]);
        ggml_build_forward_expand(graph, cur_experts[i]);
    }

    struct ggml_tensor * moe_out = cur_experts[0];
    for (int64_t i = 1; i < k_len; ++i) {
        moe_out = ggml_add(ctx, moe_out, cur_experts[i]);
        ggml_build_forward_expand(graph, moe_out);
    }
    if (k_len == 1) {
        moe_out = ggml_cont(ctx, moe_out);
    }
    return moe_out;
}

// Optional (sigmoid-gated) Shared Expert branch (Qwen2-MoE, Qwen3.5-MoE)
struct ggml_tensor * build_shared_expert(struct ggml_context * ctx,
                                         struct ggml_cgraph *  graph,
                                         const LayerWeights &  w,
                                         struct ggml_tensor *  ffn_in,
                                         bool                  use_swiglu) {
    if (!w.has_shared_expert()) return nullptr;

    struct ggml_tensor * sh_gate = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.ffn_gate_shexp), ffn_in);
    struct ggml_tensor * sh_up   = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.ffn_up_shexp),   ffn_in);
    ggml_build_forward_expand(graph, sh_gate);
    ggml_build_forward_expand(graph, sh_up);

    struct ggml_tensor * sh_act = use_swiglu
                                      ? ggml_swiglu_split(ctx, sh_gate, sh_up)
                                      : ggml_mul(ctx, ggml_silu(ctx, sh_gate), sh_up);
    struct ggml_tensor * sh_out = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.ffn_down_shexp), sh_act);

    if (w.ffn_gate_inp_shexp) {
        struct ggml_tensor * sh_gate_in = ggml_mul_mat(
            ctx, const_cast<struct ggml_tensor *>(w.ffn_gate_inp_shexp), ffn_in);
        struct ggml_tensor * sh_scale = ggml_sigmoid(ctx, sh_gate_in);
        sh_out = ggml_mul(ctx, sh_out, sh_scale);
    }
    return sh_out;
}

// Sparse MoE FFN + optional (gated) Shared Expert on already-normalized input `ffn_in`
// Exact numerical parity with llama.cpp build_moe_ffn() + Qwen2-MoE / Qwen3.5-MoE / Gemma 4 MoE.
struct ggml_tensor * build_moe_ffn(struct ggml_context * ctx,
                                   struct ggml_cgraph *  graph,
                                   const ModelConfig &   cfg,
                                   const LayerWeights &  w,
                                   struct ggml_tensor *  ffn_in,
                                   struct ggml_tensor *  router_in,
                                   int                   n_tokens,
                                   bool                  use_swiglu) {
    MoERouteTensors route = build_moe_router(ctx, graph, cfg, w, router_in, n_tokens);
    ExpertBankView banks;
    banks.gate_up = w.ffn_gate_up_exps;
    banks.gate    = w.ffn_gate_exps;
    banks.up      = w.ffn_up_exps;
    banks.down    = w.ffn_down_exps;

    struct ggml_tensor * moe_out = build_routed_experts_core(
        ctx, graph, cfg,
        banks,
        ffn_in, route.selected_experts, route.weights,
        cfg.n_experts_used, n_tokens, use_swiglu);

    struct ggml_tensor * sh_out = build_shared_expert(ctx, graph, w, ffn_in, use_swiglu);
    return sh_out ? ggml_add(ctx, moe_out, sh_out) : moe_out;
}

// Unified Post-Attention/Post-SSM RMSNorm + (Dense, Sparse MoE, or Dual-Branch Gemma 4 MoE) FFN + Residual 2 + Layer Scale
struct ggml_tensor * build_ffn_residual(struct ggml_context * ctx,
                                        struct ggml_cgraph *  graph,
                                        const ModelConfig &   cfg,
                                        const LayerWeights &  w,
                                        struct ggml_tensor *  H_mid,
                                        int                   n_tokens,
                                        bool                  use_swiglu) {
    struct ggml_tensor * ffn_out = nullptr;
    if (w.has_dual_branch_moe()) {
        // Gemma 4 Tier 2 MoE (26B-A4B): parallel dense MLP branch + routed MoE branch
        struct ggml_tensor * mlp_in  = rms_norm_weighted(ctx, H_mid, w.ffn_norm, cfg.rms_norm_eps);
        struct ggml_tensor * cur_mlp = build_dense_ffn(ctx, graph, cfg, w, mlp_in, use_swiglu);
        if (w.ffn_post_norm_1) {
            cur_mlp = rms_norm_weighted(ctx, cur_mlp, w.ffn_post_norm_1, cfg.rms_norm_eps);
        }

        struct ggml_tensor * moe_in    = w.ffn_pre_norm_2
                                             ? rms_norm_weighted(ctx, H_mid, w.ffn_pre_norm_2, cfg.rms_norm_eps)
                                             : mlp_in;
        struct ggml_tensor * router_in = w.ffn_gate_inp_s ? H_mid : moe_in;
        struct ggml_tensor * cur_moe   = build_moe_ffn(ctx, graph, cfg, w, moe_in, router_in, n_tokens, use_swiglu);
        if (w.ffn_post_norm_2) {
            cur_moe = rms_norm_weighted(ctx, cur_moe, w.ffn_post_norm_2, cfg.rms_norm_eps);
        }
        ffn_out = ggml_add(ctx, cur_mlp, cur_moe);
    } else {
        struct ggml_tensor * ffn_in = rms_norm_weighted(ctx, H_mid, w.ffn_norm, cfg.rms_norm_eps);
        if (w.ffn_kind == FFNKind::SPARSE_MOE) {
            struct ggml_tensor * router_in = w.ffn_gate_inp_s ? H_mid : ffn_in;
            ffn_out = build_moe_ffn(ctx, graph, cfg, w, ffn_in, router_in, n_tokens, use_swiglu);
        } else {
            ffn_out = build_dense_ffn(ctx, graph, cfg, w, ffn_in, use_swiglu);
        }
    }
    if (w.ffn_post_norm) {
        ffn_out = rms_norm_weighted(ctx, ffn_out, w.ffn_post_norm, cfg.rms_norm_eps);
    }
    struct ggml_tensor * H_out = ggml_add(ctx, H_mid, ffn_out);
    if (w.layer_out_scale) {
        H_out = ggml_mul(ctx, H_out, const_cast<struct ggml_tensor *>(w.layer_out_scale));
    }
    return H_out;
}

int resolve_kv_read_len(const KVCache & kv, int n_total, const FusedGraphOptions & opts) {
    int n_kv_read = n_total;
    if (opts.use_flash_attn && opts.pad_kv_stride > 0) {
        const int padded = ((n_total + opts.pad_kv_stride - 1) / opts.pad_kv_stride) * opts.pad_kv_stride;
        if (static_cast<size_t>(padded) <= kv.get_capacity()) {
            n_kv_read = padded;
        }
    }
    return n_kv_read;
}

struct ggml_tensor * build_attention_block_ext(struct ggml_context *      ctx,
                                               struct ggml_cgraph *       graph,
                                               const ModelConfig &        cfg,
                                               const LayerWeights &       w,
                                               const struct ggml_tensor * rope_freqs,
                                               KVCache &                  kv,
                                               struct ggml_tensor *       H_in,
                                               struct ggml_tensor *       pos_ids,
                                               struct ggml_tensor *       kv_row_idx,
                                               struct ggml_tensor *       kq_mask,
                                               int                        layer_idx,
                                               int                        n_tokens,
                                               int                        n_past,
                                               int                        n_kv_read,
                                               const FusedGraphOptions &  opts) {
    const int     n_total        = n_past + n_tokens;
    const int     global_l       = opts.global_layer_offset + layer_idx;
    const int32_t d_head_k       = cfg.layer_d_head_k(global_l);
    const int32_t d_head_v       = cfg.layer_d_head_v(global_l);
    const int32_t n_kv_heads     = cfg.layer_n_kv_heads(global_l);
    const int32_t rope_dim       = cfg.layer_rope_dim(global_l);
    const float   rope_freq_base = cfg.layer_rope_freq_base(global_l);

    // 1. Pre-Attention RMSNorm
    struct ggml_tensor * cur = rms_norm_weighted(ctx, H_in, w.attn_norm, cfg.rms_norm_eps);

    // 2. Q (plus optional fused output gate), K, V projections
    // Supports fused wqkv, standard wq/wk/wv, or Gemma 4 Global K=V (wv == nullptr)
    struct ggml_tensor * Q_mm = nullptr;
    struct ggml_tensor * K_mm = nullptr;
    struct ggml_tensor * V_mm = nullptr;
    if (w.wqkv) {
        struct ggml_tensor * qkv_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wqkv), cur);
        ggml_build_forward_expand(graph, qkv_mm);
        const int64_t q_dim = static_cast<int64_t>(d_head_k) * cfg.n_heads;
        const int64_t k_dim = static_cast<int64_t>(d_head_k) * n_kv_heads;
        const int64_t v_dim = static_cast<int64_t>(d_head_v) * n_kv_heads;
        const size_t  esize = ggml_element_size(qkv_mm);
        Q_mm = ggml_cont(ctx, ggml_view_2d(ctx, qkv_mm, q_dim, n_tokens, qkv_mm->nb[1], 0));
        K_mm = ggml_cont(ctx, ggml_view_2d(ctx, qkv_mm, k_dim, n_tokens, qkv_mm->nb[1], static_cast<size_t>(q_dim) * esize));
        V_mm = ggml_cont(ctx, ggml_view_2d(ctx, qkv_mm, v_dim, n_tokens, qkv_mm->nb[1], static_cast<size_t>(q_dim + k_dim) * esize));
    } else {
        Q_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wq), cur);
        K_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wk), cur);
        ggml_build_forward_expand(graph, Q_mm);
        ggml_build_forward_expand(graph, K_mm);
        if (w.wv) {
            V_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wv), cur);
            ggml_build_forward_expand(graph, V_mm);
        } else {
            // Gemma 4 K-equals-V global layer: V reuses raw pre-norm K projection
            V_mm = K_mm;
        }
    }

    if (w.bq) Q_mm = ggml_add(ctx, Q_mm, const_cast<struct ggml_tensor *>(w.bq));
    if (w.bk) K_mm = ggml_add(ctx, K_mm, const_cast<struct ggml_tensor *>(w.bk));
    if (w.wv && w.bv) V_mm = ggml_add(ctx, V_mm, const_cast<struct ggml_tensor *>(w.bv));

    struct ggml_tensor * Q    = nullptr;
    struct ggml_tensor * gate = nullptr;

    if (w.kind == LayerKind::GATED_ATTENTION) {
        struct ggml_tensor * Q_3d = ggml_reshape_3d(ctx, Q_mm, 2 * d_head_k, cfg.n_heads, n_tokens);
        Q = ggml_cont(ctx, ggml_view_3d(ctx, Q_3d, d_head_k, cfg.n_heads, n_tokens,
                                        Q_3d->nb[1], Q_3d->nb[2], 0));
        struct ggml_tensor * G_3d = ggml_cont(ctx, ggml_view_3d(ctx, Q_3d, d_head_k, cfg.n_heads, n_tokens,
                                        Q_3d->nb[1], Q_3d->nb[2], static_cast<size_t>(d_head_k) * sizeof(float)));
        gate = ggml_reshape_2d(ctx, G_3d, static_cast<int64_t>(d_head_k) * cfg.n_heads, n_tokens);
    } else {
        Q = ggml_reshape_3d(ctx, Q_mm, d_head_k, cfg.n_heads, n_tokens);
    }

    struct ggml_tensor * K = ggml_reshape_3d(ctx, K_mm, d_head_k, n_kv_heads, n_tokens);
    struct ggml_tensor * V = V_mm;

    // 3. Optional per-head QK-Norm and Gemma 4 weightless V-Norm
    if (w.attn_q_norm) {
        Q = rms_norm_weighted(ctx, Q, w.attn_q_norm, cfg.rms_norm_eps);
    }
    if (w.attn_k_norm) {
        K = rms_norm_weighted(ctx, K, w.attn_k_norm, cfg.rms_norm_eps);
    }
    if (cfg.attn_v_norm) {
        struct ggml_tensor * V_3d = ggml_reshape_3d(ctx, V, d_head_v, n_kv_heads, n_tokens);
        V_3d = ggml_rms_norm(ctx, V_3d, cfg.rms_norm_eps);
        V    = ggml_reshape_2d(ctx, V_3d, static_cast<int64_t>(d_head_v) * n_kv_heads, n_tokens);
    }

    // 4. Rotary Position Embedding on Q and K (partial/proportional rope_dim supported natively)
    struct ggml_tensor * rf = cfg.layer_uses_global_rope_freqs(global_l)
                                  ? const_cast<struct ggml_tensor *>(rope_freqs)
                                  : nullptr;
    Q = ggml_rope_ext(ctx, Q, pos_ids, rf, rope_dim, cfg.rope_mode, 0,
                      rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    K = ggml_rope_ext(ctx, K, pos_ids, rf, rope_dim, cfg.rope_mode, 0,
                      rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // 5. Append K and V into persistent KV Cache
    struct ggml_tensor * K_flat = ggml_reshape_2d(
        ctx, K, static_cast<int64_t>(d_head_k) * n_kv_heads, n_tokens);
    if (opts.use_set_rows && kv_row_idx) {
        ggml_build_forward_expand(graph, ggml_set_rows(ctx, kv.raw_k(layer_idx), K_flat, kv_row_idx));
        ggml_build_forward_expand(graph, ggml_set_rows(ctx, kv.raw_v(layer_idx), V, kv_row_idx));
    } else {
        ggml_build_forward_expand(
            graph, ggml_cpy(ctx, K_flat, kv.write_view_k(ctx, layer_idx, n_past, n_tokens)));
        ggml_build_forward_expand(
            graph, ggml_cpy(ctx, V, kv.write_view_v(ctx, layer_idx, n_past, n_tokens)));
    }

    // 6. Scaled Dot-Product Causal Attention (unified MHA / GQA / MQA, FlashAttention or standard)
    struct ggml_tensor * Q_perm = ggml_permute(ctx, Q, 0, 2, 1, 3);
    const float          scale  = (cfg.attention_scale > 0.0f)
                                      ? cfg.attention_scale
                                      : (1.0f / std::sqrt(static_cast<float>(d_head_k)));
    struct ggml_tensor * KQV_merged = nullptr;

    if (opts.use_flash_attn) {
        struct ggml_tensor * K_all = ggml_permute(
            ctx, kv.read_view_k(ctx, layer_idx, n_kv_read), 0, 2, 1, 3);
        struct ggml_tensor * V_all = ggml_permute(
            ctx, kv.read_view_v(ctx, layer_idx, n_kv_read), 0, 2, 1, 3);
        struct ggml_tensor * KQV = ggml_flash_attn_ext(
            ctx, Q_perm, K_all, V_all, kq_mask, scale, 0.0f, cfg.attn_logit_softcapping);
        KQV_merged = ggml_reshape_2d(
            ctx, KQV, static_cast<int64_t>(d_head_v) * cfg.n_heads, n_tokens);
    } else {
        struct ggml_tensor * K_raw = kv.read_view_k(ctx, layer_idx, n_total);
        if (ggml_is_quantized(K_raw->type)) {
            K_raw = ggml_cast(ctx, K_raw, GGML_TYPE_F32);
        }
        struct ggml_tensor * K_all   = ggml_permute(ctx, K_raw, 0, 2, 1, 3);
        struct ggml_tensor * KQ      = ggml_mul_mat(ctx, K_all, Q_perm);
        struct ggml_tensor * KQ_soft = nullptr;
        if (cfg.attn_logit_softcapping > 0.0f) {
            KQ      = ggml_scale(ctx, KQ, scale / cfg.attn_logit_softcapping);
            KQ      = ggml_tanh(ctx, KQ);
            KQ      = ggml_scale(ctx, KQ, cfg.attn_logit_softcapping);
            KQ_soft = ggml_soft_max_ext(ctx, KQ, kq_mask, 1.0f, 0.0f);
        } else {
            KQ_soft = ggml_soft_max_ext(ctx, KQ, kq_mask, scale, 0.0f);
        }

        struct ggml_tensor * V_raw = kv.read_view_v(ctx, layer_idx, n_total);
        if (ggml_is_quantized(V_raw->type)) {
            V_raw = ggml_cast(ctx, V_raw, GGML_TYPE_F32);
        }
        struct ggml_tensor * V_all = ggml_cont(
            ctx, ggml_permute(ctx, V_raw, 1, 2, 0, 3));
        struct ggml_tensor * KQV = ggml_mul_mat(ctx, V_all, KQ_soft);
        KQV_merged = ggml_cont_2d(
            ctx,
            ggml_permute(ctx, KQV, 0, 2, 1, 3),
            static_cast<int64_t>(d_head_v) * cfg.n_heads,
            n_tokens);
    }

    // 7. Optional Attention Output Gate (sigmoid(gate) * attn_out before Wo)
    if (gate) {
        KQV_merged = ggml_mul(ctx, KQV_merged, ggml_sigmoid(ctx, gate));
    }

    // 8. Output projection + optional Post-Attention Norm (Gemma 2/3/4) + Residual 1
    struct ggml_tensor * attn_out = linear_proj(ctx, KQV_merged, w.wo, w.bo);
    if (w.attn_post_norm) {
        attn_out = rms_norm_weighted(ctx, attn_out, w.attn_post_norm, cfg.rms_norm_eps);
    }
    return ggml_add(ctx, H_in, attn_out);
}

struct ggml_tensor * build_attention_block(struct ggml_context *      ctx,
                                           struct ggml_cgraph *       graph,
                                           const ModelConfig &        cfg,
                                           const LayerWeights &       w,
                                           const struct ggml_tensor * rope_freqs,
                                           KVCache &                  kv,
                                           struct ggml_tensor *       H_in,
                                           struct ggml_tensor *       pos_ids,
                                           struct ggml_tensor *       kq_mask,
                                           int                        layer_idx,
                                           int                        n_tokens,
                                           int                        n_past,
                                           int                        global_layer_idx) {
    FusedGraphOptions def_opts;
    def_opts.global_layer_offset = (global_layer_idx >= 0) ? (global_layer_idx - layer_idx) : 0;
    return build_attention_block_ext(ctx, graph, cfg, w, rope_freqs, kv,
                                     H_in, pos_ids, nullptr, kq_mask,
                                     layer_idx, n_tokens, n_past, n_past + n_tokens, def_opts);
}

struct ggml_tensor * build_gated_deltanet_block(struct ggml_context * ctx,
                                                struct ggml_cgraph *  graph,
                                                const ModelConfig &   cfg,
                                                const LayerWeights &  w,
                                                RecurrentStateCache * recurrent_cache,
                                                struct ggml_tensor *  H_in,
                                                int                   layer_idx,
                                                int                   n_tokens) {
    const int64_t S_v      = cfg.ssm_state_size;
    const int64_t n_groups = cfg.ssm_group_count;
    const int64_t H_v      = cfg.ssm_time_step_rank;
    const int64_t qk_dim   = n_groups * S_v;
    const int64_t v_dim    = cfg.ssm_inner_size;
    const int64_t qkv_dim  = 2 * qk_dim + v_dim;
    const int64_t d_conv   = cfg.ssm_conv_kernel;

    // 1. Pre-SSM RMSNorm
    struct ggml_tensor * cur = rms_norm_weighted(ctx, H_in, w.attn_norm, cfg.rms_norm_eps);

    // 2. Fused QKV, Output Gate Z, Alpha, and Beta projections (grouped consecutively on `cur`
    // so CPU shared-src1 MUL_MAT fusion quantizes `cur` once and skips 3 threadpool barriers)
    struct ggml_tensor * qkv     = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.attn_qkv), cur);
    struct ggml_tensor * gate_z  = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.attn_gate), cur);
    struct ggml_tensor * alpha   = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.ssm_alpha), cur);
    struct ggml_tensor * beta_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.ssm_beta), cur);
    ggml_build_forward_expand(graph, qkv);
    ggml_build_forward_expand(graph, gate_z);
    ggml_build_forward_expand(graph, alpha);
    ggml_build_forward_expand(graph, beta_mm);

    // 3. Causal Conv1D with persistent rolling state [d_conv - 1, qkv_dim]
    struct ggml_tensor * conv_state = recurrent_cache->get_conv_state(layer_idx);
    struct ggml_tensor * qkv_t      = ggml_cont(ctx, ggml_transpose(ctx, qkv)); // [n_tokens, qkv_dim]
    struct ggml_tensor * conv_in    = ggml_concat(ctx, conv_state, qkv_t, 0);  // [d_conv - 1 + n_tokens, qkv_dim]

    struct ggml_tensor * new_conv_state = ggml_view_2d(
        ctx, conv_in, d_conv - 1, qkv_dim, conv_in->nb[1], static_cast<size_t>(n_tokens) * sizeof(float));
    ggml_build_forward_expand(graph, ggml_cpy(ctx, new_conv_state, conv_state));

    struct ggml_tensor * conv_in_3d = ggml_reshape_3d(ctx, conv_in, d_conv - 1 + n_tokens, qkv_dim, 1);
    struct ggml_tensor * qkv_conv   = ggml_silu(
        ctx, ggml_ssm_conv(ctx, conv_in_3d, const_cast<struct ggml_tensor *>(w.ssm_conv1d))); // [qkv_dim, n_tokens, 1]
    struct ggml_tensor * qkv_2d = ggml_reshape_2d(ctx, qkv_conv, qkv_dim, n_tokens);

    // 4. Split Q, K, V and L2-normalize Q and K (kernel internally multiplies output by 1 / sqrt(S_v))
    struct ggml_tensor * Q_raw = ggml_cont(
        ctx, ggml_view_2d(ctx, qkv_2d, qk_dim, n_tokens, qkv_2d->nb[1], 0));
    struct ggml_tensor * K_raw = ggml_cont(
        ctx, ggml_view_2d(ctx, qkv_2d, qk_dim, n_tokens, qkv_2d->nb[1], static_cast<size_t>(qk_dim) * sizeof(float)));
    struct ggml_tensor * V_raw = ggml_cont(
        ctx, ggml_view_2d(ctx, qkv_2d, v_dim, n_tokens, qkv_2d->nb[1], static_cast<size_t>(2 * qk_dim) * sizeof(float)));

    struct ggml_tensor * Q = ggml_l2_norm(ctx, ggml_reshape_4d(ctx, Q_raw, S_v, n_groups, n_tokens, 1), cfg.rms_norm_eps);
    struct ggml_tensor * K = ggml_l2_norm(ctx, ggml_reshape_4d(ctx, K_raw, S_v, n_groups, n_tokens, 1), cfg.rms_norm_eps);
    struct ggml_tensor * V = ggml_reshape_4d(ctx, V_raw, S_v, H_v, n_tokens, 1);

    // 5. Log decay `g` and delta update rate `beta`
    struct ggml_tensor * g = ggml_mul(
        ctx,
        ggml_softplus(ctx, ggml_add(ctx, alpha, const_cast<struct ggml_tensor *>(w.ssm_dt_bias))),
        const_cast<struct ggml_tensor *>(w.ssm_a));
    g = ggml_reshape_4d(ctx, g, 1, H_v, n_tokens, 1);

    struct ggml_tensor * beta = ggml_sigmoid(ctx, beta_mm);
    beta = ggml_reshape_4d(ctx, beta, 1, H_v, n_tokens, 1);

    // 6. Gated DeltaNet recurrent kernel + persistent state write-back
    struct ggml_tensor * ssm_state = recurrent_cache->get_ssm_state(layer_idx);
    struct ggml_tensor * gdn       = ggml_gated_delta_net(ctx, Q, K, V, g, beta, ssm_state, 1);

    struct ggml_tensor * gdn_out   = ggml_view_2d(ctx, gdn, v_dim, n_tokens, gdn->nb[1], 0);
    struct ggml_tensor * new_state = ggml_view_4d(
        ctx, gdn, S_v, S_v, H_v, 1,
        static_cast<size_t>(S_v) * sizeof(float),
        static_cast<size_t>(S_v * S_v) * sizeof(float),
        static_cast<size_t>(S_v * S_v * H_v) * sizeof(float),
        static_cast<size_t>(n_tokens) * gdn->nb[1]);
    ggml_build_forward_expand(graph, ggml_cpy(ctx, new_state, ssm_state));

    // 7. Per-head RMSNorm * SiLU(gate_z) -> ssm_out projection + Residual 1
    struct ggml_tensor * gdn_3d   = ggml_reshape_3d(ctx, ggml_cont(ctx, gdn_out), S_v, H_v, n_tokens);
    struct ggml_tensor * gdn_norm = ggml_reshape_2d(
        ctx, rms_norm_weighted(ctx, gdn_3d, w.ssm_norm, cfg.rms_norm_eps), v_dim, n_tokens);
    struct ggml_tensor * gated    = ggml_mul(ctx, gdn_norm, ggml_silu(ctx, gate_z));
    struct ggml_tensor * ssm_proj = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.ssm_out), gated);

    return ggml_add(ctx, H_in, ssm_proj);
}

} // namespace

GraphBudget estimate_graph_budget(const ModelConfig & cfg, size_t n_layers_in_graph) {
    const size_t n = std::max<size_t>(1, n_layers_in_graph);
    size_t nodes_per_layer   = 112;
    size_t tensors_per_layer = 132;
    if (cfg.is_moe()) {
        const size_t k = static_cast<size_t>(std::max<int32_t>(1, cfg.n_experts_used));
        nodes_per_layer   = 128 + 3 * k;
        tensors_per_layer = 160 + 4 * k;
    }

    GraphBudget b;
    b.graph_nodes = std::max<size_t>(GGML_DEFAULT_GRAPH_SIZE, n * nodes_per_layer + 64);
    const size_t n_tensors = std::max<size_t>(256, n * tensors_per_layer + 128);
    b.ctx_bytes = ggml_tensor_overhead() * n_tensors +
                  ggml_graph_overhead_custom(b.graph_nodes, /*grads=*/false);
    return b;
}

LayerGraphIO build_layer_graph(struct ggml_context *      ctx,
                               const ModelConfig &        cfg,
                               const LayerWeights &       w,
                               const struct ggml_tensor * rope_freqs,
                               KVCache &                  kv,
                               RecurrentStateCache *      recurrent_cache,
                               int                        layer_idx,
                               int                        n_tokens,
                               int                        n_past,
                               int                        global_layer_idx) {
    LayerGraphIO io;
    const int n_total = n_past + n_tokens;

    io.H_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.d_model, n_tokens);
    ggml_set_name(io.H_in, "H_in");
    ggml_set_input(io.H_in);

    const GraphBudget budget = estimate_graph_budget(cfg, 1);
    io.graph = ggml_new_graph_custom(ctx, budget.graph_nodes, /*grads=*/false);

    struct ggml_tensor * H_mid = nullptr;
    if (w.kind == LayerKind::GATED_DELTANET_SSM) {
        H_mid = build_gated_deltanet_block(ctx, io.graph, cfg, w, recurrent_cache, io.H_in, layer_idx, n_tokens);
    } else {
        io.pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(io.pos_ids, "pos_ids");
        ggml_set_input(io.pos_ids);

        io.kq_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_total, n_tokens);
        ggml_set_name(io.kq_mask, "kq_mask");
        ggml_set_input(io.kq_mask);

        H_mid = build_attention_block(ctx, io.graph, cfg, w, rope_freqs, kv,
                                      io.H_in, io.pos_ids, io.kq_mask, layer_idx, n_tokens, n_past,
                                      global_layer_idx);
    }

    io.H_out = build_ffn_residual(ctx, io.graph, cfg, w, H_mid, n_tokens, /*use_swiglu=*/false);
    ggml_set_name(io.H_out, "H_out");
    ggml_set_output(io.H_out);
    ggml_build_forward_expand(io.graph, io.H_out);

    return io;
}

FinalNormGraphIO build_final_norm_graph(struct ggml_context *      ctx,
                                        const ModelConfig &        cfg,
                                        const struct ggml_tensor * output_norm,
                                        int                        n_tokens,
                                        struct ggml_tensor *       ext_H_in) {
    FinalNormGraphIO io;
    struct ggml_tensor * h_in = ext_H_in;
    if (!h_in) {
        io.H_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.d_model, n_tokens);
        ggml_set_name(io.H_in, "H_final_in");
        ggml_set_input(io.H_in);
        h_in = io.H_in;
    }

    io.H_out = rms_norm_weighted(ctx, h_in, output_norm, cfg.rms_norm_eps);
    ggml_set_name(io.H_out, "H_final_out");
    ggml_set_output(io.H_out);

    io.graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(io.graph, io.H_out);
    return io;
}

PreMoEGraphIO build_layer_pre_moe_graph(struct ggml_context *      ctx,
                                        const ModelConfig &        cfg,
                                        const LayerWeights &       w,
                                        const struct ggml_tensor * rope_freqs,
                                        KVCache &                  kv,
                                        RecurrentStateCache *      recurrent_cache,
                                        int                        layer_idx,
                                        int                        n_tokens,
                                        int                        n_past,
                                        const FusedGraphOptions &  opts,
                                        const PreMoEExternalIO *   ext) {
    PreMoEGraphIO io;
    const int n_total   = n_past + n_tokens;
    const int n_kv_read = resolve_kv_read_len(kv, n_total, opts);
    const bool need_padded_mask =
        (opts.use_flash_attn && opts.pad_kv_stride > 0 && (n_kv_read % opts.pad_kv_stride == 0));

    struct ggml_tensor * h_in = (ext && ext->H_in) ? ext->H_in : nullptr;
    if (!h_in) {
        io.H_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.d_model, n_tokens);
        ggml_set_name(io.H_in, "H_in");
        ggml_set_input(io.H_in);
        h_in = io.H_in;
    }

    const GraphBudget budget = estimate_graph_budget(cfg, 1);
    io.graph = ggml_new_graph_custom(ctx, budget.graph_nodes, /*grads=*/false);

    struct ggml_tensor * H_mid = nullptr;
    if (w.kind == LayerKind::GATED_DELTANET_SSM) {
        H_mid = build_gated_deltanet_block(ctx, io.graph, cfg, w, recurrent_cache, h_in, layer_idx, n_tokens);
    } else {
        struct ggml_tensor * pos_ids = (ext && ext->pos_ids) ? ext->pos_ids : nullptr;
        if (!pos_ids) {
            io.pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_name(io.pos_ids, "pos_ids");
            ggml_set_input(io.pos_ids);
            pos_ids = io.pos_ids;
        }

        struct ggml_tensor * kv_row_idx = nullptr;
        if (opts.use_set_rows) {
            kv_row_idx = (ext && ext->kv_row_idx) ? ext->kv_row_idx : nullptr;
            if (!kv_row_idx) {
                io.kv_row_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
                ggml_set_name(io.kv_row_idx, "kv_row_idx");
                ggml_set_input(io.kv_row_idx);
                kv_row_idx = io.kv_row_idx;
            }
        }

        const int  global_l = opts.global_layer_offset + layer_idx;
        const bool is_swa   = cfg.has_swa() && cfg.layer_is_swa(global_l);
        struct ggml_tensor * kq_mask = nullptr;
        if (n_tokens > 1 || need_padded_mask || !opts.use_flash_attn || is_swa) {
            kq_mask = (ext && ext->kq_mask) ? ext->kq_mask : nullptr;
            if (!kq_mask) {
                const enum ggml_type mask_type = opts.use_flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
                io.kq_mask = ggml_new_tensor_2d(ctx, mask_type, n_kv_read, n_tokens);
                ggml_set_name(io.kq_mask, "kq_mask");
                ggml_set_input(io.kq_mask);
                kq_mask = io.kq_mask;
            }
        }

        H_mid = build_attention_block_ext(ctx, io.graph, cfg, w, rope_freqs, kv,
                                          h_in, pos_ids, kv_row_idx, kq_mask,
                                          layer_idx, n_tokens, n_past, n_kv_read, opts);
    }

    struct ggml_tensor * ffn_in = nullptr;
    struct ggml_tensor * H_base = nullptr;
    MoERouteTensors route;

    if (w.has_dual_branch_moe()) {
        // Gemma 4 Tier 2 MoE Stage 1:
        //   H_base = post_ffw_norm_1(dense_mlp(ffn_norm(H_mid)))
        //   ffn_in = pre_ffw_norm_2(H_mid)
        //   router operates on raw H_mid (with ffn_gate_inp.scale & ffn_down_exps.scale)
        struct ggml_tensor * mlp_in  = rms_norm_weighted(ctx, H_mid, w.ffn_norm, cfg.rms_norm_eps);
        struct ggml_tensor * cur_mlp = build_dense_ffn(ctx, io.graph, cfg, w, mlp_in, opts.use_swiglu);
        if (w.ffn_post_norm_1) {
            cur_mlp = rms_norm_weighted(ctx, cur_mlp, w.ffn_post_norm_1, cfg.rms_norm_eps);
        }
        ffn_in = w.ffn_pre_norm_2
                     ? rms_norm_weighted(ctx, H_mid, w.ffn_pre_norm_2, cfg.rms_norm_eps)
                     : mlp_in;
        struct ggml_tensor * router_in = w.ffn_gate_inp_s ? H_mid : ffn_in;
        route  = build_moe_router(ctx, io.graph, cfg, w, router_in, n_tokens);
        H_base = cur_mlp;
    } else {
        ffn_in = rms_norm_weighted(ctx, H_mid, w.ffn_norm, cfg.rms_norm_eps);
        struct ggml_tensor * router_in = w.ffn_gate_inp_s ? H_mid : ffn_in;
        route  = build_moe_router(ctx, io.graph, cfg, w, router_in, n_tokens);
        struct ggml_tensor * sh_out = build_shared_expert(ctx, io.graph, w, ffn_in, opts.use_swiglu);
        H_base = sh_out ? ggml_add(ctx, H_mid, sh_out) : H_mid;
    }

    // Materialize contiguous non-view outputs so ggml_gallocr never frees a backing view_src
    // (such as ARGSORT or DIV under reshape/view) before host readback via ggml_backend_tensor_get.
    auto materialize_output = [&](struct ggml_tensor * t) -> struct ggml_tensor * {
        return (t->view_src != nullptr || !ggml_is_contiguous(t)) ? ggml_cont(ctx, t) : t;
    };

    if (ext && ext->H_base_dst) {
        ggml_build_forward_expand(io.graph, ggml_cpy(ctx, H_base, ext->H_base_dst));
    } else {
        io.H_base = materialize_output(H_base);
        ggml_set_name(io.H_base, "H_base");
        ggml_set_output(io.H_base);
        ggml_build_forward_expand(io.graph, io.H_base);
    }

    if (w.has_dual_branch_moe()) {
        if (ext && ext->H_mid_dst) {
            ggml_build_forward_expand(io.graph, ggml_cpy(ctx, H_mid, ext->H_mid_dst));
        } else {
            io.H_mid = materialize_output(H_mid);
            ggml_set_name(io.H_mid, "H_mid");
            ggml_set_output(io.H_mid);
            ggml_build_forward_expand(io.graph, io.H_mid);
        }
    }

    if (ext && ext->ffn_in_dst) {
        ggml_build_forward_expand(io.graph, ggml_cpy(ctx, ffn_in, ext->ffn_in_dst));
    } else {
        io.ffn_in = materialize_output(ffn_in);
        ggml_set_name(io.ffn_in, "ffn_in");
        ggml_set_output(io.ffn_in);
        ggml_build_forward_expand(io.graph, io.ffn_in);
    }

    if (ext && ext->w_dst) {
        ggml_build_forward_expand(io.graph, ggml_cpy(ctx, route.weights, ext->w_dst));
    } else {
        io.routing_weights = materialize_output(route.weights);
        ggml_set_name(io.routing_weights, "routing_weights");
        ggml_set_output(io.routing_weights);
        ggml_build_forward_expand(io.graph, io.routing_weights);
    }

    io.selected_ids = materialize_output(route.selected_experts);
    ggml_set_name(io.selected_ids, "selected_ids");
    ggml_set_output(io.selected_ids);
    ggml_build_forward_expand(io.graph, io.selected_ids);
    return io;
}

RoutedExpertsGraphIO build_routed_experts_graph(struct ggml_context *           ctx,
                                                const ModelConfig &             cfg,
                                                const ExpertBankView &          banks,
                                                int                             k_len,
                                                int                             n_tokens,
                                                bool                            use_swiglu,
                                                const RoutedExpertsExternalIO * ext) {
    RoutedExpertsGraphIO io;

    struct ggml_tensor * ffn_in = (ext && ext->ffn_in) ? ext->ffn_in : nullptr;
    if (!ffn_in) {
        io.ffn_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.d_model, n_tokens);
        ggml_set_name(io.ffn_in, "wave_ffn_in");
        ggml_set_input(io.ffn_in);
        ffn_in = io.ffn_in;
    }

    io.expert_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k_len, n_tokens);
    ggml_set_name(io.expert_ids, "wave_expert_ids");
    ggml_set_input(io.expert_ids);

    struct ggml_tensor * weights = (ext && ext->weights) ? ext->weights : nullptr;
    if (!weights) {
        io.routing_weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k_len, n_tokens);
        ggml_set_name(io.routing_weights, "wave_routing_weights");
        ggml_set_input(io.routing_weights);
        weights = io.routing_weights;
    }

    const GraphBudget budget = estimate_graph_budget(cfg, 1);
    io.graph = ggml_new_graph_custom(ctx, budget.graph_nodes, /*grads=*/false);

    struct ggml_tensor * moe_out = build_routed_experts_core(
        ctx, io.graph, cfg,
        banks,
        ffn_in, io.expert_ids, weights,
        k_len, n_tokens, use_swiglu);

    if (ext && ext->H_base && ext->H_out_dst) {
        struct ggml_tensor * h_out = nullptr;
        if (ext->H_mid) {
            // Dual-branch Gemma 4 MoE finalize fused on GPU:
            //   cur_moe = post_ffw_norm_2(moe_out)
            //   combined = post_ffw_norm(cur_mlp + cur_moe)
            //   h_out = (H_mid + combined) * layer_out_scale
            struct ggml_tensor * cur_moe = ext->ffn_post_norm_2
                                               ? rms_norm_weighted(ctx, moe_out, ext->ffn_post_norm_2, cfg.rms_norm_eps)
                                               : moe_out;
            struct ggml_tensor * combined = ggml_add(ctx, ext->H_base, cur_moe);
            if (ext->ffn_post_norm) {
                combined = rms_norm_weighted(ctx, combined, ext->ffn_post_norm, cfg.rms_norm_eps);
            }
            h_out = ggml_add(ctx, ext->H_mid, combined);
        } else {
            h_out = ggml_add(ctx, ext->H_base, moe_out);
        }
        if (ext->layer_out_scale) {
            h_out = ggml_mul(ctx, h_out, const_cast<struct ggml_tensor *>(ext->layer_out_scale));
        }
        ggml_build_forward_expand(io.graph, ggml_cpy(ctx, h_out, ext->H_out_dst));
    } else {
        io.moe_out = moe_out;
        ggml_set_name(io.moe_out, "wave_moe_out");
        ggml_set_output(io.moe_out);
        ggml_build_forward_expand(io.graph, io.moe_out);
    }
    return io;
}

struct ggml_cgraph * build_dense_layer_ext_graph(struct ggml_context *      ctx,
                                                 const ModelConfig &        cfg,
                                                 const LayerWeights &       w,
                                                 const struct ggml_tensor * rope_freqs,
                                                 KVCache &                  kv,
                                                 RecurrentStateCache *      recurrent_cache,
                                                 int                        layer_idx,
                                                 int                        n_tokens,
                                                 int                        n_past,
                                                 const FusedGraphOptions &  opts,
                                                 struct ggml_tensor *       ext_H_in,
                                                 struct ggml_tensor *       ext_pos_ids,
                                                 struct ggml_tensor *       ext_kv_row_idx,
                                                 struct ggml_tensor *       ext_kq_mask,
                                                 struct ggml_tensor *       ext_H_out_dst) {
    const int n_total   = n_past + n_tokens;
    const int n_kv_read = resolve_kv_read_len(kv, n_total, opts);

    const GraphBudget budget = estimate_graph_budget(cfg, 1);
    struct ggml_cgraph * gf  = ggml_new_graph_custom(ctx, budget.graph_nodes, /*grads=*/false);

    struct ggml_tensor * H_mid = nullptr;
    if (w.kind == LayerKind::GATED_DELTANET_SSM) {
        H_mid = build_gated_deltanet_block(ctx, gf, cfg, w, recurrent_cache, ext_H_in, layer_idx, n_tokens);
    } else {
        H_mid = build_attention_block_ext(ctx, gf, cfg, w, rope_freqs, kv,
                                          ext_H_in, ext_pos_ids, ext_kv_row_idx, ext_kq_mask,
                                          layer_idx, n_tokens, n_past, n_kv_read, opts);
    }

    struct ggml_tensor * H_out = build_ffn_residual(ctx, gf, cfg, w, H_mid, n_tokens, opts.use_swiglu);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, H_out, ext_H_out_dst));
    return gf;
}

LayerGraphIO build_fused_layers_graph(struct ggml_context *                     ctx,
                                      const ModelConfig &                       cfg,
                                      const std::vector<const LayerWeights *> & layers,
                                      const struct ggml_tensor *                rope_freqs,
                                      const struct ggml_tensor *                output_norm,
                                      KVCache &                                 kv,
                                      RecurrentStateCache *                     recurrent_cache,
                                      int                                       n_tokens,
                                      int                                       n_past,
                                      const FusedGraphOptions &                 opts) {
    LayerGraphIO io;
    const int    n_total = n_past + n_tokens;
    const size_t n_fused = layers.size();

    bool has_attn        = false;
    bool has_global_attn = false;
    bool has_swa_attn    = false;
    for (size_t l = 0; l < n_fused; ++l) {
        if (layers[l]->kind != LayerKind::GATED_DELTANET_SSM) {
            has_attn = true;
            const int global_l = opts.global_layer_offset + static_cast<int>(l);
            if (cfg.has_swa() && cfg.layer_is_swa(global_l)) {
                has_swa_attn = true;
            } else {
                has_global_attn = true;
            }
        }
    }

    int n_kv_read = n_total;
    if (has_attn && opts.use_flash_attn && opts.pad_kv_stride > 0) {
        const int padded = ((n_total + opts.pad_kv_stride - 1) / opts.pad_kv_stride) * opts.pad_kv_stride;
        if (static_cast<size_t>(padded) <= kv.get_capacity()) {
            n_kv_read = padded;
        }
    }
    const bool need_padded_mask =
        (has_attn && opts.use_flash_attn && opts.pad_kv_stride > 0 && (n_kv_read % opts.pad_kv_stride == 0));

    io.H_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.d_model, n_tokens);
    ggml_set_name(io.H_in, "H_in");
    ggml_set_input(io.H_in);

    if (has_attn) {
        io.pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(io.pos_ids, "pos_ids");
        ggml_set_input(io.pos_ids);

        if (opts.use_set_rows) {
            io.kv_row_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
            ggml_set_name(io.kv_row_idx, "kv_row_idx");
            ggml_set_input(io.kv_row_idx);
        }

        const enum ggml_type mask_type = opts.use_flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

        // Global causal mask is needed for prefill (n_tokens > 1) or when padding KV slots beyond n_total
        if (has_global_attn && (n_tokens > 1 || need_padded_mask)) {
            io.kq_mask = ggml_new_tensor_2d(ctx, mask_type, n_kv_read, n_tokens);
            ggml_set_name(io.kq_mask, "kq_mask");
            ggml_set_input(io.kq_mask);
        }

        // SWA mask is always required for sliding-window layers (even at n_tokens == 1 decode)
        if (has_swa_attn) {
            io.kq_mask_swa = ggml_new_tensor_2d(ctx, mask_type, n_kv_read, n_tokens);
            ggml_set_name(io.kq_mask_swa, "kq_mask_swa");
            ggml_set_input(io.kq_mask_swa);
        }
    }

    const GraphBudget budget = estimate_graph_budget(cfg, n_fused);
    io.graph = ggml_new_graph_custom(ctx, budget.graph_nodes, /*grads=*/false);

    struct ggml_tensor * H_cur = io.H_in;

    for (size_t l = 0; l < n_fused; ++l) {
        const LayerWeights & w         = *layers[l];
        const int            layer_idx = static_cast<int>(l);
        const int            global_l  = opts.global_layer_offset + layer_idx;
        struct ggml_tensor * H_mid     = nullptr;

        if (w.kind == LayerKind::GATED_DELTANET_SSM) {
            H_mid = build_gated_deltanet_block(
                ctx, io.graph, cfg, w, recurrent_cache, H_cur, layer_idx, n_tokens);
        } else {
            struct ggml_tensor * active_mask =
                (cfg.has_swa() && cfg.layer_is_swa(global_l)) ? io.kq_mask_swa : io.kq_mask;
            H_mid = build_attention_block_ext(
                ctx, io.graph, cfg, w, rope_freqs, kv,
                H_cur, io.pos_ids, io.kv_row_idx, active_mask,
                layer_idx, n_tokens, n_past, n_kv_read, opts);
        }

        // 9-10. Post-Attention / Post-SSM RMSNorm + (Dense or Sparse MoE) FFN + Residual 2
        // Expand per layer to keep topological ordering strict across state writes
        H_cur = build_ffn_residual(ctx, io.graph, cfg, w, H_mid, n_tokens, opts.use_swiglu);
        ggml_build_forward_expand(io.graph, H_cur);
#ifdef OPENGP_ENABLE_DIAGNOSTICS
        if (!opts.capture_global_layers.empty()) {
            for (int req_l : opts.capture_global_layers) {
                if (req_l == global_l) {
                    struct ggml_tensor * tap = ggml_dup(ctx, H_cur);
                    ggml_set_output(tap);
                    ggml_build_forward_expand(io.graph, tap);
                    io.captured_layers.push_back({ global_l, tap });
                    break;
                }
            }
        }
#endif
    }

    if (opts.apply_final_norm && output_norm) {
        H_cur = rms_norm_weighted(ctx, H_cur, output_norm, cfg.rms_norm_eps);
    }

    io.H_out = H_cur;
    ggml_set_name(io.H_out, "H_out");
    ggml_set_output(io.H_out);
    ggml_build_forward_expand(io.graph, io.H_out);
    return io;
}

} // namespace reasoner
} // namespace opengp
