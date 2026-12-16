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

// Dense SwiGLU FFN on already-normalized input `ffn_in` (preserves exact op order for CPU/CUDA fusion)
struct ggml_tensor * build_dense_ffn(struct ggml_context * ctx,
                                     struct ggml_cgraph *  graph,
                                     const LayerWeights &  w,
                                     struct ggml_tensor *  ffn_in,
                                     bool                  use_swiglu) {
    struct ggml_tensor * gate_proj = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.w_gate), ffn_in);
    struct ggml_tensor * up_proj   = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.w_up), ffn_in);
    ggml_build_forward_expand(graph, gate_proj);
    ggml_build_forward_expand(graph, up_proj);
    struct ggml_tensor * ffn_act = use_swiglu
                                       ? ggml_swiglu_split(ctx, gate_proj, up_proj)
                                       : ggml_mul(ctx, ggml_silu(ctx, gate_proj), up_proj);
    return ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.w_down), ffn_act);
}

struct MoERouteTensors {
    struct ggml_tensor * selected_experts = nullptr; // [K, n_tokens] (I32)
    struct ggml_tensor * weights          = nullptr; // [1, K, n_tokens] (F32)
};

// Shared MoE router: logits -> gating -> top-k -> gather -> optional renorm & scale
MoERouteTensors build_moe_router(struct ggml_context * ctx,
                                 struct ggml_cgraph *  graph,
                                 const ModelConfig &   cfg,
                                 const LayerWeights &  w,
                                 struct ggml_tensor *  ffn_in,
                                 int                   n_tokens) {
    const int64_t E = cfg.n_experts;
    const int64_t K = cfg.n_experts_used;

    // 1. Router logits [E, n_tokens]
    struct ggml_tensor * logits = linear_proj(ctx, ffn_in, w.ffn_gate_inp, w.ffn_gate_inp_b);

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

    // Expand weights early so backend topk_moe fusion patterns can match cleanly
    ggml_build_forward_expand(graph, weights);

    MoERouteTensors r;
    r.selected_experts = selected_experts;
    r.weights          = weights;
    return r;
}

// Shared indexed routed-expert SwiGLU + weighted canonical reduction over [k_len, n_tokens]
// Supports both fused gate_up_exps ([d_model, 2*F_exp, N]) and separate gate_exps + up_exps.
struct ggml_tensor * build_routed_experts_core(struct ggml_context *  ctx,
                                               struct ggml_cgraph *   graph,
                                               int64_t                d_model,
                                               const ExpertBankView & banks,
                                               struct ggml_tensor *   ffn_in,
                                               struct ggml_tensor *   expert_ids,
                                               struct ggml_tensor *   weights,
                                               int64_t                k_len,
                                               int                    n_tokens,
                                               bool                   use_swiglu) {
    struct ggml_tensor * cur_3d = ggml_reshape_3d(ctx, ffn_in, d_model, 1, n_tokens);
    struct ggml_tensor * act    = nullptr;

    if (banks.gate_up) {
        struct ggml_tensor * gate_up = ggml_mul_mat_id(
            ctx, const_cast<struct ggml_tensor *>(banks.gate_up), cur_3d, expert_ids);
        ggml_build_forward_expand(graph, gate_up);
        if (use_swiglu) {
            act = ggml_swiglu(ctx, gate_up);
        } else {
            const int64_t f_exp = gate_up->ne[0] / 2;
            struct ggml_tensor * gate = ggml_cont(ctx, ggml_view_3d(
                ctx, gate_up, f_exp, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], 0));
            struct ggml_tensor * up   = ggml_cont(ctx, ggml_view_3d(
                ctx, gate_up, f_exp, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], static_cast<size_t>(f_exp) * gate_up->nb[0]));
            act = ggml_mul(ctx, ggml_silu(ctx, gate), up);
        }
    } else {
        struct ggml_tensor * up   = ggml_mul_mat_id(ctx, const_cast<struct ggml_tensor *>(banks.up),   cur_3d, expert_ids);
        struct ggml_tensor * gate = ggml_mul_mat_id(ctx, const_cast<struct ggml_tensor *>(banks.gate), cur_3d, expert_ids);
        ggml_build_forward_expand(graph, up);
        ggml_build_forward_expand(graph, gate);

        act = use_swiglu
                  ? ggml_swiglu_split(ctx, gate, up)
                  : ggml_mul(ctx, ggml_silu(ctx, gate), up);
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
// Exact numerical parity with llama.cpp build_moe_ffn() + Qwen2-MoE / Qwen3.5-MoE shared expert branch.
struct ggml_tensor * build_moe_ffn(struct ggml_context * ctx,
                                   struct ggml_cgraph *  graph,
                                   const ModelConfig &   cfg,
                                   const LayerWeights &  w,
                                   struct ggml_tensor *  ffn_in,
                                   int                   n_tokens,
                                   bool                  use_swiglu) {
    MoERouteTensors route = build_moe_router(ctx, graph, cfg, w, ffn_in, n_tokens);
    ExpertBankView banks;
    banks.gate_up = w.ffn_gate_up_exps;
    banks.gate    = w.ffn_gate_exps;
    banks.up      = w.ffn_up_exps;
    banks.down    = w.ffn_down_exps;

    struct ggml_tensor * moe_out = build_routed_experts_core(
        ctx, graph, cfg.d_model,
        banks,
        ffn_in, route.selected_experts, route.weights,
        cfg.n_experts_used, n_tokens, use_swiglu);

    struct ggml_tensor * sh_out = build_shared_expert(ctx, graph, w, ffn_in, use_swiglu);
    return sh_out ? ggml_add(ctx, moe_out, sh_out) : moe_out;
}

// Unified Post-Attention/Post-SSM RMSNorm + (Dense or Sparse MoE) FFN + Residual 2
struct ggml_tensor * build_ffn_residual(struct ggml_context * ctx,
                                        struct ggml_cgraph *  graph,
                                        const ModelConfig &   cfg,
                                        const LayerWeights &  w,
                                        struct ggml_tensor *  H_mid,
                                        int                   n_tokens,
                                        bool                  use_swiglu) {
    struct ggml_tensor * ffn_in  = rms_norm_weighted(ctx, H_mid, w.ffn_norm, cfg.rms_norm_eps);
    struct ggml_tensor * ffn_out = (w.ffn_kind == FFNKind::SPARSE_MOE)
                                       ? build_moe_ffn(ctx, graph, cfg, w, ffn_in, n_tokens, use_swiglu)
                                       : build_dense_ffn(ctx, graph, w, ffn_in, use_swiglu);
    return ggml_add(ctx, H_mid, ffn_out);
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
    const int n_total = n_past + n_tokens;

    // 1. Pre-Attention RMSNorm
    struct ggml_tensor * cur = rms_norm_weighted(ctx, H_in, w.attn_norm, cfg.rms_norm_eps);

    // 2. Q (plus optional fused output gate), K, V projections
    struct ggml_tensor * Q_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wq), cur);
    struct ggml_tensor * K_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wk), cur);
    struct ggml_tensor * V_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wv), cur);
    ggml_build_forward_expand(graph, Q_mm);
    ggml_build_forward_expand(graph, K_mm);
    ggml_build_forward_expand(graph, V_mm);

    if (w.bq) Q_mm = ggml_add(ctx, Q_mm, const_cast<struct ggml_tensor *>(w.bq));
    if (w.bk) K_mm = ggml_add(ctx, K_mm, const_cast<struct ggml_tensor *>(w.bk));
    if (w.bv) V_mm = ggml_add(ctx, V_mm, const_cast<struct ggml_tensor *>(w.bv));

    struct ggml_tensor * Q    = nullptr;
    struct ggml_tensor * gate = nullptr;

    if (w.kind == LayerKind::GATED_ATTENTION) {
        struct ggml_tensor * Q_3d = ggml_reshape_3d(ctx, Q_mm, 2 * cfg.d_head_k, cfg.n_heads, n_tokens);
        Q = ggml_cont(ctx, ggml_view_3d(ctx, Q_3d, cfg.d_head_k, cfg.n_heads, n_tokens,
                                        Q_3d->nb[1], Q_3d->nb[2], 0));
        struct ggml_tensor * G_3d = ggml_cont(ctx, ggml_view_3d(ctx, Q_3d, cfg.d_head_k, cfg.n_heads, n_tokens,
                                        Q_3d->nb[1], Q_3d->nb[2], static_cast<size_t>(cfg.d_head_k) * sizeof(float)));
        gate = ggml_reshape_2d(ctx, G_3d, static_cast<int64_t>(cfg.d_head_k) * cfg.n_heads, n_tokens);
    } else {
        Q = ggml_reshape_3d(ctx, Q_mm, cfg.d_head_k, cfg.n_heads, n_tokens);
    }

    struct ggml_tensor * K = ggml_reshape_3d(ctx, K_mm, cfg.d_head_k, cfg.n_kv_heads, n_tokens);
    struct ggml_tensor * V = V_mm;

    // 3. Optional per-head QK-Norm
    if (w.attn_q_norm) {
        Q = rms_norm_weighted(ctx, Q, w.attn_q_norm, cfg.rms_norm_eps);
    }
    if (w.attn_k_norm) {
        K = rms_norm_weighted(ctx, K, w.attn_k_norm, cfg.rms_norm_eps);
    }

    // 4. Rotary Position Embedding on Q and K (partial rope_dim supported natively)
    struct ggml_tensor * rf = const_cast<struct ggml_tensor *>(rope_freqs);
    Q = ggml_rope_ext(ctx, Q, pos_ids, rf, cfg.rope_dim, cfg.rope_mode, 0,
                      cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    K = ggml_rope_ext(ctx, K, pos_ids, rf, cfg.rope_dim, cfg.rope_mode, 0,
                      cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // 5. Append K and V into persistent KV Cache
    struct ggml_tensor * K_flat = ggml_reshape_2d(
        ctx, K, static_cast<int64_t>(cfg.d_head_k) * cfg.n_kv_heads, n_tokens);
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
    const float          scale  = 1.0f / std::sqrt(static_cast<float>(cfg.d_head_k));
    struct ggml_tensor * KQV_merged = nullptr;

    if (opts.use_flash_attn) {
        struct ggml_tensor * K_all = ggml_permute(
            ctx, kv.read_view_k(ctx, layer_idx, n_kv_read), 0, 2, 1, 3);
        struct ggml_tensor * V_all = ggml_permute(
            ctx, kv.read_view_v(ctx, layer_idx, n_kv_read), 0, 2, 1, 3);
        struct ggml_tensor * KQV = ggml_flash_attn_ext(
            ctx, Q_perm, K_all, V_all, kq_mask, scale, 0.0f, 0.0f);
        KQV_merged = ggml_reshape_2d(
            ctx, KQV, static_cast<int64_t>(cfg.d_head_v) * cfg.n_heads, n_tokens);
    } else {
        struct ggml_tensor * K_raw = kv.read_view_k(ctx, layer_idx, n_total);
        if (ggml_is_quantized(K_raw->type)) {
            K_raw = ggml_cast(ctx, K_raw, GGML_TYPE_F32);
        }
        struct ggml_tensor * K_all   = ggml_permute(ctx, K_raw, 0, 2, 1, 3);
        struct ggml_tensor * KQ      = ggml_mul_mat(ctx, K_all, Q_perm);
        struct ggml_tensor * KQ_soft = ggml_soft_max_ext(ctx, KQ, kq_mask, scale, 0.0f);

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
            static_cast<int64_t>(cfg.d_head_v) * cfg.n_heads,
            n_tokens);
    }

    // 7. Optional Attention Output Gate (sigmoid(gate) * attn_out before Wo)
    if (gate) {
        KQV_merged = ggml_mul(ctx, KQV_merged, ggml_sigmoid(ctx, gate));
    }

    // 8. Output projection + Residual 1
    struct ggml_tensor * attn_out = linear_proj(ctx, KQV_merged, w.wo, w.bo);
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
                                           int                        n_past) {
    FusedGraphOptions def_opts;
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
    size_t nodes_per_layer   = 96;
    size_t tensors_per_layer = 112;
    if (cfg.is_moe()) {
        const size_t k = static_cast<size_t>(std::max<int32_t>(1, cfg.n_experts_used));
        nodes_per_layer   = 112 + 3 * k;
        tensors_per_layer = 144 + 4 * k;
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
                               int                        n_past) {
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
                                      io.H_in, io.pos_ids, io.kq_mask, layer_idx, n_tokens, n_past);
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

        struct ggml_tensor * kq_mask = nullptr;
        if (n_tokens > 1 || need_padded_mask || !opts.use_flash_attn) {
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

    struct ggml_tensor * ffn_in = rms_norm_weighted(ctx, H_mid, w.ffn_norm, cfg.rms_norm_eps);
    MoERouteTensors route       = build_moe_router(ctx, io.graph, cfg, w, ffn_in, n_tokens);

    struct ggml_tensor * sh_out = build_shared_expert(ctx, io.graph, w, ffn_in, opts.use_swiglu);
    struct ggml_tensor * H_base = sh_out ? ggml_add(ctx, H_mid, sh_out) : H_mid;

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
        ctx, io.graph, cfg.d_model,
        banks,
        ffn_in, io.expert_ids, weights,
        k_len, n_tokens, use_swiglu);

    if (ext && ext->H_base && ext->H_out_dst) {
        struct ggml_tensor * h_out = ggml_add(ctx, ext->H_base, moe_out);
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

    bool has_attn = false;
    for (size_t l = 0; l < n_fused; ++l) {
        if (layers[l]->kind != LayerKind::GATED_DELTANET_SSM) {
            has_attn = true;
            break;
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

        // Mask is needed for prefill (n_tokens > 1) or when padding KV slots beyond n_total
        if (n_tokens > 1 || need_padded_mask) {
            const enum ggml_type mask_type = opts.use_flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
            io.kq_mask = ggml_new_tensor_2d(ctx, mask_type, n_kv_read, n_tokens);
            ggml_set_name(io.kq_mask, "kq_mask");
            ggml_set_input(io.kq_mask);
        }
    }

    const GraphBudget budget = estimate_graph_budget(cfg, n_fused);
    io.graph = ggml_new_graph_custom(ctx, budget.graph_nodes, /*grads=*/false);

    struct ggml_tensor * rf    = const_cast<struct ggml_tensor *>(rope_freqs);
    const float          scale = 1.0f / std::sqrt(static_cast<float>(cfg.d_head_k));
    struct ggml_tensor * H_cur = io.H_in;

    for (size_t l = 0; l < n_fused; ++l) {
        const LayerWeights & w         = *layers[l];
        const int            layer_idx = static_cast<int>(l);
        struct ggml_tensor * H_mid     = nullptr;

        if (w.kind == LayerKind::GATED_DELTANET_SSM) {
            H_mid = build_gated_deltanet_block(
                ctx, io.graph, cfg, w, recurrent_cache, H_cur, layer_idx, n_tokens);
        } else {
            // 1. Pre-Attention RMSNorm
            struct ggml_tensor * cur = rms_norm_weighted(ctx, H_cur, w.attn_norm, cfg.rms_norm_eps);

            // 2. Q (plus optional fused output gate), K, V linear projections
            // Expand raw MUL_MAT nodes consecutively so `cur` stays hot in L1/L2 and fuses on CPU
            struct ggml_tensor * Q_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wq), cur);
            struct ggml_tensor * K_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wk), cur);
            struct ggml_tensor * V_mm = ggml_mul_mat(ctx, const_cast<struct ggml_tensor *>(w.wv), cur);
            ggml_build_forward_expand(io.graph, Q_mm);
            ggml_build_forward_expand(io.graph, K_mm);
            ggml_build_forward_expand(io.graph, V_mm);

            if (w.bq) Q_mm = ggml_add(ctx, Q_mm, const_cast<struct ggml_tensor *>(w.bq));
            if (w.bk) K_mm = ggml_add(ctx, K_mm, const_cast<struct ggml_tensor *>(w.bk));
            if (w.bv) V_mm = ggml_add(ctx, V_mm, const_cast<struct ggml_tensor *>(w.bv));

            struct ggml_tensor * Q    = nullptr;
            struct ggml_tensor * gate = nullptr;

            if (w.kind == LayerKind::GATED_ATTENTION) {
                struct ggml_tensor * Q_3d = ggml_reshape_3d(ctx, Q_mm, 2 * cfg.d_head_k, cfg.n_heads, n_tokens);
                Q = ggml_cont(ctx, ggml_view_3d(ctx, Q_3d, cfg.d_head_k, cfg.n_heads, n_tokens,
                                                Q_3d->nb[1], Q_3d->nb[2], 0));
                struct ggml_tensor * G_3d = ggml_cont(
                    ctx, ggml_view_3d(ctx, Q_3d, cfg.d_head_k, cfg.n_heads, n_tokens,
                                      Q_3d->nb[1], Q_3d->nb[2],
                                      static_cast<size_t>(cfg.d_head_k) * sizeof(float)));
                gate = ggml_reshape_2d(ctx, G_3d, static_cast<int64_t>(cfg.d_head_k) * cfg.n_heads, n_tokens);
            } else {
                Q = ggml_reshape_3d(ctx, Q_mm, cfg.d_head_k, cfg.n_heads, n_tokens);
            }

            struct ggml_tensor * K = ggml_reshape_3d(ctx, K_mm, cfg.d_head_k, cfg.n_kv_heads, n_tokens);
            struct ggml_tensor * V = V_mm;

            // 3. Optional per-head QK-Norm
            if (w.attn_q_norm) {
                Q = rms_norm_weighted(ctx, Q, w.attn_q_norm, cfg.rms_norm_eps);
            }
            if (w.attn_k_norm) {
                K = rms_norm_weighted(ctx, K, w.attn_k_norm, cfg.rms_norm_eps);
            }

            // 4. Rotary Position Embedding on Q and K
            Q = ggml_rope_ext(ctx, Q, io.pos_ids, rf, cfg.rope_dim, cfg.rope_mode, 0,
                              cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            K = ggml_rope_ext(ctx, K, io.pos_ids, rf, cfg.rope_dim, cfg.rope_mode, 0,
                              cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // 5. Append K and V into persistent KV Cache (expanded strictly before attention reads)
            struct ggml_tensor * K_flat = ggml_reshape_2d(
                ctx, K, static_cast<int64_t>(cfg.d_head_k) * cfg.n_kv_heads, n_tokens);
            if (opts.use_set_rows && io.kv_row_idx) {
                ggml_build_forward_expand(
                    io.graph, ggml_set_rows(ctx, kv.raw_k(layer_idx), K_flat, io.kv_row_idx));
                ggml_build_forward_expand(
                    io.graph, ggml_set_rows(ctx, kv.raw_v(layer_idx), V, io.kv_row_idx));
            } else {
                ggml_build_forward_expand(
                    io.graph, ggml_cpy(ctx, K_flat, kv.write_view_k(ctx, layer_idx, n_past, n_tokens)));
                ggml_build_forward_expand(
                    io.graph, ggml_cpy(ctx, V, kv.write_view_v(ctx, layer_idx, n_past, n_tokens)));
            }

            // 6. Scaled Dot-Product Causal Attention
            struct ggml_tensor * Q_perm = ggml_permute(ctx, Q, 0, 2, 1, 3); // [d_head_k, n_tokens, n_heads]

            struct ggml_tensor * KQV_merged = nullptr;
            if (opts.use_flash_attn) {
                struct ggml_tensor * K_all = ggml_permute(
                    ctx, kv.read_view_k(ctx, layer_idx, n_kv_read), 0, 2, 1, 3); // [d_head_k, n_kv_read, n_kv_heads]
                struct ggml_tensor * V_all = ggml_permute(
                    ctx, kv.read_view_v(ctx, layer_idx, n_kv_read), 0, 2, 1, 3); // [d_head_v, n_kv_read, n_kv_heads]
                struct ggml_tensor * KQV = ggml_flash_attn_ext(
                    ctx, Q_perm, K_all, V_all, io.kq_mask, scale, 0.0f, 0.0f); // [d_head_v, n_heads, n_tokens]
                KQV_merged = ggml_reshape_2d(
                    ctx, KQV, static_cast<int64_t>(cfg.d_head_v) * cfg.n_heads, n_tokens);
            } else {
                struct ggml_tensor * K_raw = kv.read_view_k(ctx, layer_idx, n_total);
                if (ggml_is_quantized(K_raw->type)) {
                    K_raw = ggml_cast(ctx, K_raw, GGML_TYPE_F32);
                }
                struct ggml_tensor * K_all = ggml_permute(ctx, K_raw, 0, 2, 1, 3); // [d_head_k, n_total, n_kv_heads]
                struct ggml_tensor * KQ      = ggml_mul_mat(ctx, K_all, Q_perm);
                struct ggml_tensor * KQ_soft = ggml_soft_max_ext(ctx, KQ, io.kq_mask, scale, 0.0f);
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
                    static_cast<int64_t>(cfg.d_head_v) * cfg.n_heads,
                    n_tokens);
            }

            // 7. Optional Attention Output Gate (sigmoid(gate) * attn_out before Wo)
            if (gate) {
                KQV_merged = ggml_mul(ctx, KQV_merged, ggml_sigmoid(ctx, gate));
            }

            // 8. Output projection + Residual 1
            struct ggml_tensor * attn_out = linear_proj(ctx, KQV_merged, w.wo, w.bo);
            H_mid = ggml_add(ctx, H_cur, attn_out);
        }

        // 9-10. Post-Attention / Post-SSM RMSNorm + (Dense or Sparse MoE) FFN + Residual 2
        // Expand per layer to keep topological ordering strict across state writes
        H_cur = build_ffn_residual(ctx, io.graph, cfg, w, H_mid, n_tokens, opts.use_swiglu);
        ggml_build_forward_expand(io.graph, H_cur);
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
