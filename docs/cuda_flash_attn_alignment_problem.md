# GGML CUDA FlashAttention: The 256-Stride Alignment Problem

This document provides a technical deep-dive into the FlashAttention implementation in GGML's CUDA backend (`ggml-cuda`), detailing the root cause of the `n_kv % 256 != 0` performance drop, the hardware and software mechanisms involved, and how it impacts system execution.

---

## 1. Architectural Background

### 1.1 Grouped-Query Attention (GQA)
In modern Large Language Models (such as LLaMA-3, Qwen-2/3, Mistral), Grouped-Query Attention is used to reduce the memory footprint of the Key-Value (KV) cache.
- The model has $H_Q$ Query heads and $H_{KV}$ Key/Value heads.
- The GQA ratio is defined as:
  $$\text{gqa\_ratio} = \frac{H_Q}{H_{KV}}$$
  *(For example, in Qwen3-8B/4B: $H_Q = 32$, $H_{KV} = 8$, yielding $\text{gqa\_ratio} = 4$.)*
- During attention computation, each Key/Value head is reused across $\text{gqa\_ratio}$ distinct Query heads.

### 1.2 The Bottleneck in Autoregressive Token Generation (Decode)
- When generating tokens one by one (`n_tokens = 1`), the computational intensity (FLOPs per byte of memory loaded) is extremely low.
- The GPU does **not** spend most of its time doing math; it spends virtually all of its time waiting for the KV cache to be loaded from VRAM over the memory bus into SRAM / registers.
- Therefore, token generation speed ($\text{tok/s}$) is directly proportional to **how many times the KV cache must be fetched from VRAM per token**.

---

## 2. The Problem in the GGML CUDA Implementation

GGML provides the tensor operation `ggml_flash_attn_ext` (`KQV = flash_attn(Q, K, V, mask)`), implemented for NVIDIA GPUs in `vendor/ggml/src/ggml-cuda/fattn.cu`.

### 2.1 The Hardcoded Stride Requirement
In `vendor/ggml/src/ggml-cuda/fattn-common.cuh` (line 9):
```cpp
#define FATTN_KQ_STRIDE 256
```

In `vendor/ggml/src/ggml-cuda/fattn.cu` (lines 225–227 and 609–611):
```cpp
// Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
// are put into the template specialization without GQA optimizations.
bool use_gqa_opt = mask && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
```
and:
```cpp
bool gqa_opt_applies = gqa_ratio >= 2 && mask && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
```

To enable the optimized path (`use_gqa_opt = true` / `gqa_opt_applies = true`), all four conditions must be met simultaneously:
1. `mask != nullptr`: An attention mask tensor is provided.
2. `max_bias == 0.0f`: ALiBi position bias is not in use (standard RoPE models have 0.0f bias).
3. `gqa_ratio >= 2`: GQA is active.
4. **`n_kv % FATTN_KQ_STRIDE == 0`**: The total number of KV positions passed to the kernel must be an exact integer multiple of **256**.

If any condition fails (for example, if `n_kv = 10001` or `n_kv = 513`), `use_gqa_opt` evaluates to **`false`**.

---

## 3. How This Affects the Program at Runtime

When `use_gqa_opt` evaluates to `false`, the CUDA kernel dispatcher fundamentally changes how the GPU executes the attention operation:

### 3.1 Kernel Dispatch: `ncols1 = 4` vs `ncols1 = 1`
In `vendor/ggml/src/ggml-cuda/fattn.cu` (lines 280–306):
```cpp
if (use_gqa_opt && gqa_ratio > 2) {
    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
    return;
}
...
if constexpr (DKQ <= 256) {
    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
}
```

The template parameter `ncols1` defines how many Query heads are batched together inside a single CUDA threadblock:

#### Path A: Optimized GQA Path (`ncols1 = gqa_ratio`, e.g. 4)
- A single CUDA threadblock is assigned to compute attention for all 4 Query heads belonging to the same KV head group simultaneously.
- The threadblock loads each tile of the Key/Value cache from VRAM into shared memory **once**.
- Using Tensor Core MMA instructions (`mma.sync`), the 4 Query heads are multiplied against that same loaded KV tile concurrently in registers.
- **VRAM Data Transfer:** $1 \times \text{Size of KV Cache}$.

#### Path B: Fallback Path (`ncols1 = 1`)
- When `use_gqa_opt == false`, the kernel cannot run the packed GQA MMA path.
- The GPU launches separate, independent threadblocks for every individual Query head.
- Each threadblock must load the Key and Value cache for its head from VRAM independently.
- For a 4:1 GQA model, the exact same KV data is transferred across the memory bus **4 separate times** per token.
- **VRAM Data Transfer:** $4 \times \text{Size of KV Cache}$.

```
Optimized (ncols1 = 4):
VRAM [KV Cache]  ───────>  Shared Memory (1 fetch)
                                │
                     ┌──────────┼──────────┬──────────┐
                     ▼          ▼          ▼          ▼
                  Q Head 0   Q Head 1   Q Head 2   Q Head 3   (Simultaneous)

Fallback (ncols1 = 1):
VRAM [KV Cache]  ───────>  Fetch 1 (Q Head 0)
VRAM [KV Cache]  ───────>  Fetch 2 (Q Head 1)  (4x Memory Bus Traffic!)
VRAM [KV Cache]  ───────>  Fetch 3 (Q Head 2)
VRAM [KV Cache]  ───────>  Fetch 4 (Q Head 3)
```

---

### 3.2 Impact on Prompt Processing (Prefill): `scan_mask`
During prefill (`n_tokens > 1`), FlashAttention in GGML can skip computation for tokens that are completely masked out (the upper triangle in causal attention).

In `vendor/ggml/src/ggml-cuda/fattn-common.cuh` (line 1173):
```cpp
const bool scan_mask = !use_sparse && mask && n_kv_cols % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1 || kv_rows);
```
- When `n_kv_cols % 256 == 0`, the prefill kernel launches a coarse-grained mask evaluation pass (`scan_mask`).
- It tests `256 × 256` token blocks in the causal mask.
- If an entire `256 × 256` block contains only `-INFINITY` (future tokens), the kernel skips reading Key/Value matrices and skips Tensor Core MMA operations for that block entirely.
- **When `n_kv_cols % 256 != 0`**, `scan_mask` is completely disabled, forcing the GPU to execute memory loads and matrix multiplications for every block regardless of whether it will be masked out.

---

### 3.3 Silent Performance Degradation
- **No error is raised**: GGML returns `GGML_STATUS_SUCCESS`.
- **Outputs are numerically identical**: The fallback kernel produces mathematically equivalent results to the fast kernel.
- **No warnings are logged**: The transition from `ncols1 = 4` to `ncols1 = 1` occurs silently in compiled CUDA code.
- **Observed system impact**:
  - Decode speed on a model with 4:1 GQA drops by **~45% to 50%**.
  - Prefill speed on long contexts drops by **~30% to 40%**.
  - Power consumption and memory bus saturation spike significantly.

---

## 4. Hardware Constraints That Led to This Design

Understanding why the upstream developers wrote this check helps when designing any modifications:

1. **Warp-Synchronous Tensor Core Tiles (`mma.sync`)**:
   CUDA Tensor Core operations require all 32 threads in a warp to participate cooperatively. The dimensions of the tile processed by the threadblock are hardcoded constants (`FATTN_KQ_STRIDE = 256`).
2. **Vectorized 128-bit Loads (`uint4` / `half8`)**:
   The inner loop of the MMA kernel uses 16-byte vectorized loads to saturate the GPU's memory pipelines. It does not contain boundary checking (`if (idx < n_kv)`) inside the unrolled loop, as thread-level branching within an MMA tile causes warp divergence and reduces register availability.
3. **Upstream Invariants**:
   GGML backends operate strictly as pure compute engines. The backend kernel executes whatever tensor dimensions the higher-level graph builder passes to it; it does not allocate memory or reshape caller tensors internally.

---

## 5. Summary of the Problem State

| Property | `n_kv % 256 == 0` & `mask != nullptr` | `n_kv % 256 != 0` (or `mask == nullptr`) |
| :--- | :--- | :--- |
| **`use_gqa_opt` / `gqa_opt_applies`** | `true` | `false` |
| **MMA Kernel Configuration** | `ncols1 = gqa_ratio` (e.g. 4) | `ncols1 = 1` (unbatched fallback) |
| **KV Cache VRAM Reads** | Loaded **1 time** per KV group | Loaded **$gqa\_ratio$ times** (e.g. 4 times) |
| **Prefill Mask Optimization** | Active (`scan_mask` skips masked blocks) | Inactive (all blocks computed) |
| **Execution Speed** | Peak hardware performance | ~50% throughput reduction |
| **Status / Logging** | Silent | Silent (no indication of fallback) |
