#pragma once

#include <stdbool.h>

struct ggml_compute_params;
struct ggml_tensor;

#ifdef __cplusplus
extern "C" {
#endif

// Trimmed IQK AVX2 on-the-fly tiled CPU GEMM for prompt prefill (zero persistent RAM overhead).
// Covers Q4_K, Q5_K, Q6_K, Q4_0, Q8_0 weights with F32 activations when ne11 >= 8.
// Returns true if the full MUL_MAT op was computed; false to fall through to GGML tiled / llamafile / vec_dot.
bool opengp_iqk_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
