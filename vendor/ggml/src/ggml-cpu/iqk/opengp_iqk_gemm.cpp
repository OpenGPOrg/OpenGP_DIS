// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
//
// OpenGP Trimmed IQK AVX2 Tiled CPU Prefill GEMM
//
// Adapted from ik_llama.cpp (iqk_gemm_kquants.cpp, iqk_gemm_legacy_quants.cpp,
// iqk_quantize.cpp, iqk_mul_mat.cpp) by Iwan Kawrakow.
//
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
// Design invariants for OpenGP:
//   - Zero persistent RAM overhead: weights remain untouched in zero-copy mmap.
//     Only a 32-row tile (~92-350 KB) is unpacked on the fly into a thread_local
//     scratch buffer per thread, staying resident in L2/L3 cache.
//   - Activations (src1, F32) are quantized to Q8_2_X4 cooperatively into GGML's
//     existing params->wdata scratch buffer when it fits (always true for Q4_K,
//     Q5_K, Q6_K), or into a small thread_local fallback buffer otherwise.
//   - No modifications to GGML public headers or ggml_type enums.
//

#include "opengp_iqk_gemm.h"

#include "ggml.h"
#include "ggml-cpu-impl.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// ============================================================================
// Private IQK block layouts (never exposed in ggml.h / ggml-common.h)
// ============================================================================

#define IQK_QK8_2 32

struct block_q8_1_r8 {
    ggml_half d[16];     // d[0..7]: 8 row scales; d[8..15]: 8 negated row mins
    uint8_t   qs[256];   // 8 rows x 32 uint8 quants, interleaved 4 bytes per row
};
static_assert(sizeof(block_q8_1_r8) == 16 * sizeof(ggml_half) + 256, "wrong block_q8_1_r8 size");

struct block_q8_0_r8 {
    ggml_half d[8];      // 8 row scales
    int8_t    qs[256];   // 8 rows x 32 int8 quants, interleaved 4 bytes per row
};
static_assert(sizeof(block_q8_0_r8) == 8 * sizeof(ggml_half) + 256, "wrong block_q8_0_r8 size");

struct block_q8_2 {
    uint16_t d;          // BF16 scale bits
    uint16_t s;          // int16 sum of quants
    int8_t   qs[IQK_QK8_2];
};
static_assert(sizeof(block_q8_2) == 2 * sizeof(uint16_t) + IQK_QK8_2, "wrong block_q8_2 size");

struct block_q8_2_x4 {
    uint16_t d[8];       // d[0..3]: 4 BF16 scales; d[4..7]: 4 int16 quant sums
    int8_t   qs[4 * IQK_QK8_2];
};
static_assert(sizeof(block_q8_2_x4) == 4 * sizeof(block_q8_2), "wrong block_q8_2_x4 size");

// ============================================================================
// SIMD helpers
// ============================================================================

#define IQK_MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)
#define IQK_MM256_SET1_M128I(x)   _mm256_broadcastsi128_si256(x)

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define IQK_HAVE_VNNI256 1
static inline __m256i iqk_dpbusd_epi32(__m256i src, __m256i a, __m256i b) {
    return _mm256_dpbusd_epi32(src, a, b);
}
#elif defined(__AVXVNNI__)
#define IQK_HAVE_VNNI256 1
static inline __m256i iqk_dpbusd_epi32(__m256i src, __m256i a, __m256i b) {
    return _mm256_dpbusd_avx_epi32(src, a, b);
}
#endif

static inline int iqk_hsum_i32_8(const __m256i a) {
    const __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extractf128_si256(a, 1));
    const __m128i hi64   = _mm_unpackhi_epi64(sum128, sum128);
    const __m128i sum64  = _mm_add_epi32(hi64, sum128);
    const __m128i hi32   = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

static inline float iqk_hmax_float_4(__m128 x) {
    x = _mm_max_ps(x, _mm_movehl_ps(x, x));
    x = _mm_max_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

static inline float iqk_hsum_float_4(__m128 x) {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

static inline float iqk_hsum_float_8(__m256 x) {
    return iqk_hsum_float_4(_mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)));
}

static inline void iqk_make_q4_scales(const uint8_t * scales8, uint32_t * aux32) {
    uint16_t scales[6];
    std::memcpy(scales, scales8, sizeof(scales));
    const uint32_t a0 = (uint32_t)scales[0] | ((uint32_t)scales[1] << 16);
    const uint32_t a1 = (uint32_t)scales[2] | ((uint32_t)scales[3] << 16);
    const uint32_t a2 = (uint32_t)scales[4] | ((uint32_t)scales[5] << 16);
    aux32[3] = ((a2 >> 4) & 0x0f0f0f0fu) | ((a1 >> 2) & 0x30303030u);
    aux32[1] = ((a2 >> 0) & 0x0f0f0f0fu) | ((a0 >> 2) & 0x30303030u);
    aux32[2] = a1 & 0x3f3f3f3fu;
    aux32[0] = a0 & 0x3f3f3f3fu;
}

// ============================================================================
// Activation quantization: F32 -> block_q8_2_x4 (BF16 scales + int16 sums)
// ============================================================================

static void iqk_quantize_row_q8_2_x4(const float * x, void * vy, int64_t k) {
    GGML_ASSERT(k % (4 * IQK_QK8_2) == 0);
    const int nb = (int)(k / IQK_QK8_2);
    block_q8_2_x4 * y4 = (block_q8_2_x4 *)vy;

    const __m256  sign_bit = _mm256_set1_ps(-0.0f);
    const __m256i perm     = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (int i = 0; i < nb; ++i) {
        const int i4 = i >> 2;
        const int ir = i & 3;

        __m256 v0 = _mm256_loadu_ps(x + 0);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += 32;

        __m256 max_abs = _mm256_andnot_ps(sign_bit, v0);
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v1));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v2));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v3));

        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(max_abs, 1), _mm256_castps256_ps128(max_abs));
        const float max_scalar = iqk_hmax_float_4(max4);

        float d = max_scalar / 127.0f;
        const ggml_bf16_t t = GGML_FP32_TO_BF16(d);
        d = GGML_BF16_TO_FP32(t);
        y4[i4].d[ir] = t.bits;

        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        const __m256 mul = _mm256_set1_ps(id);

        v0 = _mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_ROUND_NEAREST);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_ROUND_NEAREST);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_ROUND_NEAREST);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_ROUND_NEAREST);

        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);

        const int isum = iqk_hsum_i32_8(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
        ((int16_t *)y4[i4].d)[ir + 4] = (int16_t)isum;

        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        i0 = _mm256_permutevar8x32_epi32(i0, perm);

        _mm256_storeu_si256((__m256i *)y4[i4].qs + ir, i0);
    }
}

// ============================================================================
// On-the-fly weight tile converters (32 rows max -> L2-resident r8 tiles)
// ============================================================================

static void iqk_convert_q4_k_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n % QK_K == 0);
    GGML_ASSERT(nrc_x % 8 == 0);

    const int nb = n / QK_K;
    const block_q4_K * x8[8];
    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    ggml_half dh[16];
    uint16_t  all_ls[128];
    uint32_t  utmp[4];
    const uint8_t * u8 = (const uint8_t *)utmp;
    uint32_t  block[8];

    const __m256i m4    = _mm256_set1_epi8(0x0f);
    const __m256  neg1  = _mm256_set1_ps(-1.0f);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) {
            x8[k] = (const block_q4_K *)((const char *)vx + (size_t)(ix + k) * bx);
        }
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                dh[k + 0] = x8[k][i].data.data.d;
                dh[k + 8] = x8[k][i].data.data.dmin;
                iqk_make_q4_scales(x8[k][i].scales, utmp);
                const uint8_t * qs = x8[k][i].qs;
                for (int ib64 = 0; ib64 < 4; ++ib64) {
                    all_ls[8 * (2 * ib64 + 0) + k     ] = u8[2 * ib64 + 0];
                    all_ls[8 * (2 * ib64 + 1) + k     ] = u8[2 * ib64 + 1];
                    all_ls[8 * (2 * ib64 + 0) + k + 64] = u8[2 * ib64 + 8];
                    all_ls[8 * (2 * ib64 + 1) + k + 64] = u8[2 * ib64 + 9];

                    const __m256i bits    = _mm256_loadu_si256((const __m256i *)qs + ib64);
                    const __m256i values1 = _mm256_and_si256(bits, m4);
                    const __m256i values2 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);

                    _mm256_storeu_si256((__m256i *)block, values1);
                    uint32_t * q8 = (uint32_t *)y[2 * ib64 + 0].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8 * l + k +  0] = block[l + 0];
                        q8[8 * l + k + 32] = block[l + 4];
                    }

                    _mm256_storeu_si256((__m256i *)block, values2);
                    q8 = (uint32_t *)y[2 * ib64 + 1].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8 * l + k +  0] = block[l + 0];
                        q8[8 * l + k + 32] = block[l + 4];
                    }
                }
            }
            const __m256 vd = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dh + 0));
            const __m256 vm = _mm256_mul_ps(neg1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dh + 1)));
            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                __m128i iscales16 = _mm_loadu_si128((const __m128i *)all_ls + ib32);
                __m256i iscales32 = _mm256_cvtepi16_epi32(iscales16);
                __m256  scales    = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(iscales32));
                _mm_storeu_si128((__m128i *)y[ib32].d + 0, _mm256_cvtps_ph(scales, _MM_FROUND_TO_NEAREST_INT));

                iscales16 = _mm_loadu_si128((const __m128i *)all_ls + ib32 + 8);
                iscales32 = _mm256_cvtepi16_epi32(iscales16);
                scales    = _mm256_mul_ps(vm, _mm256_cvtepi32_ps(iscales32));
                _mm_storeu_si128((__m128i *)y[ib32].d + 1, _mm256_cvtps_ph(scales, _MM_FROUND_TO_NEAREST_INT));
            }
            y += QK_K / 32;
        }
    }
}

static void iqk_convert_q5_k_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n % QK_K == 0);
    GGML_ASSERT(nrc_x % 8 == 0);

    const int nb = n / QK_K;
    const block_q5_K * x8[8];
    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    ggml_half dh[16];
    uint16_t  all_ls[128];
    uint32_t  utmp[4];
    const uint8_t * u8 = (const uint8_t *)utmp;
    uint32_t  block[8];

    const __m256i m4   = _mm256_set1_epi8(0x0f);
    const __m256i m10  = _mm256_set1_epi8(0x10);
    const __m256  neg1 = _mm256_set1_ps(-1.0f);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) {
            x8[k] = (const block_q5_K *)((const char *)vx + (size_t)(ix + k) * bx);
        }
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                dh[k + 0] = x8[k][i].data.data.d;
                dh[k + 8] = x8[k][i].data.data.dmin;
                iqk_make_q4_scales(x8[k][i].scales, utmp);
                const uint8_t * qs = x8[k][i].qs;
                __m256i hbits = _mm256_loadu_si256((const __m256i *)x8[k][i].qh);
                for (int ib64 = 0; ib64 < 4; ++ib64) {
                    all_ls[8 * (2 * ib64 + 0) + k     ] = u8[2 * ib64 + 0];
                    all_ls[8 * (2 * ib64 + 1) + k     ] = u8[2 * ib64 + 1];
                    all_ls[8 * (2 * ib64 + 0) + k + 64] = u8[2 * ib64 + 8];
                    all_ls[8 * (2 * ib64 + 1) + k + 64] = u8[2 * ib64 + 9];

                    const __m256i bits = _mm256_loadu_si256((const __m256i *)qs + ib64);
                    __m256i values1 = _mm256_and_si256(bits, m4);
                    __m256i values2 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                    values1 = _mm256_or_si256(values1, _mm256_and_si256(m10, _mm256_slli_epi16(hbits, 4)));
                    values2 = _mm256_or_si256(values2, _mm256_and_si256(m10, _mm256_slli_epi16(hbits, 3)));
                    hbits   = _mm256_srli_epi16(hbits, 2);

                    _mm256_storeu_si256((__m256i *)block, values1);
                    uint32_t * q8 = (uint32_t *)y[2 * ib64 + 0].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8 * l + k +  0] = block[l + 0];
                        q8[8 * l + k + 32] = block[l + 4];
                    }

                    _mm256_storeu_si256((__m256i *)block, values2);
                    q8 = (uint32_t *)y[2 * ib64 + 1].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8 * l + k +  0] = block[l + 0];
                        q8[8 * l + k + 32] = block[l + 4];
                    }
                }
            }
            const __m256 vd = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dh + 0));
            const __m256 vm = _mm256_mul_ps(neg1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dh + 1)));
            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                __m128i iscales16 = _mm_loadu_si128((const __m128i *)all_ls + ib32);
                __m256i iscales32 = _mm256_cvtepi16_epi32(iscales16);
                __m256  scales    = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(iscales32));
                _mm_storeu_si128((__m128i *)y[ib32].d + 0, _mm256_cvtps_ph(scales, _MM_FROUND_TO_NEAREST_INT));

                iscales16 = _mm_loadu_si128((const __m128i *)all_ls + ib32 + 8);
                iscales32 = _mm256_cvtepi16_epi32(iscales16);
                scales    = _mm256_mul_ps(vm, _mm256_cvtepi32_ps(iscales32));
                _mm_storeu_si128((__m128i *)y[ib32].d + 1, _mm256_cvtps_ph(scales, _MM_FROUND_TO_NEAREST_INT));
            }
            y += QK_K / 32;
        }
    }
}

static void iqk_convert_q6_k_q8_0_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n % QK_K == 0);
    GGML_ASSERT(nrc_x % 8 == 0);

    const int nb = n / QK_K;
    const block_q6_K * x8[8];
    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    float    all_s[64];
    uint32_t block[8];
    __m256i  values[8];

    const __m256i ml   = _mm256_set1_epi8(0x0f);
    const __m256i mh   = _mm256_set1_epi8(0x30);
    const __m256i m32  = _mm256_set1_epi8(-32);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) {
            x8[k] = (const block_q6_K *)((const char *)vx + (size_t)(ix + k) * bx);
        }
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                const float d = GGML_FP16_TO_FP32(x8[k][i].d);
                const uint8_t * ql = x8[k][i].ql;
                const uint8_t * qh = x8[k][i].qh;
                for (int i128 = 0; i128 < 2; ++i128) {
                    const __m256i lbits1 = _mm256_loadu_si256((const __m256i *)ql + 2 * i128 + 0);
                    const __m256i lbits2 = _mm256_loadu_si256((const __m256i *)ql + 2 * i128 + 1);
                    const __m256i hbits  = _mm256_loadu_si256((const __m256i *)qh + i128);
                    values[4 * i128 + 0] = _mm256_or_si256(_mm256_and_si256(lbits1, ml), _mm256_and_si256(_mm256_slli_epi16(hbits, 4), mh));
                    values[4 * i128 + 1] = _mm256_or_si256(_mm256_and_si256(lbits2, ml), _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
                    values[4 * i128 + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits1, 4), ml), _mm256_and_si256(hbits, mh));
                    values[4 * i128 + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits2, 4), ml), _mm256_and_si256(_mm256_srli_epi16(hbits, 2), mh));
                }
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const __m256i q8  = _mm256_add_epi8(values[ib32], m32);
                    __m256i q16_l     = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q8));
                    __m256i q16_h     = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q8, 1));
                    q16_l = _mm256_mullo_epi16(q16_l, _mm256_set1_epi16(x8[k][i].scales[2 * ib32 + 0]));
                    q16_h = _mm256_mullo_epi16(q16_h, _mm256_set1_epi16(x8[k][i].scales[2 * ib32 + 1]));
                    const __m256i abs_l  = _mm256_sign_epi16(q16_l, q16_l);
                    const __m256i abs_h  = _mm256_sign_epi16(q16_h, q16_h);
                    const __m256i max16  = _mm256_max_epi16(abs_l, abs_h);
                    const __m256i max32  = _mm256_cvtepi16_epi32(_mm_max_epi16(_mm256_castsi256_si128(max16), _mm256_extracti128_si256(max16, 1)));
                    const __m128i imax4  = _mm_max_epi32(_mm256_castsi256_si128(max32), _mm256_extracti128_si256(max32, 1));
                    const float   max_v  = iqk_hmax_float_4(_mm_cvtepi32_ps(imax4)) / 127.0f;
                    all_s[8 * ib32 + k] = d * max_v;
                    if (max_v > 1e-9f) {
                        const __m256 scale = _mm256_set1_ps(1.0f / max_v);
                        __m256i i0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q16_l));
                        __m256i i1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q16_l, 1));
                        __m256i i2 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q16_h));
                        __m256i i3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q16_h, 1));
                        i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i0)), _MM_ROUND_NEAREST));
                        i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i1)), _MM_ROUND_NEAREST));
                        i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i2)), _MM_ROUND_NEAREST));
                        i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i3)), _MM_ROUND_NEAREST));
                        i0 = _mm256_packs_epi32(i0, i1);
                        i2 = _mm256_packs_epi32(i2, i3);
                        i0 = _mm256_packs_epi16(i0, i2);
                        i0 = _mm256_permutevar8x32_epi32(i0, perm);
                        _mm256_storeu_si256((__m256i *)block, i0);
                    } else {
                        _mm256_storeu_si256((__m256i *)block, _mm256_setzero_si256());
                    }
                    uint32_t * qs = (uint32_t *)y[ib32].qs;
                    for (int l = 0; l < 4; ++l) {
                        qs[8 * l + k +  0] = block[l + 0];
                        qs[8 * l + k + 32] = block[l + 4];
                    }
                }
            }
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                _mm_storeu_si128((__m128i *)y[ib32].d, _mm256_cvtps_ph(_mm256_loadu_ps(all_s + 8 * ib32), _MM_FROUND_TO_NEAREST_INT));
            }
            y += QK_K / 32;
        }
    }
}

static void iqk_convert_q4_0_q8_0_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n % QK4_0 == 0);
    GGML_ASSERT(nrc_x % 8 == 0);

    const int nb = n / QK4_0;
    const block_q4_0 * x8[8];
    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    uint32_t block[8];
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i m8 = _mm256_set1_epi8(-8);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) {
            x8[k] = (const block_q4_0 *)((const char *)vx + (size_t)(ix + k) * bx);
        }
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[i].d[k] = x8[k][i].d;
                const __m128i aux128 = _mm_loadu_si128((const __m128i *)x8[k][i].qs);
                const __m256i q = _mm256_add_epi8(
                        _mm256_and_si256(IQK_MM256_SET_M128I(_mm_srli_epi16(aux128, 4), aux128), m4),
                        m8);
                _mm256_storeu_si256((__m256i *)block, q);
                uint32_t * qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8 * l + k +  0] = block[l + 0];
                    qs[8 * l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

static void iqk_convert_q8_0_q8_0_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n % QK8_0 == 0);
    GGML_ASSERT(nrc_x % 8 == 0);

    const int nb = n / QK8_0;
    const block_q8_0 * x8[8];
    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    uint32_t block[8];

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) {
            x8[k] = (const block_q8_0 *)((const char *)vx + (size_t)(ix + k) * bx);
        }
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[i].d[k] = x8[k][i].d;
                _mm256_storeu_si256((__m256i *)block, _mm256_loadu_si256((const __m256i *)x8[k][i].qs));
                uint32_t * qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8 * l + k +  0] = block[l + 0];
                    qs[8 * l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

// ============================================================================
// AVX2 microkernels: 8 rows x nrc_y (1..8) columns
// ============================================================================

struct IQKDataInfo {
    float       * s;
    const char  * cy;
    size_t        bs;     // output stride in floats
    size_t        by;     // src1 (Q8_2_X4) stride in bytes
    int           cur_y;

    inline const char * src1_row(int iy) const {
        return cy + (size_t)(cur_y + iy) * by;
    }
    inline void store(int ix, int iy, __m256 result) const {
        _mm256_storeu_ps(s + (size_t)(cur_y + iy) * bs + ix, result);
    }
    inline void store(int ix, int iy, float result) const {
        s[(size_t)(cur_y + iy) * bs + ix] = result;
    }
};

using iqk_mul_mat_fn = void (*)(int n, const void * vx, size_t bx, const IQKDataInfo & info, int nrc_x);

template <int nrc_y>
static void mul_mat_q8_1_r8_q8_2_avx2(int n, const void * vx, size_t bx, const IQKDataInfo & info, int nrc_x) {
    GGML_ASSERT(nrc_x % 8 == 0);
    GGML_ASSERT(n % 128 == 0);

    const block_q8_2_x4 * y_rows[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        y_rows[iy] = (const block_q8_2_x4 *)info.src1_row(iy);
    }

    const int nb4 = n / 128;
    __m256  acc[nrc_y] = {};
    float   d8[4 * nrc_y];
    __m256i qx[4];

    const __m256i ones16 = _mm256_set1_epi16(1);

    auto dot = [&qx, &ones16](const int8_t * qy) {
        const __m128i y128 = _mm_loadu_si128((const __m128i *)qy);
        const __m256i y    = IQK_MM256_SET1_M128I(y128);
#if defined(IQK_HAVE_VNNI256)
        __m256i sumi = _mm256_setzero_si256();
        sumi = iqk_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
        sumi = iqk_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
        sumi = iqk_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
        sumi = iqk_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
        return sumi;
#else
        const __m256i sumi1 = _mm256_add_epi16(
                _mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
        const __m256i sumi2 = _mm256_add_epi16(
                _mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
        return _mm256_add_epi32(
                _mm256_madd_epi16(ones16, sumi1),
                _mm256_madd_epi16(ones16, sumi2));
#endif
    };

    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_1_r8 * iq8 = (const block_q8_1_r8 *)((const char *)vx + (size_t)ix * bx);
        for (int i4 = 0; i4 < nb4; ++i4) {
            {
                __m256 mx[4];
                for (int ib32 = 0; ib32 < 4; ++ib32) {
                    mx[ib32] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4 * i4 + ib32].d + 1));
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m128 scales = _mm_castsi128_ps(_mm_slli_epi32(
                            _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)y_rows[iy][i4].d)), 16));
                    _mm_storeu_ps(d8 + 4 * iy, scales);
                    __m128 bsums4 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(
                            _mm_loadl_epi64((const __m128i *)(y_rows[iy][i4].d + 4))));
                    bsums4 = _mm_mul_ps(bsums4, scales);
                    const __m256 bsums = _mm256_set_m128(bsums4, bsums4);
                    acc[iy] = _mm256_fmadd_ps(mx[0], _mm256_shuffle_ps(bsums, bsums, 0x00), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(mx[1], _mm256_shuffle_ps(bsums, bsums, 0x55), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(mx[2], _mm256_shuffle_ps(bsums, bsums, 0xaa), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(mx[3], _mm256_shuffle_ps(bsums, bsums, 0xff), acc[iy]);
                }
            }
            for (int ib32 = 0; ib32 < 4; ++ib32) {
                const __m256 scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4 * i4 + ib32].d));
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4 * i4 + ib32].qs + j);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m256i sumi = dot(y_rows[iy][i4].qs + 32 * ib32);
                    const __m256  d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4 * iy + ib32]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4 * i4 + ib32].qs + 4 + j);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m256i sumi = dot(y_rows[iy][i4].qs + 32 * ib32 + 16);
                    const __m256  d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4 * iy + ib32]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

template <int nrc_y>
static void mul_mat_q8_0_r8_q8_2_avx2(int n, const void * vx, size_t bx, const IQKDataInfo & info, int nrc_x) {
    GGML_ASSERT(nrc_x % 8 == 0);
    GGML_ASSERT(n % 128 == 0);

    const block_q8_2_x4 * y_rows[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        y_rows[iy] = (const block_q8_2_x4 *)info.src1_row(iy);
    }

    const int nb4 = n / 128;
    const __m256i m1 = _mm256_set1_epi16(1);
    __m256  acc[nrc_y] = {};
    float   d8[4 * nrc_y];
    __m256i qx[4], sx[4];

    auto dot = [&qx, &sx, &m1](const int8_t * qy) {
        const __m128i y128 = _mm_loadu_si128((const __m128i *)qy);
        const __m256i y    = IQK_MM256_SET1_M128I(y128);
#if defined(IQK_HAVE_VNNI256)
        __m256i sumi = _mm256_setzero_si256();
        sumi = iqk_dpbusd_epi32(sumi, sx[0], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]));
        sumi = iqk_dpbusd_epi32(sumi, sx[1], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1]));
        sumi = iqk_dpbusd_epi32(sumi, sx[2], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]));
        sumi = iqk_dpbusd_epi32(sumi, sx[3], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3]));
        return sumi;
#else
        const __m256i sumi1 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[0], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[1], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1]))));
        const __m256i sumi2 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[2], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[3], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3]))));
        return _mm256_add_epi32(sumi1, sumi2);
#endif
    };

    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_0_r8 * iq8 = (const block_q8_0_r8 *)((const char *)vx + (size_t)ix * bx);
        for (int ib4 = 0; ib4 < nb4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                const __m128 scales = _mm_castsi128_ps(_mm_slli_epi32(
                        _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)y_rows[iy][ib4].d)), 16));
                _mm_storeu_ps(d8 + 4 * iy, scales);
            }
            for (int k = 0; k < 4; ++k) {
                const __m256 scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4 * ib4 + k].d));
                __m256i sumi_first[nrc_y];
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4 * ib4 + k].qs + j);
                    sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    sumi_first[iy] = dot(y_rows[iy][ib4].qs + 32 * k);
                }
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4 * ib4 + k].qs + 4 + j);
                    sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m256i sumi = _mm256_add_epi32(sumi_first[iy], dot(y_rows[iy][ib4].qs + 32 * k + 16));
                    const __m256  d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4 * iy + k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

static constexpr std::array<iqk_mul_mat_fn, 8> k_funcs_q8_1_r8 = {
    mul_mat_q8_1_r8_q8_2_avx2<1>,
    mul_mat_q8_1_r8_q8_2_avx2<2>,
    mul_mat_q8_1_r8_q8_2_avx2<3>,
    mul_mat_q8_1_r8_q8_2_avx2<4>,
    mul_mat_q8_1_r8_q8_2_avx2<5>,
    mul_mat_q8_1_r8_q8_2_avx2<6>,
    mul_mat_q8_1_r8_q8_2_avx2<7>,
    mul_mat_q8_1_r8_q8_2_avx2<8>,
};

static constexpr std::array<iqk_mul_mat_fn, 8> k_funcs_q8_0_r8 = {
    mul_mat_q8_0_r8_q8_2_avx2<1>,
    mul_mat_q8_0_r8_q8_2_avx2<2>,
    mul_mat_q8_0_r8_q8_2_avx2<3>,
    mul_mat_q8_0_r8_q8_2_avx2<4>,
    mul_mat_q8_0_r8_q8_2_avx2<5>,
    mul_mat_q8_0_r8_q8_2_avx2<6>,
    mul_mat_q8_0_r8_q8_2_avx2<7>,
    mul_mat_q8_0_r8_q8_2_avx2<8>,
};

// ============================================================================
// Direct zero-conversion AVX2 GEMV kernels for decode / small batches (ne11 = 1..7)
// Streams weights directly from zero-copy mmap without r8 tile conversion overhead.
// ============================================================================

struct IQKQ4Bits {
    __m256i values[4];
    const __m256i ml = _mm256_set1_epi8(0x0f);

    inline void prepare(const uint8_t * q4, int j) {
        __m256i q4bits = _mm256_loadu_si256((const __m256i *)q4 + 2 * j + 0);
        values[0] = _mm256_and_si256(q4bits, ml);
        values[1] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), ml);
        q4bits = _mm256_loadu_si256((const __m256i *)q4 + 2 * j + 1);
        values[2] = _mm256_and_si256(q4bits, ml);
        values[3] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), ml);
    }
};

struct DequantQ4KDirect {
    using Block = block_q4_K;
    IQKQ4Bits bits;
    inline void prepare(const block_q4_K & b, int j) {
        bits.prepare(b.qs, j);
    }
};

struct DequantQ5KDirect {
    using Block = block_q5_K;
    IQKQ4Bits bits;
    __m256i   hbits;
    const __m256i mh = _mm256_set1_epi8(0x10);

    inline void prepare(const block_q5_K & b, int j) {
        bits.prepare(b.qs, j);
        hbits = (j == 0) ? _mm256_loadu_si256((const __m256i *)b.qh) : _mm256_srli_epi16(hbits, 4);
        bits.values[0] = _mm256_or_si256(bits.values[0], _mm256_and_si256(_mm256_slli_epi16(hbits, 4), mh));
        bits.values[1] = _mm256_or_si256(bits.values[1], _mm256_and_si256(_mm256_slli_epi16(hbits, 3), mh));
        bits.values[2] = _mm256_or_si256(bits.values[2], _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
        bits.values[3] = _mm256_or_si256(bits.values[3], _mm256_and_si256(_mm256_slli_epi16(hbits, 1), mh));
    }
};

static inline __m256i iqk_dot_4x32_unsigned_signed(
        const __m256i * ux, const int8_t * qy, const __m256i & ones16) {
#if defined(IQK_HAVE_VNNI256)
    GGML_UNUSED(ones16);
    __m256i sumi1 = iqk_dpbusd_epi32(_mm256_setzero_si256(), ux[0], _mm256_loadu_si256((const __m256i *)qy + 0));
    __m256i sumi2 = iqk_dpbusd_epi32(_mm256_setzero_si256(), ux[1], _mm256_loadu_si256((const __m256i *)qy + 1));
    __m256i sumi3 = iqk_dpbusd_epi32(_mm256_setzero_si256(), ux[2], _mm256_loadu_si256((const __m256i *)qy + 2));
    __m256i sumi4 = iqk_dpbusd_epi32(_mm256_setzero_si256(), ux[3], _mm256_loadu_si256((const __m256i *)qy + 3));
    sumi1 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
    sumi3 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
#else
    __m256i sumi1 = _mm256_maddubs_epi16(ux[0], _mm256_loadu_si256((const __m256i *)qy + 0));
    __m256i sumi2 = _mm256_maddubs_epi16(ux[1], _mm256_loadu_si256((const __m256i *)qy + 1));
    __m256i sumi3 = _mm256_maddubs_epi16(ux[2], _mm256_loadu_si256((const __m256i *)qy + 2));
    __m256i sumi4 = _mm256_maddubs_epi16(ux[3], _mm256_loadu_si256((const __m256i *)qy + 3));
    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
    sumi3 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
    return _mm256_madd_epi16(ones16, sumi1);
#endif
}

template <typename Dequantizer, int nrc_y>
static void mul_mat_q45_K_q8_2_direct_avx2(int n, const void * vx, size_t bx, const IQKDataInfo & info, int nrc_x) {
    GGML_ASSERT(n % QK_K == 0);
    const int nb = n / QK_K;
    using Block = typename Dequantizer::Block;

    const block_q8_2_x4 * y_rows[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        y_rows[iy] = (const block_q8_2_x4 *)info.src1_row(iy);
    }

    Dequantizer   deq;
    uint32_t      utmp[4];
    __m256        accd[nrc_y];
    __m256        scales[2];
    float         d8[8 * nrc_y];
    const __m256  neg1   = _mm256_set1_ps(-1.0f);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int ix = 0; ix < nrc_x; ++ix) {
        const Block * x = (const Block *)((const char *)vx + (size_t)ix * bx);
        if (ix + 1 < nrc_x) {
            _mm_prefetch((const char *)vx + (size_t)(ix + 1) * bx, _MM_HINT_T0);
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            accd[iy] = _mm256_setzero_ps();
        }

        for (int i = 0; i < nb; ++i) {
            const float d = GGML_FP16_TO_FP32(x[i].data.data.d);
            const __m256 vm = _mm256_mul_ps(neg1, _mm256_cvtph_ps(_mm_set1_epi16(x[i].data.data.dmin)));
            iqk_make_q4_scales(x[i].scales, utmp);
            const __m256 mins = _mm256_mul_ps(
                    vm, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(utmp + 2)))));

            const __m256 all_scales = _mm256_mul_ps(
                    _mm256_set1_ps(d),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)utmp))));
            __m128 sc_l = _mm256_castps256_ps128(all_scales);
            __m128 sc_h = _mm256_extractf128_ps(all_scales, 1);

            for (int iy = 0; iy < nrc_y; ++iy) {
                const __m128i d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y_rows[iy][2 * i + 0].d)));
                const __m128i d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y_rows[iy][2 * i + 1].d)));
                const __m256  dy   = _mm256_castsi256_ps(_mm256_slli_epi32(IQK_MM256_SET_M128I(d4_2, d4_1), 16));
                if constexpr (nrc_y == 1) {
                    sc_l = _mm_mul_ps(sc_l, _mm256_castps256_ps128(dy));
                    sc_h = _mm_mul_ps(sc_h, _mm256_extractf128_ps(dy, 1));
                } else {
                    _mm256_storeu_ps(d8 + 8 * iy, dy);
                }

                const __m128i m4_1 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y_rows[iy][2 * i + 0].d + 4)));
                const __m128i m4_2 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y_rows[iy][2 * i + 1].d + 4)));
                const __m256  my   = _mm256_mul_ps(dy, _mm256_cvtepi32_ps(IQK_MM256_SET_M128I(m4_2, m4_1)));
                accd[iy] = _mm256_fmadd_ps(my, mins, accd[iy]);
            }

            scales[0] = _mm256_set_m128(sc_l, sc_l);
            scales[1] = _mm256_set_m128(sc_h, sc_h);

            for (int j = 0; j < 2; ++j) {
                deq.prepare(x[i], j);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m256i sumi = iqk_dot_4x32_unsigned_signed(
                            deq.bits.values, y_rows[iy][2 * i + j].qs, ones16);
                    if constexpr (nrc_y == 1) {
                        accd[0] = _mm256_fmadd_ps(scales[j], _mm256_cvtepi32_ps(sumi), accd[0]);
                    } else {
                        const __m128 dy4  = _mm_loadu_ps(d8 + 8 * iy + 4 * j);
                        const __m256 d4d8 = _mm256_mul_ps(scales[j], _mm256_set_m128(dy4, dy4));
                        accd[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), accd[iy]);
                    }
                }
            }
        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, iqk_hsum_float_8(accd[iy]));
        }
    }
}

template <int nrc_y>
static void mul_mat_q6_K_q8_2_direct_avx2(int n, const void * vx, size_t bx, const IQKDataInfo & info, int nrc_x) {
    GGML_ASSERT(n % QK_K == 0);
    const int nb = n / QK_K;

    const block_q8_2_x4 * y_rows[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        y_rows[iy] = (const block_q8_2_x4 *)info.src1_row(iy);
    }

    static const uint8_t k_shuff[32] = {
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15
    };
    const __m256i shuff  = _mm256_loadu_si256((const __m256i *)k_shuff);
    const __m256i ml     = _mm256_set1_epi8(0x0f);
    const __m256i mh     = _mm256_set1_epi8(0x30);
    const __m256i m32    = _mm256_set1_epi8(-32);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256  accd[nrc_y];
    __m256  scales[2];
    float   d8[8 * nrc_y];
    __m256i q6s[4];
    __m256i us[4];

    for (int ix = 0; ix < nrc_x; ++ix) {
        const block_q6_K * x = (const block_q6_K *)((const char *)vx + (size_t)ix * bx);
        if (ix + 1 < nrc_x) {
            _mm_prefetch((const char *)vx + (size_t)(ix + 1) * bx, _MM_HINT_T0);
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            accd[iy] = _mm256_setzero_ps();
        }

        for (int i = 0; i < nb; ++i) {
            const __m256  vd   = _mm256_set1_ps(GGML_FP16_TO_FP32(x[i].d));
            const __m256i sc16 = _mm256_shuffle_epi8(
                    _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)x[i].scales)), shuff);
            scales[0] = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sc16))));
            scales[1] = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sc16, 1))));

            for (int iy = 0; iy < nrc_y; ++iy) {
                const __m128i d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y_rows[iy][2 * i + 0].d)));
                const __m128i d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y_rows[iy][2 * i + 1].d)));
                const __m256  dy   = _mm256_castsi256_ps(_mm256_slli_epi32(IQK_MM256_SET_M128I(d4_2, d4_1), 16));
                if constexpr (nrc_y == 1) {
                    const __m128 dyl = _mm256_castps256_ps128(dy);
                    const __m128 dyh = _mm256_extractf128_ps(dy, 1);
                    scales[0] = _mm256_mul_ps(scales[0], _mm256_set_m128(dyl, dyl));
                    scales[1] = _mm256_mul_ps(scales[1], _mm256_set_m128(dyh, dyh));
                } else {
                    _mm256_storeu_ps(d8 + 8 * iy, dy);
                }
            }

            for (int j = 0; j < 2; ++j) {
                const __m256i lbits1 = _mm256_loadu_si256((const __m256i *)x[i].ql + 2 * j + 0);
                const __m256i lbits2 = _mm256_loadu_si256((const __m256i *)x[i].ql + 2 * j + 1);
                const __m256i hbits  = _mm256_loadu_si256((const __m256i *)x[i].qh + j);
                q6s[0] = _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(lbits1, ml), _mm256_and_si256(_mm256_slli_epi16(hbits, 4), mh)), m32);
                q6s[1] = _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(lbits2, ml), _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh)), m32);
                q6s[2] = _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits1, 4), ml), _mm256_and_si256(hbits, mh)), m32);
                q6s[3] = _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits2, 4), ml), _mm256_and_si256(_mm256_srli_epi16(hbits, 2), mh)), m32);
                for (int k = 0; k < 4; ++k) {
                    us[k] = _mm256_sign_epi8(q6s[k], q6s[k]);
                }

                for (int iy = 0; iy < nrc_y; ++iy) {
                    const int8_t * qs = y_rows[iy][2 * i + j].qs;
#if defined(IQK_HAVE_VNNI256)
                    __m256i sumi1 = iqk_dpbusd_epi32(_mm256_setzero_si256(), us[0], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qs + 0), q6s[0]));
                    __m256i sumi2 = iqk_dpbusd_epi32(_mm256_setzero_si256(), us[1], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qs + 1), q6s[1]));
                    __m256i sumi3 = iqk_dpbusd_epi32(_mm256_setzero_si256(), us[2], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qs + 2), q6s[2]));
                    __m256i sumi4 = iqk_dpbusd_epi32(_mm256_setzero_si256(), us[3], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qs + 3), q6s[3]));
                    sumi1 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
                    sumi3 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
                    sumi1 = _mm256_add_epi32(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
#else
                    __m256i sumi1 = _mm256_maddubs_epi16(us[0], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qs + 0), q6s[0]));
                    __m256i sumi2 = _mm256_maddubs_epi16(us[1], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qs + 1), q6s[1]));
                    __m256i sumi3 = _mm256_maddubs_epi16(us[2], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qs + 2), q6s[2]));
                    __m256i sumi4 = _mm256_maddubs_epi16(us[3], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)qs + 3), q6s[3]));
                    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
                    sumi3 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
                    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
                    sumi1 = _mm256_madd_epi16(ones16, sumi1);
#endif
                    if constexpr (nrc_y == 1) {
                        accd[0] = _mm256_fmadd_ps(scales[j], _mm256_cvtepi32_ps(sumi1), accd[0]);
                    } else {
                        const __m128 dy4  = _mm_loadu_ps(d8 + 8 * iy + 4 * j);
                        const __m256 d4d8 = _mm256_mul_ps(scales[j], _mm256_set_m128(dy4, dy4));
                        accd[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi1), accd[iy]);
                    }
                }
            }
        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, iqk_hsum_float_8(accd[iy]));
        }
    }
}

template <int nrc_y>
static void mul_mat_q4_0_q8_2_direct_avx2(int n, const void * vx, size_t bx, const IQKDataInfo & info, int nrc_x) {
    GGML_ASSERT(n % 128 == 0);
    const int nb4 = n / 128;

    const block_q8_2_x4 * y_rows[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        y_rows[iy] = (const block_q8_2_x4 *)info.src1_row(iy);
    }

    const __m256i m4     = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128  neg8   = _mm_set1_ps(-8.0f);

    // 4-row register-blocked fast path for 1-token decode (loads y once per 4 weight rows)
    int ix = 0;
    if constexpr (nrc_y == 1) {
        for (; ix + 4 <= nrc_x; ix += 4) {
            const block_q4_0 * x0 = (const block_q4_0 *)((const char *)vx + (size_t)(ix + 0) * bx);
            const block_q4_0 * x1 = (const block_q4_0 *)((const char *)vx + (size_t)(ix + 1) * bx);
            const block_q4_0 * x2 = (const block_q4_0 *)((const char *)vx + (size_t)(ix + 2) * bx);
            const block_q4_0 * x3 = (const block_q4_0 *)((const char *)vx + (size_t)(ix + 3) * bx);
            const block_q4_0 * xr[4] = { x0, x1, x2, x3 };

            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            __m128 min0 = _mm_setzero_ps(), min1 = _mm_setzero_ps();
            __m128 min2 = _mm_setzero_ps(), min3 = _mm_setzero_ps();
            __m256 * accs[4] = { &acc0, &acc1, &acc2, &acc3 };
            __m128 * mins[4] = { &min0, &min1, &min2, &min3 };

            for (int ib4 = 0; ib4 < nb4; ++ib4) {
                const block_q8_2_x4 & yb = y_rows[0][ib4];
                const __m256i qy0 = _mm256_loadu_si256((const __m256i *)yb.qs + 0);
                const __m256i qy1 = _mm256_loadu_si256((const __m256i *)yb.qs + 1);
                const __m256i qy2 = _mm256_loadu_si256((const __m256i *)yb.qs + 2);
                const __m256i qy3 = _mm256_loadu_si256((const __m256i *)yb.qs + 3);

                const __m128 dy4 = _mm_castsi128_ps(_mm_slli_epi32(
                        _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)yb.d)), 16));
                const __m128 bsum4 = _mm_mul_ps(
                        neg8,
                        _mm_mul_ps(dy4, _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(yb.d + 4))))));

                for (int r = 0; r < 4; ++r) {
                    const block_q4_0 * xb = xr[r] + 4 * ib4;
                    const __m128 dx4 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, xb[3].d, xb[2].d, xb[1].d, xb[0].d));
                    *mins[r] = _mm_fmadd_ps(dx4, bsum4, *mins[r]);

                    const __m128i a0 = _mm_loadu_si128((const __m128i *)xb[0].qs);
                    const __m128i a1 = _mm_loadu_si128((const __m128i *)xb[1].qs);
                    const __m128i a2 = _mm_loadu_si128((const __m128i *)xb[2].qs);
                    const __m128i a3 = _mm_loadu_si128((const __m128i *)xb[3].qs);
                    const __m256i u0 = _mm256_and_si256(IQK_MM256_SET_M128I(_mm_srli_epi16(a0, 4), a0), m4);
                    const __m256i u1 = _mm256_and_si256(IQK_MM256_SET_M128I(_mm_srli_epi16(a1, 4), a1), m4);
                    const __m256i u2 = _mm256_and_si256(IQK_MM256_SET_M128I(_mm_srli_epi16(a2, 4), a2), m4);
                    const __m256i u3 = _mm256_and_si256(IQK_MM256_SET_M128I(_mm_srli_epi16(a3, 4), a3), m4);

#if defined(IQK_HAVE_VNNI256)
                    __m256i s1 = iqk_dpbusd_epi32(_mm256_setzero_si256(), u0, qy0);
                    __m256i s2 = iqk_dpbusd_epi32(_mm256_setzero_si256(), u1, qy1);
                    __m256i s3 = iqk_dpbusd_epi32(_mm256_setzero_si256(), u2, qy2);
                    __m256i s4 = iqk_dpbusd_epi32(_mm256_setzero_si256(), u3, qy3);
                    s1 = _mm256_add_epi32(_mm256_unpacklo_epi32(s1, s2), _mm256_unpackhi_epi32(s1, s2));
                    s3 = _mm256_add_epi32(_mm256_unpacklo_epi32(s3, s4), _mm256_unpackhi_epi32(s3, s4));
                    s1 = _mm256_add_epi32(_mm256_unpacklo_epi64(s1, s3), _mm256_unpackhi_epi64(s1, s3));
#else
                    __m256i s1 = _mm256_maddubs_epi16(u0, qy0);
                    __m256i s2 = _mm256_maddubs_epi16(u1, qy1);
                    __m256i s3 = _mm256_maddubs_epi16(u2, qy2);
                    __m256i s4 = _mm256_maddubs_epi16(u3, qy3);
                    s1 = _mm256_add_epi16(_mm256_unpacklo_epi32(s1, s2), _mm256_unpackhi_epi32(s1, s2));
                    s3 = _mm256_add_epi16(_mm256_unpacklo_epi32(s3, s4), _mm256_unpackhi_epi32(s3, s4));
                    s1 = _mm256_add_epi16(_mm256_unpacklo_epi64(s1, s3), _mm256_unpackhi_epi64(s1, s3));
                    s1 = _mm256_madd_epi16(ones16, s1);
#endif
                    const __m128 dxy4 = _mm_mul_ps(dx4, dy4);
                    *accs[r] = _mm256_fmadd_ps(_mm256_set_m128(dxy4, dxy4), _mm256_cvtepi32_ps(s1), *accs[r]);
                }
            }
            for (int r = 0; r < 4; ++r) {
                info.store(ix + r, 0, iqk_hsum_float_8(*accs[r]) + iqk_hsum_float_4(*mins[r]));
            }
        }
    }

    for (; ix < nrc_x; ++ix) {
        const block_q4_0 * x = (const block_q4_0 *)((const char *)vx + (size_t)ix * bx);
        __m256 accd[nrc_y];
        __m128 accm[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) {
            accd[iy] = _mm256_setzero_ps();
            accm[iy] = _mm_setzero_ps();
        }
        __m256i ux[4];
        for (int ib4 = 0; ib4 < nb4; ++ib4) {
            const block_q4_0 * xb = x + 4 * ib4;
            const __m128 dx4 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, xb[3].d, xb[2].d, xb[1].d, xb[0].d));
            for (int k = 0; k < 4; ++k) {
                const __m128i ak = _mm_loadu_si128((const __m128i *)xb[k].qs);
                ux[k] = _mm256_and_si256(IQK_MM256_SET_M128I(_mm_srli_epi16(ak, 4), ak), m4);
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2_x4 & yb = y_rows[iy][ib4];
                const __m128 dy4 = _mm_castsi128_ps(_mm_slli_epi32(
                        _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)yb.d)), 16));
                const __m128 bsum4 = _mm_mul_ps(
                        neg8,
                        _mm_mul_ps(dy4, _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(yb.d + 4))))));
                accm[iy] = _mm_fmadd_ps(dx4, bsum4, accm[iy]);
                const __m256i sumi = iqk_dot_4x32_unsigned_signed(ux, yb.qs, ones16);
                const __m128  dxy4 = _mm_mul_ps(dx4, dy4);
                accd[iy] = _mm256_fmadd_ps(_mm256_set_m128(dxy4, dxy4), _mm256_cvtepi32_ps(sumi), accd[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, iqk_hsum_float_8(accd[iy]) + iqk_hsum_float_4(accm[iy]));
        }
    }
}

template <int nrc_y>
static void mul_mat_q8_0_q8_2_direct_avx2(int n, const void * vx, size_t bx, const IQKDataInfo & info, int nrc_x) {
    GGML_ASSERT(n % 128 == 0);
    const int nb4 = n / 128;

    const block_q8_2_x4 * y_rows[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        y_rows[iy] = (const block_q8_2_x4 *)info.src1_row(iy);
    }

    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int ix = 0; ix < nrc_x; ++ix) {
        const block_q8_0 * x = (const block_q8_0 *)((const char *)vx + (size_t)ix * bx);
        if (ix + 1 < nrc_x) {
            _mm_prefetch((const char *)vx + (size_t)(ix + 1) * bx, _MM_HINT_T0);
        }
        __m256 accd[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) {
            accd[iy] = _mm256_setzero_ps();
        }
        __m256i qx[4], ux[4];
        for (int ib4 = 0; ib4 < nb4; ++ib4) {
            const block_q8_0 * xb = x + 4 * ib4;
            const __m128 dx4 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, xb[3].d, xb[2].d, xb[1].d, xb[0].d));
            for (int k = 0; k < 4; ++k) {
                qx[k] = _mm256_loadu_si256((const __m256i *)xb[k].qs);
                ux[k] = _mm256_sign_epi8(qx[k], qx[k]);
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2_x4 & yb = y_rows[iy][ib4];
                const __m128 dy4 = _mm_castsi128_ps(_mm_slli_epi32(
                        _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)yb.d)), 16));
                const __m128 dxy4 = _mm_mul_ps(dx4, dy4);
#if defined(IQK_HAVE_VNNI256)
                GGML_UNUSED(ones16);
                __m256i s1 = iqk_dpbusd_epi32(_mm256_setzero_si256(), ux[0], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)yb.qs + 0), qx[0]));
                __m256i s2 = iqk_dpbusd_epi32(_mm256_setzero_si256(), ux[1], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)yb.qs + 1), qx[1]));
                __m256i s3 = iqk_dpbusd_epi32(_mm256_setzero_si256(), ux[2], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)yb.qs + 2), qx[2]));
                __m256i s4 = iqk_dpbusd_epi32(_mm256_setzero_si256(), ux[3], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)yb.qs + 3), qx[3]));
#else
                __m256i s1 = _mm256_madd_epi16(ones16, _mm256_maddubs_epi16(ux[0], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)yb.qs + 0), qx[0])));
                __m256i s2 = _mm256_madd_epi16(ones16, _mm256_maddubs_epi16(ux[1], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)yb.qs + 1), qx[1])));
                __m256i s3 = _mm256_madd_epi16(ones16, _mm256_maddubs_epi16(ux[2], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)yb.qs + 2), qx[2])));
                __m256i s4 = _mm256_madd_epi16(ones16, _mm256_maddubs_epi16(ux[3], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)yb.qs + 3), qx[3])));
#endif
                s1 = _mm256_add_epi32(_mm256_unpacklo_epi32(s1, s2), _mm256_unpackhi_epi32(s1, s2));
                s3 = _mm256_add_epi32(_mm256_unpacklo_epi32(s3, s4), _mm256_unpackhi_epi32(s3, s4));
                s1 = _mm256_add_epi32(_mm256_unpacklo_epi64(s1, s3), _mm256_unpackhi_epi64(s1, s3));
                accd[iy] = _mm256_fmadd_ps(_mm256_set_m128(dxy4, dxy4), _mm256_cvtepi32_ps(s1), accd[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, iqk_hsum_float_8(accd[iy]));
        }
    }
}

static constexpr std::array<iqk_mul_mat_fn, 8> k_direct_q4_k = {
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ4KDirect, 1>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ4KDirect, 2>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ4KDirect, 3>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ4KDirect, 4>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ4KDirect, 5>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ4KDirect, 6>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ4KDirect, 7>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ4KDirect, 8>,
};

static constexpr std::array<iqk_mul_mat_fn, 8> k_direct_q5_k = {
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ5KDirect, 1>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ5KDirect, 2>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ5KDirect, 3>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ5KDirect, 4>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ5KDirect, 5>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ5KDirect, 6>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ5KDirect, 7>,
    mul_mat_q45_K_q8_2_direct_avx2<DequantQ5KDirect, 8>,
};

static constexpr std::array<iqk_mul_mat_fn, 8> k_direct_q6_k = {
    mul_mat_q6_K_q8_2_direct_avx2<1>,
    mul_mat_q6_K_q8_2_direct_avx2<2>,
    mul_mat_q6_K_q8_2_direct_avx2<3>,
    mul_mat_q6_K_q8_2_direct_avx2<4>,
    mul_mat_q6_K_q8_2_direct_avx2<5>,
    mul_mat_q6_K_q8_2_direct_avx2<6>,
    mul_mat_q6_K_q8_2_direct_avx2<7>,
    mul_mat_q6_K_q8_2_direct_avx2<8>,
};

static constexpr std::array<iqk_mul_mat_fn, 8> k_direct_q4_0 = {
    mul_mat_q4_0_q8_2_direct_avx2<1>,
    mul_mat_q4_0_q8_2_direct_avx2<2>,
    mul_mat_q4_0_q8_2_direct_avx2<3>,
    mul_mat_q4_0_q8_2_direct_avx2<4>,
    mul_mat_q4_0_q8_2_direct_avx2<5>,
    mul_mat_q4_0_q8_2_direct_avx2<6>,
    mul_mat_q4_0_q8_2_direct_avx2<7>,
    mul_mat_q4_0_q8_2_direct_avx2<8>,
};

static constexpr std::array<iqk_mul_mat_fn, 8> k_direct_q8_0 = {
    mul_mat_q8_0_q8_2_direct_avx2<1>,
    mul_mat_q8_0_q8_2_direct_avx2<2>,
    mul_mat_q8_0_q8_2_direct_avx2<3>,
    mul_mat_q8_0_q8_2_direct_avx2<4>,
    mul_mat_q8_0_q8_2_direct_avx2<5>,
    mul_mat_q8_0_q8_2_direct_avx2<6>,
    mul_mat_q8_0_q8_2_direct_avx2<7>,
    mul_mat_q8_0_q8_2_direct_avx2<8>,
};

// Balanced column strip dispatch (mirrors ik_llama.cpp MulMat::mul_mat_NxM):
// Splits [info.cur_y .. last_y) into near-equal strips of width ny1 / ny2 <= 8
// so tail columns never degrade to narrow 1-2 column calls.
static inline void dispatch_mul_mat_NxM(
        const std::array<iqk_mul_mat_fn, 8> & funcs,
        int n, const void * vx, size_t bx,
        IQKDataInfo info, int nrc_x, int last_y) {
    constexpr int k_max_ny = 8;
    const int n_left = last_y - info.cur_y;
    if (n_left <= 0) {
        return;
    }
    int n_step = n_left / k_max_ny;
    if (n_step > 0) {
        if (n_step * k_max_ny != n_left) {
            ++n_step;
            const int ny1 = n_left / n_step;
            const int ny2 = ny1 + 1;
            const int my1 = n_step * ny2 - n_left;
            const int my2 = n_step - my1;
            for (int iy = 0; iy < my1; ++iy) {
                funcs[ny1 - 1](n, vx, bx, info, nrc_x);
                info.cur_y += ny1;
            }
            for (int iy = 0; iy < my2; ++iy) {
                funcs[ny2 - 1](n, vx, bx, info, nrc_x);
                info.cur_y += ny2;
            }
        } else {
            for (int iy = 0; iy < n_step; ++iy) {
                funcs[k_max_ny - 1](n, vx, bx, info, nrc_x);
                info.cur_y += k_max_ny;
            }
        }
    } else {
        funcs[n_left - 1](n, vx, bx, info, nrc_x);
    }
}

// Balanced 2D thread work splitter (mirrors ik_llama.cpp split_units_and_columns).
template <typename Work>
static inline void split_units_and_columns(
        int nunit, int nrow, int Ny, int max_units,
        int ith, int nth, const Work & work) {
    constexpr int k_y_blk = 8;
    const int64_t nyb   = (Ny + k_y_blk - 1) / k_y_blk;
    const int64_t nwork = (int64_t)nunit * nyb;
    const int64_t w_end = nwork * (ith + 1) / nth;
    for (int64_t w = nwork * ith / nth; w < w_end; ) {
        const int u = (int)(w / nyb);
        const int b = (int)(w - (int64_t)u * nyb);
        if (b == 0 && w + nyb <= w_end) {
            const int n = (int)std::min<int64_t>(max_units, (w_end - w) / nyb);
            work(u * nrow, n * nrow, 0, Ny);
            w += (int64_t)n * nyb;
        } else {
            const int b1 = (int)std::min<int64_t>(nyb, b + (w_end - w));
            work(u * nrow, nrow, b * k_y_blk, std::min<int>(Ny, b1 * k_y_blk));
            w += b1 - b;
        }
    }
}

struct IQKTileDispatch {
    void (*convert)(int, const void *, size_t, void *, int);
    const std::array<iqk_mul_mat_fn, 8> * funcs;
    const std::array<iqk_mul_mat_fn, 8> * direct_funcs;
    size_t row_bytes_per_32; // converted row stride per 32 elements (36 for Q8_1_R8, 34 for Q8_0_R8)
};

static inline bool get_iqk_dispatch(enum ggml_type typeA, int64_t ne00, IQKTileDispatch & out) {
    switch (typeA) {
        case GGML_TYPE_Q4_K:
            if (ne00 % QK_K != 0) return false;
            out = { iqk_convert_q4_k_q8_1_r8, &k_funcs_q8_1_r8, &k_direct_q4_k, sizeof(block_q8_1_r8) / 8 };
            return true;
        case GGML_TYPE_Q5_K:
            if (ne00 % QK_K != 0) return false;
            out = { iqk_convert_q5_k_q8_1_r8, &k_funcs_q8_1_r8, &k_direct_q5_k, sizeof(block_q8_1_r8) / 8 };
            return true;
        case GGML_TYPE_Q6_K:
            if (ne00 % QK_K != 0) return false;
            out = { iqk_convert_q6_k_q8_0_r8, &k_funcs_q8_0_r8, &k_direct_q6_k, sizeof(block_q8_0_r8) / 8 };
            return true;
        case GGML_TYPE_Q4_0:
            if (ne00 % (4 * QK4_0) != 0) return false;
            out = { iqk_convert_q4_0_q8_0_r8, &k_funcs_q8_0_r8, &k_direct_q4_0, sizeof(block_q8_0_r8) / 8 };
            return true;
        case GGML_TYPE_Q8_0:
            if (ne00 % (4 * QK8_0) != 0) return false;
            out = { iqk_convert_q8_0_q8_0_r8, &k_funcs_q8_0_r8, &k_direct_q8_0, sizeof(block_q8_0_r8) / 8 };
            return true;
        default:
            return false;
    }
}

} // namespace

extern "C" bool opengp_iqk_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (params->use_ref) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (dst->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float)) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    // For 1-token decode (ne11 == 1), GGML's dynamic work-stealing Q8_K/Q8_0 vec_dot + fused
    // shared-src1 MUL_MAT + AVX2 quantize_row_q8_K has lower per-row SIMD overhead on AVX2.
    // IQK handles multi-token micro-batches (ne11 == 2..7 direct AVX2 GEMM) and prefill (ne11 >= 8 tiled r8 GEMM).
    if (ne11 < 2 || ne01 < 1 || ne02 < 1 || ne03 < 1) {
        return false;
    }
    if (ne00 != ne10 || dst->ne[0] != ne01 || dst->ne[1] != ne11 || dst->ne[2] != ne12 || dst->ne[3] != ne13) {
        return false;
    }
    if ((ne12 % ne02) != 0 || (ne13 % ne03) != 0) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || dst->nb[0] != sizeof(float)) {
        return false;
    }

    IQKTileDispatch disp;
    if (!get_iqk_dispatch(src0->type, ne00, disp)) {
        return false;
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const size_t  row_size_q8_2 = (size_t)(ne00 / (4 * IQK_QK8_2)) * sizeof(block_q8_2_x4);
    const int64_t n_batches     = ne12 * ne13;
    const int64_t total_y       = ne11 * n_batches;
    const size_t  total_q8_2    = (size_t)total_y * row_size_q8_2;

    // Quantize src1 F32 -> Q8_2_X4:
    // Partition at 128-element superblock granularity so even 1-token decode (total_y == 1)
    // parallelizes activation quantization across all threads into params->wdata.
    const bool use_wdata = (params->wdata != nullptr && params->wsize >= total_q8_2);

    thread_local std::vector<char> tl_q8_2;
    const char * q8_2_base = nullptr;

    if (use_wdata) {
        char * dst_q8        = (char *)params->wdata;
        const int64_t nb_x4  = ne10 / 128;
        const int64_t tot_x4 = total_y * nb_x4;
        const int64_t b0     = (tot_x4 * ith) / nth;
        const int64_t b1     = (tot_x4 * (ith + 1)) / nth;
        for (int64_t b = b0; b < b1; ) {
            const int64_t r     = b / nb_x4;
            const int64_t sub   = b - r * nb_x4;
            const int64_t n_sub = std::min<int64_t>(nb_x4 - sub, b1 - b);
            const int64_t i11   = r % ne11;
            const int64_t b123  = r / ne11;
            const int64_t i12   = b123 % ne12;
            const int64_t i13   = b123 / ne12;
            const float * src_p = (const float *)((const char *)src1->data
                                  + i11 * src1->nb[1] + i12 * src1->nb[2] + i13 * src1->nb[3])
                                  + sub * 128;
            char * dst_p        = dst_q8 + (size_t)r * row_size_q8_2 + (size_t)sub * sizeof(block_q8_2_x4);
            iqk_quantize_row_q8_2_x4(src_p, dst_p, n_sub * 128);
            b += n_sub;
        }
        if (nth > 1) {
            ggml_barrier(params->threadpool);
        }
        q8_2_base = dst_q8;
    } else {
        if (tl_q8_2.size() < total_q8_2) {
            tl_q8_2.resize(total_q8_2);
        }
        for (int64_t r = 0; r < total_y; ++r) {
            const int64_t i11   = r % ne11;
            const int64_t b123  = r / ne11;
            const int64_t i12   = b123 % ne12;
            const int64_t i13   = b123 / ne12;
            const float * src_p = (const float *)((const char *)src1->data
                                  + i11 * src1->nb[1] + i12 * src1->nb[2] + i13 * src1->nb[3]);
            iqk_quantize_row_q8_2_x4(src_p, tl_q8_2.data() + (size_t)r * row_size_q8_2, ne10);
        }
        q8_2_base = tl_q8_2.data();
    }

    const int64_t r2      = ne12 / ne02;
    const int64_t r3      = ne13 / ne03;
    const size_t  strideA = src0->nb[1];
    const size_t  stride_C = dst->nb[1] / sizeof(float);

    // Tiled r8 conversion amortizes cleanly at ne11 >= 8 when rows align to 8;
    // decode (ne11 == 1..7) and unaligned row counts use direct zero-conversion AVX2 GEMV.
    const bool use_tiled_r8 = (ne11 >= 8 && ne01 >= 8 && (ne01 % 8) == 0);

    if (!use_tiled_r8) {
        const int n_units4 = (int)((ne01 + 3) / 4);
        const int u0       = (n_units4 * ith) / nth;
        const int u1       = (n_units4 * (ith + 1)) / nth;
        const int ix0      = u0 * 4;
        const int ix1      = std::min<int>((int)ne01, u1 * 4);
        if (ix0 < ix1) {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const char * A = (const char *)src0->data + (i12 / r2) * src0->nb[2] + (i13 / r3) * src0->nb[3];
                    const char * B = q8_2_base + (size_t)(i12 + i13 * ne12) * (size_t)ne11 * row_size_q8_2;
                    float      * C = (float *)((char *)dst->data + i12 * dst->nb[2] + i13 * dst->nb[3]);

                    IQKDataInfo info{ C + ix0, B, stride_C, row_size_q8_2, 0 };
                    dispatch_mul_mat_NxM(*disp.direct_funcs, (int)ne00,
                                         A + (size_t)ix0 * strideA, strideA,
                                         info, ix1 - ix0, (int)ne11);
                }
            }
        }
        return true;
    }

    // On-the-fly 32-row tile buffer (L2-resident: ~92 KB at ne00=2560, ~350 KB at ne00=9728)
    constexpr int k_x_step = 32;
    const size_t row_size_qx = (size_t)(ne00 / 32) * disp.row_bytes_per_32;

    thread_local std::vector<char> tl_tile;
    const size_t max_tile_bytes = (size_t)k_x_step * row_size_qx;
    if (tl_tile.size() < max_tile_bytes) {
        tl_tile.resize(max_tile_bytes);
    }

    const int nunit = (int)(ne01 / 8);
    const int max_u = k_x_step / 8;

    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const char * A = (const char *)src0->data + (i12 / r2) * src0->nb[2] + (i13 / r3) * src0->nb[3];
            const char * B = q8_2_base + (size_t)(i12 + i13 * ne12) * (size_t)ne11 * row_size_q8_2;
            float      * C = (float *)((char *)dst->data + i12 * dst->nb[2] + i13 * dst->nb[3]);

            split_units_and_columns(nunit, 8, (int)ne11, max_u, ith, nth,
                [&](int ix, int nrc_x, int first_y, int last_y) {
                    disp.convert((int)ne00, A + (size_t)ix * strideA, strideA, tl_tile.data(), nrc_x);
                    IQKDataInfo info{ C + ix, B, stride_C, row_size_q8_2, first_y };
                    dispatch_mul_mat_NxM(*disp.funcs, (int)ne00, tl_tile.data(), row_size_qx, info, nrc_x, last_y);
                });
        }
    }

    return true;
}

#else // Non-x86_64 or missing AVX2/FMA/F16C

extern "C" bool opengp_iqk_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
    return false;
}

#endif
