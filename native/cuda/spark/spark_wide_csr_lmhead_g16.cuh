/*
 * spark_wide_csr_lmhead_g16.cuh — Zero-Spill Blackwell GB10 (sm_121a) CUDA Kernel Suite:
 *   A. Certified 2-Stage 4-Bit Group-16 Lossless LM Head (`SparkLmHeadG16`)
 *   B. Shared-Gumbel Zero-Penalty Constrained Decoding (`k_shared_gumbel_fast_verify` +
 *      `k_shared_gumbel_masked_fallback`)
 *   C. Atomic-Free Deterministic Two-Stage `WIDE_CSR` MoE Router (`M <= 512`, `E <= 512`)
 *   D. Two-Pass Linear Stable-Radix `W2_GROUP` Prefill Row Sorter (`k_w2_group_build_keys` +
 *      `k_w2_group_radix_sort`)
 *
 * Blackwell sm_121a Physics Guarantees:
 *   - 0 warnings under `-gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Werror=all-warnings`
 *     (NO `--use_fast_math`!)
 *   - 0 bytes stack frame, 0 bytes spill stores/loads, 0 STL/LDL local-memory ops, 0 LDGSTS
 *   - ZERO FP16 (`__half` / `__half2`) anywhere (BOS-spike BF16/FP32 dynamic range safety)
 *   - Non-volatile 128-bit streaming global loads (`load_u4_l1_noalloc`)
 *   - Strict single-exit Programmatic Dependent Launch (`BE_PDL_ENTRY()` before first global load,
 *     zero early returns, single `BE_PDL_TAIL()` after final global stores and block barrier)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__has_include)
#if __has_include("be_quant_math.cuh")
#include "be_quant_math.cuh"
#else
#include "../common/be_quant_math.cuh"
#endif
#else
#include "../common/be_quant_math.cuh"
#endif

namespace bloodengine::spark::w13b {

using namespace bloodengine::cuda_math;

/* ============================================================================
 * 0. Common Zero-Spill Device & Host+Device Primitives
 * ============================================================================ */

/* Non-uniform symmetric 4-bit Group-16 codebook (all 16 values exact in BF16 and FP32). */
inline constexpr float kG16Codebook[16] = {
    -18.0f, -14.0f, -11.0f, -9.0f, -7.0f, -5.0f, -3.0f, -1.0f,
      1.0f,   3.0f,   5.0f,  7.0f,  9.0f, 11.0f, 14.0f, 18.0f
};

static __device__ __forceinline__ float w13b_load_f32_l1_noalloc(
    const float* base, size_t idx)
{
    const uint32_t u = load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(base), idx);
    return __uint_as_float(u);
}

static __device__ __forceinline__ double w13b_shfl_xor_f64(double v, int mask) {
#if defined(__CUDA_ARCH__)
    int hi = __double2hiint(v);
    int lo = __double2loint(v);
    hi = __shfl_xor_sync(0xffffffffu, hi, mask);
    lo = __shfl_xor_sync(0xffffffffu, lo, mask);
    return __hiloint2double(hi, lo);
#else
    (void)mask;
    return v;
#endif
}

static __device__ __forceinline__ double w13b_warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += w13b_shfl_xor_f64(v, offset);
    }
    return v;
}

static __device__ __forceinline__ float w13b_h16_reduce_sum_f32(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float w13b_h16_reduce_max_f32(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

static __device__ __forceinline__ double w13b_sqrt_f64_exact(double x) {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(x);
#else
    return std::sqrt(x);
#endif
}

static __host__ __device__ __forceinline__ float g16_codebook_val(uint32_t idx) {
    /* Exact zero-stack symmetric codebook {-18,-14,-11,-9,-7,-5,-3,-1, +1,+3,+5,+7,+9,+11,+14,+18}. */
    const bool     neg     = (idx < 8u);
    const uint32_t mag_idx = neg ? (7u - idx) : (idx - 8u);
    float mag = 1.0f + 2.0f * static_cast<float>(mag_idx);
    if (mag_idx == 6u) mag = 14.0f;
    if (mag_idx == 7u) mag = 18.0f;
    return neg ? -mag : mag;
}

static __device__ __forceinline__ void w13b_init_g16_lut(float* s_lut, uint32_t tid) {
    if (tid < 16u) {
        s_lut[tid] = g16_codebook_val(tid);
    }
}

/* Branchless nearest-level quantizer for normalized y = w / sc onto kG16Codebook[0..15].
 * Midpoints between {1, 3, 5, 7, 9, 11, 14, 18} are {2, 4, 6, 8, 10, 12.5, 16}. */
static __device__ __forceinline__ uint32_t g16_quant_norm_f32(float y) {
    const float a = fabsf(y);
    uint32_t m = 0u;
    m += (a >= 2.0f)  ? 1u : 0u;
    m += (a >= 4.0f)  ? 1u : 0u;
    m += (a >= 6.0f)  ? 1u : 0u;
    m += (a >= 8.0f)  ? 1u : 0u;
    m += (a >= 10.0f) ? 1u : 0u;
    m += (a >= 12.5f) ? 1u : 0u;
    m += (a >= 16.0f) ? 1u : 0u;
    return (y < 0.0f) ? (7u - m) : (8u + m);
}

/* Exact warp-level BF16 row dot product (0 local arrays, 128-bit streaming L1::no_allocate loads).
 * Identical reduction order across anchor evaluation, shortlist verification, and overflow fallback. */
static __device__ __forceinline__ float g16_exact_bf16_dot_warp(
    const __nv_bfloat16* __restrict__ d_w_bf16,
    const float*         __restrict__ xr,
    uint32_t row, uint32_t K, uint32_t lane)
{
    const __nv_bfloat16* wr = d_w_bf16 + static_cast<size_t>(row) * K;
    const bool fast_vec8 = ((K & 7u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) &&
                           ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);
    float acc = 0.0f;
    if (fast_vec8) {
        const uint32_t n8 = K >> 3u;
        const uint4*   w4p = reinterpret_cast<const uint4*>(wr);
        const float4*  x4p = reinterpret_cast<const float4*>(xr);
        for (uint32_t k8 = lane; k8 < n8; k8 += 32u) {
            const uint4  w4 = load_u4_l1_noalloc(w4p, k8);
            const float4 x0 = __ldg(x4p + (static_cast<size_t>(k8) << 1u) + 0u);
            const float4 x1 = __ldg(x4p + (static_cast<size_t>(k8) << 1u) + 1u);
            acc = fmaf(__uint_as_float(w4.x << 16u),         x0.x, acc);
            acc = fmaf(__uint_as_float(w4.x & 0xFFFF0000u),  x0.y, acc);
            acc = fmaf(__uint_as_float(w4.y << 16u),         x0.z, acc);
            acc = fmaf(__uint_as_float(w4.y & 0xFFFF0000u),  x0.w, acc);
            acc = fmaf(__uint_as_float(w4.z << 16u),         x1.x, acc);
            acc = fmaf(__uint_as_float(w4.z & 0xFFFF0000u),  x1.y, acc);
            acc = fmaf(__uint_as_float(w4.w << 16u),         x1.z, acc);
            acc = fmaf(__uint_as_float(w4.w & 0xFFFF0000u),  x1.w, acc);
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            acc = fmaf(bf16_to_f32_exact(wr[k]), xr[k], acc);
        }
    }
    return warp_reduce_sum(acc);
}

/* ============================================================================
 * A. Certified 2-Stage 4-Bit Group-16 Lossless LM Head (`SparkLmHeadG16`)
 * ============================================================================ */

/* Build-time quantizer: quantizes BF16 weights [V, K] ((K & 15) == 0, odd V supported)
 * into 4-bit Group-16 words d_w_q4[V, stride_g16 * 2] + BF16 scales d_w_sc[V, stride_g16]
 * (stride_g16 padded to multiple of 8 groups = 128 weights for 100% 16B-aligned uint4 streaming)
 * and computes certified Higham Cauchy-Schwarz row L2 error bound d_eps_row[V].
 *
 * Each warp processes 1 vocab row, split into two 16-lane half-warps (1 weight per lane ->
 * zero local arrays, zero spills, 2 alternating least-squares scale refinement iterations). */
__global__ __launch_bounds__(256, 2) void k_g16_build_bf16(
    const __nv_bfloat16* __restrict__ d_w_bf16,   /* [V, K] */
    uint32_t*            __restrict__ d_w_q4,     /* [V, stride_g16 * 2] */
    __nv_bfloat16*       __restrict__ d_w_sc,     /* [V, stride_g16] */
    float*               __restrict__ d_eps_row,  /* [V] */
    uint32_t V, uint32_t K, uint32_t stride_g16)
{
    BE_PDL_ENTRY();
    __shared__ float s_lut[16];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    w13b_init_g16_lut(s_lut, tid);
    __syncthreads();

    const uint32_t v = blockIdx.x * 8u + warp;
    if (v < V) {
        const uint32_t n_g16   = K >> 4u;
        const uint32_t half_id = lane >> 4u;   /* 0 or 1: two groups per warp step */
        const uint32_t elem    = lane & 15u;   /* 0..15 within group */

        const __nv_bfloat16* wr     = d_w_bf16 + static_cast<size_t>(v) * K;
        uint32_t*            q4_row = d_w_q4   + static_cast<size_t>(v) * (stride_g16 << 1u);
        __nv_bfloat16*       sc_row = d_w_sc   + static_cast<size_t>(v) * stride_g16;

        double err_sq = 0.0;
        double w_sq   = 0.0;
        double wh_sq  = 0.0;

        for (uint32_t g0 = 0u; g0 < stride_g16; g0 += 2u) {
            const uint32_t g = g0 + half_id;
            const bool real_group = (g < n_g16);

            float w = 0.0f;
            if (real_group) {
                w = bf16_to_f32_exact(wr[(g << 4u) + elem]);
            }

            const float max_abs = w13b_h16_reduce_max_f32(fabsf(w));
            float sc = max_abs * (1.0f / 18.0f);
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

            /* 2 iterations of alternating least-squares scale refinement in registers */
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const uint32_t qt = (inv_sc > 0.0f) ? g16_quant_norm_f32(w * inv_sc) : 8u;
                const float c = s_lut[qt];
                const float wc = w13b_h16_reduce_sum_f32(w * c);
                const float cc = w13b_h16_reduce_sum_f32(c * c);
                if (cc > 0.0f && wc > 0.0f) {
                    const float sc_new = wc / cc;
                    if (sc_new > 0.0f && isfinite(sc_new)) {
                        sc = sc_new;
                        inv_sc = 1.0f / sc;
                    }
                }
            }

            const __nv_bfloat16 sc_bf16 = real_group ? f32_to_bf16_rn_exact(sc)
                                                     : f32_to_bf16_rn_exact(0.0f);
            const float sc_eff = real_group ? bf16_to_f32_exact(sc_bf16) : 0.0f;
            const uint32_t q = (real_group && sc_eff > 0.0f)
                ? g16_quant_norm_f32(w / sc_eff)
                : 8u;
            const float w_hat = real_group ? (sc_eff * s_lut[q]) : 0.0f;

            if (real_group) {
                const double wd   = static_cast<double>(w);
                const double whd  = static_cast<double>(w_hat);
                const double diff = wd - whd;
                err_sq += diff * diff;
                w_sq   += wd * wd;
                wh_sq  += whd * whd;
            }

            /* Pack 8 nibbles into word0 (elem 0..7) and word1 (elem 8..15) */
            const uint32_t nib = real_group ? q : 0u;
            uint32_t packed = nib << ((elem & 7u) << 2u);
            packed |= __shfl_xor_sync(0xffffffffu, packed, 1);
            packed |= __shfl_xor_sync(0xffffffffu, packed, 2);
            packed |= __shfl_xor_sync(0xffffffffu, packed, 4);

            if (g < stride_g16) {
                if (elem == 0u) {
                    q4_row[(g << 1u) + 0u] = packed;
                    sc_row[g]              = sc_bf16;
                } else if (elem == 8u) {
                    q4_row[(g << 1u) + 1u] = packed;
                }
            }
        }

        err_sq = w13b_warp_reduce_sum_f64(err_sq);
        w_sq   = w13b_warp_reduce_sum_f64(w_sq);
        wh_sq  = w13b_warp_reduce_sum_f64(wh_sq);

        if (lane == 0u) {
            const double err_l2 = w13b_sqrt_f64_exact(err_sq);
            const double w_l2   = w13b_sqrt_f64_exact(w_sq);
            const double wh_l2  = w13b_sqrt_f64_exact(wh_sq);
            /* Exact Higham Theorem 3.1 inner-product rounding bound + (1 + 1e-4) safety margin */
            const double higham = static_cast<double>(K) * 1.2e-7 * (w_l2 + wh_l2);
            const double bound  = (err_l2 + higham) * (1.0 + 1e-4) * (1.0 + 1e-6);
            d_eps_row[v] = static_cast<float>(bound);
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Stage 1a: Exact row L2 norm ||x_m||_2 in FP64 (rounded up with 1e-6 margin so UB never underestimates). */
__global__ __launch_bounds__(256, 4) void k_g16_x_norm(
    const float* __restrict__ d_x,       /* [M, K] */
    float*       __restrict__ d_x_norm,  /* [M] */
    uint32_t M, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ double s_sq[8];
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const float* xr = d_x + static_cast<size_t>(m) * K;
        double sq = 0.0;
        const bool vec4 = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);
        if (vec4) {
            const uint32_t k4 = K >> 2u;
            const float4* x4p = reinterpret_cast<const float4*>(xr);
            for (uint32_t i = tid; i < k4; i += 256u) {
                const float4 v = __ldg(x4p + i);
                const double a = static_cast<double>(v.x);
                const double b = static_cast<double>(v.y);
                const double c = static_cast<double>(v.z);
                const double d = static_cast<double>(v.w);
                sq += a * a + b * b + c * c + d * d;
            }
        } else {
            for (uint32_t i = tid; i < K; i += 256u) {
                const double a = static_cast<double>(xr[i]);
                sq += a * a;
            }
        }
        sq = w13b_warp_reduce_sum_f64(sq);
        if (lane == 0u) s_sq[warp] = sq;
        __syncthreads();
        if (warp == 0u) {
            double v = (lane < 8u) ? s_sq[lane] : 0.0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                v += w13b_shfl_xor_f64(v, off);
            }
            if (lane == 0u) {
                const double nrm = w13b_sqrt_f64_exact(v) * (1.0 + 1e-6);
                d_x_norm[m] = static_cast<float>(nrm);
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

template <uint32_t MB>
struct G16ScreenSmem {
    float   x[MB][132];
    float   red_val[MB][8];
    int32_t red_id[MB][8];
    float   lut[16];
};

template <>
struct G16ScreenSmem<64u> {
    union {
        struct {
            float x_t[128][65]; /* 33,280 B: bank-conflict-free write & read */
            float w[8][128];    /*  4,096 B: 8 warps x 128 decoded weights */
        } main;
        struct {
            float   val[8][64];
            int32_t id[8][64];
        } red;
    } u;
    float lut[16];
};

/* Stage 1b: Stream d_w_q4 + d_w_sc ONCE across M rows (MB in {1, 4, 8, 16, 64}).
 * Unpacks 4-bit codebook via bank-conflict-free SMEM LUT, writes d_approx[m, v] and
 * per-block max approx candidate (d_blk_val[m, blk], d_blk_id[m, blk]). */
template <uint32_t MB>
__global__ __launch_bounds__(256, 2) void k_g16_screen_bm(
    const uint32_t*      __restrict__ d_w_q4,    /* [V, stride_g16 * 2] */
    const __nv_bfloat16* __restrict__ d_w_sc,    /* [V, stride_g16] */
    const float*         __restrict__ d_x,       /* [M, K] */
    float*               __restrict__ d_approx,  /* [M, V] */
    float*               __restrict__ d_blk_val, /* [M, gridDim.x] */
    int32_t*             __restrict__ d_blk_id,  /* [M, gridDim.x] */
    uint32_t M, uint32_t V, uint32_t K, uint32_t stride_g16)
{
    BE_PDL_ENTRY();
    __shared__ G16ScreenSmem<MB> smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    w13b_init_g16_lut(smem.lut, tid);
    __syncthreads();

    const uint32_t v = blockIdx.x * 8u + warp;
    const bool valid_v = (v < V);
    const uint32_t v_safe = valid_v ? v : 0u;
    const uint32_t n_tiles = stride_g16 >> 3u; /* stride_g16 is multiple of 8 groups = 128 weights */

    const uint4* w_q4_u4 = reinterpret_cast<const uint4*>(
        d_w_q4 + static_cast<size_t>(v_safe) * (stride_g16 << 1u));
    const uint4* w_sc_u4 = reinterpret_cast<const uint4*>(
        d_w_sc + static_cast<size_t>(v_safe) * stride_g16);

    if constexpr (MB <= 16u) {
        const uint32_t m_cnt = (M < MB) ? M : MB;
        float acc[MB];
        #pragma unroll
        for (uint32_t u = 0u; u < MB; ++u) acc[u] = 0.0f;

        for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
            const uint32_t k0 = tile << 7u;
            /* Cooperatively load x[0..m_cnt-1, k0..k0+127] into SMEM */
            const uint32_t total_x = m_cnt << 7u;
            for (uint32_t idx = tid; idx < total_x; idx += 256u) {
                const uint32_t rm = idx >> 7u;
                const uint32_t kl = idx & 127u;
                const uint32_t kg = k0 + kl;
                smem.x[rm][kl] = (kg < K) ? __ldg(d_x + static_cast<size_t>(rm) * K + kg) : 0.0f;
            }
            __syncthreads();

            if (valid_v) {
                /* Streaming 128-bit L1::no_allocate loads: 4 uint4s of Q4 + 1 uint4 of BF16 scales */
                uint4 w4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 s4 = make_uint4(0u, 0u, 0u, 0u);
                if (lane < 4u) {
                    w4 = load_u4_l1_noalloc(w_q4_u4, (static_cast<size_t>(tile) << 2u) + lane);
                }
                if (lane == 0u) {
                    s4 = load_u4_l1_noalloc(w_sc_u4, tile);
                }

                const int src_lane = static_cast<int>(lane >> 3u);
                const uint32_t wx = __shfl_sync(0xffffffffu, w4.x, src_lane);
                const uint32_t wy = __shfl_sync(0xffffffffu, w4.y, src_lane);
                const uint32_t wz = __shfl_sync(0xffffffffu, w4.z, src_lane);
                const uint32_t ww = __shfl_sync(0xffffffffu, w4.w, src_lane);
                const uint32_t sub_w = (lane >> 1u) & 3u;
                const uint32_t word = (sub_w == 0u) ? wx : (sub_w == 1u) ? wy : (sub_w == 2u) ? wz : ww;
                const uint32_t h16  = ((lane & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);

                const uint32_t sx = __shfl_sync(0xffffffffu, s4.x, 0);
                const uint32_t sy = __shfl_sync(0xffffffffu, s4.y, 0);
                const uint32_t sz = __shfl_sync(0xffffffffu, s4.z, 0);
                const uint32_t sw = __shfl_sync(0xffffffffu, s4.w, 0);
                const uint32_t gl = lane >> 2u;
                const uint32_t sp = ((gl >> 1u) == 0u) ? sx : ((gl >> 1u) == 1u) ? sy
                                  : ((gl >> 1u) == 2u) ? sz : sw;
                const uint32_t sc_bits = ((gl & 1u) == 0u) ? (sp << 16u) : (sp & 0xFFFF0000u);
                const float sc = __uint_as_float(sc_bits);

                const float w0 = smem.lut[h16 & 0xFu]         * sc;
                const float w1 = smem.lut[(h16 >> 4u) & 0xFu] * sc;
                const float w2 = smem.lut[(h16 >> 8u) & 0xFu] * sc;
                const float w3 = smem.lut[(h16 >> 12u) & 0xFu] * sc;

                const uint32_t kl4 = lane << 2u;
                #pragma unroll
                for (uint32_t u = 0u; u < MB; ++u) {
                    if (u < m_cnt) {
                        const float4 xv = *reinterpret_cast<const float4*>(&smem.x[u][kl4]);
                        acc[u] = fmaf(w0, xv.x, acc[u]);
                        acc[u] = fmaf(w1, xv.y, acc[u]);
                        acc[u] = fmaf(w2, xv.z, acc[u]);
                        acc[u] = fmaf(w3, xv.w, acc[u]);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t u = 0u; u < MB; ++u) {
            float   bv = -3.402823466e+38f;
            int32_t bi = -1;
            if (u < m_cnt && valid_v) {
                const float sv = warp_reduce_sum(acc[u]);
                if (lane == 0u) {
                    d_approx[static_cast<size_t>(u) * V + v] = sv;
                    bv = sv;
                    bi = static_cast<int32_t>(v);
                }
            }
            if (lane == 0u) {
                smem.red_val[u][warp] = bv;
                smem.red_id[u][warp]  = bi;
            }
        }
        __syncthreads();

        if (tid < m_cnt) {
            float   bv = -3.402823466e+38f;
            int32_t bi = -1;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float   rv = smem.red_val[tid][w];
                const int32_t ri = smem.red_id[tid][w];
                if (ri >= 0 && (rv > bv || (rv == bv && (bi < 0 || ri < bi)))) {
                    bv = rv;
                    bi = ri;
                }
            }
            d_blk_val[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bv;
            d_blk_id[static_cast<size_t>(tid) * gridDim.x + blockIdx.x]  = bi;
        }
    } else {
        /* Large-batch specialization (17 <= M <= 64):
         * Each lane owns at most 2 batch rows (m0 = lane, m1 = lane + 32) -> only 2 float
         * accumulators per thread (0 spills!), streaming d_w_q4 + d_w_sc ONCE across all M rows. */
        const uint32_t m_cnt = (M < 64u) ? M : 64u;
        const bool has0 = (lane < m_cnt);
        const bool has1 = (lane + 32u < m_cnt);
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
            const uint32_t k0 = tile << 7u;
            const uint32_t total_x = m_cnt << 7u;
            for (uint32_t idx = tid; idx < total_x; idx += 256u) {
                const uint32_t rm = idx >> 7u;
                const uint32_t kl = idx & 127u;
                const uint32_t kg = k0 + kl;
                smem.u.main.x_t[kl][rm] = (kg < K)
                    ? __ldg(d_x + static_cast<size_t>(rm) * K + kg)
                    : 0.0f;
            }
            __syncthreads();

            if (valid_v) {
                uint4 w4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 s4 = make_uint4(0u, 0u, 0u, 0u);
                if (lane < 4u) {
                    w4 = load_u4_l1_noalloc(w_q4_u4, (static_cast<size_t>(tile) << 2u) + lane);
                }
                if (lane == 0u) {
                    s4 = load_u4_l1_noalloc(w_sc_u4, tile);
                }

                const int src_lane = static_cast<int>(lane >> 3u);
                const uint32_t wx = __shfl_sync(0xffffffffu, w4.x, src_lane);
                const uint32_t wy = __shfl_sync(0xffffffffu, w4.y, src_lane);
                const uint32_t wz = __shfl_sync(0xffffffffu, w4.z, src_lane);
                const uint32_t ww = __shfl_sync(0xffffffffu, w4.w, src_lane);
                const uint32_t sub_w = (lane >> 1u) & 3u;
                const uint32_t word = (sub_w == 0u) ? wx : (sub_w == 1u) ? wy : (sub_w == 2u) ? wz : ww;
                const uint32_t h16  = ((lane & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);

                const uint32_t sx = __shfl_sync(0xffffffffu, s4.x, 0);
                const uint32_t sy = __shfl_sync(0xffffffffu, s4.y, 0);
                const uint32_t sz = __shfl_sync(0xffffffffu, s4.z, 0);
                const uint32_t sw = __shfl_sync(0xffffffffu, s4.w, 0);
                const uint32_t gl = lane >> 2u;
                const uint32_t sp = ((gl >> 1u) == 0u) ? sx : ((gl >> 1u) == 1u) ? sy
                                  : ((gl >> 1u) == 2u) ? sz : sw;
                const uint32_t sc_bits = ((gl & 1u) == 0u) ? (sp << 16u) : (sp & 0xFFFF0000u);
                const float sc = __uint_as_float(sc_bits);

                const uint32_t kl4 = lane << 2u;
                smem.u.main.w[warp][kl4 + 0u] = smem.lut[h16 & 0xFu]          * sc;
                smem.u.main.w[warp][kl4 + 1u] = smem.lut[(h16 >> 4u) & 0xFu]  * sc;
                smem.u.main.w[warp][kl4 + 2u] = smem.lut[(h16 >> 8u) & 0xFu]  * sc;
                smem.u.main.w[warp][kl4 + 3u] = smem.lut[(h16 >> 12u) & 0xFu] * sc;
                __syncwarp();

                #pragma unroll 4
                for (uint32_t kl = 0u; kl < 128u; ++kl) {
                    const float wv = smem.u.main.w[warp][kl];
                    if (has0) acc0 = fmaf(wv, smem.u.main.x_t[kl][lane], acc0);
                    if (has1) acc1 = fmaf(wv, smem.u.main.x_t[kl][lane + 32u], acc1);
                }
            }
            __syncthreads();
        }

        if (valid_v) {
            if (has0) d_approx[static_cast<size_t>(lane) * V + v] = acc0;
            if (has1) d_approx[static_cast<size_t>(lane + 32u) * V + v] = acc1;
        }
        smem.u.red.val[warp][lane]       = (valid_v && has0) ? acc0 : -3.402823466e+38f;
        smem.u.red.id[warp][lane]        = (valid_v && has0) ? static_cast<int32_t>(v) : -1;
        smem.u.red.val[warp][lane + 32u] = (valid_v && has1) ? acc1 : -3.402823466e+38f;
        smem.u.red.id[warp][lane + 32u]  = (valid_v && has1) ? static_cast<int32_t>(v) : -1;
        __syncthreads();

        if (tid < m_cnt) {
            float   bv = -3.402823466e+38f;
            int32_t bi = -1;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float   rv = smem.u.red.val[w][tid];
                const int32_t ri = smem.u.red.id[w][tid];
                if (ri >= 0 && (rv > bv || (rv == bv && (bi < 0 || ri < bi)))) {
                    bv = rv;
                    bi = ri;
                }
            }
            d_blk_val[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bv;
            d_blk_id[static_cast<size_t>(tid) * gridDim.x + blockIdx.x]  = bi;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Stage 2a: Finalize anchor v_anchor = argmax(approx), reset candidate counters, evaluate
 * exact BF16 dot product on anchor -> certified lower bound d_lb[m] (4 B/row for TP exchange). */
__global__ __launch_bounds__(256, 4) void k_g16_eval_anchor(
    const __nv_bfloat16* __restrict__ d_w_bf16,     /* [V, K] */
    const float*         __restrict__ d_x,          /* [M, K] */
    const float*         __restrict__ d_blk_val,    /* [M, num_blks] */
    const int32_t*       __restrict__ d_blk_id,     /* [M, num_blks] */
    float*               __restrict__ d_lb,         /* [M] */
    float*               __restrict__ d_anchor_val, /* [M] */
    int32_t*             __restrict__ d_anchor_id,  /* [M] */
    uint32_t*            __restrict__ d_cand_cnt,   /* [M] */
    uint32_t*            __restrict__ d_overflow,   /* [M] */
    uint32_t M, uint32_t num_blks, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[8];
    __shared__ int32_t s_id[8];
    __shared__ int32_t s_anchor;

    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;

        const float*   bv_row = d_blk_val + static_cast<size_t>(m) * num_blks;
        const int32_t* bi_row = d_blk_id  + static_cast<size_t>(m) * num_blks;
        float   best_v = -3.402823466e+38f;
        int32_t best_i = -1;
        for (uint32_t i = tid; i < num_blks; i += 256u) {
            const float   rv = bv_row[i];
            const int32_t ri = bi_row[i];
            if (ri >= 0 && (rv > best_v || (rv == best_v && (best_i < 0 || ri < best_i)))) {
                best_v = rv;
                best_i = ri;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
            if (oi >= 0 && (ov > best_v || (ov == best_v && (best_i < 0 || oi < best_i)))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_val[warp] = best_v;
            s_id[warp]  = best_i;
        }
        __syncthreads();

        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
            int32_t wi = (lane < 8u) ? s_id[lane]  : -1;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, wv, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
                if (oi >= 0 && (ov > wv || (ov == wv && (wi < 0 || oi < wi)))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0u) {
                s_anchor       = (wi >= 0) ? wi : 0;
                d_anchor_id[m] = s_anchor;
                d_cand_cnt[m]  = 0u;
                d_overflow[m]  = 0u;
            }
        }
        __syncthreads();

        if (warp == 0u) {
            const float exact_v = g16_exact_bf16_dot_warp(
                d_w_bf16, d_x + static_cast<size_t>(m) * K,
                static_cast<uint32_t>(s_anchor), K, lane);
            if (lane == 0u) {
                d_lb[m] = exact_v;
                if (d_anchor_val != nullptr) d_anchor_val[m] = exact_v;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Stage 2b: Cauchy-Schwarz exact upper-bound filter across [0..V).
 * Keeps v iff d_approx[m, v] + d_eps_row[v] * d_x_norm[m] >= d_lb[m].
 * Streams d_eps_row[v] ONCE across all M <= 64 rows with warp-aggregated ballot compaction. */
__global__ __launch_bounds__(256, 4) void k_g16_filter_cands(
    const float* __restrict__ d_approx,   /* [M, V] */
    const float* __restrict__ d_eps_row,  /* [V] */
    const float* __restrict__ d_x_norm,   /* [M] */
    const float* __restrict__ d_lb,       /* [M] */
    int32_t*     __restrict__ d_cand_ids, /* [M, max_cands] */
    uint32_t*    __restrict__ d_cand_cnt, /* [M] */
    uint32_t*    __restrict__ d_overflow, /* [M] */
    uint32_t M, uint32_t V, uint32_t max_cands)
{
    BE_PDL_ENTRY();
    __shared__ float s_x_norm[64];
    __shared__ float s_lb[64];

    const uint32_t tid = threadIdx.x;
    const uint32_t m_cnt = (M < 64u) ? M : 64u;
    if (tid < m_cnt) {
        s_x_norm[tid] = d_x_norm[tid];
        s_lb[tid]     = d_lb[tid];
    }
    __syncthreads();

    const uint32_t v = blockIdx.x * 256u + tid;
    const bool active = (v < V);
    const uint32_t lane = tid & 31u;
    const float eps = active ? w13b_load_f32_l1_noalloc(d_eps_row, v) : 0.0f;

    for (uint32_t m = 0u; m < m_cnt; ++m) {
        bool keep = false;
        if (active) {
            const float ap = w13b_load_f32_l1_noalloc(d_approx, static_cast<size_t>(m) * V + v);
            const float ub = fmaf(eps, s_x_norm[m], ap);
            keep = (ub >= s_lb[m]);
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (mask != 0u) {
            const uint32_t cnt    = static_cast<uint32_t>(__popc(mask));
            const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
            uint32_t base = 0u;
            if (lane == leader) {
                base = atomicAdd(&d_cand_cnt[m], cnt);
            }
            base = __shfl_sync(0xffffffffu, base, static_cast<int>(leader));
            if (keep) {
                const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                const uint32_t pos  = base + rank;
                if (pos < max_cands) {
                    d_cand_ids[static_cast<size_t>(m) * max_cands + pos] = static_cast<int32_t>(v);
                } else {
                    d_overflow[m] = 1u;
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Stage 2c (Deterministic Overflow Fallback): When d_overflow[m] != 0, evaluates full V in
 * parallel across all blocks into d_blk_val/d_blk_id. Immediate O(1) no-op when overflow == 0. */
__global__ __launch_bounds__(256, 4) void k_g16_exact_overflow_blocks(
    const __nv_bfloat16* __restrict__ d_w_bf16,   /* [V, K] */
    const float*         __restrict__ d_x,        /* [M, K] */
    const uint32_t*      __restrict__ d_overflow, /* [M] */
    float*               __restrict__ d_blk_val,  /* [M, num_blks] */
    int32_t*             __restrict__ d_blk_id,   /* [M, num_blks] */
    uint32_t M, uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[8];
    __shared__ int32_t s_id[8];

    const uint32_t m = blockIdx.y;
    if (m < M && d_overflow[m] != 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t row  = blockIdx.x * 8u + warp;

        float   wv = -3.402823466e+38f;
        int32_t wi = -1;
        if (row < V) {
            const float val = g16_exact_bf16_dot_warp(
                d_w_bf16, d_x + static_cast<size_t>(m) * K, row, K, lane);
            if (lane == 0u) {
                wv = val;
                wi = static_cast<int32_t>(row);
            }
        }
        if (lane == 0u) {
            s_val[warp] = wv;
            s_id[warp]  = wi;
        }
        __syncthreads();

        if (warp == 0u) {
            float   bv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
            int32_t bi = (lane < 8u) ? s_id[lane]  : -1;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                d_blk_val[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = bv;
                d_blk_id[static_cast<size_t>(m) * gridDim.x + blockIdx.x]  = bi;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Stage 2d: Exact BF16 dot product verification on surviving shortlist (or overflow blocks) ->
 * mathematically 0-ULP exact argmax (d_best_val[m], d_best_id[m]). */
__global__ __launch_bounds__(256, 4) void k_g16_verify_survivors(
    const __nv_bfloat16* __restrict__ d_w_bf16,    /* [V, K] */
    const float*         __restrict__ d_x,         /* [M, K] */
    const float*         __restrict__ d_lb,        /* [M] */
    const int32_t*       __restrict__ d_anchor_id, /* [M] */
    const int32_t*       __restrict__ d_cand_ids,  /* [M, max_cands] */
    const uint32_t*      __restrict__ d_cand_cnt,  /* [M] */
    const uint32_t*      __restrict__ d_overflow,  /* [M] */
    const float*         __restrict__ d_blk_val,   /* [M, num_blks] */
    const int32_t*       __restrict__ d_blk_id,    /* [M, num_blks] */
    float*               __restrict__ d_best_val,  /* [M], optional */
    int32_t*             __restrict__ d_best_id,   /* [M], optional */
    uint32_t M, uint32_t num_blks, uint32_t K, uint32_t max_cands)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[8];
    __shared__ int32_t s_id[8];

    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const float* xr     = d_x + static_cast<size_t>(m) * K;

        const uint32_t ovf = d_overflow[m];
        const uint32_t raw_cnt = d_cand_cnt[m];
        const uint32_t cnt = (raw_cnt < max_cands) ? raw_cnt : max_cands;

        float   best_v = d_lb[m];
        int32_t best_i = d_anchor_id[m];

        if (ovf == 0u) {
            const int32_t* cids = d_cand_ids + static_cast<size_t>(m) * max_cands;
            for (uint32_t ci = warp; ci < cnt; ci += 8u) {
                const int32_t row = cids[ci];
                const float val = g16_exact_bf16_dot_warp(
                    d_w_bf16, xr, static_cast<uint32_t>(row), K, lane);
                if (lane == 0u) {
                    if (val > best_v || (val == best_v && (best_i < 0 || row < best_i))) {
                        best_v = val;
                        best_i = row;
                    }
                }
            }
        } else {
            const float*   bv_row = d_blk_val + static_cast<size_t>(m) * num_blks;
            const int32_t* bi_row = d_blk_id  + static_cast<size_t>(m) * num_blks;
            for (uint32_t bi = tid; bi < num_blks; bi += 256u) {
                const float   rv = bv_row[bi];
                const int32_t ri = bi_row[bi];
                if (ri >= 0 && (rv > best_v || (rv == best_v && (best_i < 0 || ri < best_i)))) {
                    best_v = rv;
                    best_i = ri;
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
                if (oi >= 0 && (ov > best_v || (ov == best_v && (best_i < 0 || oi < best_i)))) {
                    best_v = ov;
                    best_i = oi;
                }
            }
        }

        if (lane == 0u) {
            s_val[warp] = best_v;
            s_id[warp]  = best_i;
        }
        __syncthreads();

        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
            int32_t wi = (lane < 8u) ? s_id[lane]  : -1;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, wv, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
                if (oi >= 0 && (ov > wv || (ov == wv && (wi < 0 || oi < wi)))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0u) {
                if (d_best_val != nullptr) d_best_val[m] = wv;
                if (d_best_id  != nullptr) d_best_id[m]  = wi;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Self-contained GPU-resident 0-ULP Certified 4-Bit Group-16 LM Head (`M = 1..64`). */
struct SparkLmHeadG16 {
    static constexpr uint32_t kMaxM     = 64u;
    static constexpr uint32_t kMaxCands = 2048u;

    uint32_t V = 0u;
    uint32_t K = 0u;
    uint32_t stride_g16 = 0u;
    uint32_t scan_blks  = 0u;
    const __nv_bfloat16* d_w_bf16 = nullptr;

    /* Owned 4-bit Group-16 shadow + Higham Cauchy-Schwarz row L2 error bounds */
    uint32_t*      d_w_q4    = nullptr; /* [V, stride_g16 * 2] */
    __nv_bfloat16* d_w_sc    = nullptr; /* [V, stride_g16] */
    float*         d_eps_row = nullptr; /* [V] */

    /* Owned online scratch buffers (pre-allocated for M <= 64 -> CUDA-Graph safe) */
    float*    d_x_norm    = nullptr; /* [kMaxM] */
    float*    d_approx    = nullptr; /* [kMaxM, V] */
    float*    d_blk_val   = nullptr; /* [kMaxM, scan_blks] */
    int32_t*  d_blk_id    = nullptr; /* [kMaxM, scan_blks] */
    float*    d_lb         = nullptr; /* [kMaxM] — exposed 4 B/row for TP AllReduce-max */
    float*    d_anchor_val = nullptr; /* [kMaxM] — exact local anchor logit (immune to TP d_lb raise) */
    int32_t*  d_anchor_id  = nullptr; /* [kMaxM] */
    int32_t*  d_cand_ids   = nullptr; /* [kMaxM, kMaxCands] */
    uint32_t* d_cand_cnt   = nullptr; /* [kMaxM] */
    uint32_t* d_overflow   = nullptr; /* [kMaxM] */

    void destroy() {
        auto cf = [](auto*& p) { if (p != nullptr) { cudaFree(p); p = nullptr; } };
        cf(d_w_q4); cf(d_w_sc); cf(d_eps_row);
        cf(d_x_norm); cf(d_approx); cf(d_blk_val); cf(d_blk_id);
        cf(d_lb); cf(d_anchor_val); cf(d_anchor_id); cf(d_cand_ids); cf(d_cand_cnt); cf(d_overflow);
        V = K = stride_g16 = scan_blks = 0u;
        d_w_bf16 = nullptr;
    }

    cudaError_t build_bf16(
        const __nv_bfloat16* d_w, uint32_t vocab, uint32_t hidden,
        cudaStream_t stream = nullptr)
    {
        destroy();
        if (d_w == nullptr || vocab == 0u || hidden == 0u || (hidden & 15u) != 0u) {
            return cudaErrorInvalidValue;
        }
        d_w_bf16   = d_w;
        V          = vocab;
        K          = hidden;
        const uint32_t n_g16 = hidden >> 4u;
        stride_g16 = (n_g16 + 7u) & ~7u; /* Multiple of 8 groups = 128 weights for 16B alignment */
        scan_blks  = (vocab + 7u) >> 3u;

        auto alloc = [](auto** ptr, size_t count) -> cudaError_t {
            return cudaMalloc(ptr, count * sizeof(**ptr));
        };
        cudaError_t err = cudaSuccess;
        if ((err = alloc(&d_w_q4,      static_cast<size_t>(V) * (stride_g16 << 1u))) != cudaSuccess) goto fail;
        if ((err = alloc(&d_w_sc,      static_cast<size_t>(V) * stride_g16))         != cudaSuccess) goto fail;
        if ((err = alloc(&d_eps_row,   V))                                           != cudaSuccess) goto fail;
        if ((err = alloc(&d_x_norm,    kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_approx,    static_cast<size_t>(kMaxM) * V))              != cudaSuccess) goto fail;
        if ((err = alloc(&d_blk_val,   static_cast<size_t>(kMaxM) * scan_blks))      != cudaSuccess) goto fail;
        if ((err = alloc(&d_blk_id,    static_cast<size_t>(kMaxM) * scan_blks))      != cudaSuccess) goto fail;
        if ((err = alloc(&d_lb,         kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_anchor_val, kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_anchor_id,  kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_cand_ids,  static_cast<size_t>(kMaxM) * kMaxCands))      != cudaSuccess) goto fail;
        if ((err = alloc(&d_cand_cnt,  kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_overflow,  kMaxM))                                       != cudaSuccess) goto fail;

        k_g16_build_bf16<<<dim3(scan_blks), dim3(256u), 0, stream>>>(
            d_w_bf16, d_w_q4, d_w_sc, d_eps_row, V, K, stride_g16);
        err = cudaGetLastError();
        if (err != cudaSuccess) goto fail;
        return cudaSuccess;
    fail:
        destroy();
        return err;
    }

    /* Stage 1 + Anchor: computes d_x_norm[M], d_approx[M, V], d_anchor_id[M], and exact d_lb[M].
     * Multi-rank TP callers may AllReduce-max d_lb[0..M-1] (4 B/row) before calling stage2! */
    cudaError_t run_stage1_anchor(
        const float* d_x, uint32_t M,
        cudaStream_t stream = nullptr, bool enable_pdl = true) const
    {
        if (d_w_bf16 == nullptr || d_x == nullptr || M == 0u || M > kMaxM) {
            return cudaErrorInvalidValue;
        }
        cudaError_t err = be_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
            k_g16_x_norm, d_x, d_x_norm, M, K);
        if (err != cudaSuccess) return err;

        if (M == 1u) {
            err = be_launch_pdl(stream, dim3(scan_blks), dim3(256u), 0, enable_pdl,
                k_g16_screen_bm<1u>, d_w_q4, d_w_sc, d_x, d_approx, d_blk_val, d_blk_id, M, V, K, stride_g16);
        } else if (M <= 4u) {
            err = be_launch_pdl(stream, dim3(scan_blks), dim3(256u), 0, enable_pdl,
                k_g16_screen_bm<4u>, d_w_q4, d_w_sc, d_x, d_approx, d_blk_val, d_blk_id, M, V, K, stride_g16);
        } else if (M <= 8u) {
            err = be_launch_pdl(stream, dim3(scan_blks), dim3(256u), 0, enable_pdl,
                k_g16_screen_bm<8u>, d_w_q4, d_w_sc, d_x, d_approx, d_blk_val, d_blk_id, M, V, K, stride_g16);
        } else if (M <= 16u) {
            err = be_launch_pdl(stream, dim3(scan_blks), dim3(256u), 0, enable_pdl,
                k_g16_screen_bm<16u>, d_w_q4, d_w_sc, d_x, d_approx, d_blk_val, d_blk_id, M, V, K, stride_g16);
        } else {
            err = be_launch_pdl(stream, dim3(scan_blks), dim3(256u), 0, enable_pdl,
                k_g16_screen_bm<64u>, d_w_q4, d_w_sc, d_x, d_approx, d_blk_val, d_blk_id, M, V, K, stride_g16);
        }
        if (err != cudaSuccess) return err;

        return be_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
            k_g16_eval_anchor, d_w_bf16, d_x, d_blk_val, d_blk_id,
            d_lb, d_anchor_val, d_anchor_id, d_cand_cnt, d_overflow, M, scan_blks, K);
    }

    /* Stage 2: Exact bound pruning + shortlist verification -> 0-ULP exact (d_best_val, d_best_id). */
    cudaError_t run_stage2_verify(
        const float* d_x, uint32_t M,
        int32_t* d_best_id, float* d_best_val = nullptr,
        cudaStream_t stream = nullptr, bool enable_pdl = true) const
    {
        if (d_w_bf16 == nullptr || d_x == nullptr || M == 0u || M > kMaxM ||
            (d_best_id == nullptr && d_best_val == nullptr)) {
            return cudaErrorInvalidValue;
        }
        cudaError_t err = be_launch_pdl(stream, dim3((V + 255u) >> 8u), dim3(256u), 0, enable_pdl,
            k_g16_filter_cands, d_approx, d_eps_row, d_x_norm, d_lb,
            d_cand_ids, d_cand_cnt, d_overflow, M, V, kMaxCands);
        if (err != cudaSuccess) return err;

        err = be_launch_pdl(stream, dim3(scan_blks, M), dim3(256u), 0, enable_pdl,
            k_g16_exact_overflow_blocks, d_w_bf16, d_x, d_overflow,
            d_blk_val, d_blk_id, M, V, K);
        if (err != cudaSuccess) return err;

        return be_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
            k_g16_verify_survivors, d_w_bf16, d_x, d_anchor_val, d_anchor_id,
            d_cand_ids, d_cand_cnt, d_overflow, d_blk_val, d_blk_id,
            d_best_val, d_best_id, M, scan_blks, K, kMaxCands);
    }

    /* Full 100% GPU-resident 2-stage certified exact argmax (M = 1..64, zero host syncs). */
    cudaError_t run_argmax(
        const float* d_x, uint32_t M,
        int32_t* d_best_id, float* d_best_val = nullptr,
        cudaStream_t stream = nullptr, bool enable_pdl = true) const
    {
        cudaError_t err = run_stage1_anchor(d_x, M, stream, enable_pdl);
        if (err != cudaSuccess) return err;
        return run_stage2_verify(d_x, M, d_best_id, d_best_val, stream, enable_pdl);
    }
};

/* ============================================================================
 * B. Shared-Gumbel Zero-Penalty Constrained Decoding
 *    Exact deterministic FP64 Philox4x32 Gumbel-Max (`g_v = -log(-log(u_v))`)
 *    with O(1) 1-warp fast-path verification and rare masked full-vocab fallback.
 * ============================================================================ */

/* Zero-stack, zero-LUT exact IEEE-754 FP64 natural logarithm on positive normal doubles.
 * Matches std::log to <= 0.6 ULP and is 100% bit-identical across CPU and GPU (0 stack, 0 STL/LDL). */
__host__ __device__ __forceinline__ double w13b_log_f64_zerostack(double x) {
    uint64_t bits = 0ULL;
#if defined(__CUDA_ARCH__)
    bits = static_cast<uint64_t>(__double_as_longlong(x));
#else
    std::memcpy(&bits, &x, sizeof(uint64_t));
#endif
    int32_t e = static_cast<int32_t>((bits >> 52u) & 0x7FFULL) - 1023;
    uint64_t m_bits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    /* Fold m into [sqrt(0.5), sqrt(2)] using sqrt(2) = 0x3FF6A09E667F3BCD */
    if (m_bits >= 0x3FF6A09E667F3BCDULL) {
        m_bits -= 0x0010000000000000ULL;
        e += 1;
    }
    double m = 0.0;
#if defined(__CUDA_ARCH__)
    m = __longlong_as_double(static_cast<long long>(m_bits));
#else
    std::memcpy(&m, &m_bits, sizeof(double));
#endif
    /* s = (m - 1) / (m + 1), |s| <= 0.171573, s^2 <= 0.029437 -> 2*s^21/21 < 8e-18 (< 0.08 ULP) */
    const double s  = (m - 1.0) / (m + 1.0);
    const double s2 = s * s;
    double p = 1.0 / 19.0;
    p = fma(p, s2, 1.0 / 17.0);
    p = fma(p, s2, 1.0 / 15.0);
    p = fma(p, s2, 1.0 / 13.0);
    p = fma(p, s2, 1.0 / 11.0);
    p = fma(p, s2, 1.0 /  9.0);
    p = fma(p, s2, 1.0 /  7.0);
    p = fma(p, s2, 1.0 /  5.0);
    p = fma(p, s2, 1.0 /  3.0);
    const double log_m = fma(2.0 * s * s2, p, 2.0 * s);
    const double ed    = static_cast<double>(e);
    constexpr double kLn2Hi = 0x1.62e42fefa39efp-1;
    constexpr double kLn2Lo = 0x1.abc9e3b39803fp-56;
    return fma(ed, kLn2Hi, fma(ed, kLn2Lo, log_m));
}

/* Exact deterministic Philox4x32-10 PRNG -> uniform FP64 u in [2^-53, 1 - 2^-53] strictly in (0, 1)
 * -> exact Gumbel-Max noise g_v = -log(-log(u_v)) in FP64 (100% CPU == GPU bit-identical). */
__host__ __device__ __forceinline__ double philox4x32_gumbel_f64(
    uint64_t seed, uint64_t step, uint32_t row, uint32_t vocab_id)
{
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    uint32_t c0 = vocab_id;
    uint32_t c1 = row;
    uint32_t c2 = static_cast<uint32_t>(step & 0xFFFFFFFFULL);
    uint32_t c3 = static_cast<uint32_t>(step >> 32u);
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1  = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }

    /* 52 uniform random bits: (r52 + 0.5) * 2^-52 is EXACT in FP64 in [2^-53, 1 - 2^-53] */
    const uint64_t r52 = ((static_cast<uint64_t>(c0) << 20u) ^ (static_cast<uint64_t>(c1) >> 12u))
                         & ((1ULL << 52u) - 1ULL);
    const double u = (static_cast<double>(r52) + 0.5) * 0x1.0p-52;
    const double neg_log_u = -w13b_log_f64_zerostack(u);
    return -w13b_log_f64_zerostack(neg_log_u);
}

__host__ __device__ __forceinline__ double shared_gumbel_score_f64(
    float logit, double inv_temp, bool use_noise,
    uint64_t seed, uint64_t step, uint32_t row, uint32_t vocab_id)
{
    if (!use_noise) {
        return static_cast<double>(logit);
    }
    const double g = philox4x32_gumbel_f64(seed, step, row, vocab_id);
    return fma(static_cast<double>(logit), inv_temp, g);
}

/* Helper: computes exact unconstrained winner v* = argmax_v (z_v / T + g_v) across [0..V). */
__global__ __launch_bounds__(256, 2) void k_shared_gumbel_unconstrained_argmax(
    const float* __restrict__ d_logits,    /* [M, V] */
    int32_t*     __restrict__ d_best_id,   /* [M] */
    double*      __restrict__ d_best_score,/* [M], optional */
    uint32_t M, uint32_t V, float temperature, uint64_t seed, uint64_t step)
{
    BE_PDL_ENTRY();
    __shared__ double  s_val[8];
    __shared__ int32_t s_id[8];

    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const bool   use_noise = (temperature > 0.0f);
        const double inv_temp  = use_noise ? (1.0 / static_cast<double>(temperature)) : 1.0;

        const float* z_row = d_logits + static_cast<size_t>(m) * V;
        double  best_s = -1.7976931348623157e+308;
        int32_t best_i = -1;

        for (uint32_t v = tid; v < V; v += 256u) {
            const float  zv = w13b_load_f32_l1_noalloc(z_row, v);
            const double sv = shared_gumbel_score_f64(zv, inv_temp, use_noise, seed, step, m, v);
            if (best_i < 0 || sv > best_s || (sv == best_s && static_cast<int32_t>(v) < best_i)) {
                best_s = sv;
                best_i = static_cast<int32_t>(v);
            }
        }

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const double  os = w13b_shfl_xor_f64(best_s, mask);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
            if (oi >= 0 && (best_i < 0 || os > best_s || (os == best_s && oi < best_i))) {
                best_s = os;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_val[warp] = best_s;
            s_id[warp]  = best_i;
        }
        __syncthreads();

        if (warp == 0u) {
            double  ws = (lane < 8u) ? s_val[lane] : -1.7976931348623157e+308;
            int32_t wi = (lane < 8u) ? s_id[lane]  : -1;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const double  os = w13b_shfl_xor_f64(ws, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
                if (oi >= 0 && (wi < 0 || os > ws || (os == ws && oi < wi))) {
                    ws = os;
                    wi = oi;
                }
            }
            if (lane == 0u) {
                d_best_id[m] = wi;
                if (d_best_score != nullptr) d_best_score[m] = ws;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Fast Path Theorem O(1) 1-warp verifier:
 * Given unconstrained exact winner v* = d_unconstrained_id[m] and bitmask d_fsm_mask[m, ceil(V/32)],
 * if bit v* is set, commits v* immediately in O(1) with ZERO vocab scan (TVD = 0, 0-ULP exact!).
 * Otherwise marks d_need_fallback[m] = 1 so k_shared_gumbel_masked_fallback resolves row m. */
__global__ __launch_bounds__(32, 8) void k_shared_gumbel_fast_verify(
    const int32_t*  __restrict__ d_unconstrained_id,    /* [M] */
    const double*   __restrict__ d_unconstrained_score, /* [M], optional */
    const uint32_t* __restrict__ d_fsm_mask,            /* [M, mask_words] */
    int32_t*        __restrict__ d_out_token,           /* [M] */
    double*         __restrict__ d_out_score,           /* [M], optional */
    uint32_t*       __restrict__ d_need_fallback,       /* [M] */
    uint32_t*       __restrict__ d_fast_hits,           /* [1] optional telemetry */
    uint32_t*       __restrict__ d_fast_misses,         /* [1] optional telemetry */
    uint32_t M, uint32_t V, uint32_t mask_words)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x * 32u + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;

    bool is_hit  = false;
    bool is_miss = false;
    if (m < M) {
        const int32_t v_star = d_unconstrained_id[m];
        bool allowed = false;
        if (v_star >= 0 && static_cast<uint32_t>(v_star) < V) {
            const uint32_t uv = static_cast<uint32_t>(v_star);
            const uint32_t word = d_fsm_mask[static_cast<size_t>(m) * mask_words + (uv >> 5u)];
            allowed = (((word >> (uv & 31u)) & 1u) != 0u);
        }
        if (allowed) {
            d_out_token[m]     = v_star;
            if (d_out_score != nullptr && d_unconstrained_score != nullptr) {
                d_out_score[m] = d_unconstrained_score[m];
            }
            d_need_fallback[m] = 0u;
            is_hit             = true;
        } else {
            d_need_fallback[m] = 1u;
            is_miss            = true;
        }
    }

    const uint32_t hit_mask  = __ballot_sync(0xffffffffu, is_hit);
    const uint32_t miss_mask = __ballot_sync(0xffffffffu, is_miss);
    if (lane == 0u) {
        if (d_fast_hits != nullptr && hit_mask != 0u) {
            atomicAdd(d_fast_hits, static_cast<uint32_t>(__popc(hit_mask)));
        }
        if (d_fast_misses != nullptr && miss_mask != 0u) {
            atomicAdd(d_fast_misses, static_cast<uint32_t>(__popc(miss_mask)));
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Rare Masked Fallback (invoked only for rows where d_need_fallback[m] != 0; O(1) no-op on hits!).
 * Evaluates exact constrained argmax over allowed tokens using identical FP64 Philox4x32 Gumbel noise. */
__global__ __launch_bounds__(256, 2) void k_shared_gumbel_masked_fallback(
    const float*    __restrict__ d_logits,        /* [M, V] */
    const uint32_t* __restrict__ d_fsm_mask,      /* [M, mask_words] */
    const uint32_t* __restrict__ d_need_fallback, /* [M] */
    int32_t*        __restrict__ d_out_token,     /* [M] */
    double*         __restrict__ d_out_score,     /* [M], optional */
    uint32_t M, uint32_t V, uint32_t mask_words,
    float temperature, uint64_t seed, uint64_t step)
{
    BE_PDL_ENTRY();
    __shared__ double  s_val[8];
    __shared__ int32_t s_id[8];

    const uint32_t m = blockIdx.x;
    if (m < M && d_need_fallback[m] != 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const bool   use_noise = (temperature > 0.0f);
        const double inv_temp  = use_noise ? (1.0 / static_cast<double>(temperature)) : 1.0;

        const float*    z_row = d_logits   + static_cast<size_t>(m) * V;
        const uint32_t* m_row = d_fsm_mask + static_cast<size_t>(m) * mask_words;

        double  best_s = -1.7976931348623157e+308;
        int32_t best_i = -1;

        for (uint32_t v = tid; v < V; v += 256u) {
            const uint32_t word = __ldg(m_row + (v >> 5u));
            if (((word >> (v & 31u)) & 1u) != 0u) {
                const float  zv = w13b_load_f32_l1_noalloc(z_row, v);
                const double sv = shared_gumbel_score_f64(zv, inv_temp, use_noise, seed, step, m, v);
                if (best_i < 0 || sv > best_s || (sv == best_s && static_cast<int32_t>(v) < best_i)) {
                    best_s = sv;
                    best_i = static_cast<int32_t>(v);
                }
            }
        }

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const double  os = w13b_shfl_xor_f64(best_s, mask);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
            if (oi >= 0 && (best_i < 0 || os > best_s || (os == best_s && oi < best_i))) {
                best_s = os;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_val[warp] = best_s;
            s_id[warp]  = best_i;
        }
        __syncthreads();

        if (warp == 0u) {
            double  ws = (lane < 8u) ? s_val[lane] : -1.7976931348623157e+308;
            int32_t wi = (lane < 8u) ? s_id[lane]  : -1;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const double  os = w13b_shfl_xor_f64(ws, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
                if (oi >= 0 && (wi < 0 || os > ws || (os == ws && oi < wi))) {
                    ws = os;
                    wi = oi;
                }
            }
            if (lane == 0u) {
                d_out_token[m] = wi;
                if (d_out_score != nullptr) d_out_score[m] = ws;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Convenience host launcher for the 2-stage Shared-Gumbel constrained decoding pipeline. */
inline cudaError_t launch_shared_gumbel_constrained(
    const float*    d_logits,
    const int32_t*  d_unconstrained_id,
    const double*   d_unconstrained_score,
    const uint32_t* d_fsm_mask,
    uint32_t*       d_need_fallback,
    int32_t*        d_out_token,
    double*         d_out_score,
    uint32_t*       d_fast_hits,
    uint32_t*       d_fast_misses,
    uint32_t M, uint32_t V,
    float temperature, uint64_t seed, uint64_t step,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || V == 0u || !d_logits || !d_unconstrained_id || !d_fsm_mask ||
        !d_need_fallback || !d_out_token) {
        return cudaErrorInvalidValue;
    }
    const uint32_t mask_words = (V + 31u) >> 5u;
    cudaError_t err = be_launch_pdl(stream, dim3((M + 31u) >> 5u), dim3(32u), 0, enable_pdl,
        k_shared_gumbel_fast_verify,
        d_unconstrained_id, d_unconstrained_score, d_fsm_mask,
        d_out_token, d_out_score, d_need_fallback, d_fast_hits, d_fast_misses,
        M, V, mask_words);
    if (err != cudaSuccess) return err;

    return be_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
        k_shared_gumbel_masked_fallback,
        d_logits, d_fsm_mask, d_need_fallback, d_out_token, d_out_score,
        M, V, mask_words, temperature, seed, step);
}

/* ============================================================================
 * C. Atomic-Free Deterministic Two-Stage `WIDE_CSR` MoE Router (`M <= 512`, `E <= 512`)
 *    Eliminates global atomic scatter non-determinism -> canonical ascending row_idx order.
 * ============================================================================ */

inline constexpr uint32_t kWideCsrMaxM        = 512u;
inline constexpr uint32_t kWideCsrMaxE        = 512u;
inline constexpr uint32_t kWideCsrMaxWords    = 8u;   /* (512 + 63) / 64 */
inline constexpr uint32_t kWideCsrSmemTopKCap = 16u;

/* Stage 1: Atomic-free bitmask builder.
 * Grid = ((E + 63) / 64, W), Block = 64.
 * Each thread exclusively owns one (e, w) 64-bit word -> ZERO atomics, ZERO races!
 * Cooperative SMEM cache of the 64-row top_ids tile gives 0-bank-conflict broadcast reads. */
__global__ __launch_bounds__(64, 8) void k_wide_csr_build_bitmask(
    const int32_t* __restrict__ d_top_ids,  /* [M, top_k] (distinct experts per row) */
    uint64_t*      __restrict__ d_bitmask,  /* [E, W], W = (M + 63) / 64 */
    uint32_t M, uint32_t E, uint32_t top_k, uint32_t W)
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_top[64u * kWideCsrSmemTopKCap];

    const uint32_t tid   = threadIdx.x;
    const uint32_t e     = blockIdx.x * 64u + tid;
    const uint32_t w     = blockIdx.y;
    const uint32_t m0    = w << 6u;
    const uint32_t r_cnt = (m0 < M) ? (((M - m0) < 64u) ? (M - m0) : 64u) : 0u;

    const bool use_smem = (top_k <= kWideCsrSmemTopKCap);
    if (use_smem && r_cnt > 0u) {
        const uint32_t total = r_cnt * top_k;
        const int32_t* base = d_top_ids + static_cast<size_t>(m0) * top_k;
        for (uint32_t idx = tid; idx < total; idx += 64u) {
            s_top[idx] = __ldg(base + idx);
        }
    }
    __syncthreads();

    if (e < E && w < W) {
        const int32_t target = static_cast<int32_t>(e);
        uint64_t mask = 0ULL;
        if (use_smem) {
            for (uint32_t r = 0u; r < r_cnt; ++r) {
                const uint32_t row_off = r * top_k;
                bool hit = false;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    if (s_top[row_off + k] == target) {
                        hit = true;
                    }
                }
                if (hit) {
                    mask |= (1ULL << r);
                }
            }
        } else {
            for (uint32_t r = 0u; r < r_cnt; ++r) {
                const int32_t* tr = d_top_ids + static_cast<size_t>(m0 + r) * top_k;
                bool hit = false;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    if (__ldg(tr + k) == target) {
                        hit = true;
                    }
                }
                if (hit) {
                    mask |= (1ULL << r);
                }
            }
        }
        d_bitmask[static_cast<size_t>(e) * W + w] = mask;
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Stage 2: Atomic-free exact popcount prefix sum + warp-parallel __popcll mask-rank scatter.
 * Grid = 1, Block = 512 (16 warps, supports E <= 512, M <= 512).
 * Outputs:
 *   - d_offsets[0..E]         : exact exclusive prefix sum (d_offsets[E] == total active pairs)
 *   - d_csr_rows[0..total-1]  : strictly ascending row_idx within every expert e
 *   - d_csr_slots[0..total-1] : matching top-k slot index in [0..top_k-1] */
__global__ __launch_bounds__(512, 2) void k_wide_csr_prefix_scatter(
    const uint64_t* __restrict__ d_bitmask,   /* [E, W] */
    const int32_t*  __restrict__ d_top_ids,   /* [M, top_k] */
    uint32_t*       __restrict__ d_offsets,   /* [E + 1] */
    int32_t*        __restrict__ d_csr_rows,  /* [M * top_k] */
    int32_t*        __restrict__ d_csr_slots, /* [M * top_k] */
    uint32_t M, uint32_t E, uint32_t top_k, uint32_t W)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_warp_base[16];
    __shared__ uint32_t s_offsets[kWideCsrMaxE];
    __shared__ uint32_t s_counts[kWideCsrMaxE];
    __shared__ uint32_t s_total;
    __shared__ int32_t  s_top_all[kWideCsrMaxM * 8u]; /* 16 KiB cache when M * top_k <= 4096 */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (E > 0u && E <= kWideCsrMaxE) {
        const uint32_t total_pairs = M * top_k;
        const bool cache_top = (total_pairs <= (kWideCsrMaxM * 8u));
        if (cache_top) {
            for (uint32_t idx = tid; idx < total_pairs; idx += 512u) {
                s_top_all[idx] = __ldg(d_top_ids + idx);
            }
        }

        /* Step 1: Per-expert exact popcount via __popcll */
        uint32_t cnt = 0u;
        if (tid < E) {
            const uint64_t* bm_row = d_bitmask + static_cast<size_t>(tid) * W;
            for (uint32_t w = 0u; w < W; ++w) {
                cnt += static_cast<uint32_t>(__popcll(bm_row[w]));
            }
        }

        /* Step 2: Exact exclusive prefix sum across 512 threads (16 warps) */
        uint32_t w_inc = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= static_cast<uint32_t>(off)) w_inc += prev;
        }
        if (lane == 31u) {
            s_warp_tot[warp] = w_inc;
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t v = (lane < 16u) ? s_warp_tot[lane] : 0u;
            uint32_t inc = v;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= static_cast<uint32_t>(off)) inc += prev;
            }
            if (lane < 16u) {
                s_warp_base[lane] = inc - v;
            }
            if (lane == 15u) {
                s_total = inc;
            }
        }
        __syncthreads();

        if (tid < E) {
            const uint32_t ex_off = s_warp_base[warp] + (w_inc - cnt);
            s_offsets[tid] = ex_off;
            s_counts[tid]  = cnt;
            d_offsets[tid] = ex_off;
        }
        if (tid == 0u) {
            d_offsets[E] = s_total;
        }
        __syncthreads();

        /* Step 3: Warp-parallel atomic-free __popcll mask-rank scatter in strictly ascending row order */
        for (uint32_t e = warp; e < E; e += 16u) {
            if (s_counts[e] == 0u) continue;
            uint32_t off = s_offsets[e];
            const int32_t target = static_cast<int32_t>(e);
            const uint64_t* bm_row = d_bitmask + static_cast<size_t>(e) * W;

            for (uint32_t w = 0u; w < W; ++w) {
                const uint64_t mask = bm_row[w];
                if (mask == 0ULL) continue;

                /* Low 32 bits: rows [64*w .. 64*w + 31] */
                const uint32_t b_lo = lane;
                if (((mask >> b_lo) & 1ULL) != 0ULL) {
                    const uint32_t rank = static_cast<uint32_t>(__popcll(mask & ((1ULL << b_lo) - 1ULL)));
                    const uint32_t row  = (w << 6u) + b_lo;
                    int32_t slot = 0;
                    if (cache_top) {
                        const uint32_t base = row * top_k;
                        for (uint32_t k = 0u; k < top_k; ++k) {
                            if (s_top_all[base + k] == target) {
                                slot = static_cast<int32_t>(k);
                                break;
                            }
                        }
                    } else {
                        const int32_t* tr = d_top_ids + static_cast<size_t>(row) * top_k;
                        for (uint32_t k = 0u; k < top_k; ++k) {
                            if (__ldg(tr + k) == target) {
                                slot = static_cast<int32_t>(k);
                                break;
                            }
                        }
                    }
                    d_csr_rows[off + rank]  = static_cast<int32_t>(row);
                    d_csr_slots[off + rank] = slot;
                }

                /* High 32 bits: rows [64*w + 32 .. 64*w + 63] */
                const uint32_t b_hi = 32u + lane;
                if (((mask >> b_hi) & 1ULL) != 0ULL) {
                    const uint32_t rank = static_cast<uint32_t>(__popcll(mask & ((1ULL << b_hi) - 1ULL)));
                    const uint32_t row  = (w << 6u) + b_hi;
                    int32_t slot = 0;
                    if (cache_top) {
                        const uint32_t base = row * top_k;
                        for (uint32_t k = 0u; k < top_k; ++k) {
                            if (s_top_all[base + k] == target) {
                                slot = static_cast<int32_t>(k);
                                break;
                            }
                        }
                    } else {
                        const int32_t* tr = d_top_ids + static_cast<size_t>(row) * top_k;
                        for (uint32_t k = 0u; k < top_k; ++k) {
                            if (__ldg(tr + k) == target) {
                                slot = static_cast<int32_t>(k);
                                break;
                            }
                        }
                    }
                    d_csr_rows[off + rank]  = static_cast<int32_t>(row);
                    d_csr_slots[off + rank] = slot;
                }

                off += static_cast<uint32_t>(__popcll(mask));
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

inline cudaError_t launch_wide_csr(
    const int32_t* d_top_ids,
    uint64_t*      d_bitmask,
    uint32_t*      d_offsets,
    int32_t*       d_csr_rows,
    int32_t*       d_csr_slots,
    uint32_t M, uint32_t E, uint32_t top_k,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || M > kWideCsrMaxM || E == 0u || E > kWideCsrMaxE || top_k == 0u ||
        !d_top_ids || !d_bitmask || !d_offsets || !d_csr_rows || !d_csr_slots) {
        return cudaErrorInvalidValue;
    }
    const uint32_t W = (M + 63u) >> 6u;
    const dim3 grid1((E + 63u) >> 6u, W);
    cudaError_t err = be_launch_pdl(stream, grid1, dim3(64u), 0, enable_pdl,
        k_wide_csr_build_bitmask, d_top_ids, d_bitmask, M, E, top_k, W);
    if (err != cudaSuccess) return err;

    return be_launch_pdl(stream, dim3(1u), dim3(512u), 0, enable_pdl,
        k_wide_csr_prefix_scatter, d_bitmask, d_top_ids, d_offsets, d_csr_rows, d_csr_slots,
        M, E, top_k, W);
}

/* ============================================================================
 * D. Two-Pass Linear Stable-Radix `W2_GROUP` Prefill Row Sorter
 *    Computes expert histogram freq[0..E-1], derives each token's deterministic
 *    (rarest_active_expert, second_rarest_active_expert) key (ties broken by smaller expert ID),
 *    and performs 2 strictly stable linear counting passes (second_rarest then rarest).
 * ============================================================================ */

inline constexpr uint32_t kW2GroupMaxE = 2048u;

/* Stage 1: Build expert frequency histogram freq[0..E-1] and packed keys
 * d_keys[m] = (rarest << 16) | second_rarest (Grid = 1, Block = 256, E <= 2048). */
__global__ __launch_bounds__(256, 4) void k_w2_group_build_keys(
    const int32_t* __restrict__ d_top_ids, /* [M, top_k] */
    uint32_t*      __restrict__ d_freq,    /* [E], optional output */
    uint32_t*      __restrict__ d_keys,    /* [M]: (rarest << 16) | second_rarest */
    uint32_t M, uint32_t E, uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_freq[kW2GroupMaxE];

    const uint32_t tid = threadIdx.x;
    if (E > 0u && E <= kW2GroupMaxE) {
        for (uint32_t e = tid; e < E; e += 256u) {
            s_freq[e] = 0u;
        }
        __syncthreads();

        const size_t total = static_cast<size_t>(M) * top_k;
        for (size_t idx = tid; idx < total; idx += 256u) {
            const int32_t e = __ldg(d_top_ids + idx);
            if (e >= 0 && static_cast<uint32_t>(e) < E) {
                atomicAdd(&s_freq[static_cast<uint32_t>(e)], 1u);
            }
        }
        __syncthreads();

        if (d_freq != nullptr) {
            for (uint32_t e = tid; e < E; e += 256u) {
                d_freq[e] = s_freq[e];
            }
        }

        for (uint32_t m = tid; m < M; m += 256u) {
            const int32_t* row_e = d_top_ids + static_cast<size_t>(m) * top_k;
            uint32_t f1 = 0xFFFFFFFFu;
            uint32_t e1 = E;
            uint32_t f2 = 0xFFFFFFFFu;
            uint32_t e2 = E;

            for (uint32_t k = 0u; k < top_k; ++k) {
                const int32_t raw = __ldg(row_e + k);
                if (raw < 0 || static_cast<uint32_t>(raw) >= E) continue;
                const uint32_t e = static_cast<uint32_t>(raw);
                const uint32_t f = s_freq[e];
                if (f < f1 || (f == f1 && e < e1)) {
                    f2 = f1; e2 = e1;
                    f1 = f;  e1 = e;
                } else if (f < f2 || (f == f2 && e < e2)) {
                    f2 = f;  e2 = e;
                }
            }
            const uint32_t rarest        = (e1 < E) ? e1 : 0u;
            const uint32_t second_rarest = (e2 < E) ? e2 : rarest;
            d_keys[m] = (rarest << 16u) | (second_rarest & 0xFFFFu);
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Stage 2: Two-pass strictly stable linear counting/radix sort.
 *   Pass 0: stable sort [0..M-1] by second_rarest (low 16 bits) -> d_tmp_rows[0..M-1]
 *   Pass 1: stable sort d_tmp_rows by rarest (high 16 bits)     -> d_sorted_rows[0..M-1]
 * Uses broadcast-rank tiled scatter (ZERO global atomics, 100% deterministic stability).
 * Grid = 1, Block = 256, E <= 2048. */
__global__ __launch_bounds__(256, 4) void k_w2_group_radix_sort(
    const uint32_t* __restrict__ d_keys,        /* [M] */
    int32_t*        __restrict__ d_tmp_rows,    /* [M] scratch (must != d_sorted_rows) */
    int32_t*        __restrict__ d_sorted_rows, /* [M] output permutation */
    uint32_t M, uint32_t E)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_hist[kW2GroupMaxE];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_warp_base[8];
    __shared__ uint32_t s_chunk_tot;
    __shared__ uint32_t s_tile_keys[256];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (M > 0u && E > 0u && E <= kW2GroupMaxE) {
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            /* 1. Zero histogram */
            for (uint32_t e = tid; e < E; e += 256u) {
                s_hist[e] = 0u;
            }
            __syncthreads();

            /* 2. Build exact bucket histogram */
            for (uint32_t idx = tid; idx < M; idx += 256u) {
                const uint32_t row    = (pass == 0u) ? idx : static_cast<uint32_t>(d_tmp_rows[idx]);
                const uint32_t packed = __ldg(d_keys + row);
                const uint32_t key    = (pass == 0u) ? (packed & 0xFFFFu) : (packed >> 16u);
                if (key < E) {
                    atomicAdd(&s_hist[key], 1u);
                }
            }
            __syncthreads();

            /* 3. Exact exclusive prefix sum over s_hist[0..E-1] in 256-bucket chunks */
            uint32_t running_base = 0u;
            for (uint32_t chunk = 0u; chunk < E; chunk += 256u) {
                const uint32_t e   = chunk + tid;
                const uint32_t val = (e < E) ? s_hist[e] : 0u;
                uint32_t w_inc = val;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, off);
                    if (lane >= static_cast<uint32_t>(off)) w_inc += prev;
                }
                if (lane == 31u) {
                    s_warp_tot[warp] = w_inc;
                }
                __syncthreads();

                if (warp == 0u) {
                    const uint32_t wv = (lane < 8u) ? s_warp_tot[lane] : 0u;
                    uint32_t inc = wv;
                    #pragma unroll
                    for (int off = 1; off < 8; off <<= 1) {
                        const uint32_t prev = __shfl_up_sync(0xffffffffu, inc, off);
                        if (lane >= static_cast<uint32_t>(off)) inc += prev;
                    }
                    if (lane < 8u) {
                        s_warp_base[lane] = inc - wv;
                    }
                    if (lane == 7u) {
                        s_chunk_tot = inc;
                    }
                }
                __syncthreads();

                if (e < E) {
                    s_hist[e] = running_base + s_warp_base[warp] + (w_inc - val);
                }
                running_base += s_chunk_tot;
                __syncthreads();
            }

            /* 4. Strictly stable tiled scatter (256 elements per tile, 0 global atomics) */
            for (uint32_t base = 0u; base < M; base += 256u) {
                const uint32_t tile_len = ((M - base) < 256u) ? (M - base) : 256u;
                const uint32_t idx = base + tid;
                uint32_t row_i = 0u;
                uint32_t key_i = 0xFFFFFFFFu;
                if (idx < M) {
                    row_i = (pass == 0u) ? idx : static_cast<uint32_t>(d_tmp_rows[idx]);
                    const uint32_t packed = __ldg(d_keys + row_i);
                    key_i = (pass == 0u) ? (packed & 0xFFFFu) : (packed >> 16u);
                }
                s_tile_keys[tid] = key_i;
                __syncthreads();

                uint32_t local_rank  = 0u;
                uint32_t local_total = 0u;
                if (idx < M && key_i < E) {
                    if (tile_len == 256u) {
                        #pragma unroll 4
                        for (uint32_t j = 0u; j < 256u; ++j) {
                            const uint32_t eq = (s_tile_keys[j] == key_i) ? 1u : 0u;
                            local_total += eq;
                            local_rank  += (j < tid) ? eq : 0u;
                        }
                    } else {
                        for (uint32_t j = 0u; j < tile_len; ++j) {
                            const uint32_t eq = (s_tile_keys[j] == key_i) ? 1u : 0u;
                            local_total += eq;
                            local_rank  += (j < tid) ? eq : 0u;
                        }
                    }
                    const uint32_t dst_pos = s_hist[key_i] + local_rank;
                    if (pass == 0u) {
                        d_tmp_rows[dst_pos] = static_cast<int32_t>(row_i);
                    } else {
                        d_sorted_rows[dst_pos] = static_cast<int32_t>(row_i);
                    }
                }
                __syncthreads();

                if (idx < M && key_i < E && local_rank == 0u) {
                    s_hist[key_i] += local_total;
                }
                __syncthreads();
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

inline cudaError_t launch_w2_group_sort(
    const int32_t* d_top_ids,
    uint32_t*      d_freq,
    uint32_t*      d_keys,
    int32_t*       d_tmp_rows,
    int32_t*       d_sorted_rows,
    uint32_t M, uint32_t E, uint32_t top_k,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || E == 0u || E > kW2GroupMaxE || top_k == 0u ||
        !d_top_ids || !d_keys || !d_tmp_rows || !d_sorted_rows || d_tmp_rows == d_sorted_rows) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err = be_launch_pdl(stream, dim3(1u), dim3(256u), 0, enable_pdl,
        k_w2_group_build_keys, d_top_ids, d_freq, d_keys, M, E, top_k);
    if (err != cudaSuccess) return err;

    return be_launch_pdl(stream, dim3(1u), dim3(256u), 0, enable_pdl,
        k_w2_group_radix_sort, d_keys, d_tmp_rows, d_sorted_rows, M, E);
}

} // namespace bloodengine::spark::w13b
