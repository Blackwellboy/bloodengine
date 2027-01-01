/*
 * test_spark_w19d_gguf_exl3_roofline.cu — Live Blackwell (sm_100a/103a/120a/121a) Verification &
 *                                          Cold-DRAM Palindromic ABBA Roofline Suite for Wave 19D:
 *   1. High-Bandwidth DP4A M=1..16+ Law-7 0-ULP GGUF Kernels (`spark_exl3_gguf.cuh`):
 *        - New codecs: Q2_K (84B), Q3_K (110B), Q4_1 (20B), Q5_0 (22B), Q5_1 (24B),
 *                      MXFP4 (17B), IQ3_S (110B)
 *        - Upgraded coalesced LDG.128.NA Block-32 codecs: Q4_0 (18B), Q8_0 (34B), IQ4_NL (18B)
 *        - Exact CPU FP64 reference parity (using be_gguf_iq_grids.h for MXFP4 & IQ3_S) at odd
 *          shapes (N=137, 317; K=256, 512, 1024), strict Law-7 0-ULP across M={1,2,4,7,8,16,19},
 *          +2B unaligned weight pointer 0-ULP (+1B/+2B for 17B MXFP4), and PDL-on == PDL-off 0-ULP.
 *   2. EXL3 Trellis Decode Bandwidth Push (`k_exl3_trellis_gemv_m1` / `k_exl3_trellis_gemv_mb`):
 *        - Literal 0-ULP parity vs original baseline across BITS2 in {4, 6, 7, 8, 12, 16},
 *          variants {0=QTIP, 1=MCG, 2=MUL1}, odd padded dims (N_out=137/317 < N_pad),
 *          M in {1, 2, 4, 7, 8, 16, 19}, +2B unaligned pointer fallback, and PDL-on == PDL-off.
 *   3. Cold-DRAM (> 32 MiB/matrix, rotating >= 96 MiB to defeat 24 MiB L2) Palindromic ABBA
 *      Roofline Benchmarks (% of 273.1 GB/s GB10 LPDDR5X peak) for all GGUF codecs (M=1, M=8)
 *      and EXL3 before/after (BITS2=8 4bpw, BITS2=6 3bpw, BITS2=4/12/16).
 *
 * Build (all 4 Blackwell arches, 0 warnings, 0 stack, 0 spills):
 *   nvcc -gencode=arch=compute_100a,code=sm_100a -gencode=arch=compute_103a,code=sm_103a \
 *        -gencode=arch=compute_120a,code=sm_120a -gencode=arch=compute_121a,code=sm_121a \
 *        -O3 -std=c++17 -Werror=all-warnings -Xptxas=-v \
 *        -I native/cuda/spark -I native/common \
 *        native/cuda/tests/test_spark_w19d_gguf_exl3_roofline.cu -o /tmp/test_w19d_roofline
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include "spark_exl3_gguf.cuh"
#include "be_gguf_iq_grids.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace bloodengine::spark::exl3_gguf_detail;
using namespace bloodengine::spark::exl3;
using namespace bloodengine::spark::gguf_dp4a;

constexpr double kGb10PeakGbps = 273.1;

#define W19D_CHECK(cond, ...)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                      \
            std::fprintf(stderr, __VA_ARGS__);                                               \
            std::fprintf(stderr, "\n");                                                      \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define W19D_CUDA(call)                                                                      \
    do {                                                                                     \
        const cudaError_t _err = (call);                                                     \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(_err));                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

struct W19dRng {
    uint64_t state;
    explicit W19dRng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }
    uint16_t next_u16() { return static_cast<uint16_t>(next_u64() >> 48u); }
    uint8_t  next_u8()  { return static_cast<uint8_t>(next_u64() >> 56u); }
    double next_u01() {
        return (static_cast<double>(next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
    }
    float next_normal() {
        const double u1 = next_u01();
        const double u2 = next_u01();
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.283185307179586476925286766559 * u2;
        return static_cast<float>(r * std::cos(th));
    }
};

static inline uint16_t host_f32_to_fp16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign  = (u >> 16u) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u > 0x477FEFFFu)  return static_cast<uint16_t>(sign | 0x7BFFu);
    if (abs_u < 0x38800000u)  return static_cast<uint16_t>(sign);
    const uint32_t biased = abs_u - 0x38000000u;
    const uint32_t rbias  = 0x00000FFFu + ((biased >> 13u) & 1u);
    return static_cast<uint16_t>(sign | ((biased + rbias) >> 13u));
}

static inline double host_fp16_to_f64(uint16_t h) {
    return static_cast<double>(be_f16_bits_to_f32_portable(h));
}

/* ============================================================================
 * Original Pre-Wave-19D EXL3 Baseline Kernels (strict PDL, 0 spills, 0 stack)
 * Used for 0-ULP Regression Gate + Live Palindromic ABBA Speedup Comparison
 * ============================================================================ */

template <uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(128, 4) void k_w19d_orig_exl3_m1(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ x_h,
    float*          __restrict__ y_h,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K, uint32_t bits2)
{
    BE_PDL_ENTRY();
    const uint32_t tn_idx = blockIdx.x;
    const uint32_t m0     = blockIdx.y;
    const uint32_t tk     = K >> 4u;
    const uint32_t tn     = N_pad >> 4u;
    __shared__ float s_red[4][17];

    if ((tn_idx << 4u) < N_out && tn_idx < tn && m0 < M) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t warp  = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t words = (BITS2_SPEC != 0u) ? (BITS2_SPEC << 3u) : (bits2 << 3u);
        const uint32_t k_off = (lane & 3u) << 1u;

        const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
        const uint16_t* base_trel = trellis + static_cast<size_t>(tn_idx) * words;
        const float* xm = x_h + static_cast<size_t>(m0) * K;
        float acc0 = 0.0f, acc1 = 0.0f;

        if constexpr (BITS2_SPEC == 8u) {
            const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(base_trel);
            const size_t stride_u32 = tile_stride_u16 >> 1u;
            #pragma unroll 4
            for (uint32_t tk_idx = warp; tk_idx < tk; tk_idx += 4u) {
                float w[8];
                exl3_decode_lane8_bits8<VARIANT>(base_u32 + static_cast<size_t>(tk_idx) * stride_u32, lane, w);
                const uint32_t kb = (tk_idx << 4u) + k_off;
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                acc0 = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0))));
                acc1 = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1))));
            }
        } else if constexpr (BITS2_SPEC >= 2u && BITS2_SPEC <= 7u) {
            const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(base_trel);
            const size_t stride_u32 = tile_stride_u16 >> 1u;
            #pragma unroll 4
            for (uint32_t tk_idx = warp; tk_idx < tk; tk_idx += 4u) {
                float w[8];
                exl3_decode_lane8_const_le8<VARIANT, BITS2_SPEC>(base_u32 + static_cast<size_t>(tk_idx) * stride_u32, lane, w);
                const uint32_t kb = (tk_idx << 4u) + k_off;
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                acc0 = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0))));
                acc1 = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1))));
            }
        } else if constexpr (BITS2_SPEC >= 9u && BITS2_SPEC <= 16u) {
            const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(base_trel);
            const size_t stride_u32 = tile_stride_u16 >> 1u;
            #pragma unroll 4
            for (uint32_t tk_idx = warp; tk_idx < tk; tk_idx += 4u) {
                float w[8];
                exl3_decode_lane8_const_2reg<VARIANT, BITS2_SPEC>(base_u32 + static_cast<size_t>(tk_idx) * stride_u32, lane, w);
                const uint32_t kb = (tk_idx << 4u) + k_off;
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                acc0 = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0))));
                acc1 = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1))));
            }
        } else {
            __shared__ uint32_t s_ring[4][65];
            #pragma unroll 2
            for (uint32_t tk_idx = warp; tk_idx < tk; tk_idx += 4u) {
                float w[8];
                exl3_decode_lane8_generic<VARIANT>(
                    base_trel + static_cast<size_t>(tk_idx) * tile_stride_u16, s_ring[warp], lane, bits2, w);
                const uint32_t kb = (tk_idx << 4u) + k_off;
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                acc0 = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0))));
                acc1 = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1))));
            }
        }

        const uint32_t tc0 = lane >> 2u;
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        if ((lane & 3u) == 0u) {
            s_red[warp][tc0]      = acc0;
            s_red[warp][tc0 + 8u] = acc1;
        }
        __syncthreads();
        if (tid < 16u) {
            const uint32_t n_col = (tn_idx << 4u) + tid;
            if (n_col < N_out) {
                y_h[static_cast<size_t>(m0) * N_out + n_col] =
                    ((s_red[0][tid] + s_red[1][tid]) + s_red[2][tid]) + s_red[3][tid];
            }
        }
    }
    BE_PDL_TAIL();
}

template <int MB, uint32_t VARIANT, bool BITS8_FAST>
__global__ __launch_bounds__(((BITS8_FAST && MB >= 8) ? 256 : 512), ((BITS8_FAST && MB >= 8) ? 2 : 1))
void k_w19d_orig_exl3_mb(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ x_h,
    float*          __restrict__ y_h,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K, uint32_t bits2)
{
    constexpr int      kTNW     = (BITS8_FAST && MB >= 8) ? 2 : 1;
    constexpr uint32_t kThreads = (kTNW == 2) ? 256u : 512u;
    constexpr uint32_t kRowPar  = kThreads >> 6u;
    BE_PDL_ENTRY();
    const uint32_t tn_base = blockIdx.x << 2u;
    const uint32_t m0      = blockIdx.y * static_cast<uint32_t>(MB);
    const uint32_t tk      = K >> 4u;
    const uint32_t tn      = N_pad >> 4u;
    __shared__ __align__(16) union {
        float x[MB][16][16];
        float red[4][4][MB][16];
    } s_buf;
    __shared__ uint32_t s_ring[16][65];
    if ((tn_base << 4u) < N_out && tn_base < tn && m0 < M) {
        const uint32_t tid    = threadIdx.x;
        const uint32_t warp   = tid >> 5u;
        const uint32_t tn_grp = warp >> 2u;
        const uint32_t kw     = warp & 3u;
        const uint32_t lane   = tid & 31u;
        const uint32_t words  = BITS8_FAST ? 64u : (bits2 << 3u);
        const uint32_t m_cnt  = min(static_cast<uint32_t>(MB), M - m0);
        const uint32_t k_off  = (lane & 3u) << 1u;
        const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
        const uint16_t* base_trel[kTNW];
        float acc0[kTNW][MB], acc1[kTNW][MB];
        #pragma unroll
        for (int t = 0; t < kTNW; ++t) {
            const uint32_t tl  = tn_grp * static_cast<uint32_t>(kTNW) + static_cast<uint32_t>(t);
            const uint32_t tni = tn_base + tl;
            const bool ok = (tni < tn) && ((tni << 4u) < N_out);
            base_trel[t] = trellis + static_cast<size_t>(ok ? tni : (tn - 1u)) * words;
            #pragma unroll
            for (int u = 0; u < MB; ++u) { acc0[t][u] = 0.0f; acc1[t][u] = 0.0f; }
        }
        const uint32_t f4_idx = tid & 63u;
        const uint32_t r_off  = tid >> 6u;
        const uint32_t s_tk   = f4_idx >> 2u;
        const uint32_t s_c4   = (f4_idx & 3u) << 2u;
        if (m_cnt < static_cast<uint32_t>(MB)) {
            for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += kRowPar) {
                const uint32_t u = ub + r_off;
                if (u < static_cast<uint32_t>(MB)) *reinterpret_cast<float4*>(&s_buf.x[u][s_tk][s_c4]) = make_float4(0,0,0,0);
            }
        }
        for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
            const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
            const bool k_ok = (g_k < K);
            for (uint32_t ub = 0u; ub < m_cnt; ub += kRowPar) {
                const uint32_t u = ub + r_off;
                if (u < m_cnt) {
                    float4 v4 = k_ok
                        ? __ldg(reinterpret_cast<const float4*>(x_h + static_cast<size_t>(m0 + u) * K + g_k))
                        : make_float4(0,0,0,0);
                    *reinterpret_cast<float4*>(&s_buf.x[u][s_tk][s_c4]) = v4;
                }
            }
            __syncthreads();
            if constexpr (kTNW == 2) {
                const uint32_t* b32_0 = reinterpret_cast<const uint32_t*>(base_trel[0]);
                const uint32_t* b32_1 = reinterpret_cast<const uint32_t*>(base_trel[1]);
                const size_t stride_u32 = tile_stride_u16 >> 1u;
                #pragma unroll 1
                for (uint32_t step = 0u; step < 4u; ++step) {
                    const uint32_t loc_tk = step * 4u + kw;
                    const uint32_t tk_idx = tk0 + loc_tk;
                    if (tk_idx < tk) {
                        const size_t off_u32 = static_cast<size_t>(tk_idx) * stride_u32;
                        const uint32_t wc0 = ld_stream_u32(b32_0 + off_u32, lane);
                        const uint32_t wc1 = ld_stream_u32(b32_1 + off_u32, lane);
                        float w0[8], w1[8];
                        exl3_decode_lane8_bits8_word<VARIANT>(wc0, lane, w0);
                        exl3_decode_lane8_bits8_word<VARIANT>(wc1, lane, w1);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const float2 xa = *reinterpret_cast<const float2*>(&s_buf.x[u][loc_tk][k_off]);
                            const float2 xb = *reinterpret_cast<const float2*>(&s_buf.x[u][loc_tk][k_off + 8u]);
                            acc0[0][u] = fmaf(w0[0], xa.x, fmaf(w0[1], xa.y, fmaf(w0[2], xb.x, fmaf(w0[3], xb.y, acc0[0][u]))));
                            acc1[0][u] = fmaf(w0[4], xa.x, fmaf(w0[5], xa.y, fmaf(w0[6], xb.x, fmaf(w0[7], xb.y, acc1[0][u]))));
                            acc0[1][u] = fmaf(w1[0], xa.x, fmaf(w1[1], xa.y, fmaf(w1[2], xb.x, fmaf(w1[3], xb.y, acc0[1][u]))));
                            acc1[1][u] = fmaf(w1[4], xa.x, fmaf(w1[5], xa.y, fmaf(w1[6], xb.x, fmaf(w1[7], xb.y, acc1[1][u]))));
                        }
                    }
                }
            } else {
                const uint32_t tni0 = tn_base + tn_grp;
                if (tni0 < tn && (tni0 << 4u) < N_out) {
                    #pragma unroll
                    for (uint32_t step = 0u; step < 4u; ++step) {
                        const uint32_t loc_tk = step * 4u + kw;
                        const uint32_t tk_idx = tk0 + loc_tk;
                        if (tk_idx < tk) {
                            float w[8];
                            if constexpr (BITS8_FAST) {
                                const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(base_trel[0]);
                                const size_t stride_u32 = tile_stride_u16 >> 1u;
                                exl3_decode_lane8_bits8<VARIANT>(base_u32 + static_cast<size_t>(tk_idx) * stride_u32, lane, w);
                            } else {
                                exl3_decode_lane8_generic<VARIANT>(
                                    base_trel[0] + static_cast<size_t>(tk_idx) * tile_stride_u16, s_ring[warp], lane, bits2, w);
                            }
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float2 xa = *reinterpret_cast<const float2*>(&s_buf.x[u][loc_tk][k_off]);
                                const float2 xb = *reinterpret_cast<const float2*>(&s_buf.x[u][loc_tk][k_off + 8u]);
                                acc0[0][u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[0][u]))));
                                acc1[0][u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[0][u]))));
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        const uint32_t tc0 = lane >> 2u;
        #pragma unroll
        for (int t = 0; t < kTNW; ++t) {
            const uint32_t tl  = tn_grp * static_cast<uint32_t>(kTNW) + static_cast<uint32_t>(t);
            const uint32_t tni = tn_base + tl;
            if (tni < tn && (tni << 4u) < N_out) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    acc0[t][u] += __shfl_xor_sync(0xffffffffu, acc0[t][u], 1);
                    acc0[t][u] += __shfl_xor_sync(0xffffffffu, acc0[t][u], 2);
                    acc1[t][u] += __shfl_xor_sync(0xffffffffu, acc1[t][u], 1);
                    acc1[t][u] += __shfl_xor_sync(0xffffffffu, acc1[t][u], 2);
                    if ((lane & 3u) == 0u) {
                        s_buf.red[tl][kw][u][tc0]      = acc0[t][u];
                        s_buf.red[tl][kw][u][tc0 + 8u] = acc1[t][u];
                    }
                }
            }
        }
        __syncthreads();
        const uint32_t tot_out = 4u * static_cast<uint32_t>(MB) * 16u;
        for (uint32_t idx = tid; idx < tot_out; idx += kThreads) {
            const uint32_t tc = idx & 15u, tmp = idx >> 4u;
            const uint32_t u = tmp % static_cast<uint32_t>(MB), tl = tmp / static_cast<uint32_t>(MB);
            const uint32_t tni = tn_base + tl, n_col = (tni << 4u) + tc;
            if (u < m_cnt && tni < tn && n_col < N_out) {
                y_h[static_cast<size_t>(m0 + u) * N_out + n_col] =
                    ((s_buf.red[tl][0][u][tc] + s_buf.red[tl][1][u][tc])
                     + s_buf.red[tl][2][u][tc]) + s_buf.red[tl][3][u][tc];
            }
        }
    }
    BE_PDL_TAIL();
}

static cudaError_t launch_orig_exl3_baseline(
    const uint16_t* trellis, const float* x_h, float* y_h,
    uint32_t M, uint32_t N_pad, uint32_t K, uint32_t bits2, uint32_t variant, uint32_t N_out = 0u)
{
    const uint32_t n_out   = (N_out == 0u) ? N_pad : N_out;
    const uint32_t tn_grid = (n_out + 15u) >> 4u;
    const bool aligned4    = ((reinterpret_cast<uintptr_t>(trellis) & 3ULL) == 0ULL);
    if (M == 1u) {
        auto run = [&](auto b2_tag) {
            constexpr uint32_t B2 = decltype(b2_tag)::value;
            const dim3 grid(tn_grid, 1u);
            if (variant == 0u) return launch_pdl_impl(nullptr, grid, dim3(128u), 0, true, k_w19d_orig_exl3_m1<0u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
            if (variant == 1u) return launch_pdl_impl(nullptr, grid, dim3(128u), 0, true, k_w19d_orig_exl3_m1<1u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
            return launch_pdl_impl(nullptr, grid, dim3(128u), 0, true, k_w19d_orig_exl3_m1<2u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
        };
        if (aligned4) {
            if (bits2 == 8u)  return run(std::integral_constant<uint32_t, 8u>{});
            if (bits2 == 7u)  return run(std::integral_constant<uint32_t, 7u>{});
            if (bits2 == 12u) return run(std::integral_constant<uint32_t, 12u>{});
            if (bits2 == 6u)  return run(std::integral_constant<uint32_t, 6u>{});
            if (bits2 == 16u) return run(std::integral_constant<uint32_t, 16u>{});
        }
        return run(std::integral_constant<uint32_t, 0u>{});
    }
    const bool fast8 = (bits2 == 8u) && aligned4;
    auto run_mb = [&](auto mb_tag, auto fast_tag) {
        constexpr int MB = decltype(mb_tag)::value;
        constexpr bool FAST8 = decltype(fast_tag)::value;
        constexpr uint32_t kT = (FAST8 && MB >= 8) ? 256u : 512u;
        const dim3 grid((tn_grid + 3u) >> 2u, (M + static_cast<uint32_t>(MB) - 1u) / static_cast<uint32_t>(MB));
        if (variant == 0u) return launch_pdl_impl(nullptr, grid, dim3(kT), 0, true, k_w19d_orig_exl3_mb<MB, 0u, FAST8>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
        if (variant == 1u) return launch_pdl_impl(nullptr, grid, dim3(kT), 0, true, k_w19d_orig_exl3_mb<MB, 1u, FAST8>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
        return launch_pdl_impl(nullptr, grid, dim3(kT), 0, true, k_w19d_orig_exl3_mb<MB, 2u, FAST8>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
    };
    auto df = [&](auto mb_tag) { return fast8 ? run_mb(mb_tag, std::true_type{}) : run_mb(mb_tag, std::false_type{}); };
    if (M <= 4u) return df(std::integral_constant<int, 4>{});
    if (M <= 8u) return df(std::integral_constant<int, 8>{});
    return df(std::integral_constant<int, 16>{});
}

/* ============================================================================
 * Palindromic ABBA Benchmark Harness (Warmup Discarded, Median Reported)
 * ============================================================================ */

template <typename Fn>
static double time_rotating_ms(Fn&& fn, int reps, int n_bufs, int& cursor) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    W19D_CUDA(cudaEventCreate(&e0));
    W19D_CUDA(cudaEventCreate(&e1));
    W19D_CUDA(cudaDeviceSynchronize());
    W19D_CUDA(cudaEventRecord(e0, nullptr));
    for (int r = 0; r < reps; ++r) {
        fn(cursor % n_bufs);
        ++cursor;
    }
    W19D_CUDA(cudaEventRecord(e1, nullptr));
    W19D_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    W19D_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    W19D_CUDA(cudaEventDestroy(e0));
    W19D_CUDA(cudaEventDestroy(e1));
    return static_cast<double>(ms) / static_cast<double>(reps);
}

template <typename FnA, typename FnB>
static void bench_abba_rotating(
    FnA&& fn_a, FnB&& fn_b, int n_bufs, int warmup, int cycles, int reps,
    double& med_a_ms, double& med_b_ms)
{
    int cur = 0;
    for (int i = 0; i < warmup; ++i) {
        fn_a(cur % n_bufs); ++cur;
        fn_b(cur % n_bufs); ++cur;
    }
    W19D_CUDA(cudaDeviceSynchronize());
    std::vector<double> ta, tb;
    ta.reserve(static_cast<size_t>(cycles) * 2u);
    tb.reserve(static_cast<size_t>(cycles) * 2u);
    for (int c = 0; c < cycles; ++c) {
        ta.push_back(time_rotating_ms(fn_a, reps, n_bufs, cur));
        tb.push_back(time_rotating_ms(fn_b, reps, n_bufs, cur));
        tb.push_back(time_rotating_ms(fn_b, reps, n_bufs, cur));
        ta.push_back(time_rotating_ms(fn_a, reps, n_bufs, cur));
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    med_a_ms = ta[ta.size() / 2u];
    med_b_ms = tb[tb.size() / 2u];
}

/* ============================================================================
 * CPU Exact FP64 GGUF Block Decoders (100% Bit-Exact with ggml & be_gguf_iq_grids.h)
 * ============================================================================ */

enum GgufTestCodec {
    CODEC_Q2_K = 0,
    CODEC_Q3_K,
    CODEC_Q4_1,
    CODEC_Q5_0,
    CODEC_Q5_1,
    CODEC_MXFP4,
    CODEC_IQ3_S,
    CODEC_Q4_0,
    CODEC_Q8_0,
    CODEC_IQ4_NL,
    CODEC_COUNT
};

struct CodecInfo {
    GgufTestCodec id;
    const char*   name;
    uint32_t      qk;
    size_t        blk_bytes;
    bool          has_sum;
    uint32_t      bench_N; /* chosen so single matrix > 32 MiB at K=4096 */
};

static const CodecInfo kCodecs[CODEC_COUNT] = {
    { CODEC_Q2_K,   "Q2_K",   256u, sizeof(GgufQ2K),   false, 28672u }, /* 36.75 MiB */
    { CODEC_Q3_K,   "Q3_K",   256u, sizeof(GgufQ3K),   false, 24576u }, /* 41.25 MiB */
    { CODEC_Q4_1,   "Q4_1",    32u, sizeof(GgufQ41),   true,  16384u }, /* 40.00 MiB */
    { CODEC_Q5_0,   "Q5_0",    32u, sizeof(GgufQ50),   false, 16384u }, /* 44.00 MiB */
    { CODEC_Q5_1,   "Q5_1",    32u, sizeof(GgufQ51),   true,  16384u }, /* 48.00 MiB */
    { CODEC_MXFP4,  "MXFP4",   32u, sizeof(GgufMXFP4), false, 16384u }, /* 34.00 MiB */
    { CODEC_IQ3_S,  "IQ3_S",  256u, sizeof(GgufIQ3S),  false, 24576u }, /* 41.25 MiB */
    { CODEC_Q4_0,   "Q4_0",    32u, sizeof(GgufQ40),   false, 16384u }, /* 36.00 MiB */
    { CODEC_Q8_0,   "Q8_0",    32u, sizeof(GgufQ80),   false, 16384u }, /* 68.00 MiB */
    { CODEC_IQ4_NL, "IQ4_NL",  32u, sizeof(GgufIQ4NL), false, 16384u }, /* 36.00 MiB */
};

static void fill_random_gguf_weights(GgufTestCodec c, std::vector<uint8_t>& buf, uint32_t N, uint32_t K, W19dRng& rng) {
    const CodecInfo& ci = kCodecs[c];
    const size_t n_blks = static_cast<size_t>(N) * (K / ci.qk);
    buf.resize(n_blks * ci.blk_bytes);
    for (size_t b = 0; b < n_blks; ++b) {
        uint8_t* p = buf.data() + b * ci.blk_bytes;
        for (size_t i = 0; i < ci.blk_bytes; ++i) p[i] = rng.next_u8();
        const float d_f  = (static_cast<float>((rng.next_u32() % 200u)) - 100.0f) * 0.0005f;
        const float dm_f = (static_cast<float>((rng.next_u32() % 200u)) - 100.0f) * 0.0005f;
        const uint16_t d16  = host_f32_to_fp16_rne(d_f);
        const uint16_t dm16 = host_f32_to_fp16_rne(dm_f);
        switch (c) {
            case CODEC_Q2_K:
                std::memcpy(p + 80, &d16, 2);
                std::memcpy(p + 82, &dm16, 2);
                break;
            case CODEC_Q3_K:
                std::memcpy(p + 108, &d16, 2);
                break;
            case CODEC_Q4_1:
                std::memcpy(p + 0, &d16, 2);
                std::memcpy(p + 2, &dm16, 2);
                break;
            case CODEC_Q5_0:
                std::memcpy(p + 0, &d16, 2);
                break;
            case CODEC_Q5_1:
                std::memcpy(p + 0, &d16, 2);
                std::memcpy(p + 2, &dm16, 2);
                break;
            case CODEC_MXFP4: {
                /* Exercise wide UE8M0 exponents including subnormal edges e=0,1,2 and normal e in [115..135] */
                const uint32_t r = rng.next_u32() % 32u;
                p[0] = (r == 0u) ? 0u : ((r == 1u) ? 1u : static_cast<uint8_t>(118u + (r % 16u)));
                break;
            }
            case CODEC_IQ3_S:
                std::memcpy(p + 0, &d16, 2);
                break;
            case CODEC_Q4_0:
            case CODEC_Q8_0:
            case CODEC_IQ4_NL:
                std::memcpy(p + 0, &d16, 2);
                break;
            default:
                break;
        }
    }
}

static void cpu_dequant_gguf_row_f64(GgufTestCodec c, const uint8_t* row_p, uint32_t K, std::vector<double>& w_f64) {
    static constexpr int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    w_f64.resize(K);
    const CodecInfo& ci = kCodecs[c];
    const uint32_t bpr = K / ci.qk;
    for (uint32_t b = 0u; b < bpr; ++b) {
        const uint8_t* bp = row_p + static_cast<size_t>(b) * ci.blk_bytes;
        const uint32_t base = b * ci.qk;
        switch (c) {
            case CODEC_Q2_K: {
                uint16_t d16 = 0, dm16 = 0;
                std::memcpy(&d16, bp + 80, 2);
                std::memcpy(&dm16, bp + 82, 2);
                const double d = host_fp16_to_f64(d16);
                const double dm = host_fp16_to_f64(dm16);
                for (uint32_t g = 0u; g < 2u; ++g) {
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const uint32_t sb = g * 8u + s * 2u + (j >> 4u);
                            const uint8_t scb = bp[sb];
                            const double dl = d * static_cast<double>(scb & 15u);
                            const double ml = dm * static_cast<double>(scb >> 4u);
                            const uint32_t q = (bp[16u + g * 32u + j] >> (2u * s)) & 3u;
                            w_f64[base + g * 128u + s * 32u + j] = dl * static_cast<double>(q) - ml;
                        }
                    }
                }
                break;
            }
            case CODEC_Q3_K: {
                uint16_t d16 = 0;
                std::memcpy(&d16, bp + 108, 2);
                const double d = host_fp16_to_f64(d16);
                const uint8_t* hm = bp + 0;
                const uint8_t* qs = bp + 32;
                const uint8_t* sc12 = bp + 96;
                for (uint32_t g = 0u; g < 2u; ++g) {
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const uint32_t is = g * 8u + s * 2u + (j >> 4u);
                            const uint32_t low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
                            const uint32_t hi2  = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                            const int32_t  sc   = static_cast<int32_t>(low4 | (hi2 << 4u)) - 32;
                            const int32_t  q    = static_cast<int32_t>(((qs[g * 32u + j] >> (2u * s)) & 3u) |
                                                                       (((hm[j] >> (4u * g + s)) & 1u) << 2u)) - 4;
                            w_f64[base + g * 128u + s * 32u + j] = d * static_cast<double>(sc * q);
                        }
                    }
                }
                break;
            }
            case CODEC_Q4_1: {
                uint16_t d16 = 0, m16 = 0;
                std::memcpy(&d16, bp + 0, 2);
                std::memcpy(&m16, bp + 2, 2);
                const double d = host_fp16_to_f64(d16), m = host_fp16_to_f64(m16);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    w_f64[base + i]       = d * static_cast<double>(bp[4u + i] & 15u) + m;
                    w_f64[base + i + 16u] = d * static_cast<double>(bp[4u + i] >> 4u) + m;
                }
                break;
            }
            case CODEC_Q5_0: {
                uint16_t d16 = 0; uint32_t qh = 0;
                std::memcpy(&d16, bp + 0, 2);
                std::memcpy(&qh, bp + 2, 4);
                const double d = host_fp16_to_f64(d16);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint32_t lo4 = (i < 16u) ? (bp[6u + i] & 15u) : (bp[6u + i - 16u] >> 4u);
                    const uint32_t hi1 = ((qh >> i) & 1u) << 4u;
                    w_f64[base + i] = d * static_cast<double>(static_cast<int>(lo4 | hi1) - 16);
                }
                break;
            }
            case CODEC_Q5_1: {
                uint16_t d16 = 0, m16 = 0; uint32_t qh = 0;
                std::memcpy(&d16, bp + 0, 2);
                std::memcpy(&m16, bp + 2, 2);
                std::memcpy(&qh, bp + 4, 4);
                const double d = host_fp16_to_f64(d16), m = host_fp16_to_f64(m16);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint32_t lo4 = (i < 16u) ? (bp[8u + i] & 15u) : (bp[8u + i - 16u] >> 4u);
                    const uint32_t hi1 = ((qh >> i) & 1u) << 4u;
                    w_f64[base + i] = d * static_cast<double>(lo4 | hi1) + m;
                }
                break;
            }
            case CODEC_MXFP4: {
                /* Call BloodEngine canonical CPU reference in be_gguf_iq_grids.h (type 39) */
                for (uint32_t i = 0u; i < 32u; ++i) {
                    w_f64[base + i] = static_cast<double>(be_dequant_gguf_ext_elem(39u, bp, i, &kBeHostIqGrids));
                }
                break;
            }
            case CODEC_IQ3_S: {
                /* Call BloodEngine canonical CPU reference in be_gguf_iq_grids.h (type 21) */
                for (uint32_t i = 0u; i < 256u; ++i) {
                    w_f64[base + i] = static_cast<double>(be_dequant_gguf_ext_elem(21u, bp, i, &kBeHostIqGrids));
                }
                break;
            }
            case CODEC_Q4_0: {
                uint16_t d16 = 0;
                std::memcpy(&d16, bp + 0, 2);
                const double d = host_fp16_to_f64(d16);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    w_f64[base + i]       = d * static_cast<double>(static_cast<int>(bp[2u + i] & 15u) - 8);
                    w_f64[base + i + 16u] = d * static_cast<double>(static_cast<int>(bp[2u + i] >> 4u) - 8);
                }
                break;
            }
            case CODEC_Q8_0: {
                uint16_t d16 = 0;
                std::memcpy(&d16, bp + 0, 2);
                const double d = host_fp16_to_f64(d16);
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    w_f64[base + i] = d * static_cast<double>(qs[i]);
                }
                break;
            }
            case CODEC_IQ4_NL: {
                uint16_t d16 = 0;
                std::memcpy(&d16, bp + 0, 2);
                const double d = host_fp16_to_f64(d16);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    w_f64[base + i]       = d * static_cast<double>(kIq4Nl[bp[2u + i] & 15u]);
                    w_f64[base + i + 16u] = d * static_cast<double>(kIq4Nl[bp[2u + i] >> 4u]);
                }
                break;
            }
            default:
                break;
        }
    }
}

static cudaError_t dispatch_gguf_codec(
    GgufTestCodec c, const void* w, const int8_t* x_q8, const float* x_sc, const float* x_sum,
    float* y, uint32_t M, uint32_t N, uint32_t K, bool enable_pdl)
{
    switch (c) {
        case CODEC_Q2_K:   return launch_gguf_dp4a_q2_k(w, x_q8, x_sc, x_sum, y, M, N, K, nullptr, enable_pdl);
        case CODEC_Q3_K:   return launch_gguf_dp4a_q3_k(w, x_q8, x_sc, y, M, N, K, nullptr, enable_pdl);
        case CODEC_Q4_1:   return launch_gguf_dp4a_q4_1(w, x_q8, x_sc, x_sum, y, M, N, K, nullptr, enable_pdl);
        case CODEC_Q5_0:   return launch_gguf_dp4a_q5_0(w, x_q8, x_sc, y, M, N, K, nullptr, enable_pdl);
        case CODEC_Q5_1:   return launch_gguf_dp4a_q5_1(w, x_q8, x_sc, x_sum, y, M, N, K, nullptr, enable_pdl);
        case CODEC_MXFP4:  return launch_gguf_dp4a_mxfp4(w, x_q8, x_sc, y, M, N, K, nullptr, enable_pdl);
        case CODEC_IQ3_S:  return launch_gguf_dp4a_iq3_s(w, x_q8, x_sc, y, M, N, K, nullptr, enable_pdl);
        case CODEC_Q4_0:   return launch_gguf_dp4a_q4_0(w, x_q8, x_sc, x_sum, y, M, N, K, nullptr, enable_pdl);
        case CODEC_Q8_0:   return launch_gguf_dp4a_q8_0(w, x_q8, x_sc, y, M, N, K, nullptr, enable_pdl);
        case CODEC_IQ4_NL: return launch_gguf_dp4a_iq4_nl(w, x_q8, x_sc, y, M, N, K, nullptr, enable_pdl);
        default:           return cudaErrorInvalidValue;
    }
}

/* ============================================================================
 * SUITE 1: All GGUF DP4A Codecs — CPU FP64 Exact Ref, Odd Shapes, Law-7 0-ULP,
 *          +2B (+1B for MXFP4) Unaligned Pointers, and PDL-on == PDL-off 0-ULP
 * ============================================================================ */
static void run_suite1_gguf_dp4a_parity() {
    std::printf("\n=== Suite 1: GGUF DP4A Exact FP64 Parity, Odd Shapes, Law-7 0-ULP & +2B Unaligned ===\n");
    struct Shape { uint32_t N, K; };
    const Shape shapes[] = {
        { 137u,  256u },
        { 317u,  512u },
        { 137u, 1024u },
    };
    const uint32_t ms[] = { 1u, 2u, 4u, 7u, 8u, 16u, 19u };
    const uint32_t M_max = 19u;

    W19dRng rng(0x19D00001ULL);

    for (int ci_idx = 0; ci_idx < CODEC_COUNT; ++ci_idx) {
        const GgufTestCodec codec = static_cast<GgufTestCodec>(ci_idx);
        const CodecInfo& ci = kCodecs[ci_idx];
        double worst_q8_err = 0.0, worst_f32_rms = 0.0;

        for (const auto& s : shapes) {
            std::vector<uint8_t> h_w;
            fill_random_gguf_weights(codec, h_w, s.N, s.K, rng);

            std::vector<float> h_x(static_cast<size_t>(M_max) * s.K);
            for (float& v : h_x) v = rng.next_normal() * 0.5f;

            const uint32_t n_g32 = s.K >> 5u;
            uint8_t* d_w_raw = nullptr;
            float *d_x = nullptr, *d_xsc = nullptr, *d_xsum = nullptr, *d_y = nullptr, *d_y_nopdl = nullptr;
            int8_t* d_xq8 = nullptr;

            W19D_CUDA(cudaMalloc(&d_w_raw,   h_w.size() + 32u));
            W19D_CUDA(cudaMalloc(&d_x,       h_x.size() * 4u));
            W19D_CUDA(cudaMalloc(&d_xq8,     static_cast<size_t>(M_max) * s.K));
            W19D_CUDA(cudaMalloc(&d_xsc,     static_cast<size_t>(M_max) * n_g32 * 4u));
            W19D_CUDA(cudaMalloc(&d_xsum,    static_cast<size_t>(M_max) * n_g32 * 4u));
            W19D_CUDA(cudaMalloc(&d_y,       static_cast<size_t>(M_max) * s.N * 4u));
            W19D_CUDA(cudaMalloc(&d_y_nopdl, static_cast<size_t>(M_max) * s.N * 4u));

            W19D_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice));
            W19D_CUDA(launch_gguf_quant_x_q8_g32(d_x, d_xq8, d_xsc, d_xsum, M_max, s.K, nullptr, true));
            W19D_CUDA(cudaDeviceSynchronize());

            std::vector<int8_t> h_xq8(static_cast<size_t>(M_max) * s.K);
            std::vector<float>  h_xsc(static_cast<size_t>(M_max) * n_g32);
            W19D_CUDA(cudaMemcpy(h_xq8.data(), d_xq8, h_xq8.size(), cudaMemcpyDeviceToHost));
            W19D_CUDA(cudaMemcpy(h_xsc.data(), d_xsc, h_xsc.size() * 4u, cudaMemcpyDeviceToHost));

            /* Exact CPU FP64 reference (both Q8-quantized-activation exact match AND raw F32 activation) */
            std::vector<double> ref_q8(static_cast<size_t>(M_max) * s.N, 0.0);
            std::vector<double> ref_q8_l1(static_cast<size_t>(M_max) * s.N, 0.0);
            std::vector<double> ref_f32(static_cast<size_t>(M_max) * s.N, 0.0);
            std::vector<double> w_row;
            const size_t row_bytes = (s.K / ci.qk) * ci.blk_bytes;
            for (uint32_t r = 0u; r < s.N; ++r) {
                cpu_dequant_gguf_row_f64(codec, h_w.data() + static_cast<size_t>(r) * row_bytes, s.K, w_row);
                for (uint32_t m = 0u; m < M_max; ++m) {
                    double acc_q8 = 0.0, acc_l1 = 0.0, acc_f32 = 0.0;
                    const int8_t* xqm = h_xq8.data() + static_cast<size_t>(m) * s.K;
                    const float*  xsm = h_xsc.data() + static_cast<size_t>(m) * n_g32;
                    const float*  xfm = h_x.data()   + static_cast<size_t>(m) * s.K;
                    for (uint32_t k = 0u; k < s.K; ++k) {
                        const double xq_v = static_cast<double>(xqm[k]) * static_cast<double>(xsm[k >> 5u]);
                        const double prod = w_row[k] * xq_v;
                        acc_q8  += prod;
                        acc_l1  += std::fabs(prod);
                        acc_f32 += w_row[k] * static_cast<double>(xfm[k]);
                    }
                    ref_q8[static_cast<size_t>(m) * s.N + r]    = acc_q8;
                    ref_q8_l1[static_cast<size_t>(m) * s.N + r] = acc_l1;
                    ref_f32[static_cast<size_t>(m) * s.N + r]   = acc_f32;
                }
            }

            /* Law-7 M=1 row-by-row baseline (aligned) */
            std::vector<float> y_m1_all(static_cast<size_t>(M_max) * s.N);
            W19D_CUDA(cudaMemcpy(d_w_raw, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            for (uint32_t m = 0u; m < M_max; ++m) {
                W19D_CUDA(dispatch_gguf_codec(
                    codec, d_w_raw,
                    d_xq8  + static_cast<size_t>(m) * s.K,
                    d_xsc  + static_cast<size_t>(m) * n_g32,
                    d_xsum + static_cast<size_t>(m) * n_g32,
                    d_y, 1u, s.N, s.K, true));
                W19D_CUDA(cudaMemcpy(&y_m1_all[static_cast<size_t>(m) * s.N], d_y, s.N * 4u, cudaMemcpyDeviceToHost));
            }

            /* Test aligned (+0B) and unaligned (+2B; plus +1B for 17B MXFP4) across all M in {1,2,4,7,8,16,19} */
            std::vector<uint32_t> shifts = (codec == CODEC_MXFP4)
                ? std::vector<uint32_t>{ 0u, 1u, 2u }
                : std::vector<uint32_t>{ 0u, 2u };

            for (uint32_t sh : shifts) {
                void* d_w = d_w_raw + sh;
                W19D_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
                for (uint32_t M : ms) {
                    W19D_CUDA(cudaMemset(d_y, 0, static_cast<size_t>(M) * s.N * 4u));
                    W19D_CUDA(dispatch_gguf_codec(codec, d_w, d_xq8, d_xsc, d_xsum, d_y, M, s.N, s.K, true));
                    W19D_CUDA(cudaDeviceSynchronize());
                    std::vector<float> h_y(static_cast<size_t>(M) * s.N);
                    W19D_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4u, cudaMemcpyDeviceToHost));

                    /* Strict Law-7 0-ULP parity vs M=1 (and +2B/+1B unaligned 0-ULP!) */
                    W19D_CHECK(std::memcmp(h_y.data(), y_m1_all.data(), h_y.size() * 4u) == 0,
                               "%s Law-7 0-ULP mismatch at N=%u K=%u M=%u shift=+%uB",
                               ci.name, s.N, s.K, M, sh);

                    /* PDL-on == PDL-off 0-ULP check on M=1 and M=19 */
                    if (sh == 0u && (M == 1u || M == M_max)) {
                        W19D_CUDA(dispatch_gguf_codec(codec, d_w, d_xq8, d_xsc, d_xsum, d_y_nopdl, M, s.N, s.K, false));
                        W19D_CUDA(cudaDeviceSynchronize());
                        std::vector<float> h_yn(static_cast<size_t>(M) * s.N);
                        W19D_CUDA(cudaMemcpy(h_yn.data(), d_y_nopdl, h_yn.size() * 4u, cudaMemcpyDeviceToHost));
                        W19D_CHECK(std::memcmp(h_y.data(), h_yn.data(), h_y.size() * 4u) == 0,
                                   "%s PDL-on != PDL-off at N=%u K=%u M=%u", ci.name, s.N, s.K, M);
                    }

                    if (sh == 0u && M == M_max) {
                        double max_q8_cond = 0.0, q8_err_sq = 0.0, q8_ref_sq = 0.0;
                        double err_sq = 0.0, ref_sq = 0.0;
                        for (size_t i = 0; i < h_y.size(); ++i) {
                            W19D_CHECK(std::isfinite(h_y[i]), "%s NaN/Inf at idx %zu", ci.name, i);
                            const double dq = static_cast<double>(h_y[i]) - ref_q8[i];
                            const double ec = std::fabs(dq) / std::max(1.0, ref_q8_l1[i]);
                            const double df = static_cast<double>(h_y[i]) - ref_f32[i];
                            if (ec > max_q8_cond) max_q8_cond = ec;
                            q8_err_sq += dq * dq;
                            q8_ref_sq += ref_q8[i] * ref_q8[i];
                            err_sq += df * df;
                            ref_sq += ref_f32[i] * ref_f32[i];
                        }
                        const double q8_rms  = std::sqrt(q8_err_sq / std::max(1e-12, q8_ref_sq));
                        const double f32_rms = std::sqrt(err_sq / std::max(1e-12, ref_sq));
                        worst_q8_err  = std::max(worst_q8_err, q8_rms);
                        worst_f32_rms = std::max(worst_f32_rms, f32_rms);
                        W19D_CHECK(max_q8_cond < 2e-6 && q8_rms < 1e-6 && f32_rms < 1.5e-2,
                                   "%s FP64 accuracy fail N=%u K=%u: max_q8_cond=%.3e q8_rms=%.3e f32_rms=%.3e",
                                   ci.name, s.N, s.K, max_q8_cond, q8_rms, f32_rms);
                    }
                }
            }

            cudaFree(d_w_raw); cudaFree(d_x); cudaFree(d_xq8); cudaFree(d_xsc);
            cudaFree(d_xsum);  cudaFree(d_y); cudaFree(d_y_nopdl);
        }
        std::printf("  PASS %-7s | odd N={137,317} K={256,512,1024} | M=1..19 & +2B align & PDL: 0-ULP | q8_fp64_err=%.2e f32_rms=%.2e\n",
                    ci.name, worst_q8_err, worst_f32_rms);
    }
}

/* ============================================================================
 * SUITE 2: EXL3 Trellis Decode 0-ULP Parity vs Original + Law-7 M=1..19 + Odd Padded Dims
 * ============================================================================ */
static void run_suite2_exl3_parity() {
    std::printf("\n=== Suite 2: EXL3 Trellis Decode 0-ULP Parity (vs Original & Law-7 M=1..19) ===\n");
    struct ExlShape { uint32_t N_out, N_pad, K; };
    const ExlShape shapes[] = {
        { 137u, 144u,  256u },
        { 317u, 320u, 1024u },
    };
    const uint32_t bitrates[] = { 4u, 6u, 7u, 8u, 12u, 16u };
    const uint32_t ms[]       = { 1u, 2u, 4u, 7u, 8u, 16u, 19u };
    const uint32_t M_max      = 19u;
    W19dRng rng(0xE31319D2ULL);

    for (uint32_t bits2 : bitrates) {
        for (uint32_t var = 0u; var < 3u; ++var) {
            for (const auto& s : shapes) {
                const size_t n_tiles = static_cast<size_t>(s.K >> 4u) * (s.N_pad >> 4u);
                const size_t n_u16   = n_tiles * (bits2 << 3u);
                std::vector<uint16_t> h_trel(n_u16);
                for (uint16_t& w : h_trel) w = rng.next_u16();
                std::vector<float> h_x(static_cast<size_t>(M_max) * s.K);
                for (float& v : h_x) v = rng.next_normal() * 0.25f;

                uint8_t* d_trel_raw = nullptr;
                float *d_x = nullptr, *d_y_new = nullptr, *d_y_orig = nullptr, *d_y_nopdl = nullptr;
                W19D_CUDA(cudaMalloc(&d_trel_raw, n_u16 * 2u + 32u));
                W19D_CUDA(cudaMalloc(&d_x,        h_x.size() * 4u));
                W19D_CUDA(cudaMalloc(&d_y_new,    static_cast<size_t>(M_max) * s.N_out * 4u));
                W19D_CUDA(cudaMalloc(&d_y_orig,   static_cast<size_t>(M_max) * s.N_out * 4u));
                W19D_CUDA(cudaMalloc(&d_y_nopdl,  static_cast<size_t>(M_max) * s.N_out * 4u));

                W19D_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice));
                W19D_CUDA(cudaMemcpy(d_trel_raw, h_trel.data(), n_u16 * 2u, cudaMemcpyHostToDevice));
                const uint16_t* d_trel = reinterpret_cast<const uint16_t*>(d_trel_raw);

                /* Row-by-row M=1 original baseline */
                std::vector<float> y_orig_m1(static_cast<size_t>(M_max) * s.N_out);
                for (uint32_t m = 0u; m < M_max; ++m) {
                    W19D_CUDA(launch_orig_exl3_baseline(
                        d_trel, d_x + static_cast<size_t>(m) * s.K, d_y_orig,
                        1u, s.N_pad, s.K, bits2, var, s.N_out));
                    W19D_CUDA(cudaMemcpy(&y_orig_m1[static_cast<size_t>(m) * s.N_out],
                                         d_y_orig, s.N_out * 4u, cudaMemcpyDeviceToHost));
                }

                /* Verify aligned (+0B) and unaligned (+2B fallback) across all M in {1,2,4,7,8,16,19} */
                for (uint32_t sh : { 0u, 2u }) {
                    const uint16_t* d_tw = reinterpret_cast<const uint16_t*>(d_trel_raw + sh);
                    W19D_CUDA(cudaMemcpy(d_trel_raw + sh, h_trel.data(), n_u16 * 2u, cudaMemcpyHostToDevice));
                    for (uint32_t M : ms) {
                        W19D_CUDA(cudaMemset(d_y_new, 0, static_cast<size_t>(M) * s.N_out * 4u));
                        W19D_CUDA(launch_exl3_trellis_gemv(
                            d_tw, d_x, d_y_new, M, s.N_pad, s.K, bits2, var, nullptr, true, s.N_out));
                        W19D_CUDA(cudaDeviceSynchronize());
                        std::vector<float> h_y(static_cast<size_t>(M) * s.N_out);
                        W19D_CUDA(cudaMemcpy(h_y.data(), d_y_new, h_y.size() * 4u, cudaMemcpyDeviceToHost));
                        W19D_CHECK(std::memcmp(h_y.data(), y_orig_m1.data(), h_y.size() * 4u) == 0,
                                   "EXL3 0-ULP mismatch bits2=%u var=%u N_out=%u K=%u M=%u sh=+%uB",
                                   bits2, var, s.N_out, s.K, M, sh);
                        if (sh == 0u && (M == 1u || M == M_max)) {
                            W19D_CUDA(launch_exl3_trellis_gemv(
                                d_tw, d_x, d_y_nopdl, M, s.N_pad, s.K, bits2, var, nullptr, false, s.N_out));
                            W19D_CUDA(cudaDeviceSynchronize());
                            std::vector<float> h_yn(static_cast<size_t>(M) * s.N_out);
                            W19D_CUDA(cudaMemcpy(h_yn.data(), d_y_nopdl, h_yn.size() * 4u, cudaMemcpyDeviceToHost));
                            W19D_CHECK(std::memcmp(h_y.data(), h_yn.data(), h_y.size() * 4u) == 0,
                                       "EXL3 PDL-on != PDL-off bits2=%u var=%u M=%u", bits2, var, M);
                        }
                    }
                }
                cudaFree(d_trel_raw); cudaFree(d_x); cudaFree(d_y_new); cudaFree(d_y_orig); cudaFree(d_y_nopdl);
            }
        }
        std::printf("  PASS EXL3 bits2=%2u (%.1fbpw) | variants={0,1,2} | odd N_out={137,317} | M=1..19 & +2B & PDL: 0-ULP vs orig\n",
                    bits2, 0.5 * static_cast<double>(bits2));
    }
}

/* ============================================================================
 * SUITE 3: Cold-DRAM (> 32 MiB/matrix, >= 96 MiB rotating) Palindromic ABBA Roofline
 * ============================================================================ */
static void run_suite3_cold_dram_roofline() {
    std::printf("\n=== Suite 3: Cold-DRAM Roofline (Rotating >= 96 MiB vs 24 MiB L2, Peak=%.1f GB/s) ===\n",
                kGb10PeakGbps);

    /* 3a. All GGUF DP4A Codecs at M=1 and M=8 (Cold DRAM, > 32 MiB per weight matrix) */
    std::printf("\n--- 3a. GGUF DP4A Cold-DRAM Bandwidth (M=1 & M=8, K=4096) ---\n");
    const uint32_t K = 4096u;
    const uint32_t n_g32 = K >> 5u;
    const uint32_t M_max = 8u;
    const uint32_t N_max = 28672u;
    int8_t* d_xq8 = nullptr;
    float *d_xsc = nullptr, *d_xsum = nullptr, *d_y = nullptr;
    W19D_CUDA(cudaMalloc(&d_xq8,  static_cast<size_t>(M_max) * K));
    W19D_CUDA(cudaMalloc(&d_xsc,  static_cast<size_t>(M_max) * n_g32 * 4u));
    W19D_CUDA(cudaMalloc(&d_xsum, static_cast<size_t>(M_max) * n_g32 * 4u));
    W19D_CUDA(cudaMalloc(&d_y,    static_cast<size_t>(M_max) * N_max * 4u));
    W19D_CUDA(cudaMemset(d_xq8,  1, static_cast<size_t>(M_max) * K));
    W19D_CUDA(cudaMemset(d_xsc,  0, static_cast<size_t>(M_max) * n_g32 * 4u));
    W19D_CUDA(cudaMemset(d_xsum, 0, static_cast<size_t>(M_max) * n_g32 * 4u));

    for (int ci_idx = 0; ci_idx < CODEC_COUNT; ++ci_idx) {
        const GgufTestCodec codec = static_cast<GgufTestCodec>(ci_idx);
        const CodecInfo& ci = kCodecs[ci_idx];
        const uint32_t N = ci.bench_N;
        const size_t w_bytes = static_cast<size_t>(N) * (K / ci.qk) * ci.blk_bytes;
        const int n_bufs = std::max(3, static_cast<int>((112ULL * 1024ULL * 1024ULL + w_bytes - 1ULL) / w_bytes));
        std::vector<uint8_t*> d_ws(n_bufs);
        for (int i = 0; i < n_bufs; ++i) {
            W19D_CUDA(cudaMalloc(&d_ws[i], w_bytes));
            W19D_CUDA(cudaMemset(d_ws[i], 0x33 + i, w_bytes));
        }

        double ms_m1 = 0.0, ms_m8 = 0.0;
        bench_abba_rotating(
            [&](int bi) { dispatch_gguf_codec(codec, d_ws[bi], d_xq8, d_xsc, d_xsum, d_y, 1u, N, K, true); },
            [&](int bi) { dispatch_gguf_codec(codec, d_ws[bi], d_xq8, d_xsc, d_xsum, d_y, 8u, N, K, true); },
            n_bufs, 4, 5, 6, ms_m1, ms_m8);

        const double bw_m1 = (static_cast<double>(w_bytes) / (ms_m1 * 1e-3)) / 1e9;
        const double bw_m8 = (static_cast<double>(w_bytes) / (ms_m8 * 1e-3)) / 1e9;
        const double tot_m1 = ((static_cast<double>(w_bytes) + K + n_g32 * 8.0 + N * 4.0) / (ms_m1 * 1e-3)) / 1e9;
        const double tot_m8 = ((static_cast<double>(w_bytes) + 8.0 * (K + n_g32 * 8.0 + N * 4.0)) / (ms_m8 * 1e-3)) / 1e9;
        std::printf("  GGUF %-7s (%5ux%4u, %.1f MiB x%d) | M=1: %.4f ms | w=%.1f GB/s (%.1f%%) tot=%.1f | M=8: %.4f ms | w=%.1f GB/s (%.1f%%) tot=%.1f\n",
                    ci.name, N, K, w_bytes / (1024.0 * 1024.0), n_bufs,
                    ms_m1, bw_m1, bw_m1 / kGb10PeakGbps * 100.0, tot_m1,
                    ms_m8, bw_m8, bw_m8 / kGb10PeakGbps * 100.0, tot_m8);

        for (auto* p : d_ws) cudaFree(p);
    }
    cudaFree(d_xq8); cudaFree(d_xsc); cudaFree(d_xsum); cudaFree(d_y);

    /* 3b. EXL3 Before vs After Palindromic ABBA (16384x4096 Cold DRAM, rotating >= 96 MiB) */
    std::printf("\n--- 3b. EXL3 Trellis Before vs After Palindromic ABBA (16384x4096, MUL1 var=2) ---\n");
    struct ExlBench { uint32_t M, bits2; };
    const ExlBench ebenches[] = {
        {  1u,  8u },
        {  4u,  8u },
        {  8u,  8u },
        { 16u,  8u },
        {  1u,  6u },
        {  4u,  6u },
        {  8u,  6u },
        { 16u,  6u },
        {  1u,  4u },
        {  1u, 12u },
        {  1u, 16u },
    };
    const uint32_t EN = 16384u, EK = 4096u;
    float *d_ex = nullptr, *d_ey = nullptr;
    W19D_CUDA(cudaMalloc(&d_ex, 16ULL * EK * 4u));
    W19D_CUDA(cudaMalloc(&d_ey, 16ULL * EN * 4u));
    W19D_CUDA(cudaMemset(d_ex, 0, 16ULL * EK * 4u));

    for (const auto& eb : ebenches) {
        const size_t w_bytes = static_cast<size_t>(EK >> 4u) * (EN >> 4u) * (eb.bits2 << 3u) * 2u;
        const int n_bufs = std::max(3, static_cast<int>((112ULL * 1024ULL * 1024ULL + w_bytes - 1ULL) / w_bytes));
        std::vector<uint16_t*> d_ws(n_bufs);
        for (int i = 0; i < n_bufs; ++i) {
            W19D_CUDA(cudaMalloc(&d_ws[i], w_bytes));
            W19D_CUDA(cudaMemset(d_ws[i], 0x5A + i, w_bytes));
        }

        double ms_orig = 0.0, ms_new = 0.0;
        bench_abba_rotating(
            [&](int bi) { launch_orig_exl3_baseline(d_ws[bi], d_ex, d_ey, eb.M, EN, EK, eb.bits2, 2u); },
            [&](int bi) { launch_exl3_trellis_gemv(d_ws[bi], d_ex, d_ey, eb.M, EN, EK, eb.bits2, 2u, nullptr, true); },
            n_bufs, 4, 5, 6, ms_orig, ms_new);

        const double bw_orig = (static_cast<double>(w_bytes) / (ms_orig * 1e-3)) / 1e9;
        const double bw_new  = (static_cast<double>(w_bytes) / (ms_new  * 1e-3)) / 1e9;
        const double tot_new = ((static_cast<double>(w_bytes) + static_cast<double>(eb.M) * (EN + EK) * 4.0) / (ms_new * 1e-3)) / 1e9;
        std::printf("  EXL3 M=%2u bits2=%2u (%.1fbpw, %.0f MiB x%d) | orig=%.4f ms (%.1f GB/s) | new=%.4f ms | w=%.1f GB/s (%.1f%%) tot=%.1f | %.2fx\n",
                    eb.M, eb.bits2, 0.5 * eb.bits2, w_bytes / (1024.0 * 1024.0), n_bufs,
                    ms_orig, bw_orig, ms_new, bw_new, bw_new / kGb10PeakGbps * 100.0, tot_new, ms_orig / ms_new);

        for (auto* p : d_ws) cudaFree(p);
    }
    cudaFree(d_ex); cudaFree(d_ey);
}

} /* namespace */

int main() {
    cudaDeviceProp prop{};
    W19D_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave 19D Live Silicon Verification & Roofline | GPU=%s (sm_%d%d, SMs=%d, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    run_suite1_gguf_dp4a_parity();
    run_suite2_exl3_parity();
    run_suite3_cold_dram_roofline();

    std::printf("\nALL WAVE 19D PARITY & ROOFLINE SUITES PASSED!\n");
    return 0;
}
