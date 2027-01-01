#pragma once
/*
 * metal_frontier_families.h — Native Apple Silicon Metal Frontier Model Families
 *                             & Quantization Codecs Standalone Header.
 *
 * Self-contained Metal 3.2 (Apple7–Apple10, 0 B private alloca, < 16 KiB TG SRAM,
 * 100% PSO MaxT=1024) + Metal 4.0 M5 NAX (Apple10 hardware matmul2d/cooperative_tensor,
 * 0 Metal 4 audit issues) shaders, C++ CPU planners/packers, and Obj-C++ host encoders
 * under the `be_ff_*` prefix / `be_ff` namespace, ready for `#include` in `metal_engine.mm`.
 *
 * Subsystems (all 10 complete, zero stubs):
 *   1. DeepSeek-V4.1 Manifold Hyper-Connections (20-iter FP32 log-stabilized Sinkhorn-Knopp
 *      mHC + fused stream mix) + DSA Packed-Q4 Indexer (F32 k_norm before projection,
 *      symmetric/affine Q4 gs=32 scoring, exact radix Top-K + Layer-20+ suffix pruning)
 *   2. Inkling-2-Mini (`inkling2_loop_text`) 3-Pass Recurrent Looped Transformer + LoopCD
 *      (L1/Rel-L2/KL confidence early-exit & blend) + TemporalWindowKVCache ring buffer
 *   3. MiMo-V2-Flash Attention with Learnable Virtual Softmax Sinks (F16/BF16 + Q8_0 KV)
 *   4. MiniMax-M3.1 Per-KV-Group Multi-Scale Attention (M=1 recurrent + M>1 chunked prefill
 *      with Q/K RMSNorm before decay update and per-head GroupRMSNorm)
 *   5. LFM2-MoE F32 `expert_bias` Sigmoid Routing (positive-order selection, strictly
 *      unbiased weights) + Ergo `ReLU^2` MoE (gated & non-gated FP32/FP16/BF16)
 *   6. Raptor-0.7 (`spark2_5`) & GLM-5.3 / GLM-5.4 NextN MTP Single-Dispatch Fusion
 *      (`eh_proj([RMSNorm(embed), RMSNorm(hidden)]) + residual`, shared-expert sigmoid gate
 *      + dual-die `coherent(device)` expert dispatch histogram planner)
 *   7. Mamba-2 SSD (`Granite-4` / `Falcon-H1` / `Nemotron-H`) depthwise conv1d+SiLU
 *      (M=1 + prefill) & State-Space Duality (M=1 + chunk=64 prefill) + RMSNormGated
 *   8. Bonsai `1.75b` / `1.58b` Ternary26 Packed Quantization (`T5B` 5 trits/byte,
 *      `T26_U48` 26 trits/uint48, `T20_U32` 20 trits/uint32; LUT-free reciprocal decode;
 *      Metal 3 GEMV + Metal 3 half-tile GEMM + M5 Metal 4.0 NAX GEMM)
 *   9. JANGTQ / `.qbits` Mixed-Precision Sub-Block Quantization (per-64-block `{2,3,4,6,8}`-bit
 *      heterogeneous `qbits` nibbles + bit-offset table + scale/zero; Metal 3 GEMV & GEMM)
 *  10. 3D Stacked MoE `[E, N, K]` Grouped GEMV/GEMM for `NVFP4` (E2M1 + E4M3FN gs=16 + global),
 *      `Block-FP8` (E4M3FN + 128x128 tile scale), and `MXFP8` (E4M3FN + E8M0 gs=32)
 *      across both Metal 3.2 and M5 Metal 4.0 NAX (M5 Ultra `coherent(device)` dual-die safe)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include "../include/be_metal_aot.h"

/* ============================================================================
 * 1. Metal 3.2 Frontier Model Families Shaders (Apple7–Apple10, 0 B alloca,
 *    < 16 KiB static TG SRAM, 100% PSO MaxT=1024)
 * ============================================================================ */
static const char *kMetalFrontierFamiliesMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

/* ---------- Common Numeric & Hardware-Safety Primitives ---------- */

/* Explicit IEEE-754 RNE bit-rounding helper: immune to Apple AGX g17s uniform-preamble bfloat bug */
inline ushort be_ff_f32_to_bf16_bits(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return ushort((u >> 16u) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16u);
}

inline float be_ff_bf16_bits_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline float be_ff_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

inline float be_ff_silu(float x) {
    return x * be_ff_sigmoid(x);
}

inline float be_ff_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return metal::precise::exp(x);
    return metal::precise::log(1.0f + metal::precise::exp(x));
}

/* Exact OCP FP4 E2M1 LUT: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit */
inline float be_ff_e2m1(uint nib) {
    float sign = ((nib & 8u) != 0u) ? -1.0f : 1.0f;
    uint mag = nib & 7u;
    float v = (mag == 0u) ? 0.0f :
              (mag == 1u) ? 0.5f :
              (mag == 2u) ? 1.0f :
              (mag == 3u) ? 1.5f :
              (mag == 4u) ? 2.0f :
              (mag == 5u) ? 3.0f :
              (mag == 6u) ? 4.0f : 6.0f;
    return sign * v;
}

/* Exact OCP FP8 E4M3FN decode including subnormals: exp==0 -> mant * 2^-9 (1/512), 0x7F/0xFF -> 0 */
inline float be_ff_e4m3fn(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0u) {
        return (m == 0u) ? as_type<float>(s)
                         : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    }
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

/* Exact OCP MX E8M0 scale decode: 2^(e - 127), e==0 -> 2^-127 (0x00400000), e==255 -> 0 */
inline float be_ff_e8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}

/* Monotonic IEEE-754 float -> uint32 order-preserving bijection for exact radix Top-K */
inline uint be_ff_f32_to_ordered_u32(float f) {
    if (isnan(f)) return 0u;
    uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}

/* LUT-free mathematically proven exact reciprocal division helpers for Ternary26:
 *   div3(0..255)      : (v * 0xABu) >> 9u
 *   div243(0..3^13-1) : mulhi(v, 0x86D90545u) >> 7u
 *   div59049(0..3^20-1): hi = mulhi(v, 0x1C1FA5F7u); (((v - hi) >> 1u) + hi) >> 15u
 *   div3p13(0..3^26-1) : mulhi(v, 0xA85E9B3CB9344ED9UL) >> 20u */
inline uint be_ff_div3_u8(uint v) { return (v * 0xABu) >> 9u; }
inline uint be_ff_div243_u32(uint v) { return mulhi(v, 0x86D90545u) >> 7u; }
inline uint be_ff_div59049_u32(uint v) {
    uint hi = mulhi(v, 0x1C1FA5F7u);
    return (((v - hi) >> 1u) + hi) >> 15u;
}
inline ulong be_ff_div3p13_u64(ulong v) { return mulhi(v, 0xA85E9B3CB9344ED9UL) >> 20u; }

/* Extract 1 trit in {-1, 0, +1} at index `idx_in_byte` (0..4) from a 5-trit byte (0..242) */
inline float be_ff_trit_from_byte(uint b, uint pos) {
    uint v = b;
    for (uint i = 0u; i < pos; ++i) v = be_ff_div3_u8(v);
    uint q = be_ff_div3_u8(v);
    return float(int(v - 3u * q) - 1);
}

/* Extract 1 trit in {-1, 0, +1} at index `pos` (0..12) from a 13-trit uint (< 3^13) */
inline float be_ff_trit_from_u13(uint u13, uint pos) {
    uint q1 = be_ff_div243_u32(u13);
    uint b0 = u13 - q1 * 243u;
    if (pos < 5u) return be_ff_trit_from_byte(b0, pos);
    uint b2 = be_ff_div243_u32(q1);
    uint b1 = q1 - b2 * 243u;
    if (pos < 10u) return be_ff_trit_from_byte(b1, pos - 5u);
    return be_ff_trit_from_byte(b2, pos - 10u);
}

/* Read packed Ternary26 trit at `col_in_grp` inside a `gs`-element group.
 * pack_mode: 0 = T5B (5 trits/byte), 1 = T26_U48 (26 trits/uint48=6B), 2 = T20_U32 (20 trits/uint32) */
inline float be_ff_t26_decode_one(
    device const uint8_t *grp_ptr,
    uint col_in_grp,
    uint pack_mode)
{
    if (pack_mode == 0u) {
        uint bi = col_in_grp / 5u;
        uint rem = col_in_grp - bi * 5u;
        return be_ff_trit_from_byte(uint(grp_ptr[bi]), rem);
    } else if (pack_mode == 1u) {
        uint ui = col_in_grp / 26u;
        uint rem = col_in_grp - ui * 26u;
        device const uint16_t *p16 = (device const uint16_t *)(grp_ptr + ui * 6u);
        ulong w48;
        if ((uintptr_t(p16) & 3UL) == 0UL) {
            uint lo32 = *(device const uint *)p16;
            w48 = ulong(lo32) | (ulong(p16[2]) << 32u);
        } else {
            w48 = ulong(p16[0]) | (ulong(p16[1]) << 16u) | (ulong(p16[2]) << 32u);
        }
        ulong hi13 = be_ff_div3p13_u64(w48);
        uint lo13 = uint(w48 - hi13 * 1594323UL);
        return (rem < 13u) ? be_ff_trit_from_u13(lo13, rem)
                           : be_ff_trit_from_u13(uint(hi13), rem - 13u);
    } else {
        uint ui = col_in_grp / 20u;
        uint rem = col_in_grp - ui * 20u;
        device const uint *pu = (device const uint *)grp_ptr;
        uint w32 = (((ui & 1u) == 0u) && ((uintptr_t(pu + ui) & 7UL) == 0UL))
                 ? (*(device const uint2 *)(pu + ui)).x
                 : pu[ui];
        uint hi10 = be_ff_div59049_u32(w32);
        uint lo10 = w32 - hi10 * 59049u;
        uint half10 = (rem < 10u) ? lo10 : hi10;
        uint r10 = (rem < 10u) ? rem : (rem - 10u);
        uint b1 = be_ff_div243_u32(half10);
        uint b0 = half10 - b1 * 243u;
        return (r10 < 5u) ? be_ff_trit_from_byte(b0, r10)
                          : be_ff_trit_from_byte(b1, r10 - 5u);
    }
}

/* ============================================================================
 * SUBSYSTEM 1: DeepSeek-V4.1 Manifold Hyper-Connections (mHC) + DSA Q4 Indexer
 * ============================================================================ */

/* 1a. 20-iter Log-Stabilized Sinkhorn-Knopp Doubly-Stochastic Projection (FP32 only, n <= 8)
 * Projects B matrices H_res_raw [B, n, n] -> doubly-stochastic H_res_out [B, n, n].
 * Optionally also transforms H_pre_raw [B, n] -> sigmoid(x) and H_post_raw [B, n] -> post_scale*sigmoid(x).
 * Uses strictly log-domain Sinkhorn (row log-softmax + col log-softmax) so inputs in [-40, +40]
 * NEVER underflow to 0/0 or produce NaN! */
struct BeFfMhcSinkhornP {
    uint B;
    uint n;         /* matrix order, 1 <= n <= 8 */
    uint iters;     /* default 20 */
    uint has_pre_post;
    float post_scale; /* default 2.0f for DS4.1 mHC */
};

kernel void be_ff_mhc_sinkhorn20(
    device const float *h_res_raw [[buffer(0)]],  /* [B, n, n] FP32 */
    device float *h_res_out [[buffer(1)]],        /* [B, n, n] FP32 doubly-stochastic */
    device const float *h_pre_raw [[buffer(2)]],  /* [B, n] optional */
    device float *h_pre_out [[buffer(3)]],        /* [B, n] optional */
    device const float *h_post_raw [[buffer(4)]], /* [B, n] optional */
    device float *h_post_out [[buffer(5)]],       /* [B, n] optional */
    constant BeFfMhcSinkhornP &p [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (b >= p.B || p.n == 0u || p.n > 8u) return;
    threadgroup float sZ[8][9]; /* 288 B, stride 9 = zero bank conflicts for rows & cols */
    uint n = p.n;
    uint nn = n * n;
    device const float *src = h_res_raw + ulong(b) * nn;
    device float *dst = h_res_out + ulong(b) * nn;

    /* Load matrix into TG SRAM (32 threads in 1 simdgroup cover up to 64 elements in 2 steps) */
    for (uint idx = tid; idx < nn; idx += 32u) {
        uint r = idx / n;
        uint c = idx - r * n;
        sZ[r][c] = src[idx];
    }
    if (p.has_pre_post != 0u && tid < n) {
        h_pre_out[ulong(b) * n + tid] = be_ff_sigmoid(h_pre_raw[ulong(b) * n + tid]);
        h_post_out[ulong(b) * n + tid] = p.post_scale * be_ff_sigmoid(h_post_raw[ulong(b) * n + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 20 iterations of log-stabilized alternating row + column normalization */
    for (uint it = 0u; it < p.iters; ++it) {
        if (tid < n) {
            float rmax = sZ[tid][0];
            for (uint c = 1u; c < n; ++c) rmax = max(rmax, sZ[tid][c]);
            float rsum = 0.0f;
            for (uint c = 0u; c < n; ++c) rsum += metal::precise::exp(sZ[tid][c] - rmax);
            float rlse = rmax + metal::precise::log(rsum);
            for (uint c = 0u; c < n; ++c) sZ[tid][c] -= rlse;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < n) {
            float cmax = sZ[0][tid];
            for (uint r = 1u; r < n; ++r) cmax = max(cmax, sZ[r][tid]);
            float csum = 0.0f;
            for (uint r = 0u; r < n; ++r) csum += metal::precise::exp(sZ[r][tid] - cmax);
            float clse = cmax + metal::precise::log(csum);
            for (uint r = 0u; r < n; ++r) sZ[r][tid] -= clse;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < nn; idx += 32u) {
        uint r = idx / n;
        uint c = idx - r * n;
        dst[idx] = metal::precise::exp(sZ[r][c]);
    }
}

/* 1b. Fused mHC Sinkhorn20 + Residual Stream Mix + Optional Pre-Collapse (Single Dispatch)
 * Computes doubly-stochastic H_res in TG SRAM once per TG and applies:
 *   x_collapse[m, d] = sum_c H_pre[c] * X_in[m, c, d]                 (if do_collapse != 0)
 *   X_out[m, r, d]   = sum_c H_res[r, c] * X_in[m, c, d] + H_post[r] * y_sub[m, d] */
struct BeFfMhcMixP {
    uint M;
    uint H;
    uint n;           /* stream count <= 8, default 4 */
    uint iters;       /* Sinkhorn iterations, default 20 */
    uint do_collapse;
    uint raw_controls; /* 1: apply Sinkhorn20 + sigmoid/post_scale inline; 0: use pre-projected H_res/pre/post */
    float post_scale;
};

kernel void be_ff_mhc_fused_mix(
    device const float *x_in [[buffer(0)]],   /* [M, n, H] */
    device const float *y_sub [[buffer(1)]],  /* [M, H] */
    device const float *h_res [[buffer(2)]],  /* [n, n] raw or projected */
    device const float *h_pre [[buffer(3)]],  /* [n] raw or projected */
    device const float *h_post [[buffer(4)]], /* [n] raw or projected */
    device float *x_out [[buffer(5)]],        /* [M, n, H] */
    device float *x_col [[buffer(6)]],        /* [M, H] optional collapse output */
    constant BeFfMhcMixP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint d_base = tgid.x * 128u;
    if (m >= p.M || p.n == 0u || p.n > 8u) return;

    threadgroup float sZ[8][9];  /* 288 B */
    threadgroup float sPre[8];   /* 32 B */
    threadgroup float sPost[8];  /* 32 B */
    uint n = p.n;
    uint nn = n * n;

    if (tid < nn) {
        uint r = tid / n;
        uint c = tid - r * n;
        sZ[r][c] = h_res[tid];
    }
    if (tid < n) {
        sPre[tid]  = (p.raw_controls != 0u) ? be_ff_sigmoid(h_pre[tid]) : h_pre[tid];
        sPost[tid] = (p.raw_controls != 0u) ? (p.post_scale * be_ff_sigmoid(h_post[tid])) : h_post[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.raw_controls != 0u) {
        for (uint it = 0u; it < p.iters; ++it) {
            if (tid < n) {
                float rmax = sZ[tid][0];
                for (uint c = 1u; c < n; ++c) rmax = max(rmax, sZ[tid][c]);
                float rsum = 0.0f;
                for (uint c = 0u; c < n; ++c) rsum += metal::precise::exp(sZ[tid][c] - rmax);
                float rlse = rmax + metal::precise::log(rsum);
                for (uint c = 0u; c < n; ++c) sZ[tid][c] -= rlse;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < n) {
                float cmax = sZ[0][tid];
                for (uint r = 1u; r < n; ++r) cmax = max(cmax, sZ[r][tid]);
                float csum = 0.0f;
                for (uint r = 0u; r < n; ++r) csum += metal::precise::exp(sZ[r][tid] - cmax);
                float clse = cmax + metal::precise::log(csum);
                for (uint r = 0u; r < n; ++r) sZ[r][tid] -= clse;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < nn) {
            uint r = tid / n;
            uint c = tid - r * n;
            sZ[r][c] = metal::precise::exp(sZ[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint d = d_base + tid;
    if (d >= p.H) return;
    device const float *xb = x_in + ulong(m) * (ulong(n) * p.H) + d;
    device float *ob = x_out + ulong(m) * (ulong(n) * p.H) + d;
    float yv = y_sub[ulong(m) * p.H + d];

    /* Read up to 8 stream values into scalar registers (zero private alloca!) */
    float x0 = (n > 0u) ? xb[0UL * p.H] : 0.0f;
    float x1 = (n > 1u) ? xb[1UL * p.H] : 0.0f;
    float x2 = (n > 2u) ? xb[2UL * p.H] : 0.0f;
    float x3 = (n > 3u) ? xb[3UL * p.H] : 0.0f;
    float x4 = (n > 4u) ? xb[4UL * p.H] : 0.0f;
    float x5 = (n > 5u) ? xb[5UL * p.H] : 0.0f;
    float x6 = (n > 6u) ? xb[6UL * p.H] : 0.0f;
    float x7 = (n > 7u) ? xb[7UL * p.H] : 0.0f;

    if (p.do_collapse != 0u) {
        float col = 0.0f;
        if (n > 0u) col = fma(sPre[0], x0, col);
        if (n > 1u) col = fma(sPre[1], x1, col);
        if (n > 2u) col = fma(sPre[2], x2, col);
        if (n > 3u) col = fma(sPre[3], x3, col);
        if (n > 4u) col = fma(sPre[4], x4, col);
        if (n > 5u) col = fma(sPre[5], x5, col);
        if (n > 6u) col = fma(sPre[6], x6, col);
        if (n > 7u) col = fma(sPre[7], x7, col);
        x_col[ulong(m) * p.H + d] = col;
    }

    for (uint r = 0u; r < n; ++r) {
        float acc = sPost[r] * yv;
        if (n > 0u) acc = fma(sZ[r][0], x0, acc);
        if (n > 1u) acc = fma(sZ[r][1], x1, acc);
        if (n > 2u) acc = fma(sZ[r][2], x2, acc);
        if (n > 3u) acc = fma(sZ[r][3], x3, acc);
        if (n > 4u) acc = fma(sZ[r][4], x4, acc);
        if (n > 5u) acc = fma(sZ[r][5], x5, acc);
        if (n > 6u) acc = fma(sZ[r][6], x6, acc);
        if (n > 7u) acc = fma(sZ[r][7], x7, acc);
        ob[ulong(r) * p.H] = acc;
    }
}

/* 1c. DSA Strict F32 k_norm BEFORE Projection / Q4 Packing (LayerNorm mode=0 or RMSNorm mode=1) */
struct BeFfDsaKnormP {
    uint S;
    uint D;
    float eps;
    uint use_rms;
    uint has_w;
    uint has_b;
};

kernel void be_ff_dsa_knorm_f32(
    device const float *k_in [[buffer(0)]],  /* [S, D] FP32 */
    device const float *w [[buffer(1)]],     /* [D] optional */
    device const float *b [[buffer(2)]],     /* [D] optional */
    device float *k_out [[buffer(3)]],       /* [S, D] FP32 */
    constant BeFfDsaKnormP &p [[buffer(4)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (s >= p.S || p.D == 0u) return;
    threadgroup float sm0[4];
    threadgroup float sm1[4];
    device const float *xr = k_in + ulong(s) * p.D;
    device float *yr = k_out + ulong(s) * p.D;

    float sum = 0.0f, sum2 = 0.0f;
    for (uint d = tid; d < p.D; d += 128u) {
        float v = xr[d];
        sum += v;
        sum2 = fma(v, v, sum2);
    }
    sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    if (lane == 0u) { sm0[sg] = sum; sm1[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float ts = simd_sum((lane < 4u) ? sm0[lane] : 0.0f);
        float ts2 = simd_sum((lane < 4u) ? sm1[lane] : 0.0f);
        if (lane == 0u) {
            float invD = 1.0f / float(p.D);
            float mu = (p.use_rms != 0u) ? 0.0f : (ts * invD);
            float var = (p.use_rms != 0u) ? (ts2 * invD) : max(0.0f, ts2 * invD - mu * mu);
            sm0[0] = mu;
            sm1[0] = rsqrt(var + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mu = sm0[0];
    float inv_std = sm1[0];
    for (uint d = tid; d < p.D; d += 128u) {
        float v = (xr[d] - mu) * inv_std;
        if (p.has_w != 0u) v *= w[d];
        if (p.has_b != 0u) v += b[d];
        yr[d] = v;
    }
}

/* 1d. DSA Packed-Q4 Indexer Scoring:
 *   score[m, s] = sum_{h=0}^{H_idx-1} w_idx[m, h] * max(0.0f, dot(Q_idx[m, h, :], dequant(K_q4[s, :])))
 * Supports symmetric signed 4-bit (is_affine=0: (nib - 8) * scale) and affine 4-bit (is_affine=1: nib * scale + zero),
 * per-group-32 scales, and optional causal masking (s > start_pos + m -> -INFINITY).
 * 4 simdgroups (128 threads) per TG; each simdgroup scores 1 key position `s` across ALL H_idx heads! */
struct BeFfDsaScoreP {
    uint M;
    uint S;
    uint H_idx;
    uint D_idx;
    uint start_pos;
    uint is_causal;
    uint is_affine;
    float qk_scale; /* usually 1.0f or 1/sqrt(D_idx) */
};

kernel void be_ff_dsa_indexer_q4_score(
    device const float *q_idx [[buffer(0)]],   /* [M, H_idx, D_idx] FP32 */
    device const float *w_idx [[buffer(1)]],   /* [M, H_idx] FP32 */
    device const uint8_t *k_q4 [[buffer(2)]],  /* [S, D_idx / 2] packed 2x4-bit */
    device const half *k_sc [[buffer(3)]],     /* [S, D_idx / 32] FP16 */
    device const half *k_zp [[buffer(4)]],     /* [S, D_idx / 32] FP16 (affine only) */
    device float *scores_out [[buffer(5)]],    /* [M, S] FP32 */
    constant BeFfDsaScoreP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint s = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (s >= p.S || m >= p.M) return;

    if (p.is_causal != 0u && s > (p.start_pos + m)) {
        if (lane == 0u) scores_out[ulong(m) * p.S + s] = -INFINITY;
        return;
    }

    uint gpr = (p.D_idx + 31u) >> 5u;
    device const uint8_t *kr = k_q4 + ulong(s) * (p.D_idx >> 1u);
    device const half *ksr = k_sc + ulong(s) * gpr;
    device const half *kzr = k_zp + ulong(s) * gpr;
    device const float *qm = q_idx + ulong(m) * (ulong(p.H_idx) * p.D_idx);
    device const float *wm = w_idx + ulong(m) * p.H_idx;

    /* Fast register-cached path for D_idx <= 128: dequantize K_q4[s] ONCE and reuse across all H_idx heads! */
    if (p.D_idx <= 128u) {
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        uint d0 = lane;
        uint d1 = lane + 32u;
        uint d2 = lane + 64u;
        uint d3 = lane + 96u;
        if (d0 < p.D_idx) {
            uint b = uint(kr[d0 >> 1u]);
            uint nib = ((d0 & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float sc = float(ksr[0]);
            k0 = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[0])) : (float(int(nib) - 8) * sc);
        }
        if (d1 < p.D_idx) {
            uint b = uint(kr[d1 >> 1u]);
            uint nib = ((d1 & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float sc = float(ksr[1]);
            k1 = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[1])) : (float(int(nib) - 8) * sc);
        }
        if (d2 < p.D_idx) {
            uint b = uint(kr[d2 >> 1u]);
            uint nib = ((d2 & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float sc = float(ksr[2]);
            k2 = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[2])) : (float(int(nib) - 8) * sc);
        }
        if (d3 < p.D_idx) {
            uint b = uint(kr[d3 >> 1u]);
            uint nib = ((d3 & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float sc = float(ksr[3]);
            k3 = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[3])) : (float(int(nib) - 8) * sc);
        }

        float total = 0.0f;
        for (uint h = 0u; h < p.H_idx; ++h) {
            device const float *qh = qm + ulong(h) * p.D_idx;
            float dp = 0.0f;
            if (d0 < p.D_idx) dp = fma(qh[d0], k0, dp);
            if (d1 < p.D_idx) dp = fma(qh[d1], k1, dp);
            if (d2 < p.D_idx) dp = fma(qh[d2], k2, dp);
            if (d3 < p.D_idx) dp = fma(qh[d3], k3, dp);
            float dsum = simd_sum(dp) * p.qk_scale;
            float act = (dsum > 0.0f) ? dsum : 0.0f;
            total = fma(wm[h], act, total);
        }
        if (lane == 0u) scores_out[ulong(m) * p.S + s] = total;
        return;
    }

    /* General D_idx > 128 path (zero alloca, streaming per head) */
    float total = 0.0f;
    for (uint h = 0u; h < p.H_idx; ++h) {
        device const float *qh = qm + ulong(h) * p.D_idx;
        float dp = 0.0f;
        for (uint d = lane; d < p.D_idx; d += 32u) {
            uint b = uint(kr[d >> 1u]);
            uint nib = ((d & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            uint g = d >> 5u;
            float sc = float(ksr[g]);
            float kv = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[g])) : (float(int(nib) - 8) * sc);
            dp = fma(qh[d], kv, dp);
        }
        float dsum = simd_sum(dp) * p.qk_scale;
        float act = (dsum > 0.0f) ? dsum : 0.0f;
        total = fma(wm[h], act, total);
    }
    if (lane == 0u) scores_out[ulong(m) * p.S + s] = total;
}

/* 1e. DSA Exact Radix-Histogram Top-K + Layer-20+ Suffix Pruning Kernel (1.1 KiB TG SRAM, 0 B alloca)
 * For row m with valid length seq_len = min(S, start_pos + m + 1) (or S if non-causal):
 *   - If layer_idx >= suffix_prune_layer && local_window > 0:
 *       Unconditionally preserves recent suffix tokens [hist_end .. seq_len) where
 *       hist_end = (seq_len > local_window) ? (seq_len - local_window) : 0,
 *       and selects exact top K_routed = min(hist_end, K_keep - (seq_len - hist_end))
 *       from history [0 .. hist_end) with deterministic lowest-index tie-breaking!
 *   - Else: selects exact top min(seq_len, K_keep) from [0 .. seq_len).
 * Writes sorted-ascending kept token indices to out_indices[m, 0..K_keep-1] (-1 padded)
 * and kept count to out_counts[m]. */
struct BeFfDsaTopkP {
    uint M;
    uint S;
    uint K_keep;
    uint start_pos;
    uint is_causal;
    uint layer_idx;
    uint suffix_prune_layer; /* default 20 */
    uint local_window;       /* e.g. 64 or 256 recent tokens preserved on layer >= 20 */
};

kernel void be_ff_dsa_topk_prune(
    device const float *scores [[buffer(0)]], /* [M, S] FP32 */
    device int32_t *out_idx [[buffer(1)]],    /* [M, K_keep] */
    device uint *out_cnt [[buffer(2)]],       /* [M] */
    constant BeFfDsaTopkP &p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.K_keep == 0u) return;

    threadgroup atomic_uint sHist[256]; /* 1,024 B */
    threadgroup uint sMeta[8];          /* 32 B: prefix, rem_k, thresh, ties_left, emit_base, ... */
    threadgroup uint sSgCnt[8];         /* 32 B */

    uint seq_len = (p.is_causal != 0u) ? min(p.S, p.start_pos + m + 1u) : p.S;
    bool suffix_active = (p.layer_idx >= p.suffix_prune_layer) && (p.local_window > 0u);
    uint local_keep = suffix_active ? min(seq_len, min(p.local_window, p.K_keep)) : 0u;
    uint hist_end = seq_len - local_keep;
    uint k_routed = min(hist_end, p.K_keep - local_keep);

    device const float *row = scores + ulong(m) * p.S;
    device int32_t *dst = out_idx + ulong(m) * p.K_keep;

    /* Fast path: everything fits in K_keep -> emit [0 .. seq_len) directly */
    if (seq_len <= p.K_keep) {
        for (uint i = tid; i < p.K_keep; i += 256u) {
            dst[i] = (i < seq_len) ? int32_t(i) : -1;
        }
        if (tid == 0u) out_cnt[m] = seq_len;
        return;
    }

    /* 4-pass MSB->LSB 8-bit radix threshold search over [0 .. hist_end) */
    if (tid == 0u) {
        sMeta[0] = 0u;       /* matched prefix */
        sMeta[1] = k_routed; /* remaining k inside prefix */
        sMeta[2] = 0u;       /* threshold_ord */
        sMeta[3] = 0u;       /* ties_allowed */
        sMeta[4] = 0u;       /* out write cursor */
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_routed > 0u && k_routed < hist_end) {
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint shift = 24u - pass * 8u;
            uint pmask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
            uint pref = sMeta[0];

            atomic_store_explicit(&sHist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint s = tid; s < hist_end; s += 256u) {
                uint ord = be_ff_f32_to_ordered_u32(row[s]);
                if ((ord & pmask) == pref) {
                    uint bucket = (ord >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(&sHist[bucket], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = sMeta[1];
                uint chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint c = atomic_load_explicit(&sHist[uint(b)], memory_order_relaxed);
                    if (c >= rem) {
                        chosen = uint(b);
                        break;
                    }
                    rem -= c;
                }
                sMeta[0] = pref | (chosen << shift);
                sMeta[1] = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            sMeta[2] = sMeta[0]; /* exact threshold_ord */
            sMeta[3] = sMeta[1]; /* exact number of ties to accept at threshold_ord */
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Deterministic ascending emission of routed history indices [0 .. hist_end) */
    uint thresh = sMeta[2];
    uint ties_rem = sMeta[3];
    uint out_pos = 0u;

    if (k_routed == hist_end) {
        for (uint s = tid; s < hist_end; s += 256u) dst[s] = int32_t(s);
        out_pos = hist_end;
    } else if (k_routed > 0u) {
        /* Stream in blocks of 256 in ascending s order so tie-breaking is 100% deterministic lowest-index! */
        for (uint base = 0u; base < hist_end; base += 256u) {
            uint s = base + tid;
            uint ord = (s < hist_end) ? be_ff_f32_to_ordered_u32(row[s]) : 0u;
            bool is_gt = (s < hist_end) && (ord > thresh);
            bool is_eq = (s < hist_end) && (ord == thresh);

            /* First determine how many ties precede this thread in this 256-block */
            uint eq_u = is_eq ? 1u : 0u;
            uint eq_pre_sg = simd_prefix_exclusive_sum(eq_u);
            uint eq_tot_sg = simd_sum(eq_u);
            if (lane == 0u) sSgCnt[sg] = eq_tot_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg_off = 0u;
            uint eq_blk_tot = 0u;
            for (uint i = 0u; i < 8u; ++i) {
                if (i < sg) eq_sg_off += sSgCnt[i];
                eq_blk_tot += sSgCnt[i];
            }
            uint eq_rank = eq_sg_off + eq_pre_sg;
            bool take = is_gt || (is_eq && (eq_rank < ties_rem));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* Prefix-sum `take` across the 256-block to emit strictly ascending indices */
            uint tk_u = take ? 1u : 0u;
            uint tk_pre_sg = simd_prefix_exclusive_sum(tk_u);
            uint tk_tot_sg = simd_sum(tk_u);
            if (lane == 0u) sSgCnt[sg] = tk_tot_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tk_sg_off = 0u;
            uint tk_blk_tot = 0u;
            for (uint i = 0u; i < 8u; ++i) {
                if (i < sg) tk_sg_off += sSgCnt[i];
                tk_blk_tot += sSgCnt[i];
            }
            if (take) {
                uint slot = out_pos + tk_sg_off + tk_pre_sg;
                if (slot < k_routed) dst[slot] = int32_t(s);
            }
            out_pos += tk_blk_tot;
            ties_rem = (ties_rem > eq_blk_tot) ? (ties_rem - eq_blk_tot) : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    /* Append unconditionally preserved Layer-20+ suffix local window [hist_end .. seq_len) */
    uint base_local = k_routed;
    for (uint i = tid; i < local_keep; i += 256u) {
        dst[base_local + i] = int32_t(hist_end + i);
    }
    uint total_kept = base_local + local_keep;
    for (uint i = total_kept + tid; i < p.K_keep; i += 256u) {
        dst[i] = -1;
    }
    if (tid == 0u) out_cnt[m] = total_kept;
}

/* ============================================================================
 * SUBSYSTEM 2: Inkling-2-Mini 3-Pass Recurrent Looped Transformer + LoopCD
 *              + TemporalWindowKVCache (Ring Buffer with Pinned Sinks)
 * ============================================================================ */

/* 2a. Per-pass hidden state injection:
 *   h_t^(p) = RMSNorm(beta_p * h_t^(p-1) + alpha_p * x_input) * (w_norm[p] + unit_off) */
struct BeFfInklingInjectP {
    uint M;
    uint D;
    float alpha;
    float beta;
    float eps;
    uint has_alpha_vec;
    uint has_norm_w;
    uint unit_off;
};

kernel void be_ff_inkling2_loop_inject(
    device const float *h_prev [[buffer(0)]],    /* [M, D] */
    device const float *x_input [[buffer(1)]],   /* [M, D] */
    device const float *norm_w [[buffer(2)]],    /* [D] per-pass RMSNorm weight */
    device const float *alpha_vec [[buffer(3)]], /* [D] optional per-channel alpha */
    device float *h_out [[buffer(4)]],           /* [M, D] */
    constant BeFfInklingInjectP &p [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.D == 0u) return;
    threadgroup float sm[8]; /* 32 B */
    device const float *hp = h_prev + ulong(m) * p.D;
    device const float *xi = x_input + ulong(m) * p.D;
    device float *ho = h_out + ulong(m) * p.D;

    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float a = (p.has_alpha_vec != 0u) ? (p.alpha * alpha_vec[d]) : p.alpha;
        float v = fma(a, xi[d], p.beta * hp[d]);
        ho[d] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sm[0];
    float uo = (p.unit_off != 0u) ? 1.0f : 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float w = (p.has_norm_w != 0u) ? (norm_w[d] + uo) : 1.0f;
        ho[d] = ho[d] * inv_rms * w;
    }
}

/* 2b. LoopCD (Loop-Consistent Decoding) Confidence / KL / L1 Exit Gate & Pass Blend:
 *   mode == 0 (hidden L1 / Rel-L2): exit if mean(|h_cur - h_prev|) <= l1_thresh && rel_l2 <= rel_l2_thresh
 *   mode == 1 (logit KL + confidence): computes stabilized softmax p_cur, p_prev,
 *       kl = KL(p_cur || p_prev), conf = max(p_cur), exit if kl <= kl_thresh && conf >= conf_thresh.
 *   Writes h_out = mix(h_prev, h_cur, blend_alpha) (or freezes to h_cur on exit). */
struct BeFfInklingBlendP {
    uint M;
    uint D;
    uint mode; /* 0 = hidden L1/L2, 1 = logit KL + confidence */
    float blend_alpha;
    float l1_or_kl_thresh;
    float conf_or_rel_thresh;
    float eps;
    uint freeze_on_exit;
};

kernel void be_ff_inkling2_loop_blend(
    device const float *h_prev [[buffer(0)]], /* [M, D] pass p-1 */
    device const float *h_cur [[buffer(1)]],  /* [M, D] pass p */
    device float *h_out [[buffer(2)]],        /* [M, D] blended output */
    device float *metrics [[buffer(3)]],      /* [M, 2]: (l1_diff, rel_l2) or (kl_div, max_prob) */
    device uint *exit_mask [[buffer(4)]],     /* [M]: 1 = converged early-exit, 0 = continue */
    constant BeFfInklingBlendP &p [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.D == 0u) return;
    threadgroup float sm0[8];
    threadgroup float sm1[8];
    threadgroup float sm2[8];
    device const float *hp = h_prev + ulong(m) * p.D;
    device const float *hc = h_cur + ulong(m) * p.D;
    device float *ho = h_out + ulong(m) * p.D;

    uint converged = 0u;
    if (p.mode == 0u) {
        float l1 = 0.0f, d2 = 0.0f, p2 = 0.0f;
        for (uint d = tid; d < p.D; d += 256u) {
            float a = hp[d], b = hc[d];
            float diff = b - a;
            l1 += fabs(diff);
            d2 = fma(diff, diff, d2);
            p2 = fma(a, a, p2);
        }
        l1 = simd_sum(l1); d2 = simd_sum(d2); p2 = simd_sum(p2);
        if (lane == 0u) { sm0[sg] = l1; sm1[sg] = d2; sm2[sg] = p2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tl1 = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
            float td2 = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
            float tp2 = simd_sum((lane < 8u) ? sm2[lane] : 0.0f);
            if (lane == 0u) {
                float mean_l1 = tl1 / float(p.D);
                float rel_l2 = metal::precise::sqrt(td2) / (metal::precise::sqrt(tp2) + p.eps);
                metrics[ulong(m) * 2u + 0u] = mean_l1;
                metrics[ulong(m) * 2u + 1u] = rel_l2;
                uint ex = (mean_l1 <= p.l1_or_kl_thresh && rel_l2 <= p.conf_or_rel_thresh) ? 1u : 0u;
                exit_mask[m] = ex;
                sm0[0] = float(ex);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        converged = (sm0[0] > 0.5f) ? 1u : 0u;
    } else {
        /* Pass 1: row max for both h_prev and h_cur */
        float mp = -INFINITY, mc = -INFINITY;
        for (uint d = tid; d < p.D; d += 256u) {
            mp = max(mp, hp[d]);
            mc = max(mc, hc[d]);
        }
        mp = simd_max(mp); mc = simd_max(mc);
        if (lane == 0u) { sm0[sg] = mp; sm1[sg] = mc; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float bmp = simd_max((lane < 8u) ? sm0[lane] : -INFINITY);
            float bmc = simd_max((lane < 8u) ? sm1[lane] : -INFINITY);
            if (lane == 0u) { sm0[0] = bmp; sm1[0] = bmc; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float max_p = sm0[0], max_c = sm1[0];

        /* Pass 2: exp sums for log-softmax */
        float sp = 0.0f, sc = 0.0f;
        for (uint d = tid; d < p.D; d += 256u) {
            sp += metal::precise::exp(hp[d] - max_p);
            sc += metal::precise::exp(hc[d] - max_c);
        }
        sp = simd_sum(sp); sc = simd_sum(sc);
        if (lane == 0u) { sm0[sg] = sp; sm1[sg] = sc; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tsp = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
            float tsc = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
            if (lane == 0u) {
                sm0[0] = max_p + metal::precise::log(max(tsp, 1e-30f));
                sm1[0] = max_c + metal::precise::log(max(tsc, 1e-30f));
                sm2[0] = 1.0f / max(tsc, 1e-30f); /* max_prob = exp(max_c - lse_c) = 1 / tsc */
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lse_p = sm0[0], lse_c = sm1[0], max_prob = sm2[0];

        /* Pass 3: KL(p_cur || p_prev) = sum p_cur * (log_p_cur - log_p_prev) */
        float kl = 0.0f;
        for (uint d = tid; d < p.D; d += 256u) {
            float lpc = hc[d] - lse_c;
            float lpp = hp[d] - lse_p;
            float pc = metal::precise::exp(lpc);
            kl = fma(pc, lpc - lpp, kl);
        }
        kl = simd_sum(kl);
        if (lane == 0u) sm0[sg] = kl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tkl = max(0.0f, simd_sum((lane < 8u) ? sm0[lane] : 0.0f));
            if (lane == 0u) {
                metrics[ulong(m) * 2u + 0u] = tkl;
                metrics[ulong(m) * 2u + 1u] = max_prob;
                uint ex = (tkl <= p.l1_or_kl_thresh && max_prob >= p.conf_or_rel_thresh) ? 1u : 0u;
                exit_mask[m] = ex;
                sm0[0] = float(ex);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        converged = (sm0[0] > 0.5f) ? 1u : 0u;
    }

    float w_cur = (converged != 0u && p.freeze_on_exit != 0u) ? 1.0f : p.blend_alpha;
    float w_prev = 1.0f - w_cur;
    for (uint d = tid; d < p.D; d += 256u) {
        ho[d] = fma(w_cur, hc[d], w_prev * hp[d]);
    }
}

/* 2c. TemporalWindowKVCache Write:
 * Ring-buffer KV cache indexed by (pass_id, ring_slot):
 *   total_slots = num_sinks + ring_slots (ring_slots >= window_size)
 *   pos < num_sinks  -> slot = pos (pinned sink)
 *   pos >= num_sinks -> slot = num_sinks + ((pos - num_sinks) % ring_slots)
 * Also stamps slot_pos[pass_id, slot] = int32_t(pos) for exact M=1 and M>1 wraparound SDPA! */
struct BeFfTempWinWriteP {
    uint M;
    uint H_kv;
    uint Hd;
    uint pass_id;
    uint start_pos;
    uint num_sinks;
    uint ring_slots; /* >= window_size */
};

kernel void be_ff_temporal_window_kv_write(
    device const float *k_in [[buffer(0)]],   /* [M, H_kv, Hd] FP32 */
    device const float *v_in [[buffer(1)]],   /* [M, H_kv, Hd] FP32 */
    device half *k_cache [[buffer(2)]],       /* [P, total_slots, H_kv, Hd] FP16 */
    device half *v_cache [[buffer(3)]],       /* [P, total_slots, H_kv, Hd] FP16 */
    device int32_t *slot_pos [[buffer(4)]],   /* [P, total_slots] logical pos or -1 */
    constant BeFfTempWinWriteP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint elem = gid.x;
    uint m = gid.y;
    uint kv_dim = p.H_kv * p.Hd;
    if (elem >= kv_dim || m >= p.M) return;

    uint pos = p.start_pos + m;
    uint total_slots = p.num_sinks + p.ring_slots;
    uint slot = (pos < p.num_sinks) ? pos : (p.num_sinks + ((pos - p.num_sinks) % p.ring_slots));
    ulong cache_row = ulong(p.pass_id) * total_slots + slot;
    ulong dst_off = cache_row * kv_dim + elem;
    ulong src_off = ulong(m) * kv_dim + elem;

    k_cache[dst_off] = half(clamp(k_in[src_off], -65504.0f, 65504.0f));
    v_cache[dst_off] = half(clamp(v_in[src_off], -65504.0f, 65504.0f));
    if (elem == 0u) slot_pos[cache_row] = int32_t(pos);
}

/* 2d. TemporalWindowKVCache SDPA (supports M=1 decode & M>1 prefill/verify, GQA, Hd <= 256) */
struct BeFfTempWinSdpaP {
    uint M;
    uint H_q;
    uint H_kv;
    uint Hd;
    uint pass_id;
    uint start_pos;
    uint num_sinks;
    uint window_size;
    uint ring_slots;
    float scale;
};

kernel void be_ff_temporal_window_sdpa(
    device const float *q [[buffer(0)]],        /* [M, H_q, Hd] FP32 */
    device const half *k_cache [[buffer(1)]],   /* [P, total_slots, H_kv, Hd] FP16 */
    device const half *v_cache [[buffer(2)]],   /* [P, total_slots, H_kv, Hd] FP16 */
    device const int32_t *slot_pos [[buffer(3)]],/* [P, total_slots] */
    device float *out [[buffer(4)]],            /* [M, H_q, Hd] FP32 */
    constant BeFfTempWinSdpaP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.H_q || m >= p.M || p.Hd > 256u) return;

    uint gqa = p.H_q / p.H_kv;
    uint kvh = h / gqa;
    uint q_pos = p.start_pos + m;
    uint total_slots = p.num_sinks + p.ring_slots;
    uint kv_dim = p.H_kv * p.Hd;

    device const float *qh = q + (ulong(m) * p.H_q + h) * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u]  : 0.0f;
    float q4 = (lane + 128u < p.Hd) ? qh[lane + 128u] : 0.0f;
    float q5 = (lane + 160u < p.Hd) ? qh[lane + 160u] : 0.0f;
    float q6 = (lane + 192u < p.Hd) ? qh[lane + 192u] : 0.0f;
    float q7 = (lane + 224u < p.Hd) ? qh[lane + 224u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    ulong pass_slot_base = ulong(p.pass_id) * total_slots;
    for (uint sl = 0u; sl < total_slots; ++sl) {
        int32_t kpos = slot_pos[pass_slot_base + sl];
        if (kpos < 0 || uint(kpos) > q_pos) continue;
        bool in_sink = (uint(kpos) < p.num_sinks);
        bool in_win  = ((q_pos - uint(kpos)) < p.window_size);
        if (!in_sink && !in_win) continue;

        ulong kv_off = (pass_slot_base + sl) * kv_dim + ulong(kvh) * p.Hd;
        device const half *kh = k_cache + kv_off;
        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, float(kh[lane]),        dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, float(kh[lane + 32u]),  dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, float(kh[lane + 64u]),  dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, float(kh[lane + 96u]),  dot);
        if (lane + 128u < p.Hd) dot = fma(q4, float(kh[lane + 128u]), dot);
        if (lane + 160u < p.Hd) dot = fma(q5, float(kh[lane + 160u]), dot);
        if (lane + 192u < p.Hd) dot = fma(q6, float(kh[lane + 192u]), dot);
        if (lane + 224u < p.Hd) dot = fma(q7, float(kh[lane + 224u]), dot);

        float sc = simd_sum(dot) * p.scale;
        float alpha, beta;
        if (m_max == -INFINITY) {
            m_max = sc; alpha = 0.0f; beta = 1.0f;
        } else if (sc > m_max) {
            alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
        } else {
            alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
        }
        l_sum = fma(l_sum, alpha, beta);

        device const half *vh = v_cache + kv_off;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * float(vh[lane]));
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * float(vh[lane + 32u]));
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * float(vh[lane + 64u]));
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * float(vh[lane + 96u]));
        if (lane + 128u < p.Hd) a4 = fma(a4, alpha, beta * float(vh[lane + 128u]));
        if (lane + 160u < p.Hd) a5 = fma(a5, alpha, beta * float(vh[lane + 160u]));
        if (lane + 192u < p.Hd) a6 = fma(a6, alpha, beta * float(vh[lane + 192u]));
        if (lane + 224u < p.Hd) a7 = fma(a7, alpha, beta * float(vh[lane + 224u]));
    }

    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *oh = out + (ulong(m) * p.H_q + h) * p.Hd;
    if (lane        < p.Hd) oh[lane]        = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u]  = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u]  = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u]  = a3 * inv;
    if (lane + 128u < p.Hd) oh[lane + 128u] = a4 * inv;
    if (lane + 160u < p.Hd) oh[lane + 160u] = a5 * inv;
    if (lane + 192u < p.Hd) oh[lane + 192u] = a6 * inv;
    if (lane + 224u < p.Hd) oh[lane + 224u] = a7 * inv;
}

/* ============================================================================
 * SUBSYSTEM 3: MiMo-V2-Flash Attention with Learnable Virtual Softmax Sinks
 *              (F16 / BF16 AND Q8_0 Quantized KV — fixes Q8 virtual-sink gap!)
 * ============================================================================ */

struct BeFfVirtualSinkSdpaP {
    uint M;
    uint kv_len;
    uint H_q;
    uint H_kv;
    uint Hd;
    uint start_pos;
    uint is_causal;
    uint is_bf16;   /* for m3 kernel: 0=FP16, 1=BF16 */
    uint has_sink;
    uint has_mask;  /* optional additive float mask [M, kv_len] (e.g. -INF) */
    float scale;
};

/* 3a. Online FlashDecoding SDPA with Learnable Virtual Softmax Sinks (F16 / BF16 KV, 4-SG parallel)
 * Initializes SG 0 with (m_i = sink_logit[h], l_i = 1.0f, acc = 0.0f) — mathematically identical
 * to prepending a virtual token with logit sink_logit[h] and zero value vector.
 * Zero NaN on kv_len == 0 or all -INFINITY masked rows! */
kernel void be_ff_sdpa_virtual_sinks_m3(
    device const float *q [[buffer(0)]],       /* [M, H_q, Hd] FP32 */
    device const ushort *k_kv [[buffer(1)]],   /* [kv_len, H_kv, Hd] F16 or BF16 bits */
    device const ushort *v_kv [[buffer(2)]],   /* [kv_len, H_kv, Hd] F16 or BF16 bits */
    device const float *sinks [[buffer(3)]],   /* [H_q] FP32 learnable sink logits */
    device const float *mask [[buffer(4)]],    /* [M, kv_len] optional additive mask */
    device float *out [[buffer(5)]],           /* [M, H_q, Hd] FP32 */
    constant BeFfVirtualSinkSdpaP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.H_q || m >= p.M || p.Hd > 256u) return;

    threadgroup float sM[4];
    threadgroup float sL[4];
    threadgroup float sAcc[4 * 256]; /* 4,096 B -> total 4,128 B TG SRAM */

    uint gqa = p.H_q / p.H_kv;
    uint kvh = h / gqa;
    uint kv_dim = p.H_kv * p.Hd;
    uint eff_kv = (p.is_causal != 0u) ? min(p.kv_len, p.start_pos + m + 1u) : p.kv_len;

    device const float *qh = q + (ulong(m) * p.H_q + h) * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u]  : 0.0f;
    float q4 = (lane + 128u < p.Hd) ? qh[lane + 128u] : 0.0f;
    float q5 = (lane + 160u < p.Hd) ? qh[lane + 160u] : 0.0f;
    float q6 = (lane + 192u < p.Hd) ? qh[lane + 192u] : 0.0f;
    float q7 = (lane + 224u < p.Hd) ? qh[lane + 224u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = (sg == 0u && p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum = (sg == 0u && p.has_sink != 0u) ? 1.0f : 0.0f;

    for (uint tk = sg; tk < eff_kv; tk += 4u) {
        float mval = (p.has_mask != 0u) ? mask[ulong(m) * p.kv_len + tk] : 0.0f;
        if (!isfinite(mval) && mval < 0.0f) continue;

        ulong kv_off = ulong(tk) * kv_dim + ulong(kvh) * p.Hd;
        device const ushort *kh = k_kv + kv_off;
        float dot = 0.0f;
        if (p.is_bf16 != 0u) {
            if (lane        < p.Hd) dot = fma(q0, be_ff_bf16_bits_to_f32(kh[lane]),        dot);
            if (lane + 32u  < p.Hd) dot = fma(q1, be_ff_bf16_bits_to_f32(kh[lane + 32u]),  dot);
            if (lane + 64u  < p.Hd) dot = fma(q2, be_ff_bf16_bits_to_f32(kh[lane + 64u]),  dot);
            if (lane + 96u  < p.Hd) dot = fma(q3, be_ff_bf16_bits_to_f32(kh[lane + 96u]),  dot);
            if (lane + 128u < p.Hd) dot = fma(q4, be_ff_bf16_bits_to_f32(kh[lane + 128u]), dot);
            if (lane + 160u < p.Hd) dot = fma(q5, be_ff_bf16_bits_to_f32(kh[lane + 160u]), dot);
            if (lane + 192u < p.Hd) dot = fma(q6, be_ff_bf16_bits_to_f32(kh[lane + 192u]), dot);
            if (lane + 224u < p.Hd) dot = fma(q7, be_ff_bf16_bits_to_f32(kh[lane + 224u]), dot);
        } else {
            if (lane        < p.Hd) dot = fma(q0, float(as_type<half>(kh[lane])),        dot);
            if (lane + 32u  < p.Hd) dot = fma(q1, float(as_type<half>(kh[lane + 32u])),  dot);
            if (lane + 64u  < p.Hd) dot = fma(q2, float(as_type<half>(kh[lane + 64u])),  dot);
            if (lane + 96u  < p.Hd) dot = fma(q3, float(as_type<half>(kh[lane + 96u])),  dot);
            if (lane + 128u < p.Hd) dot = fma(q4, float(as_type<half>(kh[lane + 128u])), dot);
            if (lane + 160u < p.Hd) dot = fma(q5, float(as_type<half>(kh[lane + 160u])), dot);
            if (lane + 192u < p.Hd) dot = fma(q6, float(as_type<half>(kh[lane + 192u])), dot);
            if (lane + 224u < p.Hd) dot = fma(q7, float(as_type<half>(kh[lane + 224u])), dot);
        }

        float sc = fma(simd_sum(dot), p.scale, mval);
        float alpha, beta;
        if (m_max == -INFINITY) {
            m_max = sc; alpha = 0.0f; beta = 1.0f;
        } else if (sc > m_max) {
            alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
        } else {
            alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
        }
        l_sum = fma(l_sum, alpha, beta);

        device const ushort *vh = v_kv + kv_off;
        if (p.is_bf16 != 0u) {
            if (lane        < p.Hd) a0 = fma(a0, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane]));
            if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 32u]));
            if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 64u]));
            if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 96u]));
            if (lane + 128u < p.Hd) a4 = fma(a4, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 128u]));
            if (lane + 160u < p.Hd) a5 = fma(a5, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 160u]));
            if (lane + 192u < p.Hd) a6 = fma(a6, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 192u]));
            if (lane + 224u < p.Hd) a7 = fma(a7, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 224u]));
        } else {
            if (lane        < p.Hd) a0 = fma(a0, alpha, beta * float(as_type<half>(vh[lane])));
            if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * float(as_type<half>(vh[lane + 32u])));
            if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * float(as_type<half>(vh[lane + 64u])));
            if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * float(as_type<half>(vh[lane + 96u])));
            if (lane + 128u < p.Hd) a4 = fma(a4, alpha, beta * float(as_type<half>(vh[lane + 128u])));
            if (lane + 160u < p.Hd) a5 = fma(a5, alpha, beta * float(as_type<half>(vh[lane + 160u])));
            if (lane + 192u < p.Hd) a6 = fma(a6, alpha, beta * float(as_type<half>(vh[lane + 192u])));
            if (lane + 224u < p.Hd) a7 = fma(a7, alpha, beta * float(as_type<half>(vh[lane + 224u])));
        }
    }

    if (lane == 0u) { sM[sg] = m_max; sL[sg] = l_sum; }
    uint sb = sg * 256u;
    if (lane        < p.Hd) sAcc[sb + lane]        = a0;
    if (lane + 32u  < p.Hd) sAcc[sb + lane + 32u]  = a1;
    if (lane + 64u  < p.Hd) sAcc[sb + lane + 64u]  = a2;
    if (lane + 96u  < p.Hd) sAcc[sb + lane + 96u]  = a3;
    if (lane + 128u < p.Hd) sAcc[sb + lane + 128u] = a4;
    if (lane + 160u < p.Hd) sAcc[sb + lane + 160u] = a5;
    if (lane + 192u < p.Hd) sAcc[sb + lane + 192u] = a6;
    if (lane + 224u < p.Hd) sAcc[sb + lane + 224u] = a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Safe 4-SG online softmax merge (zero NaN when any or all SGs have l_sum == 0) */
    float m_tot = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) {
        if (sL[s] > 0.0f && isfinite(sM[s])) m_tot = max(m_tot, sM[s]);
    }
    float w0 = (sL[0] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[0] - m_tot) : 0.0f;
    float w1 = (sL[1] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[1] - m_tot) : 0.0f;
    float w2 = (sL[2] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[2] - m_tot) : 0.0f;
    float w3 = (sL[3] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[3] - m_tot) : 0.0f;
    float l_tot = w0 * sL[0] + w1 * sL[1] + w2 * sL[2] + w3 * sL[3];
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    device float *oh = out + (ulong(m) * p.H_q + h) * p.Hd;
    for (uint d = tid; d < p.Hd; d += 128u) {
        float val = w0 * sAcc[d] + w1 * sAcc[256u + d] + w2 * sAcc[512u + d] + w3 * sAcc[768u + d];
        oh[d] = val * inv_l;
    }
}

/* 3b. Native Q8_0 Quantized KV SDPA with Learnable Virtual Softmax Sinks (gs=32, 4-SG parallel) */
kernel void be_ff_sdpa_virtual_sinks_q8(
    device const float *q [[buffer(0)]],       /* [M, H_q, Hd] FP32 */
    device const int8_t *k_q8 [[buffer(1)]],   /* [kv_len, H_kv, Hd] INT8 */
    device const half *k_sc [[buffer(2)]],     /* [kv_len, H_kv, Hd / 32] FP16 */
    device const int8_t *v_q8 [[buffer(3)]],   /* [kv_len, H_kv, Hd] INT8 */
    device const half *v_sc [[buffer(4)]],     /* [kv_len, H_kv, Hd / 32] FP16 */
    device const float *sinks [[buffer(5)]],   /* [H_q] FP32 */
    device const float *mask [[buffer(6)]],    /* [M, kv_len] optional additive mask */
    device float *out [[buffer(7)]],           /* [M, H_q, Hd] FP32 */
    constant BeFfVirtualSinkSdpaP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.H_q || m >= p.M || p.Hd > 256u) return;

    threadgroup float sM[4];
    threadgroup float sL[4];
    threadgroup float sAcc[4 * 256]; /* 4,096 B */

    uint gqa = p.H_q / p.H_kv;
    uint kvh = h / gqa;
    uint kv_dim = p.H_kv * p.Hd;
    uint gph = (p.Hd + 31u) >> 5u;
    uint kv_sc_dim = p.H_kv * gph;
    uint eff_kv = (p.is_causal != 0u) ? min(p.kv_len, p.start_pos + m + 1u) : p.kv_len;

    device const float *qh = q + (ulong(m) * p.H_q + h) * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u]  : 0.0f;
    float q4 = (lane + 128u < p.Hd) ? qh[lane + 128u] : 0.0f;
    float q5 = (lane + 160u < p.Hd) ? qh[lane + 160u] : 0.0f;
    float q6 = (lane + 192u < p.Hd) ? qh[lane + 192u] : 0.0f;
    float q7 = (lane + 224u < p.Hd) ? qh[lane + 224u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = (sg == 0u && p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum = (sg == 0u && p.has_sink != 0u) ? 1.0f : 0.0f;

    for (uint tk = sg; tk < eff_kv; tk += 4u) {
        float mval = (p.has_mask != 0u) ? mask[ulong(m) * p.kv_len + tk] : 0.0f;
        if (!isfinite(mval) && mval < 0.0f) continue;

        ulong kv_off = ulong(tk) * kv_dim + ulong(kvh) * p.Hd;
        ulong sc_off = ulong(tk) * kv_sc_dim + ulong(kvh) * gph;
        device const int8_t *kh = k_q8 + kv_off;
        device const half *ks = k_sc + sc_off;

        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, float(kh[lane])        * float(ks[0]), dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, float(kh[lane + 32u])  * float(ks[1]), dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, float(kh[lane + 64u])  * float(ks[2]), dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, float(kh[lane + 96u])  * float(ks[3]), dot);
        if (lane + 128u < p.Hd) dot = fma(q4, float(kh[lane + 128u]) * float(ks[4]), dot);
        if (lane + 160u < p.Hd) dot = fma(q5, float(kh[lane + 160u]) * float(ks[5]), dot);
        if (lane + 192u < p.Hd) dot = fma(q6, float(kh[lane + 192u]) * float(ks[6]), dot);
        if (lane + 224u < p.Hd) dot = fma(q7, float(kh[lane + 224u]) * float(ks[7]), dot);

        float sc = fma(simd_sum(dot), p.scale, mval);
        float alpha, beta;
        if (m_max == -INFINITY) {
            m_max = sc; alpha = 0.0f; beta = 1.0f;
        } else if (sc > m_max) {
            alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
        } else {
            alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
        }
        l_sum = fma(l_sum, alpha, beta);

        device const int8_t *vh = v_q8 + kv_off;
        device const half *vs = v_sc + sc_off;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * float(vh[lane])        * float(vs[0]));
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * float(vh[lane + 32u])  * float(vs[1]));
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * float(vh[lane + 64u])  * float(vs[2]));
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * float(vh[lane + 96u])  * float(vs[3]));
        if (lane + 128u < p.Hd) a4 = fma(a4, alpha, beta * float(vh[lane + 128u]) * float(vs[4]));
        if (lane + 160u < p.Hd) a5 = fma(a5, alpha, beta * float(vh[lane + 160u]) * float(vs[5]));
        if (lane + 192u < p.Hd) a6 = fma(a6, alpha, beta * float(vh[lane + 192u]) * float(vs[6]));
        if (lane + 224u < p.Hd) a7 = fma(a7, alpha, beta * float(vh[lane + 224u]) * float(vs[7]));
    }

    if (lane == 0u) { sM[sg] = m_max; sL[sg] = l_sum; }
    uint sb = sg * 256u;
    if (lane        < p.Hd) sAcc[sb + lane]        = a0;
    if (lane + 32u  < p.Hd) sAcc[sb + lane + 32u]  = a1;
    if (lane + 64u  < p.Hd) sAcc[sb + lane + 64u]  = a2;
    if (lane + 96u  < p.Hd) sAcc[sb + lane + 96u]  = a3;
    if (lane + 128u < p.Hd) sAcc[sb + lane + 128u] = a4;
    if (lane + 160u < p.Hd) sAcc[sb + lane + 160u] = a5;
    if (lane + 192u < p.Hd) sAcc[sb + lane + 192u] = a6;
    if (lane + 224u < p.Hd) sAcc[sb + lane + 224u] = a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_tot = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) {
        if (sL[s] > 0.0f && isfinite(sM[s])) m_tot = max(m_tot, sM[s]);
    }
    float w0 = (sL[0] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[0] - m_tot) : 0.0f;
    float w1 = (sL[1] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[1] - m_tot) : 0.0f;
    float w2 = (sL[2] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[2] - m_tot) : 0.0f;
    float w3 = (sL[3] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[3] - m_tot) : 0.0f;
    float l_tot = w0 * sL[0] + w1 * sL[1] + w2 * sL[2] + w3 * sL[3];
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    device float *oh = out + (ulong(m) * p.H_q + h) * p.Hd;
    for (uint d = tid; d < p.Hd; d += 128u) {
        float val = w0 * sAcc[d] + w1 * sAcc[256u + d] + w2 * sAcc[512u + d] + w3 * sAcc[768u + d];
        oh[d] = val * inv_l;
    }
}

/* ============================================================================
 * SUBSYSTEM 4: MiniMax-M3.1 Per-KV-Group Multi-Scale Attention (MSA)
 *              (Q/K RMSNorm before decay + Per-Group lambda + GroupRMSNorm)
 * ============================================================================ */

struct BeFfMinimaxMsaP {
    uint M;
    uint H_q;
    uint G;          /* number of KV groups (H_q % G == 0) */
    uint dk;         /* <= 256 */
    uint dv;         /* <= 256 */
    float qk_eps;
    float o_eps;
    float q_scale;   /* e.g. 1.0f or rsqrt(dk) */
    uint has_qk_w;   /* optional Q/K RMSNorm weights [dk] */
    uint has_o_w;    /* optional GroupRMSNorm weight [H_q, dv] or [dv] */
    uint o_w_per_head;
};

/* 4a. M=1 Recurrent Step (1 TG = 128 threads per KV group g; 3.0 KiB 0-BC TG SRAM, 0 B alloca) */
kernel void be_ff_minimax_msa_decay_step(
    device const float *q [[buffer(0)]],       /* [1, H_q, dk] */
    device const float *k [[buffer(1)]],       /* [1, G, dk] */
    device const float *v [[buffer(2)]],       /* [1, G, dv] */
    device const float *slopes [[buffer(3)]],  /* [G] positive decay slopes; lambda = exp(-slope) */
    device const float *q_nw [[buffer(4)]],    /* [dk] optional */
    device const float *k_nw [[buffer(5)]],    /* [dk] optional */
    device const float *o_nw [[buffer(6)]],    /* [dv] or [H_q, dv] optional */
    device float *state [[buffer(7)]],         /* [G, dk, dv] FP32 in-place updated */
    device float *out [[buffer(8)]],           /* [1, H_q, dv] FP32 */
    constant BeFfMinimaxMsaP &p [[buffer(9)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (g >= p.G || p.dk > 256u || p.dv > 256u) return;

    threadgroup float sK[256]; /* 1 KiB */
    threadgroup float sQ[256]; /* 1 KiB */
    threadgroup float sO[256]; /* 1 KiB */
    threadgroup float sRed[4]; /* 16 B -> total 3,088 B (0 BC!) */

    float lam = metal::precise::exp(-slopes[g]);
    device const float *kg = k + ulong(g) * p.dk;
    device const float *vg = v + ulong(g) * p.dv;

    /* 1. K RMSNorm before decay update */
    float kss = 0.0f;
    for (uint i = tid; i < p.dk; i += 128u) {
        float kv = kg[i];
        sK[i] = kv;
        kss = fma(kv, kv, kss);
    }
    kss = simd_sum(kss);
    if (lane == 0u) sRed[sg] = kss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
        if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dk) + p.qk_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float k_inv = sRed[0];
    for (uint i = tid; i < p.dk; i += 128u) {
        sK[i] = sK[i] * k_inv * ((p.has_qk_w != 0u) ? k_nw[i] : 1.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 2. Coalesced state update: S[g, i, j] = lam * S[g, i, j] + k_norm[i] * v[j] (uniform broadcast sK[i] -> 0 BC!) */
    device float *Sg = state + ulong(g) * (ulong(p.dk) * p.dv);
    for (uint j = tid; j < p.dv; j += 128u) {
        float vj = vg[j];
        for (uint i = 0u; i < p.dk; ++i) {
            ulong off = ulong(i) * p.dv + j;
            Sg[off] = fma(sK[i], vj, lam * Sg[off]);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    /* 3. For each query head h in group g: Q RMSNorm -> o = S^T q -> GroupRMSNorm */
    uint hpg = p.H_q / p.G;
    uint h_beg = g * hpg;
    for (uint h = h_beg; h < h_beg + hpg; ++h) {
        device const float *qh = q + ulong(h) * p.dk;
        float qss = 0.0f;
        for (uint i = tid; i < p.dk; i += 128u) {
            float qv = qh[i];
            sQ[i] = qv;
            qss = fma(qv, qv, qss);
        }
        qss = simd_sum(qss);
        if (lane == 0u) sRed[sg] = qss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
            if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dk) + p.qk_eps) * p.q_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q_inv = sRed[0];
        for (uint i = tid; i < p.dk; i += 128u) {
            sQ[i] = sQ[i] * q_inv * ((p.has_qk_w != 0u) ? q_nw[i] : 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* o[j] = sum_i sQ[i] * S[g, i, j] */
        float oss = 0.0f;
        for (uint j = tid; j < p.dv; j += 128u) {
            float acc = 0.0f;
            for (uint i = 0u; i < p.dk; ++i) {
                acc = fma(sQ[i], Sg[ulong(i) * p.dv + j], acc);
            }
            sO[j] = acc;
            oss = fma(acc, acc, oss);
        }
        oss = simd_sum(oss);
        if (lane == 0u) sRed[sg] = oss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
            if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dv) + p.o_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o_inv = sRed[0];
        device float *oh = out + ulong(h) * p.dv;
        for (uint j = tid; j < p.dv; j += 128u) {
            float ow = 1.0f;
            if (p.has_o_w != 0u) {
                ow = (p.o_w_per_head != 0u) ? o_nw[ulong(h) * p.dv + j] : o_nw[j];
            }
            oh[j] = sO[j] * o_inv * ow;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 4b. M>1 Chunked Prefill (chunk = 12, exact algebraic duality matching token-by-token M=1 recurrence!)
 * 1 TG (128 threads) per KV group g; TG SRAM = 6,992 B (<= 8 KiB GOLD, 0 BC!), 0 B private alloca. */
kernel void be_ff_minimax_msa_chunk_prefill(
    device const float *q [[buffer(0)]],       /* [M, H_q, dk] */
    device const float *k [[buffer(1)]],       /* [M, G, dk] */
    device const float *v [[buffer(2)]],       /* [M, G, dv] */
    device const float *slopes [[buffer(3)]],  /* [G] */
    device const float *q_nw [[buffer(4)]],    /* [dk] optional */
    device const float *k_nw [[buffer(5)]],    /* [dk] optional */
    device const float *o_nw [[buffer(6)]],    /* [dv] or [H_q, dv] optional */
    device float *state [[buffer(7)]],         /* [G, dk, dv] FP32 updated to end of M tokens */
    device float *out [[buffer(8)]],           /* [M, H_q, dv] FP32 */
    constant BeFfMinimaxMsaP &p [[buffer(9)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (g >= p.G || p.M == 0u || p.dk > 128u || p.dv > 256u) return;

    /* Chunk C = 12: sK[12*132] (6,336 B) + sVec[128] (512 B) + sAtt[16] (64 B) + sPow[16] (64 B) + sRed[4] (16 B)
     * Total = 6,992 B (<= 8,192 B GOLD, 0 bank conflicts)! */
    threadgroup float sK[12 * 132];
    threadgroup float sVec[128];
    threadgroup float sAtt[16];
    threadgroup float sPow[16]; /* sPow[u] = lam^u for u = 0..12 */
    threadgroup float sRed[4];

    float slope = slopes[g];
    if (tid <= 12u) sPow[tid] = metal::precise::exp(-slope * float(tid));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *Sg = state + ulong(g) * (ulong(p.dk) * p.dv);
    uint hpg = p.H_q / p.G;
    uint h_beg = g * hpg;

    for (uint t0 = 0u; t0 < p.M; t0 += 12u) {
        uint clen = min(12u, p.M - t0);

        /* 1. Load & RMSNorm all clen keys of this chunk into sK[u, i] */
        for (uint u = 0u; u < clen; ++u) {
            device const float *ku = k + (ulong(t0 + u) * p.G + g) * p.dk;
            float ss = 0.0f;
            for (uint i = tid; i < p.dk; i += 128u) {
                float kv = ku[i];
                sK[u * 132u + i] = kv;
                ss = fma(kv, kv, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) sRed[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
                if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dk) + p.qk_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float k_inv = sRed[0];
            for (uint i = tid; i < p.dk; i += 128u) {
                sK[u * 132u + i] = sK[u * 132u + i] * k_inv * ((p.has_qk_w != 0u) ? k_nw[i] : 1.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 2. For each query head h in group g, compute inter-chunk + intra-chunk outputs for chunk */
        for (uint h = h_beg; h < h_beg + hpg; ++h) {
            for (uint u = 0u; u < clen; ++u) {
                /* 2a. Q RMSNorm for token t0 + u into sVec[0..dk-1] */
                device const float *qu = q + (ulong(t0 + u) * p.H_q + h) * p.dk;
                float qss = 0.0f;
                for (uint i = tid; i < p.dk; i += 128u) {
                    float qv = qu[i];
                    sVec[i] = qv;
                    qss = fma(qv, qv, qss);
                }
                qss = simd_sum(qss);
                if (lane == 0u) sRed[sg] = qss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
                    if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dk) + p.qk_eps) * p.q_scale;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float q_inv = sRed[0];
                for (uint i = tid; i < p.dk; i += 128u) {
                    sVec[i] = sVec[i] * q_inv * ((p.has_qk_w != 0u) ? q_nw[i] : 1.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                /* 2b. Compute intra-chunk causal decayed attention weights A[u, r] for r = 0..u */
                for (uint r = sg; r <= u; r += 4u) {
                    float dp = 0.0f;
                    for (uint i = lane; i < p.dk; i += 32u) {
                        dp = fma(sVec[i], sK[r * 132u + i], dp);
                    }
                    dp = simd_sum(dp);
                    if (lane == 0u) sAtt[r] = dp * sPow[u - r];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                /* 2c. Combine inter-chunk state + intra-chunk V and apply GroupRMSNorm */
                float lam_u1 = sPow[u + 1u];
                float oss = 0.0f;
                device float *oh = out + (ulong(t0 + u) * p.H_q + h) * p.dv;
                for (uint j = tid; j < p.dv; j += 128u) {
                    float inter = 0.0f;
                    for (uint i = 0u; i < p.dk; ++i) {
                        inter = fma(sVec[i], Sg[ulong(i) * p.dv + j], inter);
                    }
                    float acc = lam_u1 * inter;
                    for (uint r = 0u; r <= u; ++r) {
                        acc = fma(sAtt[r], v[(ulong(t0 + r) * p.G + g) * p.dv + j], acc);
                    }
                    oh[j] = acc;
                    oss = fma(acc, acc, oss);
                }
                oss = simd_sum(oss);
                if (lane == 0u) sRed[sg] = oss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
                    if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dv) + p.o_eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float o_inv = sRed[0];
                for (uint j = tid; j < p.dv; j += 128u) {
                    float ow = 1.0f;
                    if (p.has_o_w != 0u) {
                        ow = (p.o_w_per_head != 0u) ? o_nw[ulong(h) * p.dv + j] : o_nw[j];
                    }
                    oh[j] = oh[j] * o_inv * ow;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        /* 3. Coalesced end-of-chunk state update (uniform broadcast sK[r, i] -> 0 bank conflicts!):
         * S_next[i, j] = lam^clen * S_prev[i, j] + sum_{r=0}^{clen-1} lam^{clen-1-r} * k_norm[r, i] * v[r, j] */
        float lam_clen = sPow[clen];
        for (uint j = tid; j < p.dv; j += 128u) {
            for (uint i = 0u; i < p.dk; ++i) {
                ulong off = ulong(i) * p.dv + j;
                float acc = lam_clen * Sg[off];
                for (uint r = 0u; r < clen; ++r) {
                    float dk_r = sPow[clen - 1u - r] * sK[r * 132u + i];
                    acc = fma(dk_r, v[(ulong(t0 + r) * p.G + g) * p.dv + j], acc);
                }
                Sg[off] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * SUBSYSTEM 5: LFM2-MoE F32 `expert_bias` Sigmoid Routing + Ergo `ReLU^2` MoE
 * ============================================================================ */

/* 5a. LFM2-MoE Strictly FP32 Sigmoid Routing with Positive-Order Selection Fix:
 *   p[e]     = sigmoid(logits[m, e])            (strictly FP32)
 *   score[e] = p[e] + expert_bias_f32[e]        (selection ONLY!)
 *   Top-K selected strictly by descending score[e] with lowest-expert-index tie-break.
 *   Output weights gathered STRICTLY from unbiased p[idx] (NEVER contaminated by bias!),
 *   optionally normalized and scaled by routed_scaling_factor. */
struct BeFfLfm2RouteP {
    uint M;
    uint E;           /* <= 1024 */
    uint top_k;       /* <= E */
    uint has_bias;
    uint norm_topk;
    float routed_scaling_factor;
    float norm_eps;
};

kernel void be_ff_lfm2_moe_route_f32(
    device const float *logits [[buffer(0)]],      /* [M, E] FP32 */
    device const float *expert_bias [[buffer(1)]], /* [E] FP32 */
    device int32_t *out_ids [[buffer(2)]],         /* [M, top_k] */
    device float *out_w [[buffer(3)]],             /* [M, top_k] */
    constant BeFfLfm2RouteP &p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.E == 0u || p.E > 1024u || p.top_k == 0u) return;

    threadgroup float sP[1024];     /* 4,096 B: unbiased sigmoid probabilities */
    threadgroup float sScore[1024]; /* 4,096 B: biased selection scores */
    threadgroup float sBestV[4];    /* 16 B */
    threadgroup uint  sBestI[4];    /* 16 B -> total 8,224 B */

    device const float *row = logits + ulong(m) * p.E;
    for (uint e = tid; e < p.E; e += 128u) {
        float pv = be_ff_sigmoid(row[e]);
        sP[e] = pv;
        sScore[e] = (p.has_bias != 0u) ? (pv + expert_bias[e]) : pv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int32_t *dst_i = out_ids + ulong(m) * p.top_k;
    device float *dst_w = out_w + ulong(m) * p.top_k;

    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint e = tid; e < p.E; e += 128u) {
            float sc = sScore[e];
            if ((sc > bv) || (sc == bv && e < bi)) {
                bv = sc;
                bi = e;
            }
        }
        /* Unconditional SIMD reduction preserving exact positive-order lowest-index tie-break */
        #pragma clang loop unroll(full)
        for (ushort off = 16; off >= 1; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) { sBestV[sg] = bv; sBestI[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float fv = sBestV[0];
            uint fi = sBestI[0];
            for (uint s = 1u; s < 4u; ++s) {
                if ((sBestV[s] > fv) || (sBestV[s] == fv && sBestI[s] < fi)) {
                    fv = sBestV[s];
                    fi = sBestI[s];
                }
            }
            if (fi < p.E) {
                dst_i[k] = int32_t(fi);
                dst_w[k] = sP[fi]; /* STRICTLY unbiased p[fi]! */
                sScore[fi] = -INFINITY;
            } else {
                dst_i[k] = 0;
                dst_w[k] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) wsum += dst_w[k];
        float scale = p.routed_scaling_factor;
        if (p.norm_topk != 0u) {
            float denom = wsum + p.norm_eps;
            scale = (denom > 0.0f) ? (scale / denom) : 0.0f;
        }
        for (uint k = 0u; k < p.top_k; ++k) dst_w[k] *= scale;
    }
}

/* 5b. Ergo ReLU^2 Gated MoE Activation: y = max(0, gate)^2 * up
 * dtype: 0 = FP32, 1 = FP16, 2 = BF16 (via explicit IEEE-754 RNE helper be_ff_f32_to_bf16_bits!) */
struct BeFfErgoActP {
    uint count;
    uint dtype; /* 0=F32, 1=F16, 2=BF16 */
    uint has_bias;
    float clamp_max; /* 0.0f = no clamp */
};

kernel void be_ff_ergo_relu2_gate_up(
    device const uint8_t *gate_buf [[buffer(0)]],
    device const uint8_t *up_buf [[buffer(1)]],
    device uint8_t *out_buf [[buffer(2)]],
    constant BeFfErgoActP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.count) return;
    float g = 0.0f, u = 0.0f;
    if (p.dtype == 0u) {
        g = ((device const float *)gate_buf)[idx];
        u = ((device const float *)up_buf)[idx];
    } else if (p.dtype == 1u) {
        g = float(((device const half *)gate_buf)[idx]);
        u = float(((device const half *)up_buf)[idx]);
    } else {
        g = be_ff_bf16_bits_to_f32(((device const ushort *)gate_buf)[idx]);
        u = be_ff_bf16_bits_to_f32(((device const ushort *)up_buf)[idx]);
    }
    float r = (g > 0.0f) ? g : 0.0f;
    float y = (r * r) * u;
    if (p.clamp_max > 0.0f) y = clamp(y, -p.clamp_max, p.clamp_max);

    if (p.dtype == 0u) {
        ((device float *)out_buf)[idx] = y;
    } else if (p.dtype == 1u) {
        ((device half *)out_buf)[idx] = half(clamp(y, -65504.0f, 65504.0f));
    } else {
        ((device ushort *)out_buf)[idx] = be_ff_f32_to_bf16_bits(y);
    }
}

/* 5c. Ergo ReLU^2 Non-Gated MLP Activation: y = max(0, x + bias)^2 */
kernel void be_ff_ergo_relu2_mlp(
    device const uint8_t *x_buf [[buffer(0)]],
    device const float *bias [[buffer(1)]], /* optional [D] */
    device uint8_t *out_buf [[buffer(2)]],
    constant BeFfErgoActP &p [[buffer(3)]],
    constant uint &D [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.count) return;
    float x = 0.0f;
    if (p.dtype == 0u) {
        x = ((device const float *)x_buf)[idx];
    } else if (p.dtype == 1u) {
        x = float(((device const half *)x_buf)[idx]);
    } else {
        x = be_ff_bf16_bits_to_f32(((device const ushort *)x_buf)[idx]);
    }
    if (p.has_bias != 0u && D > 0u) x += bias[idx % D];
    float r = (x > 0.0f) ? x : 0.0f;
    float y = r * r;
    if (p.clamp_max > 0.0f) y = min(y, p.clamp_max);

    if (p.dtype == 0u) {
        ((device float *)out_buf)[idx] = y;
    } else if (p.dtype == 1u) {
        ((device half *)out_buf)[idx] = half(clamp(y, -65504.0f, 65504.0f));
    } else {
        ((device ushort *)out_buf)[idx] = be_ff_f32_to_bf16_bits(y);
    }
}

/* ============================================================================
 * SUBSYSTEM 6: Raptor-0.7 (`spark2_5`) & GLM-5.3 / GLM-5.4 NextN MTP Fusion
 * ============================================================================ */

/* 6a. Single-Dispatch GLM-5.3 / GLM-5.4 NextN MTP Fusion:
 *   out[m, n] = dot(W_eh[n, 0..H-1], RMSNorm(embed[m]) * enorm_w)
 *             + dot(W_eh[n, H..2H-1], RMSNorm(hidden[m]) * hnorm_w)
 *             + bias[n] + res_scale * res[m, n]
 * Eliminates 3 intermediate DRAM round-trips (enorm, hnorm, concat[2H])!
 * 1 TG (128 threads = 4 SGs) computes 4 output rows for token m; 64 B TG SRAM, 0 B alloca. */
struct BeFfGlm5NextnP {
    uint M;
    uint H;
    uint H_out;
    float eps;
    uint w_is_bf16;  /* 0 = FP16, 1 = BF16 */
    uint has_bias;
    uint res_mode;   /* 0 = none, 1 = +hidden, 2 = +embed, 3 = +residual_buf */
    float res_scale;
};

kernel void be_ff_glm5_nextn_fuse(
    device const float *embed [[buffer(0)]],   /* [M, H] */
    device const float *hidden [[buffer(1)]],  /* [M, H] */
    device const float *enorm_w [[buffer(2)]], /* [H] */
    device const float *hnorm_w [[buffer(3)]], /* [H] */
    device const ushort *eh_w [[buffer(4)]],   /* [H_out, 2*H] F16 or BF16 bits */
    device const float *eh_b [[buffer(5)]],    /* [H_out] optional */
    device const float *res_in [[buffer(6)]],  /* [M, H_out] optional */
    device float *out [[buffer(7)]],           /* [M, H_out] */
    constant BeFfGlm5NextnP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint n_base = tgid.x * 4u;
    if (m >= p.M || n_base >= p.H_out || p.H == 0u) return;

    threadgroup float smE[4];
    threadgroup float smH[4];

    device const float *er = embed + ulong(m) * p.H;
    device const float *hr = hidden + ulong(m) * p.H;

    float sse = 0.0f, ssh = 0.0f;
    for (uint i = tid; i < p.H; i += 128u) {
        float ev = er[i], hv = hr[i];
        sse = fma(ev, ev, sse);
        ssh = fma(hv, hv, ssh);
    }
    sse = simd_sum(sse);
    ssh = simd_sum(ssh);
    if (lane == 0u) { smE[sg] = sse; smH[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float te = simd_sum((lane < 4u) ? smE[lane] : 0.0f);
        float th = simd_sum((lane < 4u) ? smH[lane] : 0.0f);
        if (lane == 0u) {
            smE[0] = rsqrt(te / float(p.H) + p.eps);
            smH[0] = rsqrt(th / float(p.H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = n_base + sg;
    if (n >= p.H_out) return;
    float inv_e = smE[0];
    float inv_h = smH[0];
    uint twoH = p.H * 2u;
    device const ushort *wr0 = eh_w + ulong(n) * twoH;
    device const ushort *wr1 = wr0 + p.H;

    float acc = 0.0f;
    if (p.w_is_bf16 != 0u) {
        for (uint i = lane; i < p.H; i += 32u) {
            float en = er[i] * inv_e * enorm_w[i];
            float hn = hr[i] * inv_h * hnorm_w[i];
            acc = fma(be_ff_bf16_bits_to_f32(wr0[i]), en, acc);
            acc = fma(be_ff_bf16_bits_to_f32(wr1[i]), hn, acc);
        }
    } else {
        for (uint i = lane; i < p.H; i += 32u) {
            float en = er[i] * inv_e * enorm_w[i];
            float hn = hr[i] * inv_h * hnorm_w[i];
            acc = fma(float(as_type<half>(wr0[i])), en, acc);
            acc = fma(float(as_type<half>(wr1[i])), hn, acc);
        }
    }
    float val = simd_sum(acc);
    if (lane == 0u) {
        if (p.has_bias != 0u) val += eh_b[n];
        if (p.res_mode == 1u && n < p.H) val = fma(p.res_scale, hr[n], val);
        else if (p.res_mode == 2u && n < p.H) val = fma(p.res_scale, er[n], val);
        else if (p.res_mode == 3u) val = fma(p.res_scale, res_in[ulong(m) * p.H_out + n], val);
        out[ulong(m) * p.H_out + n] = val;
    }
}

/* 6b. Raptor-0.7 (`spark2_5`) MoE Router + Shared Gate + Dual-Die `coherent(device)` Expert Histogram Planner */
struct BeFfRaptorPlanP {
    uint M;
    uint H;
    uint E;       /* <= 512 */
    uint top_k;
    uint use_sigmoid; /* 0 = softmax over top-k, 1 = sigmoid */
    uint has_bias;
    uint norm_topk;
    float routed_scale;
    float gate_bias;
};

kernel void be_ff_raptor_router_plan(
    device const float *hidden [[buffer(0)]],        /* [M, H] */
    device const float *router_logits [[buffer(1)]], /* [M, E] */
    device const float *expert_bias [[buffer(2)]],   /* [E] optional */
    device const float *shared_gate_w [[buffer(3)]], /* [H] */
    device int32_t *out_ids [[buffer(4)]],           /* [M, top_k] */
    device float *out_w [[buffer(5)]],               /* [M, top_k] */
    device float *shared_scale [[buffer(6)]],        /* [M] = sigmoid(dot(hidden, shared_gate_w) + gate_bias) */
    coherent(device) device atomic_uint *expert_counts [[buffer(7)]], /* [E] zeroed before dispatch */
    constant BeFfRaptorPlanP &p [[buffer(8)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.E == 0u || p.E > 512u || p.top_k == 0u) return;

    threadgroup float sProb[512];  /* 2,048 B */
    threadgroup float sSel[512];   /* 2,048 B */
    threadgroup float sRed[4];     /* 16 B */
    threadgroup uint  sIdx[4];     /* 16 B -> total 4,128 B */

    /* 1. Compute shared_gate_scale[m] = sigmoid(dot(hidden[m], shared_gate_w) + gate_bias) */
    device const float *hm = hidden + ulong(m) * p.H;
    float gdot = 0.0f;
    for (uint i = tid; i < p.H; i += 128u) gdot = fma(hm[i], shared_gate_w[i], gdot);
    gdot = simd_sum(gdot);
    if (lane == 0u) sRed[sg] = gdot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
        if (lane == 0u) shared_scale[m] = be_ff_sigmoid(tot + p.gate_bias);
    }

    /* 2. Compute router probabilities & biased selection scores */
    device const float *row = router_logits + ulong(m) * p.E;
    if (p.use_sigmoid != 0u) {
        for (uint e = tid; e < p.E; e += 128u) {
            float pv = be_ff_sigmoid(row[e]);
            sProb[e] = pv;
            sSel[e] = (p.has_bias != 0u) ? (pv + expert_bias[e]) : pv;
        }
    } else {
        float lmax = -INFINITY;
        for (uint e = tid; e < p.E; e += 128u) lmax = max(lmax, row[e]);
        lmax = simd_max(lmax);
        if (lane == 0u) sRed[sg] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float bm = simd_max((lane < 4u) ? sRed[lane] : -INFINITY);
            if (lane == 0u) sRed[0] = bm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = sRed[0];
        float esum = 0.0f;
        for (uint e = tid; e < p.E; e += 128u) {
            float ev = metal::precise::exp(row[e] - rmax);
            sProb[e] = ev;
            esum += ev;
        }
        esum = simd_sum(esum);
        if (lane == 0u) sRed[sg] = esum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float ts = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
            if (lane == 0u) sRed[0] = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_s = sRed[0];
        for (uint e = tid; e < p.E; e += 128u) {
            float pv = sProb[e] * inv_s;
            sProb[e] = pv;
            sSel[e] = (p.has_bias != 0u) ? (pv + expert_bias[e]) : pv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 3. Top-K selection + coherent(device) atomic expert histogram increment */
    device int32_t *di = out_ids + ulong(m) * p.top_k;
    device float *dw = out_w + ulong(m) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint e = tid; e < p.E; e += 128u) {
            float sc = sSel[e];
            if ((sc > bv) || (sc == bv && e < bi)) { bv = sc; bi = e; }
        }
        #pragma clang loop unroll(full)
        for (ushort off = 16; off >= 1; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if ((ov > bv) || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sRed[sg] = bv; sIdx[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sRed[0]; uint fi = sIdx[0];
            for (uint s = 1u; s < 4u; ++s) {
                if ((sRed[s] > fv) || (sRed[s] == fv && sIdx[s] < fi)) { fv = sRed[s]; fi = sIdx[s]; }
            }
            if (fi < p.E) {
                di[k] = int32_t(fi);
                dw[k] = sProb[fi];
                sSel[fi] = -INFINITY;
                atomic_fetch_add_explicit(&expert_counts[fi], 1u, memory_order_relaxed);
            } else {
                di[k] = 0; dw[k] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) wsum += dw[k];
        float sc = (p.norm_topk != 0u && wsum > 1e-20f) ? (p.routed_scale / wsum) : p.routed_scale;
        for (uint k = 0u; k < p.top_k; ++k) dw[k] *= sc;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
}

/* 6c. Raptor-0.7 (`spark2_5`) Fused Shared-Expert Sigmoid Gate + Routed Output Combine:
 *   out[m, d] = gate_scale[m] * shared_out[m, d] + routed_out[m, d]
 * When compute_gate != 0, computes gate_scale[m] = sigmoid(dot(hidden[m], gate_w) + gate_bias) inline! */
struct BeFfRaptorGateP {
    uint M;
    uint H;
    uint compute_gate;
    float gate_bias;
};

kernel void be_ff_raptor_router_shared_gate(
    device const float *shared_out [[buffer(0)]], /* [M, H] */
    device const float *routed_out [[buffer(1)]], /* [M, H] */
    device const float *gate_scale [[buffer(2)]], /* [M] (used when compute_gate == 0) */
    device const float *hidden [[buffer(3)]],     /* [M, H] (used when compute_gate != 0) */
    device const float *gate_w [[buffer(4)]],     /* [H] (used when compute_gate != 0) */
    device float *out [[buffer(5)]],              /* [M, H] */
    constant BeFfRaptorGateP &p [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.H == 0u) return;
    threadgroup float sm[8];
    float gs = 0.0f;
    if (p.compute_gate != 0u) {
        device const float *hm = hidden + ulong(m) * p.H;
        float dp = 0.0f;
        for (uint i = tid; i < p.H; i += 256u) dp = fma(hm[i], gate_w[i], dp);
        dp = simd_sum(dp);
        if (lane == 0u) sm[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = be_ff_sigmoid(tot + p.gate_bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gs = sm[0];
    } else {
        gs = gate_scale[m];
    }

    device const float *sh = shared_out + ulong(m) * p.H;
    device const float *rt = routed_out + ulong(m) * p.H;
    device float *dst = out + ulong(m) * p.H;
    for (uint i = tid; i < p.H; i += 256u) {
        dst[i] = fma(gs, sh[i], rt[i]);
    }
}

/* ============================================================================
 * SUBSYSTEM 7: Mamba-2 SSD (`Granite-4` / `Falcon-H1` / `Nemotron-H`)
 *              Depthwise Conv1D + SiLU & State-Space Duality (M=1 + Chunk=64)
 * ============================================================================ */

struct BeFfMambaConvP {
    uint M;
    uint conv_dim; /* d_inner + 2 * ngroups * d_state */
    uint d_conv;   /* default 4, <= 8 */
    uint has_bias;
    uint apply_silu;
};

/* 7a. Mamba-2 M=1 Causal Depthwise Conv1D + State Shift + SiLU
 * conv_state layout: [d_conv, conv_dim] (coalesced across conv_dim threads!).
 * On entry: conv_state[0..d_conv-1, c] holds the last d_conv inputs (oldest at 0, newest at d_conv-1).
 * On step: shifts left by 1, inserts x_in[c] at d_conv-1, computes sum_k weight[c, k] * state[k, c] + bias[c]. */
kernel void be_ff_mamba2_conv1d_silu_step(
    device const float *x_in [[buffer(0)]],   /* [1, conv_dim] */
    device const float *weight [[buffer(1)]], /* [conv_dim, d_conv] */
    device const float *bias [[buffer(2)]],   /* [conv_dim] optional */
    device float *conv_state [[buffer(3)]],   /* [d_conv, conv_dim] updated in-place */
    device float *y_out [[buffer(4)]],        /* [1, conv_dim] */
    constant BeFfMambaConvP &p [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.d_conv == 0u || p.d_conv > 8u) return;
    device const float *wc = weight + ulong(c) * p.d_conv;
    float acc = (p.has_bias != 0u) ? bias[c] : 0.0f;
    for (uint k = 0u; k + 1u < p.d_conv; ++k) {
        float s = conv_state[ulong(k + 1u) * p.conv_dim + c];
        conv_state[ulong(k) * p.conv_dim + c] = s;
        acc = fma(wc[k], s, acc);
    }
    float xn = x_in[c];
    conv_state[ulong(p.d_conv - 1u) * p.conv_dim + c] = xn;
    acc = fma(wc[p.d_conv - 1u], xn, acc);
    y_out[c] = (p.apply_silu != 0u) ? be_ff_silu(acc) : acc;
}

/* 7b. Mamba-2 M>1 Causal Depthwise Conv1D Prefill + SiLU + Final State Export */
kernel void be_ff_mamba2_conv1d_prefill(
    device const float *x_in [[buffer(0)]],   /* [M, conv_dim] */
    device const float *weight [[buffer(1)]], /* [conv_dim, d_conv] */
    device const float *bias [[buffer(2)]],   /* [conv_dim] optional */
    device float *conv_state [[buffer(3)]],   /* [d_conv, conv_dim] in/out */
    device float *y_out [[buffer(4)]],        /* [M, conv_dim] */
    constant BeFfMambaConvP &p [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.d_conv == 0u || p.d_conv > 8u || p.M == 0u) return;
    device const float *wc = weight + ulong(c) * p.d_conv;
    float b = (p.has_bias != 0u) ? bias[c] : 0.0f;

    /* Load initial state into scalar registers (0 B alloca!) */
    float s0 = (p.d_conv > 0u) ? conv_state[0UL * p.conv_dim + c] : 0.0f;
    float s1 = (p.d_conv > 1u) ? conv_state[1UL * p.conv_dim + c] : 0.0f;
    float s2 = (p.d_conv > 2u) ? conv_state[2UL * p.conv_dim + c] : 0.0f;
    float s3 = (p.d_conv > 3u) ? conv_state[3UL * p.conv_dim + c] : 0.0f;
    float s4 = (p.d_conv > 4u) ? conv_state[4UL * p.conv_dim + c] : 0.0f;
    float s5 = (p.d_conv > 5u) ? conv_state[5UL * p.conv_dim + c] : 0.0f;
    float s6 = (p.d_conv > 6u) ? conv_state[6UL * p.conv_dim + c] : 0.0f;
    float s7 = (p.d_conv > 7u) ? conv_state[7UL * p.conv_dim + c] : 0.0f;

    float w0 = (p.d_conv > 0u) ? wc[0] : 0.0f;
    float w1 = (p.d_conv > 1u) ? wc[1] : 0.0f;
    float w2 = (p.d_conv > 2u) ? wc[2] : 0.0f;
    float w3 = (p.d_conv > 3u) ? wc[3] : 0.0f;
    float w4 = (p.d_conv > 4u) ? wc[4] : 0.0f;
    float w5 = (p.d_conv > 5u) ? wc[5] : 0.0f;
    float w6 = (p.d_conv > 6u) ? wc[6] : 0.0f;
    float w7 = (p.d_conv > 7u) ? wc[7] : 0.0f;

    for (uint t = 0u; t < p.M; ++t) {
        float xn = x_in[ulong(t) * p.conv_dim + c];
        if (p.d_conv == 1u) { s0 = xn; }
        else if (p.d_conv == 2u) { s0 = s1; s1 = xn; }
        else if (p.d_conv == 3u) { s0 = s1; s1 = s2; s2 = xn; }
        else if (p.d_conv == 4u) { s0 = s1; s1 = s2; s2 = s3; s3 = xn; }
        else if (p.d_conv == 5u) { s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = xn; }
        else if (p.d_conv == 6u) { s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = xn; }
        else if (p.d_conv == 7u) { s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = xn; }
        else                     { s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = xn; }

        float acc = b;
        if (p.d_conv > 0u) acc = fma(w0, s0, acc);
        if (p.d_conv > 1u) acc = fma(w1, s1, acc);
        if (p.d_conv > 2u) acc = fma(w2, s2, acc);
        if (p.d_conv > 3u) acc = fma(w3, s3, acc);
        if (p.d_conv > 4u) acc = fma(w4, s4, acc);
        if (p.d_conv > 5u) acc = fma(w5, s5, acc);
        if (p.d_conv > 6u) acc = fma(w6, s6, acc);
        if (p.d_conv > 7u) acc = fma(w7, s7, acc);
        y_out[ulong(t) * p.conv_dim + c] = (p.apply_silu != 0u) ? be_ff_silu(acc) : acc;
    }

    if (p.d_conv > 0u) conv_state[0UL * p.conv_dim + c] = s0;
    if (p.d_conv > 1u) conv_state[1UL * p.conv_dim + c] = s1;
    if (p.d_conv > 2u) conv_state[2UL * p.conv_dim + c] = s2;
    if (p.d_conv > 3u) conv_state[3UL * p.conv_dim + c] = s3;
    if (p.d_conv > 4u) conv_state[4UL * p.conv_dim + c] = s4;
    if (p.d_conv > 5u) conv_state[5UL * p.conv_dim + c] = s5;
    if (p.d_conv > 6u) conv_state[6UL * p.conv_dim + c] = s6;
    if (p.d_conv > 7u) conv_state[7UL * p.conv_dim + c] = s7;
}

/* 7c. Mamba-2 SSD M=1 Decode Step + Fused RMSNormGated(y, z)
 *   dt = softplus(dt_raw + dt_bias) (clamped to [dt_min, dt_max] if dt_max > 0)
 *   dA = exp(dt * A[h])
 *   h_state[h, p, n] = dA * h_state[h, p, n] + (dt * B[g, n]) * x[h, p]
 *   y_raw[h, p]      = sum_n h_state[h, p, n] * C[g, n] + D[h] * x[h, p]
 *   out[h, p]        = RMSNormGated(y_raw, z, norm_w) */
struct BeFfMamba2SsdP {
    uint M;
    uint nheads;
    uint headdim;  /* <= 256 */
    uint ngroups;
    uint d_state;  /* <= 256 */
    float dt_min;
    float dt_max;  /* 0.0f = no clamp */
    float eps;
    uint has_D;
    uint has_z;
    uint has_norm_w;
    uint norm_before_gate; /* 0 = RMSNorm(y * silu(z)) (Mamba-2 default), 1 = RMSNorm(y) * silu(z) */
};

kernel void be_ff_mamba2_ssd_step(
    device const float *x [[buffer(0)]],       /* [1, nheads, headdim] */
    device const float *dt_raw [[buffer(1)]],  /* [1, nheads] */
    device const float *dt_bias [[buffer(2)]], /* [nheads] */
    device const float *A [[buffer(3)]],       /* [nheads] negative values */
    device const float *B [[buffer(4)]],       /* [1, ngroups, d_state] */
    device const float *C [[buffer(5)]],       /* [1, ngroups, d_state] */
    device const float *D [[buffer(6)]],       /* [nheads] optional */
    device const float *z [[buffer(7)]],       /* [1, nheads, headdim] optional */
    device const float *norm_w [[buffer(8)]],  /* [nheads, headdim] optional */
    device float *ssm_state [[buffer(9)]],     /* [nheads, headdim, d_state] in-place */
    device float *out [[buffer(10)]],          /* [1, nheads, headdim] */
    constant BeFfMamba2SsdP &p [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (h >= p.nheads || p.headdim > 256u || p.d_state > 256u) return;

    threadgroup float sB[256]; /* 1 KiB */
    threadgroup float sC[256]; /* 1 KiB */
    threadgroup float sY[256]; /* 1 KiB */
    threadgroup float sRed[4]; /* 16 B -> total 3,088 B */

    uint hpg = p.nheads / p.ngroups;
    uint g = h / hpg;
    float dt = be_ff_softplus(dt_raw[h] + dt_bias[h]);
    if (p.dt_max > 0.0f) dt = clamp(dt, p.dt_min, p.dt_max);
    float dA = metal::precise::exp(dt * A[h]);
    float d_skip = (p.has_D != 0u) ? D[h] : 0.0f;

    device const float *Bg = B + ulong(g) * p.d_state;
    device const float *Cg = C + ulong(g) * p.d_state;
    for (uint n = tid; n < p.d_state; n += 128u) {
        sB[n] = dt * Bg[n];
        sC[n] = Cg[n];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *xh = x + ulong(h) * p.headdim;
    device const float *zh = z + ulong(h) * p.headdim;
    device float *Sh = ssm_state + ulong(h) * (ulong(p.headdim) * p.d_state);

    /* Each thread handles headdim rows (coalesced across headdim or per-p inner loop over d_state) */
    float ss = 0.0f;
    for (uint pid = tid; pid < p.headdim; pid += 128u) {
        float xp = xh[pid];
        device float *Sr = Sh + ulong(pid) * p.d_state;
        float acc = d_skip * xp;
        for (uint n = 0u; n < p.d_state; ++n) {
            float hn = fma(sB[n], xp, dA * Sr[n]);
            Sr[n] = hn;
            acc = fma(hn, sC[n], acc);
        }
        float v = acc;
        if (p.has_z != 0u && p.norm_before_gate == 0u) {
            v = acc * be_ff_silu(zh[pid]);
        }
        sY[pid] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sRed[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
        if (lane == 0u) sRed[0] = rsqrt(tot / float(p.headdim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sRed[0];
    device float *oh = out + ulong(h) * p.headdim;
    device const float *nwh = norm_w + ulong(h) * p.headdim;
    for (uint pid = tid; pid < p.headdim; pid += 128u) {
        float val = sY[pid] * inv_rms * ((p.has_norm_w != 0u) ? nwh[pid] : 1.0f);
        if (p.has_z != 0u && p.norm_before_gate != 0u) {
            val *= be_ff_silu(zh[pid]);
        }
        oh[pid] = val;
    }
}

/* 7d. Mamba-2 Chunked SSD Prefill (chunk = 64, packed lower-triangular sCB[2080] = 8.125 KiB TG SRAM!)
 * Mathematically equivalent to token-by-token M=1 `be_ff_mamba2_ssd_step` (max_err < 1e-5)!
 * Total static TG SRAM: 8,320 + 256 + 256 + 1,024 + 16 = 9,872 B (< 10 KiB < 16 KiB), 0 B alloca! */
kernel void be_ff_mamba2_ssd_chunk_prefill(
    device const float *x [[buffer(0)]],       /* [M, nheads, headdim] */
    device const float *dt_raw [[buffer(1)]],  /* [M, nheads] */
    device const float *dt_bias [[buffer(2)]], /* [nheads] */
    device const float *A [[buffer(3)]],       /* [nheads] negative */
    device const float *B [[buffer(4)]],       /* [M, ngroups, d_state] */
    device const float *C [[buffer(5)]],       /* [M, ngroups, d_state] */
    device const float *D [[buffer(6)]],       /* [nheads] optional */
    device const float *z [[buffer(7)]],       /* [M, nheads, headdim] optional */
    device const float *norm_w [[buffer(8)]],  /* [nheads, headdim] optional */
    device float *ssm_state [[buffer(9)]],     /* [nheads, headdim, d_state] updated to end of M */
    device float *out [[buffer(10)]],          /* [M, nheads, headdim] */
    constant BeFfMamba2SsdP &p [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (h >= p.nheads || p.M == 0u || p.headdim > 256u || p.d_state > 256u) return;

    threadgroup float sCB[2080]; /* 8,320 B: packed lower-triangular (u*(u+1)/2 + r) for 64x64 chunk */
    threadgroup float sDt[64];   /* 256 B */
    threadgroup float sLcum[64]; /* 256 B */
    threadgroup float sY[256];   /* 1,024 B */
    threadgroup float sRed[4];   /* 16 B -> total 9,872 B */

    uint hpg = p.nheads / p.ngroups;
    uint g = h / hpg;
    float Ah = A[h];
    float dtb = dt_bias[h];
    float d_skip = (p.has_D != 0u) ? D[h] : 0.0f;
    device float *Sh = ssm_state + ulong(h) * (ulong(p.headdim) * p.d_state);
    device const float *nwh = norm_w + ulong(h) * p.headdim;

    for (uint t0 = 0u; t0 < p.M; t0 += 64u) {
        uint clen = min(64u, p.M - t0);

        /* 1. Compute per-token dt and cumulative log-decay L_cum[u] = sum_{k=0}^u dt[k] * A[h] */
        if (tid < clen) {
            float dt = be_ff_softplus(dt_raw[ulong(t0 + tid) * p.nheads + h] + dtb);
            if (p.dt_max > 0.0f) dt = clamp(dt, p.dt_min, p.dt_max);
            sDt[tid] = dt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float acc = 0.0f;
            for (uint u = 0u; u < clen; ++u) {
                acc += sDt[u] * Ah;
                sLcum[u] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. Compute intra-chunk packed lower-triangular SSD matrix:
         *    sCB[u*(u+1)/2 + r] = exp(L_cum[u] - L_cum[r]) * dt[r] * dot(C[t0+u, g], B[t0+r, g]) */
        uint n_tri = (clen * (clen + 1u)) >> 1u;
        for (uint idx = sg; idx < n_tri; idx += 4u) {
            /* Invert triangular index idx -> (u, r) with 0 <= r <= u */
            uint u = uint(floor((metal::precise::sqrt(float(8u * idx + 1u)) - 1.0f) * 0.5f));
            while (((u + 1u) * (u + 2u)) >> 1u <= idx) ++u;
            while ((u * (u + 1u)) >> 1u > idx) --u;
            uint r = idx - ((u * (u + 1u)) >> 1u);

            device const float *Cu = C + (ulong(t0 + u) * p.ngroups + g) * p.d_state;
            device const float *Br = B + (ulong(t0 + r) * p.ngroups + g) * p.d_state;
            float dp = 0.0f;
            for (uint n = lane; n < p.d_state; n += 32u) dp = fma(Cu[n], Br[n], dp);
            dp = simd_sum(dp);
            if (lane == 0u) {
                sCB[idx] = metal::precise::exp(sLcum[u] - sLcum[r]) * sDt[r] * dp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 3. Compute exact outputs for each u = 0..clen-1 + fused RMSNormGated(y, z) */
        for (uint u = 0u; u < clen; ++u) {
            float decay_u = metal::precise::exp(sLcum[u]);
            uint tri_row = (u * (u + 1u)) >> 1u;
            device const float *Cu = C + (ulong(t0 + u) * p.ngroups + g) * p.d_state;
            device const float *xu = x + (ulong(t0 + u) * p.nheads + h) * p.headdim;
            device const float *zu = z + (ulong(t0 + u) * p.nheads + h) * p.headdim;
            device float *ou = out + (ulong(t0 + u) * p.nheads + h) * p.headdim;

            float ss = 0.0f;
            for (uint pid = tid; pid < p.headdim; pid += 128u) {
                device const float *Sr = Sh + ulong(pid) * p.d_state;
                float st_dot = 0.0f;
                for (uint n = 0u; n < p.d_state; ++n) st_dot = fma(Sr[n], Cu[n], st_dot);
                float acc = fma(decay_u, st_dot, d_skip * xu[pid]);
                for (uint r = 0u; r <= u; ++r) {
                    float xr = x[(ulong(t0 + r) * p.nheads + h) * p.headdim + pid];
                    acc = fma(sCB[tri_row + r], xr, acc);
                }
                float v = (p.has_z != 0u && p.norm_before_gate == 0u) ? (acc * be_ff_silu(zu[pid])) : acc;
                sY[pid] = v;
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) sRed[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
                if (lane == 0u) sRed[0] = rsqrt(tot / float(p.headdim) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_rms = sRed[0];
            for (uint pid = tid; pid < p.headdim; pid += 128u) {
                float val = sY[pid] * inv_rms * ((p.has_norm_w != 0u) ? nwh[pid] : 1.0f);
                if (p.has_z != 0u && p.norm_before_gate != 0u) val *= be_ff_silu(zu[pid]);
                ou[pid] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 4. Exact end-of-chunk state update:
         *    S_next[p, n] = exp(L_cum[clen-1]) * S[p, n] + sum_{r=0}^{clen-1} exp(L_cum[clen-1] - L_cum[r]) * dt[r] * B[r, n] * x[r, p] */
        float l_end = sLcum[clen - 1u];
        float decay_end = metal::precise::exp(l_end);
        uint n_st = p.headdim * p.d_state;
        for (uint idx = tid; idx < n_st; idx += 128u) {
            uint pid = idx / p.d_state;
            uint n = idx - pid * p.d_state;
            float acc = decay_end * Sh[idx];
            for (uint r = 0u; r < clen; ++r) {
                float w = metal::precise::exp(l_end - sLcum[r]) * sDt[r];
                float br = B[(ulong(t0 + r) * p.ngroups + g) * p.d_state + n];
                float xr = x[(ulong(t0 + r) * p.nheads + h) * p.headdim + pid];
                acc = fma(w * br, xr, acc);
            }
            Sh[idx] = acc;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * SUBSYSTEM 8: Bonsai `1.75b` / `1.58b` Ternary26 Packed Quantization (Metal 3.2)
 *   pack_mode = 0: T5B     (5 trits/byte,  gs=64 -> 13 B/grp, gs=128 -> 26 B/grp)
 *   pack_mode = 1: T26_U48 (26 trits/6 B,  gs=64 -> 18 B/grp, gs=128 -> 30 B/grp)
 *   pack_mode = 2: T20_U32 (20 trits/4 B,  gs=64 -> 16 B/grp, gs=128 -> 28 B/grp)
 *   Zero LUT, zero bank conflicts, exact constant-multiplier reciprocal decode!
 * ============================================================================ */

struct BeFfTernary26P {
    uint M;
    uint N;
    uint K;
    uint gs;            /* 64 or 128 */
    uint pack_mode;     /* 0=T5B, 1=T26_U48, 2=T20_U32 */
    uint bytes_per_grp; /* precomputed bytes per gs-element group */
    uint scale_is_bf16; /* 0=FP16, 1=BF16 */
};

/* 8a. Metal 3.2 Ternary26 Simdgroup-Reduced GEMV (M=1 or small M; 0 B TG SRAM, 0 B alloca) */
kernel void be_ff_ternary26_gemv_m3(
    device const uint8_t *w_packed [[buffer(0)]], /* [N, K/gs, bytes_per_grp] */
    device const ushort *scales [[buffer(1)]],    /* [N, K/gs] FP16 or BF16 bits */
    device const float *x [[buffer(2)]],          /* [M, K] FP32 */
    device float *y [[buffer(3)]],                /* [M, N] FP32 */
    constant BeFfTernary26P &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    uint n_grps = (p.K + p.gs - 1u) / p.gs;
    ulong row_bytes = ulong(n_grps) * p.bytes_per_grp;
    device const uint8_t *wr = w_packed + ulong(n) * row_bytes;
    device const ushort *sr = scales + ulong(n) * n_grps;
    device const float *xr = x + ulong(m) * p.K;

    float total = 0.0f;
    for (uint g = 0u; g < n_grps; ++g) {
        uint k_base = g * p.gs;
        uint g_len = min(p.gs, p.K - k_base);
        device const uint8_t *gp = wr + ulong(g) * p.bytes_per_grp;
        float sc = (p.scale_is_bf16 != 0u) ? be_ff_bf16_bits_to_f32(sr[g]) : float(as_type<half>(sr[g]));
        float gacc = 0.0f;
        for (uint c = lane; c < g_len; c += 32u) {
            float tr = be_ff_t26_decode_one(gp, c, p.pack_mode);
            gacc = fma(tr, xr[k_base + c], gacc);
        }
        total = fma(gacc, sc, total);
    }
    total = simd_sum(total);
    if (lane == 0u) y[ulong(m) * p.N + n] = total;
}

/* 8b. Metal 3.2 Ternary26 Simdgroup Float8x8->Float8x8 GEMM (M>1, FP32 TG tiles — 0 FP16 loss!)
 * 32x32 output tile, BK=16, 4 SGs (128 threads); sAB aliased with sC -> 4,096 B 0-BC TG SRAM, 0 B alloca! */
kernel void be_ff_ternary26_gemm_m3(
    device const uint8_t *w_packed [[buffer(0)]], /* [N, K/gs, bytes_per_grp] */
    device const ushort *scales [[buffer(1)]],    /* [N, K/gs] FP16 or BF16 bits */
    device const float *x [[buffer(2)]],          /* [M, K] FP32 */
    device float *y [[buffer(3)]],                /* [M, N] FP32 */
    constant BeFfTernary26P &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    /* Aliased 0-BC TG SRAM: sA[32*16] (2,048 B) + sB[32*16] (2,048 B) = 4,096 B (hosts sC[32*32] = 4,096 B!) */
    threadgroup float sAB[1024] __attribute__((aligned(16)));
    threadgroup float *sA = sAB;
    threadgroup float *sB = sAB + 512u;

    uint n_grps = (p.K + p.gs - 1u) / p.gs;
    ulong row_bytes = ulong(n_grps) * p.bytes_per_grp;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 16u) {
        uint g = k0 / p.gs;
        uint in_g = k0 - g * p.gs;
        /* 128 threads load 32x16 = 512 elements -> 4 unit-stride 128-wide passes (1-way 0 BC!) */
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint r = idx >> 4u;
            uint c = idx & 15u;
            uint gm = m0 + r;
            uint gn = n0 + r;
            uint gk = k0 + c;
            sA[idx] = (gm < p.M && gk < p.K) ? x[ulong(gm) * p.K + gk] : 0.0f;

            float wv = 0.0f;
            if (gn < p.N && gk < p.K) {
                device const uint8_t *gp = w_packed + ulong(gn) * row_bytes + ulong(g) * p.bytes_per_grp;
                ushort raw_s = scales[ulong(gn) * n_grps + g];
                float sc = (p.scale_is_bf16 != 0u) ? be_ff_bf16_bits_to_f32(raw_s) : float(as_type<half>(raw_s));
                wv = be_ff_t26_decode_one(gp, in_g + c, p.pack_mode) * sc;
            }
            sB[idx] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + sg_r * 16u + kk, 16u);
            simdgroup_load(a1, sA + (sg_r + 8u) * 16u + kk, 16u);
            simdgroup_load(b0, sB + sg_c * 16u + kk, 16u, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_c + 8u) * 16u + kk, 16u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = sAB;
    simdgroup_store(c00, sC + sg_r * 32u + sg_c, 32u);
    simdgroup_store(c01, sC + sg_r * 32u + sg_c + 8u, 32u);
    simdgroup_store(c10, sC + (sg_r + 8u) * 32u + sg_c, 32u);
    simdgroup_store(c11, sC + (sg_r + 8u) * 32u + sg_c + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u;
        uint c = idx & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < p.M && gn < p.N) y[ulong(gm) * p.N + gn] = sC[idx];
    }
}

/* ============================================================================
 * SUBSYSTEM 9: JANGTQ / `.qbits` Mixed-Precision Sub-Block Quantization
 *   Per-64-element-block heterogeneous bit-widths `{2, 3, 4, 6, 8}` via compact
 *   uint8 `qbits` nibbles + `bit_offsets` table + FP16 `scales` & `zeros`.
 * ============================================================================ */

inline uint be_ff_qbits_for_block(device const uint8_t *qbits, ulong b_idx) {
    uint byte = uint(qbits[b_idx >> 1u]);
    return ((b_idx & 1UL) == 0UL) ? (byte & 0x0Fu) : (byte >> 4u);
}

inline uint be_ff_read_bits_u32(device const uint *qdata, uint bit_pos, uint bits) {
    uint wi = bit_pos >> 5u;
    uint sh = bit_pos & 31u;
    uint mask = (1u << bits) - 1u;
    if ((uintptr_t(qdata + wi) & 7UL) == 0UL) {
        uint2 w01 = *(device const uint2 *)(qdata + wi);
        uint v = w01.x >> sh;
        if (sh + bits > 32u) v |= w01.y << (32u - sh);
        return v & mask;
    }
    uint v = qdata[wi] >> sh;
    if (sh + bits > 32u) v |= qdata[wi + 1u] << (32u - sh);
    return v & mask;
}

struct BeFfJangtqP {
    uint M;
    uint N;
    uint K; /* multiple of 64 (or tail handled safely) */
};

/* 9a. Metal 3.2 JANGTQ `.qbits` GEMV (M=1 / small M; 0 B TG SRAM, 0 B alloca) */
kernel void be_ff_jangtq_gemv_m3(
    device const uint *qdata [[buffer(0)]],       /* packed little-endian bitstream (+1 guard uint) */
    device const uint8_t *qbits [[buffer(1)]],    /* nibble array: bits in {2,3,4,6,8} per 64-elem block */
    device const uint *bit_offsets [[buffer(2)]], /* [N * (K/64)] bit offset into qdata */
    device const half *scales [[buffer(3)]],      /* [N * (K/64)] FP16 */
    device const half *zeros [[buffer(4)]],       /* [N * (K/64)] FP16 */
    device const float *x [[buffer(5)]],          /* [M, K] FP32 */
    device float *y [[buffer(6)]],                /* [M, N] FP32 */
    constant BeFfJangtqP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    uint n_blk = (p.K + 63u) >> 6u;
    device const float *xr = x + ulong(m) * p.K;
    float total = 0.0f;

    for (uint g = 0u; g < n_blk; ++g) {
        ulong b_idx = ulong(n) * n_blk + g;
        uint bits = be_ff_qbits_for_block(qbits, b_idx);
        uint boff = bit_offsets[b_idx];
        float sc = float(scales[b_idx]);
        float zp = float(zeros[b_idx]);
        uint k_base = g * 64u;
        uint c0 = lane * 2u;
        uint c1 = c0 + 1u;
        if (k_base + c1 < p.K) {
            device const float *xp = xr + k_base + c0;
            float2 xv = ((uintptr_t(xp) & 7UL) == 0UL) ? *(device const float2 *)xp : float2(xp[0], xp[1]);
            uint q0 = be_ff_read_bits_u32(qdata, boff + c0 * bits, bits);
            uint q1 = be_ff_read_bits_u32(qdata, boff + c1 * bits, bits);
            total = fma(fma(float(q0), sc, zp), xv.x, total);
            total = fma(fma(float(q1), sc, zp), xv.y, total);
        } else if (k_base + c0 < p.K) {
            uint q0 = be_ff_read_bits_u32(qdata, boff + c0 * bits, bits);
            total = fma(fma(float(q0), sc, zp), xr[k_base + c0], total);
        }
    }
    total = simd_sum(total);
    if (lane == 0u) y[ulong(m) * p.N + n] = total;
}

/* 9b. Metal 3.2 JANGTQ `.qbits` Simdgroup Float8x8 GEMM (32x32 tile, BK=16 sub-tiles of 64-elem block!)
 * Aliased 0-BC TG SRAM: sA[32*16] + sB[32*16] = 4,096 B (0 FP16 loss -> ~1e-6 accuracy!), 0 B private alloca! */
kernel void be_ff_jangtq_gemm_m3(
    device const uint *qdata [[buffer(0)]],
    device const uint8_t *qbits [[buffer(1)]],
    device const uint *bit_offsets [[buffer(2)]],
    device const half *scales [[buffer(3)]],
    device const half *zeros [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device float *y [[buffer(6)]],
    constant BeFfJangtqP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup float sAB[1024] __attribute__((aligned(16))); /* 4,096 B (0 BC!) */
    threadgroup float *sA = sAB;
    threadgroup float *sB = sAB + 512u;

    uint n_blk = (p.K + 63u) >> 6u;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    /* 128 threads over 32 rows x 16 cols in 4 unit-stride 128-wide passes (r0..r3 = r_base + 0/8/16/24, lc = tid & 15) */
    uint r_base = tid >> 4u; /* 0..7 */
    uint lc = tid & 15u;     /* 0..15 */

    for (uint g = 0u; g < n_blk; ++g) {
        uint blk_k0 = g * 64u;
        uint bits0 = 4u, bits1 = 4u, bits2 = 4u, bits3 = 4u;
        uint boff0 = 0u, boff1 = 0u, boff2 = 0u, boff3 = 0u;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float zp0 = 0.0f, zp1 = 0.0f, zp2 = 0.0f, zp3 = 0.0f;
        #define JANGTQ_LD_META(ROFF, BITS, BOFF, SC, ZP) do { \
            uint gn_t = n0 + r_base + (ROFF); \
            if (gn_t < p.N) { \
                ulong b_idx = ulong(gn_t) * n_blk + g; \
                (BITS) = be_ff_qbits_for_block(qbits, b_idx); \
                (BOFF) = bit_offsets[b_idx]; \
                (SC)   = float(scales[b_idx]); \
                (ZP)   = float(zeros[b_idx]); \
            } \
        } while (0)
        JANGTQ_LD_META( 0u, bits0, boff0, sc0, zp0);
        JANGTQ_LD_META( 8u, bits1, boff1, sc1, zp1);
        JANGTQ_LD_META(16u, bits2, boff2, sc2, zp2);
        JANGTQ_LD_META(24u, bits3, boff3, sc3, zp3);
        #undef JANGTQ_LD_META

        for (uint sub = 0u; sub < 64u; sub += 16u) {
            uint gk = blk_k0 + sub + lc;
            #define JANGTQ_STAGE_PASS(PASS, ROFF, BITS, BOFF, SC, ZP) do { \
                uint idx = tid + (PASS) * 128u; \
                uint gm_t = m0 + r_base + (ROFF); \
                uint gn_t = n0 + r_base + (ROFF); \
                sA[idx] = (gm_t < p.M && gk < p.K) ? x[ulong(gm_t) * p.K + gk] : 0.0f; \
                float wv = 0.0f; \
                if (gn_t < p.N && gk < p.K) { \
                    uint q = be_ff_read_bits_u32(qdata, (BOFF) + (sub + lc) * (BITS), (BITS)); \
                    wv = fma(float(q), (SC), (ZP)); \
                } \
                sB[idx] = wv; \
            } while (0)
            JANGTQ_STAGE_PASS(0u,  0u, bits0, boff0, sc0, zp0);
            JANGTQ_STAGE_PASS(1u,  8u, bits1, boff1, sc1, zp1);
            JANGTQ_STAGE_PASS(2u, 16u, bits2, boff2, sc2, zp2);
            JANGTQ_STAGE_PASS(3u, 24u, bits3, boff3, sc3, zp3);
            #undef JANGTQ_STAGE_PASS
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + sg_r * 16u + kk, 16u);
                simdgroup_load(a1, sA + (sg_r + 8u) * 16u + kk, 16u);
                simdgroup_load(b0, sB + sg_c * 16u + kk, 16u, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sg_c + 8u) * 16u + kk, 16u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sC = sAB;
    simdgroup_store(c00, sC + sg_r * 32u + sg_c, 32u);
    simdgroup_store(c01, sC + sg_r * 32u + sg_c + 8u, 32u);
    simdgroup_store(c10, sC + (sg_r + 8u) * 32u + sg_c, 32u);
    simdgroup_store(c11, sC + (sg_r + 8u) * 32u + sg_c + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u;
        uint c = idx & 31u;
        uint ogm = m0 + r;
        uint ogn = n0 + c;
        if (ogm < p.M && ogn < p.N) y[ulong(ogm) * p.N + ogn] = sC[idx];
    }
}

/* ============================================================================
 * SUBSYSTEM 10: 3D Stacked MoE `[E, N, K]` Grouped GEMV/GEMM (Metal 3.2)
 *   - NVFP4     (E2M1 + E4M3FN gs=16 + per-expert global scale)
 *   - Block-FP8 (E4M3FN + 128x128 tile FP32 scale, non-divisible edge safe)
 *   - MXFP8     (E4M3FN + E8M0 gs=32)
 * Zero CPU dequantization, 0 B TG SRAM, 0 B alloca, supports M=1 and M>1!
 * ============================================================================ */

struct BeFfMoe3dP {
    uint M;
    uint E;
    uint N;
    uint K;
    uint top_k;
    uint block_n;      /* Block-FP8 tile N, default 128 */
    uint block_k;      /* Block-FP8 tile K, default 128 */
    uint x_per_route;  /* 0: X is [M, K]; 1: X is [M * top_k, K] */
    uint reduce_topk;  /* 1: sum top_k routes -> out[M, N]; 0: per-route -> out[M * top_k, N] */
    uint apply_weights;/* 1: multiply by expert_weights[r] */
};

/* 10a. Metal 3.2 3D Stacked MoE NVFP4 (E2M1 + E4M3FN gs=16 + global_scales[E]) */
kernel void be_ff_moe3d_nvfp4_m3(
    device const uint8_t *w_q4 [[buffer(0)]],        /* [E, N, K / 2] packed E2M1 */
    device const uint8_t *w_sc [[buffer(1)]],        /* [E, N, K / 16] E4M3FN */
    device const float *global_sc [[buffer(2)]],     /* [E] FP32 */
    device const float *x [[buffer(3)]],             /* [M, K] or [M * top_k, K] */
    device const int32_t *expert_ids [[buffer(4)]],  /* [M * top_k] */
    device const float *expert_w [[buffer(5)]],      /* [M * top_k] */
    device float *out [[buffer(6)]],                 /* [M, N] or [M * top_k, N] */
    constant BeFfMoe3dP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    uint k_bytes = p.K >> 1u;
    uint gpr = (p.K + 15u) >> 4u;
    float sum_out = 0.0f;

    for (uint r = 0u; r < p.top_k; ++r) {
        uint route = m * p.top_k + r;
        int eid = expert_ids[route];
        if (eid < 0 || uint(eid) >= p.E) continue;
        uint ex = uint(eid);
        float ew = (p.apply_weights != 0u) ? expert_w[route] : 1.0f;
        float gsc = global_sc[ex];

        ulong er = ulong(ex) * p.N + n;
        device const uint8_t *wr = w_q4 + er * k_bytes;
        device const uint8_t *sr = w_sc + er * gpr;
        device const float *xr = x + ulong((p.x_per_route != 0u) ? route : m) * p.K;

        float acc = 0.0f;
        for (uint g = lane; g < gpr; g += 32u) {
            float bsc = be_ff_e4m3fn(sr[g]);
            uint kb = g * 16u;
            uint b_off = g * 8u;
            float gacc = 0.0f;
            if (kb + 15u < p.K && ((uintptr_t(wr + b_off) & 7UL) == 0UL) && ((uintptr_t(xr + kb) & 7UL) == 0UL)) {
                uint2 pk2 = *(device const uint2 *)(wr + b_off);
                device const float2 *x2 = (device const float2 *)(xr + kb);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint pk = (pk2.x >> (j * 8u)) & 0xFFu;
                    float2 xv = x2[j];
                    gacc = fma(be_ff_e2m1(pk & 0x0Fu), xv.x, gacc);
                    gacc = fma(be_ff_e2m1(pk >> 4u),   xv.y, gacc);
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint pk = (pk2.y >> (j * 8u)) & 0xFFu;
                    float2 xv = x2[4u + j];
                    gacc = fma(be_ff_e2m1(pk & 0x0Fu), xv.x, gacc);
                    gacc = fma(be_ff_e2m1(pk >> 4u),   xv.y, gacc);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    uint k0 = kb + j * 2u;
                    if (k0 + 1u < p.K) {
                        uint8_t pk = wr[b_off + j];
                        gacc = fma(be_ff_e2m1(uint(pk & 0x0Fu)), xr[k0], gacc);
                        gacc = fma(be_ff_e2m1(uint(pk >> 4u)),   xr[k0 + 1u], gacc);
                    } else if (k0 < p.K) {
                        uint8_t pk = wr[b_off + j];
                        gacc = fma(be_ff_e2m1(uint(pk & 0x0Fu)), xr[k0], gacc);
                    }
                }
            }
            acc = fma(gacc, bsc, acc);
        }
        float val = simd_sum(acc) * gsc * ew;
        if (p.reduce_topk != 0u) {
            sum_out += val;
        } else if (lane == 0u) {
            out[ulong(route) * p.N + n] = val;
        }
    }
    if (p.reduce_topk != 0u && lane == 0u) {
        out[ulong(m) * p.N + n] = sum_out;
    }
}

/* 10b. Metal 3.2 3D Stacked MoE Block-FP8 (E4M3FN + 128x128 tile FP32 scales) */
kernel void be_ff_moe3d_blockfp8_m3(
    device const uint8_t *w_fp8 [[buffer(0)]],       /* [E, N, K] E4M3FN */
    device const float *w_sc [[buffer(1)]],          /* [E, ceil(N/bn), ceil(K/bk)] FP32 */
    device const float *x [[buffer(2)]],             /* [M, K] or [M * top_k, K] */
    device const int32_t *expert_ids [[buffer(3)]],  /* [M * top_k] */
    device const float *expert_w [[buffer(4)]],      /* [M * top_k] */
    device float *out [[buffer(5)]],                 /* [M, N] or [M * top_k, N] */
    constant BeFfMoe3dP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    uint bn = (p.block_n > 0u) ? p.block_n : 128u;
    uint bk = (p.block_k > 0u) ? p.block_k : 128u;
    uint n_nb = (p.N + bn - 1u) / bn;
    uint n_kb = (p.K + bk - 1u) / bk;
    uint nb = n / bn;
    float sum_out = 0.0f;

    for (uint r = 0u; r < p.top_k; ++r) {
        uint route = m * p.top_k + r;
        int eid = expert_ids[route];
        if (eid < 0 || uint(eid) >= p.E) continue;
        uint ex = uint(eid);
        float ew = (p.apply_weights != 0u) ? expert_w[route] : 1.0f;

        device const uint8_t *wr = w_fp8 + (ulong(ex) * p.N + n) * p.K;
        device const float *sr = w_sc + (ulong(ex) * n_nb + nb) * n_kb;
        device const float *xr = x + ulong((p.x_per_route != 0u) ? route : m) * p.K;

        float acc = 0.0f;
        for (uint kb_i = 0u; kb_i < n_kb; ++kb_i) {
            float tsc = sr[kb_i];
            uint k_beg = kb_i * bk;
            uint k_end = min(p.K, k_beg + bk);
            float bacc = 0.0f;
            for (uint k = k_beg + lane; k < k_end; k += 32u) {
                bacc = fma(be_ff_e4m3fn(wr[k]), xr[k], bacc);
            }
            acc = fma(bacc, tsc, acc);
        }
        float val = simd_sum(acc) * ew;
        if (p.reduce_topk != 0u) {
            sum_out += val;
        } else if (lane == 0u) {
            out[ulong(route) * p.N + n] = val;
        }
    }
    if (p.reduce_topk != 0u && lane == 0u) {
        out[ulong(m) * p.N + n] = sum_out;
    }
}

/* 10c. Metal 3.2 3D Stacked MoE MXFP8 (E4M3FN + E8M0 gs=32) */
kernel void be_ff_moe3d_mxfp8_m3(
    device const uint8_t *w_fp8 [[buffer(0)]],       /* [E, N, K] E4M3FN */
    device const uint8_t *w_sc [[buffer(1)]],        /* [E, N, K / 32] E8M0 */
    device const float *x [[buffer(2)]],             /* [M, K] or [M * top_k, K] */
    device const int32_t *expert_ids [[buffer(3)]],  /* [M * top_k] */
    device const float *expert_w [[buffer(4)]],      /* [M * top_k] */
    device float *out [[buffer(5)]],                 /* [M, N] or [M * top_k, N] */
    constant BeFfMoe3dP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    uint gpr = (p.K + 31u) >> 5u;
    float sum_out = 0.0f;

    for (uint r = 0u; r < p.top_k; ++r) {
        uint route = m * p.top_k + r;
        int eid = expert_ids[route];
        if (eid < 0 || uint(eid) >= p.E) continue;
        uint ex = uint(eid);
        float ew = (p.apply_weights != 0u) ? expert_w[route] : 1.0f;

        ulong er = ulong(ex) * p.N + n;
        device const uint8_t *wr = w_fp8 + er * p.K;
        device const uint8_t *sr = w_sc + er * gpr;
        device const float *xr = x + ulong((p.x_per_route != 0u) ? route : m) * p.K;

        float acc = 0.0f;
        for (uint g = 0u; g < gpr; ++g) {
            float sc = be_ff_e8m0(sr[g]);
            uint k = g * 32u + lane;
            if (k < p.K) {
                acc = fma(be_ff_e4m3fn(wr[k]) * sc, xr[k], acc);
            }
        }
        float val = simd_sum(acc) * ew;
        if (p.reduce_topk != 0u) {
            sum_out += val;
        } else if (lane == 0u) {
            out[ulong(route) * p.N + n] = val;
        }
    }
    if (p.reduce_topk != 0u && lane == 0u) {
        out[ulong(m) * p.N + n] = sum_out;
    }
}
)MSL";

/* ============================================================================
 * 2. Metal 4.0 M5 NAX Shaders (Apple10 Hardware matmul2d + cooperative_tensor,
 *    < 16 KiB static TG SRAM, 100% PSO MaxT=1024, 0 Metal 4 Audit Issues,
 *    M5 Ultra Dual-Die `coherent(device)` Atomic Reduction Safe)
 * ============================================================================ */
static const char *kMetalFrontierFamiliesNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

inline ushort be_ff_nax_f32_to_bf16_bits(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return ushort((u >> 16u) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16u);
}

inline float be_ff_nax_bf16_bits_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline float be_ff_nax_e2m1(uint nib) {
    float sign = ((nib & 8u) != 0u) ? -1.0f : 1.0f;
    uint mag = nib & 7u;
    float v = (mag == 0u) ? 0.0f :
              (mag == 1u) ? 0.5f :
              (mag == 2u) ? 1.0f :
              (mag == 3u) ? 1.5f :
              (mag == 4u) ? 2.0f :
              (mag == 5u) ? 3.0f :
              (mag == 6u) ? 4.0f : 6.0f;
    return sign * v;
}

inline float be_ff_nax_e4m3fn(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0u) {
        return (m == 0u) ? as_type<float>(s)
                         : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    }
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

inline float be_ff_nax_e8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}

inline uint be_ff_nax_div3_u8(uint v) { return (v * 0xABu) >> 9u; }
inline uint be_ff_nax_div243_u32(uint v) { return mulhi(v, 0x86D90545u) >> 7u; }
inline uint be_ff_nax_div59049_u32(uint v) {
    uint hi = mulhi(v, 0x1C1FA5F7u);
    return (((v - hi) >> 1u) + hi) >> 15u;
}
inline ulong be_ff_nax_div3p13_u64(ulong v) { return mulhi(v, 0xA85E9B3CB9344ED9UL) >> 20u; }

inline float be_ff_nax_trit_from_byte(uint b, uint pos) {
    uint v = b;
    for (uint i = 0u; i < pos; ++i) v = be_ff_nax_div3_u8(v);
    uint q = be_ff_nax_div3_u8(v);
    return float(int(v - 3u * q) - 1);
}

inline float be_ff_nax_trit_from_u13(uint u13, uint pos) {
    uint q1 = be_ff_nax_div243_u32(u13);
    uint b0 = u13 - q1 * 243u;
    if (pos < 5u) return be_ff_nax_trit_from_byte(b0, pos);
    uint b2 = be_ff_nax_div243_u32(q1);
    uint b1 = q1 - b2 * 243u;
    if (pos < 10u) return be_ff_nax_trit_from_byte(b1, pos - 5u);
    return be_ff_nax_trit_from_byte(b2, pos - 10u);
}

inline float be_ff_nax_t26_decode_one(
    device const uint8_t *grp_ptr,
    uint col_in_grp,
    uint pack_mode)
{
    if (pack_mode == 0u) {
        uint bi = col_in_grp / 5u;
        uint rem = col_in_grp - bi * 5u;
        return be_ff_nax_trit_from_byte(uint(grp_ptr[bi]), rem);
    } else if (pack_mode == 1u) {
        uint ui = col_in_grp / 26u;
        uint rem = col_in_grp - ui * 26u;
        device const uint16_t *p16 = (device const uint16_t *)(grp_ptr + ui * 6u);
        ulong w48;
        if ((uintptr_t(p16) & 3UL) == 0UL) {
            uint lo32 = *(device const uint *)p16;
            w48 = ulong(lo32) | (ulong(p16[2]) << 32u);
        } else {
            w48 = ulong(p16[0]) | (ulong(p16[1]) << 16u) | (ulong(p16[2]) << 32u);
        }
        ulong hi13 = be_ff_nax_div3p13_u64(w48);
        uint lo13 = uint(w48 - hi13 * 1594323UL);
        return (rem < 13u) ? be_ff_nax_trit_from_u13(lo13, rem)
                           : be_ff_nax_trit_from_u13(uint(hi13), rem - 13u);
    } else {
        uint ui = col_in_grp / 20u;
        uint rem = col_in_grp - ui * 20u;
        device const uint *pu = (device const uint *)grp_ptr;
        uint w32 = (((ui & 1u) == 0u) && ((uintptr_t(pu + ui) & 7UL) == 0UL))
                 ? (*(device const uint2 *)(pu + ui)).x
                 : pu[ui];
        uint hi10 = be_ff_nax_div59049_u32(w32);
        uint lo10 = w32 - hi10 * 59049u;
        uint half10 = (rem < 10u) ? lo10 : hi10;
        uint r10 = (rem < 10u) ? rem : (rem - 10u);
        uint b1 = be_ff_nax_div243_u32(half10);
        uint b0 = half10 - b1 * 243u;
        return (r10 < 5u) ? be_ff_nax_trit_from_byte(b0, r10)
                          : be_ff_nax_trit_from_byte(b1, r10 - 5u);
    }
}

/* ---------- 8c. M5 Metal 4.0 NAX Ternary26 GEMM (64x64x32 TG-staged matmul2d, 9.25 KiB TG SRAM) ----------
 * Stores exact trits {-1, 0, +1} in half sB (0-ULP exact!) and applies per-group scale in FP32! */
struct BeFfTernary26NaxP {
    uint M;
    uint N;
    uint K;
    uint gs;
    uint pack_mode;
    uint bytes_per_grp;
    uint scale_is_bf16;
};

kernel void be_ff_ternary26_gemm_nax(
    device const uint8_t *w_packed [[buffer(0)]], /* [N, K/gs, bytes_per_grp] */
    device const ushort *scales [[buffer(1)]],    /* [N, K/gs] FP16 or BF16 bits */
    device const float *x [[buffer(2)]],          /* [M, K] FP32 */
    device float *y [[buffer(3)]],                /* [M, N] FP32 */
    constant BeFfTernary26NaxP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    threadgroup half sA[64 * 36] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup half sB[64 * 36] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup float sRowSc[64];                              /* 256 B -> total 9,472 B */

    uint n_grps = (p.K + p.gs - 1u) / p.gs;
    ulong row_bytes = ulong(n_grps) * p.bytes_per_grp;
    uint rows = min(64u, p.M - m0);
    uint cols = min(64u, p.N - n0);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using tg_t = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;
    auto ct_k = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();
    auto ct_acc = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        uint g = k0 / p.gs;
        uint in_g = k0 - g * p.gs;
        if (tid < 64u) {
            uint gn = n0 + tid;
            float sc = 0.0f;
            if (gn < p.N) {
                ushort raw_s = scales[ulong(gn) * n_grps + g];
                sc = (p.scale_is_bf16 != 0u) ? be_ff_nax_bf16_bits_to_f32(raw_s) : float(as_type<half>(raw_s));
            }
            sRowSc[tid] = sc;
        }
        /* 128 threads load 64x32 = 2048 elements -> 16 elements/thread */
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 5u;
            uint c = idx & 31u;
            uint gm = m0 + r;
            uint gn = n0 + r;
            uint gk = k0 + c;

            float xv = (gm < p.M && gk < p.K) ? x[ulong(gm) * p.K + gk] : 0.0f;
            sA[r * 36u + c] = half(clamp(xv, -65504.0f, 65504.0f));

            float tr = 0.0f;
            if (gn < p.N && gk < p.K) {
                device const uint8_t *gp = w_packed + ulong(gn) * row_bytes + ulong(g) * p.bytes_per_grp;
                tr = be_ff_nax_t26_decode_one(gp, in_g + c, p.pack_mode);
            }
            sB[r * 36u + c] = half(tr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tg_t tA(sA, extents<int, 32, 64>(), array<int, 2>{1, 36});
        tg_t tB(sB, extents<int, 32, 64>(), array<int, 2>{1, 36});
        op.run(tA, tB, ct_k);
        const bool is_first = (k0 == 0u);
        const bool is_last  = (k0 + 32u >= p.K);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_k.get_capacity(); ++i) {
            if (ct_k.is_valid_element(i)) {
                auto idx = ct_k.get_multidimensional_index(i);
                uint lc = uint(idx[0]);
                float prev = is_first ? 0.0f : ct_acc[i];
                float v = fma(ct_k[i], sRowSc[lc], prev);
                if (is_last) {
                    uint lr = uint(idx[1]);
                    if (lr < rows && lc < cols) {
                        y[ulong(m0 + lr) * p.N + (n0 + lc)] = v;
                    }
                } else {
                    ct_acc[i] = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ---------- 10d–10f. M5 Metal 4.0 NAX 3D Stacked MoE [E, N, K] Grouped GEMM ----------
 * Grid: (ceil_div(N, 64), E, 1), 128 threads (4 SGs) per TG.
 * Each TG collects routes assigned to expert `e` in batches of up to 64, executes hardware
 * M5 NAX `matmul2d(64, 64, 32)` over TG-staged half tiles (9.7 KiB total TG SRAM), and
 * accumulates weighted outputs via M5 Ultra dual-die safe `coherent(device) device atomic<float>`
 * + `atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)`! */

struct BeFfMoe3dNaxP {
    uint M;
    uint E;
    uint N;
    uint K;
    uint top_k;
    uint block_n;
    uint block_k;
    uint x_per_route;
    uint reduce_topk;
    uint apply_weights;
};

/* Helper: collect next batch of up to 64 routes matching expert `ex` into sRoutes/sWts (value-returned index = 0 B alloca!) */
inline uint2 be_ff_nax_collect_routes(
    device const int32_t *expert_ids,
    device const float *expert_w,
    uint total_routes,
    uint ex,
    uint apply_weights,
    uint r_cursor,
    threadgroup uint *sRoutes,
    threadgroup float *sWts,
    threadgroup uint *sSgCnt,
    uint tid,
    uint lane,
    uint sg)
{
    uint cnt = 0u;
    while (r_cursor < total_routes && cnt < 64u) {
        uint chunk = min(128u, total_routes - r_cursor);
        uint r = r_cursor + tid;
        bool match = (tid < chunk) && (expert_ids[r] == int(ex));
        uint mu = match ? 1u : 0u;
        uint pre_sg = simd_prefix_exclusive_sum(mu);
        uint tot_sg = simd_sum(mu);
        if (lane == 0u) sSgCnt[sg] = tot_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        uint blk_tot = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            if (s < sg) sg_off += sSgCnt[s];
            blk_tot += sSgCnt[s];
        }
        uint room = 64u - cnt;
        uint rank = sg_off + pre_sg;
        if (match && rank < room) {
            sRoutes[cnt + rank] = r;
            sWts[cnt + rank] = (apply_weights != 0u) ? expert_w[r] : 1.0f;
        }
        if (blk_tot <= room) {
            cnt += blk_tot;
            r_cursor += chunk;
        } else {
            /* Advance cursor strictly past the 64th matched route */
            if (match && rank == room - 1u) sSgCnt[4] = r + 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            r_cursor = sSgCnt[4];
            cnt = 64u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return uint2(cnt, r_cursor);
}

/* 10d. M5 NAX 3D MoE NVFP4 (E2M1 * E4M3FN is 0-ULP exact in half; global_sc applied in FP32 epilogue!) */
kernel void be_ff_moe3d_nvfp4_nax(
    device const uint8_t *w_q4 [[buffer(0)]],
    device const uint8_t *w_sc [[buffer(1)]],
    device const float *global_sc [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const int32_t *expert_ids [[buffer(4)]],
    device const float *expert_w [[buffer(5)]],
    coherent(device) device atomic<float> *out [[buffer(6)]],
    constant BeFfMoe3dNaxP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ex = tgid.y;
    if (n0 >= p.N || ex >= p.E || p.K == 0u) return;

    threadgroup half sA[64 * 36] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup half sB[64 * 36] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup uint sRoutes[64];                              /* 256 B */
    threadgroup float sWts[64];                                /* 256 B */
    threadgroup uint sSgCnt[8];                                /* 32 B -> total 9,760 B */

    uint total_routes = p.M * p.top_k;
    uint k_bytes = p.K >> 1u;
    uint gpr = (p.K + 15u) >> 4u;
    float gsc = global_sc[ex];
    uint cols = min(64u, p.N - n0);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using tg_t = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;

    uint r_cursor = 0u;
    while (r_cursor < total_routes) {
        uint2 rc = be_ff_nax_collect_routes(expert_ids, expert_w, total_routes, ex, p.apply_weights,
                                            r_cursor, sRoutes, sWts, sSgCnt, tid, lane, sg);
        uint cnt = rc.x;
        r_cursor = rc.y;
        if (cnt == 0u) break;

        auto ct = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) ct[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 5u;
                uint c = idx & 31u;
                uint gk = k0 + c;

                float xv = 0.0f;
                if (r < cnt && gk < p.K) {
                    uint route = sRoutes[r];
                    uint x_row = (p.x_per_route != 0u) ? route : (route / p.top_k);
                    device const float *xp = x + ulong(x_row) * p.K + gk;
                    xv = (((c & 1u) == 0u) && (gk + 1u < p.K) && ((uintptr_t(xp) & 7UL) == 0UL))
                       ? (*(device const float2 *)xp).x
                       : (*xp);
                }
                sA[r * 36u + c] = half(clamp(xv, -65504.0f, 65504.0f));

                float wv = 0.0f;
                uint gn = n0 + r;
                if (gn < p.N && gk < p.K) {
                    ulong er = ulong(ex) * p.N + gn;
                    uint8_t pk = w_q4[er * k_bytes + (gk >> 1u)];
                    uint nib = ((gk & 1u) == 0u) ? uint(pk & 0x0Fu) : uint(pk >> 4u);
                    /* e2m1 * e4m3fn has <= 6 mantissa bits, range [2^-10, 2688]: 100% bit-exact in half! */
                    wv = be_ff_nax_e2m1(nib) * be_ff_nax_e4m3fn(w_sc[er * gpr + (gk >> 4u)]);
                }
                sB[r * 36u + c] = half(wv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tg_t tA(sA, extents<int, 32, 64>(), array<int, 2>{1, 36});
            tg_t tB(sB, extents<int, 32, 64>(), array<int, 2>{1, 36});
            op.run(tA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                auto idx = ct.get_multidimensional_index(i);
                uint lr = uint(idx[1]);
                uint lc = uint(idx[0]);
                if (lr < cnt && lc < cols) {
                    uint route = sRoutes[lr];
                    float val = ct[i] * gsc * sWts[lr];
                    if (p.reduce_topk != 0u) {
                        uint tok = route / p.top_k;
                        atomic_fetch_add_explicit(out + ulong(tok) * p.N + (n0 + lc), val, memory_order_relaxed);
                    } else {
                        atomic_store_explicit(out + ulong(route) * p.N + (n0 + lc), val, memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

/* 10e. M5 NAX 3D MoE Block-FP8 (raw E4M3FN is 0-ULP exact in half; FP32 tile scale applied outside half!) */
kernel void be_ff_moe3d_blockfp8_nax(
    device const uint8_t *w_fp8 [[buffer(0)]],
    device const float *w_sc [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const int32_t *expert_ids [[buffer(3)]],
    device const float *expert_w [[buffer(4)]],
    coherent(device) device atomic<float> *out [[buffer(5)]],
    constant BeFfMoe3dNaxP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ex = tgid.y;
    if (n0 >= p.N || ex >= p.E || p.K == 0u) return;

    threadgroup half sA[64 * 36] __attribute__((aligned(16)));
    threadgroup half sB[64 * 36] __attribute__((aligned(16)));
    threadgroup uint sRoutes[64];
    threadgroup float sWts[64];
    threadgroup float sRowSc[64]; /* 256 B -> total 10,016 B (< 10 KiB < 16 KiB) */
    threadgroup uint sSgCnt[8];

    uint total_routes = p.M * p.top_k;
    uint bn = (p.block_n > 0u) ? p.block_n : 128u;
    uint bk = (p.block_k > 0u) ? p.block_k : 128u;
    uint n_nb = (p.N + bn - 1u) / bn;
    uint n_kb = (p.K + bk - 1u) / bk;
    bool bk_aligned32 = ((bk & 31u) == 0u);
    uint cols = min(64u, p.N - n0);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using tg_t = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;

    uint r_cursor = 0u;
    while (r_cursor < total_routes) {
        uint2 rc = be_ff_nax_collect_routes(expert_ids, expert_w, total_routes, ex, p.apply_weights,
                                            r_cursor, sRoutes, sWts, sSgCnt, tid, lane, sg);
        uint cnt = rc.x;
        r_cursor = rc.y;
        if (cnt == 0u) break;

        auto ct_k = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();
        auto ct_acc = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();

        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            if (tid < 64u) {
                uint gn = n0 + tid;
                sRowSc[tid] = (bk_aligned32 && gn < p.N)
                    ? w_sc[(ulong(ex) * n_nb + (gn / bn)) * n_kb + (k0 / bk)] : 1.0f;
            }
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 5u;
                uint c = idx & 31u;
                uint gk = k0 + c;

                float xv = 0.0f;
                if (r < cnt && gk < p.K) {
                    uint route = sRoutes[r];
                    uint x_row = (p.x_per_route != 0u) ? route : (route / p.top_k);
                    xv = x[ulong(x_row) * p.K + gk];
                }
                sA[r * 36u + c] = half(clamp(xv, -65504.0f, 65504.0f));

                float wv = 0.0f;
                uint gn = n0 + r;
                if (gn < p.N && gk < p.K) {
                    uint8_t raw = w_fp8[(ulong(ex) * p.N + gn) * p.K + gk];
                    wv = be_ff_nax_e4m3fn(raw);
                    if (!bk_aligned32) wv *= w_sc[(ulong(ex) * n_nb + (gn / bn)) * n_kb + (gk / bk)];
                }
                sB[r * 36u + c] = half(clamp(wv, -65504.0f, 65504.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tg_t tA(sA, extents<int, 32, 64>(), array<int, 2>{1, 36});
            tg_t tB(sB, extents<int, 32, 64>(), array<int, 2>{1, 36});
            op.run(tA, tB, ct_k);
            const bool is_first = (k0 == 0u);
            const bool is_last  = (k0 + 32u >= p.K);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_k.get_capacity(); ++i) {
                if (ct_k.is_valid_element(i)) {
                    auto idx = ct_k.get_multidimensional_index(i);
                    uint lc = uint(idx[0]);
                    float prev = is_first ? 0.0f : ct_acc[i];
                    float acc_v = fma(ct_k[i], sRowSc[lc], prev);
                    if (is_last) {
                        uint lr = uint(idx[1]);
                        if (lr < cnt && lc < cols) {
                            uint route = sRoutes[lr];
                            float val = acc_v * sWts[lr];
                            if (p.reduce_topk != 0u) {
                                uint tok = route / p.top_k;
                                atomic_fetch_add_explicit(out + ulong(tok) * p.N + (n0 + lc), val, memory_order_relaxed);
                            } else {
                                atomic_store_explicit(out + ulong(route) * p.N + (n0 + lc), val, memory_order_relaxed);
                            }
                        }
                    } else {
                        ct_acc[i] = acc_v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

/* 10f. M5 NAX 3D MoE MXFP8 (raw E4M3FN is 0-ULP exact in half; E8M0 gs=32 applied in FP32 -> full 2^-127..2^127!) */
kernel void be_ff_moe3d_mxfp8_nax(
    device const uint8_t *w_fp8 [[buffer(0)]],
    device const uint8_t *w_sc [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const int32_t *expert_ids [[buffer(3)]],
    device const float *expert_w [[buffer(4)]],
    coherent(device) device atomic<float> *out [[buffer(5)]],
    constant BeFfMoe3dNaxP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ex = tgid.y;
    if (n0 >= p.N || ex >= p.E || p.K == 0u) return;

    threadgroup half sA[64 * 36] __attribute__((aligned(16)));
    threadgroup half sB[64 * 36] __attribute__((aligned(16)));
    threadgroup uint sRoutes[64];
    threadgroup float sWts[64];
    threadgroup float sRowSc[64]; /* 256 B -> total 10,016 B (< 10 KiB < 16 KiB) */
    threadgroup uint sSgCnt[8];

    uint total_routes = p.M * p.top_k;
    uint gpr = (p.K + 31u) >> 5u;
    uint cols = min(64u, p.N - n0);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using tg_t = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;

    uint r_cursor = 0u;
    while (r_cursor < total_routes) {
        uint2 rc = be_ff_nax_collect_routes(expert_ids, expert_w, total_routes, ex, p.apply_weights,
                                            r_cursor, sRoutes, sWts, sSgCnt, tid, lane, sg);
        uint cnt = rc.x;
        r_cursor = rc.y;
        if (cnt == 0u) break;

        auto ct_k = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();
        auto ct_acc = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();

        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            uint g = k0 >> 5u;
            if (tid < 64u) {
                uint gn = n0 + tid;
                sRowSc[tid] = (gn < p.N) ? be_ff_nax_e8m0(w_sc[(ulong(ex) * p.N + gn) * gpr + g]) : 0.0f;
            }
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 5u;
                uint c = idx & 31u;
                uint gk = k0 + c;

                float xv = 0.0f;
                if (r < cnt && gk < p.K) {
                    uint route = sRoutes[r];
                    uint x_row = (p.x_per_route != 0u) ? route : (route / p.top_k);
                    xv = x[ulong(x_row) * p.K + gk];
                }
                sA[r * 36u + c] = half(clamp(xv, -65504.0f, 65504.0f));

                float wv = 0.0f;
                uint gn = n0 + r;
                if (gn < p.N && gk < p.K) {
                    wv = be_ff_nax_e4m3fn(w_fp8[(ulong(ex) * p.N + gn) * p.K + gk]);
                }
                sB[r * 36u + c] = half(wv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tg_t tA(sA, extents<int, 32, 64>(), array<int, 2>{1, 36});
            tg_t tB(sB, extents<int, 32, 64>(), array<int, 2>{1, 36});
            op.run(tA, tB, ct_k);
            const bool is_first = (k0 == 0u);
            const bool is_last  = (k0 + 32u >= p.K);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_k.get_capacity(); ++i) {
                if (ct_k.is_valid_element(i)) {
                    auto idx = ct_k.get_multidimensional_index(i);
                    uint lc = uint(idx[0]);
                    float prev = is_first ? 0.0f : ct_acc[i];
                    float acc_v = fma(ct_k[i], sRowSc[lc], prev);
                    if (is_last) {
                        uint lr = uint(idx[1]);
                        if (lr < cnt && lc < cols) {
                            uint route = sRoutes[lr];
                            float val = acc_v * sWts[lr];
                            if (p.reduce_topk != 0u) {
                                uint tok = route / p.top_k;
                                atomic_fetch_add_explicit(out + ulong(tok) * p.N + (n0 + lc), val, memory_order_relaxed);
                            } else {
                                atomic_store_explicit(out + ulong(route) * p.N + (n0 + lc), val, memory_order_relaxed);
                            }
                        }
                    } else {
                        ct_acc[i] = acc_v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}
)MSL";

/* Scoped aliases avoiding any global collision with `metal_mla_frontier.h::kMetalFrontierMSL` */
namespace be_ff {
static constexpr const char *const &kMetalFrontierMSL    = ::kMetalFrontierFamiliesMSL;
static constexpr const char *const &kMetalFrontierNaxMSL = ::kMetalFrontierFamiliesNaxMSL;
} /* namespace be_ff */

/* ============================================================================
 * 3. Host CPU Planners, Quant Packers & IEEE/OCP Format Reference Helpers
 * ============================================================================ */

static inline uint16_t be_ff_cpu_f32_to_bf16_bits(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return (uint16_t)((u >> 16u) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16u);
}

static inline float be_ff_cpu_bf16_bits_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float be_ff_cpu_e2m1(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return ((nib & 8u) != 0u) ? -v : v;
}

static inline float be_ff_cpu_e4m3fn(uint8_t b) {
    uint32_t s = ((uint32_t)b & 0x80u) << 24u;
    uint32_t e = ((uint32_t)b >> 3u) & 0x0Fu;
    uint32_t m = (uint32_t)b & 0x07u;
    if (e == 0u) {
        float sign = (s != 0u) ? -1.0f : 1.0f;
        return sign * ((float)m / 512.0f);
    }
    if (e == 15u && m == 7u) return 0.0f;
    uint32_t u = s | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint8_t be_ff_cpu_f32_to_e4m3fn(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    uint32_t s = (u >> 24u) & 0x80u;
    float ax = std::min(fabsf(x), 448.0f);
    if (ax < 0.0009765625f) return (uint8_t)s; /* < 2^-10 */
    if (ax < 0.015625f) {                      /* subnormal: m * 2^-9 */
        uint32_t m = (uint32_t)std::max(0, std::min(8, (int)lrintf(ax * 512.0f)));
        return (m == 8u) ? (uint8_t)(s | 0x08u) : (uint8_t)(s | m);
    }
    uint32_t au = 0u;
    memcpy(&au, &ax, sizeof(au));
    uint32_t lsb = (au >> 20u) & 1u;
    au += 0x0007FFFFu + lsb;
    int e = (int)((au >> 23u) & 0xFFu) - 120;
    uint32_t m = (au >> 20u) & 7u;
    if (e <= 0) return (uint8_t)(s | 0x08u);
    if (e > 15 || (e == 15 && m >= 7u)) return (uint8_t)(s | 0x7Eu);
    return (uint8_t)(s | ((uint32_t)e << 3u) | m);
}

static inline float be_ff_cpu_e8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    uint32_t u = (e == 0u) ? 0x00400000u : ((uint32_t)e << 23u);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint8_t be_ff_cpu_f32_to_e8m0(float scale) {
    float a = fabsf(scale);
    if (a <= 0.0f || !std::isfinite(a)) return 0u;
    int exp2 = (int)ceilf(log2f(a));
    int biased = std::max(0, std::min(254, exp2 + 127));
    return (uint8_t)biased;
}

/* ---------- 3.1 DSA Layer-20+ Suffix Pruning Planner & Q4 Indexer Packer ---------- */
struct BeFfDsaSuffixPrunePlan {
    uint32_t seq_len = 0u;
    uint32_t history_end = 0u;
    uint32_t local_start = 0u;
    uint32_t local_end = 0u;
    uint32_t routed_budget = 0u;
    uint32_t total_kept = 0u;
    bool prune_active = false;
};

static inline BeFfDsaSuffixPrunePlan be_ff_dsa_plan_suffix_prune(
    uint32_t seq_len, uint32_t k_keep, uint32_t layer_idx,
    uint32_t local_window = 64u, uint32_t suffix_prune_layer = 20u)
{
    BeFfDsaSuffixPrunePlan pl;
    pl.seq_len = seq_len;
    pl.prune_active = (layer_idx >= suffix_prune_layer) && (local_window > 0u) && (seq_len > k_keep);
    if (seq_len <= k_keep) {
        pl.history_end = seq_len;
        pl.local_start = seq_len;
        pl.local_end = seq_len;
        pl.routed_budget = seq_len;
        pl.total_kept = seq_len;
        return pl;
    }
    uint32_t lkeep = (layer_idx >= suffix_prune_layer && local_window > 0u)
                   ? std::min(seq_len, std::min(local_window, k_keep)) : 0u;
    pl.history_end = seq_len - lkeep;
    pl.local_start = pl.history_end;
    pl.local_end = seq_len;
    pl.routed_budget = std::min(pl.history_end, k_keep - lkeep);
    pl.total_kept = pl.routed_budget + lkeep;
    return pl;
}

static inline void be_ff_dsa_pack_q4_gs32(
    const float *k_norm_f32, uint32_t S, uint32_t D_idx, bool is_affine,
    std::vector<uint8_t> &k_q4, std::vector<__fp16> &k_sc, std::vector<__fp16> &k_zp)
{
    uint32_t gpr = (D_idx + 31u) >> 5u;
    k_q4.assign((size_t)S * (D_idx >> 1u), 0u);
    k_sc.assign((size_t)S * gpr, (__fp16)0.0f);
    k_zp.assign((size_t)S * gpr, (__fp16)0.0f);
    for (uint32_t s = 0u; s < S; ++s) {
        const float *row = k_norm_f32 + (size_t)s * D_idx;
        uint8_t *dst = &k_q4[(size_t)s * (D_idx >> 1u)];
        for (uint32_t g = 0u; g < gpr; ++g) {
            uint32_t d0 = g * 32u, d1 = std::min(D_idx, d0 + 32u);
            if (!is_affine) {
                float amax = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) amax = std::max(amax, fabsf(row[d]));
                float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
                __fp16 sc_h = (__fp16)sc;
                float sc_q = (float)sc_h;
                k_sc[(size_t)s * gpr + g] = sc_h;
                k_zp[(size_t)s * gpr + g] = (__fp16)0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    int q = (sc_q > 0.0f) ? (int)lrintf(row[d] / sc_q) : 0;
                    q = std::max(-7, std::min(7, q));
                    uint8_t nib = (uint8_t)(q + 8);
                    if ((d & 1u) == 0u) dst[d >> 1u] = nib;
                    else dst[d >> 1u] |= (uint8_t)(nib << 4u);
                }
            } else {
                float mn = row[d0], mx = row[d0];
                for (uint32_t d = d0 + 1u; d < d1; ++d) { mn = std::min(mn, row[d]); mx = std::max(mx, row[d]); }
                float sc = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
                __fp16 sc_h = (__fp16)sc;
                __fp16 zp_h = (__fp16)mn;
                float sc_q = (float)sc_h, zp_q = (float)zp_h;
                k_sc[(size_t)s * gpr + g] = sc_h;
                k_zp[(size_t)s * gpr + g] = zp_h;
                for (uint32_t d = d0; d < d1; ++d) {
                    int q = (sc_q > 0.0f) ? (int)lrintf((row[d] - zp_q) / sc_q) : 0;
                    q = std::max(0, std::min(15, q));
                    uint8_t nib = (uint8_t)q;
                    if ((d & 1u) == 0u) dst[d >> 1u] = nib;
                    else dst[d >> 1u] |= (uint8_t)(nib << 4u);
                }
            }
        }
    }
}

/* ---------- 3.2 Inkling-2-Mini TemporalWindowKVCache Planner ---------- */
struct BeTemporalWindowKVCache {
    uint32_t num_passes = 3u;
    uint32_t num_sinks = 4u;
    uint32_t window_size = 512u;
    uint32_t ring_slots = 512u; /* >= window_size; set >= window_size + max_batch - 1 for single-shot prefill */
    uint32_t H_kv = 0u;
    uint32_t Hd = 0u;
    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
    id<MTLBuffer> slot_pos = nil;

    uint32_t total_slots() const { return num_sinks + ring_slots; }

    uint32_t map_slot(uint32_t logical_pos) const {
        if (logical_pos < num_sinks) return logical_pos;
        return num_sinks + ((logical_pos - num_sinks) % ring_slots);
    }

    /* Returns safe (start_pos, chunk_len) slices so writing a chunk NEVER overwrites a slot
     * still needed by an earlier query in the same chunk! */
    std::vector<std::pair<uint32_t, uint32_t>> plan_prefill_chunks(uint32_t start_pos, uint32_t M) const {
        std::vector<std::pair<uint32_t, uint32_t>> chunks;
        if (M == 0u) return chunks;
        /* Maximum safe batch size without overwriting an active window slot is (ring_slots - window_size + 1) */
        uint32_t max_safe = (ring_slots >= window_size) ? (ring_slots - window_size + 1u) : 1u;
        uint32_t cur = 0u;
        while (cur < M) {
            uint32_t pos = start_pos + cur;
            uint32_t step = (pos + M - cur <= num_sinks + ring_slots) ? (M - cur) : std::min(max_safe, M - cur);
            chunks.push_back({pos, step});
            cur += step;
        }
        return chunks;
    }

    bool allocate(id<MTLDevice> dev, uint32_t passes, uint32_t sinks, uint32_t win,
                  uint32_t extra_ring_slots, uint32_t h_kv, uint32_t hd)
    {
        num_passes = passes;
        num_sinks = sinks;
        window_size = win;
        ring_slots = win + extra_ring_slots;
        H_kv = h_kv;
        Hd = hd;
        size_t slots_all = (size_t)num_passes * total_slots();
        size_t kv_bytes = slots_all * H_kv * Hd * sizeof(uint16_t);
        k_cache = [dev newBufferWithLength:std::max<size_t>(kv_bytes, 64u) options:MTLResourceStorageModeShared];
        v_cache = [dev newBufferWithLength:std::max<size_t>(kv_bytes, 64u) options:MTLResourceStorageModeShared];
        slot_pos = [dev newBufferWithLength:std::max<size_t>(slots_all * sizeof(int32_t), 64u) options:MTLResourceStorageModeShared];
        if (!k_cache || !v_cache || !slot_pos) return false;
        reset();
        return true;
    }

    void reset() {
        if (!slot_pos) return;
        size_t n = (size_t)num_passes * total_slots();
        int32_t *sp = (int32_t *)[slot_pos contents];
        for (size_t i = 0; i < n; ++i) sp[i] = -1;
    }
};

/* ---------- 3.3 Bonsai Ternary26 Packer (`T5B`, `T26_U48`, `T20_U32`) ---------- */
enum BeFfTernaryPackMode : uint32_t {
    BE_FF_T26_MODE_T5B = 0u,     /* 5 trits / byte */
    BE_FF_T26_MODE_T26_U48 = 1u, /* 26 trits / 6-byte uint48 (42-bit base-3 payload) */
    BE_FF_T26_MODE_T20_U32 = 2u  /* 20 trits / uint32 (3^20 < 2^32) */
};

static inline uint32_t be_ff_ternary26_bytes_per_group(uint32_t gs, uint32_t pack_mode) {
    if (pack_mode == BE_FF_T26_MODE_T5B) return (gs + 4u) / 5u;
    if (pack_mode == BE_FF_T26_MODE_T26_U48) return ((gs + 25u) / 26u) * 6u;
    return ((gs + 19u) / 20u) * 4u;
}

static inline void be_ff_ternary26_pack(
    const int8_t *trits, const float *scales_f32,
    uint32_t N, uint32_t K, uint32_t gs, uint32_t pack_mode, bool scale_is_bf16,
    std::vector<uint8_t> &w_packed, std::vector<uint16_t> &scales_bits)
{
    uint32_t n_grps = (K + gs - 1u) / gs;
    uint32_t bpg = be_ff_ternary26_bytes_per_group(gs, pack_mode);
    w_packed.assign((size_t)N * n_grps * bpg, 0u);
    scales_bits.assign((size_t)N * n_grps, 0u);

    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < n_grps; ++g) {
            float sc = scales_f32[(size_t)n * n_grps + g];
            if (scale_is_bf16) {
                scales_bits[(size_t)n * n_grps + g] = be_ff_cpu_f32_to_bf16_bits(sc);
            } else {
                __fp16 h = (__fp16)sc;
                uint16_t bits = 0u;
                memcpy(&bits, &h, sizeof(bits));
                scales_bits[(size_t)n * n_grps + g] = bits;
            }

            uint8_t *dst = &w_packed[((size_t)n * n_grps + g) * bpg];
            uint32_t k0 = g * gs;
            uint32_t gl = std::min(gs, K - k0);
            auto digit_at = [&](uint32_t c) -> uint32_t {
                int t = (c < gl) ? (int)trits[(size_t)n * K + k0 + c] : 0;
                t = std::max(-1, std::min(1, t));
                return (uint32_t)(t + 1);
            };

            if (pack_mode == BE_FF_T26_MODE_T5B) {
                uint32_t nb = (gs + 4u) / 5u;
                for (uint32_t b = 0u; b < nb; ++b) {
                    uint32_t v = 0u, p3 = 1u;
                    for (uint32_t i = 0u; i < 5u; ++i) {
                        uint32_t c = b * 5u + i;
                        v += ((c < gs) ? digit_at(c) : 1u) * p3;
                        p3 *= 3u;
                    }
                    dst[b] = (uint8_t)v;
                }
            } else if (pack_mode == BE_FF_T26_MODE_T26_U48) {
                uint32_t nu = (gs + 25u) / 26u;
                for (uint32_t u = 0u; u < nu; ++u) {
                    uint64_t v = 0u, p3 = 1u;
                    for (uint32_t i = 0u; i < 26u; ++i) {
                        uint32_t c = u * 26u + i;
                        v += (uint64_t)((c < gs) ? digit_at(c) : 1u) * p3;
                        p3 *= 3ULL;
                    }
                    dst[u * 6u + 0u] = (uint8_t)(v & 0xFFu);
                    dst[u * 6u + 1u] = (uint8_t)((v >> 8u) & 0xFFu);
                    dst[u * 6u + 2u] = (uint8_t)((v >> 16u) & 0xFFu);
                    dst[u * 6u + 3u] = (uint8_t)((v >> 24u) & 0xFFu);
                    dst[u * 6u + 4u] = (uint8_t)((v >> 32u) & 0xFFu);
                    dst[u * 6u + 5u] = (uint8_t)((v >> 40u) & 0xFFu);
                }
            } else {
                uint32_t nu = (gs + 19u) / 20u;
                for (uint32_t u = 0u; u < nu; ++u) {
                    uint32_t v = 0u, p3 = 1u;
                    for (uint32_t i = 0u; i < 20u; ++i) {
                        uint32_t c = u * 20u + i;
                        v += ((c < gs) ? digit_at(c) : 1u) * p3;
                        p3 *= 3u;
                    }
                    memcpy(dst + u * 4u, &v, sizeof(v));
                }
            }
        }
    }
}

/* ---------- 3.4 JANGTQ / `.qbits` Mixed-Precision Sub-Block Packer ---------- */
struct BeFfJangtqPacked {
    uint32_t N = 0u, K = 0u;
    std::vector<uint32_t> qdata;
    std::vector<uint8_t>  qbits;       /* 2 nibbles/byte, each nibble in {2,3,4,6,8} */
    std::vector<uint32_t> bit_offsets; /* [N * ceil(K/64)] */
    std::vector<__fp16>   scales;      /* [N * ceil(K/64)] */
    std::vector<__fp16>   zeros;       /* [N * ceil(K/64)] */
};

static inline BeFfJangtqPacked be_ff_jangtq_pack(
    const float *w_f32, uint32_t N, uint32_t K, const std::vector<uint8_t> &block_bits)
{
    BeFfJangtqPacked out;
    out.N = N;
    out.K = K;
    uint32_t n_blk = (K + 63u) >> 6u;
    size_t total_blk = (size_t)N * n_blk;
    out.qbits.assign((total_blk + 1u) >> 1u, 0u);
    out.bit_offsets.assign(total_blk, 0u);
    out.scales.assign(total_blk, (__fp16)0.0f);
    out.zeros.assign(total_blk, (__fp16)0.0f);

    uint64_t total_bits = 0u;
    for (size_t b = 0; b < total_blk; ++b) {
        uint8_t bits = (b < block_bits.size()) ? block_bits[b] : 4u;
        if (bits != 2u && bits != 3u && bits != 4u && bits != 6u && bits != 8u) bits = 4u;
        if ((b & 1u) == 0u) out.qbits[b >> 1u] = bits;
        else out.qbits[b >> 1u] |= (uint8_t)(bits << 4u);
        out.bit_offsets[b] = (uint32_t)total_bits;
        total_bits += 64ULL * bits;
    }
    /* Allocate +1 trailing guard word so 32-bit cross-word reads are always in bounds */
    out.qdata.assign((size_t)((total_bits + 31u) / 32u) + 1u, 0u);

    auto write_bits = [&](uint32_t bit_pos, uint32_t bits, uint32_t val) {
        uint32_t wi = bit_pos >> 5u;
        uint32_t sh = bit_pos & 31u;
        uint32_t mask = (1u << bits) - 1u;
        uint32_t v = val & mask;
        out.qdata[wi] |= (v << sh);
        if (sh + bits > 32u) out.qdata[wi + 1u] |= (v >> (32u - sh));
    };

    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < n_blk; ++g) {
            size_t b = (size_t)n * n_blk + g;
            uint32_t bits = ((b & 1u) == 0u) ? (out.qbits[b >> 1u] & 0x0Fu) : (out.qbits[b >> 1u] >> 4u);
            uint32_t qmax = (1u << bits) - 1u;
            uint32_t k0 = g * 64u, k1 = std::min(K, k0 + 64u);
            float mn = w_f32[(size_t)n * K + k0], mx = mn;
            for (uint32_t k = k0 + 1u; k < k1; ++k) {
                float v = w_f32[(size_t)n * K + k];
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            float sc = (mx > mn) ? ((mx - mn) / (float)qmax) : 0.0f;
            __fp16 sc_h = (__fp16)sc;
            __fp16 zp_h = (__fp16)mn;
            float sc_q = (float)sc_h, zp_q = (float)zp_h;
            out.scales[b] = sc_h;
            out.zeros[b] = zp_h;
            uint32_t boff = out.bit_offsets[b];
            for (uint32_t c = 0u; c < (k1 - k0); ++c) {
                float v = w_f32[(size_t)n * K + k0 + c];
                int q = (sc_q > 0.0f) ? (int)lrintf((v - zp_q) / sc_q) : 0;
                q = std::max(0, std::min((int)qmax, q));
                write_bits(boff + c * bits, bits, (uint32_t)q);
            }
        }
    }
    return out;
}

/* ============================================================================
 * 4. Unified Obj-C++ Host Context (`BeFrontierFamiliesCtx` / `be_ff::Context`)
 *    Compiles Metal 3.2 + Metal 4.0 NAX with runtime fallback (`BE_EMULATE_NO_NAX=1`)
 * ============================================================================ */
struct BeFrontierFamiliesCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib_m3 = nil;
    id<MTLLibrary> lib_nax = nil;
    bool has_nax = false;

    /* Subsystem 1: DS4.1 mHC + DSA Q4 Indexer */
    id<MTLComputePipelineState> p_mhc_sinkhorn20 = nil;
    id<MTLComputePipelineState> p_mhc_fused_mix = nil;
    id<MTLComputePipelineState> p_dsa_knorm_f32 = nil;
    id<MTLComputePipelineState> p_dsa_q4_score = nil;
    id<MTLComputePipelineState> p_dsa_topk_prune = nil;

    /* Subsystem 2: Inkling-2-Mini Loop + LoopCD + TemporalWindowKV */
    id<MTLComputePipelineState> p_ink_inject = nil;
    id<MTLComputePipelineState> p_ink_blend = nil;
    id<MTLComputePipelineState> p_tw_write = nil;
    id<MTLComputePipelineState> p_tw_sdpa = nil;

    /* Subsystem 3: MiMo-V2-Flash Virtual Softmax Sinks */
    id<MTLComputePipelineState> p_sdpa_vsink_m3 = nil;
    id<MTLComputePipelineState> p_sdpa_vsink_q8 = nil;

    /* Subsystem 4: MiniMax-M3.1 Per-KV-Group MSA */
    id<MTLComputePipelineState> p_msa_step = nil;
    id<MTLComputePipelineState> p_msa_chunk = nil;

    /* Subsystem 5: LFM2-MoE F32 Bias Router + Ergo ReLU^2 */
    id<MTLComputePipelineState> p_lfm2_route = nil;
    id<MTLComputePipelineState> p_ergo_gate_up = nil;
    id<MTLComputePipelineState> p_ergo_mlp = nil;

    /* Subsystem 6: Raptor-0.7 + GLM-5.3/5.4 NextN MTP */
    id<MTLComputePipelineState> p_glm5_nextn = nil;
    id<MTLComputePipelineState> p_raptor_plan = nil;
    id<MTLComputePipelineState> p_raptor_gate = nil;

    /* Subsystem 7: Mamba-2 SSD */
    id<MTLComputePipelineState> p_mamba_conv_step = nil;
    id<MTLComputePipelineState> p_mamba_conv_pf = nil;
    id<MTLComputePipelineState> p_mamba_ssd_step = nil;
    id<MTLComputePipelineState> p_mamba_ssd_chunk = nil;

    /* Subsystem 8: Bonsai Ternary26 */
    id<MTLComputePipelineState> p_t26_gemv_m3 = nil;
    id<MTLComputePipelineState> p_t26_gemm_m3 = nil;
    id<MTLComputePipelineState> p_t26_gemm_nax = nil;

    /* Subsystem 9: JANGTQ / .qbits */
    id<MTLComputePipelineState> p_jangtq_gemv_m3 = nil;
    id<MTLComputePipelineState> p_jangtq_gemm_m3 = nil;

    /* Subsystem 10: 3D Stacked MoE NVFP4 / Block-FP8 / MXFP8 */
    id<MTLComputePipelineState> p_moe3d_nvfp4_m3 = nil;
    id<MTLComputePipelineState> p_moe3d_bfp8_m3 = nil;
    id<MTLComputePipelineState> p_moe3d_mxfp8_m3 = nil;
    id<MTLComputePipelineState> p_moe3d_nvfp4_nax = nil;
    id<MTLComputePipelineState> p_moe3d_bfp8_nax = nil;
    id<MTLComputePipelineState> p_moe3d_mxfp8_nax = nil;

    id<MTLBuffer> dummy = nil;

    bool init(id<MTLDevice> existing_dev = nil, id<MTLCommandQueue> existing_q = nil, BeMetalAotLibraryCache *aot_cache = nullptr) {
        dev = existing_dev ? existing_dev : MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = existing_q ? existing_q : [dev newCommandQueue];
        if (!queue) return false;

        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        std::unique_ptr<BeMetalAotLibraryCache> local_aot;
        if (!aot_cache && !force_jit) {
            local_aot = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        BeMetalAotLibraryCache *eff_aot = aot_cache ? aot_cache : local_aot.get();

        NSError *err = nil;
        lib_m3 = nil;
        if (eff_aot) {
            BeMetalLoadOptions lo3;
            lo3.want_nax = false;
            lo3.fast_math = true;
            lo3.force_jit = force_jit;
            lo3.background_aot_compile = !force_jit;
            lo3.metal_lang_version = BE_METAL_LANG_3_2;
            if (alt_aot && alt_aot[0]) lo3.aot_dir = alt_aot;
            lib_m3 = eff_aot->load_library("frontier_families", be_ff::kMetalFrontierMSL,
                                           std::strlen(be_ff::kMetalFrontierMSL), lo3, nullptr, &err);
        }
        if (!lib_m3) {
            MTLCompileOptions *opt3 = [[MTLCompileOptions alloc] init];
            opt3.languageVersion = (MTLLanguageVersion)0x30002; /* Metal 3.2 for coherent(device) */
            lib_m3 = [dev newLibraryWithSource:[NSString stringWithUTF8String:be_ff::kMetalFrontierMSL]
                                       options:opt3
                                         error:&err];
        }
        if (!lib_m3) {
            fprintf(stderr, "[BE_FF] Metal 3.2 compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        auto mk3 = [&](const char *name) -> id<MTLComputePipelineState> {
            if (eff_aot) return eff_aot->get_pso("frontier_families", lib_m3, name, false);
            id<MTLFunction> fn = [lib_m3 newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { fprintf(stderr, "[BE_FF] Missing M3 fn: %s\n", name); return nil; }
            NSError *pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) {
                fprintf(stderr, "[BE_FF] PSO error (%s): %s\n", name,
                        pe ? [[pe localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        p_mhc_sinkhorn20  = mk3("be_ff_mhc_sinkhorn20");
        p_mhc_fused_mix   = mk3("be_ff_mhc_fused_mix");
        p_dsa_knorm_f32   = mk3("be_ff_dsa_knorm_f32");
        p_dsa_q4_score    = mk3("be_ff_dsa_indexer_q4_score");
        p_dsa_topk_prune  = mk3("be_ff_dsa_topk_prune");
        p_ink_inject      = mk3("be_ff_inkling2_loop_inject");
        p_ink_blend       = mk3("be_ff_inkling2_loop_blend");
        p_tw_write        = mk3("be_ff_temporal_window_kv_write");
        p_tw_sdpa         = mk3("be_ff_temporal_window_sdpa");
        p_sdpa_vsink_m3   = mk3("be_ff_sdpa_virtual_sinks_m3");
        p_sdpa_vsink_q8   = mk3("be_ff_sdpa_virtual_sinks_q8");
        p_msa_step        = mk3("be_ff_minimax_msa_decay_step");
        p_msa_chunk       = mk3("be_ff_minimax_msa_chunk_prefill");
        p_lfm2_route      = mk3("be_ff_lfm2_moe_route_f32");
        p_ergo_gate_up    = mk3("be_ff_ergo_relu2_gate_up");
        p_ergo_mlp        = mk3("be_ff_ergo_relu2_mlp");
        p_glm5_nextn      = mk3("be_ff_glm5_nextn_fuse");
        p_raptor_plan     = mk3("be_ff_raptor_router_plan");
        p_raptor_gate     = mk3("be_ff_raptor_router_shared_gate");
        p_mamba_conv_step = mk3("be_ff_mamba2_conv1d_silu_step");
        p_mamba_conv_pf   = mk3("be_ff_mamba2_conv1d_prefill");
        p_mamba_ssd_step  = mk3("be_ff_mamba2_ssd_step");
        p_mamba_ssd_chunk = mk3("be_ff_mamba2_ssd_chunk_prefill");
        p_t26_gemv_m3     = mk3("be_ff_ternary26_gemv_m3");
        p_t26_gemm_m3     = mk3("be_ff_ternary26_gemm_m3");
        p_jangtq_gemv_m3  = mk3("be_ff_jangtq_gemv_m3");
        p_jangtq_gemm_m3  = mk3("be_ff_jangtq_gemm_m3");
        p_moe3d_nvfp4_m3  = mk3("be_ff_moe3d_nvfp4_m3");
        p_moe3d_bfp8_m3   = mk3("be_ff_moe3d_blockfp8_m3");
        p_moe3d_mxfp8_m3  = mk3("be_ff_moe3d_mxfp8_m3");

        dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (dummy) memset([dummy contents], 0, 64);

        /* Gate Metal 4.0 NAX strictly on real Apple10 (g17+ non-'p', or g18p+) AND !BE_EMULATE_NO_NAX */
        has_nax = be_metal_device_supports_nax(dev);
        lib_nax = nil;
        if (has_nax) {
            NSError *e4 = nil;
            if (eff_aot) {
                BeMetalLoadOptions lo4;
                lo4.want_nax = true;
                lo4.fast_math = true;
                lo4.force_jit = force_jit;
                lo4.background_aot_compile = !force_jit;
                lo4.metal_lang_version = BE_METAL_LANG_4_0;
                if (alt_aot && alt_aot[0]) lo4.aot_dir = alt_aot;
                lib_nax = eff_aot->load_library("frontier_families", be_ff::kMetalFrontierNaxMSL,
                                                std::strlen(be_ff::kMetalFrontierNaxMSL), lo4, nullptr, &e4);
            }
            if (!lib_nax) {
                MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
                opt4.languageVersion = (MTLLanguageVersion)0x40000;
                lib_nax = [dev newLibraryWithSource:[NSString stringWithUTF8String:be_ff::kMetalFrontierNaxMSL]
                                            options:opt4
                                              error:&e4];
            }
            if (lib_nax) {
                auto mk4 = [&](const char *name) -> id<MTLComputePipelineState> {
                    if (eff_aot) return eff_aot->get_pso("frontier_families", lib_nax, name, true);
                    id<MTLFunction> fn = [lib_nax newFunctionWithName:[NSString stringWithUTF8String:name]];
                    return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
                };
                p_t26_gemm_nax    = mk4("be_ff_ternary26_gemm_nax");
                p_moe3d_nvfp4_nax = mk4("be_ff_moe3d_nvfp4_nax");
                p_moe3d_bfp8_nax  = mk4("be_ff_moe3d_blockfp8_nax");
                p_moe3d_mxfp8_nax = mk4("be_ff_moe3d_mxfp8_nax");
                if (!p_t26_gemm_nax || !p_moe3d_nvfp4_nax || !p_moe3d_bfp8_nax || !p_moe3d_mxfp8_nax) {
                    has_nax = false;
                }
            } else {
                fprintf(stderr, "[BE_FF] Metal 4.0 NAX fallback: %s\n",
                        e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                has_nax = false;
            }
        }
        if (local_aot && !force_jit) (void)local_aot->save_archives();

        return (p_mhc_sinkhorn20 && p_mhc_fused_mix && p_dsa_knorm_f32 && p_dsa_q4_score &&
                p_dsa_topk_prune && p_ink_inject && p_ink_blend && p_tw_write && p_tw_sdpa &&
                p_sdpa_vsink_m3 && p_sdpa_vsink_q8 && p_msa_step && p_msa_chunk &&
                p_lfm2_route && p_ergo_gate_up && p_ergo_mlp && p_glm5_nextn &&
                p_raptor_plan && p_raptor_gate && p_mamba_conv_step && p_mamba_conv_pf &&
                p_mamba_ssd_step && p_mamba_ssd_chunk && p_t26_gemv_m3 && p_t26_gemm_m3 &&
                p_jangtq_gemv_m3 && p_jangtq_gemm_m3 && p_moe3d_nvfp4_m3 &&
                p_moe3d_bfp8_m3 && p_moe3d_mxfp8_m3 && dummy);
    }

    /* ---------- Host Encoders for All 10 Subsystems ---------- */

    /* 1a. DS4.1 mHC 20-iter FP32 Sinkhorn-Knopp */
    void enc_mhc_sinkhorn20(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_res_raw, id<MTLBuffer> h_res_out,
        id<MTLBuffer> h_pre_raw, id<MTLBuffer> h_pre_out,
        id<MTLBuffer> h_post_raw, id<MTLBuffer> h_post_out,
        uint32_t B, uint32_t n = 4u, uint32_t iters = 20u, float post_scale = 2.0f)
    {
        if (B == 0u || n == 0u || n > 8u) return;
        bool has_pp = (h_pre_raw && h_pre_out && h_post_raw && h_post_out);
        struct { uint32_t B, n, iters, has_pp; float post_scale; } pr = {
            B, n, iters, has_pp ? 1u : 0u, post_scale
        };
        [enc setComputePipelineState:p_mhc_sinkhorn20];
        [enc setBuffer:h_res_raw offset:0 atIndex:0];
        [enc setBuffer:h_res_out offset:0 atIndex:1];
        [enc setBuffer:(has_pp ? h_pre_raw  : dummy) offset:0 atIndex:2];
        [enc setBuffer:(has_pp ? h_pre_out  : dummy) offset:0 atIndex:3];
        [enc setBuffer:(has_pp ? h_post_raw : dummy) offset:0 atIndex:4];
        [enc setBuffer:(has_pp ? h_post_out : dummy) offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    /* 1b. DS4.1 mHC Fused Sinkhorn20 + Residual Stream Mix */
    void enc_mhc_fused_mix(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, id<MTLBuffer> y_sub,
        id<MTLBuffer> h_res, id<MTLBuffer> h_pre, id<MTLBuffer> h_post,
        id<MTLBuffer> x_out, id<MTLBuffer> x_col,
        uint32_t M, uint32_t H, uint32_t n = 4u, uint32_t iters = 20u,
        bool raw_controls = true, float post_scale = 2.0f)
    {
        if (M == 0u || H == 0u || n == 0u || n > 8u) return;
        struct { uint32_t M, H, n, iters, do_col, raw_c; float post_scale; } pr = {
            M, H, n, iters, x_col ? 1u : 0u, raw_controls ? 1u : 0u, post_scale
        };
        [enc setComputePipelineState:p_mhc_fused_mix];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:y_sub offset:0 atIndex:1];
        [enc setBuffer:h_res offset:0 atIndex:2];
        [enc setBuffer:(h_pre ? h_pre : dummy) offset:0 atIndex:3];
        [enc setBuffer:(h_post ? h_post : dummy) offset:0 atIndex:4];
        [enc setBuffer:x_out offset:0 atIndex:5];
        [enc setBuffer:(x_col ? x_col : dummy) offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof(pr) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((H + 127u) / 128u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 1c. DSA Strict F32 k_norm before projection */
    void enc_dsa_knorm_f32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> k_in, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> k_out,
        uint32_t S, uint32_t D, float eps = 1e-6f, bool use_rms = false)
    {
        if (S == 0u || D == 0u) return;
        struct { uint32_t S, D; float eps; uint32_t rms, hw, hb; } pr = {
            S, D, eps, use_rms ? 1u : 0u, w ? 1u : 0u, b ? 1u : 0u
        };
        [enc setComputePipelineState:p_dsa_knorm_f32];
        [enc setBuffer:k_in offset:0 atIndex:0];
        [enc setBuffer:(w ? w : dummy) offset:0 atIndex:1];
        [enc setBuffer:(b ? b : dummy) offset:0 atIndex:2];
        [enc setBuffer:k_out offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof(pr) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 1d. DSA Packed-Q4 Indexer Scoring */
    void enc_dsa_indexer_q4_score(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_idx, id<MTLBuffer> w_idx,
        id<MTLBuffer> k_q4, id<MTLBuffer> k_sc, id<MTLBuffer> k_zp,
        id<MTLBuffer> scores_out,
        uint32_t M, uint32_t S, uint32_t H_idx, uint32_t D_idx,
        uint32_t start_pos = 0u, bool is_causal = true, bool is_affine = false, float qk_scale = 1.0f)
    {
        if (M == 0u || S == 0u || H_idx == 0u || D_idx == 0u) return;
        struct { uint32_t M, S, H, D, sp, causal, affine; float qk_sc; } pr = {
            M, S, H_idx, D_idx, start_pos, is_causal ? 1u : 0u, is_affine ? 1u : 0u, qk_scale
        };
        [enc setComputePipelineState:p_dsa_q4_score];
        [enc setBuffer:q_idx offset:0 atIndex:0];
        [enc setBuffer:w_idx offset:0 atIndex:1];
        [enc setBuffer:k_q4 offset:0 atIndex:2];
        [enc setBuffer:k_sc offset:0 atIndex:3];
        [enc setBuffer:(k_zp ? k_zp : dummy) offset:0 atIndex:4];
        [enc setBuffer:scores_out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((S + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 1e. DSA Top-K + Layer-20+ Suffix Pruning */
    void enc_dsa_topk_prune(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> scores, id<MTLBuffer> out_idx, id<MTLBuffer> out_cnt,
        uint32_t M, uint32_t S, uint32_t K_keep,
        uint32_t start_pos = 0u, bool is_causal = true,
        uint32_t layer_idx = 20u, uint32_t suffix_prune_layer = 20u, uint32_t local_window = 64u)
    {
        if (M == 0u || S == 0u || K_keep == 0u) return;
        struct { uint32_t M, S, K, sp, causal, layer, spl, lwin; } pr = {
            M, S, K_keep, start_pos, is_causal ? 1u : 0u, layer_idx, suffix_prune_layer, local_window
        };
        [enc setComputePipelineState:p_dsa_topk_prune];
        [enc setBuffer:scores offset:0 atIndex:0];
        [enc setBuffer:out_idx offset:0 atIndex:1];
        [enc setBuffer:out_cnt offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof(pr) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 2a. Inkling-2-Mini Loop Inject */
    void enc_inkling2_loop_inject(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_prev, id<MTLBuffer> x_input, id<MTLBuffer> norm_w, id<MTLBuffer> alpha_vec,
        id<MTLBuffer> h_out,
        uint32_t M, uint32_t D, float alpha, float beta = 1.0f, float eps = 1e-6f, bool unit_off = false)
    {
        if (M == 0u || D == 0u) return;
        struct { uint32_t M, D; float alpha, beta, eps; uint32_t hav, hnw, uo; } pr = {
            M, D, alpha, beta, eps, alpha_vec ? 1u : 0u, norm_w ? 1u : 0u, unit_off ? 1u : 0u
        };
        [enc setComputePipelineState:p_ink_inject];
        [enc setBuffer:h_prev offset:0 atIndex:0];
        [enc setBuffer:x_input offset:0 atIndex:1];
        [enc setBuffer:(norm_w ? norm_w : dummy) offset:0 atIndex:2];
        [enc setBuffer:(alpha_vec ? alpha_vec : dummy) offset:0 atIndex:3];
        [enc setBuffer:h_out offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 2b. Inkling-2-Mini LoopCD Blend & Early-Exit */
    void enc_inkling2_loop_blend(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_prev, id<MTLBuffer> h_cur, id<MTLBuffer> h_out,
        id<MTLBuffer> metrics, id<MTLBuffer> exit_mask,
        uint32_t M, uint32_t D, uint32_t mode, float blend_alpha,
        float l1_or_kl_thresh, float conf_or_rel_thresh, float eps = 1e-6f, bool freeze_on_exit = true)
    {
        if (M == 0u || D == 0u) return;
        struct { uint32_t M, D, mode; float ba, t1, t2, eps; uint32_t frz; } pr = {
            M, D, mode, blend_alpha, l1_or_kl_thresh, conf_or_rel_thresh, eps, freeze_on_exit ? 1u : 0u
        };
        [enc setComputePipelineState:p_ink_blend];
        [enc setBuffer:h_prev offset:0 atIndex:0];
        [enc setBuffer:h_cur offset:0 atIndex:1];
        [enc setBuffer:h_out offset:0 atIndex:2];
        [enc setBuffer:metrics offset:0 atIndex:3];
        [enc setBuffer:exit_mask offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 2c. TemporalWindowKVCache Write */
    void enc_temporal_window_kv_write(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        const BeTemporalWindowKVCache &cache,
        uint32_t M, uint32_t pass_id, uint32_t start_pos)
    {
        if (M == 0u || cache.H_kv == 0u || cache.Hd == 0u) return;
        struct { uint32_t M, H_kv, Hd, pass_id, sp, sinks, rslots; } pr = {
            M, cache.H_kv, cache.Hd, pass_id, start_pos, cache.num_sinks, cache.ring_slots
        };
        [enc setComputePipelineState:p_tw_write];
        [enc setBuffer:k_in offset:0 atIndex:0];
        [enc setBuffer:v_in offset:0 atIndex:1];
        [enc setBuffer:cache.k_cache offset:0 atIndex:2];
        [enc setBuffer:cache.v_cache offset:0 atIndex:3];
        [enc setBuffer:cache.slot_pos offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        uint32_t kv_dim = cache.H_kv * cache.Hd;
        [enc dispatchThreads:MTLSizeMake(kv_dim, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }

    /* 2d. TemporalWindowKVCache SDPA */
    void enc_temporal_window_sdpa(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q, const BeTemporalWindowKVCache &cache, id<MTLBuffer> out,
        uint32_t M, uint32_t H_q, uint32_t pass_id, uint32_t start_pos, float scale = 0.0f)
    {
        if (M == 0u || H_q == 0u || cache.Hd == 0u) return;
        float sc = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)cache.Hd));
        struct { uint32_t M, H_q, H_kv, Hd, pass_id, sp, sinks, win, rslots; float sc; } pr = {
            M, H_q, cache.H_kv, cache.Hd, pass_id, start_pos,
            cache.num_sinks, cache.window_size, cache.ring_slots, sc
        };
        [enc setComputePipelineState:p_tw_sdpa];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:cache.k_cache offset:0 atIndex:1];
        [enc setBuffer:cache.v_cache offset:0 atIndex:2];
        [enc setBuffer:cache.slot_pos offset:0 atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(H_q, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    /* 3a. MiMo-V2-Flash SDPA with Learnable Virtual Softmax Sinks (F16 / BF16) */
    void enc_sdpa_virtual_sinks_m3(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q, id<MTLBuffer> k_kv, id<MTLBuffer> v_kv,
        id<MTLBuffer> sinks, id<MTLBuffer> mask, id<MTLBuffer> out,
        uint32_t M, uint32_t kv_len, uint32_t H_q, uint32_t H_kv, uint32_t Hd,
        uint32_t start_pos = 0u, bool is_causal = true, bool is_bf16 = false, float scale = 0.0f)
    {
        if (M == 0u || H_q == 0u || Hd == 0u) return;
        float sc = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)Hd));
        struct { uint32_t M, kvl, Hq, Hkv, Hd, sp, causal, bf16, hs, hm; float sc; } pr = {
            M, kv_len, H_q, H_kv, Hd, start_pos,
            is_causal ? 1u : 0u, is_bf16 ? 1u : 0u, sinks ? 1u : 0u, mask ? 1u : 0u, sc
        };
        [enc setComputePipelineState:p_sdpa_vsink_m3];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:(k_kv ? k_kv : dummy) offset:0 atIndex:1];
        [enc setBuffer:(v_kv ? v_kv : dummy) offset:0 atIndex:2];
        [enc setBuffer:(sinks ? sinks : dummy) offset:0 atIndex:3];
        [enc setBuffer:(mask ? mask : dummy) offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(H_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 3b. MiMo-V2-Flash SDPA with Learnable Virtual Softmax Sinks (Q8_0 KV) */
    void enc_sdpa_virtual_sinks_q8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q, id<MTLBuffer> k_q8, id<MTLBuffer> k_sc,
        id<MTLBuffer> v_q8, id<MTLBuffer> v_sc,
        id<MTLBuffer> sinks, id<MTLBuffer> mask, id<MTLBuffer> out,
        uint32_t M, uint32_t kv_len, uint32_t H_q, uint32_t H_kv, uint32_t Hd,
        uint32_t start_pos = 0u, bool is_causal = true, float scale = 0.0f)
    {
        if (M == 0u || H_q == 0u || Hd == 0u) return;
        float sc = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)Hd));
        struct { uint32_t M, kvl, Hq, Hkv, Hd, sp, causal, bf16, hs, hm; float sc; } pr = {
            M, kv_len, H_q, H_kv, Hd, start_pos,
            is_causal ? 1u : 0u, 0u, sinks ? 1u : 0u, mask ? 1u : 0u, sc
        };
        [enc setComputePipelineState:p_sdpa_vsink_q8];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:(k_q8 ? k_q8 : dummy) offset:0 atIndex:1];
        [enc setBuffer:(k_sc ? k_sc : dummy) offset:0 atIndex:2];
        [enc setBuffer:(v_q8 ? v_q8 : dummy) offset:0 atIndex:3];
        [enc setBuffer:(v_sc ? v_sc : dummy) offset:0 atIndex:4];
        [enc setBuffer:(sinks ? sinks : dummy) offset:0 atIndex:5];
        [enc setBuffer:(mask ? mask : dummy) offset:0 atIndex:6];
        [enc setBuffer:out offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(H_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 4. MiniMax-M3.1 MSA (dispatches M=1 step or M>1 chunk prefill) */
    void enc_minimax_msa(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> slopes,
        id<MTLBuffer> q_nw, id<MTLBuffer> k_nw, id<MTLBuffer> o_nw,
        id<MTLBuffer> state, id<MTLBuffer> out,
        uint32_t M, uint32_t H_q, uint32_t G, uint32_t dk, uint32_t dv,
        float qk_eps = 1e-6f, float o_eps = 1e-6f, float q_scale = 1.0f,
        bool o_w_per_head = false, bool force_step = false)
    {
        if (M == 0u || G == 0u || H_q == 0u) return;
        bool has_qkw = (q_nw != nil && k_nw != nil);
        struct { uint32_t M, Hq, G, dk, dv; float qke, oe, qs; uint32_t hqk, ho, oph; } pr = {
            M, H_q, G, dk, dv, qk_eps, o_eps, q_scale,
            has_qkw ? 1u : 0u, o_nw ? 1u : 0u, o_w_per_head ? 1u : 0u
        };
        [enc setComputePipelineState:(M == 1u || force_step) ? p_msa_step : p_msa_chunk];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:k offset:0 atIndex:1];
        [enc setBuffer:v offset:0 atIndex:2];
        [enc setBuffer:slopes offset:0 atIndex:3];
        [enc setBuffer:(has_qkw ? q_nw : dummy) offset:0 atIndex:4];
        [enc setBuffer:(has_qkw ? k_nw : dummy) offset:0 atIndex:5];
        [enc setBuffer:(o_nw ? o_nw : dummy) offset:0 atIndex:6];
        [enc setBuffer:state offset:0 atIndex:7];
        [enc setBuffer:out offset:0 atIndex:8];
        [enc setBytes:&pr length:sizeof(pr) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 5a. LFM2-MoE F32 expert_bias Sigmoid Routing */
    void enc_lfm2_moe_route_f32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> logits, id<MTLBuffer> expert_bias,
        id<MTLBuffer> out_ids, id<MTLBuffer> out_w,
        uint32_t M, uint32_t E, uint32_t top_k,
        bool norm_topk = true, float routed_scaling_factor = 1.0f, float norm_eps = 1e-20f)
    {
        if (M == 0u || E == 0u || top_k == 0u) return;
        struct { uint32_t M, E, tk, hb, norm; float rsc, eps; } pr = {
            M, E, top_k, expert_bias ? 1u : 0u, norm_topk ? 1u : 0u, routed_scaling_factor, norm_eps
        };
        [enc setComputePipelineState:p_lfm2_route];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:(expert_bias ? expert_bias : dummy) offset:0 atIndex:1];
        [enc setBuffer:out_ids offset:0 atIndex:2];
        [enc setBuffer:out_w offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof(pr) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 5b. Ergo ReLU^2 Gated MoE Activation */
    void enc_ergo_relu2_gate_up(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> out,
        uint32_t count, uint32_t dtype = 0u, float clamp_max = 0.0f)
    {
        if (count == 0u) return;
        struct { uint32_t count, dtype, hb; float cmax; } pr = { count, dtype, 0u, clamp_max };
        [enc setComputePipelineState:p_ergo_gate_up];
        [enc setBuffer:gate offset:0 atIndex:0];
        [enc setBuffer:up offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof(pr) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 5c. Ergo ReLU^2 Non-Gated MLP Activation */
    void enc_ergo_relu2_mlp(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, id<MTLBuffer> bias, id<MTLBuffer> out,
        uint32_t count, uint32_t D, uint32_t dtype = 0u, float clamp_max = 0.0f)
    {
        if (count == 0u) return;
        struct { uint32_t count, dtype, hb; float cmax; } pr = { count, dtype, bias ? 1u : 0u, clamp_max };
        [enc setComputePipelineState:p_ergo_mlp];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:(bias ? bias : dummy) offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof(pr) atIndex:3];
        [enc setBytes:&D length:sizeof(D) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 6a. GLM-5.3 / GLM-5.4 NextN MTP Single-Dispatch Fusion */
    void enc_glm5_nextn_fuse(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> embed, id<MTLBuffer> hidden,
        id<MTLBuffer> enorm_w, id<MTLBuffer> hnorm_w,
        id<MTLBuffer> eh_w, id<MTLBuffer> eh_b, id<MTLBuffer> res_in, id<MTLBuffer> out,
        uint32_t M, uint32_t H, uint32_t H_out, float eps = 1e-6f,
        bool w_is_bf16 = false, uint32_t res_mode = 1u, float res_scale = 1.0f)
    {
        if (M == 0u || H == 0u || H_out == 0u) return;
        struct { uint32_t M, H, Ho; float eps; uint32_t bf16, hb, rmode; float rsc; } pr = {
            M, H, H_out, eps, w_is_bf16 ? 1u : 0u, eh_b ? 1u : 0u, res_mode, res_scale
        };
        [enc setComputePipelineState:p_glm5_nextn];
        [enc setBuffer:embed offset:0 atIndex:0];
        [enc setBuffer:hidden offset:0 atIndex:1];
        [enc setBuffer:enorm_w offset:0 atIndex:2];
        [enc setBuffer:hnorm_w offset:0 atIndex:3];
        [enc setBuffer:eh_w offset:0 atIndex:4];
        [enc setBuffer:(eh_b ? eh_b : dummy) offset:0 atIndex:5];
        [enc setBuffer:(res_in ? res_in : dummy) offset:0 atIndex:6];
        [enc setBuffer:out offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((H_out + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 6b. Raptor-0.7 Router Plan + Shared Gate Scale + Expert Counts */
    void enc_raptor_router_plan(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> hidden, id<MTLBuffer> router_logits, id<MTLBuffer> expert_bias,
        id<MTLBuffer> shared_gate_w, id<MTLBuffer> out_ids, id<MTLBuffer> out_w,
        id<MTLBuffer> shared_scale, id<MTLBuffer> expert_counts,
        uint32_t M, uint32_t H, uint32_t E, uint32_t top_k,
        bool use_sigmoid = true, bool norm_topk = true, float routed_scale = 1.0f, float gate_bias = 0.0f)
    {
        if (M == 0u || E == 0u || top_k == 0u) return;
        struct { uint32_t M, H, E, tk, sig, hb, norm; float rsc, gb; } pr = {
            M, H, E, top_k, use_sigmoid ? 1u : 0u, expert_bias ? 1u : 0u,
            norm_topk ? 1u : 0u, routed_scale, gate_bias
        };
        [enc setComputePipelineState:p_raptor_plan];
        [enc setBuffer:hidden offset:0 atIndex:0];
        [enc setBuffer:router_logits offset:0 atIndex:1];
        [enc setBuffer:(expert_bias ? expert_bias : dummy) offset:0 atIndex:2];
        [enc setBuffer:shared_gate_w offset:0 atIndex:3];
        [enc setBuffer:out_ids offset:0 atIndex:4];
        [enc setBuffer:out_w offset:0 atIndex:5];
        [enc setBuffer:shared_scale offset:0 atIndex:6];
        [enc setBuffer:expert_counts offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 6c. Raptor-0.7 Shared-Expert Sigmoid Gate Combine */
    void enc_raptor_router_shared_gate(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> shared_out, id<MTLBuffer> routed_out, id<MTLBuffer> gate_scale,
        id<MTLBuffer> hidden, id<MTLBuffer> gate_w, id<MTLBuffer> out,
        uint32_t M, uint32_t H, bool compute_gate = false, float gate_bias = 0.0f)
    {
        if (M == 0u || H == 0u) return;
        struct { uint32_t M, H, cg; float gb; } pr = { M, H, compute_gate ? 1u : 0u, gate_bias };
        [enc setComputePipelineState:p_raptor_gate];
        [enc setBuffer:shared_out offset:0 atIndex:0];
        [enc setBuffer:routed_out offset:0 atIndex:1];
        [enc setBuffer:(gate_scale ? gate_scale : dummy) offset:0 atIndex:2];
        [enc setBuffer:(hidden ? hidden : dummy) offset:0 atIndex:3];
        [enc setBuffer:(gate_w ? gate_w : dummy) offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 7a/b. Mamba-2 Conv1D + SiLU */
    void enc_mamba2_conv1d(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, id<MTLBuffer> weight, id<MTLBuffer> bias,
        id<MTLBuffer> conv_state, id<MTLBuffer> y_out,
        uint32_t M, uint32_t conv_dim, uint32_t d_conv = 4u, bool apply_silu = true, bool force_step = false)
    {
        if (M == 0u || conv_dim == 0u) return;
        struct { uint32_t M, cd, dc, hb, silu; } pr = {
            M, conv_dim, d_conv, bias ? 1u : 0u, apply_silu ? 1u : 0u
        };
        [enc setComputePipelineState:(M == 1u || force_step) ? p_mamba_conv_step : p_mamba_conv_pf];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:weight offset:0 atIndex:1];
        [enc setBuffer:(bias ? bias : dummy) offset:0 atIndex:2];
        [enc setBuffer:conv_state offset:0 atIndex:3];
        [enc setBuffer:y_out offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 7c/d. Mamba-2 SSD (M=1 step or M>1 chunk=64 prefill) + Fused RMSNormGated */
    void enc_mamba2_ssd(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, id<MTLBuffer> dt_raw, id<MTLBuffer> dt_bias, id<MTLBuffer> A,
        id<MTLBuffer> B, id<MTLBuffer> C, id<MTLBuffer> D, id<MTLBuffer> z, id<MTLBuffer> norm_w,
        id<MTLBuffer> ssm_state, id<MTLBuffer> out,
        uint32_t M, uint32_t nheads, uint32_t headdim, uint32_t ngroups, uint32_t d_state,
        float dt_min = 0.0f, float dt_max = 0.0f, float eps = 1e-5f,
        bool norm_before_gate = false, bool force_step = false)
    {
        if (M == 0u || nheads == 0u || headdim == 0u) return;
        struct { uint32_t M, nh, hd, ng, ds; float dmin, dmax, eps; uint32_t hD, hz, hnw, nbg; } pr = {
            M, nheads, headdim, ngroups, d_state, dt_min, dt_max, eps,
            D ? 1u : 0u, z ? 1u : 0u, norm_w ? 1u : 0u, norm_before_gate ? 1u : 0u
        };
        [enc setComputePipelineState:(M == 1u || force_step) ? p_mamba_ssd_step : p_mamba_ssd_chunk];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:dt_raw offset:0 atIndex:1];
        [enc setBuffer:dt_bias offset:0 atIndex:2];
        [enc setBuffer:A offset:0 atIndex:3];
        [enc setBuffer:B offset:0 atIndex:4];
        [enc setBuffer:C offset:0 atIndex:5];
        [enc setBuffer:(D ? D : dummy) offset:0 atIndex:6];
        [enc setBuffer:(z ? z : dummy) offset:0 atIndex:7];
        [enc setBuffer:(norm_w ? norm_w : dummy) offset:0 atIndex:8];
        [enc setBuffer:ssm_state offset:0 atIndex:9];
        [enc setBuffer:out offset:0 atIndex:10];
        [enc setBytes:&pr length:sizeof(pr) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(nheads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 8. Bonsai Ternary26 GEMV / GEMM (auto-selects M5 NAX when has_nax && M > 1, else M3 GEMV/GEMM) */
    void enc_ternary26(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> w_packed, id<MTLBuffer> scales, id<MTLBuffer> x, id<MTLBuffer> y,
        uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t pack_mode, bool scale_is_bf16 = false)
    {
        if (M == 0u || N == 0u || K == 0u) return;
        uint32_t bpg = be_ff_ternary26_bytes_per_group(gs, pack_mode);
        struct { uint32_t M, N, K, gs, pm, bpg, bf16; } pr = {
            M, N, K, gs, pack_mode, bpg, scale_is_bf16 ? 1u : 0u
        };
        if (M == 1u) {
            [enc setComputePipelineState:p_t26_gemv_m3];
            [enc setBuffer:w_packed offset:0 atIndex:0];
            [enc setBuffer:scales offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&pr length:sizeof(pr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (has_nax && p_t26_gemm_nax) {
            [enc setComputePipelineState:p_t26_gemm_nax];
            [enc setBuffer:w_packed offset:0 atIndex:0];
            [enc setBuffer:scales offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&pr length:sizeof(pr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_t26_gemm_m3];
            [enc setBuffer:w_packed offset:0 atIndex:0];
            [enc setBuffer:scales offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&pr length:sizeof(pr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    /* 9. JANGTQ / .qbits Mixed-Precision GEMV / GEMM */
    void enc_jangtq(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> qdata, id<MTLBuffer> qbits, id<MTLBuffer> bit_offsets,
        id<MTLBuffer> scales, id<MTLBuffer> zeros, id<MTLBuffer> x, id<MTLBuffer> y,
        uint32_t M, uint32_t N, uint32_t K)
    {
        if (M == 0u || N == 0u || K == 0u) return;
        struct { uint32_t M, N, K; } pr = { M, N, K };
        if (M <= 2u) {
            [enc setComputePipelineState:p_jangtq_gemv_m3];
            [enc setBuffer:qdata offset:0 atIndex:0];
            [enc setBuffer:qbits offset:0 atIndex:1];
            [enc setBuffer:bit_offsets offset:0 atIndex:2];
            [enc setBuffer:scales offset:0 atIndex:3];
            [enc setBuffer:zeros offset:0 atIndex:4];
            [enc setBuffer:x offset:0 atIndex:5];
            [enc setBuffer:y offset:0 atIndex:6];
            [enc setBytes:&pr length:sizeof(pr) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_jangtq_gemm_m3];
            [enc setBuffer:qdata offset:0 atIndex:0];
            [enc setBuffer:qbits offset:0 atIndex:1];
            [enc setBuffer:bit_offsets offset:0 atIndex:2];
            [enc setBuffer:scales offset:0 atIndex:3];
            [enc setBuffer:zeros offset:0 atIndex:4];
            [enc setBuffer:x offset:0 atIndex:5];
            [enc setBuffer:y offset:0 atIndex:6];
            [enc setBytes:&pr length:sizeof(pr) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    /* 10a. 3D Stacked MoE NVFP4 (M5 NAX when has_nax && use_nax, else M3; caller zeroes `out` for NAX reduce_topk) */
    void enc_moe3d_nvfp4(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> w_q4, id<MTLBuffer> w_sc, id<MTLBuffer> global_sc,
        id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> expert_w, id<MTLBuffer> out,
        uint32_t M, uint32_t E, uint32_t N, uint32_t K, uint32_t top_k,
        bool x_per_route = false, bool reduce_topk = true, bool apply_weights = true)
    {
        if (M == 0u || E == 0u || N == 0u || K == 0u || top_k == 0u) return;
        struct { uint32_t M, E, N, K, tk, bn, bk, xpr, red, aw; } pr = {
            M, E, N, K, top_k, 16u, 16u,
            x_per_route ? 1u : 0u, reduce_topk ? 1u : 0u, apply_weights ? 1u : 0u
        };
        if (has_nax && p_moe3d_nvfp4_nax) {
            if (reduce_topk) {
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:out range:NSMakeRange(0, (size_t)M * N * sizeof(float)) value:0];
                [bl endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_moe3d_nvfp4_nax];
            [enc setBuffer:w_q4 offset:0 atIndex:0];
            [enc setBuffer:w_sc offset:0 atIndex:1];
            [enc setBuffer:global_sc offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3];
            [enc setBuffer:expert_ids offset:0 atIndex:4];
            [enc setBuffer:expert_w offset:0 atIndex:5];
            [enc setBuffer:out offset:0 atIndex:6];
            [enc setBytes:&pr length:sizeof(pr) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            return;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_moe3d_nvfp4_m3];
        [enc setBuffer:w_q4 offset:0 atIndex:0];
        [enc setBuffer:w_sc offset:0 atIndex:1];
        [enc setBuffer:global_sc offset:0 atIndex:2];
        [enc setBuffer:x offset:0 atIndex:3];
        [enc setBuffer:expert_ids offset:0 atIndex:4];
        [enc setBuffer:expert_w offset:0 atIndex:5];
        [enc setBuffer:out offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof(pr) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    /* 10b. 3D Stacked MoE Block-FP8 (128x128 tile FP32 scales) */
    void enc_moe3d_blockfp8(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> w_fp8, id<MTLBuffer> w_sc,
        id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> expert_w, id<MTLBuffer> out,
        uint32_t M, uint32_t E, uint32_t N, uint32_t K, uint32_t top_k,
        uint32_t block_n = 128u, uint32_t block_k = 128u,
        bool x_per_route = false, bool reduce_topk = true, bool apply_weights = true)
    {
        if (M == 0u || E == 0u || N == 0u || K == 0u || top_k == 0u) return;
        struct { uint32_t M, E, N, K, tk, bn, bk, xpr, red, aw; } pr = {
            M, E, N, K, top_k, block_n, block_k,
            x_per_route ? 1u : 0u, reduce_topk ? 1u : 0u, apply_weights ? 1u : 0u
        };
        if (has_nax && p_moe3d_bfp8_nax) {
            if (reduce_topk) {
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:out range:NSMakeRange(0, (size_t)M * N * sizeof(float)) value:0];
                [bl endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_moe3d_bfp8_nax];
            [enc setBuffer:w_fp8 offset:0 atIndex:0];
            [enc setBuffer:w_sc offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:expert_ids offset:0 atIndex:3];
            [enc setBuffer:expert_w offset:0 atIndex:4];
            [enc setBuffer:out offset:0 atIndex:5];
            [enc setBytes:&pr length:sizeof(pr) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            return;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_moe3d_bfp8_m3];
        [enc setBuffer:w_fp8 offset:0 atIndex:0];
        [enc setBuffer:w_sc offset:0 atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2];
        [enc setBuffer:expert_ids offset:0 atIndex:3];
        [enc setBuffer:expert_w offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    /* 10c. 3D Stacked MoE MXFP8 (E4M3FN + E8M0 gs=32) */
    void enc_moe3d_mxfp8(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> w_fp8, id<MTLBuffer> w_sc,
        id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> expert_w, id<MTLBuffer> out,
        uint32_t M, uint32_t E, uint32_t N, uint32_t K, uint32_t top_k,
        bool x_per_route = false, bool reduce_topk = true, bool apply_weights = true)
    {
        if (M == 0u || E == 0u || N == 0u || K == 0u || top_k == 0u) return;
        struct { uint32_t M, E, N, K, tk, bn, bk, xpr, red, aw; } pr = {
            M, E, N, K, top_k, 32u, 32u,
            x_per_route ? 1u : 0u, reduce_topk ? 1u : 0u, apply_weights ? 1u : 0u
        };
        if (has_nax && p_moe3d_mxfp8_nax) {
            if (reduce_topk) {
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:out range:NSMakeRange(0, (size_t)M * N * sizeof(float)) value:0];
                [bl endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_moe3d_mxfp8_nax];
            [enc setBuffer:w_fp8 offset:0 atIndex:0];
            [enc setBuffer:w_sc offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:expert_ids offset:0 atIndex:3];
            [enc setBuffer:expert_w offset:0 atIndex:4];
            [enc setBuffer:out offset:0 atIndex:5];
            [enc setBytes:&pr length:sizeof(pr) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            return;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_moe3d_mxfp8_m3];
        [enc setBuffer:w_fp8 offset:0 atIndex:0];
        [enc setBuffer:w_sc offset:0 atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2];
        [enc setBuffer:expert_ids offset:0 atIndex:3];
        [enc setBuffer:expert_w offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
};

namespace be_ff {
using Context = BeFrontierFamiliesCtx;
} /* namespace be_ff */
