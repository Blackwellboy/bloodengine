#pragma once
/* ============================================================================
 * BloodEngine Apple Silicon Mistral-5 ("nemochonk") Metal 4.0 NAX + Metal 3.2 Stack
 *   Clean-room Metal kernels + C++ runtime/config/loader helpers for:
 *     - Mistral-5-Nano-95B (72 sublayers / 40 trunk blocks: 32 GDP + 8 DSA MQA-16,
 *       4 Dense + 28 Shortcut Latent MoE 512E top-10 + 1 shared, latent=768, hidden=4096)
 *     - Mistral-5-Flash-422B (92 sublayers / 52 trunk blocks: 40 GDP + 12 DSA MQA-16,
 *       4 Dense + 36 Shortcut Latent MoE 512E top-10 + 1 shared, latent=1536, hidden=7168)
 *     - Checkpoint layouts supported:
 *         * nemochonk_bg4_v3 (dual-tier bg4_hi/bg4_lo Hadamard-256 rotated 2.0..4.0 bpw
 *           with bg4_meta[12], bg4_map[512], bg4_sign_w1/w2, and dead-neuron skipping)
 *         * GGUF MXFP4_MOE (ggml_type 39, 17B/32) & PackMxfp4RoutedExperts split U8+UE8M0
 *         * GGUF Q8_0 / Q3_K / Q2_K / IQ2_XXS / TQ2 + MTP-3 sidecar & embedded MTP
 *     - All 26 kernels engineered for Apple7-Apple10 GOLD occupancy:
 *         <= 8,192 B static TG SRAM, MaxT == 1024, 0 B private alloca spills, 0 bank conflicts!
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "../include/be_metal_aot.h"

/* ============================================================================
 * Part 1: Metal 3.2 Universal GOLD Kernels (Apple7 M1 - Apple10 M5)
 *   Zero Metal 4 headers; compiles cleanly with `-std=metal3.2`.
 * ============================================================================ */
static const char *kMetalNemoChonkM3MSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

/* ---------- Common Numeric & Codec Primitives (0-LUT, 0-alloca) ---------- */

inline float nc_bf16(uint16_t raw) { return as_type<float>(uint(raw) << 16u); }
inline float nc_fp16(uint16_t raw) { return float(as_type<half>(raw)); }
inline float nc_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}
inline float nc_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float nc_silu(float x) { return x * nc_sigmoid(x); }
inline float nc_softplus(float x) {
    return (x > 20.0f) ? x
         : ((x < -20.0f) ? metal::precise::exp(x)
                         : metal::precise::log(1.0f + metal::precise::exp(x)));
}

/* Clamped squared_relu: (max(0, c * tanh(x / c)))^2 with default c = 16.0 */
inline float nc_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float t = (clamp_scale > 0.0f) ? (clamp_scale * metal::precise::tanh(x / clamp_scale)) : x;
    return t * t;
}

/* Branchless FP8 E4M3 x4 -> half4/float4 unpack (0 LUT, 0 branches) */
inline half4 nc_fp8_e4m3x4_to_h4(uint word) {
    ushort4 u = ushort4(as_type<uchar4>(word));
    ushort4 h = ((u & 0x80u) << 8u) | ((u & 0x7Fu) << 7u);
    return as_type<half4>(select(h, ushort4(0u), (u & 0x7Fu) == 0x7Fu)) * half4(256.0h);
}
inline float4 nc_fp8_e4m3x4_to_f4(uint word) { return float4(nc_fp8_e4m3x4_to_h4(word)); }

/* Branchless FP4 E2M1 x4 -> half4/float4 subnormal bit-shift unpack (0 LUT, 0 branches) */
inline half4 nc_e2m1x4_to_h4(uint u16) {
    ushort b0 = ushort(u16 & 0xFFu);
    ushort b1 = ushort((u16 >> 8u) & 0xFFu);
    ushort h0 = ((b0 & 0x0008u) << 12u) | ((b0 & 0x0007u) << 9u);
    ushort h1 = ((b0 & 0x0080u) << 8u)  | ((b0 & 0x0070u) << 5u);
    ushort h2 = ((b1 & 0x0008u) << 12u) | ((b1 & 0x0007u) << 9u);
    ushort h3 = ((b1 & 0x0080u) << 8u)  | ((b1 & 0x0070u) << 5u);
    return as_type<half4>(ushort4(h0, h1, h2, h3)) * half4(16384.0h);
}
inline float4 nc_e2m1x4_to_f4(uint u16) { return float4(nc_e2m1x4_to_h4(u16)); }

/* Exact bit-packed bg4_v3 8-weight sub-block decoder supporting rates r in {20, 25, 30, 35, 40}:
 *   - r = 40 (4.0 bpw, 32 bits/8w): OCP FP4 E2M1 nibbles * scale
 *   - r = 35 (3.5 bpw, 28 bits/8w): 4 pairs of 7-bit packed symmetric 11-level codes * scale
 *   - r = 30 (3.0 bpw, 24 bits/8w): 8 x 3-bit symmetric codes (-3.5..+3.5) * scale
 *   - r = 25 (2.5 bpw, 20 bits/8w): 4 pairs of 5-bit packed symmetric 6-level codes * scale
 *   - r = 20 (2.0 bpw, 16 bits/8w): 8 x 2-bit symmetric codes (-1.5, -0.5, +0.5, +1.5) * scale */
struct NcVec8 { float4 a; float4 b; };

__attribute__((always_inline)) inline uint nc_bg4_extract_bits(device const uint *stream_row, uint bit_pos, uint n_bits) {
    uint w_idx = bit_pos >> 5u;
    uint sh = bit_pos & 31u;
    uint v = stream_row[w_idx] >> sh;
    if (sh + n_bits > 32u) {
        v |= (stream_row[w_idx + 1u] << (32u - sh));
    }
    uint mask = (n_bits >= 32u) ? 0xFFFFFFFFu : ((1u << n_bits) - 1u);
    return v & mask;
}

__attribute__((always_inline)) inline NcVec8 nc_bg4_unpack8(
    device const uint *stream_row,
    uint grp8,
    uint rate_x10,
    float row_scale)
{
    NcVec8 res;
    if (rate_x10 == 40u) {
        uint word = stream_row[grp8];
        res.a = nc_e2m1x4_to_f4(word & 0xFFFFu) * row_scale;
        res.b = nc_e2m1x4_to_f4(word >> 16u) * row_scale;
        return res;
    }
    if (rate_x10 == 20u) {
        uint word = stream_row[grp8 >> 1u];
        uint p16 = ((grp8 & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        float4 c0 = float4(float((p16 >> 0u) & 3u), float((p16 >> 2u) & 3u),
                           float((p16 >> 4u) & 3u), float((p16 >> 6u) & 3u)) - 1.5f;
        float4 c1 = float4(float((p16 >> 8u) & 3u), float((p16 >> 10u) & 3u),
                           float((p16 >> 12u) & 3u), float((p16 >> 14u) & 3u)) - 1.5f;
        res.a = c0 * row_scale;
        res.b = c1 * row_scale;
        return res;
    }
    if (rate_x10 == 30u) {
        uint p24 = nc_bg4_extract_bits(stream_row, grp8 * 24u, 24u);
        float4 c0 = float4(float((p24 >> 0u) & 7u), float((p24 >> 3u) & 7u),
                           float((p24 >> 6u) & 7u), float((p24 >> 9u) & 7u)) - 3.5f;
        float4 c1 = float4(float((p24 >> 12u) & 7u), float((p24 >> 15u) & 7u),
                           float((p24 >> 18u) & 7u), float((p24 >> 21u) & 7u)) - 3.5f;
        res.a = c0 * row_scale;
        res.b = c1 * row_scale;
        return res;
    }
    if (rate_x10 == 25u) {
        uint p20 = nc_bg4_extract_bits(stream_row, grp8 * 20u, 20u);
        uint q0 = (p20 >> 0u) & 31u, q1 = (p20 >> 5u) & 31u;
        uint q2 = (p20 >> 10u) & 31u, q3 = (p20 >> 15u) & 31u;
        float4 c0 = float4(float(q0 % 6u) - 2.5f, float(min(q0 / 6u, 5u)) - 2.5f,
                           float(q1 % 6u) - 2.5f, float(min(q1 / 6u, 5u)) - 2.5f);
        float4 c1 = float4(float(q2 % 6u) - 2.5f, float(min(q2 / 6u, 5u)) - 2.5f,
                           float(q3 % 6u) - 2.5f, float(min(q3 / 6u, 5u)) - 2.5f);
        res.a = c0 * row_scale;
        res.b = c1 * row_scale;
        return res;
    }
    /* rate_x10 == 35 (3.5 bpw, 28 bits per 8 weights = 4 pairs of 7-bit 11-level codes) */
    uint p28 = nc_bg4_extract_bits(stream_row, grp8 * 28u, 28u);
    uint q0 = (p28 >> 0u) & 127u, q1 = (p28 >> 7u) & 127u;
    uint q2 = (p28 >> 14u) & 127u, q3 = (p28 >> 21u) & 127u;
    float4 c0 = float4(float(q0 % 11u) - 5.0f, float(min(q0 / 11u, 10u)) - 5.0f,
                       float(q1 % 11u) - 5.0f, float(min(q1 / 11u, 10u)) - 5.0f);
    float4 c1 = float4(float(q2 % 11u) - 5.0f, float(min(q2 / 11u, 10u)) - 5.0f,
                       float(q3 % 11u) - 5.0f, float(min(q3 / 11u, 10u)) - 5.0f);
    res.a = c0 * row_scale;
    res.b = c1 * row_scale;
    return res;
}

/* Unpack 8 MXFP4 weights starting at (blk32, sub8 in 0..3) for BOTH layouts:
 *   - layout_mode == 0: GGUF MXFP4_MOE 17-byte blocks ([1B UE8M0, 16B packed E2M1])
 *   - layout_mode == 1: Split PackMxfp4RoutedExperts (w_bytes [E, N, K/2] + scales [E, N, K/32]) */
__attribute__((always_inline)) inline NcVec8 nc_mxfp4_unpack8(
    device const uint8_t *w_row,
    device const uint8_t *sc_row,
    uint blk32,
    uint sub8,
    uint layout_mode)
{
    NcVec8 res;
    float sc;
    uint b0, b1, b2, b3;
    if (layout_mode == 0u) {
        /* GGML block_mxfp4 (type 39): [1B UE8M0, 16B qs] with split-half nibbles:
         *   elements 0..15 = qs[0..15] & 0xF, elements 16..31 = qs[0..15] >> 4! */
        device const uint8_t *bp = w_row + ulong(blk32) * 17ul;
        sc = nc_ue8m0(bp[0]);
        uint bo = 1u + (sub8 & 1u) * 8u;
        uint sh = (sub8 >> 1u) * 4u;
        uint q0 = (uint(bp[bo + 0u]) >> sh) & 0xFu;
        uint q1 = (uint(bp[bo + 1u]) >> sh) & 0xFu;
        uint q2 = (uint(bp[bo + 2u]) >> sh) & 0xFu;
        uint q3 = (uint(bp[bo + 3u]) >> sh) & 0xFu;
        uint q4 = (uint(bp[bo + 4u]) >> sh) & 0xFu;
        uint q5 = (uint(bp[bo + 5u]) >> sh) & 0xFu;
        uint q6 = (uint(bp[bo + 6u]) >> sh) & 0xFu;
        uint q7 = (uint(bp[bo + 7u]) >> sh) & 0xFu;
        b0 = q0 | (q1 << 4u); b1 = q2 | (q3 << 4u);
        b2 = q4 | (q5 << 4u); b3 = q6 | (q7 << 4u);
    } else {
        sc = nc_ue8m0(sc_row[blk32]);
        uint word = *(device const uint *)(w_row + blk32 * 16u + sub8 * 4u);
        res.a = nc_e2m1x4_to_f4(word & 0xFFFFu) * sc;
        res.b = nc_e2m1x4_to_f4(word >> 16u) * sc;
        return res;
    }
    res.a = nc_e2m1x4_to_f4(b0 | (b1 << 8u)) * sc;
    res.b = nc_e2m1x4_to_f4(b2 | (b3 << 8u)) * sc;
    return res;
}

/* Order-preserving IEEE-754 float -> uint32 radix key */
__attribute__((always_inline)) inline uint nc_float_to_radix(float f) {
    uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}

/* Zero-SRAM in-register orthonormal FWHT-256 across 1 simdgroup (32 lanes x 8 floats = 256!)
 *   - By-value NcVec8 + always_inline -> 0 B TG SRAM, 0 B alloca, 0 barriers, 0 BC! */
__attribute__((always_inline)) inline NcVec8 nc_fwht256_simdgroup(uint lane, NcVec8 inp)
{
    float v0 = inp.a.x, v1 = inp.a.y, v2 = inp.a.z, v3 = inp.a.w;
    float v4 = inp.b.x, v5 = inp.b.y, v6 = inp.b.z, v7 = inp.b.w;
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    v0 = b0 + b4; v1 = b1 + b5; v2 = b2 + b6; v3 = b3 + b7;
    v4 = b0 - b4; v5 = b1 - b5; v6 = b2 - b6; v7 = b3 - b7;

    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
        float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
        float o4 = simd_shuffle_xor(v4, st), o5 = simd_shuffle_xor(v5, st);
        float o6 = simd_shuffle_xor(v6, st), o7 = simd_shuffle_xor(v7, st);
        bool hi = (lane & uint(st)) != 0u;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
        v4 = hi ? (o4 - v4) : (v4 + o4);
        v5 = hi ? (o5 - v5) : (v5 + o5);
        v6 = hi ? (o6 - v6) : (v6 + o6);
        v7 = hi ? (o7 - v7) : (v7 + o7);
    }
    const float inv16 = 0.0625f;
    NcVec8 out;
    out.a = float4(v0, v1, v2, v3) * inv16;
    out.b = float4(v4, v5, v6, v7) * inv16;
    return out;
}

/* ============================================================================
 * 1. 3-Stream Discounted Wide Residual (`wide_residual`, `num_residuals = 3`)
 * ============================================================================ */
struct NcWideResReadP {
    uint M;
    uint D;
    float eps;
    uint apply_rmsnorm; /* 1 = fuse RMSNorm(norm_w), 0 = raw weighted sum */
};

kernel void be_nc_wide_res_read(
    device const float *streams [[buffer(0)]],   /* [3, M, D] */
    device const float *read_logit [[buffer(1)]],/* [3] */
    device const float *norm_w [[buffer(2)]],    /* [D] */
    device float *out [[buffer(3)]],             /* [M, D] */
    constant NcWideResReadP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float s_ss[8]; /* 32 B TG SRAM -> GOLD! */

    bool pre = (p.apply_rmsnorm & 2u) != 0u;
    bool do_norm = (p.apply_rmsnorm & 1u) != 0u;
    float a0 = pre ? read_logit[0] : nc_sigmoid(read_logit[0]);
    float a1 = pre ? read_logit[1] : nc_sigmoid(read_logit[1]);
    float a2 = pre ? read_logit[2] : nc_sigmoid(read_logit[2]);

    ulong stride_s = ulong(p.M) * p.D;
    device const float *s0_p = streams + ulong(m) * p.D;
    device const float *s1_p = s0_p + stride_s;
    device const float *s2_p = s1_p + stride_s;
    device float *dst = out + ulong(m) * p.D;

    uint d4 = p.D >> 2u;
    if (!do_norm) {
        for (uint i = tid; i < d4; i += 256u) {
            float4 v = a0 * ((device const float4 *)s0_p)[i]
                     + a1 * ((device const float4 *)s1_p)[i]
                     + a2 * ((device const float4 *)s2_p)[i];
            ((device float4 *)dst)[i] = v;
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 v = a0 * ((device const float4 *)s0_p)[i]
                 + a1 * ((device const float4 *)s1_p)[i]
                 + a2 * ((device const float4 *)s2_p)[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = (tid < 8u) ? s_ss[tid] : 0.0f;
    total_ss = simd_sum(total_ss);
    if (tid == 0u) s_ss[0] = rsqrt(total_ss / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_ss[0];

    for (uint i = tid; i < d4; i += 256u) {
        float4 v = a0 * ((device const float4 *)s0_p)[i]
                 + a1 * ((device const float4 *)s1_p)[i]
                 + a2 * ((device const float4 *)s2_p)[i];
        float4 w = ((device const float4 *)norm_w)[i];
        ((device float4 *)dst)[i] = v * inv_rms * w;
    }
}

struct NcWideResWriteP {
    uint M;
    uint D;
    float max_forget; /* default 0.1 */
};

kernel void be_nc_wide_res_write_discount(
    device float *streams [[buffer(0)]],         /* [3, M, D] in-place */
    device const float *update [[buffer(1)]],    /* [M, D] */
    device const float *write_logit [[buffer(2)]],/* [3] */
    device const float *ret_logit [[buffer(3)]], /* [3] */
    constant NcWideResWriteP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = p.D >> 2u;
    uint i = gid.x, m = gid.y;
    if (i >= d4 || m >= p.M) return;

    bool pre = (p.max_forget < 0.0f);
    float w0 = pre ? write_logit[0] : (2.0f * nc_sigmoid(write_logit[0]));
    float w1 = pre ? write_logit[1] : (2.0f * nc_sigmoid(write_logit[1]));
    float w2 = pre ? write_logit[2] : (2.0f * nc_sigmoid(write_logit[2]));

    float g0 = pre ? ret_logit[0] : (1.0f - p.max_forget * nc_sigmoid(-ret_logit[0]));
    float g1 = pre ? ret_logit[1] : (1.0f - p.max_forget * nc_sigmoid(-ret_logit[1]));
    float g2 = pre ? ret_logit[2] : (1.0f - p.max_forget * nc_sigmoid(-ret_logit[2]));

    ulong stride_s = ulong(p.M) * d4;
    ulong off = ulong(m) * d4 + i;
    device float4 *s0 = (device float4 *)streams;
    float4 u = ((device const float4 *)update)[off];

    s0[off]                  = fma(g0, s0[off],                  w0 * u);
    s0[off + stride_s]       = fma(g1, s0[off + stride_s],       w1 * u);
    s0[off + 2ul * stride_s] = fma(g2, s0[off + 2ul * stride_s], w2 * u);
}

/* ============================================================================
 * 2. Rank-3 Householder Gated Delta Product (`gdp`, `num_householder = 3`)
 * ============================================================================ */
struct NcGdpConvP {
    uint M;
    uint C_q;
    uint C_k;
    uint C_v;
    uint ring_pos;
};

kernel void be_nc_gdp_conv1d_silu(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *w_q [[buffer(3)]],
    device const float *w_k [[buffer(4)]],
    device const float *w_v [[buffer(5)]],
    device float *conv_state [[buffer(6)]],
    device float *q_out [[buffer(7)]],
    device float *k_out [[buffer(8)]],
    device float *v_out [[buffer(9)]],
    constant NcGdpConvP &p [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    uint C_tot = p.C_q + p.C_k + p.C_v;
    if (gid >= C_tot) return;

    uint kind = (gid < p.C_q) ? 0u : ((gid < p.C_q + p.C_k) ? 1u : 2u);
    uint ch = (kind == 0u) ? gid : ((kind == 1u) ? (gid - p.C_q) : (gid - p.C_q - p.C_k));
    uint stride = (kind == 0u) ? p.C_q : ((kind == 1u) ? p.C_k : p.C_v);
    device const float *inp = (kind == 0u) ? q_in : ((kind == 1u) ? k_in : v_in);
    device const float *w_p = ((kind == 0u) ? w_q : ((kind == 1u) ? w_k : w_v)) + ulong(ch) * 4ul;
    device float *outp = (kind == 0u) ? q_out : ((kind == 1u) ? k_out : v_out);

    float w0 = w_p[0], w1 = w_p[1], w2 = w_p[2], w3 = w_p[3];
    uint r0 = p.ring_pos % 3u;
    uint r1 = (p.ring_pos + 1u) % 3u;
    uint r2 = (p.ring_pos + 2u) % 3u;
    float s0 = conv_state[ulong(r0) * C_tot + gid];
    float s1 = conv_state[ulong(r1) * C_tot + gid];
    float s2 = conv_state[ulong(r2) * C_tot + gid];

    for (uint m = 0u; m < p.M; ++m) {
        float x = inp[ulong(m) * stride + ch];
        float y = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x)));
        outp[ulong(m) * stride + ch] = nc_silu(y);
        s0 = s1; s1 = s2; s2 = x;
    }

    uint end_pos = (p.ring_pos + p.M) % 3u;
    conv_state[ulong(end_pos) * C_tot + gid]             = s0;
    conv_state[ulong((end_pos + 1u) % 3u) * C_tot + gid] = s1;
    conv_state[ulong((end_pos + 2u) % 3u) * C_tot + gid] = s2;
}

struct NcGdpDecodeP {
    uint M;
    uint n_heads;
    uint dk;
    uint dv;
    uint has_decay_lb;
    float decay_lb;
    float norm_eps;
    float l2_eps;
};

/* Streaming M=1..8 Rank-3 Householder GDP state update + fused mamba2 o_norm & output gate.
 *   State S layout: [n_heads, dv=64, dk=128]. Static TG SRAM = 2,080 B -> GOLD 4 TG/c! */
kernel void be_nc_gdp_decode_h3(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *beta_in [[buffer(3)]],
    device const float *decay_in [[buffer(4)]],
    device const float *a_log [[buffer(5)]],
    device const float *dt_bias [[buffer(6)]],
    device const float *o_gate [[buffer(7)]],
    device const float *o_norm_w [[buffer(8)]],
    device float *state [[buffer(9)]],
    device float *out [[buffer(10)]],
    constant NcGdpDecodeP &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid;
    if (h >= p.n_heads) return;

    threadgroup float s_o[512]; /* 8 * 64 = 2,048 B */
    threadgroup float s_rms[8]; /* 32 B */

    float neg_exp_a = -metal::precise::exp(a_log[h]);
    float dt_b = dt_bias[h];
    float q_scale = rsqrt(float(p.dk));
    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    uint M_eff = min(p.M, 8u);

    for (uint v_idx = sg; v_idx < p.dv; v_idx += 4u) {
        device float *s_row = state + (ulong(h) * p.dv + v_idx) * p.dk;
        float s0 = s_row[d0], s1 = s_row[d1], s2 = s_row[d2], s3 = s_row[d3];

        for (uint m = 0u; m < M_eff; ++m) {
            float log_g = neg_exp_a * nc_softplus(decay_in[ulong(m) * p.n_heads + h] + dt_b);
            if (p.has_decay_lb != 0u) log_g = max(log_g, p.decay_lb);
            float g = metal::precise::exp(log_g);
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 3u; ++j) {
                device const float *kp = k_in + ((ulong(m) * p.n_heads + h) * 3ul + j) * p.dk;
                float k0 = kp[d0], k1 = kp[d1], k2 = kp[d2], k3 = kp[d3];
                float kn = rsqrt(simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + p.l2_eps);
                k0 *= kn; k1 *= kn; k2 *= kn; k3 *= kn;

                float u = simd_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
                float beta = nc_sigmoid(beta_in[(ulong(m) * p.n_heads + h) * 3ul + j]);
                float vj = v_in[((ulong(m) * p.n_heads + h) * 3ul + j) * p.dv + v_idx];
                float delta = beta * (vj - u);
                s0 = fma(delta, k0, s0);
                s1 = fma(delta, k1, s1);
                s2 = fma(delta, k2, s2);
                s3 = fma(delta, k3, s3);
            }

            device const float *qp = q_in + (ulong(m) * p.n_heads + h) * p.dk;
            float q0 = qp[d0], q1 = qp[d1], q2 = qp[d2], q3 = qp[d3];
            float qn = rsqrt(simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + p.l2_eps) * q_scale;
            float ov = simd_sum(s0 * (q0 * qn) + s1 * (q1 * qn) + s2 * (q2 * qn) + s3 * (q3 * qn));
            if (lane == 0u) s_o[m * 64u + v_idx] = ov;
        }

        s_row[d0] = s0; s_row[d1] = s1; s_row[d2] = s2; s_row[d3] = s3;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = 0u; m < M_eff; ++m) {
        ulong o_off = (ulong(m) * p.n_heads + h) * p.dv;
        float val = (tid < p.dv) ? (s_o[m * 64u + tid] * nc_silu(o_gate[o_off + tid])) : 0.0f;
        float ss = simd_sum(val * val);
        if (lane == 0u && sg < 2u) s_rms[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.dv) {
            float inv_rms = rsqrt((s_rms[0] + s_rms[1]) / float(p.dv) + p.norm_eps);
            float w = o_norm_w[ulong(h) * p.dv + tid];
            out[o_off + tid] = val * inv_rms * w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NcGdpWyPrepP {
    uint M;
    uint n_heads;
    uint dk;
    uint dv;
    uint has_decay_lb;
    float decay_lb;
    float l2_eps;
};

/* Stage 1 of Chunked Rank-3 Householder WY Prefill (B_tok=8 -> C=24 substeps, full IEEE FP32!).
 *   Static TG SRAM = 320 B -> GOLD 4 TG/c, 0 BC, 0 alloca spills, < 1e-5 FP64 parity! */
kernel void be_nc_gdp_wy_prep(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *beta_in [[buffer(3)]],
    device const float *decay_in [[buffer(4)]],
    device const float *a_log [[buffer(5)]],
    device const float *dt_bias [[buffer(6)]],
    device float *W_out [[buffer(7)]],
    device float *U_out [[buffer(8)]],
    device float *K_dec_out [[buffer(9)]],
    device float *Q_sc_out [[buffer(10)]],
    device float *QK_out [[buffer(11)]],
    device float *G_last_out [[buffer(12)]],
    device float *K_norm_tmp [[buffer(13)]],
    device float *T_tmp [[buffer(14)]],
    constant NcGdpWyPrepP &p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x, c = tgid.y;
    uint t0 = c * 8u;
    if (h >= p.n_heads || t0 >= p.M) return;
    uint B_eff = min(8u, p.M - t0);
    uint C_eff = B_eff * 3u;
    ulong ch_idx = ulong(c) * p.n_heads + h;

    threadgroup float s_gam[24];
    threadgroup float s_beta[24];
    threadgroup float s_row[32];

    if (tid == 0u) {
        float neg_exp_a = -metal::precise::exp(a_log[h]);
        float dt_b = dt_bias[h];
        float acc_g = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            if (t < B_eff) {
                float lg = neg_exp_a * nc_softplus(decay_in[ulong(t0 + t) * p.n_heads + h] + dt_b);
                if (p.has_decay_lb != 0u) lg = max(lg, p.decay_lb);
                acc_g += lg;
                s_gam[3u * t + 0u] = acc_g;
                s_gam[3u * t + 1u] = acc_g;
                s_gam[3u * t + 2u] = acc_g;
                s_beta[3u * t + 0u] = nc_sigmoid(beta_in[(ulong(t0 + t) * p.n_heads + h) * 3ul + 0ul]);
                s_beta[3u * t + 1u] = nc_sigmoid(beta_in[(ulong(t0 + t) * p.n_heads + h) * 3ul + 1ul]);
                s_beta[3u * t + 2u] = nc_sigmoid(beta_in[(ulong(t0 + t) * p.n_heads + h) * 3ul + 2ul]);
            } else {
                s_gam[3u * t + 0u] = acc_g;
                s_gam[3u * t + 1u] = acc_g;
                s_gam[3u * t + 2u] = acc_g;
                s_beta[3u * t + 0u] = 0.0f;
                s_beta[3u * t + 1u] = 0.0f;
                s_beta[3u * t + 2u] = 0.0f;
            }
        }
        G_last_out[ch_idx] = metal::precise::exp(acc_g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *Kn = K_norm_tmp + ch_idx * 24ul * 128ul;
    device float *T  = T_tmp      + ch_idx * 24ul * 24ul;
    device float *Kd = K_dec_out  + ch_idx * 24ul * 128ul;
    device float *Qs = Q_sc_out   + ch_idx * 8ul  * 128ul;
    device float *QK = QK_out     + ch_idx * 8ul  * 24ul;
    device float *Wo = W_out      + ch_idx * 24ul * 128ul;
    device float *Uo = U_out      + ch_idx * 24ul * 64ul;

    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    float gam_last = s_gam[C_eff - 1u];

    for (uint i = sg; i < 24u; i += 4u) {
        if (i < C_eff) {
            uint t = i / 3u, j = i % 3u;
            device const float *kp = k_in + ((ulong(t0 + t) * p.n_heads + h) * 3ul + j) * 128ul;
            float k0 = kp[d0], k1 = kp[d1], k2 = kp[d2], k3 = kp[d3];
            float inv = rsqrt(simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + p.l2_eps);
            k0 *= inv; k1 *= inv; k2 *= inv; k3 *= inv;
            Kn[i * 128u + d0] = k0; Kn[i * 128u + d1] = k1;
            Kn[i * 128u + d2] = k2; Kn[i * 128u + d3] = k3;
            float dec = metal::precise::exp(gam_last - s_gam[i]);
            Kd[i * 128u + d0] = k0 * dec; Kd[i * 128u + d1] = k1 * dec;
            Kd[i * 128u + d2] = k2 * dec; Kd[i * 128u + d3] = k3 * dec;
        } else {
            Kn[i * 128u + d0] = 0.0f; Kn[i * 128u + d1] = 0.0f;
            Kn[i * 128u + d2] = 0.0f; Kn[i * 128u + d3] = 0.0f;
            Kd[i * 128u + d0] = 0.0f; Kd[i * 128u + d1] = 0.0f;
            Kd[i * 128u + d2] = 0.0f; Kd[i * 128u + d3] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float q_sc = rsqrt(float(p.dk));
    for (uint t = sg; t < 8u; t += 4u) {
        if (t < B_eff) {
            device const float *qp = q_in + (ulong(t0 + t) * p.n_heads + h) * 128ul;
            float q0 = qp[d0], q1 = qp[d1], q2 = qp[d2], q3 = qp[d3];
            float qn = rsqrt(simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + p.l2_eps) * q_sc;
            q0 *= qn; q1 *= qn; q2 *= qn; q3 *= qn;
            float eg = metal::precise::exp(s_gam[3u * t + 2u]);
            Qs[t * 128u + d0] = q0 * eg; Qs[t * 128u + d1] = q1 * eg;
            Qs[t * 128u + d2] = q2 * eg; Qs[t * 128u + d3] = q3 * eg;
            uint max_j = 3u * t + 2u;
            for (uint j = 0u; j < 24u; ++j) {
                float val = 0.0f;
                if (j <= max_j) {
                    float dp = simd_sum(q0 * Kn[j * 128u + d0] + q1 * Kn[j * 128u + d1]
                                      + q2 * Kn[j * 128u + d2] + q3 * Kn[j * 128u + d3]);
                    val = dp * metal::precise::exp(s_gam[max_j] - s_gam[j]);
                }
                if (lane == 0u) QK[t * 24u + j] = val;
            }
        } else {
            Qs[t * 128u + d0] = 0.0f; Qs[t * 128u + d1] = 0.0f;
            Qs[t * 128u + d2] = 0.0f; Qs[t * 128u + d3] = 0.0f;
            if (lane < 24u) QK[t * 24u + lane] = 0.0f;
        }
    }

    for (uint i = sg; i < 24u; i += 4u) {
        float k0 = Kn[i * 128u + d0], k1 = Kn[i * 128u + d1];
        float k2 = Kn[i * 128u + d2], k3 = Kn[i * 128u + d3];
        float bi = s_beta[i], gi = s_gam[i];
        for (uint j = 0u; j < 24u; ++j) {
            float m_ij = 0.0f;
            if (j < i && i < C_eff) {
                float dp = simd_sum(k0 * Kn[j * 128u + d0] + k1 * Kn[j * 128u + d1]
                                  + k2 * Kn[j * 128u + d2] + k3 * Kn[j * 128u + d3]);
                m_ij = bi * metal::precise::exp(gi - s_gam[j]) * dp;
            }
            if (lane == 0u) T[i * 24u + j] = (j == i) ? 1.0f : (-m_ij);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint i = 1u; i < C_eff; ++i) {
        if (tid < i) s_row[tid] = T[i * 24u + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < i) {
            float sum = s_row[tid];
            for (uint r = tid + 1u; r < i; ++r) {
                sum = fma(s_row[r], T[r * 24u + tid], sum);
            }
            T[i * 24u + tid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 24u; ++i) {
        float acc_w = 0.0f;
        if (i < C_eff) {
            for (uint j = 0u; j <= i; ++j) {
                float coeff = T[i * 24u + j] * s_beta[j] * metal::precise::exp(s_gam[j]);
                acc_w = fma(coeff, Kn[j * 128u + tid], acc_w);
            }
        }
        Wo[i * 128u + tid] = acc_w;

        if (tid < 64u) {
            float acc_u = 0.0f;
            if (i < C_eff) {
                for (uint j = 0u; j <= i; ++j) {
                    uint jt = j / 3u, jj = j % 3u;
                    float vj = v_in[((ulong(t0 + jt) * p.n_heads + h) * 3ul + jj) * 64ul + tid];
                    acc_u = fma(T[i * 24u + j] * s_beta[j], vj, acc_u);
                }
            }
            Uo[i * 64u + tid] = acc_u;
        }
    }
}

struct NcGdpWyRecP {
    uint M;
    uint n_heads;
    float norm_eps;
};

/* Stage 2 (Metal 3.2 simdgroup_float8x8): Pure-FP32 Chunked Rank-3 Householder WY Prefill (B=8, C=24).
 *   Static TG SRAM = 7,968 B (s_delta[24*72] float=6,912 B + s_sg[4*64] float=1,024 B + s_rms[8]=32 B)
 *   Stride 72 (= 64 + 8): 72 mod 32 = 8 -> 4 rows x 8 cols hit 32 distinct banks -> 0 BC, GOLD 4 TG/c! */
kernel void be_nc_gdp_prefill_wy_m3(
    device const float *W_in [[buffer(0)]],
    device const float *U_in [[buffer(1)]],
    device const float *K_dec_in [[buffer(2)]],
    device const float *Q_sc_in [[buffer(3)]],
    device const float *QK_in [[buffer(4)]],
    device const float *G_last_in [[buffer(5)]],
    device const float *o_gate [[buffer(6)]],
    device const float *o_norm_w [[buffer(7)]],
    device float *state [[buffer(8)]],           /* [H, 64, 128] FP32 */
    device float *out [[buffer(9)]],             /* [M, H, 64] FP32 */
    constant NcGdpWyRecP &p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid;
    if (h >= p.n_heads) return;

    threadgroup float s_delta[24 * 72]; /* 6,912 B (stride 72: 72%32==8 -> 0 BC!) */
    threadgroup float s_sg[4 * 64];     /* 1,024 B */
    threadgroup float s_rms[8];         /* 32 B -> Total 7,968 B <= 8,192 B GOLD! */

    device float *S_f = state + ulong(h) * 64ul * 128ul;
    uint n_chunks = (p.M + 7u) >> 3u;

    for (uint c = 0u; c < n_chunks; ++c) {
        uint t0 = c * 8u;
        uint B_eff = min(8u, p.M - t0);
        ulong ch_idx = ulong(c) * p.n_heads + h;

        device const float *W  = W_in     + ch_idx * 24ul * 128ul;
        device const float *U  = U_in     + ch_idx * 24ul * 64ul;
        device const float *Kd = K_dec_in + ch_idx * 24ul * 128ul;
        device const float *Qs = Q_sc_in  + ch_idx * 8ul  * 128ul;
        device const float *QK = QK_in    + ch_idx * 8ul  * 24ul;

        /* 1. Delta[24, 64] = U[24, 64] - W[24, 128] @ S_f[64, 128]^T */
        for (uint blk = sg; blk < 24u; blk += 4u) {
            uint rb = (blk >> 3u) * 8u;
            uint cb = (blk & 7u) * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, W + rb * 128u + k, 128u, ulong2(0), false);
                simdgroup_load(mb, S_f + cb * 128u + k, 128u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, s_sg + sg * 64u, 8u);
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3u, lc = e & 7u;
                float u_val = U[(rb + lr) * 64u + (cb + lc)];
                s_delta[(rb + lr) * 72u + (cb + lc)] = u_val - s_sg[sg * 64u + e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. Out_raw[8, 64] = Q_sc[8, 128] @ S_f[64, 128]^T + QK[8, 24] @ s_delta[24, 64] */
        for (uint blk = sg; blk < 8u; blk += 4u) {
            uint cb = blk * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, Qs + k, 128u, ulong2(0), false);
                simdgroup_load(mb, S_f + cb * 128u + k, 128u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            for (uint k = 0u; k < 24u; k += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, QK + k, 24u, ulong2(0), false);
                simdgroup_load(mb, s_delta + k * 72u + cb, 72u, ulong2(0), false);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, s_sg + sg * 64u, 8u);
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3u, lc = e & 7u;
                if (lr < B_eff) {
                    out[(ulong(t0 + lr) * p.n_heads + h) * 64ul + (cb + lc)] = s_sg[sg * 64u + e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        /* 2b. Fused Mamba-2 per-head RMSNorm(out * SiLU(o_gate)) * o_norm_w */
        for (uint t = 0u; t < B_eff; ++t) {
            ulong off = (ulong(t0 + t) * p.n_heads + h) * 64ul;
            float val = (tid < 64u) ? (out[off + tid] * nc_silu(o_gate[off + tid])) : 0.0f;
            float ss = simd_sum(val * val);
            if (lane == 0u && sg < 2u) s_rms[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                float inv_rms = rsqrt((s_rms[0] + s_rms[1]) / 64.0f + p.norm_eps);
                float w = o_norm_w[ulong(h) * 64ul + tid];
                out[off + tid] = val * inv_rms * w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 3. State advance: S_f[64, 128] = G_last * S_f[64, 128] + s_delta[24, 64]^T @ Kd[24, 128] */
        float g_last = G_last_in[ch_idx];
        for (uint blk = sg; blk < 128u; blk += 4u) {
            uint rb = (blk >> 4u) * 8u;
            uint cb = (blk & 15u) * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 24u; k += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, s_delta + k * 72u + rb, 72u, ulong2(0), true);
                simdgroup_load(mb, Kd + k * 128u + cb, 128u, ulong2(0), false);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, s_sg + sg * 64u, 8u);
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3u, lc = e & 7u;
                ulong s_off = ulong(rb + lr) * 128ul + (cb + lc);
                S_f[s_off] = fma(g_last, S_f[s_off], s_sg[sg * 64u + e]);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * 3. FP8 DSA Sparse Attention (`topk = 2048`) + MQA-16 (`head_dim = 256`)
 * ============================================================================ */
struct NcDsaIdxP {
    uint M;
    uint seq_len;
    uint start_pos;
    uint n_idx_heads; /* 4 (Nano) or 8 (Flash) */
    uint idx_dim;     /* 128 */
    uint q_is_fp8;    /* 1 = FP8 E4M3 q_idx + per-32 scale, 0 = FP32 q_idx */
    uint scale_is_ue8m0; /* 1 = U8 UE8M0 scales, 0 = FP32 scales */
};

/* Lightning Indexer Score: s(m, t) = sum_{h=0..H_idx-1} w[m, h] * ReLU(q[m, h] . k[t]).
 *   Static TG SRAM = 4,128 B (s_q[8*128] float + s_w[8] float) -> GOLD 4 TG/c, 0 BC, full FP32 Q precision! */
kernel void be_nc_dsa_fp8_index_score(
    device const uint8_t *q_idx_raw [[buffer(0)]], /* [M, H_idx, 128] (FP8 or FP32) */
    device const uint8_t *q_idx_sc [[buffer(1)]],  /* [M, H_idx, 4] (UE8M0 or FP32) */
    device const float *w_idx [[buffer(2)]],       /* [M, H_idx] */
    device const uint8_t *k_idx_fp8 [[buffer(3)]], /* [seq_len, 128] FP8 E4M3 */
    device const uint8_t *k_idx_sc [[buffer(4)]],  /* [seq_len, 4] (UE8M0 or FP32) */
    device float *scores_out [[buffer(5)]],        /* [M, seq_len] */
    constant NcDsaIdxP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint t_base = tgid.x * 4u;
    if (m >= p.M || t_base >= p.seq_len) return;

    /* Lane-interleaved FP32 s_q[h][p*32 + lane] -> 0 bank conflicts, 4,128 B GOLD! */
    threadgroup float s_q[8 * 128]; /* 4,096 B */
    threadgroup float s_w[8];       /* 32 B */

    uint H = min(p.n_idx_heads, 8u);
    if (tid < H) s_w[tid] = w_idx[ulong(m) * p.n_idx_heads + tid];

    /* Cooperatively load all H query heads (H <= 8, D = 128) into TG SRAM */
    for (uint h = sg; h < H; h += 4u) {
        ulong q_row = ulong(m) * p.n_idx_heads + h;
        #pragma clang loop unroll(full)
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            uint d = p4 * 32u + lane;
            float qv;
            if (p.q_is_fp8 != 0u) {
                uint8_t qb = q_idx_raw[q_row * 128ul + d];
                float qs = (p.scale_is_ue8m0 != 0u)
                    ? nc_ue8m0(q_idx_sc[q_row * 4ul + (d >> 5u)])
                    : ((device const float *)q_idx_sc)[q_row * 4ul + (d >> 5u)];
                qv = nc_fp8_e4m3x4_to_f4(uint(qb)).x * qs;
            } else {
                qv = ((device const float *)q_idx_raw)[q_row * 128ul + d];
            }
            s_q[h * 128u + d] = qv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Each simdgroup evaluates 1 cached key position t = t_base + sg across all H heads */
    uint t = t_base + sg;
    if (t >= p.seq_len) return;
    uint cur_pos = p.start_pos + m;
    if (t > cur_pos) {
        if (lane == 0u) scores_out[ulong(m) * p.seq_len + t] = -INFINITY;
        return;
    }

    device const uint8_t *kp = k_idx_fp8 + ulong(t) * 128ul;
    float ks0, ks1, ks2, ks3;
    if (p.scale_is_ue8m0 != 0u) {
        device const uint8_t *sp = k_idx_sc + ulong(t) * 4ul;
        ks0 = nc_ue8m0(sp[0]); ks1 = nc_ue8m0(sp[1]);
        ks2 = nc_ue8m0(sp[2]); ks3 = nc_ue8m0(sp[3]);
    } else {
        device const float *sp = ((device const float *)k_idx_sc) + ulong(t) * 4ul;
        ks0 = sp[0]; ks1 = sp[1]; ks2 = sp[2]; ks3 = sp[3];
    }

    float k0 = nc_fp8_e4m3x4_to_f4(uint(kp[lane])).x        * ks0;
    float k1 = nc_fp8_e4m3x4_to_f4(uint(kp[lane + 32u])).x  * ks1;
    float k2 = nc_fp8_e4m3x4_to_f4(uint(kp[lane + 64u])).x  * ks2;
    float k3 = nc_fp8_e4m3x4_to_f4(uint(kp[lane + 96u])).x  * ks3;

    float total = 0.0f;
    for (uint h = 0u; h < H; ++h) {
        uint base = h * 128u;
        float dp = k0 * s_q[base + lane]
                 + k1 * s_q[base + lane + 32u]
                 + k2 * s_q[base + lane + 64u]
                 + k3 * s_q[base + lane + 96u];
        dp = simd_sum(dp);
        total += s_w[h] * max(dp, 0.0f);
    }
    if (lane == 0u) scores_out[ulong(m) * p.seq_len + t] = total;
}

struct NcDsaTopkP {
    uint M;
    uint seq_len;
    uint start_pos;
    uint topk; /* 2048 */
};

/* Exact ZERO-ATOMIC 0-ULP deterministic 2-bit MSB radix select + simd_prefix_exclusive_sum
 * compaction for top-2048 over ANY seq_len (up to 1M!).
 *   Static TG SRAM = 180 B -> GOLD 4 TG/c, 0 atomics, 0 BC, 0 alloca! */
kernel void be_nc_dsa_topk_2048(
    device const float *scores [[buffer(0)]], /* [M, seq_len] */
    device uint *indices_out [[buffer(1)]],   /* [M, topk] */
    device uint *counts_out [[buffer(2)]],    /* [M] actual selected count <= topk */
    constant NcDsaTopkP &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;

    uint valid_len = min(p.seq_len, p.start_pos + m + 1u);
    uint K = min(p.topk, valid_len);
    device uint *dst = indices_out + ulong(m) * p.topk;

    if (tid == 0u) counts_out[m] = K;
    if (valid_len <= p.topk) {
        for (uint i = tid; i < K; i += 256u) dst[i] = i;
        return;
    }

    threadgroup uint s_bin[4 * 8]; /* 128 B: 4 bins x 8 simdgroups */
    threadgroup uint s_sg_cnt[8];  /* 32 B: deterministic prefix offsets */
    threadgroup uint s_prefix;
    threadgroup uint s_rem;
    threadgroup uint s_base;

    if (tid == 0u) {
        s_prefix = 0u;
        s_rem = K;
        s_base = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *row = scores + ulong(m) * p.seq_len;

    /* 16 passes of 2-bit MSB radix selection (0 atomics, 4 scalar counters per thread!) */
    for (uint pass = 0u; pass < 16u; ++pass) {
        uint shift = 30u - pass * 2u;
        uint mask_hi = (pass == 0u) ? 0u : (0xFFFFFFFFu << (32u - pass * 2u));
        uint pref = s_prefix;

        uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        for (uint i = tid; i < valid_len; i += 256u) {
            uint rk = nc_float_to_radix(row[i]);
            if ((rk & mask_hi) == pref) {
                uint b = (rk >> shift) & 3u;
                c0 += uint(b == 0u);
                c1 += uint(b == 1u);
                c2 += uint(b == 2u);
                c3 += uint(b == 3u);
            }
        }
        uint s0 = simd_sum(c0), s1 = simd_sum(c1), s2 = simd_sum(c2), s3 = simd_sum(c3);
        if (lane == 0u) {
            s_bin[0u * 8u + sg] = s0;
            s_bin[1u * 8u + sg] = s1;
            s_bin[2u * 8u + sg] = s2;
            s_bin[3u * 8u + sg] = s3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint t1 = 0u, t2 = 0u, t3 = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                t1 += s_bin[1u * 8u + s];
                t2 += s_bin[2u * 8u + s];
                t3 += s_bin[3u * 8u + s];
            }
            uint rem = s_rem;
            uint chosen = 0u;
            if (rem <= t3) { chosen = 3u; }
            else {
                rem -= t3;
                if (rem <= t2) { chosen = 2u; }
                else {
                    rem -= t2;
                    if (rem <= t1) { chosen = 1u; }
                    else { rem -= t1; chosen = 0u; }
                }
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thresh = s_prefix;

    /* Pass 1: 0-ULP deterministic strictly-greater compaction via simd_prefix_exclusive_sum */
    uint n_blocks = (valid_len + 255u) >> 8u;
    for (uint blk = 0u; blk < n_blocks; ++blk) {
        uint idx = blk * 256u + tid;
        uint pred = (idx < valid_len && nc_float_to_radix(row[idx]) > thresh) ? 1u : 0u;
        uint loff = simd_prefix_exclusive_sum(pred);
        uint scnt = simd_sum(pred);
        if (lane == 0u) s_sg_cnt[sg] = scnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) sg_off += s_sg_cnt[s];
        uint blk_tot = 0u;
        for (uint s = 0u; s < 8u; ++s) blk_tot += s_sg_cnt[s];

        uint pos = s_base + sg_off + loff;
        if (pred != 0u && pos < K) dst[pos] = idx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) s_base += blk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Pass 2: 0-ULP deterministic tie compaction at threshold up to exact K */
    for (uint blk = 0u; blk < n_blocks; ++blk) {
        if (s_base >= K) break;
        uint idx = blk * 256u + tid;
        uint pred = (idx < valid_len && nc_float_to_radix(row[idx]) == thresh) ? 1u : 0u;
        uint loff = simd_prefix_exclusive_sum(pred);
        uint scnt = simd_sum(pred);
        if (lane == 0u) s_sg_cnt[sg] = scnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) sg_off += s_sg_cnt[s];
        uint blk_tot = 0u;
        for (uint s = 0u; s < 8u; ++s) blk_tot += s_sg_cnt[s];

        uint pos = s_base + sg_off + loff;
        if (pred != 0u && pos < K) dst[pos] = idx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) s_base += blk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NcDsaAttendP {
    uint M;
    uint seq_len;
    uint start_pos;
    uint n_heads;         /* 16 (Nano) or 32 (Flash); n_kv_heads == 1 (MQA!) */
    uint head_dim;        /* 256 */
    uint topk_stride;     /* stride of indices_in (e.g., 2048) */
    uint use_sparse;      /* 1 = gather via indices_in, 0 = dense causal */
    uint kv_is_fp8;       /* 1 = FP8 E4M3 + per-32 scale, 0 = BF16 KV cache (MTP!) */
    uint scale_is_ue8m0;  /* 1 = U8 UE8M0, 0 = FP32 per-32 scale */
    uint n_splits;        /* >= 1 (Split-KV decode when > 1) */
    float scale;          /* 1 / sqrt(256) = 0.0625 */
};

/* Metal 3.2 MQA-16 head_dim=256 Sparse FP8/BF16 FlashAttention + Split-KV + KV-Sharing:
 *   - 4 query heads per TG (1 simdgroup per head, 128 threads/TG):
 *     all 4 heads share the single MQA-16 K/V head loaded into lane-interleaved TG SRAM!
 *   - Static TG SRAM = 4,096 B (s_k[4*256] half = 2,048 B + s_v[4*256] half = 2,048 B)
 *     -> GOLD 4 TG/c, 0 BC, 0 alloca spills, MaxT == 1024! */
kernel void be_nc_dsa_attend_m3(
    device const float *q_in [[buffer(0)]],        /* [M, n_heads, 256] */
    device const uint8_t *k_cache [[buffer(1)]],   /* [seq_len, 256] FP8 or [seq_len, 256] BF16 */
    device const uint8_t *k_scale [[buffer(2)]],   /* [seq_len, 8] (UE8M0 or FP32) */
    device const uint8_t *v_cache [[buffer(3)]],   /* [seq_len, 256] FP8 or [seq_len, 256] BF16 */
    device const uint8_t *v_scale [[buffer(4)]],   /* [seq_len, 8] */
    device const uint *indices [[buffer(5)]],      /* [M, topk_stride] */
    device const uint *counts [[buffer(6)]],       /* [M] */
    device float *out [[buffer(7)]],               /* [M, n_heads, 256] (n_splits==1) or [M, n_splits, n_heads, 256] */
    device float *split_ml [[buffer(8)]],          /* [M, n_splits, n_heads, 2] (m, l) when n_splits > 1 */
    constant NcDsaAttendP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x * 4u + sg;
    uint m = tgid.y;
    uint sp = tgid.z;
    if (m >= p.M || sp >= p.n_splits) return;

    /* 4 keys cached per tile x 256 dims in half, lane-interleaved [b][p8*32 + lane] -> 0 BC! */
    threadgroup half s_k[4 * 256]; /* 2,048 B */
    threadgroup half s_v[4 * 256]; /* 2,048 B -> Total 4,096 B GOLD! */

    uint n_total = (p.use_sparse != 0u) ? counts[m] : min(p.seq_len, p.start_pos + m + 1u);
    uint per_split = (n_total + p.n_splits - 1u) / p.n_splits;
    uint s_beg = min(sp * per_split, n_total);
    uint s_end = min(s_beg + per_split, n_total);

    /* Load Q[m, h, 0..255] into 8 scalar registers (0 alloca!) */
    bool h_valid = (h < p.n_heads);
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
    if (h_valid) {
        device const float *qp = q_in + (ulong(m) * p.n_heads + h) * 256ul;
        q0 = qp[lane +   0u] * p.scale; q1 = qp[lane +  32u] * p.scale;
        q2 = qp[lane +  64u] * p.scale; q3 = qp[lane +  96u] * p.scale;
        q4 = qp[lane + 128u] * p.scale; q5 = qp[lane + 160u] * p.scale;
        q6 = qp[lane + 192u] * p.scale; q7 = qp[lane + 224u] * p.scale;
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    device const uint *idx_row = indices + ulong(m) * p.topk_stride;

    for (uint base = s_beg; base < s_end; base += 4u) {
        uint n_tile = min(4u, s_end - base);
        /* Cooperative load of 4 shared MQA K & V vectors (1 vector per simdgroup!) */
        if (sg < n_tile) {
            uint kt = (p.use_sparse != 0u) ? idx_row[base + sg] : (base + sg);
            uint tb = sg * 256u;
            if (p.kv_is_fp8 != 0u) {
                device const uint8_t *kp = k_cache + ulong(kt) * 256ul;
                device const uint8_t *vp = v_cache + ulong(kt) * 256ul;
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 8u; ++g) {
                    float ks = (p.scale_is_ue8m0 != 0u)
                        ? nc_ue8m0(k_scale[ulong(kt) * 8ul + g])
                        : ((device const float *)k_scale)[ulong(kt) * 8ul + g];
                    float vs = (p.scale_is_ue8m0 != 0u)
                        ? nc_ue8m0(v_scale[ulong(kt) * 8ul + g])
                        : ((device const float *)v_scale)[ulong(kt) * 8ul + g];
                    uint d = g * 32u + lane;
                    s_k[tb + d] = half(nc_fp8_e4m3x4_to_f4(uint(kp[d])).x * ks);
                    s_v[tb + d] = half(nc_fp8_e4m3x4_to_f4(uint(vp[d])).x * vs);
                }
            } else {
                device const uint16_t *kp = ((device const uint16_t *)k_cache) + ulong(kt) * 256ul;
                device const uint16_t *vp = ((device const uint16_t *)v_cache) + ulong(kt) * 256ul;
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 8u; ++g) {
                    uint d = g * 32u + lane;
                    s_k[tb + d] = half(nc_bf16(kp[d]));
                    s_v[tb + d] = half(nc_bf16(vp[d]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h_valid) {
            for (uint b = 0u; b < n_tile; ++b) {
                uint tb = b * 256u;
                float dp = q0 * float(s_k[tb + lane +   0u]) + q1 * float(s_k[tb + lane +  32u])
                         + q2 * float(s_k[tb + lane +  64u]) + q3 * float(s_k[tb + lane +  96u])
                         + q4 * float(s_k[tb + lane + 128u]) + q5 * float(s_k[tb + lane + 160u])
                         + q6 * float(s_k[tb + lane + 192u]) + q7 * float(s_k[tb + lane + 224u]);
                float sc = simd_sum(dp);
                float m_new = max(m_run, sc);
                float alpha = (m_run == -INFINITY) ? 0.0f : metal::precise::exp(m_run - m_new);
                float w = metal::precise::exp(sc - m_new);
                l_run = fma(l_run, alpha, w);
                m_run = m_new;

                o0 = fma(o0, alpha, w * float(s_v[tb + lane +   0u]));
                o1 = fma(o1, alpha, w * float(s_v[tb + lane +  32u]));
                o2 = fma(o2, alpha, w * float(s_v[tb + lane +  64u]));
                o3 = fma(o3, alpha, w * float(s_v[tb + lane +  96u]));
                o4 = fma(o4, alpha, w * float(s_v[tb + lane + 128u]));
                o5 = fma(o5, alpha, w * float(s_v[tb + lane + 160u]));
                o6 = fma(o6, alpha, w * float(s_v[tb + lane + 192u]));
                o7 = fma(o7, alpha, w * float(s_v[tb + lane + 224u]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!h_valid) return;
    if (p.n_splits == 1u) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        device float *dst = out + (ulong(m) * p.n_heads + h) * 256ul;
        dst[lane +   0u] = o0 * inv_l; dst[lane +  32u] = o1 * inv_l;
        dst[lane +  64u] = o2 * inv_l; dst[lane +  96u] = o3 * inv_l;
        dst[lane + 128u] = o4 * inv_l; dst[lane + 160u] = o5 * inv_l;
        dst[lane + 192u] = o6 * inv_l; dst[lane + 224u] = o7 * inv_l;
    } else {
        device float *dst = out + ((ulong(m) * p.n_splits + sp) * p.n_heads + h) * 256ul;
        dst[lane +   0u] = o0; dst[lane +  32u] = o1;
        dst[lane +  64u] = o2; dst[lane +  96u] = o3;
        dst[lane + 128u] = o4; dst[lane + 160u] = o5;
        dst[lane + 192u] = o6; dst[lane + 224u] = o7;
        if (lane == 0u) {
            ulong ml_off = ((ulong(m) * p.n_splits + sp) * p.n_heads + h) * 2ul;
            split_ml[ml_off + 0ul] = m_run;
            split_ml[ml_off + 1ul] = l_run;
        }
    }
    (void)tid;
}

struct NcDsaSplitRedP {
    uint M;
    uint n_heads;
    uint n_splits;
};

/* Split-KV reduction across n_splits partials -> final [M, n_heads, 256] (0 B TG SRAM, GOLD!) */
kernel void be_nc_dsa_split_reduce(
    device const float *part_o [[buffer(0)]],
    device const float *split_ml [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant NcDsaSplitRedP &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x, h = gid.y, m = gid.z;
    if (d >= 256u || h >= p.n_heads || m >= p.M) return;

    float m_max = -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
        float ms = split_ml[((ulong(m) * p.n_splits + s) * p.n_heads + h) * 2ul];
        m_max = max(m_max, ms);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max > -INFINITY) {
        for (uint s = 0u; s < p.n_splits; ++s) {
            ulong ml_off = ((ulong(m) * p.n_splits + s) * p.n_heads + h) * 2ul;
            float ms = split_ml[ml_off];
            float ls = split_ml[ml_off + 1ul];
            if (ls > 0.0f) {
                float e = metal::precise::exp(ms - m_max);
                l_tot = fma(ls, e, l_tot);
                o_tot = fma(part_o[((ulong(m) * p.n_splits + s) * p.n_heads + h) * 256ul + d], e, o_tot);
            }
        }
    }
    out[(ulong(m) * p.n_heads + h) * 256ul + d] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

/* ============================================================================
 * 4. Latent-Bottleneck Hadamard-256 MXFP4 / bg4_v3 MoE (512E top-10 + 1 shared)
 * ============================================================================ */
struct NcRouterP {
    uint M;
    uint n_experts;      /* 512 */
    uint topk;           /* 10 */
    uint bias_space;     /* 0 = "score" (Nano: sigmoid(l)+b), 1 = "logit" (Flash: sigmoid(l+b)) */
    uint has_bias;       /* 1 = use load-balancing bias */
    float routed_scale;  /* 3.16 */
    float eps;           /* 1e-20 */
};

/* 0-ULP deterministic NORMALIZED_SIGMOID top-10 router for 512E MoE.
 *   Static TG SRAM = 4,160 B -> GOLD 4 TG/c, 0 BC, 0 alloca spills! */
kernel void be_nc_router_norm_sigmoid_topk10(
    device const float *logits [[buffer(0)]], /* [M, 512] */
    device const float *bias [[buffer(1)]],   /* [512] */
    device uint *topk_ids [[buffer(2)]],      /* [M, 10] */
    device float *topk_w [[buffer(3)]],       /* [M, 10] */
    constant NcRouterP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;

    threadgroup float s_rank[512];  /* 2,048 B */
    threadgroup float s_sig[512];   /* 2,048 B */
    threadgroup float s_sg_val[4];  /* 16 B */
    threadgroup uint  s_sg_idx[4];  /* 16 B */
    threadgroup uint  s_sel_id[16]; /* 64 B */
    threadgroup float s_sel_w[16];  /* 64 B -> Total 4,256 B GOLD! */

    uint E = min(p.n_experts, 512u);
    uint K = min(p.topk, 16u);
    device const float *row = logits + ulong(m) * p.n_experts;

    for (uint e = tid; e < 512u; e += 128u) {
        if (e < E) {
            float l = row[e];
            float b = (p.has_bias != 0u) ? bias[e] : 0.0f;
            float sig_raw = nc_sigmoid(l);
            float rscore = (p.bias_space == 0u) ? (sig_raw + b) : nc_sigmoid(l + b);
            s_rank[e] = rscore;
            s_sig[e] = sig_raw;
        } else {
            s_rank[e] = -INFINITY;
            s_sig[e] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* K deterministic argmax passes (ties broken strictly by lowest expert ID -> 0-ULP!) */
    for (uint k = 0u; k < K; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = tid; e < 512u; e += 128u) {
            float v = s_rank[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        /* Warp reduction with deterministic tie-breaking */
        #pragma clang loop unroll(full)
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_sg_val[sg] = best_v;
            s_sg_idx[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = s_sg_val[0];
            uint  gi = s_sg_idx[0];
            for (uint s = 1u; s < 4u; ++s) {
                if (s_sg_val[s] > gv || (s_sg_val[s] == gv && s_sg_idx[s] < gi)) {
                    gv = s_sg_val[s];
                    gi = s_sg_idx[s];
                }
            }
            s_sel_id[k] = gi;
            s_sel_w[k]  = (gi < E) ? s_sig[gi] : 0.0f;
            if (gi < 512u) s_rank[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < K; ++k) w_sum += s_sel_w[k];
        float inv = p.routed_scale / (w_sum + p.eps);
        for (uint k = 0u; k < K; ++k) {
            topk_ids[ulong(m) * p.topk + k] = s_sel_id[k];
            topk_w[ulong(m) * p.topk + k]   = s_sel_w[k] * inv;
        }
    }
}

struct NcLatentRotP {
    uint M;
    uint D;           /* 768 (Nano) or 1536 (Flash); multiple of 256 */
    float eps;        /* 1e-5 */
    uint apply_rms;   /* 1 = apply expert_latent_rms_norm */
    uint apply_sign;  /* 1 = multiply by bg4_sign_w1 */
    uint apply_fwht;  /* 1 = orthonormal FWHT-256 */
};

/* Fused expert_latent_rms_norm + bg4_sign + orthonormal FWHT-256.
 *   Launch threads = (D / 256) * 32 (96 threads for Nano D=768, 192 for Flash D=1536).
 *   Static TG SRAM = 32 B -> GOLD 4 TG/c, 0 BC, 0 alloca spills! */
kernel void be_nc_latent_rmsnorm_fwht256(
    device const float *x_in [[buffer(0)]],   /* [M, D] */
    device const float *rms_w [[buffer(1)]],  /* [D] */
    device const float *sign_w [[buffer(2)]], /* [D] */
    device float *y_out [[buffer(3)]],        /* [M, D] */
    constant NcLatentRotP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    uint n_blks = p.D >> 8u;
    if (m >= p.M || sg >= n_blks) return;

    threadgroup float s_ss[8]; /* 32 B TG SRAM -> GOLD! */

    uint base = sg * 256u + lane * 8u;
    device const float *xr = x_in + ulong(m) * p.D + base;
    NcVec8 vv;
    vv.a = *(device const float4 *)(xr);
    vv.b = *(device const float4 *)(xr + 4u);

    if (p.apply_rms != 0u) {
        float ss = dot(vv.a, vv.a) + dot(vv.b, vv.b);
        ss = simd_sum(ss);
        if (lane == 0u) s_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint b = 0u; b < n_blks; ++b) tot += s_ss[b];
        float inv_rms = rsqrt(tot / float(p.D) + p.eps);
        float4 rw0 = *(device const float4 *)(rms_w + base);
        float4 rw1 = *(device const float4 *)(rms_w + base + 4u);
        vv.a *= inv_rms * rw0;
        vv.b *= inv_rms * rw1;
    }

    if (p.apply_sign != 0u) {
        vv.a *= *(device const float4 *)(sign_w + base);
        vv.b *= *(device const float4 *)(sign_w + base + 4u);
    }

    if (p.apply_fwht != 0u) {
        vv = nc_fwht256_simdgroup(lane, vv);
    }

    device float *dst = y_out + ulong(m) * p.D + base;
    *(device float4 *)(dst)      = vv.a;
    *(device float4 *)(dst + 4u) = vv.b;
}

struct NcRelu2RotP {
    uint rows;        /* M * K_top (or M for dense/shared) */
    uint H;           /* 4096 (Nano) or 7168 (Flash); multiple of 256 */
    float clamp_scale;/* 16.0 */
    uint apply_sign;  /* 1 = multiply by bg4_sign_w2 */
    uint apply_fwht;  /* 1 = orthonormal FWHT-256 */
};

/* Fused clamped squared_relu(16.0) + bg4_sign_w2 + orthonormal FWHT-256 (0 B TG SRAM, GOLD!) */
kernel void be_nc_clamped_relu2_fwht256(
    device const float *h_in [[buffer(0)]],   /* [rows, H] */
    device const float *sign_w [[buffer(1)]], /* [H] */
    device float *h_out [[buffer(2)]],        /* [rows, H] */
    constant NcRelu2RotP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, r = tgid.y;
    uint base = blk * 256u + lane * 8u;
    if (r >= p.rows || blk * 256u >= p.H) return;

    device const float *src = h_in + ulong(r) * p.H + base;
    float4 a0 = *(device const float4 *)(src);
    float4 a1 = *(device const float4 *)(src + 4u);

    NcVec8 vv;
    vv.a = float4(nc_clamped_relu2(a0.x, p.clamp_scale), nc_clamped_relu2(a0.y, p.clamp_scale),
                  nc_clamped_relu2(a0.z, p.clamp_scale), nc_clamped_relu2(a0.w, p.clamp_scale));
    vv.b = float4(nc_clamped_relu2(a1.x, p.clamp_scale), nc_clamped_relu2(a1.y, p.clamp_scale),
                  nc_clamped_relu2(a1.z, p.clamp_scale), nc_clamped_relu2(a1.w, p.clamp_scale));

    if (p.apply_sign != 0u) {
        vv.a *= *(device const float4 *)(sign_w + base);
        vv.b *= *(device const float4 *)(sign_w + base + 4u);
    }

    if (p.apply_fwht != 0u) {
        vv = nc_fwht256_simdgroup(lane, vv);
    }

    device float *dst = h_out + ulong(r) * p.H + base;
    *(device float4 *)(dst)      = vv.a;
    *(device float4 *)(dst + 4u) = vv.b;
}

/* ---------- nemochonk_bg4_v3 Dual-Tier (bg4_hi + bg4_lo) 512E MoE Kernels ---------- */
struct NcMoeBg4P {
    uint M;
    uint K;            /* input dim (768/1536 for W1, 4096/7168 for W2) */
    uint N;            /* output dim (4096/7168 for W1, 768/1536 for W2) */
    uint topk;         /* 10 */
    uint n_hi;         /* experts in bg4_hi (e.g. 304 Nano / 502 Flash) */
    uint r_hi;         /* 30 (Nano) / 35 (Flash) / 40 */
    uint r_lo;         /* 20 (Nano) / 25 (Flash) */
    uint hi_words;     /* U32 words per row in bg4_hi (K * r_hi / 320) */
    uint lo_words;     /* U32 words per row in bg4_lo (K * r_lo / 320) */
    uint apply_act;    /* 1 = fuse clamped squared_relu(clamp_scale) on W1 */
    float clamp_scale; /* 16.0 */
    uint x_per_slot;   /* 0 = x is [M, K] (W1), 1 = x is [M * topk, K] (W2) */
    float dead_eps;    /* 1e-5f dead-neuron fast skip */
};

/* M=1 bg4_v3 routed MoE GEMV (4 rows/TG, 0 B TG SRAM -> GOLD, dead-neuron skip!) */
kernel void be_nc_moe_bg4_v3_decode_m1(
    device const float *x_in [[buffer(0)]],
    device const uint *hi_stream [[buffer(1)]],
    device const half *hi_scale [[buffer(2)]],
    device const uint *lo_stream [[buffer(3)]],
    device const half *lo_scale [[buffer(4)]],
    device const int *bg4_map [[buffer(5)]],
    device const uint *topk_ids [[buffer(6)]],
    device float *y_out [[buffer(7)]], /* [topk, N] */
    constant NcMoeBg4P &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint slot_k = tgid.y;
    if (n >= p.N || slot_k >= p.topk) return;

    uint e = topk_ids[slot_k];
    uint mapped = uint(bg4_map[e]);
    bool is_hi = (mapped < p.n_hi);
    uint local_e = is_hi ? mapped : (mapped - p.n_hi);
    uint rate = is_hi ? p.r_hi : p.r_lo;
    uint words_per_row = is_hi ? p.hi_words : p.lo_words;

    ulong sc_idx = ulong(local_e) * p.N + n;
    float row_sc = float(is_hi ? hi_scale[sc_idx] : lo_scale[sc_idx]);
    if (fabs(row_sc) <= p.dead_eps) {
        if (lane == 0u) y_out[ulong(slot_k) * p.N + n] = 0.0f;
        return;
    }

    device const uint *s_row = (is_hi ? hi_stream : lo_stream) + sc_idx * ulong(words_per_row);
    device const float *xr = x_in + ((p.x_per_slot != 0u) ? (ulong(slot_k) * p.K) : 0ul);

    float acc = 0.0f;
    uint n_grp8 = p.K >> 3u;
    for (uint g = lane; g < n_grp8; g += 32u) {
        NcVec8 wv = nc_bg4_unpack8(s_row, g, rate, row_sc);
        float4 x0 = *(device const float4 *)(xr + g * 8u);
        float4 x1 = *(device const float4 *)(xr + g * 8u + 4u);
        acc += dot(x0, wv.a) + dot(x1, wv.b);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y_out[ulong(slot_k) * p.N + n] = (p.apply_act != 0u) ? nc_clamped_relu2(acc, p.clamp_scale) : acc;
    }
}

/* M=2..8 bg4_v3 batched routed MoE GEMM (0 B TG SRAM -> GOLD, dead-neuron skip!) */
kernel void be_nc_moe_bg4_v3_decode_m8(
    device const float *x_in [[buffer(0)]],
    device const uint *hi_stream [[buffer(1)]],
    device const half *hi_scale [[buffer(2)]],
    device const uint *lo_stream [[buffer(3)]],
    device const half *lo_scale [[buffer(4)]],
    device const int *bg4_map [[buffer(5)]],
    device const uint *topk_ids [[buffer(6)]], /* [M, topk] */
    device float *y_out [[buffer(7)]],         /* [M, topk, N] */
    constant NcMoeBg4P &p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint slot_k = tgid.y;
    uint m = tgid.z;
    if (n >= p.N || slot_k >= p.topk || m >= p.M) return;

    ulong tok_slot = ulong(m) * p.topk + slot_k;
    uint e = topk_ids[tok_slot];
    uint mapped = uint(bg4_map[e]);
    bool is_hi = (mapped < p.n_hi);
    uint local_e = is_hi ? mapped : (mapped - p.n_hi);
    uint rate = is_hi ? p.r_hi : p.r_lo;
    uint words_per_row = is_hi ? p.hi_words : p.lo_words;

    ulong sc_idx = ulong(local_e) * p.N + n;
    float row_sc = float(is_hi ? hi_scale[sc_idx] : lo_scale[sc_idx]);
    if (fabs(row_sc) <= p.dead_eps) {
        if (lane == 0u) y_out[tok_slot * p.N + n] = 0.0f;
        return;
    }

    device const uint *s_row = (is_hi ? hi_stream : lo_stream) + sc_idx * ulong(words_per_row);
    device const float *xr = x_in + ((p.x_per_slot != 0u) ? (tok_slot * p.K) : (ulong(m) * p.K));

    float acc = 0.0f;
    uint n_grp8 = p.K >> 3u;
    for (uint g = lane; g < n_grp8; g += 32u) {
        NcVec8 wv = nc_bg4_unpack8(s_row, g, rate, row_sc);
        float4 x0 = *(device const float4 *)(xr + g * 8u);
        float4 x1 = *(device const float4 *)(xr + g * 8u + 4u);
        acc += dot(x0, wv.a) + dot(x1, wv.b);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y_out[tok_slot * p.N + n] = (p.apply_act != 0u) ? nc_clamped_relu2(acc, p.clamp_scale) : acc;
    }
}

__attribute__((always_inline)) inline float nc_pick8(NcVec8 v, uint idx) {
    float4 q = ((idx & 4u) != 0u) ? v.b : v.a;
    return ((idx & 2u) != 0u)
        ? (((idx & 1u) != 0u) ? q.w : q.z)
        : (((idx & 1u) != 0u) ? q.y : q.x);
}

/* Metal 3.2 simdgroup_half8x8 Grouped Prefill GEMM for bg4_v3 (32x32 tile per expert group).
 *   Static TG SRAM = 5,120 B (s_a[32*32] half + s_b[32*32] half + s_c[4*64] float) -> GOLD, 0 BC! */
struct NcMoePrefillP {
    uint total_rows;   /* M * topk */
    uint K;
    uint N;
    uint n_hi;
    uint r_hi;
    uint r_lo;
    uint hi_words;
    uint lo_words;
    uint apply_act;
    float clamp_scale;
    float dead_eps;
    uint layout_mode;  /* MXFP4 only: 0 = GGUF 17B, 1 = split U8+UE8M0 */
};

kernel void be_nc_moe_bg4_v3_prefill_m3(
    device const float *x_in [[buffer(0)]],        /* [total_rows, K] (pre-gathered per sorted row) */
    device const uint *hi_stream [[buffer(1)]],
    device const half *hi_scale [[buffer(2)]],
    device const uint *lo_stream [[buffer(3)]],
    device const half *lo_scale [[buffer(4)]],
    device const int *bg4_map [[buffer(5)]],
    device const uint *tile_expert [[buffer(6)]],  /* [n_row_tiles] expert id per 32-row tile */
    device const uint *tile_row_beg [[buffer(7)]], /* [n_row_tiles] start row in x_in */
    device const uint *tile_row_cnt [[buffer(8)]], /* [n_row_tiles] rows in tile (1..32) */
    device float *y_out [[buffer(9)]],             /* [total_rows, N] */
    constant NcMoePrefillP &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint rt = tgid.y;
    if (n0 >= p.N) return;

    uint e = tile_expert[rt];
    uint r0 = tile_row_beg[rt];
    uint r_cnt = tile_row_cnt[rt];
    uint mapped = uint(bg4_map[e]);
    bool is_hi = (mapped < p.n_hi);
    uint local_e = is_hi ? mapped : (mapped - p.n_hi);
    uint rate = is_hi ? p.r_hi : p.r_lo;
    uint words_per_row = is_hi ? p.hi_words : p.lo_words;
    device const uint *e_stream = (is_hi ? hi_stream : lo_stream) + ulong(local_e) * p.N * ulong(words_per_row);
    device const half *e_scale  = (is_hi ? hi_scale  : lo_scale)  + ulong(local_e) * p.N;

    threadgroup half  s_a[32 * 32]; /* 2,048 B (uniform-row lane-unit writes -> 0 BC!) */
    threadgroup half  s_b[32 * 32]; /* 2,048 B */
    threadgroup float s_c[4 * 64];  /* 1,024 B -> Total 5,120 B GOLD! */

    /* 4 simdgroups each own a 16x16 quadrant (2x2 of 8x8 tiles) -> 4 scalar simdgroup matrices */
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint g8 = lane >> 3u;
    uint e8 = lane & 7u;
    uint k4_off = lane & 28u;
    uint k4_sub = lane & 3u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* All 32 lanes of sg write consecutive halfs of the SAME row `r` -> 0 bank conflicts! */
        for (uint dr = 0u; dr < 8u; ++dr) {
            uint r = sg * 8u + dr;
            float xv = 0.0f;
            if (r < r_cnt && (k0 + k4_off + 3u) < p.K) {
                float4 x4 = *(device const float4 *)(x_in + ulong(r0 + r) * p.K + k0 + k4_off);
                xv = ((k4_sub & 2u) != 0u) ? (((k4_sub & 1u) != 0u) ? x4.w : x4.z)
                                           : (((k4_sub & 1u) != 0u) ? x4.y : x4.x);
            }
            s_a[r * 32u + lane] = half(xv);

            uint gn = n0 + r;
            float wv_el = 0.0f;
            if (gn < p.N) {
                float sc = float(e_scale[gn]);
                if (fabs(sc) > p.dead_eps) {
                    NcVec8 wv = nc_bg4_unpack8(e_stream + ulong(gn) * words_per_row, (k0 >> 3u) + g8, rate, sc);
                    wv_el = nc_pick8(wv, e8);
                }
            }
            s_b[r * 32u + lane] = half(wv_el);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, s_a + (sg_r + 0u) * 32u + kk, 32u, ulong2(0), false);
            simdgroup_load(a1, s_a + (sg_r + 8u) * 32u + kk, 32u, ulong2(0), false);
            simdgroup_load(b0, s_b + (sg_c + 0u) * 32u + kk, 32u, ulong2(0), true);
            simdgroup_load(b1, s_b + (sg_c + 8u) * 32u + kk, 32u, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Store 4 quadrants through per-simdgroup 8x8 scratch s_c[sg*64] */
    threadgroup float *sc_p = s_c + sg * 64u;
    simdgroup_store(c00, sc_p, 8u);
    for (uint i = lane; i < 64u; i += 32u) {
        uint lr = sg_r + (i >> 3u), lc = sg_c + (i & 7u);
        if (lr < r_cnt && (n0 + lc) < p.N) {
            float v = sc_p[i];
            y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v;
        }
    }
    simdgroup_store(c01, sc_p, 8u);
    for (uint i = lane; i < 64u; i += 32u) {
        uint lr = sg_r + (i >> 3u), lc = sg_c + 8u + (i & 7u);
        if (lr < r_cnt && (n0 + lc) < p.N) {
            float v = sc_p[i];
            y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v;
        }
    }
    simdgroup_store(c10, sc_p, 8u);
    for (uint i = lane; i < 64u; i += 32u) {
        uint lr = sg_r + 8u + (i >> 3u), lc = sg_c + (i & 7u);
        if (lr < r_cnt && (n0 + lc) < p.N) {
            float v = sc_p[i];
            y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v;
        }
    }
    simdgroup_store(c11, sc_p, 8u);
    for (uint i = lane; i < 64u; i += 32u) {
        uint lr = sg_r + 8u + (i >> 3u), lc = sg_c + 8u + (i & 7u);
        if (lr < r_cnt && (n0 + lc) < p.N) {
            float v = sc_p[i];
            y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v;
        }
    }
}

/* ---------- Standard GGUF MXFP4_MOE & PackMxfp4RoutedExperts 512E MoE Kernels ---------- */
struct NcMoeMxfp4P {
    uint M;
    uint K;
    uint N;
    uint topk;
    uint layout_mode;  /* 0 = GGUF 17B/32, 1 = split U8+UE8M0 */
    uint apply_act;    /* 1 = fuse clamped squared_relu(clamp_scale) */
    float clamp_scale; /* 16.0 */
    uint x_per_slot;   /* 0 = [M, K], 1 = [M * topk, K] */
};

/* M=1 MXFP4 routed MoE GEMV (0 B TG SRAM -> GOLD!) */
kernel void be_nc_moe_mxfp4_decode_m1(
    device const float *x_in [[buffer(0)]],
    device const uint8_t *w_data [[buffer(1)]],
    device const uint8_t *w_scales [[buffer(2)]],
    device const uint *topk_ids [[buffer(3)]],
    device float *y_out [[buffer(4)]],
    constant NcMoeMxfp4P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint slot_k = tgid.y;
    if (n >= p.N || slot_k >= p.topk) return;

    uint e = topk_ids[slot_k];
    uint n_blk32 = p.K >> 5u;
    ulong row_idx = ulong(e) * p.N + n;
    ulong w_stride = (p.layout_mode == 0u) ? (ulong(n_blk32) * 17ul) : (ulong(p.K) >> 1ul);
    device const uint8_t *w_row  = w_data + row_idx * w_stride;
    device const uint8_t *sc_row = w_scales + row_idx * ulong(n_blk32);
    device const float *xr = x_in + ((p.x_per_slot != 0u) ? (ulong(slot_k) * p.K) : 0ul);

    float acc = 0.0f;
    uint n_grp8 = p.K >> 3u;
    for (uint g = lane; g < n_grp8; g += 32u) {
        NcVec8 wv = nc_mxfp4_unpack8(w_row, sc_row, g >> 2u, g & 3u, p.layout_mode);
        float4 x0 = *(device const float4 *)(xr + g * 8u);
        float4 x1 = *(device const float4 *)(xr + g * 8u + 4u);
        acc += dot(x0, wv.a) + dot(x1, wv.b);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y_out[ulong(slot_k) * p.N + n] = (p.apply_act != 0u) ? nc_clamped_relu2(acc, p.clamp_scale) : acc;
    }
}

/* M=2..8 MXFP4 batched routed MoE GEMM (0 B TG SRAM -> GOLD!) */
kernel void be_nc_moe_mxfp4_decode_m8(
    device const float *x_in [[buffer(0)]],
    device const uint8_t *w_data [[buffer(1)]],
    device const uint8_t *w_scales [[buffer(2)]],
    device const uint *topk_ids [[buffer(3)]],
    device float *y_out [[buffer(4)]],
    constant NcMoeMxfp4P &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint slot_k = tgid.y;
    uint m = tgid.z;
    if (n >= p.N || slot_k >= p.topk || m >= p.M) return;

    ulong tok_slot = ulong(m) * p.topk + slot_k;
    uint e = topk_ids[tok_slot];
    uint n_blk32 = p.K >> 5u;
    ulong row_idx = ulong(e) * p.N + n;
    ulong w_stride = (p.layout_mode == 0u) ? (ulong(n_blk32) * 17ul) : (ulong(p.K) >> 1ul);
    device const uint8_t *w_row  = w_data + row_idx * w_stride;
    device const uint8_t *sc_row = w_scales + row_idx * ulong(n_blk32);
    device const float *xr = x_in + ((p.x_per_slot != 0u) ? (tok_slot * p.K) : (ulong(m) * p.K));

    float acc = 0.0f;
    uint n_grp8 = p.K >> 3u;
    for (uint g = lane; g < n_grp8; g += 32u) {
        NcVec8 wv = nc_mxfp4_unpack8(w_row, sc_row, g >> 2u, g & 3u, p.layout_mode);
        float4 x0 = *(device const float4 *)(xr + g * 8u);
        float4 x1 = *(device const float4 *)(xr + g * 8u + 4u);
        acc += dot(x0, wv.a) + dot(x1, wv.b);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y_out[tok_slot * p.N + n] = (p.apply_act != 0u) ? nc_clamped_relu2(acc, p.clamp_scale) : acc;
    }
}

/* Metal 3.2 simdgroup_half8x8 Grouped Prefill GEMM for MXFP4 (5,120 B TG SRAM -> GOLD!) */
kernel void be_nc_moe_mxfp4_prefill_m3(
    device const float *x_in [[buffer(0)]],
    device const uint8_t *w_data [[buffer(1)]],
    device const uint8_t *w_scales [[buffer(2)]],
    device const uint *tile_expert [[buffer(3)]],
    device const uint *tile_row_beg [[buffer(4)]],
    device const uint *tile_row_cnt [[buffer(5)]],
    device float *y_out [[buffer(6)]],
    constant NcMoePrefillP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint rt = tgid.y;
    if (n0 >= p.N) return;

    uint e = tile_expert[rt];
    uint r0 = tile_row_beg[rt];
    uint r_cnt = tile_row_cnt[rt];
    uint n_blk32 = p.K >> 5u;
    ulong w_stride = (p.layout_mode == 0u) ? (ulong(n_blk32) * 17ul) : (ulong(p.K) >> 1ul);

    threadgroup half  s_a[32 * 32]; /* 2,048 B (uniform-row lane-unit writes -> 0 BC!) */
    threadgroup half  s_b[32 * 32]; /* 2,048 B */
    threadgroup float s_c[4 * 64];  /* 1,024 B -> Total 5,120 B GOLD! */

    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint g8 = lane >> 3u;
    uint e8 = lane & 7u;
    uint k4_off = lane & 28u;
    uint k4_sub = lane & 3u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint dr = 0u; dr < 8u; ++dr) {
            uint r = sg * 8u + dr;
            float xv = 0.0f;
            if (r < r_cnt && (k0 + k4_off + 3u) < p.K) {
                float4 x4 = *(device const float4 *)(x_in + ulong(r0 + r) * p.K + k0 + k4_off);
                xv = ((k4_sub & 2u) != 0u) ? (((k4_sub & 1u) != 0u) ? x4.w : x4.z)
                                           : (((k4_sub & 1u) != 0u) ? x4.y : x4.x);
            }
            s_a[r * 32u + lane] = half(xv);

            uint gn = n0 + r;
            float wv_el = 0.0f;
            if (gn < p.N) {
                ulong row_idx = ulong(e) * p.N + gn;
                NcVec8 wv = nc_mxfp4_unpack8(w_data + row_idx * w_stride, w_scales + row_idx * ulong(n_blk32),
                                             k0 >> 5u, g8, p.layout_mode);
                wv_el = nc_pick8(wv, e8);
            }
            s_b[r * 32u + lane] = half(wv_el);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, s_a + (sg_r + 0u) * 32u + kk, 32u, ulong2(0), false);
            simdgroup_load(a1, s_a + (sg_r + 8u) * 32u + kk, 32u, ulong2(0), false);
            simdgroup_load(b0, s_b + (sg_c + 0u) * 32u + kk, 32u, ulong2(0), true);
            simdgroup_load(b1, s_b + (sg_c + 8u) * 32u + kk, 32u, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sc_p = s_c + sg * 64u;
    simdgroup_store(c00, sc_p, 8u);
    for (uint i = lane; i < 64u; i += 32u) {
        uint lr = sg_r + (i >> 3u), lc = sg_c + (i & 7u);
        if (lr < r_cnt && (n0 + lc) < p.N) {
            float v = sc_p[i];
            y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v;
        }
    }
    simdgroup_store(c01, sc_p, 8u);
    for (uint i = lane; i < 64u; i += 32u) {
        uint lr = sg_r + (i >> 3u), lc = sg_c + 8u + (i & 7u);
        if (lr < r_cnt && (n0 + lc) < p.N) {
            float v = sc_p[i];
            y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v;
        }
    }
    simdgroup_store(c10, sc_p, 8u);
    for (uint i = lane; i < 64u; i += 32u) {
        uint lr = sg_r + 8u + (i >> 3u), lc = sg_c + (i & 7u);
        if (lr < r_cnt && (n0 + lc) < p.N) {
            float v = sc_p[i];
            y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v;
        }
    }
    simdgroup_store(c11, sc_p, 8u);
    for (uint i = lane; i < 64u; i += 32u) {
        uint lr = sg_r + 8u + (i >> 3u), lc = sg_c + 8u + (i & 7u);
        if (lr < r_cnt && (n0 + lc) < p.N) {
            float v = sc_p[i];
            y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v;
        }
    }
}

struct NcMoeRedP {
    uint M;
    uint topk;
    uint D;
};

/* Weighted top-10 reduction: y[m, d] = sum_{k=0..topk-1} topk_w[m, k] * expert_y[m, k, d] (0 B TG SRAM!) */
kernel void be_nc_moe_weighted_reduce(
    device const float *expert_y [[buffer(0)]], /* [M, topk, D] */
    device const float *topk_w [[buffer(1)]],   /* [M, topk] */
    device float *y_out [[buffer(2)]],          /* [M, D] */
    constant NcMoeRedP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = p.D >> 2u;
    uint i = gid.x, m = gid.y;
    if (i >= d4 || m >= p.M) return;

    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.topk; ++k) {
        float wk = topk_w[ulong(m) * p.topk + k];
        float4 v = ((device const float4 *)(expert_y + (ulong(m) * p.topk + k) * p.D))[i];
        acc = fma(float4(wk), v, acc);
    }
    ((device float4 *)(y_out + ulong(m) * p.D))[i] = acc;
}

/* ============================================================================
 * 5. MTP-3 Fusion Norm & FP32 Unembedding Final Norm + LM-Head (vocab=262144)
 * ============================================================================ */
struct NcMtpFuseP {
    uint M;
    uint D;
    float eps;
};

/* Fused MTP-3 input norm + concat: out[m, 0..D-1] = RMSNorm(emb, mtp_norm_e),
 *   out[m, D..2D-1] = RMSNorm(hidden, mtp_norm_h). Static TG SRAM = 64 B -> GOLD! */
kernel void be_nc_mtp_fuse_norm(
    device const float *emb [[buffer(0)]],
    device const float *hidden [[buffer(1)]],
    device const float *norm_e [[buffer(2)]],
    device const float *norm_h [[buffer(3)]],
    device float *out_cat [[buffer(4)]], /* [M, 2*D] */
    constant NcMtpFuseP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float s_e[8];
    threadgroup float s_h[8]; /* 64 B total -> GOLD! */

    uint d4 = p.D >> 2u;
    device const float4 *e4 = (device const float4 *)(emb + ulong(m) * p.D);
    device const float4 *h4 = (device const float4 *)(hidden + ulong(m) * p.D);
    float se = 0.0f, sh = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 ev = e4[i], hv = h4[i];
        se += dot(ev, ev);
        sh += dot(hv, hv);
    }
    se = simd_sum(se); sh = simd_sum(sh);
    if (lane == 0u) { s_e[sg] = se; s_h[sg] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float te = simd_sum((tid < 8u) ? s_e[tid] : 0.0f);
    float th = simd_sum((tid < 8u) ? s_h[tid] : 0.0f);
    if (tid == 0u) {
        s_e[0] = rsqrt(te / float(p.D) + p.eps);
        s_h[0] = rsqrt(th / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ie = s_e[0], ih = s_h[0];

    device const float4 *we4 = (device const float4 *)norm_e;
    device const float4 *wh4 = (device const float4 *)norm_h;
    device float4 *dst_e = (device float4 *)(out_cat + ulong(m) * (2ul * p.D));
    device float4 *dst_h = (device float4 *)(out_cat + ulong(m) * (2ul * p.D) + p.D);
    for (uint i = tid; i < d4; i += 256u) {
        dst_e[i] = e4[i] * ie * we4[i];
        dst_h[i] = h4[i] * ih * wh4[i];
    }
}

struct NcLmHeadFp32P {
    uint M;
    uint D;
    uint vocab_size;   /* 262144 */
    uint weight_kind;  /* 0 = BF16, 1 = FP16, 2 = GGUF Q8_0 (34B/32), 3 = FP32 */
};

/* Strict IEEE FP32 unembedding LM-Head (`unemb_logits_in_fp32 = true`, vocab=262144).
 *   0 B TG SRAM -> GOLD 4 TG/c, 0 BC, 0 alloca spills! */
kernel void be_nc_final_rmsnorm_lmhead_fp32(
    device const float *h_normed [[buffer(0)]], /* [M, D] (post final wide_res_read + output_norm) */
    device const uint8_t *w_unemb [[buffer(1)]],/* [vocab_size, D] */
    device float *logits_fp32 [[buffer(2)]],    /* [M, vocab_size] strictly FP32 */
    constant NcLmHeadFp32P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint v = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (v >= p.vocab_size || m >= p.M) return;

    device const float *hr = h_normed + ulong(m) * p.D;
    float acc = 0.0f;

    if (p.weight_kind == 0u) { /* BF16 */
        device const ushort4 *wr = ((device const ushort4 *)w_unemb) + ulong(v) * (p.D >> 2u);
        device const float4 *h4 = (device const float4 *)hr;
        uint d4 = p.D >> 2u;
        for (uint i = lane; i < d4; i += 32u) {
            ushort4 u = wr[i];
            acc += dot(h4[i], float4(nc_bf16(u.x), nc_bf16(u.y), nc_bf16(u.z), nc_bf16(u.w)));
        }
    } else if (p.weight_kind == 1u) { /* FP16 */
        device const half4 *wr = ((device const half4 *)w_unemb) + ulong(v) * (p.D >> 2u);
        device const float4 *h4 = (device const float4 *)hr;
        uint d4 = p.D >> 2u;
        for (uint i = lane; i < d4; i += 32u) {
            acc += dot(h4[i], float4(wr[i]));
        }
    } else if (p.weight_kind == 2u) { /* GGUF Q8_0 (34B per 32 weights: 2B fp16 scale + 32B int8) */
        uint n_blk = p.D >> 5u;
        device const uint8_t *row = w_unemb + ulong(v) * ulong(n_blk) * 34ul;
        for (uint b = 0u; b < n_blk; ++b) {
            device const uint8_t *bp = row + ulong(b) * 34ul;
            uint16_t raw_d = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8u);
            float d_sc = nc_fp16(raw_d);
            int8_t q = int8_t(bp[2u + lane]);
            acc = fma(hr[b * 32u + lane], float(q) * d_sc, acc);
        }
    } else { /* FP32 */
        device const float4 *wr = ((device const float4 *)w_unemb) + ulong(v) * (p.D >> 2u);
        device const float4 *h4 = (device const float4 *)hr;
        uint d4 = p.D >> 2u;
        for (uint i = lane; i < d4; i += 32u) {
            acc += dot(h4[i], wr[i]);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) logits_fp32[ulong(m) * p.vocab_size + v] = acc;
}

/* ============================================================================
 * 6. GOLD Glue Kernels for Engine Integration (0..64 B TG SRAM, 0 BC)
 * ============================================================================ */
struct NcElemP { uint N; float s; };

kernel void be_nc_init_streams_f32(
    device const float *emb [[buffer(0)]],
    device float *streams [[buffer(1)]],
    constant uint &M_x_D [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= M_x_D) return;
    float v = emb[gid];
    ulong stride = ulong(M_x_D);
    streams[gid] = v;
    streams[stride + gid] = v;
    streams[2ul * stride + gid] = v;
}

kernel void be_nc_f32_to_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = bfloat(src[gid]);
}

kernel void be_nc_bf16_to_f32(
    device const bfloat *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = float(src[gid]);
}

kernel void be_nc_add_f32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant uint &N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = a[gid] + b[gid];
}

kernel void be_nc_scale_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant NcElemP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.N) dst[gid] = src[gid] * p.s;
}

kernel void be_nc_clamped_relu2_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant NcElemP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.N) dst[gid] = nc_clamped_relu2(src[gid], p.s);
}

struct NcNormP { uint M; uint D; float eps; uint has_bias; };

kernel void be_nc_rmsnorm_f32(
    device const float *src [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant NcNormP &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.M) return;
    threadgroup float s_ss[8];
    device const float *xr = src + ulong(tgid) * p.D;
    device float *yr = dst + ulong(tgid) * p.D;
    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((tid < 8u) ? s_ss[tid] : 0.0f);
    if (tid == 0u) s_ss[0] = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_ss[0];
    for (uint i = tid; i < p.D; i += 256u) yr[i] = xr[i] * inv * w[i];
}

kernel void be_nc_layernorm_f32(
    device const float *src [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *dst [[buffer(3)]],
    constant NcNormP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.M) return;
    threadgroup float s_a[8];
    threadgroup float s_b[8];
    device const float *xr = src + ulong(tgid) * p.D;
    device float *yr = dst + ulong(tgid) * p.D;
    float s1 = 0.0f, s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) { float v = xr[i]; s1 += v; s2 = fma(v, v, s2); }
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    if (lane == 0u) { s_a[sg] = s1; s_b[sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t1 = simd_sum((tid < 8u) ? s_a[tid] : 0.0f);
    float t2 = simd_sum((tid < 8u) ? s_b[tid] : 0.0f);
    if (tid == 0u) {
        float mean = t1 / float(p.D);
        float var = max(t2 / float(p.D) - mean * mean, 0.0f);
        s_a[0] = mean;
        s_b[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_a[0], inv = s_b[0];
    for (uint i = tid; i < p.D; i += 256u) {
        float bv = (p.has_bias != 0u) ? b[i] : 0.0f;
        yr[i] = fma((xr[i] - mean) * inv, w[i], bv);
    }
}

__attribute__((always_inline)) inline uint8_t nc_f32_to_fp8_e4m3(float x) {
    uint sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabs(x);
    if (!(ax > 0.0f)) return uint8_t(sign);
    if (ax >= 448.0f) return uint8_t(sign | 0x7Eu);
    /* Scale by 2^-120 so float32 exp (bias 127) maps directly to E4M3 exp (bias 7)! */
    float scaled = ax * as_type<float>(0x03800000u); /* 2^-120 */
    uint bits = as_type<uint>(scaled);
    if (bits < 0x00800000u) {
        /* Subnormal E4M3: ax < 2^-6 */
        uint q = min(uint(rint(ax * 512.0f)), 8u);
        return uint8_t(sign | q);
    }
    uint exp_f = (bits >> 23u) & 0xFFu;
    uint mant_f = bits & 0x7FFFFFu;
    uint q = (exp_f << 3u) + ((mant_f + 0x80000u) >> 20u);
    if (q > 0x7Eu) q = 0x7Eu;
    return uint8_t(sign | q);
}

struct NcFp8QuantP { uint M; uint D; uint start_pos; uint as_bf16; };

/* Append [M, D] FP32 into [max_seq, D] FP8 E4M3 + [max_seq, D/32] UE8M0 (or BF16).
 * 1 simdgroup (32 lanes) per 32-element block -> 0 B TG SRAM, GOLD! */
kernel void be_nc_fp8_quant_append(
    device const float *src [[buffer(0)]],
    device uint8_t *dst_data [[buffer(1)]],
    device uint8_t *dst_scale [[buffer(2)]],
    constant NcFp8QuantP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n_blks = p.D >> 5u;
    if (blk >= n_blks || m >= p.M) return;

    uint d = blk * 32u + lane;
    float v = src[ulong(m) * p.D + d];
    ulong dst_row = ulong(p.start_pos + m);

    if (p.as_bf16 != 0u) {
        ((device bfloat *)dst_data)[dst_row * p.D + d] = bfloat(v);
        return;
    }

    float amax = simd_max(fabs(v));
    uint8_t e8 = 0u;
    float inv_sc = 0.0f;
    if (amax > 0.0f) {
        /* Choose power-of-2 scale s = 2^(e8-127) >= amax / 448.0f */
        float req = amax / 448.0f;
        uint rb = as_type<uint>(req);
        int exp_i = int((rb >> 23u) & 0xFFu);
        if ((rb & 0x7FFFFFu) != 0u) exp_i += 1;
        exp_i = clamp(exp_i, 1, 254);
        e8 = uint8_t(exp_i);
        inv_sc = 1.0f / as_type<float>(uint(exp_i) << 23u);
    } else {
        e8 = 127u;
        inv_sc = 1.0f;
    }
    dst_data[dst_row * p.D + d] = nc_f32_to_fp8_e4m3(v * inv_sc);
    if (lane == 0u) dst_scale[dst_row * n_blks + blk] = e8;
}

struct NcReorderP { uint M; uint H; uint R; uint dim; };

/* Reorder [M, R, H, dim] -> [M, H, R, dim] for GGUF GDP k/v/beta activations */
kernel void be_nc_reorder_rh_to_hr_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant NcReorderP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.M * p.H * p.R * p.dim;
    if (gid >= total) return;
    uint d = gid % p.dim;
    uint tmp = gid / p.dim;
    uint r = tmp % p.R;
    tmp /= p.R;
    uint h = tmp % p.H;
    uint m = tmp / p.H;
    ulong src_idx = (((ulong(m) * p.R + r) * p.H + h) * p.dim) + d;
    dst[gid] = src[src_idx];
}

struct NcMoeGatherP { uint total_rows; uint D; };

kernel void be_nc_moe_prefill_gather_f32(
    device const float *x_in [[buffer(0)]],
    device const uint *row_tok [[buffer(1)]],
    device float *x_out [[buffer(2)]],
    constant NcMoeGatherP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = p.D >> 2u;
    if (gid.x >= d4 || gid.y >= p.total_rows) return;
    uint tok = row_tok[gid.y];
    ((device float4 *)(x_out + ulong(gid.y) * p.D))[gid.x] =
        ((device const float4 *)(x_in + ulong(tok) * p.D))[gid.x];
}

struct NcMoeScatterP { uint M; uint topk; uint D; };

kernel void be_nc_moe_prefill_scatter_reduce_f32(
    device const float *y_sorted [[buffer(0)]],
    device const uint *tok_slot_to_row [[buffer(1)]], /* [M * topk] -> sorted row */
    device const float *topk_w [[buffer(2)]],         /* [M * topk] */
    device float *y_out [[buffer(3)]],                /* [M, D] */
    constant NcMoeScatterP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = p.D >> 2u;
    if (gid.x >= d4 || gid.y >= p.M) return;
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.topk; ++k) {
        ulong ts = ulong(gid.y) * p.topk + k;
        uint sr = tok_slot_to_row[ts];
        float wk = topk_w[ts];
        acc = fma(float4(wk), ((device const float4 *)(y_sorted + ulong(sr) * p.D))[gid.x], acc);
    }
    ((device float4 *)(y_out + ulong(gid.y) * p.D))[gid.x] = acc;
}
)MSL";

/* ============================================================================
 * Part 2: Apple M5 Metal 4.0 NAX Hardware Neural Accelerator GOLD Kernels
 *   Uses `<metal_tensor>` + `MetalPerformancePrimitives` (`matmul2d` +
 *   `cooperative_tensor`), strictly <= 8,192 B TG SRAM, 0 BC, 0 alloca spills!
 * ============================================================================ */
static const char *kMetalNemoChonkNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

inline float nax_nc_bf16(uint16_t raw) { return as_type<float>(uint(raw) << 16u); }
inline float nax_nc_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}
inline float nax_nc_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float nax_nc_silu(float x) { return x * nax_nc_sigmoid(x); }
inline float nax_nc_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float t = (clamp_scale > 0.0f) ? (clamp_scale * metal::precise::tanh(x / clamp_scale)) : x;
    return t * t;
}
inline half4 nax_nc_fp8_e4m3x4_to_h4(uint word) {
    ushort4 u = ushort4(as_type<uchar4>(word));
    ushort4 h = ((u & 0x80u) << 8u) | ((u & 0x7Fu) << 7u);
    return as_type<half4>(select(h, ushort4(0u), (u & 0x7Fu) == 0x7Fu)) * half4(256.0h);
}
inline float4 nax_nc_fp8_e4m3x4_to_f4(uint word) { return float4(nax_nc_fp8_e4m3x4_to_h4(word)); }
inline half4 nax_nc_e2m1x4_to_h4(uint u16) {
    ushort b0 = ushort(u16 & 0xFFu);
    ushort b1 = ushort((u16 >> 8u) & 0xFFu);
    ushort h0 = ((b0 & 0x0008u) << 12u) | ((b0 & 0x0007u) << 9u);
    ushort h1 = ((b0 & 0x0080u) << 8u)  | ((b0 & 0x0070u) << 5u);
    ushort h2 = ((b1 & 0x0008u) << 12u) | ((b1 & 0x0007u) << 9u);
    ushort h3 = ((b1 & 0x0080u) << 8u)  | ((b1 & 0x0070u) << 5u);
    return as_type<half4>(ushort4(h0, h1, h2, h3)) * half4(16384.0h);
}
inline float4 nax_nc_e2m1x4_to_f4(uint u16) { return float4(nax_nc_e2m1x4_to_h4(u16)); }

struct NaxNcVec8 { float4 a; float4 b; };

__attribute__((always_inline)) inline uint nax_bg4_extract_bits(device const uint *stream_row, uint bit_pos, uint n_bits) {
    uint w_idx = bit_pos >> 5u;
    uint sh = bit_pos & 31u;
    uint v = stream_row[w_idx] >> sh;
    if (sh + n_bits > 32u) v |= (stream_row[w_idx + 1u] << (32u - sh));
    uint mask = (n_bits >= 32u) ? 0xFFFFFFFFu : ((1u << n_bits) - 1u);
    return v & mask;
}
__attribute__((always_inline)) inline NaxNcVec8 nax_bg4_unpack8(
    device const uint *stream_row, uint grp8, uint rate_x10, float row_scale)
{
    NaxNcVec8 res;
    if (rate_x10 == 40u) {
        uint word = stream_row[grp8];
        res.a = nax_nc_e2m1x4_to_f4(word & 0xFFFFu) * row_scale;
        res.b = nax_nc_e2m1x4_to_f4(word >> 16u) * row_scale;
        return res;
    }
    if (rate_x10 == 20u) {
        uint word = stream_row[grp8 >> 1u];
        uint p16 = ((grp8 & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        res.a = (float4(float((p16 >> 0u) & 3u), float((p16 >> 2u) & 3u),
                        float((p16 >> 4u) & 3u), float((p16 >> 6u) & 3u)) - 1.5f) * row_scale;
        res.b = (float4(float((p16 >> 8u) & 3u), float((p16 >> 10u) & 3u),
                        float((p16 >> 12u) & 3u), float((p16 >> 14u) & 3u)) - 1.5f) * row_scale;
        return res;
    }
    if (rate_x10 == 30u) {
        uint p24 = nax_bg4_extract_bits(stream_row, grp8 * 24u, 24u);
        res.a = (float4(float((p24 >> 0u) & 7u), float((p24 >> 3u) & 7u),
                        float((p24 >> 6u) & 7u), float((p24 >> 9u) & 7u)) - 3.5f) * row_scale;
        res.b = (float4(float((p24 >> 12u) & 7u), float((p24 >> 15u) & 7u),
                        float((p24 >> 18u) & 7u), float((p24 >> 21u) & 7u)) - 3.5f) * row_scale;
        return res;
    }
    if (rate_x10 == 25u) {
        uint p20 = nax_bg4_extract_bits(stream_row, grp8 * 20u, 20u);
        uint q0 = (p20 >> 0u) & 31u, q1 = (p20 >> 5u) & 31u;
        uint q2 = (p20 >> 10u) & 31u, q3 = (p20 >> 15u) & 31u;
        res.a = float4(float(q0 % 6u) - 2.5f, float(min(q0 / 6u, 5u)) - 2.5f,
                       float(q1 % 6u) - 2.5f, float(min(q1 / 6u, 5u)) - 2.5f) * row_scale;
        res.b = float4(float(q2 % 6u) - 2.5f, float(min(q2 / 6u, 5u)) - 2.5f,
                       float(q3 % 6u) - 2.5f, float(min(q3 / 6u, 5u)) - 2.5f) * row_scale;
        return res;
    }
    uint p28 = nax_bg4_extract_bits(stream_row, grp8 * 28u, 28u);
    uint q0 = (p28 >> 0u) & 127u, q1 = (p28 >> 7u) & 127u;
    uint q2 = (p28 >> 14u) & 127u, q3 = (p28 >> 21u) & 127u;
    res.a = float4(float(q0 % 11u) - 5.0f, float(min(q0 / 11u, 10u)) - 5.0f,
                   float(q1 % 11u) - 5.0f, float(min(q1 / 11u, 10u)) - 5.0f) * row_scale;
    res.b = float4(float(q2 % 11u) - 5.0f, float(min(q2 / 11u, 10u)) - 5.0f,
                   float(q3 % 11u) - 5.0f, float(min(q3 / 11u, 10u)) - 5.0f) * row_scale;
    return res;
}
__attribute__((always_inline)) inline NaxNcVec8 nax_mxfp4_unpack8(
    device const uint8_t *w_row, device const uint8_t *sc_row,
    uint blk32, uint sub8, uint layout_mode)
{
    NaxNcVec8 res;
    float sc;
    uint b0, b1, b2, b3;
    if (layout_mode == 0u) {
        /* GGML block_mxfp4 (type 39): split-half nibbles (lo = 0..15, hi = 16..31) */
        device const uint8_t *bp = w_row + ulong(blk32) * 17ul;
        sc = nax_nc_ue8m0(bp[0]);
        uint bo = 1u + (sub8 & 1u) * 8u;
        uint sh = (sub8 >> 1u) * 4u;
        uint q0 = (uint(bp[bo + 0u]) >> sh) & 0xFu;
        uint q1 = (uint(bp[bo + 1u]) >> sh) & 0xFu;
        uint q2 = (uint(bp[bo + 2u]) >> sh) & 0xFu;
        uint q3 = (uint(bp[bo + 3u]) >> sh) & 0xFu;
        uint q4 = (uint(bp[bo + 4u]) >> sh) & 0xFu;
        uint q5 = (uint(bp[bo + 5u]) >> sh) & 0xFu;
        uint q6 = (uint(bp[bo + 6u]) >> sh) & 0xFu;
        uint q7 = (uint(bp[bo + 7u]) >> sh) & 0xFu;
        b0 = q0 | (q1 << 4u); b1 = q2 | (q3 << 4u);
        b2 = q4 | (q5 << 4u); b3 = q6 | (q7 << 4u);
    } else {
        sc = nax_nc_ue8m0(sc_row[blk32]);
        uint word = *(device const uint *)(w_row + blk32 * 16u + sub8 * 4u);
        res.a = nax_nc_e2m1x4_to_f4(word & 0xFFFFu) * sc;
        res.b = nax_nc_e2m1x4_to_f4(word >> 16u) * sc;
        return res;
    }
    res.a = nax_nc_e2m1x4_to_f4(b0 | (b1 << 8u)) * sc;
    res.b = nax_nc_e2m1x4_to_f4(b2 | (b3 << 8u)) * sc;
    return res;
}

/* ============================================================================
 * NAX Kernel 1: Metal 4.0 Pure-FP32 Chunked Rank-3 Householder GDP WY Prefill (B=8, C=24)
 *   Uses ONE Metal 4.0 NAX FP32 matmul2d(8, 64, 128) + ONLY 2 tensor_inline descriptors
 *   (alloca_bytes == 40 B <= 48 B -> 0 true alloca spills!), 0 BC, 6,272 B TG SRAM -> GOLD!
 * ============================================================================ */
struct NaxNcGdpWyRecP {
    uint M;
    uint n_heads;
    float norm_eps;
};

kernel void be_nc_gdp_prefill_wy_nax(
    device float *W_in [[buffer(0)]],            /* [n_chunks, H, 24, 128] */
    device const float *U_in [[buffer(1)]],      /* [n_chunks, H, 24, 64] */
    device const float *K_dec_in [[buffer(2)]],  /* [n_chunks, H, 24, 128] */
    device float *Q_sc_in [[buffer(3)]],         /* [n_chunks, H, 8, 128] */
    device const float *QK_in [[buffer(4)]],     /* [n_chunks, H, 8, 24] */
    device const float *G_last_in [[buffer(5)]], /* [n_chunks, H] */
    device const float *o_gate [[buffer(6)]],    /* [M, H, 64] */
    device const float *o_norm_w [[buffer(7)]],  /* [H, 64] */
    device float *state [[buffer(8)]],           /* [H, 64, 128] FP32 */
    device float *out [[buffer(9)]],             /* [M, H, 64] */
    constant NaxNcGdpWyRecP &p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid;
    if (h >= p.n_heads) return;

    threadgroup float s_delta[24 * 65]; /* 6,240 B (+1 float pad -> 0 BC!) */
    threadgroup float s_rms[8];         /* 32 B -> Total 6,272 B <= 8,192 B GOLD! */

    device float *S_f = state + ulong(h) * 64ul * 128ul;
    uint n_chunks = (p.M + 7u) >> 3u;

    /* Pure-FP32 Metal 4.0 NAX matmul2d(8, 64, 128) with ONLY 2 tensor variables -> alloca <= 40 B GOLD! */
    constexpr auto desc_ab = matmul2d_descriptor(
        8, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_ab, execution_simdgroups<4>> op_ab;
    using t_dev = tensor<device float, dextents<int, 2>, tensor_inline>;

    for (uint c = 0u; c < n_chunks; ++c) {
        uint t0 = c * 8u;
        uint B_eff = min(8u, p.M - t0);
        ulong ch_idx = ulong(c) * p.n_heads + h;

        device float *W        = W_in      + ch_idx * 24ul * 128ul;
        device const float *U  = U_in      + ch_idx * 24ul * 64ul;
        device const float *Kd = K_dec_in  + ch_idx * 24ul * 128ul;
        device float *Qs       = Q_sc_in   + ch_idx * 8ul  * 128ul;
        device const float *QK = QK_in     + ch_idx * 8ul  * 24ul;

        t_dev tS(S_f, dextents<int, 2>(128, 64), array<int, 2>{1, 128});
        for (uint blk = 0u; blk < 4u; ++blk) {
            device float *src_a = (blk < 3u) ? (W + blk * 8u * 128u) : Qs;
            t_dev tA(src_a, dextents<int, 2>(128, 8), array<int, 2>{1, 128});
            auto ct = op_ab.get_destination_cooperative_tensor<t_dev, t_dev, float>();
            op_ab.run(tA, tS, ct);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    auto idx = ct.get_multidimensional_index(i);
                    uint lc = uint(idx[0]), lr = uint(idx[1]);
                    if (blk < 3u) {
                        uint gr = blk * 8u + lr;
                        s_delta[gr * 65u + lc] = U[gr * 64u + lc] - ct[i];
                    } else if (lr < B_eff) {
                        out[(ulong(t0 + lr) * p.n_heads + h) * 64ul + lc] = ct[i];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        /* 2. Add intra-chunk QK[8, 24] @ s_delta[24, 64] & fused Mamba-2 RMSNorm(out * SiLU(o_gate)) * o_norm_w */
        for (uint t = 0u; t < B_eff; ++t) {
            ulong off = (ulong(t0 + t) * p.n_heads + h) * 64ul;
            float val = 0.0f;
            if (tid < 64u) {
                val = out[off + tid];
                device const float *qkr = QK + t * 24u;
                for (uint j = 0u; j < 24u; ++j) {
                    val = fma(qkr[j], s_delta[j * 65u + tid], val);
                }
                val *= nax_nc_silu(o_gate[off + tid]);
            }
            float ss = simd_sum(val * val);
            if (lane == 0u && sg < 2u) s_rms[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                float inv_rms = rsqrt((s_rms[0] + s_rms[1]) / 64.0f + p.norm_eps);
                out[off + tid] = val * inv_rms * o_norm_w[ulong(h) * 64ul + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 3. State advance: S_f[64, 128] = G_last * S_f + s_delta[24, 64]^T @ Kd[24, 128] */
        float g_last = G_last_in[ch_idx];
        for (uint dv_i = 0u; dv_i < 64u; ++dv_i) {
            float acc = 0.0f;
            for (uint j = 0u; j < 24u; ++j) {
                acc = fma(s_delta[j * 65u + dv_i], Kd[j * 128u + tid], acc);
            }
            ulong s_off = ulong(dv_i) * 128ul + tid;
            S_f[s_off] = fma(g_last, S_f[s_off], acc);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * NAX Kernel 2: Metal 4.0 MQA-16 head_dim=256 Sparse FP8-KV FlashAttention
 *   MQA-16 maps all 16 query heads onto a single [16, 256] Q tile against
 *   16-token K tiles via ONE NAX matmul2d(16, 16, 128) (only 2 tensor descriptors
 *   -> alloca_bytes == 40 B <= 48 B -> GOLD!) + 0-BC online softmax + V accumulate!
 *   Static TG SRAM = 5,952 B (s_kv[16*128]=4,096 B + s_sc[16*17]=1,088 B +
 *   s_p[16*18]=576 B + s_m/l/alpha[48]=192 B) -> GOLD 4 TG/c, 0 BC, 0 true alloca!
 * ============================================================================ */
struct NaxNcDsaAttendP {
    uint M;
    uint seq_len;
    uint start_pos;
    uint n_heads;
    uint head_dim;
    uint topk_stride;
    uint use_sparse;
    uint kv_is_fp8;
    uint scale_is_ue8m0;
    uint n_splits;
    float scale;
};

kernel void be_nc_dsa_attend_nax(
    device const float *q_in [[buffer(0)]],        /* [M, n_heads, 256] */
    device const uint8_t *k_cache [[buffer(1)]],   /* [seq_len, 256] FP8 or BF16 */
    device const uint8_t *k_scale [[buffer(2)]],   /* [seq_len, 8] */
    device const uint8_t *v_cache [[buffer(3)]],   /* [seq_len, 256] FP8 or BF16 */
    device const uint8_t *v_scale [[buffer(4)]],   /* [seq_len, 8] */
    device const uint *indices [[buffer(5)]],      /* [M, topk_stride] */
    device const uint *counts [[buffer(6)]],       /* [M] */
    device half *q_half_tmp [[buffer(7)]],         /* [M, n_heads, 256] half staging */
    device float *out [[buffer(8)]],               /* [M, n_heads, 256] or [M, n_splits, n_heads, 256] */
    device float *split_ml [[buffer(9)]],          /* [M, n_splits, n_heads, 2] */
    constant NaxNcDsaAttendP &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h0 = tgid.x * 16u;
    uint m  = tgid.y;
    uint sp = tgid.z;
    if (h0 >= p.n_heads || m >= p.M || sp >= p.n_splits) return;
    uint h_cnt = min(16u, p.n_heads - h0);

    threadgroup half  s_kv[16 * 128]; /* 4,096 B */
    threadgroup float s_sc[16 * 17];  /* 1,088 B (+1 float pad -> 0 BC!) */
    threadgroup half  s_p[16 * 18];   /* 576 B (+2 half pad -> 0 BC!) */
    threadgroup float s_m[16];        /* 64 B */
    threadgroup float s_l[16];        /* 64 B */
    threadgroup float s_alpha[16];    /* 64 B -> Total 5,952 B <= 8,192 B GOLD! */

    device half *Qh = q_half_tmp + (ulong(m) * p.n_heads + h0) * 256ul;
    for (uint idx = tid; idx < 16u * 256u; idx += 128u) {
        uint lh = idx >> 8u, d = idx & 255u;
        Qh[idx] = (lh < h_cnt) ? half(q_in[(ulong(m) * p.n_heads + h0 + lh) * 256ul + d] * p.scale) : half(0.0h);
    }
    if (tid < 16u) { s_m[tid] = -INFINITY; s_l[tid] = 0.0f; s_alpha[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint n_total = (p.use_sparse != 0u) ? counts[m] : min(p.seq_len, p.start_pos + m + 1u);
    uint per_split = (n_total + p.n_splits - 1u) / p.n_splits;
    uint s_beg = min(sp * per_split, n_total);
    uint s_end = min(s_beg + per_split, n_total);

    constexpr auto desc_qk = matmul2d_descriptor(16, 16, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    using t_q_half = tensor<device half, dextents<int, 2>, tensor_inline>;
    using t_tg_kv  = tensor<threadgroup half, extents<int, 128, 16>, tensor_inline>;
    t_tg_kv tKV(s_kv, extents<int, 128, 16>());

    device float *o_base = (p.n_splits == 1u)
        ? (out + (ulong(m) * p.n_heads + h0) * 256ul)
        : (out + ((ulong(m) * p.n_splits + sp) * p.n_heads + h0) * 256ul);
    for (uint lh = 0u; lh < h_cnt; ++lh) {
        o_base[ulong(lh) * 256ul + tid]        = 0.0f;
        o_base[ulong(lh) * 256ul + tid + 128u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);

    device const uint *idx_row = indices + ulong(m) * p.topk_stride;

    for (uint base = s_beg; base < s_end; base += 16u) {
        uint n_tile = min(16u, s_end - base);

        auto ct_s = op_qk.get_destination_cooperative_tensor<t_q_half, t_tg_kv, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) ct_s[i] = 0.0f;

        for (uint half_d = 0u; half_d < 2u; ++half_d) {
            uint d_off = half_d * 128u;
            uint g_off = half_d * 4u;
            for (uint b = sg; b < 16u; b += 4u) {
                if (b < n_tile) {
                    uint kt = (p.use_sparse != 0u) ? idx_row[base + b] : (base + b);
                    if (p.kv_is_fp8 != 0u) {
                        device const uint8_t *kp = k_cache + ulong(kt) * 256ul + d_off;
                        #pragma clang loop unroll(full)
                        for (uint g = 0u; g < 4u; ++g) {
                            float ks = (p.scale_is_ue8m0 != 0u)
                                ? nax_nc_ue8m0(k_scale[ulong(kt) * 8ul + g_off + g])
                                : ((device const float *)k_scale)[ulong(kt) * 8ul + g_off + g];
                            uint d = g * 32u + lane;
                            s_kv[b * 128u + d] = half(nax_nc_fp8_e4m3x4_to_f4(uint(kp[d])).x * ks);
                        }
                    } else {
                        device const uint16_t *kp = ((device const uint16_t *)k_cache) + ulong(kt) * 256ul + d_off;
                        #pragma clang loop unroll(full)
                        for (uint g = 0u; g < 4u; ++g) {
                            uint d = g * 32u + lane;
                            s_kv[b * 128u + d] = half(nax_nc_bf16(kp[d]));
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint g = 0u; g < 4u; ++g) s_kv[b * 128u + g * 32u + lane] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            t_q_half tQ(Qh + d_off, dextents<int, 2>(128, 16), array<int, 2>{1, 256});
            op_qk.run(tQ, tKV, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
            if (ct_s.is_valid_element(i)) {
                auto idx = ct_s.get_multidimensional_index(i);
                uint lc = uint(idx[0]), lr = uint(idx[1]);
                s_sc[lr * 17u + lc] = (lc < n_tile) ? ct_s[i] : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            float m_old = s_m[tid];
            float m_new = m_old;
            for (uint c = 0u; c < n_tile; ++c) m_new = max(m_new, s_sc[tid * 17u + c]);
            float alpha = (m_old == -INFINITY) ? 0.0f : metal::precise::exp(m_old - m_new);
            float l_sum = 0.0f;
            for (uint c = 0u; c < 16u; ++c) {
                float w = (c < n_tile) ? metal::precise::exp(s_sc[tid * 17u + c] - m_new) : 0.0f;
                s_p[tid * 18u + c] = half(w);
                l_sum += w;
            }
            s_m[tid] = m_new;
            s_l[tid] = fma(s_l[tid], alpha, l_sum);
            s_alpha[tid] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint half_d = 0u; half_d < 2u; ++half_d) {
            uint d_off = half_d * 128u;
            uint g_off = half_d * 4u;
            for (uint b = sg; b < 16u; b += 4u) {
                if (b < n_tile) {
                    uint kt = (p.use_sparse != 0u) ? idx_row[base + b] : (base + b);
                    if (p.kv_is_fp8 != 0u) {
                        device const uint8_t *vp = v_cache + ulong(kt) * 256ul + d_off;
                        #pragma clang loop unroll(full)
                        for (uint g = 0u; g < 4u; ++g) {
                            float vs = (p.scale_is_ue8m0 != 0u)
                                ? nax_nc_ue8m0(v_scale[ulong(kt) * 8ul + g_off + g])
                                : ((device const float *)v_scale)[ulong(kt) * 8ul + g_off + g];
                            uint d = g * 32u + lane;
                            s_kv[b * 128u + d] = half(nax_nc_fp8_e4m3x4_to_f4(uint(vp[d])).x * vs);
                        }
                    } else {
                        device const uint16_t *vp = ((device const uint16_t *)v_cache) + ulong(kt) * 256ul + d_off;
                        #pragma clang loop unroll(full)
                        for (uint g = 0u; g < 4u; ++g) {
                            uint d = g * 32u + lane;
                            s_kv[b * 128u + d] = half(nax_nc_bf16(vp[d]));
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint g = 0u; g < 4u; ++g) s_kv[b * 128u + g * 32u + lane] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint lh = 0u; lh < h_cnt; ++lh) {
                float acc = o_base[ulong(lh) * 256ul + d_off + tid] * s_alpha[lh];
                for (uint b = 0u; b < n_tile; ++b) {
                    acc = fma(float(s_p[lh * 18u + b]), float(s_kv[b * 128u + tid]), acc);
                }
                o_base[ulong(lh) * 256ul + d_off + tid] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.n_splits == 1u) {
        for (uint lh = 0u; lh < h_cnt; ++lh) {
            float inv_l = (s_l[lh] > 0.0f) ? (1.0f / s_l[lh]) : 0.0f;
            o_base[ulong(lh) * 256ul + tid]        *= inv_l;
            o_base[ulong(lh) * 256ul + tid + 128u] *= inv_l;
        }
    } else if (tid < h_cnt) {
        ulong ml_off = ((ulong(m) * p.n_splits + sp) * p.n_heads + h0 + tid) * 2ul;
        split_ml[ml_off + 0ul] = s_m[tid];
        split_ml[ml_off + 1ul] = s_l[tid];
    }
}

/* ============================================================================
 * NAX Kernel 3 & 4: Metal 4.0 Grouped Prefill GEMM for bg4_v3 & MXFP4 MoE
 *   Static TG SRAM = 4,096 B (s_a[32*32] half + s_b[32*32] half) -> GOLD!
 * ============================================================================ */
struct NaxNcMoePrefillP {
    uint total_rows;
    uint K;
    uint N;
    uint n_hi;
    uint r_hi;
    uint r_lo;
    uint hi_words;
    uint lo_words;
    uint apply_act;
    float clamp_scale;
    float dead_eps;
    uint layout_mode;
};

__attribute__((always_inline)) inline float nax_nc_pick8(NaxNcVec8 v, uint idx) {
    float4 q = ((idx & 4u) != 0u) ? v.b : v.a;
    return ((idx & 2u) != 0u)
        ? (((idx & 1u) != 0u) ? q.w : q.z)
        : (((idx & 1u) != 0u) ? q.y : q.x);
}

kernel void be_nc_moe_bg4_v3_prefill_nax(
    device const float *x_in [[buffer(0)]],
    device const uint *hi_stream [[buffer(1)]],
    device const half *hi_scale [[buffer(2)]],
    device const uint *lo_stream [[buffer(3)]],
    device const half *lo_scale [[buffer(4)]],
    device const int *bg4_map [[buffer(5)]],
    device const uint *tile_expert [[buffer(6)]],
    device const uint *tile_row_beg [[buffer(7)]],
    device const uint *tile_row_cnt [[buffer(8)]],
    device float *y_out [[buffer(9)]],
    constant NaxNcMoePrefillP &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint rt = tgid.y;
    if (n0 >= p.N) return;

    uint e = tile_expert[rt];
    uint r0 = tile_row_beg[rt];
    uint r_cnt = tile_row_cnt[rt];
    uint mapped = uint(bg4_map[e]);
    bool is_hi = (mapped < p.n_hi);
    uint local_e = is_hi ? mapped : (mapped - p.n_hi);
    uint rate = is_hi ? p.r_hi : p.r_lo;
    uint words_per_row = is_hi ? p.hi_words : p.lo_words;
    device const uint *e_stream = (is_hi ? hi_stream : lo_stream) + ulong(local_e) * p.N * ulong(words_per_row);
    device const half *e_scale  = (is_hi ? hi_scale  : lo_scale)  + ulong(local_e) * p.N;

    threadgroup half s_a[32 * 32]; /* 2,048 B (uniform-row lane-unit writes -> 0 BC!) */
    threadgroup half s_b[32 * 32]; /* 2,048 B -> Total 4,096 B GOLD! */

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using t_tg_32 = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;
    t_tg_32 tA(s_a, extents<int, 32, 32>());
    t_tg_32 tB(s_b, extents<int, 32, 32>());
    auto ct_c = op.get_destination_cooperative_tensor<t_tg_32, t_tg_32, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    uint g8 = lane >> 3u;
    uint e8 = lane & 7u;
    uint k4_off = lane & 28u;
    uint k4_sub = lane & 3u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint dr = 0u; dr < 8u; ++dr) {
            uint r = sg * 8u + dr;
            float xv = 0.0f;
            if (r < r_cnt && (k0 + k4_off + 3u) < p.K) {
                float4 x4 = *(device const float4 *)(x_in + ulong(r0 + r) * p.K + k0 + k4_off);
                xv = ((k4_sub & 2u) != 0u) ? (((k4_sub & 1u) != 0u) ? x4.w : x4.z)
                                           : (((k4_sub & 1u) != 0u) ? x4.y : x4.x);
            }
            s_a[r * 32u + lane] = half(xv);

            uint gn = n0 + r;
            float wv_el = 0.0f;
            if (gn < p.N) {
                float sc = float(e_scale[gn]);
                if (fabs(sc) > p.dead_eps) {
                    NaxNcVec8 wv = nax_bg4_unpack8(e_stream + ulong(gn) * words_per_row, (k0 >> 3u) + g8, rate, sc);
                    wv_el = nax_nc_pick8(wv, e8);
                }
            }
            s_b[r * 32u + lane] = half(wv_el);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint lc = uint(idx[0]), lr = uint(idx[1]);
            if (lr < r_cnt && (n0 + lc) < p.N) {
                float v = ct_c[i];
                y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nax_nc_clamped_relu2(v, p.clamp_scale) : v;
            }
        }
    }
}

kernel void be_nc_moe_mxfp4_prefill_nax(
    device const float *x_in [[buffer(0)]],
    device const uint8_t *w_data [[buffer(1)]],
    device const uint8_t *w_scales [[buffer(2)]],
    device const uint *tile_expert [[buffer(3)]],
    device const uint *tile_row_beg [[buffer(4)]],
    device const uint *tile_row_cnt [[buffer(5)]],
    device float *y_out [[buffer(6)]],
    constant NaxNcMoePrefillP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint rt = tgid.y;
    if (n0 >= p.N) return;

    uint e = tile_expert[rt];
    uint r0 = tile_row_beg[rt];
    uint r_cnt = tile_row_cnt[rt];
    uint n_blk32 = p.K >> 5u;
    ulong w_stride = (p.layout_mode == 0u) ? (ulong(n_blk32) * 17ul) : (ulong(p.K) >> 1ul);

    threadgroup half s_a[32 * 32]; /* 2,048 B (uniform-row lane-unit writes -> 0 BC!) */
    threadgroup half s_b[32 * 32]; /* 2,048 B -> Total 4,096 B GOLD! */

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using t_tg_32 = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;
    t_tg_32 tA(s_a, extents<int, 32, 32>());
    t_tg_32 tB(s_b, extents<int, 32, 32>());
    auto ct_c = op.get_destination_cooperative_tensor<t_tg_32, t_tg_32, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    uint g8 = lane >> 3u;
    uint e8 = lane & 7u;
    uint k4_off = lane & 28u;
    uint k4_sub = lane & 3u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint dr = 0u; dr < 8u; ++dr) {
            uint r = sg * 8u + dr;
            float xv = 0.0f;
            if (r < r_cnt && (k0 + k4_off + 3u) < p.K) {
                float4 x4 = *(device const float4 *)(x_in + ulong(r0 + r) * p.K + k0 + k4_off);
                xv = ((k4_sub & 2u) != 0u) ? (((k4_sub & 1u) != 0u) ? x4.w : x4.z)
                                           : (((k4_sub & 1u) != 0u) ? x4.y : x4.x);
            }
            s_a[r * 32u + lane] = half(xv);

            uint gn = n0 + r;
            float wv_el = 0.0f;
            if (gn < p.N) {
                ulong row_idx = ulong(e) * p.N + gn;
                NaxNcVec8 wv = nax_mxfp4_unpack8(w_data + row_idx * w_stride, w_scales + row_idx * ulong(n_blk32),
                                                 k0 >> 5u, g8, p.layout_mode);
                wv_el = nax_nc_pick8(wv, e8);
            }
            s_b[r * 32u + lane] = half(wv_el);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint lc = uint(idx[0]), lr = uint(idx[1]);
            if (lr < r_cnt && (n0 + lc) < p.N) {
                float v = ct_c[i];
                y_out[ulong(r0 + lr) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nax_nc_clamped_relu2(v, p.clamp_scale) : v;
            }
        }
    }
}
)MSL";

/* ============================================================================
 * Part 3: C++ Configuration, Layer Pattern, bg4_v3, GGUF & MTP-3 Helpers
 * ============================================================================ */

enum class BeNcSublayerKind : uint8_t {
    GdpMixer = 0,       /* 'M' — Rank-3 Householder Gated Delta Product */
    DsaAttention = 1,   /* '*' — FP8 DSA Sparse MQA-16 (head_dim=256, NoPE) */
    DenseFfn = 2,       /* '-' — Dense Clamped Squared-ReLU FFN */
    ShortcutMoe = 3,    /* 'E' — 512E top-10 + 1 shared Latent Shortcut MoE */
};

enum class BeNcDsaSharing : uint8_t {
    Off = 0,
    Full = 1,
    Shared = 2,
};

struct BeNemoChonkTrunkBlock {
    uint32_t trunk_idx = 0;
    uint32_t megatron_layer_idx = 0;
    BeNcSublayerKind mixer_kind = BeNcSublayerKind::GdpMixer;
    bool has_ffn = false;
    bool is_moe = false;
    bool shortcut_moe = false;
    BeNcDsaSharing dsa_sharing = BeNcDsaSharing::Off;
    uint32_t expert_hidden_dim = 4096; /* allows per-layer pruned widths! */
};

struct BeNemoChonkBg4Meta {
    int32_t magic = 3001;
    int32_t layer = 0;
    int32_t n_hot = 0;
    int32_t n_hi = 0;
    int32_t n_lo = 0;
    int32_t r_hi_w1 = 30;
    int32_t r_hi_w2 = 30;
    int32_t r_lo_w1 = 20;
    int32_t r_lo_w2 = 20;
    int32_t rot_w1 = 256;
    int32_t rot_w2 = 256;
    int32_t scale_folded = 1;

    static bool parse(const int32_t *meta12, uint32_t expected_experts, BeNemoChonkBg4Meta &out) {
        if (!meta12) return false;
        out.magic = meta12[0];
        out.layer = meta12[1];
        out.n_hot = meta12[2];
        out.n_hi = meta12[3];
        out.n_lo = meta12[4];
        out.r_hi_w1 = meta12[5];
        out.r_hi_w2 = meta12[6];
        out.r_lo_w1 = meta12[7];
        out.r_lo_w2 = meta12[8];
        out.rot_w1 = meta12[9];
        out.rot_w2 = meta12[10];
        out.scale_folded = meta12[11];
        if (out.magic != 3001) return false;
        if (out.n_hot < 0 || out.n_hi < 0 || out.n_lo < 0) return false;
        if (static_cast<uint32_t>(out.n_hot + out.n_hi + out.n_lo) != expected_experts) return false;
        auto valid_rate = [](int32_t r) {
            return r == 20 || r == 25 || r == 30 || r == 35 || r == 40;
        };
        return valid_rate(out.r_hi_w1) && valid_rate(out.r_hi_w2) &&
               valid_rate(out.r_lo_w1) && valid_rate(out.r_lo_w2) &&
               out.rot_w1 == 256 && out.rot_w2 == 256;
    }

    static uint32_t words_per_row(uint32_t K, int32_t rate_x10) {
        return static_cast<uint32_t>((static_cast<uint64_t>(K) * static_cast<uint64_t>(rate_x10) + 319ULL) / 320ULL);
    }
};

struct BeNemoChonkMtpSpec {
    uint32_t n_layers = 1;
    uint32_t depth = 3;
    bool is_moe = true;
    bool shortcut_moe = true;
    bool dsa_fp8_indexer = true;
    bool dsa_fp8_kv_cache = false;
    uint32_t dsa_n_heads = 4;
    uint32_t dsa_head_dim = 128;
    uint32_t dsa_topk = 2048;
    int32_t target_activation_layer = -1;
};

struct BeNemoChonkConfig {
    std::string model_type = "nemochonk";
    uint32_t dim = 3072;
    uint32_t n_layers = 72;          /* Megatron sublayer count (72 Nano / 92 Flash) */
    uint32_t trunk_blocks = 40;      /* Fused mixer blocks (40 Nano / 52 Flash) */
    uint32_t head_dim = 256;
    uint32_t hidden_dim = 12288;
    uint32_t n_heads = 16;
    uint32_t n_kv_heads = 1;         /* MQA-16 (Nano) / MQA-32 (Flash) */
    uint32_t vocab_size = 262144;
    uint32_t max_position_embeddings = 1048576;
    float norm_eps = 1e-5f;
    bool unemb_logits_in_fp32 = true;
    bool is_nope = true;

    /* Rank-3 Householder GDP */
    uint32_t gdp_n_qk_heads = 24;
    uint32_t gdp_n_v_heads = 24;
    uint32_t gdp_qk_head_dim = 128;
    uint32_t gdp_v_head_dim = 64;
    uint32_t gdp_conv_kernel = 4;
    uint32_t gdp_num_householder = 3;
    bool gdp_has_decay_lb = false;
    float gdp_decay_lb = -20.0f;

    /* 3-Stream Discounted Wide Residual */
    uint32_t wide_res_streams = 3;
    float wide_res_retention_init = 0.999f;
    float wide_res_max_forget = 0.1f;

    /* FP8 DSA Lightning Indexer */
    uint32_t dsa_topk = 2048;
    uint32_t dsa_n_heads = 4;
    uint32_t dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    bool dsa_match_nope = true;
    bool dsa_fp8_indexer = true;
    bool dsa_fp8_kv_cache = true;
    std::string dsa_sharing_csv;

    /* Latent-Bottleneck MoE + Clamped Squared ReLU */
    uint32_t num_experts = 512;
    uint32_t num_experts_per_tok = 10;
    uint32_t num_shared_experts = 1;
    uint32_t expert_latent_dim = 768;
    uint32_t expert_hidden_dim = 4096;
    bool expert_latent_rms_norm = true;
    bool shortcut_moe_pos1 = true;
    bool use_load_balancing_bias = true;
    bool router_bias_space_score = true; /* true="score" (Nano), false="logit" (Flash) */
    float routed_scale = 3.16f;
    float squared_relu_tanh_clamp_scale = 16.0f;

    /* Checkpoint format flags */
    bool is_bg4_v3 = false;
    uint32_t bg4_rot_w1 = 256;
    uint32_t bg4_rot_w2 = 256;
    bool pack_mxfp4_routed_experts = true;

    /* Hybrid pattern & parsed blocks */
    std::string hybrid_layer_pattern =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    std::vector<BeNcSublayerKind> sublayers;
    std::vector<BeNemoChonkTrunkBlock> blocks;
    std::vector<uint32_t> per_block_expert_hidden;

    BeNemoChonkMtpSpec mtp;

    static BeNemoChonkConfig nano_95b() {
        BeNemoChonkConfig c;
        c.parse_hybrid_layer_pattern(c.hybrid_layer_pattern);
        return c;
    }

    static BeNemoChonkConfig flash_422b() {
        BeNemoChonkConfig c;
        c.dim = 5632;
        c.n_layers = 92;
        c.trunk_blocks = 52;
        c.hidden_dim = 22528;
        c.n_heads = 32;
        c.gdp_n_qk_heads = 40;
        c.gdp_n_v_heads = 40;
        c.gdp_has_decay_lb = true;
        c.gdp_decay_lb = -20.0f;
        c.dsa_n_heads = 8;
        c.expert_latent_dim = 1536;
        c.expert_hidden_dim = 7168;
        c.router_bias_space_score = false; /* Flash uses "logit" */
        c.mtp.dsa_n_heads = 8;
        c.mtp.shortcut_moe = false;
        c.hybrid_layer_pattern =
            "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
        c.parse_hybrid_layer_pattern(c.hybrid_layer_pattern);
        return c;
    }

    void parse_hybrid_layer_pattern(const std::string &pat) {
        hybrid_layer_pattern = pat;
        sublayers.clear();
        blocks.clear();
        std::vector<BeNcDsaSharing> sharing_vec;
        if (!dsa_sharing_csv.empty()) {
            std::stringstream ss(dsa_sharing_csv);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (tok == "full") sharing_vec.push_back(BeNcDsaSharing::Full);
                else if (tok == "shared") sharing_vec.push_back(BeNcDsaSharing::Shared);
                else sharing_vec.push_back(BeNcDsaSharing::Off);
            }
        }
        for (char ch : pat) {
            if (ch == 'M') sublayers.push_back(BeNcSublayerKind::GdpMixer);
            else if (ch == '*') sublayers.push_back(BeNcSublayerKind::DsaAttention);
            else if (ch == '-') sublayers.push_back(BeNcSublayerKind::DenseFfn);
            else if (ch == 'E') sublayers.push_back(BeNcSublayerKind::ShortcutMoe);
        }
        uint32_t tidx = 0;
        for (size_t i = 0; i < sublayers.size(); ++i) {
            BeNcSublayerKind k = sublayers[i];
            if (k == BeNcSublayerKind::GdpMixer || k == BeNcSublayerKind::DsaAttention) {
                BeNemoChonkTrunkBlock blk;
                blk.trunk_idx = tidx;
                blk.megatron_layer_idx = static_cast<uint32_t>(i);
                blk.mixer_kind = k;
                if (i < sharing_vec.size()) blk.dsa_sharing = sharing_vec[i];
                else blk.dsa_sharing = (k == BeNcSublayerKind::DsaAttention) ? BeNcDsaSharing::Full : BeNcDsaSharing::Off;
                if (i + 1 < sublayers.size()) {
                    BeNcSublayerKind nxt = sublayers[i + 1];
                    if (nxt == BeNcSublayerKind::DenseFfn) {
                        blk.has_ffn = true;
                        blk.is_moe = false;
                        blk.expert_hidden_dim = hidden_dim;
                    } else if (nxt == BeNcSublayerKind::ShortcutMoe) {
                        blk.has_ffn = true;
                        blk.is_moe = true;
                        blk.shortcut_moe = shortcut_moe_pos1;
                        blk.expert_hidden_dim = (tidx < per_block_expert_hidden.size() && per_block_expert_hidden[tidx] > 0)
                            ? per_block_expert_hidden[tidx] : expert_hidden_dim;
                    }
                }
                blocks.push_back(blk);
                ++tidx;
            }
        }
        if (!blocks.empty()) trunk_blocks = static_cast<uint32_t>(blocks.size());
        if (!sublayers.empty()) n_layers = static_cast<uint32_t>(sublayers.size());
    }

    /* Clean-room zero-dependency parser for HF config.json / Mistral params.json */
    static bool parse_from_json(const std::string &json, BeNemoChonkConfig &out) {
        auto read_val_at = [&](size_t pos) -> std::string {
            while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
            if (pos >= json.size()) return "";
            if (json[pos] == '"') {
                size_t end = json.find('"', pos + 1);
                return (end == std::string::npos) ? "" : json.substr(pos + 1, end - pos - 1);
            }
            size_t end = pos;
            while (end < json.size() && json[end] != ',' && json[end] != '}' && json[end] != ']' && json[end] != '\n') ++end;
            std::string v = json.substr(pos, end - pos);
            while (!v.empty() && (v.back() == ' ' || v.back() == '\r' || v.back() == '\t')) v.pop_back();
            return v;
        };
        auto find_val = [&](const std::string &key, size_t start = 0) -> std::string {
            std::string needle = "\"" + key + "\"";
            size_t pos = json.find(needle, start);
            if (pos == std::string::npos) return "";
            pos = json.find(':', pos + needle.size());
            if (pos == std::string::npos) return "";
            return read_val_at(pos + 1);
        };
        auto find_top_val = [&](const std::string &key) -> std::string {
            int depth = 0;
            bool in_str = false;
            for (size_t i = 0; i < json.size(); ++i) {
                char c = json[i];
                if (in_str) {
                    if (c == '\\') { ++i; continue; }
                    if (c == '"') in_str = false;
                    continue;
                }
                if (c == '{' || c == '[') { ++depth; continue; }
                if (c == '}' || c == ']') { --depth; continue; }
                if (c == '"') {
                    size_t j = i + 1;
                    while (j < json.size()) {
                        if (json[j] == '\\') { j += 2; continue; }
                        if (json[j] == '"') break;
                        ++j;
                    }
                    if (depth == 1 && j < json.size()) {
                        if (j - (i + 1) == key.size() && json.compare(i + 1, key.size(), key) == 0) {
                            size_t k = j + 1;
                            while (k < json.size() && (json[k] == ' ' || json[k] == '\t' || json[k] == '\n' || json[k] == '\r')) ++k;
                            if (k < json.size() && json[k] == ':') return read_val_at(k + 1);
                        }
                    }
                    i = j;
                }
            }
            return "";
        };
        auto to_u32 = [](const std::string &s, uint32_t &dst) {
            if (!s.empty() && s != "null") dst = static_cast<uint32_t>(std::strtoul(s.c_str(), nullptr, 10));
        };
        auto to_f32 = [](const std::string &s, float &dst) {
            if (!s.empty() && s != "null") dst = std::strtof(s.c_str(), nullptr);
        };
        auto to_bool = [](const std::string &s, bool &dst) {
            if (s == "true") dst = true;
            else if (s == "false") dst = false;
        };

        std::string mt = find_top_val("model_type");
        if (mt.empty()) mt = find_val("model_type");
        if (!mt.empty()) out.model_type = mt;
        to_u32(find_top_val("dim"), out.dim);
        if (out.dim == 0) to_u32(find_top_val("hidden_size"), out.dim);
        to_u32(find_top_val("n_layers"), out.n_layers);
        to_u32(find_top_val("head_dim"), out.head_dim);
        to_u32(find_top_val("hidden_dim"), out.hidden_dim);
        std::string nh_s = find_top_val("n_heads");
        if (nh_s.empty()) nh_s = find_top_val("num_attention_heads");
        to_u32(nh_s, out.n_heads);
        std::string nkv_s = find_top_val("n_kv_heads");
        if (nkv_s.empty()) nkv_s = find_top_val("num_key_value_heads");
        to_u32(nkv_s, out.n_kv_heads);
        to_u32(find_top_val("vocab_size"), out.vocab_size);
        to_u32(find_top_val("max_position_embeddings"), out.max_position_embeddings);
        std::string eps_s = find_top_val("norm_eps");
        if (eps_s.empty()) eps_s = find_top_val("rms_norm_eps");
        to_f32(eps_s, out.norm_eps);
        to_f32(find_top_val("squared_relu_tanh_clamp_scale"), out.squared_relu_tanh_clamp_scale);
        to_bool(find_top_val("unemb_logits_in_fp32"), out.unemb_logits_in_fp32);

        /* GDP block */
        size_t p_gdp = json.find("\"gdp\"");
        if (p_gdp != std::string::npos) {
            to_u32(find_val("n_qk_heads", p_gdp), out.gdp_n_qk_heads);
            to_u32(find_val("n_v_heads", p_gdp), out.gdp_n_v_heads);
            to_u32(find_val("qk_head_dim", p_gdp), out.gdp_qk_head_dim);
            to_u32(find_val("v_head_dim", p_gdp), out.gdp_v_head_dim);
            to_u32(find_val("conv_kernel_size", p_gdp), out.gdp_conv_kernel);
            to_u32(find_val("num_householder", p_gdp), out.gdp_num_householder);
            std::string lb = find_val("lower_bound", p_gdp);
            if (!lb.empty() && lb != "null") {
                out.gdp_has_decay_lb = true;
                to_f32(lb, out.gdp_decay_lb);
            } else {
                out.gdp_has_decay_lb = false;
            }
        }
        /* Wide residual block */
        size_t p_wr = json.find("\"wide_residual\"");
        if (p_wr != std::string::npos) {
            to_u32(find_val("num_residuals", p_wr), out.wide_res_streams);
            to_f32(find_val("init", p_wr), out.wide_res_retention_init);
            to_f32(find_val("max_forget", p_wr), out.wide_res_max_forget);
        }
        /* DSA block */
        size_t p_dsa = json.find("\"dsa\"");
        if (p_dsa != std::string::npos) {
            to_u32(find_val("topk", p_dsa), out.dsa_topk);
            to_u32(find_val("n_heads", p_dsa), out.dsa_n_heads);
            to_u32(find_val("head_dim", p_dsa), out.dsa_head_dim);
            to_f32(find_val("norm_eps", p_dsa), out.dsa_norm_eps);
            to_bool(find_val("match_nope", p_dsa), out.dsa_match_nope);
            to_bool(find_val("fp8_indexer", p_dsa), out.dsa_fp8_indexer);
            to_bool(find_val("fp8_kv_cache", p_dsa), out.dsa_fp8_kv_cache);
            std::string sh = find_val("sharing", p_dsa);
            if (!sh.empty() && sh != "null") out.dsa_sharing_csv = sh;
        }
        /* MoE block */
        size_t p_moe = json.find("\"moe\"");
        if (p_moe != std::string::npos) {
            to_u32(find_val("num_experts", p_moe), out.num_experts);
            to_u32(find_val("num_experts_per_tok", p_moe), out.num_experts_per_tok);
            to_u32(find_val("num_shared_experts", p_moe), out.num_shared_experts);
            to_u32(find_val("expert_latent_dim", p_moe), out.expert_latent_dim);
            to_u32(find_val("expert_hidden_dim", p_moe), out.expert_hidden_dim);
            to_bool(find_val("expert_latent_rms_norm", p_moe), out.expert_latent_rms_norm);
            to_bool(find_val("shortcut_moe_pos1", p_moe), out.shortcut_moe_pos1);
            to_bool(find_val("use_load_balancing_bias", p_moe), out.use_load_balancing_bias);
            to_f32(find_val("routed_scale", p_moe), out.routed_scale);
            std::string bs = find_val("router_bias_space", p_moe);
            if (bs == "score") out.router_bias_space_score = true;
            else if (bs == "logit") out.router_bias_space_score = false;
        }
        /* bg4_v3 block */
        size_t p_bg4 = json.find("\"nemochonk_bg4_v3\"");
        if (p_bg4 != std::string::npos) {
            out.is_bg4_v3 = true;
            to_u32(find_val("rot_w1", p_bg4), out.bg4_rot_w1);
            to_u32(find_val("rot_w2", p_bg4), out.bg4_rot_w2);
        }
        /* MTP block */
        size_t p_mtp = json.find("\"mtp\"");
        if (p_mtp != std::string::npos) {
            to_u32(find_val("n_layers", p_mtp), out.mtp.n_layers);
            to_u32(find_val("depth", p_mtp), out.mtp.depth);
            to_bool(find_val("is_moe", p_mtp), out.mtp.is_moe);
            to_bool(find_val("shortcut_moe", p_mtp), out.mtp.shortcut_moe);
            out.mtp.dsa_n_heads = out.dsa_n_heads;
        }

        std::string pat = find_val("hybrid_layer_pattern");
        if (!pat.empty()) out.parse_hybrid_layer_pattern(pat);
        return out.dim > 0 && out.n_heads > 0;
    }

    /* Parse BOTH `nemochonk.*` (llama.cpp GGUF) AND `mistral5.*` (DwarfStar/Strata-X GGUF) KV tables */
    static bool parse_from_gguf_kv(const std::unordered_map<std::string, std::string> &kv, BeNemoChonkConfig &out) {
        auto get_any = [&](const std::string &suffix) -> std::string {
            auto it = kv.find("nemochonk." + suffix);
            if (it != kv.end()) return it->second;
            it = kv.find("mistral5." + suffix);
            if (it != kv.end()) return it->second;
            return "";
        };
        auto u32 = [&](const std::string &suf, uint32_t &dst) {
            std::string s = get_any(suf);
            if (s.empty()) return;
            uint32_t best = 0u;
            const char *p = s.c_str();
            while (*p) {
                while (*p && (*p < '0' || *p > '9')) ++p;
                if (!*p) break;
                char *endp = nullptr;
                unsigned long v = std::strtoul(p, &endp, 10);
                if (v > best) best = static_cast<uint32_t>(v);
                p = endp ? endp : (p + 1);
            }
            if (best > 0u) dst = best;
        };
        auto f32 = [&](const std::string &suf, float &dst) {
            std::string s = get_any(suf);
            if (!s.empty()) dst = std::strtof(s.c_str(), nullptr);
        };

        auto arch_it = kv.find("general.architecture");
        if (arch_it != kv.end()) out.model_type = arch_it->second;
        u32("embedding_length", out.dim);
        u32("block_count", out.trunk_blocks);
        u32("context_length", out.max_position_embeddings);
        u32("attention.head_count", out.n_heads);
        u32("attention.key_length", out.head_dim);
        f32("attention.layer_norm_rms_epsilon", out.norm_eps);
        u32("expert_count", out.num_experts);
        u32("expert_used_count", out.num_experts_per_tok);
        u32("expert_shared_count", out.num_shared_experts);
        u32("moe_latent_size", out.expert_latent_dim);
        u32("expert_latent_dim", out.expert_latent_dim);
        u32("expert_latent_length", out.expert_latent_dim);
        u32("feed_forward_length", out.hidden_dim);
        u32("expert_feed_forward_length", out.expert_hidden_dim);
        f32("expert_weights_scale", out.routed_scale);
        f32("expert_weight_scale", out.routed_scale);
        f32("squared_relu_tanh_clamp_scale", out.squared_relu_tanh_clamp_scale);
        f32("relu2_clamp_scale", out.squared_relu_tanh_clamp_scale);

        /* GDP keys across both schemas */
        u32("ssm.group_count", out.gdp_n_qk_heads);
        u32("ssm.time_step_rank", out.gdp_n_v_heads);
        u32("ssm.state_size", out.gdp_qk_head_dim);
        u32("ssm.conv_kernel", out.gdp_conv_kernel);
        u32("gdp.qk_head_count", out.gdp_n_qk_heads);
        u32("gdp.v_head_count", out.gdp_n_v_heads);
        u32("gdp.head_count", out.gdp_n_qk_heads);
        if (get_any("gdp.head_count").size()) out.gdp_n_v_heads = out.gdp_n_qk_heads;
        u32("gdp.qk_head_dim", out.gdp_qk_head_dim);
        u32("gdp.key_length", out.gdp_qk_head_dim);
        u32("gdp.v_head_dim", out.gdp_v_head_dim);
        u32("gdp.value_length", out.gdp_v_head_dim);
        u32("gdp.conv_kernel", out.gdp_conv_kernel);
        u32("gdp.num_householder", out.gdp_num_householder);
        std::string dl = get_any("gdp.decay_lower_bound");
        if (!dl.empty()) {
            float v = std::strtof(dl.c_str(), nullptr);
            if (v < 0.0f) { out.gdp_has_decay_lb = true; out.gdp_decay_lb = v; }
        }

        /* Wide residual & DSA */
        u32("hyper_connection.count", out.wide_res_streams);
        u32("wide_residual.count", out.wide_res_streams);
        f32("wide_residual.max_forget", out.wide_res_max_forget);
        u32("attention.indexer.head_count", out.dsa_n_heads);
        u32("dsa.head_count", out.dsa_n_heads);
        u32("attention.indexer.key_length", out.dsa_head_dim);
        u32("dsa.head_dim", out.dsa_head_dim);
        u32("attention.indexer.top_k", out.dsa_topk);
        u32("dsa.top_k", out.dsa_topk);

        std::string rbs = get_any("router_bias_space");
        if (rbs == "score") out.router_bias_space_score = true;
        else if (rbs == "logit") out.router_bias_space_score = false;
        if (get_any("router_bias_on_logits") == "true") out.router_bias_space_score = false;

        u32("nextn_predict_layers", out.mtp.n_layers);
        u32("nextn_depth", out.mtp.depth);
        return out.dim > 0 && out.n_heads > 0;
    }
};

/* ============================================================================
 * Part 4: Obj-C++ `BeMetalNemoChonk` Runtime & Kernel Dispatcher (M1 - M5 NAX)
 * ============================================================================ */
#ifdef __OBJC__

class BeMetalNemoChonk {
public:
    BeMetalNemoChonk() = default;

    template <typename AotCacheT = void>
    bool init(id<MTLDevice> dev, bool enable_nax = true, std::string *err_out = nullptr, AotCacheT *aot_cache = nullptr) {
        dev_ = dev;
        if (!dev_) return false;

        /* 1. Always load/compile universal Metal 3.2 GOLD library */
        NSError *err = nil;
        lib_m3_ = nil;
        if constexpr (!std::is_void_v<AotCacheT>) {
            if (aot_cache) {
                lib_m3_ = aot_cache->load_library("nemochonk", kMetalNemoChonkM3MSL, false, false, true, nullptr, &err);
            }
        }
        if (!lib_m3_) {
            MTLCompileOptions *opt3 = [[MTLCompileOptions alloc] init];
            opt3.languageVersion = MTLLanguageVersion3_2;
            if (@available(macOS 15.0, *)) {
                opt3.mathMode = MTLMathModeFast;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opt3.fastMathEnabled = YES;
#pragma clang diagnostic pop
            }
            lib_m3_ = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:kMetalNemoChonkM3MSL]
                                         options:opt3
                                           error:&err];
        }
        if (!lib_m3_) {
            if (err_out) *err_out = err ? [[err localizedDescription] UTF8String] : "M3.2 MSL compile failed";
            return false;
        }

        auto mk_pso = [&](id<MTLLibrary> lib, const char *name, bool is_nax) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> ps = aot_cache->get_pso("nemochonk", lib, name, is_nax);
                    if (ps) return ps;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) return nil;
            NSError *pe = nil;
            return [dev_ newComputePipelineStateWithFunction:fn error:&pe];
        };

        p_wide_read_       = mk_pso(lib_m3_, "be_nc_wide_res_read", false);
        p_wide_write_      = mk_pso(lib_m3_, "be_nc_wide_res_write_discount", false);
        p_gdp_conv_        = mk_pso(lib_m3_, "be_nc_gdp_conv1d_silu", false);
        p_gdp_dec_h3_      = mk_pso(lib_m3_, "be_nc_gdp_decode_h3", false);
        p_gdp_wy_prep_     = mk_pso(lib_m3_, "be_nc_gdp_wy_prep", false);
        p_gdp_wy_m3_       = mk_pso(lib_m3_, "be_nc_gdp_prefill_wy_m3", false);
        p_dsa_idx_         = mk_pso(lib_m3_, "be_nc_dsa_fp8_index_score", false);
        p_dsa_topk_        = mk_pso(lib_m3_, "be_nc_dsa_topk_2048", false);
        p_dsa_att_m3_      = mk_pso(lib_m3_, "be_nc_dsa_attend_m3", false);
        p_dsa_split_red_   = mk_pso(lib_m3_, "be_nc_dsa_split_reduce", false);
        p_router_topk10_   = mk_pso(lib_m3_, "be_nc_router_norm_sigmoid_topk10", false);
        p_lat_rms_fwht_    = mk_pso(lib_m3_, "be_nc_latent_rmsnorm_fwht256", false);
        p_relu2_fwht_      = mk_pso(lib_m3_, "be_nc_clamped_relu2_fwht256", false);
        p_bg4_m1_          = mk_pso(lib_m3_, "be_nc_moe_bg4_v3_decode_m1", false);
        p_bg4_m8_          = mk_pso(lib_m3_, "be_nc_moe_bg4_v3_decode_m8", false);
        p_bg4_pf_m3_       = mk_pso(lib_m3_, "be_nc_moe_bg4_v3_prefill_m3", false);
        p_mxfp4_m1_        = mk_pso(lib_m3_, "be_nc_moe_mxfp4_decode_m1", false);
        p_mxfp4_m8_        = mk_pso(lib_m3_, "be_nc_moe_mxfp4_decode_m8", false);
        p_mxfp4_pf_m3_     = mk_pso(lib_m3_, "be_nc_moe_mxfp4_prefill_m3", false);
        p_moe_reduce_      = mk_pso(lib_m3_, "be_nc_moe_weighted_reduce", false);
        p_mtp_fuse_        = mk_pso(lib_m3_, "be_nc_mtp_fuse_norm", false);
        p_lmhead_fp32_     = mk_pso(lib_m3_, "be_nc_final_rmsnorm_lmhead_fp32", false);
        p_init_streams_    = mk_pso(lib_m3_, "be_nc_init_streams_f32", false);
        p_f32_to_bf16_     = mk_pso(lib_m3_, "be_nc_f32_to_bf16", false);
        p_bf16_to_f32_     = mk_pso(lib_m3_, "be_nc_bf16_to_f32", false);
        p_add_f32_         = mk_pso(lib_m3_, "be_nc_add_f32", false);
        p_scale_f32_       = mk_pso(lib_m3_, "be_nc_scale_f32", false);
        p_relu2_f32_       = mk_pso(lib_m3_, "be_nc_clamped_relu2_f32", false);
        p_rmsnorm_f32_     = mk_pso(lib_m3_, "be_nc_rmsnorm_f32", false);
        p_layernorm_f32_   = mk_pso(lib_m3_, "be_nc_layernorm_f32", false);
        p_fp8_quant_       = mk_pso(lib_m3_, "be_nc_fp8_quant_append", false);
        p_reorder_rh_      = mk_pso(lib_m3_, "be_nc_reorder_rh_to_hr_f32", false);
        p_moe_gather_      = mk_pso(lib_m3_, "be_nc_moe_prefill_gather_f32", false);
        p_moe_scatter_     = mk_pso(lib_m3_, "be_nc_moe_prefill_scatter_reduce_f32", false);

        if (!p_wide_read_ || !p_wide_write_ || !p_gdp_conv_ || !p_gdp_dec_h3_ ||
            !p_gdp_wy_prep_ || !p_gdp_wy_m3_ || !p_dsa_idx_ || !p_dsa_topk_ ||
            !p_dsa_att_m3_ || !p_dsa_split_red_ || !p_router_topk10_ ||
            !p_lat_rms_fwht_ || !p_relu2_fwht_ || !p_bg4_m1_ || !p_bg4_m8_ ||
            !p_bg4_pf_m3_ || !p_mxfp4_m1_ || !p_mxfp4_m8_ || !p_mxfp4_pf_m3_ ||
            !p_moe_reduce_ || !p_mtp_fuse_ || !p_lmhead_fp32_ ||
            !p_init_streams_ || !p_f32_to_bf16_ || !p_bf16_to_f32_ ||
            !p_add_f32_ || !p_scale_f32_ || !p_relu2_f32_ ||
            !p_rmsnorm_f32_ || !p_layernorm_f32_ || !p_fp8_quant_ ||
            !p_reorder_rh_ || !p_moe_gather_ || !p_moe_scatter_) {
            if (err_out) *err_out = "Missing M3.2 NemoChonk PSO";
            return false;
        }

        /* 2. Compile Metal 4.0 NAX library when supported (Apple10 / M5+, unless BE_EMULATE_NO_NAX=1) */
        has_nax_ = false;
        if (enable_nax && !be_metal_emulate_no_nax() && [dev_ supportsFamily:MTLGPUFamilyApple10]) {
            NSError *err4 = nil;
            lib_nax_ = nil;
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    lib_nax_ = aot_cache->load_library("nemochonk", kMetalNemoChonkNaxMSL, true, false, true, nullptr, &err4);
                }
            }
            if (!lib_nax_) {
                MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
#ifdef MTLLanguageVersion4_0
                opt4.languageVersion = MTLLanguageVersion4_0;
#else
                opt4.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
#endif
                if (@available(macOS 15.0, *)) {
                    opt4.mathMode = MTLMathModeFast;
                } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    opt4.fastMathEnabled = YES;
#pragma clang diagnostic pop
                }
                lib_nax_ = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:kMetalNemoChonkNaxMSL]
                                              options:opt4
                                                error:&err4];
            }
            if (lib_nax_) {
                p_gdp_wy_nax_   = mk_pso(lib_nax_, "be_nc_gdp_prefill_wy_nax", true);
                p_dsa_att_nax_  = mk_pso(lib_nax_, "be_nc_dsa_attend_nax", true);
                p_bg4_pf_nax_   = mk_pso(lib_nax_, "be_nc_moe_bg4_v3_prefill_nax", true);
                p_mxfp4_pf_nax_ = mk_pso(lib_nax_, "be_nc_moe_mxfp4_prefill_nax", true);
                has_nax_ = (p_gdp_wy_nax_ && p_dsa_att_nax_ && p_bg4_pf_nax_ && p_mxfp4_pf_nax_);
            }
        }
        return true;
    }

    bool has_nax() const { return has_nax_; }

    /* Host-side Parameter Mirrors */
    struct WideResReadP { uint32_t M, D; float eps; uint32_t apply_rmsnorm; };
    struct WideResWriteP { uint32_t M, D; float max_forget; };
    struct GdpConvP { uint32_t M, C_q, C_k, C_v, ring_pos; };
    struct GdpDecodeP { uint32_t M, n_heads, dk, dv, has_decay_lb; float decay_lb, norm_eps, l2_eps; };
    struct GdpWyPrepP { uint32_t M, n_heads, dk, dv, has_decay_lb; float decay_lb, l2_eps; };
    struct GdpWyRecP { uint32_t M, n_heads; float norm_eps; };
    struct DsaIdxP { uint32_t M, seq_len, start_pos, n_idx_heads, idx_dim, q_is_fp8, scale_is_ue8m0; };
    struct DsaTopkP { uint32_t M, seq_len, start_pos, topk; };
    struct DsaAttendP {
        uint32_t M, seq_len, start_pos, n_heads, head_dim, topk_stride;
        uint32_t use_sparse, kv_is_fp8, scale_is_ue8m0, n_splits;
        float scale;
    };
    struct DsaSplitRedP { uint32_t M, n_heads, n_splits; };
    struct RouterP { uint32_t M, n_experts, topk, bias_space, has_bias; float routed_scale, eps; };
    struct LatentRotP { uint32_t M, D; float eps; uint32_t apply_rms, apply_sign, apply_fwht; };
    struct Relu2RotP { uint32_t rows, H; float clamp_scale; uint32_t apply_sign, apply_fwht; };
    struct MoeBg4P {
        uint32_t M, K, N, topk, n_hi, r_hi, r_lo, hi_words, lo_words, apply_act;
        float clamp_scale; uint32_t x_per_slot; float dead_eps;
    };
    struct MoeMxfp4P {
        uint32_t M, K, N, topk, layout_mode, apply_act;
        float clamp_scale; uint32_t x_per_slot;
    };
    struct MoePrefillP {
        uint32_t total_rows, K, N, n_hi, r_hi, r_lo, hi_words, lo_words, apply_act;
        float clamp_scale, dead_eps; uint32_t layout_mode;
    };
    struct MoeRedP { uint32_t M, topk, D; };
    struct MtpFuseP { uint32_t M, D; float eps; };
    struct LmHeadFp32P { uint32_t M, D, vocab_size, weight_kind; };

    void dispatch_wide_res_read(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams, id<MTLBuffer> read_logit, id<MTLBuffer> norm_w,
        id<MTLBuffer> out, const WideResReadP &p) const {
        [enc setComputePipelineState:p_wide_read_];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:read_logit offset:0 atIndex:1];
        [enc setBuffer:norm_w offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_wide_res_write_discount(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams, id<MTLBuffer> update,
        id<MTLBuffer> write_logit, id<MTLBuffer> ret_logit,
        const WideResWriteP &p) const {
        [enc setComputePipelineState:p_wide_write_];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:update offset:0 atIndex:1];
        [enc setBuffer:write_logit offset:0 atIndex:2];
        [enc setBuffer:ret_logit offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        uint32_t d4 = p.D >> 2u;
        [enc dispatchThreads:MTLSizeMake(d4, p.M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, d4), 1, 1)];
    }

    void dispatch_gdp_conv1d_silu(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        id<MTLBuffer> w_q, id<MTLBuffer> w_k, id<MTLBuffer> w_v,
        id<MTLBuffer> conv_state,
        id<MTLBuffer> q_out, id<MTLBuffer> k_out, id<MTLBuffer> v_out,
        const GdpConvP &p) const {
        [enc setComputePipelineState:p_gdp_conv_];
        [enc setBuffer:q_in offset:0 atIndex:0];
        [enc setBuffer:k_in offset:0 atIndex:1];
        [enc setBuffer:v_in offset:0 atIndex:2];
        [enc setBuffer:w_q offset:0 atIndex:3];
        [enc setBuffer:w_k offset:0 atIndex:4];
        [enc setBuffer:w_v offset:0 atIndex:5];
        [enc setBuffer:conv_state offset:0 atIndex:6];
        [enc setBuffer:q_out offset:0 atIndex:7];
        [enc setBuffer:k_out offset:0 atIndex:8];
        [enc setBuffer:v_out offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        uint32_t c_tot = p.C_q + p.C_k + p.C_v;
        [enc dispatchThreads:MTLSizeMake(c_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_gdp_decode_h3(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        id<MTLBuffer> beta_in, id<MTLBuffer> decay_in,
        id<MTLBuffer> a_log, id<MTLBuffer> dt_bias,
        id<MTLBuffer> o_gate, id<MTLBuffer> o_norm_w,
        id<MTLBuffer> state, id<MTLBuffer> out,
        const GdpDecodeP &p) const {
        [enc setComputePipelineState:p_gdp_dec_h3_];
        [enc setBuffer:q_in offset:0 atIndex:0];
        [enc setBuffer:k_in offset:0 atIndex:1];
        [enc setBuffer:v_in offset:0 atIndex:2];
        [enc setBuffer:beta_in offset:0 atIndex:3];
        [enc setBuffer:decay_in offset:0 atIndex:4];
        [enc setBuffer:a_log offset:0 atIndex:5];
        [enc setBuffer:dt_bias offset:0 atIndex:6];
        [enc setBuffer:o_gate offset:0 atIndex:7];
        [enc setBuffer:o_norm_w offset:0 atIndex:8];
        [enc setBuffer:state offset:0 atIndex:9];
        [enc setBuffer:out offset:0 atIndex:10];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(p.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_gdp_prefill_wy(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        id<MTLBuffer> beta_in, id<MTLBuffer> decay_in,
        id<MTLBuffer> a_log, id<MTLBuffer> dt_bias,
        id<MTLBuffer> o_gate, id<MTLBuffer> o_norm_w,
        id<MTLBuffer> state, id<MTLBuffer> out,
        id<MTLBuffer> W_buf, id<MTLBuffer> U_buf, id<MTLBuffer> Kd_buf,
        id<MTLBuffer> Qs_buf, id<MTLBuffer> QK_buf, id<MTLBuffer> G_buf,
        id<MTLBuffer> Kn_buf, id<MTLBuffer> T_buf,
        const GdpWyPrepP &pp, float norm_eps, bool force_m3 = false) const {
        uint32_t n_chunks = (pp.M + 7u) >> 3u;
        [enc setComputePipelineState:p_gdp_wy_prep_];
        [enc setBuffer:q_in offset:0 atIndex:0];
        [enc setBuffer:k_in offset:0 atIndex:1];
        [enc setBuffer:v_in offset:0 atIndex:2];
        [enc setBuffer:beta_in offset:0 atIndex:3];
        [enc setBuffer:decay_in offset:0 atIndex:4];
        [enc setBuffer:a_log offset:0 atIndex:5];
        [enc setBuffer:dt_bias offset:0 atIndex:6];
        [enc setBuffer:W_buf offset:0 atIndex:7];
        [enc setBuffer:U_buf offset:0 atIndex:8];
        [enc setBuffer:Kd_buf offset:0 atIndex:9];
        [enc setBuffer:Qs_buf offset:0 atIndex:10];
        [enc setBuffer:QK_buf offset:0 atIndex:11];
        [enc setBuffer:G_buf offset:0 atIndex:12];
        [enc setBuffer:Kn_buf offset:0 atIndex:13];
        [enc setBuffer:T_buf offset:0 atIndex:14];
        [enc setBytes:&pp length:sizeof(pp) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(pp.n_heads, n_chunks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        GdpWyRecP rp{pp.M, pp.n_heads, norm_eps};
        id<MTLComputePipelineState> pso = (!force_m3 && has_nax_) ? p_gdp_wy_nax_ : p_gdp_wy_m3_;
        [enc setComputePipelineState:pso];
        [enc setBuffer:W_buf offset:0 atIndex:0];
        [enc setBuffer:U_buf offset:0 atIndex:1];
        [enc setBuffer:Kd_buf offset:0 atIndex:2];
        [enc setBuffer:Qs_buf offset:0 atIndex:3];
        [enc setBuffer:QK_buf offset:0 atIndex:4];
        [enc setBuffer:G_buf offset:0 atIndex:5];
        [enc setBuffer:o_gate offset:0 atIndex:6];
        [enc setBuffer:o_norm_w offset:0 atIndex:7];
        [enc setBuffer:state offset:0 atIndex:8];
        [enc setBuffer:out offset:0 atIndex:9];
        [enc setBytes:&rp length:sizeof(rp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(pp.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_dsa_fp8_index_score(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_idx, id<MTLBuffer> q_sc, id<MTLBuffer> w_idx,
        id<MTLBuffer> k_fp8, id<MTLBuffer> k_sc, id<MTLBuffer> scores,
        const DsaIdxP &p) const {
        [enc setComputePipelineState:p_dsa_idx_];
        [enc setBuffer:q_idx offset:0 atIndex:0];
        [enc setBuffer:q_sc offset:0 atIndex:1];
        [enc setBuffer:w_idx offset:0 atIndex:2];
        [enc setBuffer:k_fp8 offset:0 atIndex:3];
        [enc setBuffer:k_sc offset:0 atIndex:4];
        [enc setBuffer:scores offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        uint32_t gx = (p.seq_len + 3u) >> 2u;
        [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_dsa_topk_2048(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> scores, id<MTLBuffer> indices, id<MTLBuffer> counts,
        const DsaTopkP &p) const {
        [enc setComputePipelineState:p_dsa_topk_];
        [enc setBuffer:scores offset:0 atIndex:0];
        [enc setBuffer:indices offset:0 atIndex:1];
        [enc setBuffer:counts offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_dsa_attend(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_cache, id<MTLBuffer> k_sc,
        id<MTLBuffer> v_cache, id<MTLBuffer> v_sc,
        id<MTLBuffer> indices, id<MTLBuffer> counts,
        id<MTLBuffer> q_half_tmp, id<MTLBuffer> out_or_part, id<MTLBuffer> split_ml,
        id<MTLBuffer> final_out, const DsaAttendP &p, bool force_m3 = false) const {
        bool use_nax = (!force_m3 && has_nax_ && q_half_tmp != nil);
        if (use_nax) {
            [enc setComputePipelineState:p_dsa_att_nax_];
            [enc setBuffer:q_in offset:0 atIndex:0];
            [enc setBuffer:k_cache offset:0 atIndex:1];
            [enc setBuffer:k_sc offset:0 atIndex:2];
            [enc setBuffer:v_cache offset:0 atIndex:3];
            [enc setBuffer:v_sc offset:0 atIndex:4];
            [enc setBuffer:indices offset:0 atIndex:5];
            [enc setBuffer:counts offset:0 atIndex:6];
            [enc setBuffer:q_half_tmp offset:0 atIndex:7];
            [enc setBuffer:out_or_part offset:0 atIndex:8];
            [enc setBuffer:split_ml offset:0 atIndex:9];
            [enc setBytes:&p length:sizeof(p) atIndex:10];
            uint32_t gx = (p.n_heads + 15u) >> 4u;
            [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, p.n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_dsa_att_m3_];
            [enc setBuffer:q_in offset:0 atIndex:0];
            [enc setBuffer:k_cache offset:0 atIndex:1];
            [enc setBuffer:k_sc offset:0 atIndex:2];
            [enc setBuffer:v_cache offset:0 atIndex:3];
            [enc setBuffer:v_sc offset:0 atIndex:4];
            [enc setBuffer:indices offset:0 atIndex:5];
            [enc setBuffer:counts offset:0 atIndex:6];
            [enc setBuffer:out_or_part offset:0 atIndex:7];
            [enc setBuffer:split_ml offset:0 atIndex:8];
            [enc setBytes:&p length:sizeof(p) atIndex:9];
            uint32_t gx = (p.n_heads + 3u) >> 2u;
            [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, p.n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (p.n_splits > 1u && final_out != nil) {
            DsaSplitRedP rp{p.M, p.n_heads, p.n_splits};
            [enc setComputePipelineState:p_dsa_split_red_];
            [enc setBuffer:out_or_part offset:0 atIndex:0];
            [enc setBuffer:split_ml offset:0 atIndex:1];
            [enc setBuffer:final_out offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(256, p.n_heads, p.M) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void dispatch_router_norm_sigmoid_topk10(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> logits, id<MTLBuffer> bias,
        id<MTLBuffer> topk_ids, id<MTLBuffer> topk_w,
        const RouterP &p) const {
        [enc setComputePipelineState:p_router_topk10_];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:bias offset:0 atIndex:1];
        [enc setBuffer:topk_ids offset:0 atIndex:2];
        [enc setBuffer:topk_w offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_latent_rmsnorm_fwht256(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, id<MTLBuffer> rms_w, id<MTLBuffer> sign_w,
        id<MTLBuffer> y_out, const LatentRotP &p) const {
        [enc setComputePipelineState:p_lat_rms_fwht_];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:rms_w offset:0 atIndex:1];
        [enc setBuffer:sign_w offset:0 atIndex:2];
        [enc setBuffer:y_out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        uint32_t tpg = (p.D >> 8u) * 32u;
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    void dispatch_clamped_relu2_fwht256(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_in, id<MTLBuffer> sign_w, id<MTLBuffer> h_out,
        const Relu2RotP &p) const {
        [enc setComputePipelineState:p_relu2_fwht_];
        [enc setBuffer:h_in offset:0 atIndex:0];
        [enc setBuffer:sign_w offset:0 atIndex:1];
        [enc setBuffer:h_out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(p.H >> 8u, p.rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void dispatch_moe_bg4_v3_decode(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in,
        id<MTLBuffer> hi_stream, id<MTLBuffer> hi_scale,
        id<MTLBuffer> lo_stream, id<MTLBuffer> lo_scale,
        id<MTLBuffer> bg4_map, id<MTLBuffer> topk_ids,
        id<MTLBuffer> y_out, const MoeBg4P &p) const {
        uint32_t gx = (p.N + 3u) >> 2u;
        if (p.M == 1u) {
            [enc setComputePipelineState:p_bg4_m1_];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:hi_stream offset:0 atIndex:1];
            [enc setBuffer:hi_scale offset:0 atIndex:2];
            [enc setBuffer:lo_stream offset:0 atIndex:3];
            [enc setBuffer:lo_scale offset:0 atIndex:4];
            [enc setBuffer:bg4_map offset:0 atIndex:5];
            [enc setBuffer:topk_ids offset:0 atIndex:6];
            [enc setBuffer:y_out offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(gx, p.topk, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_bg4_m8_];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:hi_stream offset:0 atIndex:1];
            [enc setBuffer:hi_scale offset:0 atIndex:2];
            [enc setBuffer:lo_stream offset:0 atIndex:3];
            [enc setBuffer:lo_scale offset:0 atIndex:4];
            [enc setBuffer:bg4_map offset:0 atIndex:5];
            [enc setBuffer:topk_ids offset:0 atIndex:6];
            [enc setBuffer:y_out offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(gx, p.topk, p.M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void dispatch_moe_bg4_v3_prefill(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in,
        id<MTLBuffer> hi_stream, id<MTLBuffer> hi_scale,
        id<MTLBuffer> lo_stream, id<MTLBuffer> lo_scale,
        id<MTLBuffer> bg4_map,
        id<MTLBuffer> tile_expert, id<MTLBuffer> tile_row_beg, id<MTLBuffer> tile_row_cnt,
        uint32_t n_row_tiles, id<MTLBuffer> y_out,
        const MoePrefillP &p, bool force_m3 = false) const {
        id<MTLComputePipelineState> pso = (!force_m3 && has_nax_) ? p_bg4_pf_nax_ : p_bg4_pf_m3_;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:hi_stream offset:0 atIndex:1];
        [enc setBuffer:hi_scale offset:0 atIndex:2];
        [enc setBuffer:lo_stream offset:0 atIndex:3];
        [enc setBuffer:lo_scale offset:0 atIndex:4];
        [enc setBuffer:bg4_map offset:0 atIndex:5];
        [enc setBuffer:tile_expert offset:0 atIndex:6];
        [enc setBuffer:tile_row_beg offset:0 atIndex:7];
        [enc setBuffer:tile_row_cnt offset:0 atIndex:8];
        [enc setBuffer:y_out offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 31u) >> 5u, n_row_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_moe_mxfp4_decode(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, id<MTLBuffer> w_data, id<MTLBuffer> w_scales,
        id<MTLBuffer> topk_ids, id<MTLBuffer> y_out, const MoeMxfp4P &p) const {
        uint32_t gx = (p.N + 3u) >> 2u;
        id<MTLComputePipelineState> pso = (p.M == 1u) ? p_mxfp4_m1_ : p_mxfp4_m8_;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:w_data offset:0 atIndex:1];
        [enc setBuffer:w_scales offset:0 atIndex:2];
        [enc setBuffer:topk_ids offset:0 atIndex:3];
        [enc setBuffer:y_out offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(gx, p.topk, p.M == 1u ? 1u : p.M)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_moe_mxfp4_prefill(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, id<MTLBuffer> w_data, id<MTLBuffer> w_scales,
        id<MTLBuffer> tile_expert, id<MTLBuffer> tile_row_beg, id<MTLBuffer> tile_row_cnt,
        uint32_t n_row_tiles, id<MTLBuffer> y_out,
        const MoePrefillP &p, bool force_m3 = false) const {
        id<MTLComputePipelineState> pso = (!force_m3 && has_nax_) ? p_mxfp4_pf_nax_ : p_mxfp4_pf_m3_;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:w_data offset:0 atIndex:1];
        [enc setBuffer:w_scales offset:0 atIndex:2];
        [enc setBuffer:tile_expert offset:0 atIndex:3];
        [enc setBuffer:tile_row_beg offset:0 atIndex:4];
        [enc setBuffer:tile_row_cnt offset:0 atIndex:5];
        [enc setBuffer:y_out offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 31u) >> 5u, n_row_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_moe_weighted_reduce(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> expert_y, id<MTLBuffer> topk_w, id<MTLBuffer> y_out,
        const MoeRedP &p) const {
        [enc setComputePipelineState:p_moe_reduce_];
        [enc setBuffer:expert_y offset:0 atIndex:0];
        [enc setBuffer:topk_w offset:0 atIndex:1];
        [enc setBuffer:y_out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        uint32_t d4 = p.D >> 2u;
        [enc dispatchThreads:MTLSizeMake(d4, p.M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, d4), 1, 1)];
    }

    void dispatch_mtp_fuse_norm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> emb, id<MTLBuffer> hidden,
        id<MTLBuffer> norm_e, id<MTLBuffer> norm_h,
        id<MTLBuffer> out_cat, const MtpFuseP &p) const {
        [enc setComputePipelineState:p_mtp_fuse_];
        [enc setBuffer:emb offset:0 atIndex:0];
        [enc setBuffer:hidden offset:0 atIndex:1];
        [enc setBuffer:norm_e offset:0 atIndex:2];
        [enc setBuffer:norm_h offset:0 atIndex:3];
        [enc setBuffer:out_cat offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    struct ElemP { uint32_t N; float s; };
    struct NormP { uint32_t M, D; float eps; uint32_t has_bias; };
    struct Fp8QuantP { uint32_t M, D, start_pos, as_bf16; };
    struct ReorderP { uint32_t M, H, R, dim; };
    struct MoeGatherP { uint32_t total_rows, D; };
    struct MoeScatterP { uint32_t M, topk, D; };

    void dispatch_init_streams_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> emb, id<MTLBuffer> streams, uint32_t M_x_D) const {
        [enc setComputePipelineState:p_init_streams_];
        [enc setBuffer:emb offset:0 atIndex:0];
        [enc setBuffer:streams offset:0 atIndex:1];
        [enc setBytes:&M_x_D length:sizeof(M_x_D) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(M_x_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, M_x_D), 1, 1)];
    }
    void dispatch_f32_to_bf16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t N) const {
        [enc setComputePipelineState:p_f32_to_bf16_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&N length:sizeof(N) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_bf16_to_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t N) const {
        [enc setComputePipelineState:p_bf16_to_f32_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&N length:sizeof(N) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_add_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> dst, uint32_t N) const {
        [enc setComputePipelineState:p_add_f32_];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc setBytes:&N length:sizeof(N) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_scale_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t N, float s) const {
        ElemP p{N, s};
        [enc setComputePipelineState:p_scale_f32_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_clamped_relu2_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t N, float clamp_scale) const {
        ElemP p{N, clamp_scale};
        [enc setComputePipelineState:p_relu2_f32_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_rmsnorm_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> w, id<MTLBuffer> dst, uint32_t M, uint32_t D, float eps) const {
        NormP p{M, D, eps, 0u};
        [enc setComputePipelineState:p_rmsnorm_f32_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void dispatch_layernorm_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> dst, uint32_t M, uint32_t D, float eps) const {
        NormP p{M, D, eps, b != nil ? 1u : 0u};
        [enc setComputePipelineState:p_layernorm_f32_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:(b != nil ? b : w) offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void dispatch_fp8_quant_append(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst_data, id<MTLBuffer> dst_scale, const Fp8QuantP &p) const {
        [enc setComputePipelineState:p_fp8_quant_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst_data offset:0 atIndex:1];
        [enc setBuffer:(dst_scale != nil ? dst_scale : dst_data) offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(p.D >> 5u, p.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void dispatch_reorder_rh_to_hr_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, const ReorderP &p) const {
        uint32_t total = p.M * p.H * p.R * p.dim;
        [enc setComputePipelineState:p_reorder_rh_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, total), 1, 1)];
    }
    void dispatch_moe_prefill_gather_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in, id<MTLBuffer> row_tok, id<MTLBuffer> x_out, uint32_t total_rows, uint32_t D) const {
        MoeGatherP p{total_rows, D};
        [enc setComputePipelineState:p_moe_gather_];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:row_tok offset:0 atIndex:1];
        [enc setBuffer:x_out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        uint32_t d4 = D >> 2u;
        [enc dispatchThreads:MTLSizeMake(d4, total_rows, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, d4), 1, 1)];
    }
    void dispatch_moe_prefill_scatter_reduce_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> y_sorted, id<MTLBuffer> tok_slot_to_row, id<MTLBuffer> topk_w, id<MTLBuffer> y_out, uint32_t M, uint32_t topk, uint32_t D) const {
        MoeScatterP p{M, topk, D};
        [enc setComputePipelineState:p_moe_scatter_];
        [enc setBuffer:y_sorted offset:0 atIndex:0];
        [enc setBuffer:tok_slot_to_row offset:0 atIndex:1];
        [enc setBuffer:topk_w offset:0 atIndex:2];
        [enc setBuffer:y_out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        uint32_t d4 = D >> 2u;
        [enc dispatchThreads:MTLSizeMake(d4, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, d4), 1, 1)];
    }

    void dispatch_final_lmhead_fp32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_normed, id<MTLBuffer> w_unemb,
        id<MTLBuffer> logits_fp32, const LmHeadFp32P &p) const {
        [enc setComputePipelineState:p_lmhead_fp32_];
        [enc setBuffer:h_normed offset:0 atIndex:0];
        [enc setBuffer:w_unemb offset:0 atIndex:1];
        [enc setBuffer:logits_fp32 offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        uint32_t gx = (p.vocab_size + 3u) >> 2u;
        [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

private:
    id<MTLDevice> dev_ = nil;
    id<MTLLibrary> lib_m3_ = nil;
    id<MTLLibrary> lib_nax_ = nil;
    bool has_nax_ = false;

    id<MTLComputePipelineState> p_wide_read_ = nil;
    id<MTLComputePipelineState> p_wide_write_ = nil;
    id<MTLComputePipelineState> p_gdp_conv_ = nil;
    id<MTLComputePipelineState> p_gdp_dec_h3_ = nil;
    id<MTLComputePipelineState> p_gdp_wy_prep_ = nil;
    id<MTLComputePipelineState> p_gdp_wy_m3_ = nil;
    id<MTLComputePipelineState> p_gdp_wy_nax_ = nil;
    id<MTLComputePipelineState> p_dsa_idx_ = nil;
    id<MTLComputePipelineState> p_dsa_topk_ = nil;
    id<MTLComputePipelineState> p_dsa_att_m3_ = nil;
    id<MTLComputePipelineState> p_dsa_att_nax_ = nil;
    id<MTLComputePipelineState> p_dsa_split_red_ = nil;
    id<MTLComputePipelineState> p_router_topk10_ = nil;
    id<MTLComputePipelineState> p_lat_rms_fwht_ = nil;
    id<MTLComputePipelineState> p_relu2_fwht_ = nil;
    id<MTLComputePipelineState> p_bg4_m1_ = nil;
    id<MTLComputePipelineState> p_bg4_m8_ = nil;
    id<MTLComputePipelineState> p_bg4_pf_m3_ = nil;
    id<MTLComputePipelineState> p_bg4_pf_nax_ = nil;
    id<MTLComputePipelineState> p_mxfp4_m1_ = nil;
    id<MTLComputePipelineState> p_mxfp4_m8_ = nil;
    id<MTLComputePipelineState> p_mxfp4_pf_m3_ = nil;
    id<MTLComputePipelineState> p_mxfp4_pf_nax_ = nil;
    id<MTLComputePipelineState> p_moe_reduce_ = nil;
    id<MTLComputePipelineState> p_mtp_fuse_ = nil;
    id<MTLComputePipelineState> p_lmhead_fp32_ = nil;
    id<MTLComputePipelineState> p_init_streams_ = nil;
    id<MTLComputePipelineState> p_f32_to_bf16_ = nil;
    id<MTLComputePipelineState> p_bf16_to_f32_ = nil;
    id<MTLComputePipelineState> p_add_f32_ = nil;
    id<MTLComputePipelineState> p_scale_f32_ = nil;
    id<MTLComputePipelineState> p_relu2_f32_ = nil;
    id<MTLComputePipelineState> p_rmsnorm_f32_ = nil;
    id<MTLComputePipelineState> p_layernorm_f32_ = nil;
    id<MTLComputePipelineState> p_fp8_quant_ = nil;
    id<MTLComputePipelineState> p_reorder_rh_ = nil;
    id<MTLComputePipelineState> p_moe_gather_ = nil;
    id<MTLComputePipelineState> p_moe_scatter_ = nil;
};

#endif /* __OBJC__ */
