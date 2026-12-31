/*
 * metal_engine.mm — Native Apple Silicon Metal Multi-Family LLM Inference Engine (Engine 1).
 *
 * Implements:
 *   - Zero-copy `open()` + `fcntl(F_NOCACHE, 1)` + `pread()` directly into MTLResourceStorageModeShared
 *   - Mac default `Q8_0` (`INT8`) KV cache + switchable lossless `BF16` KV
 *   - Single-command-buffer fused layer encoding (minimizing Metal submit barriers on M1-M5 Max/Ultra)
 *   - Dual-path Apple Silicon kernels:
 *       * M5 NAX `INT8 x INT8 -> INT32` quantized prefill & `simdgroup` matmul
 *       * M1-M4 Metal 3 `simdgroup_half8x8 -> float8x8` (`BF_MMA == 0`, `ALLOCA == 0`, `<= 16 KiB` TG)
 *   - Native support for JANG Affine (2/3/4/5/6/8-bit U32 + BF16 scales/biases), BF16, F16, F32,
 *     and GGUF Q4_0 / Q8_0 across Llama, Nanbeige, Qwen2/3, Gemma-2/3, and SmolLM families.
 *
 * Build on macOS:
 *   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation \
 *     native/metal/metal_engine.mm -o native/metal/be_metal_infer
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../include/be_ssd_cache.h"
#include "../include/be_engram.h"
#include "../common/be_gguf_iq_grids.h"
#include "metal_nax_int8.h"
#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static const char *kMetalEngineMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf16_to_f32(uint16_t raw) {
    uint32_t u = uint32_t(raw) << 16;
    return as_type<float>(u);
}

inline uint16_t f32_to_bf16(float v) {
    uint32_t u = as_type<uint32_t>(v);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float fp16_to_f32(uint16_t raw) {
    return float(as_type<half>(raw));
}

inline float fp8_e4m3_to_f32(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0u) {
        return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    }
    if (e == 15u && m == 7u) return NAN;
    uint f = s | ((e + 120u) << 23u) | (m << 20u);
    return as_type<float>(f);
}

constant int8_t kMtlIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

constant float kMtlFp4E2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

inline float fp4_e2m1_to_f32(uint q) { return kMtlFp4E2M1Lut[q & 15u]; }

inline float ue8m0_to_f32(uint8_t code) {
    return (code == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(code) << 23u);
}

inline float sigmoid_f(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

inline float silu_f(float x) { return x * sigmoid_f(x); }

inline float gelu_tanh_f(float x) {
    float inner = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}

/* 1. Embeddings (BF16/F16/F32 and JANG Affine U32 + BF16 scales/biases) */
struct EmbedDenseP { uint M; uint H; uint dtype; float scale; };
kernel void be_m_embed_dense(
    device const uint8_t *table [[buffer(0)]],
    device const int *ids [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant EmbedDenseP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, m = gid.y;
    if (i >= p.H || m >= p.M) return;
    ulong idx = ulong(ids[m]) * p.H + i;
    float v = 0.0f;
    if (p.dtype == 0u) v = ((device const float *)table)[idx];
    else if (p.dtype == 1u) v = bf16_to_f32(((device const uint16_t *)table)[idx]);
    else v = float(((device const half *)table)[idx]);
    out[ulong(m) * p.H + i] = v * p.scale;
}

struct EmbedAffineP { uint M; uint H; uint bits; uint gs; uint wpr; float scale; };
kernel void be_m_embed_affine(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const uint16_t *biases [[buffer(2)]],
    device const int *ids [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant EmbedAffineP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, m = gid.y;
    if (c >= p.H || m >= p.M) return;
    ulong tok = ulong(ids[m]);
    device const uint *wr = w + tok * p.wpr;
    uint gpr = p.H / p.gs;
    uint g = c / p.gs;
    uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
    uint mask = (1u << p.bits) - 1u;
    uint q = wr[wi] >> sh;
    if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
    q &= mask;
    float sc = bf16_to_f32(scales[tok * gpr + g]);
    float bi = bf16_to_f32(biases[tok * gpr + g]);
    out[ulong(m) * p.H + c] = fma(float(q), sc, bi) * p.scale;
}

struct EmbedFp4P { uint M; uint H; uint is_nvfp4; float gmult; float scale; };
kernel void be_m_embed_fp4_micro(
    device const uint *w [[buffer(0)]],
    device const uint8_t *scales [[buffer(1)]],
    device const int *ids [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant EmbedFp4P &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, m = gid.y;
    if (c >= p.H || m >= p.M) return;
    ulong tok = ulong(ids[m]);
    uint wpr = p.H >> 3u, gsh = p.is_nvfp4 ? 4u : 5u, gpr = p.H >> gsh;
    uint word = w[tok * wpr + (c >> 3u)];
    uint q = (word >> ((c & 7u) * 4u)) & 15u;
    uint8_t sb = scales[tok * gpr + (c >> gsh)];
    float sc = p.is_nvfp4 ? (fp8_e4m3_to_f32(sb) * p.gmult) : ue8m0_to_f32(sb);
    out[ulong(m) * p.H + c] = fp4_e2m1_to_f32(q) * sc * p.scale;
}

/* 2. RMSNorm & Per-Head QK-Norm (float4 Vectorized) */
struct RmsP { uint M; uint H; float eps; uint unit_offset; uint has_w; };
kernel void be_m_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RmsP &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    device const float *xr = x + ulong(row) * p.H;
    device float *yr = out + ulong(row) * p.H;
    float ss = 0.0f;
    if ((p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device const float4 *xr4 = (device const float4 *)xr;
        for (uint i = tid; i < h4; i += 256u) { float4 v = xr4[i]; ss += dot(v, v); }
    } else {
        for (uint i = tid; i < p.H; i += 256u) { float v = xr[i]; ss = fma(v, v, ss); }
    }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    float bias = p.unit_offset ? 1.0f : 0.0f;
    if ((p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device const float4 *xr4 = (device const float4 *)xr;
        device float4 *yr4 = (device float4 *)yr;
        if (p.has_w) {
            device const float4 *w4 = (device const float4 *)w;
            for (uint i = tid; i < h4; i += 256u) yr4[i] = xr4[i] * inv * (w4[i] + bias);
        } else {
            for (uint i = tid; i < h4; i += 256u) yr4[i] = xr4[i] * inv;
        }
    } else {
        for (uint i = tid; i < p.H; i += 256u) {
            float wi = p.has_w ? (w[i] + bias) : 1.0f;
            yr[i] = xr[i] * inv * wi;
        }
    }
}

struct HeadNormP { uint M; uint nh; uint hd; float eps; uint unit_offset; uint has_w; };
kernel void be_m_head_rmsnorm(
    device float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    constant HeadNormP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M) return;
    device float *xp = x + (ulong(m) * p.nh + h) * p.hd;
    float ss = 0.0f;
    for (uint d = lane; d < p.hd; d += 32u) { float v = xp[d]; ss = fma(v, v, ss); }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);
    float bias = p.unit_offset ? 1.0f : 0.0f;
    for (uint d = lane; d < p.hd; d += 32u) {
        float wi = p.has_w ? (w[d] + bias) : 1.0f;
        xp[d] = xp[d] * inv * wi;
    }
}

/* Fused Residual Add (+ residual_multiplier) + RMSNorm in ONE dispatch & ONE UMA pass (float4 Vectorized)! */
struct AddRmsP { uint M; uint H; float res_mult; float eps; uint unit_offset; uint has_w; };
kernel void be_m_add_rmsnorm(
    device float *x [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AddRmsP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    device float *xr = x + ulong(row) * p.H;
    device const float *dr = delta + ulong(row) * p.H;
    device float *yr = out + ulong(row) * p.H;
    float ss = 0.0f;
    if ((p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device float4 *xr4 = (device float4 *)xr;
        device const float4 *dr4 = (device const float4 *)dr;
        float4 rm4 = float4(p.res_mult);
        for (uint i = tid; i < h4; i += 256u) {
            float4 v = fma(rm4, dr4[i], xr4[i]);
            xr4[i] = v;
            ss += dot(v, v);
        }
    } else {
        for (uint i = tid; i < p.H; i += 256u) {
            float v = fma(p.res_mult, dr[i], xr[i]);
            xr[i] = v;
            ss = fma(v, v, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    float bias = p.unit_offset ? 1.0f : 0.0f;
    if ((p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device const float4 *xr4 = (device const float4 *)xr;
        device float4 *yr4 = (device float4 *)yr;
        if (p.has_w) {
            device const float4 *w4 = (device const float4 *)w;
            for (uint i = tid; i < h4; i += 256u) yr4[i] = xr4[i] * inv * (w4[i] + bias);
        } else {
            for (uint i = tid; i < h4; i += 256u) yr4[i] = xr4[i] * inv;
        }
    } else {
        for (uint i = tid; i < p.H; i += 256u) {
            float wi = p.has_w ? (w[i] + bias) : 1.0f;
            yr[i] = xr[i] * inv * wi;
        }
    }
}

/* 3. RoPE (NeoX + Llama-3 + LongRoPE mscale + Partial) */
struct RopeP { uint M; uint nh; uint hd; uint rdim; uint start_pos; float theta; float scale; float mscale; uint has_inv; };
kernel void be_m_rope(
    device float *x [[buffer(0)]],
    device const float *inv_freqs [[buffer(1)]],
    constant RopeP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M || (p.theta <= 0.0f && p.has_inv == 0u)) return;
    uint half_r = p.rdim >> 1u;
    uint pos = p.start_pos + m;
    device float *xp = x + (ulong(m) * p.nh + h) * p.hd;
    for (uint pr = tid; pr < half_r; pr += 64u) {
        float ang = p.has_inv
            ? (float(pos) * inv_freqs[pr])
            : ((float(pos) / p.scale) * pow(p.theta, -float(2u * pr) / float(p.rdim)));
        float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
        float x0 = xp[pr], x1 = xp[pr + half_r];
        xp[pr] = x0 * c - x1 * s;
        xp[pr + half_r] = x0 * s + x1 * c;
    }
}

/* 4. MLX-style qmv_fast Vectorized Linear QMVs (BF16, F16, F32, JANG Affine 2..8b, GGUF Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K)
 *    + Branchless 5-bit/6-bit Factored Unpackers + 2-SG 4-Row Activation Reuse + GPU Argmax! */
struct GemvP { uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint act_kind; uint gs_shift; };
/* act_kind bit 7 (0x80) encodes F16 affine scales/biases vs BF16 (0x00) */

/* Branchless 2-bit (16 elems = 1 uint32 word) factored dot */
inline float qdot_aff2_16(uint w0, thread const float4 x[4], float sx, float sc, float bi) {
    float qx = dot(float4(float(w0 & 3u), float((w0 >> 2u) & 3u), float((w0 >> 4u) & 3u), float((w0 >> 6u) & 3u)), x[0])
             + dot(float4(float((w0 >> 8u) & 3u), float((w0 >> 10u) & 3u), float((w0 >> 12u) & 3u), float((w0 >> 14u) & 3u)), x[1])
             + dot(float4(float((w0 >> 16u) & 3u), float((w0 >> 18u) & 3u), float((w0 >> 20u) & 3u), float((w0 >> 22u) & 3u)), x[2])
             + dot(float4(float((w0 >> 24u) & 3u), float((w0 >> 26u) & 3u), float((w0 >> 28u) & 3u), float((w0 >> 30u) & 3u)), x[3]);
    return fma(qx, sc, sx * bi);
}

/* Branchless 3-bit (32 elems = 3 uint32 words) factored dot */
inline float qdot_aff3_32(uint w0, uint w1, uint w2, thread const float4 x[8], float sx, float sc, float bi) {
    float qx = dot(float4(float(w0 & 7u), float((w0 >> 3u) & 7u), float((w0 >> 6u) & 7u), float((w0 >> 9u) & 7u)), x[0])
             + dot(float4(float((w0 >> 12u) & 7u), float((w0 >> 15u) & 7u), float((w0 >> 18u) & 7u), float((w0 >> 21u) & 7u)), x[1])
             + dot(float4(float((w0 >> 24u) & 7u), float((w0 >> 27u) & 7u), float((w0 >> 30u) | ((w1 & 1u) << 2u)), float((w1 >> 1u) & 7u)), x[2])
             + dot(float4(float((w1 >> 4u) & 7u), float((w1 >> 7u) & 7u), float((w1 >> 10u) & 7u), float((w1 >> 13u) & 7u)), x[3])
             + dot(float4(float((w1 >> 16u) & 7u), float((w1 >> 19u) & 7u), float((w1 >> 22u) & 7u), float((w1 >> 25u) & 7u)), x[4])
             + dot(float4(float((w1 >> 28u) & 7u), float((w1 >> 31u) | ((w2 & 3u) << 1u)), float((w2 >> 2u) & 7u), float((w2 >> 5u) & 7u)), x[5])
             + dot(float4(float((w2 >> 8u) & 7u), float((w2 >> 11u) & 7u), float((w2 >> 14u) & 7u), float((w2 >> 17u) & 7u)), x[6])
             + dot(float4(float((w2 >> 20u) & 7u), float((w2 >> 23u) & 7u), float((w2 >> 26u) & 7u), float((w2 >> 29u) & 7u)), x[7]);
    return fma(qx, sc, sx * bi);
}

/* Branchless 4-bit (16 elems = uint2) factored dot: sc * dot(q, x) + bi * sum(x) */
inline float qdot_aff4_16(uint2 w2, thread const float4 x[4], float sx, float sc, float bi) {
    uint w0 = w2.x, w1 = w2.y;
    float qx = dot(float4(float(w0 & 15u), float((w0 >> 4u) & 15u), float((w0 >> 8u) & 15u), float((w0 >> 12u) & 15u)), x[0])
             + dot(float4(float((w0 >> 16u) & 15u), float((w0 >> 20u) & 15u), float((w0 >> 24u) & 15u), float((w0 >> 28u) & 15u)), x[1])
             + dot(float4(float(w1 & 15u), float((w1 >> 4u) & 15u), float((w1 >> 8u) & 15u), float((w1 >> 12u) & 15u)), x[2])
             + dot(float4(float((w1 >> 16u) & 15u), float((w1 >> 20u) & 15u), float((w1 >> 24u) & 15u), float((w1 >> 28u) & 15u)), x[3]);
    return fma(qx, sc, sx * bi);
}

/* Branchless 6-bit (16 elems = 3 uint32 words) factored dot: ZERO branches, 100% SIMD float4! */
inline float qdot_aff6_16(uint w0, uint w1, uint w2, thread const float4 x[4], float sx, float sc, float bi) {
    float qx = dot(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), x[0])
             + dot(float4(float((w0 >> 24u) & 63u), float((w0 >> 30u) | ((w1 & 15u) << 2u)), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), x[1])
             + dot(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float((w1 >> 28u) | ((w2 & 3u) << 4u)), float((w2 >> 2u) & 63u)), x[2])
             + dot(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), x[3]);
    return fma(qx, sc, sx * bi);
}

/* Branchless 8-bit (16 elems = uint4) hardware uchar4 factored dot (0 shifts, 0 masks!) */
inline float qdot_aff8_16(uint4 w4, thread const float4 x[4], float sx, float sc, float bi) {
    float qx = dot(float4(as_type<uchar4>(w4.x)), x[0])
             + dot(float4(as_type<uchar4>(w4.y)), x[1])
             + dot(float4(as_type<uchar4>(w4.z)), x[2])
             + dot(float4(as_type<uchar4>(w4.w)), x[3]);
    return fma(qx, sc, sx * bi);
}

/* Branchless 5-bit (32 elems = 5 uint32 words) factored dot: ZERO branches, 8x float4 dots! */
inline float qdot_aff5_32(uint w0, uint w1, uint w2, uint w3, uint w4, thread const float4 x[8], float sx, float sc, float bi) {
    float qx = dot(float4(float(w0 & 31u), float((w0 >> 5u) & 31u), float((w0 >> 10u) & 31u), float((w0 >> 15u) & 31u)), x[0])
             + dot(float4(float((w0 >> 20u) & 31u), float((w0 >> 25u) & 31u), float((w0 >> 30u) | ((w1 & 7u) << 2u)), float((w1 >> 3u) & 31u)), x[1])
             + dot(float4(float((w1 >> 8u) & 31u), float((w1 >> 13u) & 31u), float((w1 >> 18u) & 31u), float((w1 >> 23u) & 31u)), x[2])
             + dot(float4(float((w1 >> 28u) | ((w2 & 1u) << 4u)), float((w2 >> 1u) & 31u), float((w2 >> 6u) & 31u), float((w2 >> 11u) & 31u)), x[3])
             + dot(float4(float((w2 >> 16u) & 31u), float((w2 >> 21u) & 31u), float((w2 >> 26u) & 31u), float((w2 >> 31u) | ((w3 & 15u) << 1u))), x[4])
             + dot(float4(float((w3 >> 4u) & 31u), float((w3 >> 9u) & 31u), float((w3 >> 14u) & 31u), float((w3 >> 19u) & 31u)), x[5])
             + dot(float4(float((w3 >> 24u) & 31u), float((w3 >> 29u) | ((w4 & 3u) << 3u)), float((w4 >> 2u) & 31u), float((w4 >> 7u) & 31u)), x[6])
             + dot(float4(float((w4 >> 12u) & 31u), float((w4 >> 17u) & 31u), float((w4 >> 22u) & 31u), float((w4 >> 27u) & 31u)), x[7]);
    return fma(qx, sc, sx * bi);
}

inline float load_x16_sum(device const float *xr, uint c0, thread float4 x[4]) {
    device const float4 *x4 = (device const float4 *)(xr + c0);
    x[0] = x4[0]; x[1] = x4[1]; x[2] = x4[2]; x[3] = x4[3];
    float4 s = x[0] + x[1] + x[2] + x[3];
    return (s.x + s.y) + (s.z + s.w);
}

inline float load_x32_sum(device const float *xr, uint c0, thread float4 x[8]) {
    device const float4 *x4 = (device const float4 *)(xr + c0);
    float4 s0 = float4(0.0f), s1 = float4(0.0f);
    for (uint i = 0; i < 4u; ++i) { x[i] = x4[i]; s0 += x[i]; }
    for (uint i = 4; i < 8u; ++i) { x[i] = x4[i]; s1 += x[i]; }
    float4 s = s0 + s1;
    return (s.x + s.y) + (s.z + s.w);
}

/* 128-bit vectorized 32-element & 64-element (gs>=64, 2x MLP!) Affine factored dots */
inline float qdot_aff4_32_raw(uint4 w4, thread const float4 x[8]) {
    uint a = w4.x, b = w4.y, c = w4.z, d = w4.w;
    return dot(float4(float(a & 15u), float((a >> 4u) & 15u), float((a >> 8u) & 15u), float((a >> 12u) & 15u)), x[0])
         + dot(float4(float((a >> 16u) & 15u), float((a >> 20u) & 15u), float((a >> 24u) & 15u), float((a >> 28u) & 15u)), x[1])
         + dot(float4(float(b & 15u), float((b >> 4u) & 15u), float((b >> 8u) & 15u), float((b >> 12u) & 15u)), x[2])
         + dot(float4(float((b >> 16u) & 15u), float((b >> 20u) & 15u), float((b >> 24u) & 15u), float((b >> 28u) & 15u)), x[3])
         + dot(float4(float(c & 15u), float((c >> 4u) & 15u), float((c >> 8u) & 15u), float((c >> 12u) & 15u)), x[4])
         + dot(float4(float((c >> 16u) & 15u), float((c >> 20u) & 15u), float((c >> 24u) & 15u), float((c >> 28u) & 15u)), x[5])
         + dot(float4(float(d & 15u), float((d >> 4u) & 15u), float((d >> 8u) & 15u), float((d >> 12u) & 15u)), x[6])
         + dot(float4(float((d >> 16u) & 15u), float((d >> 20u) & 15u), float((d >> 24u) & 15u), float((d >> 28u) & 15u)), x[7]);
}

inline float qdot_aff4_32(uint4 w4, thread const float4 x[8], float sx, float sc, float bi) {
    return fma(qdot_aff4_32_raw(w4, x), sc, sx * bi);
}

inline float qdot_aff6_32(uint4 wa, uint2 wb, thread const float4 x[8], float sx, float sc, float bi) {
    uint w0 = wa.x, w1 = wa.y, w2 = wa.z, w3 = wa.w, w4 = wb.x, w5 = wb.y;
    float qx = dot(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), x[0])
             + dot(float4(float((w0 >> 24u) & 63u), float((w0 >> 30u) | ((w1 & 15u) << 2u)), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), x[1])
             + dot(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float((w1 >> 28u) | ((w2 & 3u) << 4u)), float((w2 >> 2u) & 63u)), x[2])
             + dot(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), x[3])
             + dot(float4(float(w3 & 63u), float((w3 >> 6u) & 63u), float((w3 >> 12u) & 63u), float((w3 >> 18u) & 63u)), x[4])
             + dot(float4(float((w3 >> 24u) & 63u), float((w3 >> 30u) | ((w4 & 15u) << 2u)), float((w4 >> 4u) & 63u), float((w4 >> 10u) & 63u)), x[5])
             + dot(float4(float((w4 >> 16u) & 63u), float((w4 >> 22u) & 63u), float((w4 >> 28u) | ((w5 & 3u) << 4u)), float((w5 >> 2u) & 63u)), x[6])
             + dot(float4(float((w5 >> 8u) & 63u), float((w5 >> 14u) & 63u), float((w5 >> 20u) & 63u), float((w5 >> 26u) & 63u)), x[7]);
    return fma(qx, sc, sx * bi);
}

inline float qdot_aff6_32_u2(device const uint2 *p2, uint o3, thread const float4 x[8], float sx, float sc, float bi) {
    uint2 a = p2[o3], b = p2[o3 + 1u], c = p2[o3 + 2u];
    return qdot_aff6_32(uint4(a.x, a.y, b.x, b.y), c, x, sx, sc, bi);
}

inline float qdot_aff8_32(uint4 wa, uint4 wb, thread const float4 x[8], float sx, float sc, float bi) {
    float qx = dot(float4(as_type<uchar4>(wa.x)), x[0])
             + dot(float4(as_type<uchar4>(wa.y)), x[1])
             + dot(float4(as_type<uchar4>(wa.z)), x[2])
             + dot(float4(as_type<uchar4>(wa.w)), x[3])
             + dot(float4(as_type<uchar4>(wb.x)), x[4])
             + dot(float4(as_type<uchar4>(wb.y)), x[5])
             + dot(float4(as_type<uchar4>(wb.z)), x[6])
             + dot(float4(as_type<uchar4>(wb.w)), x[7]);
    return fma(qx, sc, sx * bi);
}

inline float dot_bf16_u4(uint4 wv, float4 x0, float4 x1) {
    return dot(float4(as_type<bfloat4>(wv.xy)), x0) + dot(float4(as_type<bfloat4>(wv.zw)), x1);
}

/* 2-SG x 4-row/SG (= 8 rows/TG, 64 threads/TG) 128-bit BF16 GEMV (4x activation reuse!) */
kernel void be_m_gemv_bf16(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint r1 = r0 + min(1u, last), r2 = r0 + min(2u, last), r3 = r0 + last;
    device const float *xr = x + ulong(m) * p.K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((p.K & 7u) == 0u) {
        uint k8 = p.K >> 3u;
        device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * p.K);
        device const uint4 *w1 = (device const uint4 *)(w + ulong(r1) * p.K);
        device const uint4 *w2 = (device const uint4 *)(w + ulong(r2) * p.K);
        device const uint4 *w3 = (device const uint4 *)(w + ulong(r3) * p.K);
        device const float4 *x4 = (device const float4 *)xr;
        for (uint c = lane; c < k8; c += 32u) {
            float4 x0 = x4[c * 2u], x1 = x4[c * 2u + 1u];
            a0 += dot_bf16_u4(w0[c], x0, x1);
            a1 += dot_bf16_u4(w1[c], x0, x1);
            a2 += dot_bf16_u4(w2[c], x0, x1);
            a3 += dot_bf16_u4(w3[c], x0, x1);
        }
    } else if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const ushort4 *w0 = (device const ushort4 *)(w + ulong(r0) * p.K);
        device const ushort4 *w1 = (device const ushort4 *)(w + ulong(r1) * p.K);
        device const ushort4 *w2 = (device const ushort4 *)(w + ulong(r2) * p.K);
        device const ushort4 *w3 = (device const ushort4 *)(w + ulong(r3) * p.K);
        device const float4 *x4 = (device const float4 *)xr;
        for (uint c = lane; c < k4; c += 32u) {
            float4 xv = x4[c];
            ushort4 v0 = w0[c], v1 = w1[c], v2 = w2[c], v3 = w3[c];
            a0 += dot(float4(bf16_to_f32(v0.x), bf16_to_f32(v0.y), bf16_to_f32(v0.z), bf16_to_f32(v0.w)), xv);
            a1 += dot(float4(bf16_to_f32(v1.x), bf16_to_f32(v1.y), bf16_to_f32(v1.z), bf16_to_f32(v1.w)), xv);
            a2 += dot(float4(bf16_to_f32(v2.x), bf16_to_f32(v2.y), bf16_to_f32(v2.z), bf16_to_f32(v2.w)), xv);
            a3 += dot(float4(bf16_to_f32(v3.x), bf16_to_f32(v3.y), bf16_to_f32(v3.z), bf16_to_f32(v3.w)), xv);
        }
    } else {
        for (uint c = lane; c < p.K; c += 32u) {
            float xv = xr[c];
            a0 = fma(bf16_to_f32(w[ulong(r0) * p.K + c]), xv, a0);
            a1 = fma(bf16_to_f32(w[ulong(r1) * p.K + c]), xv, a1);
            a2 = fma(bf16_to_f32(w[ulong(r2) * p.K + c]), xv, a2);
            a3 = fma(bf16_to_f32(w[ulong(r3) * p.K + c]), xv, a3);
        }
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = s0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = s1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = s2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = s3;
    }
}

/* 2-SG x 2-row/SG (= 4 rows/TG, 64 threads/TG) 128-bit BF16 GEMV for small-N (e.g. N=256 router -> 64 TGs!) */
kernel void be_m_gemv_bf16_2r(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint k8 = p.K >> 3u;
    device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * p.K);
    device const uint4 *w1 = (device const uint4 *)(w + ulong(r1) * p.K);
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        float4 x0 = x4[c * 2u], x1 = x4[c * 2u + 1u];
        a0 += dot_bf16_u4(w0[c], x0, x1);
        a1 += dot_bf16_u4(w1[c], x0, x1);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = s0;
        if (r0 + 1u < p.N) y[ulong(m) * p.N + r0 + 1u] = s1;
    }
}

kernel void be_m_gemv_f16(
    device const half *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    device const float *xr = x + ulong(m) * p.K;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const half4 *w4[4];
        for (uint r = 0u; r < 4u; ++r) w4[r] = (device const half4 *)(w + ulong(r0 + min(r, last)) * p.K);
        device const float4 *x4 = (device const float4 *)xr;
        for (uint c = lane; c < k4; c += 32u) {
            float4 xv = x4[c];
            for (uint r = 0u; r < 4u; ++r) acc[r] += dot(float4(w4[r][c]), xv);
        }
    } else {
        for (uint c = lane; c < p.K; c += 32u) {
            float xv = xr[c];
            for (uint r = 0u; r < 4u; ++r) acc[r] = fma(float(w[ulong(r0 + min(r, last)) * p.K + c]), xv, acc[r]);
        }
    }
    for (uint r = 0u; r < 4u; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0 && r <= last) y[ulong(m) * p.N + r0 + r] = s;
    }
}

/* Block / Per-Channel FP8 (F8_E4M3 + F32 scales [N/blk_n, K/blk_k]) 2-SG x 4-row/SG GEMV & Fused Gate+Up+Act! */
kernel void be_m_qmv_fp8_4r(
    device const uint8_t *w [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint blk_n = p.bits, blk_k = p.gs;
    uint k_blks = (p.K + blk_k - 1u) / blk_k;
    device const float *xr = x + ulong(m) * p.K;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    device const uchar4 *w4[4];
    device const float *sr[4];
    for (uint r = 0u; r < 4u; ++r) {
        uint rr = r0 + min(r, last);
        w4[r] = (device const uchar4 *)(w + ulong(rr) * p.K);
        sr[r] = scales + ulong(rr / blk_n) * k_blks;
    }
    uint k4 = p.K >> 2u;
    device const float4 *x4 = (device const float4 *)xr;
    for (uint c4 = lane; c4 < k4; c4 += 32u) {
        float4 xv = x4[c4];
        uint bk = (c4 << 2u) / blk_k;
        for (uint r = 0u; r < 4u; ++r) {
            uchar4 b = w4[r][c4];
            float d = dot(float4(fp8_e4m3_to_f32(b.x), fp8_e4m3_to_f32(b.y), fp8_e4m3_to_f32(b.z), fp8_e4m3_to_f32(b.w)), xv);
            acc[r] = fma(d, sr[r][bk], acc[r]);
        }
    }
    for (uint r = 0u; r < 4u; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0 && r <= last) y[ulong(m) * p.N + r0 + r] = s;
    }
}

kernel void be_m_fused_gate_up_act_fp8(
    device const uint8_t *wg [[buffer(0)]],
    device const float *sg_p [[buffer(1)]],
    device const uint8_t *wu [[buffer(2)]],
    device const float *su_p [[buffer(3)]],
    device const float *x [[buffer(4)]],
    device float *act_out [[buffer(5)]],
    constant GemvP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint blk_n = p.bits, blk_k = p.gs;
    uint k_blks = (p.K + blk_k - 1u) / blk_k;
    device const uchar4 *g4 = (device const uchar4 *)(wg + ulong(row) * p.K);
    device const uchar4 *u4 = (device const uchar4 *)(wu + ulong(row) * p.K);
    device const float *sgr = sg_p + ulong(row / blk_n) * k_blks;
    device const float *sur = su_p + ulong(row / blk_n) * k_blks;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint k4 = p.K >> 2u;
    float ag = 0.0f, au = 0.0f;
    for (uint c4 = lane; c4 < k4; c4 += 32u) {
        float4 xv = x4[c4];
        uint bk = (c4 << 2u) / blk_k;
        uchar4 bg = g4[c4], bu = u4[c4];
        ag = fma(dot(float4(fp8_e4m3_to_f32(bg.x), fp8_e4m3_to_f32(bg.y), fp8_e4m3_to_f32(bg.z), fp8_e4m3_to_f32(bg.w)), xv), sgr[bk], ag);
        au = fma(dot(float4(fp8_e4m3_to_f32(bu.x), fp8_e4m3_to_f32(bu.y), fp8_e4m3_to_f32(bu.z), fp8_e4m3_to_f32(bu.w)), xv), sur[bk], au);
    }
    float rg = simd_sum(ag), ru = simd_sum(au);
    if (lane == 0) act_out[ulong(m) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(rg) * ru) : (silu_f(rg) * ru);
}

/* NVFP4 (E2M1 + F8_E4M3 gs=16 + global_mult) & OCP MXFP4 (E2M1 + UE8M0 gs=32) 2-SG x 4-row/SG GEMV & Fused Gate+Up+Act */
struct Fp4GemvP { uint M; uint N; uint K; uint is_nvfp4; uint act_kind; float gmult0; float gmult1; };
inline float qdot_fp4_8(uint w, float4 x0, float4 x1, float sc) {
    float d = dot(float4(fp4_e2m1_to_f32(w), fp4_e2m1_to_f32(w >> 4u), fp4_e2m1_to_f32(w >> 8u), fp4_e2m1_to_f32(w >> 12u)), x0)
            + dot(float4(fp4_e2m1_to_f32(w >> 16u), fp4_e2m1_to_f32(w >> 20u), fp4_e2m1_to_f32(w >> 24u), fp4_e2m1_to_f32(w >> 28u)), x1);
    return d * sc;
}

kernel void be_m_qmv_fp4_micro_4r(
    device const uint *w [[buffer(0)]],
    device const uint8_t *scales [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Fp4GemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint wpr = p.K >> 3u, gsh = p.is_nvfp4 ? 4u : 5u, gpr = p.K >> gsh;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    device const uint *wr[4];
    device const uint8_t *sr[4];
    for (uint r = 0u; r < 4u; ++r) {
        uint rr = r0 + min(r, last);
        wr[r] = w + ulong(rr) * wpr;
        sr[r] = scales + ulong(rr) * gpr;
    }
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint wi = lane; wi < wpr; wi += 32u) {
        float4 a0 = x4[wi * 2u + 0u], a1 = x4[wi * 2u + 1u];
        uint g = (wi << 3u) >> gsh;
        for (uint r = 0u; r < 4u; ++r) {
            uint8_t sb = sr[r][g];
            float sc = p.is_nvfp4 ? (fp8_e4m3_to_f32(sb) * p.gmult0) : ue8m0_to_f32(sb);
            acc[r] += qdot_fp4_8(wr[r][wi], a0, a1, sc);
        }
    }
    for (uint r = 0u; r < 4u; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0 && r <= last) y[ulong(m) * p.N + r0 + r] = s;
    }
}

kernel void be_m_fused_gate_up_act_fp4_micro(
    device const uint *wg [[buffer(0)]], device const uint8_t *sg_p [[buffer(1)]],
    device const uint *wu [[buffer(2)]], device const uint8_t *su_p [[buffer(3)]],
    device const float *x [[buffer(4)]], device float *act_out [[buffer(5)]],
    constant Fp4GemvP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint wpr = p.K >> 3u, gsh = p.is_nvfp4 ? 4u : 5u, gpr = p.K >> gsh;
    device const uint *wgr = wg + ulong(row) * wpr, *wur = wu + ulong(row) * wpr;
    device const uint8_t *sgr = sg_p + ulong(row) * gpr, *sur = su_p + ulong(row) * gpr;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float ag = 0.0f, au = 0.0f;
    for (uint wi = lane; wi < wpr; wi += 32u) {
        float4 a0 = x4[wi * 2u + 0u], a1 = x4[wi * 2u + 1u];
        uint g = (wi << 3u) >> gsh;
        float scg = p.is_nvfp4 ? (fp8_e4m3_to_f32(sgr[g]) * p.gmult0) : ue8m0_to_f32(sgr[g]);
        float scu = p.is_nvfp4 ? (fp8_e4m3_to_f32(sur[g]) * p.gmult1) : ue8m0_to_f32(sur[g]);
        ag += qdot_fp4_8(wgr[wi], a0, a1, scg);
        au += qdot_fp4_8(wur[wi], a0, a1, scu);
    }
    float rg = simd_sum(ag), ru = simd_sum(au);
    if (lane == 0) act_out[ulong(m) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(rg) * ru) : (silu_f(rg) * ru);
}

/* bitsandbytes NF4 / FP4 (packed U32 + BF16 absmax + 16-entry F32 quant_map) 2-SG x 4-row/SG GEMV & Fused Gate+Up+Act */
inline float qdot_nf4_8(uint w, device const float *qm, float4 x0, float4 x1, float sc) {
    float d = dot(float4(qm[w & 15u], qm[(w >> 4u) & 15u], qm[(w >> 8u) & 15u], qm[(w >> 12u) & 15u]), x0)
            + dot(float4(qm[(w >> 16u) & 15u], qm[(w >> 20u) & 15u], qm[(w >> 24u) & 15u], qm[(w >> 28u) & 15u]), x1);
    return d * sc;
}

kernel void be_m_qmv_nf4_4r(
    device const uint *w [[buffer(0)]],
    device const uint16_t *absmax_bf16 [[buffer(1)]],
    device const float *qmap [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint wpr = p.K >> 3u, gpr = p.K >> p.gs_shift;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    device const uint *wr[4];
    device const uint16_t *sr[4];
    for (uint r = 0u; r < 4u; ++r) {
        uint rr = r0 + min(r, last);
        wr[r] = w + ulong(rr) * wpr;
        sr[r] = absmax_bf16 + ulong(rr) * gpr;
    }
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint wi = lane; wi < wpr; wi += 32u) {
        float4 a0 = x4[wi * 2u + 0u], a1 = x4[wi * 2u + 1u];
        uint g = (wi << 3u) >> p.gs_shift;
        for (uint r = 0u; r < 4u; ++r) acc[r] += qdot_nf4_8(wr[r][wi], qmap, a0, a1, bf16_to_f32(sr[r][g]));
    }
    for (uint r = 0u; r < 4u; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0 && r <= last) y[ulong(m) * p.N + r0 + r] = s;
    }
}

kernel void be_m_fused_gate_up_act_nf4(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const float *qmg [[buffer(2)]],
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const float *qmu [[buffer(5)]],
    device const float *x [[buffer(6)]], device float *act_out [[buffer(7)]],
    constant GemvP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint wpr = p.K >> 3u, gpr = p.K >> p.gs_shift;
    device const uint *wgr = wg + ulong(row) * wpr, *wur = wu + ulong(row) * wpr;
    device const uint16_t *sgr = sg_p + ulong(row) * gpr, *sur = su_p + ulong(row) * gpr;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float ag = 0.0f, au = 0.0f;
    for (uint wi = lane; wi < wpr; wi += 32u) {
        float4 a0 = x4[wi * 2u + 0u], a1 = x4[wi * 2u + 1u];
        uint g = (wi << 3u) >> p.gs_shift;
        ag += qdot_nf4_8(wgr[wi], qmg, a0, a1, bf16_to_f32(sgr[g]));
        au += qdot_nf4_8(wur[wi], qmu, a0, a1, bf16_to_f32(sur[g]));
    }
    float rg = simd_sum(ag), ru = simd_sum(au);
    if (lane == 0) act_out[ulong(m) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(rg) * ru) : (silu_f(rg) * ru);
}

/* Prism Hadamard Bonsai Block FWHT (B in {64, 128, 256, 512, 1024}, 4 KiB <= 16 KiB TG SRAM) */
struct PrismHadP { uint M; uint K; uint blk_sz; uint inverse; };
kernel void be_m_prism_fwht_rows(
    device const float *x [[buffer(0)]],
    device const float *signs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant PrismHadP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint blk = tgid.x, m = tgid.y;
    uint col0 = blk * p.blk_sz;
    if (m >= p.M || col0 >= p.K) return;
    threadgroup float s_buf[1024];
    ulong row_off = ulong(m) * p.K + col0;
    for (uint i = tid; i < p.blk_sz; i += 256u) {
        float v = x[row_off + i];
        if (p.inverse == 0u) v *= signs[col0 + i];
        s_buf[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < p.blk_sz; h <<= 1u) {
        for (uint idx = tid; idx < (p.blk_sz >> 1u); idx += 256u) {
            uint i0 = ((idx / h) * (h << 1u)) + (idx % h);
            uint i1 = i0 + h;
            float a = s_buf[i0], b = s_buf[i1];
            s_buf[i0] = a + b;
            s_buf[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float norm = rsqrt(float(p.blk_sz));
    for (uint i = tid; i < p.blk_sz; i += 256u) {
        float v = s_buf[i] * norm;
        if (p.inverse != 0u) v *= signs[col0 + i];
        out[row_off + i] = v;
    }
}

/* DeepSeek-V2 / V3 Multi-Head Latent Attention (MLA) helpers */
struct RmsStridedP { uint M; uint H; uint in_stride; float eps; };
kernel void be_m_rmsnorm_strided(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RmsStridedP &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    device const float *xr = x + ulong(row) * p.in_stride;
    device float *yr = out + ulong(row) * p.H;
    float ss = 0.0f;
    for (uint i = tid; i < p.H; i += 256u) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint i = tid; i < p.H; i += 256u) yr[i] = xr[i] * inv * w[i];
}

struct MlaRopeP { uint M; uint nh; uint hstride; uint pe_off; uint pe_dim; uint start_pos; float theta; float mscale; uint has_inv; };
kernel void be_m_mla_rope_pe(
    device float *x [[buffer(0)]],
    device const float *inv_freqs [[buffer(1)]],
    constant MlaRopeP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint pr [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M || pr >= (p.pe_dim >> 1u)) return;
    uint pos = p.start_pos + m;
    device float *xp = x + (ulong(m) * p.nh + h) * p.hstride + p.pe_off;
    float inv = p.has_inv ? inv_freqs[pr] : pow(p.theta, -float(2u * pr) / float(p.pe_dim));
    float ang = float(pos) * inv;
    float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
    float x0 = xp[2u * pr], x1 = xp[2u * pr + 1u];
    xp[2u * pr]      = x0 * c - x1 * s;
    xp[2u * pr + 1u] = x0 * s + x1 * c;
}

struct MlaPackP { uint M; uint qh; uint nope_dim; uint pe_dim; uint v_dim; uint kv_lora; };
kernel void be_m_mla_pack_kv(
    device const float *kv_full [[buffer(0)]],
    device const float *k_pe [[buffer(1)]],
    device float *k_out [[buffer(2)]],
    device float *v_out [[buffer(3)]],
    constant MlaPackP &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    uint hd = p.nope_dim + p.pe_dim;
    uint tot = p.M * p.qh * hd;
    if (idx >= tot) return;
    uint d = idx % hd;
    uint mh = idx / hd;
    uint h = mh % p.qh;
    uint m = mh / p.qh;
    device const float *kv_h = kv_full + (ulong(m) * p.qh + h) * (p.nope_dim + p.v_dim);
    device const float *pe_m = k_pe + ulong(m) * (p.kv_lora + p.pe_dim) + p.kv_lora;
    k_out[idx] = (d < p.nope_dim) ? kv_h[d] : pe_m[d - p.nope_dim];
    v_out[idx] = (d < p.v_dim) ? kv_h[p.nope_dim + d] : 0.0f;
}

struct MlaSliceP { uint M; uint qh; uint hd; uint v_dim; };
kernel void be_m_mla_slice_v(
    device const float *attn_in [[buffer(0)]],
    device float *v_compact [[buffer(1)]],
    constant MlaSliceP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.M * p.qh * p.v_dim;
    if (idx >= tot) return;
    uint d = idx % p.v_dim;
    uint mh = idx / p.v_dim;
    v_compact[idx] = attn_in[ulong(mh) * p.hd + d];
}

kernel void be_m_gemv_f32(
    device const float *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    device const float *wr = w + ulong(row) * p.K;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint c = lane; c < p.K; c += 32u) acc = fma(wr[c], xr[c], acc);
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

/* MLX qmv_fast 2-SG x 4-row/SG (=8 rows/TG, 64 threads/TG) for 4-bit, 6-bit, 8-bit Affine!
 * Loads each 16-elem activation vector ONCE into registers and reuses across 4 output rows! */
kernel void be_m_qmv_fast_4r(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const uint16_t *biases [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint r1 = r0 + min(1u, last), r2 = r0 + min(2u, last), r3 = r0 + last;
    uint gpr = p.K >> p.gs_shift;
    device const float *xr = x + ulong(m) * p.K;
    device const uint *w0 = w + ulong(r0) * p.wpr, *w1 = w + ulong(r1) * p.wpr;
    device const uint *w2 = w + ulong(r2) * p.wpr, *w3 = w + ulong(r3) * p.wpr;
    device const uint16_t *s0 = scales + ulong(r0) * gpr, *b0 = biases + ulong(r0) * gpr;
    device const uint16_t *s1 = scales + ulong(r1) * gpr, *b1 = biases + ulong(r1) * gpr;
    device const uint16_t *s2 = scales + ulong(r2) * gpr, *b2 = biases + ulong(r2) * gpr;
    device const uint16_t *s3 = scales + ulong(r3) * gpr, *b3 = biases + ulong(r3) * gpr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const bool fast32 = ((p.K & 31u) == 0u) && (p.gs >= 32u);

    if (p.bits == 4u && fast32) {
        uint n32 = p.K >> 5u;
        device const uint4 *p0 = (device const uint4 *)w0, *p1 = (device const uint4 *)w1;
        device const uint4 *p2 = (device const uint4 *)w2, *p3 = (device const uint4 *)w3;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift;
            float4 xv[8];
            float sx = load_x32_sum(xr, c0, xv);
            a0 += qdot_aff4_32(p0[ig], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
            a1 += qdot_aff4_32(p1[ig], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
            a2 += qdot_aff4_32(p2[ig], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
            a3 += qdot_aff4_32(p3[ig], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
        }
    } else if (p.bits == 8u && fast32) {
        uint n32 = p.K >> 5u;
        device const uint4 *p0 = (device const uint4 *)w0, *p1 = (device const uint4 *)w1;
        device const uint4 *p2 = (device const uint4 *)w2, *p3 = (device const uint4 *)w3;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o = ig << 1u;
            float4 xv[8];
            float sx = load_x32_sum(xr, c0, xv);
            a0 += qdot_aff8_32(p0[o], p0[o + 1u], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
            a1 += qdot_aff8_32(p1[o], p1[o + 1u], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
            a2 += qdot_aff8_32(p2[o], p2[o + 1u], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
            a3 += qdot_aff8_32(p3[o], p3[o + 1u], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
        }
    } else if (p.bits == 6u && fast32) {
        uint n32 = p.K >> 5u;
        device const uint2 *p0 = (device const uint2 *)w0, *p1 = (device const uint2 *)w1;
        device const uint2 *p2 = (device const uint2 *)w2, *p3 = (device const uint2 *)w3;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o3 = ig * 3u;
            float4 xv[8];
            float sx = load_x32_sum(xr, c0, xv);
            a0 += qdot_aff6_32_u2(p0, o3, xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
            a1 += qdot_aff6_32_u2(p1, o3, xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
            a2 += qdot_aff6_32_u2(p2, o3, xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
            a3 += qdot_aff6_32_u2(p3, o3, xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
        }
    } else if (p.bits == 4u) {
        uint n16 = p.K >> 4u;
        device const uint2 *p0 = (device const uint2 *)w0, *p1 = (device const uint2 *)w1;
        device const uint2 *p2 = (device const uint2 *)w2, *p3 = (device const uint2 *)w3;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            a0 += qdot_aff4_16(p0[ig], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
            a1 += qdot_aff4_16(p1[ig], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
            a2 += qdot_aff4_16(p2[ig], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
            a3 += qdot_aff4_16(p3[ig], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
        }
    } else if (p.bits == 6u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift, o = ig * 3u;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            a0 += qdot_aff6_16(w0[o], w0[o+1], w0[o+2], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
            a1 += qdot_aff6_16(w1[o], w1[o+1], w1[o+2], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
            a2 += qdot_aff6_16(w2[o], w2[o+1], w2[o+2], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
            a3 += qdot_aff6_16(w3[o], w3[o+1], w3[o+2], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
        }
    } else if (p.bits == 8u) {
        uint n16 = p.K >> 4u;
        device const uint4 *p0 = (device const uint4 *)w0, *p1 = (device const uint4 *)w1;
        device const uint4 *p2 = (device const uint4 *)w2, *p3 = (device const uint4 *)w3;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            a0 += qdot_aff8_16(p0[ig], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
            a1 += qdot_aff8_16(p1[ig], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
            a2 += qdot_aff8_16(p2[ig], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
            a3 += qdot_aff8_16(p3[ig], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
        }
    } else if (p.bits == 2u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            a0 += qdot_aff2_16(w0[ig], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
            a1 += qdot_aff2_16(w1[ig], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
            a2 += qdot_aff2_16(w2[ig], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
            a3 += qdot_aff2_16(w3[ig], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
        }
    }
    float y0 = simd_sum(a0), y1 = simd_sum(a1), y2 = simd_sum(a2), y3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = y0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = y1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = y2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = y3;
    }
}

/* MLX qmv_fast 2-SG x 2-row/SG (=4 rows/TG, 64 threads/TG) for 5-bit Affine (32 elems = 5 u32)! */
kernel void be_m_qmv_fast_5b_2r(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const uint16_t *biases [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint gpr = p.K >> p.gs_shift;
    device const uint *w0 = w + ulong(r0) * p.wpr, *w1 = w + ulong(r1) * p.wpr;
    device const uint16_t *s0 = scales + ulong(r0) * gpr, *b0 = biases + ulong(r0) * gpr;
    device const uint16_t *s1 = scales + ulong(r1) * gpr, *b1 = biases + ulong(r1) * gpr;
    device const float *xr = x + ulong(m) * p.K;
    uint n32 = p.K >> 5u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint ig = lane; ig < n32; ig += 32u) {
        uint c0 = ig << 5u, g = c0 >> p.gs_shift;
        float4 xv[8];
        float sx = load_x32_sum(xr, c0, xv);
        if (p.bits == 3u) {
            uint o = ig * 3u;
            a0 += qdot_aff3_32(w0[o], w0[o+1], w0[o+2], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
            a1 += qdot_aff3_32(w1[o], w1[o+1], w1[o+2], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
        } else {
            uint o = ig * 5u;
            a0 += qdot_aff5_32(w0[o], w0[o+1], w0[o+2], w0[o+3], w0[o+4], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
            a1 += qdot_aff5_32(w1[o], w1[o+1], w1[o+2], w1[o+3], w1[o+4], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
        }
    }
    float y0 = simd_sum(a0), y1 = simd_sum(a1);
    if (lane == 0) {
        y[ulong(m) * p.N + r0] = y0;
        if (r0 + 1u < p.N) y[ulong(m) * p.N + r0 + 1u] = y1;
    }
}

/* Generic fallback for 2-bit / 3-bit / unaligned K Affine */
kernel void be_m_gemv_jang_affine(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const uint16_t *biases [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    device const uint *wr = w + ulong(row) * p.wpr;
    uint gpr = p.K >> p.gs_shift;
    device const uint16_t *sr = scales + ulong(row) * gpr;
    device const uint16_t *br = biases + ulong(row) * gpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    uint mask = (1u << p.bits) - 1u;
    for (uint c = lane; c < p.K; c += 32u) {
        uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= mask;
        uint g = c >> p.gs_shift;
        acc = fma(fma(float(q), bf16_to_f32(sr[g]), bf16_to_f32(br[g])), xr[c], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

/* Fused Gate + Up + SwiGLU/GeGLU Single-Pass Metal qmv_fast (2 SGs x 2 rows/SG = 4 fused pairs/TG!)
 * Fast branchless paths for ALL 4-bit, 5-bit, 6-bit, AND 8-bit JANG Affine layers! */
kernel void be_m_fused_gate_up_act_affine(
    device const uint *wg [[buffer(0)]],
    device const uint16_t *sg_p [[buffer(1)]],
    device const uint16_t *bg_p [[buffer(2)]],
    device const uint *wu [[buffer(3)]],
    device const uint16_t *su_p [[buffer(4)]],
    device const uint16_t *bu_p [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device float *act_out [[buffer(7)]],
    constant GemvP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint gpr = p.K >> p.gs_shift;
    device const uint *wg0 = wg + ulong(r0) * p.wpr, *wg1 = wg + ulong(r1) * p.wpr;
    device const uint *wu0 = wu + ulong(r0) * p.wpr, *wu1 = wu + ulong(r1) * p.wpr;
    device const uint16_t *sg0 = sg_p + ulong(r0) * gpr, *bg0 = bg_p + ulong(r0) * gpr;
    device const uint16_t *sg1 = sg_p + ulong(r1) * gpr, *bg1 = bg_p + ulong(r1) * gpr;
    device const uint16_t *su0 = su_p + ulong(r0) * gpr, *bu0 = bu_p + ulong(r0) * gpr;
    device const uint16_t *su1 = su_p + ulong(r1) * gpr, *bu1 = bu_p + ulong(r1) * gpr;
    device const float *xr = x + ulong(m) * p.K;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

    const bool fast32 = ((p.K & 31u) == 0u) && (p.gs >= 32u);
    if (p.bits == 4u && fast32) {
        uint n32 = p.K >> 5u;
        device const uint4 *g0 = (device const uint4 *)wg0, *g1 = (device const uint4 *)wg1;
        device const uint4 *u0 = (device const uint4 *)wu0, *u1 = (device const uint4 *)wu1;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift;
            float4 xv[8];
            float sx = load_x32_sum(xr, c0, xv);
            ag0 += qdot_aff4_32(g0[ig], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff4_32(u0[ig], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff4_32(g1[ig], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff4_32(u1[ig], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 8u && fast32) {
        uint n32 = p.K >> 5u;
        device const uint4 *g0 = (device const uint4 *)wg0, *g1 = (device const uint4 *)wg1;
        device const uint4 *u0 = (device const uint4 *)wu0, *u1 = (device const uint4 *)wu1;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o = ig << 1u;
            float4 xv[8];
            float sx = load_x32_sum(xr, c0, xv);
            ag0 += qdot_aff8_32(g0[o], g0[o + 1u], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff8_32(u0[o], u0[o + 1u], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff8_32(g1[o], g1[o + 1u], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff8_32(u1[o], u1[o + 1u], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 6u && fast32) {
        uint n32 = p.K >> 5u;
        device const uint2 *g0 = (device const uint2 *)wg0, *g1 = (device const uint2 *)wg1;
        device const uint2 *u0 = (device const uint2 *)wu0, *u1 = (device const uint2 *)wu1;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o3 = ig * 3u;
            float4 xv[8];
            float sx = load_x32_sum(xr, c0, xv);
            ag0 += qdot_aff6_32_u2(g0, o3, xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff6_32_u2(u0, o3, xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff6_32_u2(g1, o3, xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff6_32_u2(u1, o3, xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 4u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        device const uint2 *g0 = (device const uint2 *)wg0, *g1 = (device const uint2 *)wg1;
        device const uint2 *u0 = (device const uint2 *)wu0, *u1 = (device const uint2 *)wu1;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            ag0 += qdot_aff4_16(g0[ig], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff4_16(u0[ig], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff4_16(g1[ig], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff4_16(u1[ig], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 6u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift, o = ig * 3u;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            ag0 += qdot_aff6_16(wg0[o], wg0[o+1], wg0[o+2], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff6_16(wu0[o], wu0[o+1], wu0[o+2], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff6_16(wg1[o], wg1[o+1], wg1[o+2], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff6_16(wu1[o], wu1[o+1], wu1[o+2], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 5u && (p.K & 31u) == 0u && (p.gs & 31u) == 0u) {
        uint n32 = p.K >> 5u;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o = ig * 5u;
            float4 xv[8];
            float sx = load_x32_sum(xr, c0, xv);
            ag0 += qdot_aff5_32(wg0[o], wg0[o+1], wg0[o+2], wg0[o+3], wg0[o+4], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff5_32(wu0[o], wu0[o+1], wu0[o+2], wu0[o+3], wu0[o+4], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff5_32(wg1[o], wg1[o+1], wg1[o+2], wg1[o+3], wg1[o+4], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff5_32(wu1[o], wu1[o+1], wu1[o+2], wu1[o+3], wu1[o+4], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 3u && (p.K & 31u) == 0u && (p.gs & 31u) == 0u) {
        uint n32 = p.K >> 5u;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o = ig * 3u;
            float4 xv[8];
            float sx = load_x32_sum(xr, c0, xv);
            ag0 += qdot_aff3_32(wg0[o], wg0[o+1], wg0[o+2], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff3_32(wu0[o], wu0[o+1], wu0[o+2], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff3_32(wg1[o], wg1[o+1], wg1[o+2], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff3_32(wu1[o], wu1[o+1], wu1[o+2], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 2u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            ag0 += qdot_aff2_16(wg0[ig], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff2_16(wu0[ig], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff2_16(wg1[ig], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff2_16(wu1[ig], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 8u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        device const uint4 *g0 = (device const uint4 *)wg0, *g1 = (device const uint4 *)wg1;
        device const uint4 *u0 = (device const uint4 *)wu0, *u1 = (device const uint4 *)wu1;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            ag0 += qdot_aff8_16(g0[ig], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff8_16(u0[ig], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff8_16(g1[ig], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff8_16(u1[ig], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint qg0 = wg0[wi] >> sh, qu0 = wu0[wi] >> sh, qg1 = wg1[wi] >> sh, qu1 = wu1[wi] >> sh;
            if (sh + p.bits > 32u) {
                uint rsh = 32u - sh;
                qg0 |= wg0[wi + 1u] << rsh; qu0 |= wu0[wi + 1u] << rsh;
                qg1 |= wg1[wi + 1u] << rsh; qu1 |= wu1[wi + 1u] << rsh;
            }
            uint g = c >> p.gs_shift;
            float xv = xr[c];
            ag0 = fma(fma(float(qg0 & mask), bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g])), xv, ag0);
            au0 = fma(fma(float(qu0 & mask), bf16_to_f32(su0[g]), bf16_to_f32(bu0[g])), xv, au0);
            ag1 = fma(fma(float(qg1 & mask), bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g])), xv, ag1);
            au1 = fma(fma(float(qu1 & mask), bf16_to_f32(su1[g]), bf16_to_f32(bu1[g])), xv, au1);
        }
    }
    float rg0 = simd_sum(ag0), ru0 = simd_sum(au0);
    float rg1 = simd_sum(ag1), ru1 = simd_sum(au1);
    if (lane == 0) {
        act_out[ulong(m) * p.N + r0] = (p.act_kind == 1u) ? (gelu_tanh_f(rg0) * ru0) : (silu_f(rg0) * ru0);
        if (r0 + 1u < p.N) act_out[ulong(m) * p.N + r0 + 1u] = (p.act_kind == 1u) ? (gelu_tanh_f(rg1) * ru1) : (silu_f(rg1) * ru1);
    }
}

kernel void be_m_fused_gate_up_act_bf16(
    device const uint16_t *wg [[buffer(0)]],
    device const uint16_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act_out [[buffer(3)]],
    constant GemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint k4 = p.K >> 2u;
    device const ushort4 *g4 = (device const ushort4 *)(wg + ulong(row) * p.K);
    device const ushort4 *u4 = (device const ushort4 *)(wu + ulong(row) * p.K);
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float ag = 0.0f, au = 0.0f;
    for (uint c = lane; c < k4; c += 32u) {
        ushort4 vg = g4[c], vu = u4[c];
        float4 xv = x4[c];
        ag += dot(float4(bf16_to_f32(vg.x), bf16_to_f32(vg.y), bf16_to_f32(vg.z), bf16_to_f32(vg.w)), xv);
        au += dot(float4(bf16_to_f32(vu.x), bf16_to_f32(vu.y), bf16_to_f32(vu.z), bf16_to_f32(vu.w)), xv);
    }
    float rg = simd_sum(ag), ru = simd_sum(au);
    if (lane == 0) act_out[ulong(m) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(rg) * ru) : (silu_f(rg) * ru);
}

/* Native GGUF Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K Metal QMVs + Fused Gate+Up+Act + GPU-Resident MoE! */
struct MtlGgufQ40   { uint16_t d; uint8_t qs[16]; };
struct MtlGgufQ41   { uint16_t d; uint16_t m; uint8_t qs[16]; };
struct MtlGgufQ50   { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct MtlGgufQ51   { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; };
struct MtlGgufQ80   { uint16_t d; int8_t qs[32]; };
struct MtlGgufIQ4NL { uint16_t d; uint8_t qs[16]; };
struct MtlGgufQ2K   { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };
struct MtlGgufQ3K   { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct MtlGgufQ4K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct MtlGgufQ5K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct MtlGgufQ6K   { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };

kernel void be_m_gemv_gguf_iq4_nl(
    device const MtlGgufIQ4NL *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u;
    device const MtlGgufIQ4NL *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float sc = fp16_to_f32(br[b].d);
        uint8_t byte = br[b].qs[lane & 15u];
        uint idx = (lane < 16u) ? (byte & 15u) : (byte >> 4u);
        acc = fma(float(kMtlIq4NlLut[idx]) * sc, xr[b * 32u + lane], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_gemv_gguf_q4_1(
    device const MtlGgufQ41 *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u;
    device const MtlGgufQ41 *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float sc = fp16_to_f32(br[b].d), mn = fp16_to_f32(br[b].m);
        uint8_t byte = br[b].qs[lane & 15u];
        uint q = (lane < 16u) ? (byte & 15u) : (byte >> 4u);
        acc = fma(fma(float(q), sc, mn), xr[b * 32u + lane], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_gemv_gguf_q5_1(
    device const MtlGgufQ51 *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u;
    device const MtlGgufQ51 *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float sc = fp16_to_f32(br[b].d), mn = fp16_to_f32(br[b].m);
        uint qh = uint(br[b].qh[0]) | (uint(br[b].qh[1]) << 8u) | (uint(br[b].qh[2]) << 16u) | (uint(br[b].qh[3]) << 24u);
        uint8_t byte = br[b].qs[lane & 15u];
        uint lo4 = (lane < 16u) ? (byte & 15u) : (byte >> 4u);
        uint q = lo4 | (((qh >> lane) & 1u) << 4u);
        acc = fma(fma(float(q), sc, mn), xr[b * 32u + lane], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_gemv_gguf_q2_k(
    device const MtlGgufQ2K *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    device const MtlGgufQ2K *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float d = fp16_to_f32(br[b].d), dmin = fp16_to_f32(br[b].dmin);
        for (uint g = 0; g < 2u; ++g) {
            uint8_t qb = br[b].qs[g * 32u + lane];
            for (uint s = 0; s < 4u; ++s) {
                uint8_t scb = br[b].scales[g * 8u + s * 2u + (lane >> 4u)];
                float dl = d * float(scb & 15u), ml = dmin * float(scb >> 4u);
                uint q = (qb >> (2u * s)) & 3u;
                acc = fma(fma(float(q), dl, -ml), xr[b * 256u + g * 128u + s * 32u + lane], acc);
            }
        }
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_gemv_gguf_q3_k(
    device const MtlGgufQ3K *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    device const MtlGgufQ3K *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float d = fp16_to_f32(br[b].d);
        uint8_t hm = br[b].hmask[lane];
        device const uint8_t *sc12 = br[b].scales;
        for (uint g = 0; g < 2u; ++g) {
            uint8_t qb = br[b].qs[g * 32u + lane];
            for (uint s = 0; s < 4u; ++s) {
                uint is = g * 8u + s * 2u + (lane >> 4u);
                uint low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
                uint hi2  = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                int sc = int(low4 | (hi2 << 4u)) - 32;
                int q = int(((qb >> (2u * s)) & 3u) | (((hm >> (4u * g + s)) & 1u) << 2u)) - 4;
                acc = fma(d * float(sc * q), xr[b * 256u + g * 128u + s * 32u + lane], acc);
            }
        }
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_fused_gate_up_act_gguf_iq4_nl(
    device const MtlGgufIQ4NL *wg [[buffer(0)]], device const MtlGgufIQ4NL *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act_out [[buffer(3)]],
    constant GemvP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u;
    device const MtlGgufIQ4NL *bg = wg + ulong(row) * bpr, *bu = wu + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        uint8_t by_g = bg[b].qs[lane & 15u], by_u = bu[b].qs[lane & 15u];
        uint ig = (lane < 16u) ? (by_g & 15u) : (by_g >> 4u);
        uint iu = (lane < 16u) ? (by_u & 15u) : (by_u >> 4u);
        float xv = xr[b * 32u + lane];
        ag = fma(float(kMtlIq4NlLut[ig]) * fp16_to_f32(bg[b].d), xv, ag);
        au = fma(float(kMtlIq4NlLut[iu]) * fp16_to_f32(bu[b].d), xv, au);
    }
    float rg = simd_sum(ag), ru = simd_sum(au);
    if (lane == 0) act_out[ulong(m) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(rg) * ru) : (silu_f(rg) * ru);
}

kernel void be_m_fused_gate_up_act_gguf_q4_k(
    device const MtlGgufQ4K *wg [[buffer(0)]], device const MtlGgufQ4K *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act_out [[buffer(3)]],
    constant GemvP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    device const MtlGgufQ4K *bg = wg + ulong(row) * bpr, *bu = wu + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float dg = fp16_to_f32(bg[b].d), dmg = fp16_to_f32(bg[b].dmin);
        float du = fp16_to_f32(bu[b].d), dmu = fp16_to_f32(bu[b].dmin);
        device const uint8_t *scg = bg[b].scales, *scu = bu[b].scales;
        for (uint grp = 0; grp < 4u; ++grp) {
            uint is0 = grp * 2u, is1 = is0 + 1u;
            uint8_t sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            if (is0 < 4u) { sg0 = scg[is0]&63u; mg0 = scg[is0+4u]&63u; su0 = scu[is0]&63u; mu0 = scu[is0+4u]&63u; }
            else { sg0 = (scg[is0+4u]&15u)|((scg[is0-4u]>>6u)<<4u); mg0 = (scg[is0+4u]>>4u)|((scg[is0]>>6u)<<4u);
                   su0 = (scu[is0+4u]&15u)|((scu[is0-4u]>>6u)<<4u); mu0 = (scu[is0+4u]>>4u)|((scu[is0]>>6u)<<4u); }
            if (is1 < 4u) { sg1 = scg[is1]&63u; mg1 = scg[is1+4u]&63u; su1 = scu[is1]&63u; mu1 = scu[is1+4u]&63u; }
            else { sg1 = (scg[is1+4u]&15u)|((scg[is1-4u]>>6u)<<4u); mg1 = (scg[is1+4u]>>4u)|((scg[is1]>>6u)<<4u);
                   su1 = (scu[is1+4u]&15u)|((scu[is1-4u]>>6u)<<4u); mu1 = (scu[is1+4u]>>4u)|((scu[is1]>>6u)<<4u); }
            uint8_t qg = bg[b].qs[grp * 32u + lane], qu = bu[b].qs[grp * 32u + lane];
            float x0 = xr[b * 256u + grp * 64u + lane], x1 = xr[b * 256u + grp * 64u + 32u + lane];
            ag = fma(dg * float(sg0) * float(qg & 15u) - dmg * float(mg0), x0, ag);
            ag = fma(dg * float(sg1) * float(qg >> 4u) - dmg * float(mg1), x1, ag);
            au = fma(du * float(su0) * float(qu & 15u) - dmu * float(mu0), x0, au);
            au = fma(du * float(su1) * float(qu >> 4u) - dmu * float(mu1), x1, au);
        }
    }
    float rg = simd_sum(ag), ru = simd_sum(au);
    if (lane == 0) act_out[ulong(m) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(rg) * ru) : (silu_f(rg) * ru);
}

kernel void be_m_fused_gate_up_act_gguf_q6_k(
    device const MtlGgufQ6K *wg [[buffer(0)]], device const MtlGgufQ6K *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act_out [[buffer(3)]],
    constant GemvP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    device const MtlGgufQ6K *bg = wg + ulong(row) * bpr, *bu = wu + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float dg = fp16_to_f32(bg[b].d), du = fp16_to_f32(bu[b].d);
        for (uint h = 0; h < 2u; ++h) {
            device const uint8_t *qlg = bg[b].ql + h*64u, *qhg = bg[b].qh + h*32u; device const int8_t *scg = bg[b].scales + h*8u;
            device const uint8_t *qlu = bu[b].ql + h*64u, *qhu = bu[b].qh + h*32u; device const int8_t *scu = bu[b].scales + h*8u;
            uint is = lane >> 4u; uint8_t hg = qhg[lane], hu = qhu[lane];
            uint base = b * 256u + h * 128u + lane;
            float x0 = xr[base], x1 = xr[base+32u], x2 = xr[base+64u], x3 = xr[base+96u];
            ag = fma(dg * float(scg[is+0]) * float(int((qlg[lane]     & 15u) | (((hg>>0)&3u)<<4u)) - 32), x0, ag);
            ag = fma(dg * float(scg[is+2]) * float(int((qlg[lane+32u] & 15u) | (((hg>>2)&3u)<<4u)) - 32), x1, ag);
            ag = fma(dg * float(scg[is+4]) * float(int((qlg[lane]     >> 4u) | (((hg>>4)&3u)<<4u)) - 32), x2, ag);
            ag = fma(dg * float(scg[is+6]) * float(int((qlg[lane+32u] >> 4u) | (((hg>>6)&3u)<<4u)) - 32), x3, ag);
            au = fma(du * float(scu[is+0]) * float(int((qlu[lane]     & 15u) | (((hu>>0)&3u)<<4u)) - 32), x0, au);
            au = fma(du * float(scu[is+2]) * float(int((qlu[lane+32u] & 15u) | (((hu>>2)&3u)<<4u)) - 32), x1, au);
            au = fma(du * float(scu[is+4]) * float(int((qlu[lane]     >> 4u) | (((hu>>4)&3u)<<4u)) - 32), x2, au);
            au = fma(du * float(scu[is+6]) * float(int((qlu[lane+32u] >> 4u) | (((hu>>6)&3u)<<4u)) - 32), x3, au);
        }
    }
    float rg = simd_sum(ag), ru = simd_sum(au);
    if (lane == 0) act_out[ulong(m) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(rg) * ru) : (silu_f(rg) * ru);
}

/* Zero-Host-Sync Single-CommandBuffer GPU-Resident Sparse MoE on Apple Silicon Metal! */
struct MoeRouteP { uint E; uint H; uint top_k; uint rfmt; uint norm_topk; uint use_sigmoid; uint has_rbias; uint has_ebias; };
kernel void be_m_moe_route_topk(
    device const uint8_t *w_router [[buffer(0)]],
    device const float *r_bias [[buffer(1)]],
    device const float *expert_bias [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device int *out_ids [[buffer(4)]],
    device float *out_weights [[buffer(5)]],
    constant MoeRouteP &p [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_scores[512];
    threadgroup float s_raw[512];
    threadgroup int s_pid[32];
    threadgroup float s_pw[32];

    for (uint e = sg; e < p.E; e += 8u) {
        float acc = 0.0f;
        if (p.rfmt == 1u && (p.H & 3u) == 0u) {
            device const ushort4 *w4 = (device const ushort4 *)(((device const uint16_t *)w_router) + ulong(e) * p.H);
            device const float4 *x4 = (device const float4 *)x;
            uint h4 = p.H >> 2u;
            for (uint c = lane; c < h4; c += 32u) {
                ushort4 v = w4[c];
                acc += dot(float4(bf16_to_f32(v.x), bf16_to_f32(v.y), bf16_to_f32(v.z), bf16_to_f32(v.w)), x4[c]);
            }
        } else {
            device const float *wr = ((device const float *)w_router) + ulong(e) * p.H;
            for (uint c = lane; c < p.H; c += 32u) acc = fma(wr[c], x[c], acc);
        }
        float sum = simd_sum(acc);
        if (lane == 0u) s_scores[e] = sum + (p.has_rbias ? r_bias[e] : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    if (p.use_sigmoid != 0u) {
        for (uint e = lane; e < p.E; e += 32u) {
            float pr = sigmoid_f(s_scores[e]);
            s_raw[e] = pr;
            s_scores[e] = pr + (p.has_ebias ? expert_bias[e] : 0.0f);
        }
    } else {
        float mx = -INFINITY;
        for (uint e = lane; e < p.E; e += 32u) mx = max(mx, s_scores[e]);
        mx = simd_max(mx);
        for (uint e = lane; e < p.E; e += 32u) s_scores[e] = metal::precise::exp(s_scores[e] - mx);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        if (lane == 0u) { for (uint e = 0u; e < p.E; ++e) tot += s_scores[e]; }
        tot = simd_broadcast_first(tot);
        float inv_t = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        for (uint e = lane; e < p.E; e += 32u) {
            float pr = s_scores[e] * inv_t;
            s_raw[e] = pr;
            s_scores[e] = pr + (p.has_ebias ? expert_bias[e] : 0.0f);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float last_v = 0.0f;
    int last_i = -1;
    for (uint r = 0u; r < p.top_k; ++r) {
        float best_v = -INFINITY;
        int best_i = -1;
        for (uint e = lane; e < p.E; e += 32u) {
            float v = s_scores[e];
            if (last_i >= 0 && !(v < last_v || (v == last_v && int(e) > last_i))) continue;
            if (best_i < 0 || v > best_v) { best_v = v; best_i = int(e); }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            int oi = simd_shuffle_xor(best_i, off);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov; best_i = oi;
            }
        }
        if (lane == 0u) { s_pid[r] = best_i; s_pw[r] = (best_i >= 0) ? s_raw[best_i] : 0.0f; }
        last_v = best_v; last_i = best_i;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        float inv = 1.0f;
        if (p.norm_topk != 0u) {
            float ws = 0.0f;
            for (uint r = 0u; r < p.top_k; ++r) ws += s_pw[r];
            inv = (ws > 0.0f) ? (1.0f / ws) : 0.0f;
        }
        for (uint r = 0u; r < p.top_k; ++r) { out_ids[r] = s_pid[r]; out_weights[r] = s_pw[r] * inv; }
    }
}

kernel void be_m_moe_gate_up_act_affine(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const uint16_t *bg_p [[buffer(2)]],
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const uint16_t *bu_p [[buffer(5)]],
    device const int *moe_ids [[buffer(6)]],
    device const float *x [[buffer(7)]],
    device float *act_topk [[buffer(8)]], /* [top_k, N] */
    constant GemvP &p [[buffer(9)]],      /* p.M = top_k */
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u, slot = tgid.y;
    if (r0 >= p.N || slot >= p.M) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint eid = uint(moe_ids[slot]);
    uint gpr = p.K >> p.gs_shift;
    ulong e_base = ulong(eid) * p.N;
    device const uint *wg0 = wg + (e_base + r0) * p.wpr, *wg1 = wg + (e_base + r1) * p.wpr;
    device const uint *wu0 = wu + (e_base + r0) * p.wpr, *wu1 = wu + (e_base + r1) * p.wpr;
    device const uint16_t *sg0 = sg_p + (e_base + r0) * gpr, *bg0 = bg_p + (e_base + r0) * gpr;
    device const uint16_t *sg1 = sg_p + (e_base + r1) * gpr, *bg1 = bg_p + (e_base + r1) * gpr;
    device const uint16_t *su0 = su_p + (e_base + r0) * gpr, *bu0 = bu_p + (e_base + r0) * gpr;
    device const uint16_t *su1 = su_p + (e_base + r1) * gpr, *bu1 = bu_p + (e_base + r1) * gpr;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

    const bool fast32 = ((p.K & 31u) == 0u) && (p.gs >= 32u);
    if (p.bits == 4u && fast32) {
        uint n32 = p.K >> 5u;
        device const uint4 *g0 = (device const uint4 *)wg0, *g1 = (device const uint4 *)wg1;
        device const uint4 *u0 = (device const uint4 *)wu0, *u1 = (device const uint4 *)wu1;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift;
            float4 xv[8]; float sx = load_x32_sum(x, c0, xv);
            ag0 += qdot_aff4_32(g0[ig], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff4_32(u0[ig], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff4_32(g1[ig], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff4_32(u1[ig], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 6u && fast32) {
        uint n32 = p.K >> 5u;
        device const uint2 *g0 = (device const uint2 *)wg0, *g1 = (device const uint2 *)wg1;
        device const uint2 *u0 = (device const uint2 *)wu0, *u1 = (device const uint2 *)wu1;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o3 = ig * 3u;
            float4 xv[8]; float sx = load_x32_sum(x, c0, xv);
            ag0 += qdot_aff6_32_u2(g0, o3, xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff6_32_u2(u0, o3, xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff6_32_u2(g1, o3, xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff6_32_u2(u1, o3, xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 8u && fast32) {
        uint n32 = p.K >> 5u;
        device const uint4 *g0 = (device const uint4 *)wg0, *g1 = (device const uint4 *)wg1;
        device const uint4 *u0 = (device const uint4 *)wu0, *u1 = (device const uint4 *)wu1;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o = ig << 1u;
            float4 xv[8]; float sx = load_x32_sum(x, c0, xv);
            ag0 += qdot_aff8_32(g0[o], g0[o + 1u], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff8_32(u0[o], u0[o + 1u], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff8_32(g1[o], g1[o + 1u], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff8_32(u1[o], u1[o + 1u], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 5u && fast32) {
        uint n32 = p.K >> 5u;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o = ig * 5u;
            float4 xv[8]; float sx = load_x32_sum(x, c0, xv);
            ag0 += qdot_aff5_32(wg0[o], wg0[o+1], wg0[o+2], wg0[o+3], wg0[o+4], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff5_32(wu0[o], wu0[o+1], wu0[o+2], wu0[o+3], wu0[o+4], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff5_32(wg1[o], wg1[o+1], wg1[o+2], wg1[o+3], wg1[o+4], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff5_32(wu1[o], wu1[o+1], wu1[o+2], wu1[o+3], wu1[o+4], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 3u && fast32) {
        uint n32 = p.K >> 5u;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint c0 = ig << 5u, g = c0 >> p.gs_shift, o = ig * 3u;
            float4 xv[8]; float sx = load_x32_sum(x, c0, xv);
            ag0 += qdot_aff3_32(wg0[o], wg0[o+1], wg0[o+2], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff3_32(wu0[o], wu0[o+1], wu0[o+2], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff3_32(wg1[o], wg1[o+1], wg1[o+2], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff3_32(wu1[o], wu1[o+1], wu1[o+2], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 4u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        device const uint2 *g0 = (device const uint2 *)wg0, *g1 = (device const uint2 *)wg1;
        device const uint2 *u0 = (device const uint2 *)wu0, *u1 = (device const uint2 *)wu1;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4]; float sx = load_x16_sum(x, c0, xv);
            ag0 += qdot_aff4_16(g0[ig], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff4_16(u0[ig], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff4_16(g1[ig], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff4_16(u1[ig], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 6u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift, o = ig * 3u;
            float4 xv[4]; float sx = load_x16_sum(x, c0, xv);
            ag0 += qdot_aff6_16(wg0[o], wg0[o+1], wg0[o+2], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff6_16(wu0[o], wu0[o+1], wu0[o+2], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff6_16(wg1[o], wg1[o+1], wg1[o+2], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff6_16(wu1[o], wu1[o+1], wu1[o+2], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else if (p.bits == 8u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        device const uint4 *g0 = (device const uint4 *)wg0, *g1 = (device const uint4 *)wg1;
        device const uint4 *u0 = (device const uint4 *)wu0, *u1 = (device const uint4 *)wu1;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4]; float sx = load_x16_sum(x, c0, xv);
            ag0 += qdot_aff8_16(g0[ig], xv, sx, bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g]));
            au0 += qdot_aff8_16(u0[ig], xv, sx, bf16_to_f32(su0[g]), bf16_to_f32(bu0[g]));
            ag1 += qdot_aff8_16(g1[ig], xv, sx, bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g]));
            au1 += qdot_aff8_16(u1[ig], xv, sx, bf16_to_f32(su1[g]), bf16_to_f32(bu1[g]));
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint qg0 = wg0[wi] >> sh, qu0 = wu0[wi] >> sh, qg1 = wg1[wi] >> sh, qu1 = wu1[wi] >> sh;
            if (sh + p.bits > 32u) { uint rsh = 32u - sh; qg0 |= wg0[wi+1u]<<rsh; qu0 |= wu0[wi+1u]<<rsh; qg1 |= wg1[wi+1u]<<rsh; qu1 |= wu1[wi+1u]<<rsh; }
            uint g = c >> p.gs_shift; float xv = x[c];
            ag0 = fma(fma(float(qg0 & mask), bf16_to_f32(sg0[g]), bf16_to_f32(bg0[g])), xv, ag0);
            au0 = fma(fma(float(qu0 & mask), bf16_to_f32(su0[g]), bf16_to_f32(bu0[g])), xv, au0);
            ag1 = fma(fma(float(qg1 & mask), bf16_to_f32(sg1[g]), bf16_to_f32(bg1[g])), xv, ag1);
            au1 = fma(fma(float(qu1 & mask), bf16_to_f32(su1[g]), bf16_to_f32(bu1[g])), xv, au1);
        }
    }
    float rg0 = simd_sum(ag0), ru0 = simd_sum(au0), rg1 = simd_sum(ag1), ru1 = simd_sum(au1);
    if (lane == 0) {
        act_topk[ulong(slot) * p.N + r0] = (p.act_kind == 1u) ? (gelu_tanh_f(rg0) * ru0) : (silu_f(rg0) * ru0);
        if (r0 + 1u < p.N) act_topk[ulong(slot) * p.N + r0 + 1u] = (p.act_kind == 1u) ? (gelu_tanh_f(rg1) * ru1) : (silu_f(rg1) * ru1);
    }
}

struct MoeDnEpP { uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint act_kind; uint gs_shift; float routed_scale; uint has_shared; uint has_sg; };
kernel void be_m_moe_down_weighted_affine(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd_p [[buffer(1)]], device const uint16_t *bd_p [[buffer(2)]],
    device const int *moe_ids [[buffer(3)]],
    device const float *moe_w [[buffer(4)]],
    device const float *act_topk [[buffer(5)]], /* [top_k, K] */
    device float *y_out [[buffer(6)]],          /* [N] */
    device const float *sh_out [[buffer(7)]],   /* [N] when has_shared != 0 */
    device const float *sg_logit [[buffer(8)]], /* [1] when has_sg != 0 */
    constant MoeDnEpP &p [[buffer(9)]],         /* p.M = top_k */
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u;
    if (r0 >= p.N) return;
    uint last = min(3u, p.N - 1u - r0);
    uint o1 = min(1u, last), o2 = min(2u, last), o3 = last;
    uint gpr = p.K >> p.gs_shift;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    /* 2-Slot-Parallel Half-Warp Fast Path for K == 512 (16 lanes x 32 elems = 512 exact! 2 slots in parallel!) */
    if (p.K == 512u && (p.M & 1u) == 0u && p.gs >= 32u && (p.bits == 4u || p.bits == 6u || p.bits == 8u)) {
        uint hw = lane >> 4u, hl = lane & 15u;
        uint c0 = hl << 5u, g = c0 >> p.gs_shift;
        for (uint s = 0u; s < p.M; s += 2u) {
            uint slot = s + hw;
            uint eid = uint(moe_ids[slot]);
            float wt = moe_w[slot];
            device const float *xr = act_topk + ulong(slot) * 512u;
            float4 xv[8];
            float sx = load_x32_sum(xr, c0, xv);
            ulong e0 = ulong(eid) * p.N + r0;
            ulong e1 = e0 + o1, e2 = e0 + o2, e3 = e0 + o3;
            device const uint *w0 = wd + e0 * p.wpr, *w1 = wd + e1 * p.wpr;
            device const uint *w2 = wd + e2 * p.wpr, *w3 = wd + e3 * p.wpr;
            float s0 = bf16_to_f32(sd_p[e0 * gpr + g]), b0 = bf16_to_f32(bd_p[e0 * gpr + g]);
            float s1 = bf16_to_f32(sd_p[e1 * gpr + g]), b1 = bf16_to_f32(bd_p[e1 * gpr + g]);
            float s2 = bf16_to_f32(sd_p[e2 * gpr + g]), b2 = bf16_to_f32(bd_p[e2 * gpr + g]);
            float s3 = bf16_to_f32(sd_p[e3 * gpr + g]), b3 = bf16_to_f32(bd_p[e3 * gpr + g]);
            float a0, a1, a2, a3;
            if (p.bits == 6u) {
                uint o3 = hl * 3u;
                a0 = qdot_aff6_32_u2((device const uint2 *)w0, o3, xv, sx, s0, b0);
                a1 = qdot_aff6_32_u2((device const uint2 *)w1, o3, xv, sx, s1, b1);
                a2 = qdot_aff6_32_u2((device const uint2 *)w2, o3, xv, sx, s2, b2);
                a3 = qdot_aff6_32_u2((device const uint2 *)w3, o3, xv, sx, s3, b3);
            } else if (p.bits == 4u) {
                a0 = qdot_aff4_32(((device const uint4 *)w0)[hl], xv, sx, s0, b0);
                a1 = qdot_aff4_32(((device const uint4 *)w1)[hl], xv, sx, s1, b1);
                a2 = qdot_aff4_32(((device const uint4 *)w2)[hl], xv, sx, s2, b2);
                a3 = qdot_aff4_32(((device const uint4 *)w3)[hl], xv, sx, s3, b3);
            } else {
                uint o = hl << 1u;
                a0 = qdot_aff8_32(((device const uint4 *)w0)[o], ((device const uint4 *)w0)[o+1u], xv, sx, s0, b0);
                a1 = qdot_aff8_32(((device const uint4 *)w1)[o], ((device const uint4 *)w1)[o+1u], xv, sx, s1, b1);
                a2 = qdot_aff8_32(((device const uint4 *)w2)[o], ((device const uint4 *)w2)[o+1u], xv, sx, s2, b2);
                a3 = qdot_aff8_32(((device const uint4 *)w3)[o], ((device const uint4 *)w3)[o+1u], xv, sx, s3, b3);
            }
            for (ushort sh = 8; sh >= 1; sh >>= 1) {
                a0 += simd_shuffle_xor(a0, sh); a1 += simd_shuffle_xor(a1, sh);
                a2 += simd_shuffle_xor(a2, sh); a3 += simd_shuffle_xor(a3, sh);
            }
            a0 *= wt; a1 *= wt; a2 *= wt; a3 *= wt;
            t0 += a0 + simd_shuffle_xor(a0, 16);
            t1 += a1 + simd_shuffle_xor(a1, 16);
            t2 += a2 + simd_shuffle_xor(a2, 16);
            t3 += a3 + simd_shuffle_xor(a3, 16);
        }
    } else {
        uint n16 = p.K >> 4u, n32 = p.K >> 5u;
        const bool fast32 = ((p.K & 31u) == 0u) && (p.gs >= 32u);
        for (uint slot = 0u; slot < p.M; ++slot) {
            uint eid = uint(moe_ids[slot]);
            float wt = moe_w[slot];
            device const float *xr = act_topk + ulong(slot) * p.K;
            ulong e0 = ulong(eid) * p.N + r0;
            ulong e1 = e0 + o1, e2 = e0 + o2, e3 = e0 + o3;
            device const uint *w0 = wd + e0 * p.wpr, *w1 = wd + e1 * p.wpr;
            device const uint *w2 = wd + e2 * p.wpr, *w3 = wd + e3 * p.wpr;
            device const uint16_t *s0 = sd_p + e0 * gpr, *b0 = bd_p + e0 * gpr;
            device const uint16_t *s1 = sd_p + e1 * gpr, *b1 = bd_p + e1 * gpr;
            device const uint16_t *s2 = sd_p + e2 * gpr, *b2 = bd_p + e2 * gpr;
            device const uint16_t *s3 = sd_p + e3 * gpr, *b3 = bd_p + e3 * gpr;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (p.bits == 4u && fast32) {
                for (uint ig = lane; ig < n32; ig += 32u) {
                    uint c0 = ig << 5u, g = c0 >> p.gs_shift;
                    float4 xv[8]; float sx = load_x32_sum(xr, c0, xv);
                    a0 += qdot_aff4_32(((device const uint4 *)w0)[ig], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
                    a1 += qdot_aff4_32(((device const uint4 *)w1)[ig], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
                    a2 += qdot_aff4_32(((device const uint4 *)w2)[ig], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
                    a3 += qdot_aff4_32(((device const uint4 *)w3)[ig], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
                }
            } else if (p.bits == 6u && fast32) {
                device const uint2 *p0 = (device const uint2 *)w0, *p1 = (device const uint2 *)w1;
                device const uint2 *p2 = (device const uint2 *)w2, *p3 = (device const uint2 *)w3;
                for (uint ig = lane; ig < n32; ig += 32u) {
                    uint c0 = ig << 5u, g = c0 >> p.gs_shift, o3 = ig * 3u;
                    float4 xv[8]; float sx = load_x32_sum(xr, c0, xv);
                    a0 += qdot_aff6_32_u2(p0, o3, xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
                    a1 += qdot_aff6_32_u2(p1, o3, xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
                    a2 += qdot_aff6_32_u2(p2, o3, xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
                    a3 += qdot_aff6_32_u2(p3, o3, xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
                }
            } else if (p.bits == 8u && fast32) {
                for (uint ig = lane; ig < n32; ig += 32u) {
                    uint c0 = ig << 5u, g = c0 >> p.gs_shift, o = ig << 1u;
                    float4 xv[8]; float sx = load_x32_sum(xr, c0, xv);
                    a0 += qdot_aff8_32(((device const uint4 *)w0)[o], ((device const uint4 *)w0)[o+1u], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
                    a1 += qdot_aff8_32(((device const uint4 *)w1)[o], ((device const uint4 *)w1)[o+1u], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
                    a2 += qdot_aff8_32(((device const uint4 *)w2)[o], ((device const uint4 *)w2)[o+1u], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
                    a3 += qdot_aff8_32(((device const uint4 *)w3)[o], ((device const uint4 *)w3)[o+1u], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
                }
            } else if (p.bits == 4u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
                for (uint ig = lane; ig < n16; ig += 32u) {
                    uint c0 = ig << 4u, g = c0 >> p.gs_shift;
                    float4 xv[4]; float sx = load_x16_sum(xr, c0, xv);
                    a0 += qdot_aff4_16(((device const uint2 *)w0)[ig], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
                    a1 += qdot_aff4_16(((device const uint2 *)w1)[ig], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
                    a2 += qdot_aff4_16(((device const uint2 *)w2)[ig], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
                    a3 += qdot_aff4_16(((device const uint2 *)w3)[ig], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
                }
            } else if (p.bits == 6u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
                for (uint ig = lane; ig < n16; ig += 32u) {
                    uint c0 = ig << 4u, g = c0 >> p.gs_shift, o = ig * 3u;
                    float4 xv[4]; float sx = load_x16_sum(xr, c0, xv);
                    a0 += qdot_aff6_16(w0[o], w0[o+1], w0[o+2], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
                    a1 += qdot_aff6_16(w1[o], w1[o+1], w1[o+2], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
                    a2 += qdot_aff6_16(w2[o], w2[o+1], w2[o+2], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
                    a3 += qdot_aff6_16(w3[o], w3[o+1], w3[o+2], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
                }
            } else if (p.bits == 8u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
                for (uint ig = lane; ig < n16; ig += 32u) {
                    uint c0 = ig << 4u, g = c0 >> p.gs_shift;
                    float4 xv[4]; float sx = load_x16_sum(xr, c0, xv);
                    a0 += qdot_aff8_16(((device const uint4 *)w0)[ig], xv, sx, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]));
                    a1 += qdot_aff8_16(((device const uint4 *)w1)[ig], xv, sx, bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
                    a2 += qdot_aff8_16(((device const uint4 *)w2)[ig], xv, sx, bf16_to_f32(s2[g]), bf16_to_f32(b2[g]));
                    a3 += qdot_aff8_16(((device const uint4 *)w3)[ig], xv, sx, bf16_to_f32(s3[g]), bf16_to_f32(b3[g]));
                }
            } else {
                uint mask = (1u << p.bits) - 1u;
                for (uint c = lane; c < p.K; c += 32u) {
                    uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u, g = c >> p.gs_shift;
                    float xv = xr[c];
                    uint q0 = w0[wi] >> sh, q1 = w1[wi] >> sh, q2 = w2[wi] >> sh, q3 = w3[wi] >> sh;
                    if (sh + p.bits > 32u) {
                        uint rsh = 32u - sh;
                        q0 |= w0[wi+1u] << rsh; q1 |= w1[wi+1u] << rsh; q2 |= w2[wi+1u] << rsh; q3 |= w3[wi+1u] << rsh;
                    }
                    a0 = fma(fma(float(q0 & mask), bf16_to_f32(s0[g]), bf16_to_f32(b0[g])), xv, a0);
                    a1 = fma(fma(float(q1 & mask), bf16_to_f32(s1[g]), bf16_to_f32(b1[g])), xv, a1);
                    a2 = fma(fma(float(q2 & mask), bf16_to_f32(s2[g]), bf16_to_f32(b2[g])), xv, a2);
                    a3 = fma(fma(float(q3 & mask), bf16_to_f32(s3[g]), bf16_to_f32(b3[g])), xv, a3);
                }
            }
            t0 = fma(simd_sum(a0), wt, t0); t1 = fma(simd_sum(a1), wt, t1);
            t2 = fma(simd_sum(a2), wt, t2); t3 = fma(simd_sum(a3), wt, t3);
        }
    }
    if (lane == 0u) {
        float sgv = (p.has_shared != 0u) ? ((p.has_sg != 0u) ? sigmoid_f(sg_logit[0]) : 1.0f) : 0.0f;
        y_out[r0] = fma(t0, p.routed_scale, (p.has_shared != 0u) ? (sgv * sh_out[r0]) : 0.0f);
        if (last >= 1u) y_out[r0 + 1u] = fma(t1, p.routed_scale, (p.has_shared != 0u) ? (sgv * sh_out[r0 + 1u]) : 0.0f);
        if (last >= 2u) y_out[r0 + 2u] = fma(t2, p.routed_scale, (p.has_shared != 0u) ? (sgv * sh_out[r0 + 2u]) : 0.0f);
        if (last >= 3u) y_out[r0 + 3u] = fma(t3, p.routed_scale, (p.has_shared != 0u) ? (sgv * sh_out[r0 + 3u]) : 0.0f);
    }
}

kernel void be_m_moe_gate_up_act_bf16(
    device const uint16_t *wg [[buffer(0)]], device const uint16_t *wu [[buffer(1)]],
    device const int *moe_ids [[buffer(2)]], device const float *x [[buffer(3)]],
    device float *act_topk [[buffer(4)]], constant GemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, slot = tgid.y;
    if (row >= p.N || slot >= p.M) return;
    uint eid = uint(moe_ids[slot]);
    ulong er = (ulong(eid) * p.N + row) * p.K;
    uint k4 = p.K >> 2u;
    device const ushort4 *g4 = (device const ushort4 *)(wg + er);
    device const ushort4 *u4 = (device const ushort4 *)(wu + er);
    device const float4 *x4 = (device const float4 *)x;
    float ag = 0.0f, au = 0.0f;
    for (uint c = lane; c < k4; c += 32u) {
        ushort4 vg = g4[c], vu = u4[c]; float4 xv = x4[c];
        ag += dot(float4(bf16_to_f32(vg.x), bf16_to_f32(vg.y), bf16_to_f32(vg.z), bf16_to_f32(vg.w)), xv);
        au += dot(float4(bf16_to_f32(vu.x), bf16_to_f32(vu.y), bf16_to_f32(vu.z), bf16_to_f32(vu.w)), xv);
    }
    float rg = simd_sum(ag), ru = simd_sum(au);
    if (lane == 0) act_topk[ulong(slot) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(rg) * ru) : (silu_f(rg) * ru);
}

kernel void be_m_moe_down_weighted_bf16(
    device const uint16_t *wd [[buffer(0)]], device const int *moe_ids [[buffer(1)]],
    device const float *moe_w [[buffer(2)]], device const float *act_topk [[buffer(3)]],
    device float *y_out [[buffer(4)]], device const float *sh_out [[buffer(5)]],
    device const float *sg_logit [[buffer(6)]], constant MoeDnEpP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg;
    if (row >= p.N) return;
    uint k4 = p.K >> 2u;
    float tot = 0.0f;
    for (uint slot = 0u; slot < p.M; ++slot) {
        uint eid = uint(moe_ids[slot]);
        float wt = moe_w[slot];
        device const ushort4 *w4 = (device const ushort4 *)(wd + (ulong(eid) * p.N + row) * p.K);
        device const float4 *x4 = (device const float4 *)(act_topk + ulong(slot) * p.K);
        float acc = 0.0f;
        for (uint c = lane; c < k4; c += 32u) {
            ushort4 v = w4[c];
            acc += dot(float4(bf16_to_f32(v.x), bf16_to_f32(v.y), bf16_to_f32(v.z), bf16_to_f32(v.w)), x4[c]);
        }
        tot = fma(simd_sum(acc), wt, tot);
    }
    if (lane == 0u) {
        float sgv = (p.has_shared != 0u) ? ((p.has_sg != 0u) ? sigmoid_f(sg_logit[0]) : 1.0f) : 0.0f;
        y_out[row] = fma(tot, p.routed_scale, (p.has_shared != 0u) ? (sgv * sh_out[row]) : 0.0f);
    }
}

kernel void be_m_gemv_gguf_q4_0(
    device const MtlGgufQ40 *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u;
    device const MtlGgufQ40 *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float sc = fp16_to_f32(br[b].d);
        uint8_t byte = br[b].qs[lane & 15u];
        int q = (lane < 16u) ? (int(byte & 15u) - 8) : (int(byte >> 4u) - 8);
        acc = fma(float(q) * sc, xr[b * 32u + lane], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_gemv_gguf_q5_0(
    device const MtlGgufQ50 *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u;
    device const MtlGgufQ50 *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float sc = fp16_to_f32(br[b].d);
        uint qh = uint(br[b].qh[0]) | (uint(br[b].qh[1]) << 8u) | (uint(br[b].qh[2]) << 16u) | (uint(br[b].qh[3]) << 24u);
        uint8_t byte = br[b].qs[lane & 15u];
        uint lo4 = (lane < 16u) ? (byte & 15u) : (byte >> 4u);
        int q = int(lo4 | (((qh >> lane) & 1u) << 4u)) - 16;
        acc = fma(float(q) * sc, xr[b * 32u + lane], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_gemv_gguf_q8_0(
    device const MtlGgufQ80 *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u;
    device const MtlGgufQ80 *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float sc = fp16_to_f32(br[b].d);
        acc = fma(float(br[b].qs[lane]) * sc, xr[b * 32u + lane], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_gemv_gguf_q4_k(
    device const MtlGgufQ4K *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    device const MtlGgufQ4K *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float d = fp16_to_f32(br[b].d), dmin = fp16_to_f32(br[b].dmin);
        device const uint8_t *sc = br[b].scales;
        device const uint8_t *qs = br[b].qs;
        for (uint grp = 0; grp < 4u; ++grp) {
            uint is0 = grp * 2u, is1 = is0 + 1u;
            uint8_t s0, m0, s1, m1;
            if (is0 < 4u) { s0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u; }
            else { s0 = (sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u); m0 = (sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u); }
            if (is1 < 4u) { s1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u; }
            else { s1 = (sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u); m1 = (sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u); }
            uint8_t qb = qs[grp * 32u + lane];
            acc = fma(d * float(s0) * float(qb & 15u) - dmin * float(m0), xr[b * 256u + grp * 64u + lane], acc);
            acc = fma(d * float(s1) * float(qb >> 4u)  - dmin * float(m1), xr[b * 256u + grp * 64u + 32u + lane], acc);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_gemv_gguf_q5_k(
    device const MtlGgufQ5K *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    device const MtlGgufQ5K *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float d = fp16_to_f32(br[b].d), dmin = fp16_to_f32(br[b].dmin);
        device const uint8_t *sc = br[b].scales;
        device const uint8_t *qs = br[b].qs;
        uint8_t qhb = br[b].qh[lane];
        for (uint grp = 0; grp < 4u; ++grp) {
            uint is0 = grp * 2u, is1 = is0 + 1u;
            uint8_t s0, m0, s1, m1;
            if (is0 < 4u) { s0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u; }
            else { s0 = (sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u); m0 = (sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u); }
            if (is1 < 4u) { s1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u; }
            else { s1 = (sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u); m1 = (sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u); }
            uint8_t qb = qs[grp * 32u + lane];
            uint q0 = (qb & 15u) + (((qhb >> (grp * 2u)) & 1u) ? 16u : 0u);
            uint q1 = (qb >> 4u) + (((qhb >> (grp * 2u + 1u)) & 1u) ? 16u : 0u);
            acc = fma(d * float(s0) * float(q0) - dmin * float(m0), xr[b * 256u + grp * 64u + lane], acc);
            acc = fma(d * float(s1) * float(q1) - dmin * float(m1), xr[b * 256u + grp * 64u + 32u + lane], acc);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_gemv_gguf_q6_k(
    device const MtlGgufQ6K *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    device const MtlGgufQ6K *br = w + ulong(row) * bpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        float d = fp16_to_f32(br[b].d);
        device const uint8_t *ql = br[b].ql;
        device const uint8_t *qh = br[b].qh;
        device const int8_t *sc = br[b].scales;
        for (uint h = 0; h < 2u; ++h) {
            device const uint8_t *qlh = ql + h * 64u;
            device const uint8_t *qhh = qh + h * 32u;
            device const int8_t *sch = sc + h * 8u;
            uint is = lane >> 4u;
            uint8_t qhb = qhh[lane];
            int q1 = int((qlh[lane]       & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32;
            int q2 = int((qlh[lane + 32u] & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
            int q3 = int((qlh[lane]       >> 4u)   | (((qhb >> 4u) & 3u) << 4u)) - 32;
            int q4 = int((qlh[lane + 32u] >> 4u)   | (((qhb >> 6u) & 3u) << 4u)) - 32;
            uint base = b * 256u + h * 128u + lane;
            acc = fma(d * float(sch[is + 0u]) * float(q1), xr[base +  0u], acc);
            acc = fma(d * float(sch[is + 2u]) * float(q2), xr[base + 32u], acc);
            acc = fma(d * float(sch[is + 4u]) * float(q3), xr[base + 64u], acc);
            acc = fma(d * float(sch[is + 6u]) * float(q4), xr[base + 96u], acc);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

struct BiasP { uint M; uint N; };
kernel void be_m_add_bias_rows(
    device float *y [[buffer(0)]], device const float *bias [[buffer(1)]],
    constant BiasP &p [[buffer(2)]], uint idx [[thread_position_in_grid]])
{
    if (idx < p.M * p.N) y[idx] += bias[idx % p.N];
}

/* Split Qwen3.5 fused q_proj [M, QH, 2, HD] -> (Q, gate) + sigmoid attention gate */
struct SplitQgP { uint M; uint qh; uint hd; };
kernel void be_m_split_q_gate(
    device const float *qg [[buffer(0)]], device float *q_out [[buffer(1)]], device float *g_out [[buffer(2)]],
    constant SplitQgP &p [[buffer(3)]], uint idx [[thread_position_in_grid]])
{
    uint tot = p.M * p.qh * p.hd;
    if (idx >= tot) return;
    uint d = idx % p.hd, hm = idx / p.hd;
    q_out[idx] = qg[hm * (2u * p.hd) + d];
    g_out[idx] = qg[hm * (2u * p.hd) + p.hd + d];
}

struct ElemP { uint n; uint kind; };

kernel void be_m_sigmoid_mul(
    device float *y [[buffer(0)]], device const float *g [[buffer(1)]],
    constant ElemP &p [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    if (i < p.n) y[i] *= sigmoid_f(g[i]);
}

/* LFM2 / LFM2.5 ShortConv causal gated depthwise conv1d across M tokens */
struct ShortConvP { uint M; uint H; uint K; };
kernel void be_m_shortconv_rows(
    device const float *bcx [[buffer(0)]], device const float *conv_w [[buffer(1)]],
    device float *conv_st [[buffer(2)]], device float *out [[buffer(3)]],
    constant ShortConvP &p [[buffer(4)]], uint c [[thread_position_in_grid]])
{
    if (c >= p.H) return;
    uint km1 = p.K - 1u;
    device const float *w = conv_w + ulong(c) * p.K;
    device float *st = conv_st + ulong(c) * km1;
    for (uint m = 0; m < p.M; ++m) {
        device const float *r = bcx + ulong(m) * (3u * p.H);
        float B = r[c], C = r[p.H + c], X = r[2u * p.H + c];
        float bx = B * X;
        float acc = 0.0f;
        for (uint k = 0; k < km1; ++k) {
            acc = fma(st[k], w[k], acc);
            if (k + 1u < km1) st[k] = st[k + 1u];
        }
        acc = fma(bx, w[km1], acc);
        st[km1 - 1u] = bx;
        out[ulong(m) * p.H + c] = C * acc;
    }
}

/* Qwen3.5 GDN Depthwise Conv1d + SiLU */
struct Conv1dP { uint M; uint C; uint K; };
kernel void be_m_conv1d_silu(
    device float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *st [[buffer(2)]],
    constant Conv1dP &p [[buffer(3)]], uint c [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    uint km1 = p.K - 1u;
    device const float *wc = w + ulong(c) * p.K;
    device float *sc = st + ulong(c) * km1;
    for (uint m = 0; m < p.M; ++m) {
        float cur = x[ulong(m) * p.C + c];
        float acc = 0.0f;
        for (uint k = 0; k < km1; ++k) {
            acc = fma(sc[k], wc[k], acc);
            if (k + 1u < km1) sc[k] = sc[k + 1u];
        }
        acc = fma(cur, wc[km1], acc);
        sc[km1 - 1u] = cur;
        x[ulong(m) * p.C + c] = silu_f(acc);
    }
}

/* Qwen3.5 Gated DeltaNet Recurrent Step + RMSNormGated */
struct GdnP { uint M; uint hk; uint hv; uint dk; uint dv; float eps; uint z_sig; };
kernel void be_m_gdn_step(
    device const float *qkv [[buffer(0)]], device const float *z [[buffer(1)]],
    device const float *a_in [[buffer(2)]], device const float *b_in [[buffer(3)]],
    device const float *a_log [[buffer(4)]], device const float *dt_bias [[buffer(5)]],
    device const float *norm_w [[buffer(6)]], device float *ssm_st [[buffer(7)]],
    device float *out [[buffer(8)]], constant GdnP &p [[buffer(9)]],
    uint hv [[threadgroup_position_in_grid]], uint col [[thread_position_in_threadgroup]])
{
    if (hv >= p.hv || col >= p.dv) return;
    threadgroup float sq[128], sk[128], sy[128];
    uint hk = hv / (p.hv / p.hk);
    uint qd = p.hk * p.dk, conv_dim = 2u * qd + p.hv * p.dv;
    float neg_exp_a = -metal::precise::exp(a_log[hv]);
    float dt_b = dt_bias[hv];
    float scale_q = rsqrt(float(p.dk));
    device float *S = ssm_st + ulong(hv) * p.dk * p.dv;

    for (uint m = 0; m < p.M; ++m) {
        device const float *row = qkv + ulong(m) * conv_dim;
        if (col < p.dk) {
            sq[col] = row[hk * p.dk + col];
            sk[col] = row[qd + hk * p.dk + col];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col == 0) {
            float nq = 0.0f, nk = 0.0f;
            for (uint j = 0; j < p.dk; ++j) { nq += sq[j] * sq[j]; nk += sk[j] * sk[j]; }
            float iq = rsqrt(nq + 1e-6f) * scale_q, ik = rsqrt(nk + 1e-6f);
            for (uint j = 0; j < p.dk; ++j) { sq[j] *= iq; sk[j] *= ik; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float a_pre = a_in[ulong(m) * p.hv + hv] + dt_b;
        float sp = (a_pre > 20.0f) ? a_pre : log(1.0f + metal::precise::exp(a_pre));
        float decay = metal::precise::exp(neg_exp_a * sp);
        float beta = sigmoid_f(b_in[ulong(m) * p.hv + hv]);
        float v_col = row[2u * qd + hv * p.dv + col];

        float pred = 0.0f;
        device float *Srow = S + ulong(col) * p.dk;
        for (uint j = 0; j < p.dk; ++j) {
            float sj = Srow[j] * decay;
            Srow[j] = sj;
            pred = fma(sk[j], sj, pred);
        }
        float b_delta = beta * (v_col - pred);
        float y = 0.0f;
        for (uint j = 0; j < p.dk; ++j) {
            float sj = fma(sk[j], b_delta, Srow[j]);
            Srow[j] = sj;
            y = fma(sq[j], sj, y);
        }
        sy[col] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col == 0) {
            float ss = 0.0f;
            for (uint j = 0; j < p.dv; ++j) ss += sy[j] * sy[j];
            sq[0] = rsqrt(ss / float(p.dv) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float z_val = z[(ulong(m) * p.hv + hv) * p.dv + col];
        out[(ulong(m) * p.hv + hv) * p.dv + col] = (sy[col] * sq[0] * norm_w[col]) * (p.z_sig ? sigmoid_f(z_val) : silu_f(z_val));
    }
}

/* 5. Mac Default Q8_0 (INT8) KV Cache Append & Zero-Dequant GQA SDPA */
struct KvAppendP { uint M; uint start_pos; uint kvh; uint hd; uint max_seq; };
kernel void be_m_kv_append_q8(
    device const float *k_src [[buffer(0)]],
    device const float *v_src [[buffer(1)]],
    device int8_t *k_cache [[buffer(2)]],
    device float *k_scale [[buffer(3)]],
    device int8_t *v_cache [[buffer(4)]],
    device float *v_scale [[buffer(5)]],
    constant KvAppendP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gph = p.hd >> 5u;
    uint hg = tgid.x, m = tgid.y;
    if (m >= p.M || hg >= p.kvh * gph) return;
    uint kvh = hg / gph, g = hg - kvh * gph;
    uint pos = p.start_pos + m;
    if (pos >= p.max_seq) return;
    ulong src_o = (ulong(m) * p.kvh + kvh) * p.hd + g * 32u + lane;
    ulong dst_h = ulong(pos) * p.kvh + kvh;
    ulong dst_o = dst_h * p.hd + g * 32u + lane;
    ulong dst_s = dst_h * gph + g;

    float kv = k_src[src_o];
    float kam = simd_max(fabs(kv));
    float ksc = (kam > 0.0f) ? (kam / 127.0f) : 1.0f;
    float kinv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
    k_cache[dst_o] = int8_t(clamp(int(rint(kv * kinv)), -127, 127));
    if (lane == 0) k_scale[dst_s] = ksc;

    float vv = v_src[src_o];
    float vam = simd_max(fabs(vv));
    float vsc = (vam > 0.0f) ? (vam / 127.0f) : 1.0f;
    float vinv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
    v_cache[dst_o] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
    if (lane == 0) v_scale[dst_s] = vsc;
}

struct SdpaP { uint M; uint start_pos; uint qh; uint kvh; uint hd; float scale; float softcap; uint window; uint has_gate; };
kernel void be_m_sdpa_q8(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant SdpaP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint qh = tgid.x, m = tgid.y;
    if (qh >= p.qh || m >= p.M) return;
    uint seq = p.start_pos + m + 1u;
    uint t0 = (p.window > 0u && seq > p.window) ? (seq - p.window) : 0u;
    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float *qp = q + q_off;

    float qv[8], acc[8];
    for (uint g = 0; g < 8u; g++) {
        qv[g] = (g < gph) ? qp[g * 32u + lane] : 0.0f;
        acc[g] = 0.0f;
    }
    float m_max = -INFINITY, l_sum = 0.0f;
    for (uint t = t0; t < seq; t++) {
        ulong kh = ulong(t) * p.kvh + kvh;
        ulong kb = kh * p.hd, sb = kh * gph;
        float dot = 0.0f;
        for (uint g = 0; g < 8u; g++) {
            if (g < gph) dot = fma(qv[g], float(k_cache[kb + g * 32u + lane]) * k_scale[sb + g], dot);
        }
        float score = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) score = p.softcap * tanh(score / p.softcap);
        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = l_sum * alpha + beta;
        for (uint g = 0; g < 8u; g++) {
            if (g < gph) acc[g] = acc[g] * alpha + beta * (float(v_cache[kb + g * 32u + lane]) * v_scale[sb + g]);
        }
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *op = out + q_off;
    device const float *gp = p.has_gate ? (gate + q_off) : nullptr;
    for (uint g = 0; g < 8u; g++) {
        if (g < gph) {
            float v = acc[g] * inv_l;
            if (p.has_gate) v *= sigmoid_f(gp[g * 32u + lane]);
            op[g * 32u + lane] = v;
        }
    }
}

/* 6. Residual Add, MLP Activation, GPU Argmax, and Metal 3 simdgroup_half8x8 -> float8x8 Prefill (M1-M4 BF_MMA=0!) */

/* GPU Argmax across vocab V (float4 vectorized: 4x fewer memory transactions, bit-exact tie-break!) */
kernel void be_m_argmax_f32(
    device const float *logits [[buffer(0)]],
    device int *out_id [[buffer(1)]],
    constant ElemP &p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    float bv = -INFINITY;
    int bi = 0;
    uint n4 = p.n >> 2u;
    device const float4 *l4 = (device const float4 *)logits;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = l4[i];
        uint base = i << 2u;
        if (v.x > bv) { bv = v.x; bi = int(base); }
        if (v.y > bv) { bv = v.y; bi = int(base + 1u); }
        if (v.z > bv) { bv = v.z; bi = int(base + 2u); }
        if (v.w > bv) { bv = v.w; bi = int(base + 3u); }
    }
    for (uint i = (n4 << 2u) + tid; i < p.n; i += 256u) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = int(i); }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[sg] = bv; sm_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tv = (lane < 8u) ? sm_v[lane] : -INFINITY;
        int ti = (lane < 8u) ? sm_i[lane] : 0;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(tv, off);
            int oi = simd_shuffle_xor(ti, off);
            if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
        }
        if (lane == 0) out_id[0] = ti;
    }
}

kernel void be_m_add_f32(device float *dst [[buffer(0)]], device const float *src [[buffer(1)]], constant ElemP &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) dst[i] += src[i];
}

struct ScaleAddP { uint n; float scale; float softcap; };
kernel void be_m_add_scaled_f32(device float *dst [[buffer(0)]], device const float *src [[buffer(1)]], constant ScaleAddP &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) dst[i] = fma(p.scale, src[i], dst[i]);
}

kernel void be_m_logits_post(device float *logits [[buffer(0)]], constant ScaleAddP &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    float v = logits[i] * p.scale;
    if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);
    logits[i] = v;
}

kernel void be_m_mlp_act(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]], device float *out [[buffer(2)]], constant ElemP &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    out[i] = (p.kind == 1u) ? (gelu_tanh_f(g[i]) * u[i]) : (silu_f(g[i]) * u[i]);
}

/* Metal 3 M1-M4 Safe simdgroup_half8x8 -> float8x8 GEMM (zero bfloat MMA, <= 16 KiB TG SRAM!) */
struct M3GemmP { uint M; uint N; uint K; };
kernel void be_m3_half8x8_gemm(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]], /* [N, K] row-major */
    device float *C [[buffer(2)]],      /* [M, N] */
    constant M3GemmP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    /* Tile BM=16, BN=16, BK=16 with 4 simdgroups (16x16 per TG, 1024 B TG SRAM!) */
    threadgroup half sA[16][24]; /* padded +8 for zero bank conflicts! */
    threadgroup half sB[16][24];
    uint bm = tgid.y * 16u, bn = tgid.x * 16u;
    uint sg_r = (sg >> 1u) * 8u, sg_c = (sg & 1u) * 8u;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < p.K; k0 += 16u) {
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint r = idx >> 4u, c = idx & 15u;
            sA[r][c] = (bm + r < p.M && k0 + c < p.K) ? A[(bm + r) * p.K + k0 + c] : half(0);
            sB[r][c] = (bn + r < p.N && k0 + c < p.K) ? B[(bn + r) * p.K + k0 + c] : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 16u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sA[sg_r][kk], 24);
            simdgroup_load(mb, &sB[sg_c][kk], 24, ulong2(0, 0), true); /* transpose B -> [K, N] */
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float sC[16][16];
    simdgroup_store(acc, &sC[sg_r][sg_c], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 256u; idx += 128u) {
        uint r = idx >> 4u, c = idx & 15u;
        if (bm + r < p.M && bn + c < p.N) C[(bm + r) * p.N + bn + c] = sC[r][c];
    }
}

/* M5 INT8 x INT8 -> INT32 Quantized Block Prefill (amortizes BK=64 per FP32 rescale!) */
kernel void be_m5_i8_quant_gemm(
    device const int8_t *A [[buffer(0)]],
    device const float *sA [[buffer(1)]],
    device const int8_t *B [[buffer(2)]],
    device const float *sB [[buffer(3)]],
    device float *C [[buffer(4)]],
    constant M3GemmP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x, m = gid.y;
    if (m >= p.M || n >= p.N) return;
    int32_t acc = 0;
    device const char4 *ar = (device const char4 *)(A + ulong(m) * p.K);
    device const char4 *br = (device const char4 *)(B + ulong(n) * p.K);
    uint k4 = p.K >> 2u;
    for (uint k = 0; k < k4; k++) {
        int4 a4 = int4(ar[k]);
        int4 b4 = int4(br[k]);
        acc += a4.x * b4.x + a4.y * b4.y + a4.z * b4.z + a4.w * b4.w;
    }
    C[ulong(m) * p.N + n] = float(acc) * sA[m] * sB[n];
}

/* Extended GGUF (All 18 IQ/TQ/Microscale/Binary Types in Native Compressed UMA!),
 * JANGH (2/3/4/6/8-bit OddCubicV2 + FWHT-32), JANGT (1.0..3.0-bit FWHT-128 + Outliers),
 * and OCP/MLX MXFP8 (E4M3 + UE8M0 Block-32) Metal Kernels */
struct MtlIqGrids {
    ulong iq2xxs[256];
    ulong iq2xs[512];
    ulong iq2s[1024];
    ulong iq1s[2048];
    uint  iq3xxs[256];
    uint  iq3s[512];
};

inline uint msl_rd_u16(device const uint8_t *p, uint o) { return uint(p[o]) | (uint(p[o + 1u]) << 8u); }
inline uint msl_rd_u32(device const uint8_t *p, uint o) {
    return uint(p[o]) | (uint(p[o + 1u]) << 8u) | (uint(p[o + 2u]) << 16u) | (uint(p[o + 3u]) << 24u);
}
inline uint msl_ksigns(uint v7) { return v7 | ((uint(popcount(v7)) & 1u) << 7u); }
inline float msl_e2m1(uint q) {
    uint m = q & 7u;
    float v = (m < 2u) ? (0.5f * float(m)) : (float(2u + (m & 1u)) * 0.5f * float(1u << ((m >> 1u) - 1u)));
    return (q & 8u) ? -v : v;
}
inline float msl_ue4m3(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint e = (x >> 3u) & 15u, m = x & 7u;
    return (e == 0u) ? (float(m) * (1.0f / 512.0f)) : as_type<float>(((e + 120u) << 23u) | (m << 20u));
}
inline int msl_iq4_lut(uint q) {
    ulong pk = (q & 8u) ? 0x7159453526190D01UL : 0xF6EADDCFBFAD9881UL;
    return int(int8_t((pk >> ((q & 7u) * 8u)) & 0xFFUL));
}
inline uint msl_pow3(uint p) {
    return (p == 0u) ? 1u : ((p == 1u) ? 3u : ((p == 2u) ? 9u : ((p == 3u) ? 27u : 81u)));
}
inline float msl_fp8_e4m3(uint8_t b) {
    uint s = (b & 0x80u) << 24u, e = (b >> 3u) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : ((b & 0x80u ? -1.0f : 1.0f) * float(m) * (1.0f / 512.0f));
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

inline float msl_dequant_gguf_ext(uint gt, device const uint8_t *b, uint i, device const MtlIqGrids *gr) {
    if (gt == 9u) return fp16_to_f32(uint16_t(msl_rd_u16(b, 0u))) * float(int8_t(b[4u + i]));
    if (gt == 15u) return as_type<float>(msl_rd_u32(b, 0u)) * float(int8_t(b[4u + i]));
    if (gt == 16u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, aux = msl_rd_u32(b, 6u + 8u * g);
        uint signs = msl_ksigns((aux >> (7u * l)) & 127u);
        uint mag = uint((gr->iq2xxs[b[2u + 8u * g + l]] >> (8u * j)) & 255UL);
        return d * (0.25f * (0.5f + float(aux >> 28u))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 17u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, q = msl_rd_u16(b, 2u + 8u * g + 2u * l);
        uint ls = (b[66u + g] >> (4u * (l >> 1u))) & 15u, signs = msl_ksigns(q >> 9u);
        uint mag = uint((gr->iq2xs[q & 511u] >> (8u * j)) & 255UL);
        return d * (0.25f * (0.5f + float(ls))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 22u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u;
        uint idx = uint(b[2u + 4u * g + l]) | (((uint(b[66u + g]) >> (2u * l)) & 3u) << 8u);
        uint ls = (b[74u + g] >> (4u * (l >> 1u))) & 15u, signs = b[34u + 4u * g + l];
        uint mag = uint((gr->iq2s[idx] >> (8u * j)) & 255UL);
        return d * (0.25f * (0.5f + float(ls))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 18u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, aux = msl_rd_u32(b, 66u + 4u * g);
        uint mag = (gr->iq3xxs[b[2u + 8u * g + 2u * l + (j >> 2u)]] >> (8u * (j & 3u))) & 255u;
        uint signs = msl_ksigns((aux >> (7u * l)) & 127u);
        return d * (0.5f * (0.5f + float(aux >> 28u))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 21u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, sub = j >> 2u;
        uint sc = (b[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u;
        uint idx = uint(b[2u + 8u * g + 2u * l + sub]) | (((uint(b[66u + g]) >> (2u * l + sub)) & 1u) << 8u);
        uint mag = (gr->iq3s[idx] >> (8u * (j & 3u))) & 255u, signs = b[74u + 4u * g + l];
        return d * float(1u + 2u * sc) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 19u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, qh = msl_rd_u16(b, 34u + 2u * g);
        uint idx = uint(b[2u + 4u * g + l]) | (((qh >> (3u * l)) & 7u) << 8u);
        int gv = int(int8_t((gr->iq1s[idx] >> (8u * j)) & 255UL));
        return d * float(2u * ((qh >> 12u) & 7u) + 1u) * (float(gv) + ((qh & 0x8000u) ? -0.125f : 0.125f));
    }
    if (gt == 29u) {
        uint s0 = msl_rd_u16(b, 48u), s1 = msl_rd_u16(b, 50u), s2 = msl_rd_u16(b, 52u), s3 = msl_rd_u16(b, 54u);
        float d = fp16_to_f32(uint16_t((s0 >> 12u) | ((s1 >> 8u) & 0xF0u) | ((s2 >> 4u) & 0xF00u) | (s3 & 0xF000u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, sh4 = 4u * (l & 1u);
        uint qh = b[32u + 2u * g + (l >> 1u)], idx = uint(b[4u * g + l]) | (((qh >> sh4) & 7u) << 8u);
        uint sc = (msl_rd_u16(b, 48u + 2u * (g >> 1u)) >> (6u * (g & 1u) + 3u * (l >> 1u))) & 7u;
        int gv = int(int8_t((gr->iq1s[idx] >> (8u * j)) & 255UL));
        return d * float(2u * sc + 1u) * (float(gv) + ((qh & (8u << sh4)) ? -0.125f : 0.125f));
    }
    if (gt == 23u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 0u)));
        uint g = i >> 5u, h = msl_rd_u16(b, 2u);
        uint sc = ((b[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((h >> (2u * g)) & 3u) << 4u);
        uint q = (b[8u + 16u * g + (i & 15u)] >> (4u * ((i & 31u) >> 4u))) & 15u;
        return d * float(int(sc) - 32) * float(msl_iq4_lut(q));
    }
    if (gt == 34u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 52u)));
        uint byte = (i < 160u) ? b[i & 31u] : ((i < 240u) ? b[32u + ((i - 160u) & 15u)] : b[48u + ((i - 240u) & 3u)]);
        uint p = (i < 160u) ? (i >> 5u) : ((i < 240u) ? ((i - 160u) >> 4u) : ((i - 240u) >> 2u));
        return float(int((3u * ((byte * msl_pow3(p)) & 255u)) >> 8u) - 1) * d;
    }
    if (gt == 35u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 64u)));
        uint q = (b[32u * (i >> 7u) + (i & 31u)] >> (2u * ((i & 127u) >> 5u))) & 3u;
        return float(int(q) - 1) * d;
    }
    if (gt == 39u) {
        uint e = b[0]; float d = as_type<float>((e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23u));
        uint q = (b[1u + (i & 15u)] >> (4u * (i >> 4u))) & 15u;
        return (2.0f * msl_e2m1(q)) * d;
    }
    if (gt == 40u) {
        uint s = i >> 4u, j = i & 15u;
        uint q = (b[4u + 8u * s + (j & 7u)] >> (4u * (j >> 3u))) & 15u;
        return msl_e2m1(q) * msl_ue4m3(b[s]);
    }
    if (gt == 41u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 0u)));
        return (((b[2u + (i >> 3u)] >> (i & 7u)) & 1u) != 0u) ? d : -d;
    }
    if (gt == 42u || gt == 142u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 0u)));
        uint q = (b[2u + (i >> 2u)] >> (2u * (i & 3u))) & 3u;
        return float(int(q) - 1) * d;
    }
    if (gt == 143u) {
        float d = fp16_to_f32(uint16_t(msl_rd_u16(b, 26u)));
        uint byte = (i < 80u) ? b[i & 15u] : ((i < 120u) ? b[16u + ((i - 80u) & 7u)] : b[24u + ((i - 120u) & 1u)]);
        uint p = (i < 80u) ? (i >> 4u) : ((i < 120u) ? ((i - 80u) >> 3u) : ((i - 120u) >> 1u));
        return float(int((3u * ((byte * msl_pow3(p)) & 255u)) >> 8u) - 1) * d;
    }
    return 0.0f;
}

kernel void be_m_gemv_gguf_ext(
    device const uint8_t *w [[buffer(0)]], device const MtlIqGrids *gr [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
    constant GemvP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K / p.gs;
    device const uint8_t *rp = w + ulong(row) * bpr * p.wpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        device const uint8_t *bp = rp + ulong(b) * p.wpr;
        uint bk = b * p.gs;
        for (uint i = lane; i < p.gs; i += 32u) acc = fma(msl_dequant_gguf_ext(p.bits, bp, i, gr), xr[bk + i], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0u) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_fwht32_rows(
    device const float *x [[buffer(0)]], device float *out [[buffer(1)]],
    constant ElemP &p [[buffer(2)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, m = tgid.y;
    if ((blk * 32u) >= p.n) return;
    ulong idx = ulong(m) * p.n + blk * 32u + lane;
    float v = x[idx];
    for (ushort st = 1; st <= 16; st <<= 1) {
        float pv = simd_shuffle_xor(v, st);
        v = ((lane & uint(st)) != 0u) ? (pv - v) : (v + pv);
    }
    out[idx] = v * 0.17677669529663689f;
}

kernel void be_m_gemv_jangh(
    device const uint *w [[buffer(0)]], device const uint16_t *scales [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
    constant GemvP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    device const uint *wr = w + ulong(row) * p.wpr;
    device const float *xr = x + ulong(m) * p.K;
    uint mask = (1u << p.bits) - 1u;
    float ctr = 0.5f * float(mask);
    float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
    float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    float acc = 0.0f;
    for (uint c = lane; c < p.K; c += 32u) {
        uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        float u = float(q & mask) - ctr;
        acc = fma(u * fma(beta, u * u, alpha), xr[c], acc);
    }
    float s = simd_sum(acc) * fp16_to_f32(scales[row]);
    if (lane == 0u) y[ulong(m) * p.N + row] = s;
}

struct JangtRotP { uint M; uint K; uint O; uint has_cs; uint has_ocol; };
kernel void be_m_jangt_rot128(
    device const float *x [[buffer(0)]], device const float *su [[buffer(1)]],
    device const float *cs [[buffer(2)]], device const int *ocol [[buffer(3)]],
    device float *x_rot [[buffer(4)]], constant JangtRotP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, m = tgid.y;
    if (m >= p.M || (blk * 128u) >= p.K) return;
    uint base = blk * 128u + lane * 4u;
    device const float *xm = x + ulong(m) * p.K;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (uint r = 0; r < 4u; ++r) {
        uint k = base + r;
        bool is_out = false;
        if (p.has_ocol != 0u) {
            for (uint o = 0; o < p.O; ++o) if (ocol[o] == int(k)) { is_out = true; break; }
        }
        float val = is_out ? 0.0f : (xm[k] * su[k] * (p.has_cs ? cs[k] : 1.0f));
        if (r == 0u) v0 = val; else if (r == 1u) v1 = val; else if (r == 2u) v2 = val; else v3 = val;
    }
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3; }
    for (ushort st = 1; st <= 16; st <<= 1) {
        float p0 = simd_shuffle_xor(v0, st), p1 = simd_shuffle_xor(v1, st);
        float p2 = simd_shuffle_xor(v2, st), p3 = simd_shuffle_xor(v3, st);
        bool hi = (lane & uint(st)) != 0u;
        v0 = hi ? (p0 - v0) : (v0 + p0); v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2); v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    device float *dst = x_rot + ulong(m) * p.K + base;
    dst[0] = v0 * 0.08838834764831845f; dst[1] = v1 * 0.08838834764831845f;
    dst[2] = v2 * 0.08838834764831845f; dst[3] = v3 * 0.08838834764831845f;
}

struct JangtGemvP { uint M; uint N; uint K; uint W; uint O; uint b2; uint mul; uint has_out; float mu0; float mu1; float isd0; float isd1; };
kernel void be_m_gemv_jangt(
    device const uint *jt_packed [[buffer(0)]], device const float *jt_scale [[buffer(1)]],
    device const int *jt_ocol [[buffer(2)]], device const uint16_t *jt_wout [[buffer(3)]],
    device const float *x_orig [[buffer(4)]], device const float *x_rot [[buffer(5)]],
    device float *y [[buffer(6)]], constant JangtGemvP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    device const uint *wr = jt_packed + ulong(row) * p.W;
    device const float *xr = x_rot + ulong(m) * p.K, *xo = x_orig + ulong(m) * p.K;
    uint hk = p.K >> 1u;
    float acc = 0.0f;
    for (uint t = lane; t < hk; t += 32u) {
        uint off = t * p.b2 - ((p.b2 & 1u) * (t & 1u));
        uint wi = off >> 5u, sh = off & 31u;
        uint st = wr[wi] >> sh;
        if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
        uint pr = (((st & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
        float a0 = (fp16_to_f32(uint16_t(pr & 0xFFFFu)) - p.mu0) * p.isd0;
        float a1 = (fp16_to_f32(uint16_t(pr >> 16u)) - p.mu1) * p.isd1;
        acc = fma(a0, xr[2u * t], fma(a1, xr[2u * t + 1u], acc));
    }
    float osum = 0.0f;
    if (p.has_out != 0u && p.O > 0u) {
        device const uint16_t *wo = jt_wout + ulong(row) * p.O;
        for (uint o = lane; o < p.O; o += 32u) {
            int col = jt_ocol[o];
            if (col >= 0 && uint(col) < p.K) osum = fma(xo[col], fp16_to_f32(wo[o]), osum);
        }
    }
    float tot = simd_sum(acc) * jt_scale[row] + simd_sum(osum);
    if (lane == 0u) y[ulong(m) * p.N + row] = tot;
}

kernel void be_m_gemv_mxfp8(
    device const uint8_t *w [[buffer(0)]], device const uint8_t *scales [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
    constant GemvP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint gpr = p.K >> 5u;
    device const uint8_t *wr = w + ulong(row) * p.K, *sr = scales + ulong(row) * gpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    for (uint g = 0; g < gpr; ++g) {
        uint e = sr[g];
        float sc = (e == 0u) ? 0.0f : as_type<float>(e << 23u);
        acc = fma(msl_fp8_e4m3(wr[g * 32u + lane]) * sc, xr[g * 32u + lane], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0u) y[ulong(m) * p.N + row] = s;
}

/* 3D Sparse MoE JANGT Rotate-128 per selected expert (zeroing expert's outlier cols before FWHT-128) */
struct MoeJangtRotP { uint top_k; uint K; uint O; uint has_ocol; };
kernel void be_m_moe_jangt_rot128(
    device const float *x [[buffer(0)]],
    device const float *su [[buffer(1)]],
    device const int *ocol_3d [[buffer(2)]],
    device const int *top_ids [[buffer(3)]],
    device float *x_rot [[buffer(4)]],
    constant MoeJangtRotP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, slot = tgid.y;
    if (slot >= p.top_k || (blk * 128u) >= p.K) return;
    uint ex = uint(max(top_ids[slot], 0));
    device const int *e_ocol = ocol_3d + ulong(ex) * p.O;
    uint base = blk * 128u + lane * 4u;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (uint r = 0; r < 4u; ++r) {
        uint k = base + r;
        bool is_out = false;
        if (p.has_ocol != 0u) {
            for (uint o = 0; o < p.O; ++o) if (e_ocol[o] == int(k)) { is_out = true; break; }
        }
        float val = is_out ? 0.0f : (x[k] * su[k]);
        if (r == 0u) v0 = val; else if (r == 1u) v1 = val; else if (r == 2u) v2 = val; else v3 = val;
    }
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3; }
    for (ushort st = 1; st <= 16; st <<= 1) {
        float p0 = simd_shuffle_xor(v0, st), p1 = simd_shuffle_xor(v1, st);
        float p2 = simd_shuffle_xor(v2, st), p3 = simd_shuffle_xor(v3, st);
        bool hi = (lane & uint(st)) != 0u;
        v0 = hi ? (p0 - v0) : (v0 + p0); v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2); v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    device float *dst = x_rot + ulong(slot) * p.K + base;
    dst[0] = v0 * 0.08838834764831845f; dst[1] = v1 * 0.08838834764831845f;
    dst[2] = v2 * 0.08838834764831845f; dst[3] = v3 * 0.08838834764831845f;
}

/* 1-Launch Dual Gate+Up JANGT Rotate-128 per selected expert (reads x ONCE instead of twice!) */
kernel void be_m_moe_jangt_rot128_dual(
    device const float *x [[buffer(0)]],
    device const float *g_su [[buffer(1)]],
    device const int *g_ocol [[buffer(2)]],
    device const float *u_su [[buffer(3)]],
    device const int *u_ocol [[buffer(4)]],
    device const int *top_ids [[buffer(5)]],
    device float *x_rot_g [[buffer(6)]],
    device float *x_rot_u [[buffer(7)]],
    constant MoeJangtRotP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, slot = tgid.y;
    if (slot >= p.top_k || (blk * 128u) >= p.K) return;
    uint ex = uint(max(top_ids[slot], 0));
    device const int *go = g_ocol + ulong(ex) * p.O;
    device const int *uo = u_ocol + ulong(ex) * p.O;
    uint base = blk * 128u + lane * 4u;
    float4 xv = *(device const float4 *)(x + base);
    float4 sg = *(device const float4 *)(g_su + base);
    float4 su = *(device const float4 *)(u_su + base);
    float g0 = xv.x * sg.x, g1 = xv.y * sg.y, g2 = xv.z * sg.z, g3 = xv.w * sg.w;
    float u0 = xv.x * su.x, u1 = xv.y * su.y, u2 = xv.z * su.z, u3 = xv.w * su.w;
    if (p.has_ocol != 0u) {
        for (uint o = 0u; o < p.O; ++o) {
            int cg = go[o], cu = uo[o];
            if (cg == int(base + 0u)) g0 = 0.0f; else if (cg == int(base + 1u)) g1 = 0.0f;
            else if (cg == int(base + 2u)) g2 = 0.0f; else if (cg == int(base + 3u)) g3 = 0.0f;
            if (cu == int(base + 0u)) u0 = 0.0f; else if (cu == int(base + 1u)) u1 = 0.0f;
            else if (cu == int(base + 2u)) u2 = 0.0f; else if (cu == int(base + 3u)) u3 = 0.0f;
        }
    }
    { float a0 = g0 + g1, a1 = g0 - g1, a2 = g2 + g3, a3 = g2 - g3; g0 = a0 + a2; g1 = a1 + a3; g2 = a0 - a2; g3 = a1 - a3; }
    { float a0 = u0 + u1, a1 = u0 - u1, a2 = u2 + u3, a3 = u2 - u3; u0 = a0 + a2; u1 = a1 + a3; u2 = a0 - a2; u3 = a1 - a3; }
    for (ushort st = 1; st <= 16; st <<= 1) {
        bool hi = (lane & uint(st)) != 0u;
        float pg0 = simd_shuffle_xor(g0, st), pg1 = simd_shuffle_xor(g1, st), pg2 = simd_shuffle_xor(g2, st), pg3 = simd_shuffle_xor(g3, st);
        g0 = hi ? (pg0 - g0) : (g0 + pg0); g1 = hi ? (pg1 - g1) : (g1 + pg1); g2 = hi ? (pg2 - g2) : (g2 + pg2); g3 = hi ? (pg3 - g3) : (g3 + pg3);
        float pu0 = simd_shuffle_xor(u0, st), pu1 = simd_shuffle_xor(u1, st), pu2 = simd_shuffle_xor(u2, st), pu3 = simd_shuffle_xor(u3, st);
        u0 = hi ? (pu0 - u0) : (u0 + pu0); u1 = hi ? (pu1 - u1) : (u1 + pu1); u2 = hi ? (pu2 - u2) : (u2 + pu2); u3 = hi ? (pu3 - u3) : (u3 + pu3);
    }
    constexpr float kInvS128 = 0.08838834764831845f;
    *(device float4 *)(x_rot_g + ulong(slot) * p.K + base) = float4(g0, g1, g2, g3) * kInvS128;
    *(device float4 *)(x_rot_u + ulong(slot) * p.K + base) = float4(u0, u1, u2, u3) * kInvS128;
}

/* 3D Sparse MoE JANGT Fused Gate + Up + SiLU/GEGLU (2 SGs x 2 rows/SG = 4 rows/TG, branchless 64-bit unpack!) */
struct MoeJangtGuP {
    uint top_k; uint N; uint K; uint W; uint O;
    uint b2; uint mul; uint has_out; uint act_kind;
    float mu0; float mu1; float isd0; float isd1;
};
kernel void be_m_moe_gu_jangt(
    device const uint *g_packed [[buffer(0)]], device const float *g_scale [[buffer(1)]],
    device const int *g_ocol [[buffer(2)]],    device const uint16_t *g_wout [[buffer(3)]],
    device const uint *u_packed [[buffer(4)]], device const float *u_scale [[buffer(5)]],
    device const int *u_ocol [[buffer(6)]],    device const uint16_t *u_wout [[buffer(7)]],
    device const int *top_ids [[buffer(8)]],
    device const float *x_orig [[buffer(9)]],
    device const float *x_rot_g [[buffer(10)]],
    device const float *x_rot_u [[buffer(11)]],
    device float *act_out [[buffer(12)]],
    constant MoeJangtGuP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u, slot = tgid.y;
    if (r0 >= p.N || slot >= p.top_k) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint ex = uint(max(top_ids[slot], 0));
    ulong er0 = ulong(ex) * p.N + r0, er1 = ulong(ex) * p.N + r1;
    device const uint *wg0 = g_packed + er0 * p.W, *wg1 = g_packed + er1 * p.W;
    device const uint *wu0 = u_packed + er0 * p.W, *wu1 = u_packed + er1 * p.W;
    device const float2 *xrg2 = (device const float2 *)(x_rot_g + ulong(slot) * p.K);
    device const float2 *xru2 = (device const float2 *)(x_rot_u + ulong(slot) * p.K);
    uint hk = p.K >> 1u;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if (p.b2 == 3u && (p.K & 3u) == 0u) {
        /* Low-Register (~30 reg, 100% Occupancy!) 2-Pair (= 4 weights, 6-bit stride!) Fast Path:
         * ZERO ulong shifts, coalesced L1 word broadcast, float4 X loads, hardware half2 -> float2, factored mu/isd! */
        uint qk = p.K >> 2u;
        device const float4 *xrg4 = (device const float4 *)(x_rot_g + ulong(slot) * p.K);
        device const float4 *xru4 = (device const float4 *)(x_rot_u + ulong(slot) * p.K);
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float s_xg = 0.0f, s_xu = 0.0f;
        for (uint k = lane; k < qk; k += 32u) {
            uint off = k * 6u;
            uint wi = off >> 5u, sh = off & 31u;
            bool need_hi = (sh > 18u) && (wi + 1u < p.W);
            uint rsh = 32u - sh;
            float4 xgs = xrg4[k] * isd4;
            float4 xus = xru4[k] * isd4;
            s_xg += dot(xgs, mu4);
            s_xu += dot(xus, mu4);
            uint bg0 = (wg0[wi] >> sh) | (need_hi ? (wg0[wi + 1u] << rsh) : 0u);
            uint bg1 = (wg1[wi] >> sh) | (need_hi ? (wg1[wi + 1u] << rsh) : 0u);
            uint bu0 = (wu0[wi] >> sh) | (need_hi ? (wu0[wi + 1u] << rsh) : 0u);
            uint bu1 = (wu1[wi] >> sh) | (need_hi ? (wu1[wi + 1u] << rsh) : 0u);
            uint pg0e = (((bg0 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pg0o = ((((bg0 >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pg1e = (((bg1 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pg1o = ((((bg1 >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pu0e = (((bu0 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pu0o = ((((bu0 >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pu1e = (((bu1 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pu1o = ((((bu1 >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            ag0 += dot(float4(float2(as_type<half2>(pg0e)), float2(as_type<half2>(pg0o))), xgs);
            ag1 += dot(float4(float2(as_type<half2>(pg1e)), float2(as_type<half2>(pg1o))), xgs);
            au0 += dot(float4(float2(as_type<half2>(pu0e)), float2(as_type<half2>(pu0o))), xus);
            au1 += dot(float4(float2(as_type<half2>(pu1e)), float2(as_type<half2>(pu1o))), xus);
        }
        ag0 -= s_xg; ag1 -= s_xg; au0 -= s_xu; au1 -= s_xu;
    } else {
        const float2 isd2 = float2(p.isd0, p.isd1), mu2 = float2(p.mu0, p.mu1);
        for (uint t = lane; t < hk; t += 32u) {
            uint off = t * p.b2 - ((p.b2 & 1u) * (t & 1u));
            uint wi = off >> 5u, sh = off & 31u;
            bool has_hi = (wi + 1u < p.W);
            float2 xg = xrg2[t], xu = xru2[t];
            uint stg0 = uint((ulong(wg0[wi]) | (ulong(has_hi ? wg0[wi + 1u] : 0u) << 32u)) >> sh);
            uint stu0 = uint((ulong(wu0[wi]) | (ulong(has_hi ? wu0[wi + 1u] : 0u) << 32u)) >> sh);
            uint stg1 = uint((ulong(wg1[wi]) | (ulong(has_hi ? wg1[wi + 1u] : 0u) << 32u)) >> sh);
            uint stu1 = uint((ulong(wu1[wi]) | (ulong(has_hi ? wu1[wi + 1u] : 0u) << 32u)) >> sh);
            uint prg0 = (((stg0 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pru0 = (((stu0 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint prg1 = (((stg1 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pru1 = (((stu1 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            ag0 += dot((float2(as_type<half2>(prg0)) - mu2) * isd2, xg);
            au0 += dot((float2(as_type<half2>(pru0)) - mu2) * isd2, xu);
            ag1 += dot((float2(as_type<half2>(prg1)) - mu2) * isd2, xg);
            au1 += dot((float2(as_type<half2>(pru1)) - mu2) * isd2, xu);
        }
    }
    float og0 = 0.0f, ou0 = 0.0f, og1 = 0.0f, ou1 = 0.0f;
    if (p.has_out != 0u && p.O > 0u) {
        device const int *goc = g_ocol + ulong(ex) * p.O, *uoc = u_ocol + ulong(ex) * p.O;
        device const uint16_t *gwo0 = g_wout + er0 * p.O, *uwo0 = u_wout + er0 * p.O;
        device const uint16_t *gwo1 = g_wout + er1 * p.O, *uwo1 = u_wout + er1 * p.O;
        for (uint o = lane; o < p.O; o += 32u) {
            int cg = goc[o], cu = uoc[o];
            if (cg >= 0 && uint(cg) < p.K) { float xv = x_orig[cg]; og0 = fma(xv, fp16_to_f32(gwo0[o]), og0); og1 = fma(xv, fp16_to_f32(gwo1[o]), og1); }
            if (cu >= 0 && uint(cu) < p.K) { float xv = x_orig[cu]; ou0 = fma(xv, fp16_to_f32(uwo0[o]), ou0); ou1 = fma(xv, fp16_to_f32(uwo1[o]), ou1); }
        }
    }
    float gv0 = simd_sum(ag0) * g_scale[er0] + simd_sum(og0);
    float uv0 = simd_sum(au0) * u_scale[er0] + simd_sum(ou0);
    float gv1 = simd_sum(ag1) * g_scale[er1] + simd_sum(og1);
    float uv1 = simd_sum(au1) * u_scale[er1] + simd_sum(ou1);
    if (lane == 0u) {
        act_out[ulong(slot) * p.N + r0] = (p.act_kind == 1u) ? (gelu_tanh_f(gv0) * uv0) : (silu_f(gv0) * uv0);
        if (r0 + 1u < p.N) act_out[ulong(slot) * p.N + r0 + 1u] = (p.act_kind == 1u) ? (gelu_tanh_f(gv1) * uv1) : (silu_f(gv1) * uv1);
    }
}

/* 3D Sparse MoE JANGH Weighted Down Projection (Fused FWHT-32 in 2 KiB TG SRAM + 4 rows/SG + Branchless 4-wide SIMD!) */
inline float4 jh2_unpack4(uint b) {
    uint4 q = (uint4(b) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    float4 mag = select(float4(1.51044375f), float4(0.45283125f), ((q ^ (q >> 1u)) & 1u) != 0u);
    return select(-mag, mag, (q & 2u) != 0u);
}
inline float qdot_jh2_16(uint w, thread const float4 x[4]) {
    return dot(jh2_unpack4(w), x[0])
         + dot(jh2_unpack4(w >> 8u), x[1])
         + dot(jh2_unpack4(w >> 16u), x[2])
         + dot(jh2_unpack4(w >> 24u), x[3]);
}

struct MoeDnJhP { uint M; uint N; uint K; uint bits; uint wpr; uint do_fwht32; float routed_scale; uint has_shared; uint has_sg; };
kernel void be_m_moe_dn_jangh(
    device const uint *d_packed [[buffer(0)]],
    device const uint16_t *d_scales [[buffer(1)]],
    device const int *top_ids [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const float *act_in [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    device const float *sh_out [[buffer(6)]],
    device const float *sg_logit [[buffer(7)]],
    constant MoeDnJhP &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 2 SGs x 4 rows/SG = 8 rows/TG (64 threads/TG); inline FWHT-32 into 2 KiB s_x[512] kills p_fwht32! */
    threadgroup float s_x[512];
    uint r0 = (tgid * 2u + sg) * 4u;
    bool valid_sg = (r0 < p.N);
    uint last = valid_sg ? min(3u, p.N - 1u - r0) : 0u;
    uint o1 = min(1u, last), o2 = min(2u, last), o3 = last;
    const bool use_tg_fwht = (p.do_fwht32 != 0u && p.K <= 512u && (p.K & 31u) == 0u);
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    uint mask = (1u << p.bits) - 1u;
    float ctr = 0.5f * float(mask);
    float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
    float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));

    for (uint slot = 0u; slot < p.M; ++slot) {
        if (use_tg_fwht) {
            uint nblk = p.K >> 5u;
            for (uint blk = sg; blk < nblk; blk += 2u) {
                float v = act_in[ulong(slot) * p.K + blk * 32u + lane];
                for (ushort st = 1; st <= 16; st <<= 1) {
                    float pv = simd_shuffle_xor(v, st);
                    v = ((lane & uint(st)) != 0u) ? (pv - v) : (v + pv);
                }
                s_x[blk * 32u + lane] = v * 0.17677669529663689f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid_sg) {
            uint ex = uint(max(top_ids[slot], 0));
            float wt = top_w[slot];
            ulong e0 = ulong(ex) * p.N + r0;
            ulong e1 = e0 + o1, e2 = e0 + o2, e3 = e0 + o3;
            device const uint *w0 = d_packed + e0 * p.wpr, *w1 = d_packed + e1 * p.wpr;
            device const uint *w2 = d_packed + e2 * p.wpr, *w3 = d_packed + e3 * p.wpr;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (p.bits == 2u && (p.K & 15u) == 0u) {
                uint n16 = p.K >> 4u;
                for (uint ig = lane; ig < n16; ig += 32u) {
                    float4 xv[4];
                    if (use_tg_fwht) {
                        threadgroup const float4 *x4 = (threadgroup const float4 *)(s_x + (ig << 4u));
                        xv[0] = x4[0]; xv[1] = x4[1]; xv[2] = x4[2]; xv[3] = x4[3];
                    } else {
                        device const float4 *x4 = (device const float4 *)(act_in + ulong(slot) * p.K + (ig << 4u));
                        xv[0] = x4[0]; xv[1] = x4[1]; xv[2] = x4[2]; xv[3] = x4[3];
                    }
                    a0 += qdot_jh2_16(w0[ig], xv);
                    a1 += qdot_jh2_16(w1[ig], xv);
                    a2 += qdot_jh2_16(w2[ig], xv);
                    a3 += qdot_jh2_16(w3[ig], xv);
                }
            } else {
                device const float *xr = act_in + ulong(slot) * p.K;
                for (uint c = lane; c < p.K; c += 32u) {
                    uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
                    float xv = use_tg_fwht ? s_x[c] : xr[c];
                    uint q0 = w0[wi] >> sh, q1 = w1[wi] >> sh, q2 = w2[wi] >> sh, q3 = w3[wi] >> sh;
                    if (sh + p.bits > 32u) {
                        uint rsh = 32u - sh;
                        q0 |= w0[wi+1u] << rsh; q1 |= w1[wi+1u] << rsh; q2 |= w2[wi+1u] << rsh; q3 |= w3[wi+1u] << rsh;
                    }
                    float u0 = float(q0 & mask) - ctr, u1 = float(q1 & mask) - ctr;
                    float u2 = float(q2 & mask) - ctr, u3 = float(q3 & mask) - ctr;
                    a0 = fma(u0 * fma(beta, u0 * u0, alpha), xv, a0);
                    a1 = fma(u1 * fma(beta, u1 * u1, alpha), xv, a1);
                    a2 = fma(u2 * fma(beta, u2 * u2, alpha), xv, a2);
                    a3 = fma(u3 * fma(beta, u3 * u3, alpha), xv, a3);
                }
            }
            t0 = fma(simd_sum(a0) * fp16_to_f32(d_scales[e0]), wt, t0);
            t1 = fma(simd_sum(a1) * fp16_to_f32(d_scales[e1]), wt, t1);
            t2 = fma(simd_sum(a2) * fp16_to_f32(d_scales[e2]), wt, t2);
            t3 = fma(simd_sum(a3) * fp16_to_f32(d_scales[e3]), wt, t3);
        }
        if (use_tg_fwht) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_sg && lane == 0u) {
        float sgv = (p.has_shared != 0u) ? ((p.has_sg != 0u) ? sigmoid_f(sg_logit[0]) : 1.0f) : 0.0f;
        y_out[r0] = fma(t0, p.routed_scale, (p.has_shared != 0u) ? (sgv * sh_out[r0]) : 0.0f);
        if (last >= 1u) y_out[r0 + 1u] = fma(t1, p.routed_scale, (p.has_shared != 0u) ? (sgv * sh_out[r0 + 1u]) : 0.0f);
        if (last >= 2u) y_out[r0 + 2u] = fma(t2, p.routed_scale, (p.has_shared != 0u) ? (sgv * sh_out[r0 + 2u]) : 0.0f);
        if (last >= 3u) y_out[r0 + 3u] = fma(t3, p.routed_scale, (p.has_shared != 0u) ? (sgv * sh_out[r0 + 3u]) : 0.0f);
    }
}

/* Qwen4 4-Stream Bottleneck mHC + Gated Shared Expert + PLE Kernels */
struct HcP { uint M; uint H; uint hc_count; float eps; uint unit_off; };
kernel void be_m_hc_tile(
    device const float *x [[buffer(0)]], device float *hc [[buffer(1)]],
    constant HcP &p [[buffer(2)]], uint idx [[thread_position_in_grid]])
{
    uint tot = p.M * p.hc_count * p.H;
    if (idx >= tot) return;
    uint d = idx % p.H;
    uint m = idx / (p.hc_count * p.H);
    hc[idx] = x[ulong(m) * p.H + d];
}

kernel void be_m_hc_norm_ubar(
    device const float *hc [[buffer(0)]], device const float *nw [[buffer(1)]],
    device float *u_out [[buffer(2)]], device float *ubar_out [[buffer(3)]],
    constant HcP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint s = tgid.x, m = tgid.y;
    if (s >= p.hc_count || m >= p.M) return;
    threadgroup float sm[8];
    ulong base = (ulong(m) * p.hc_count + s) * p.H;
    ulong woff = ulong(s) * p.H;
    float ss = 0.0f;
    for (uint i = tid; i < p.H; i += 256u) { float v = hc[base + i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0], inv_hc = 1.0f / float(p.hc_count);
    for (uint i = tid; i < p.H; i += 256u) {
        float wt = nw[woff + i] + (p.unit_off ? 1.0f : 0.0f);
        float uv = hc[base + i] * inv * wt;
        u_out[base + i] = uv;
        ubar_out[base + i] = uv * inv_hc;
    }
}

kernel void be_m_silu_inplace(
    device float *x [[buffer(0)]], constant ElemP &p [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    if (i < p.n) x[i] = silu_f(x[i]);
}

kernel void be_m_hc_collapse(
    device const float *u [[buffer(0)]], device const float *m_raw [[buffer(1)]],
    device float *x_out [[buffer(2)]], constant HcP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.M * p.H;
    if (idx >= tot) return;
    uint d = idx % p.H, m = idx / p.H;
    ulong base = ulong(m) * p.hc_count * p.H;
    float acc = 0.0f;
    for (uint s = 0; s < p.hc_count; ++s) {
        ulong o = base + ulong(s) * p.H + d;
        acc = fma(sigmoid_f(m_raw[o]), u[o], acc);
    }
    x_out[idx] = acc / float(p.hc_count);
}

kernel void be_m_hc_inject(
    device float *hc [[buffer(0)]], device const float *alpha_raw [[buffer(1)]],
    device const float *y [[buffer(2)]], constant HcP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.M * p.hc_count * p.H;
    if (idx >= tot) return;
    uint d = idx % p.H;
    uint ms = idx / p.H;
    uint s = ms % p.hc_count, m = ms / p.hc_count;
    float a = 2.0f * sigmoid_f(alpha_raw[ulong(m) * p.hc_count + s]);
    hc[idx] = fma(a, y[ulong(m) * p.H + d], hc[idx]);
}

struct SharedGateP { uint M; uint H; };
kernel void be_m_shared_gate_add(
    device float *down [[buffer(0)]], device const float *sh_out [[buffer(1)]],
    device const float *sg_logit [[buffer(2)]], constant SharedGateP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.M * p.H;
    if (idx >= tot) return;
    uint m = idx / p.H;
    down[idx] = fma(sigmoid_f(sg_logit[m]), sh_out[idx], down[idx]);
}

struct PleInjectP { uint M; uint H; uint hc_count; uint conv_k; uint dilation; float eps; uint unit_off; };
kernel void be_m_ple_inject(
    device float *hc [[buffer(0)]],
    device const float *k_raw [[buffer(1)]],
    device const float *v_base [[buffer(2)]],
    device const float *nk_w [[buffer(3)]],
    device const float *nq_w [[buffer(4)]],
    device const float *nc_w [[buffer(5)]],
    device const float *conv_w [[buffer(6)]],
    device float *conv_st [[buffer(7)]],
    constant PleInjectP &p [[buffer(8)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (s >= p.hc_count) return;
    threadgroup float sm0[8], sm1[8], sm2[8];
    uint hist_len = (p.conv_k - 1u) * p.dilation;
    uint hd_tot = p.hc_count * p.H;
    ulong woff = ulong(s) * p.H;
    for (uint m = 0; m < p.M; ++m) {
        ulong hbase = (ulong(m) * p.hc_count + s) * p.H;
        ulong vbase = ulong(m) * p.H;
        float sk = 0.0f, sq = 0.0f, sv = 0.0f;
        for (uint i = tid; i < p.H; i += 256u) {
            float kv = k_raw[hbase + i], qv = hc[hbase + i], vv = v_base[vbase + i];
            sk = fma(kv, kv, sk); sq = fma(qv, qv, sq); sv = fma(vv, vv, sv);
        }
        sk = simd_sum(sk); sq = simd_sum(sq); sv = simd_sum(sv);
        if (lane == 0u) { sm0[sg] = sk; sm1[sg] = sq; sm2[sg] = sv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tk = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
            float tq = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
            float tv = simd_sum((lane < 8u) ? sm2[lane] : 0.0f);
            if (lane == 0u) {
                sm0[0] = rsqrt(tk / float(p.H) + p.eps);
                sm1[0] = rsqrt(tq / float(p.H) + p.eps);
                sm2[0] = tv / float(p.H);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_k = sm0[0], inv_q = sm1[0], mean_v2 = sm2[0];
        float dot_acc = 0.0f;
        float uo = p.unit_off ? 1.0f : 0.0f;
        for (uint i = tid; i < p.H; i += 256u) {
            float kn = k_raw[hbase + i] * inv_k * (nk_w[woff + i] + uo);
            float qn = hc[hbase + i] * inv_q * (nq_w[woff + i] + uo);
            dot_acc = fma(kn, qn, dot_acc);
        }
        dot_acc = simd_sum(dot_acc);
        if (lane == 0u) sm0[sg] = dot_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float td = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
            if (lane == 0u) {
                float a = td * rsqrt(float(p.H));
                float sa = (a == 0.0f) ? 0.0f : ((a > 0.0f ? 1.0f : -1.0f) * sqrt(max(fabs(a), 1e-6f)));
                float gamma = sigmoid_f(sa);
                sm0[0] = gamma;
                sm1[0] = rsqrt(gamma * gamma * mean_v2 + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gamma = sm0[0], inv_vc = sm1[0];
        for (uint i = tid; i < p.H; i += 256u) {
            uint ch = s * p.H + i;
            float vs = gamma * v_base[vbase + i];
            float uc = vs * inv_vc * (nc_w[woff + i] + uo);
            device const float *cw = conv_w + ulong(ch) * p.conv_k;
            device float *cst = conv_st + ulong(ch) * hist_len;
            float cacc = uc * cw[p.conv_k - 1u];
            for (uint k = 0; k + 1u < p.conv_k; ++k) {
                uint tap = k * p.dilation;
                cacc = fma(cst[tap], cw[k], cacc);
            }
            for (uint hidx = 0; hidx + 1u < hist_len; ++hidx) cst[hidx] = cst[hidx + 1u];
            if (hist_len > 0u) cst[hist_len - 1u] = uc;
            (void)hd_tot;
            hc[hbase + i] += vs + silu_f(cacc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Ling-3.3 / Kimi-Linear KDA Per-Channel Vector-Decay DeltaNet */
struct KdaP { uint M; uint nh; uint hd; float eps; float lower_bound; uint has_lb; };
kernel void be_m_kda_step(
    device const float *q_in [[buffer(0)]], device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]], device const float *f_in [[buffer(3)]],
    device const float *b_in [[buffer(4)]], device const float *g_out [[buffer(5)]],
    device const float *a_log [[buffer(6)]], device const float *dt_bias [[buffer(7)]],
    device const float *o_norm [[buffer(8)]], device float *ssm_st [[buffer(9)]],
    device float *out [[buffer(10)]], constant KdaP &p [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]], uint col [[thread_position_in_threadgroup]])
{
    if (h >= p.nh || col >= p.hd) return;
    threadgroup float sq[128], sk[128], sd[128], sy[128];
    uint tot_d = p.nh * p.hd;
    float exp_a = metal::precise::exp(a_log[h]);
    float scale_q = rsqrt(float(p.hd));
    device float *S = ssm_st + ulong(h) * p.hd * p.hd;

    for (uint m = 0; m < p.M; ++m) {
        ulong hbase = ulong(m) * tot_d + ulong(h) * p.hd;
        sq[col] = q_in[hbase + col];
        sk[col] = k_in[hbase + col];
        float f_pre = f_in[hbase + col] + dt_bias[ulong(h) * p.hd + col];
        float g_val;
        if (p.has_lb != 0u) {
            g_val = p.lower_bound * sigmoid_f(exp_a * f_pre);
        } else {
            float sp = (f_pre > 20.0f) ? f_pre : log(1.0f + metal::precise::exp(f_pre));
            g_val = -exp_a * sp;
        }
        sd[col] = metal::precise::exp(g_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col == 0u) {
            float nq = 0.0f, nk = 0.0f;
            for (uint j = 0; j < p.hd; ++j) { nq += sq[j] * sq[j]; nk += sk[j] * sk[j]; }
            float iq = rsqrt(nq + 1e-6f) * scale_q, ik = rsqrt(nk + 1e-6f);
            for (uint j = 0; j < p.hd; ++j) { sq[j] *= iq; sk[j] *= ik; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float beta = sigmoid_f(b_in[ulong(m) * p.nh + h]);
        float v_col = v_in[hbase + col];
        float pred = 0.0f;
        for (uint i = 0; i < p.hd; ++i) {
            float si = S[i * p.hd + col] * sd[i];
            S[i * p.hd + col] = si;
            pred = fma(sk[i], si, pred);
        }
        float b_delta = beta * (v_col - pred);
        float y = 0.0f;
        for (uint i = 0; i < p.hd; ++i) {
            float si = fma(sk[i], b_delta, S[i * p.hd + col]);
            S[i * p.hd + col] = si;
            y = fma(sq[i], si, y);
        }
        sy[col] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col == 0u) {
            float ss = 0.0f;
            for (uint j = 0; j < p.hd; ++j) ss += sy[j] * sy[j];
            sq[0] = rsqrt(ss / float(p.hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out[hbase + col] = (sy[col] * sq[0] * o_norm[col]) * sigmoid_f(g_out[hbase + col]);
    }
}

/* Extreme Cold-Prefill Accelerator: Parallel Chunked GDN (B_C = 32 WY Triangular Solver, <= 12 KiB TG SRAM!) */
kernel void be_m_gdn_chunked_wy32(
    device const float *qkv [[buffer(0)]], device const float *z [[buffer(1)]],
    device const float *a_in [[buffer(2)]], device const float *b_in [[buffer(3)]],
    device const float *a_log [[buffer(4)]], device const float *dt_bias [[buffer(5)]],
    device const float *norm_w [[buffer(6)]], device float *ssm_st [[buffer(7)]],
    device float *out [[buffer(8)]], constant GdnP &p [[buffer(9)]],
    uint hv [[threadgroup_position_in_grid]], uint col [[thread_position_in_threadgroup]])
{
    if (hv >= p.hv || col >= p.dv) return;
    /* Total TG SRAM: (32*32 + 32*32 + 32*3 + 128) * 4B = 9,088 B <= 16 KiB Metal limit! */
    threadgroup float wy_T[32][32];
    threadgroup float qk_M[32][32];
    threadgroup float c_G[32], c_beta[32], c_rrms[32];
    threadgroup float qn_buf[32][4]; /* reused scratch */
    (void)qn_buf;

    uint hk = hv / (p.hv / p.hk);
    uint qd = p.hk * p.dk, conv_dim = 2u * qd + p.hv * p.dv;
    float neg_exp_a = -metal::precise::exp(a_log[hv]);
    float dt_b = dt_bias[hv];
    float scale_q = rsqrt(float(p.dk));
    device float *S = ssm_st + ulong(hv) * p.dk * p.dv;

    for (uint c0 = 0; c0 < p.M; c0 += 32u) {
        uint clen = min(32u, p.M - c0);
        if (col < clen) {
            uint m = c0 + col;
            float a_pre = a_in[ulong(m) * p.hv + hv] + dt_b;
            float sp = (a_pre > 20.0f) ? a_pre : log(1.0f + metal::precise::exp(a_pre));
            c_G[col] = neg_exp_a * sp;
            c_beta[col] = sigmoid_f(b_in[ulong(m) * p.hv + hv]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col == 0u) {
            float acc_g = 0.0f;
            for (uint r = 0; r < clen; ++r) { acc_g += c_G[r]; c_G[r] = acc_g; }
        }
        /* Compute L2 norms of q_r, k_r for r in 0..clen-1 across threads 0..clen-1 */
        if (col < clen) {
            device const float *row = qkv + ulong(c0 + col) * conv_dim;
            float nq = 0.0f, nk = 0.0f;
            for (uint d = 0; d < p.dk; ++d) {
                float qv = row[hk * p.dk + d], kv = row[qd + hk * p.dk + d];
                nq = fma(qv, qv, nq); nk = fma(kv, kv, nk);
            }
            wy_T[0][col] = rsqrt(nq + 1e-6f) * scale_q;
            wy_T[1][col] = rsqrt(nk + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float iq_loc[32], ik_loc[32];
        for (uint r = 0; r < clen; ++r) { iq_loc[r] = wy_T[0][r]; ik_loc[r] = wy_T[1][r]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Build 32x32 Gram matrices K*K^T (in wy_T prior to inversion) and Q*K^T (in qk_M) in parallel! */
        for (uint idx = col; idx < clen * clen; idx += p.dv) {
            uint r = idx / clen, j = idx % clen;
            device const float *rr = qkv + ulong(c0 + r) * conv_dim;
            device const float *rj = qkv + ulong(c0 + j) * conv_dim;
            float kk = 0.0f, qk = 0.0f;
            for (uint d = 0; d < p.dk; ++d) {
                float qr = rr[hk * p.dk + d] * iq_loc[r];
                float kr = rr[qd + hk * p.dk + d] * ik_loc[r];
                float kj = rj[qd + hk * p.dk + d] * ik_loc[j];
                if (r > j) kk = fma(kr, kj, kk);
                if (r >= j) qk = fma(qr, kj, qk);
            }
            float dec = (r >= j) ? metal::precise::exp(c_G[r] - c_G[j]) : 0.0f;
            wy_T[r][j] = (r > j) ? (c_beta[r] * dec * kk) : 0.0f;
            qk_M[r][j] = (r >= j) ? (dec * qk) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Invert (I + wy_T) in-place into unit-lower-triangular wy_T via forward substitution */
        if (col == 0u) {
            for (uint r = 0; r < clen; ++r) {
                wy_T[r][r] = 1.0f;
                for (uint j = 0; j < r; ++j) {
                    float a_rj = wy_T[r][j];
                    float s = -a_rj;
                    for (uint k = j + 1u; k < r; ++k) s = fma(-wy_T[r][k], wy_T[k][j], s);
                    wy_T[r][j] = s;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Single sweep over S[col, 0..dk-1] (coalesced [hv, dv, dk]!) to compute k_r^T S & q_r^T S! */
        device float *Srow = S + ulong(col) * p.dk;
        float kp[32], qp[32];
        for (uint r = 0; r < clen; ++r) { kp[r] = 0.0f; qp[r] = 0.0f; }
        for (uint d = 0; d < p.dk; ++d) {
            float sd_val = Srow[d];
            for (uint r = 0; r < clen; ++r) {
                device const float *rr = qkv + ulong(c0 + r) * conv_dim;
                float qr = rr[hk * p.dk + d] * iq_loc[r];
                float kr = rr[qd + hk * p.dk + d] * ik_loc[r];
                kp[r] = fma(kr, sd_val, kp[r]);
                qp[r] = fma(qr, sd_val, qp[r]);
            }
        }

        float rhs[32], u_eff[32];
        for (uint r = 0; r < clen; ++r) {
            device const float *rr = qkv + ulong(c0 + r) * conv_dim;
            float vr = rr[2u * qd + hv * p.dv + col];
            rhs[r] = c_beta[r] * (vr - metal::precise::exp(c_G[r]) * kp[r]);
        }
        for (uint r = 0; r < clen; ++r) {
            float us = 0.0f;
            for (uint j = 0; j <= r; ++j) us = fma(wy_T[r][j], rhs[j], us);
            u_eff[r] = us;
        }

        /* Emit chunk outputs y_t[col] and normalize per token! */
        float y_loc[32];
        for (uint t = 0; t < clen; ++t) {
            float yt = metal::precise::exp(c_G[t]) * qp[t];
            for (uint r = 0; r <= t; ++r) yt = fma(qk_M[t][r], u_eff[r], yt);
            y_loc[t] = yt;
        }
        /* Update S[col, :] ONCE for the entire 32-token chunk! */
        float g_end = c_G[clen - 1u];
        float dec_end = metal::precise::exp(g_end);
        float u_end[32];
        for (uint r = 0; r < clen; ++r) u_end[r] = metal::precise::exp(g_end - c_G[r]) * u_eff[r];
        for (uint d = 0; d < p.dk; ++d) {
            float sv = Srow[d] * dec_end;
            for (uint r = 0; r < clen; ++r) {
                device const float *rr = qkv + ulong(c0 + r) * conv_dim;
                sv = fma(rr[qd + hk * p.dk + d] * ik_loc[r], u_end[r], sv);
            }
            Srow[d] = sv;
        }

        /* Per-token RMSNorm + SiLU(z) across the 128 threads in threadgroup */
        for (uint t = 0; t < clen; ++t) {
            float v2 = y_loc[t] * y_loc[t];
            /* Reuse wy_T[0][0..3] for 4-simdgroup reduction (128 threads = 4 simdgroups) */
            uint lane = col & 31u, sg = col >> 5u;
            float ssum = simd_sum(v2);
            if (lane == 0u) wy_T[0][sg] = ssum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (col == 0u) {
                uint nsg = (p.dv + 31u) >> 5u;
                float tot = 0.0f;
                for (uint g = 0; g < nsg; ++g) tot += wy_T[0][g];
                c_rrms[t] = rsqrt(tot / float(p.dv) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint m = c0 + t;
            float zv = z[(ulong(m) * p.hv + hv) * p.dv + col];
            out[(ulong(m) * p.hv + hv) * p.dv + col] = (y_loc[t] * c_rrms[t] * norm_w[col]) * (p.z_sig ? sigmoid_f(zv) : silu_f(zv));
        }
    }
}

/* ============================================================================
 * Wave 5A — BM=8 Multi-Row Weight-Reuse Metal Kernels (8x fewer weight loads, 0-ULP == M=1!)
 * ============================================================================ */
inline device const float* m_bm8_xrow(device const float *x, uint m0, uint u, uint m_max, uint K) {
    return x + ulong(min(m0 + u, m_max)) * K;
}

inline void m_bm8_store(device float *y, uint m0, uint M, uint N, uint row, uint lane,
                        float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7, float sc = 1.0f) {
    a0 = simd_sum(a0) * sc; a1 = simd_sum(a1) * sc; a2 = simd_sum(a2) * sc; a3 = simd_sum(a3) * sc;
    a4 = simd_sum(a4) * sc; a5 = simd_sum(a5) * sc; a6 = simd_sum(a6) * sc; a7 = simd_sum(a7) * sc;
    if (lane == 0u) {
        if (m0 + 0u < M) y[ulong(m0 + 0u) * N + row] = a0;
        if (m0 + 1u < M) y[ulong(m0 + 1u) * N + row] = a1;
        if (m0 + 2u < M) y[ulong(m0 + 2u) * N + row] = a2;
        if (m0 + 3u < M) y[ulong(m0 + 3u) * N + row] = a3;
        if (m0 + 4u < M) y[ulong(m0 + 4u) * N + row] = a4;
        if (m0 + 5u < M) y[ulong(m0 + 5u) * N + row] = a5;
        if (m0 + 6u < M) y[ulong(m0 + 6u) * N + row] = a6;
        if (m0 + 7u < M) y[ulong(m0 + 7u) * N + row] = a7;
    }
}

kernel void be_m_gemm_bf16_bm8(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_max = p.M - 1u;
    device const uint16_t *wr = w + ulong(row) * p.K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const uint2 *w2 = (device const uint2 *)wr;
        for (uint c4 = lane; c4 < k4; c4 += 32u) {
            uint2 v = w2[c4];
            float4 wf(bf16_to_f32(uint16_t(v.x & 0xFFFFu)), bf16_to_f32(uint16_t(v.x >> 16u)),
                      bf16_to_f32(uint16_t(v.y & 0xFFFFu)), bf16_to_f32(uint16_t(v.y >> 16u)));
            auto mac4 = [&](uint u, thread float &acc) {
                float4 xv = ((device const float4 *)m_bm8_xrow(x, m0, u, m_max, p.K))[c4];
                acc = fma(wf.x, xv.x, acc); acc = fma(wf.y, xv.y, acc);
                acc = fma(wf.z, xv.z, acc); acc = fma(wf.w, xv.w, acc);
            };
            mac4(0u, a0); mac4(1u, a1); mac4(2u, a2); mac4(3u, a3);
            mac4(4u, a4); mac4(5u, a5); mac4(6u, a6); mac4(7u, a7);
        }
    } else {
        for (uint c = lane; c < p.K; c += 32u) {
            float wf = bf16_to_f32(wr[c]);
            a0 = fma(wf, m_bm8_xrow(x, m0, 0u, m_max, p.K)[c], a0); a1 = fma(wf, m_bm8_xrow(x, m0, 1u, m_max, p.K)[c], a1);
            a2 = fma(wf, m_bm8_xrow(x, m0, 2u, m_max, p.K)[c], a2); a3 = fma(wf, m_bm8_xrow(x, m0, 3u, m_max, p.K)[c], a3);
            a4 = fma(wf, m_bm8_xrow(x, m0, 4u, m_max, p.K)[c], a4); a5 = fma(wf, m_bm8_xrow(x, m0, 5u, m_max, p.K)[c], a5);
            a6 = fma(wf, m_bm8_xrow(x, m0, 6u, m_max, p.K)[c], a6); a7 = fma(wf, m_bm8_xrow(x, m0, 7u, m_max, p.K)[c], a7);
        }
    }
    m_bm8_store(y, m0, p.M, p.N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

inline float load_tg_x16_sum(threadgroup const float *xr, thread float4 (&xv)[4]) {
    xv[0] = float4(xr[0],  xr[1],  xr[2],  xr[3]);
    xv[1] = float4(xr[4],  xr[5],  xr[6],  xr[7]);
    xv[2] = float4(xr[8],  xr[9],  xr[10], xr[11]);
    xv[3] = float4(xr[12], xr[13], xr[14], xr[15]);
    float4 s = (xv[0] + xv[1]) + (xv[2] + xv[3]);
    return (s.x + s.y) + (s.z + s.w);
}

/* Zero-Bank-Conflict Shared-X (sx_tile[4][32][17], gcd(17,32)=1, 8.5 KiB <= 16 KiB TG SRAM) 16-col x 4-row 0-ULP Verify Kernel */
kernel void be_m_qmm_aff16_sx4(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const uint16_t *biases [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 2u, m0 = tgid.y * 4u;
    if (m0 >= p.M) return;
    threadgroup float sx_tile[4][32][17];
    uint m_cnt = min(4u, p.M - m0), gpr = p.K >> p.gs_shift, n16 = p.K >> 4u;
    bool v0 = (r0 < p.N), v1 = (r0 + 1u < p.N);
    uint sr0 = v0 ? r0 : (p.N - 1u), sr1 = v1 ? (r0 + 1u) : sr0;
    device const uint *wr0 = w + ulong(sr0) * p.wpr, *wr1 = w + ulong(sr1) * p.wpr;
    device const uint16_t *sc0p = scales + ulong(sr0) * gpr, *bi0p = biases + ulong(sr0) * gpr;
    device const uint16_t *sc1p = scales + ulong(sr1) * gpr, *bi1p = biases + ulong(sr1) * gpr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint c_load = tid << 1u;
        for (uint u = 0u; u < m_cnt; ++u) {
            device const float *xr = x + ulong(m0 + u) * p.K + kb;
            sx_tile[u][c_load >> 4u][c_load & 15u] = (kb + c_load < p.K) ? xr[c_load] : 0.0f;
            sx_tile[u][c_load >> 4u][(c_load & 15u) + 1u] = (kb + c_load + 1u < p.K) ? xr[c_load + 1u] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint ig = (kb >> 4u) + lane;
        if (v0 && ig < n16) {
            uint g = (ig << 4u) >> p.gs_shift;
            float sc0 = bf16_to_f32(sc0p[g]), bi0 = bf16_to_f32(bi0p[g]);
            float sc1 = bf16_to_f32(sc1p[g]), bi1 = bf16_to_f32(bi1p[g]);
            float4 xv[4];
            if (p.bits == 4u) {
                uint2 w_0 = ((device const uint2 *)wr0)[ig], w_1 = ((device const uint2 *)wr1)[ig];
                for (uint u = 0u; u < m_cnt; ++u) {
                    float sx = load_tg_x16_sum(sx_tile[u][lane], xv);
                    float d0 = qdot_aff4_16(w_0, xv, sx, sc0, bi0), d1 = qdot_aff4_16(w_1, xv, sx, sc1, bi1);
                    if (u == 0u) { a0 += d0; b0 += d1; } else if (u == 1u) { a1 += d0; b1 += d1; } else if (u == 2u) { a2 += d0; b2 += d1; } else { a3 += d0; b3 += d1; }
                }
            } else if (p.bits == 6u) {
                uint o = ig * 3u;
                uint w00 = wr0[o], w01 = wr0[o + 1u], w02 = wr0[o + 2u];
                uint w10 = wr1[o], w11 = wr1[o + 1u], w12 = wr1[o + 2u];
                for (uint u = 0u; u < m_cnt; ++u) {
                    float sx = load_tg_x16_sum(sx_tile[u][lane], xv);
                    float d0 = qdot_aff6_16(w00, w01, w02, xv, sx, sc0, bi0), d1 = qdot_aff6_16(w10, w11, w12, xv, sx, sc1, bi1);
                    if (u == 0u) { a0 += d0; b0 += d1; } else if (u == 1u) { a1 += d0; b1 += d1; } else if (u == 2u) { a2 += d0; b2 += d1; } else { a3 += d0; b3 += d1; }
                }
            } else if (p.bits == 8u) {
                uint4 w_0 = ((device const uint4 *)wr0)[ig], w_1 = ((device const uint4 *)wr1)[ig];
                for (uint u = 0u; u < m_cnt; ++u) {
                    float sx = load_tg_x16_sum(sx_tile[u][lane], xv);
                    float d0 = qdot_aff8_16(w_0, xv, sx, sc0, bi0), d1 = qdot_aff8_16(w_1, xv, sx, sc1, bi1);
                    if (u == 0u) { a0 += d0; b0 += d1; } else if (u == 1u) { a1 += d0; b1 += d1; } else if (u == 2u) { a2 += d0; b2 += d1; } else { a3 += d0; b3 += d1; }
                }
            } else {
                uint w_0 = wr0[ig], w_1 = wr1[ig];
                for (uint u = 0u; u < m_cnt; ++u) {
                    float sx = load_tg_x16_sum(sx_tile[u][lane], xv);
                    float d0 = qdot_aff2_16(w_0, xv, sx, sc0, bi0), d1 = qdot_aff2_16(w_1, xv, sx, sc1, bi1);
                    if (u == 0u) { a0 += d0; b0 += d1; } else if (u == 1u) { a1 += d0; b1 += d1; } else if (u == 2u) { a2 += d0; b2 += d1; } else { a3 += d0; b3 += d1; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
    if (lane == 0u) {
        if (v0) {
            if (m0 + 0u < p.M) y[ulong(m0 + 0u) * p.N + r0] = a0;
            if (m0 + 1u < p.M) y[ulong(m0 + 1u) * p.N + r0] = a1;
            if (m0 + 2u < p.M) y[ulong(m0 + 2u) * p.N + r0] = a2;
            if (m0 + 3u < p.M) y[ulong(m0 + 3u) * p.N + r0] = a3;
        }
        if (v1) {
            if (m0 + 0u < p.M) y[ulong(m0 + 0u) * p.N + r0 + 1u] = b0;
            if (m0 + 1u < p.M) y[ulong(m0 + 1u) * p.N + r0 + 1u] = b1;
            if (m0 + 2u < p.M) y[ulong(m0 + 2u) * p.N + r0 + 1u] = b2;
            if (m0 + 3u < p.M) y[ulong(m0 + 3u) * p.N + r0 + 1u] = b3;
        }
    }
}

/* Wave 7G: Zero-Spill, 0-B TG SRAM Single-Pass BM=8 Affine GEMM (4 SGs x 1 row/SG, explicit scalar a0..a7 ->
 * reads EVERY weight matrix ONCE for M=5..8 verify with 100% occupancy & 0-ULP == M=1!) */
kernel void be_m_qmm_aff16_bm8(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const uint16_t *biases [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0), m_max = p.M - 1u, gpr = p.K >> p.gs_shift, n16 = p.K >> 4u;
    device const uint *wr = w + ulong(row) * p.wpr;
    device const uint16_t *scp = scales + ulong(row) * gpr, *bip = biases + ulong(row) * gpr;
    device const float *x0 = m_bm8_xrow(x, m0, 0u, m_max, p.K), *x1 = m_bm8_xrow(x, m0, 1u, m_max, p.K);
    device const float *x2 = m_bm8_xrow(x, m0, 2u, m_max, p.K), *x3 = m_bm8_xrow(x, m0, 3u, m_max, p.K);
    device const float *x4 = m_bm8_xrow(x, m0, 4u, m_max, p.K), *x5 = m_bm8_xrow(x, m0, 5u, m_max, p.K);
    device const float *x6 = m_bm8_xrow(x, m0, 6u, m_max, p.K), *x7 = m_bm8_xrow(x, m0, 7u, m_max, p.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #define BM8_LD16(XP, OFF, XV, SX) do { \
        device const float4 *p4 = (device const float4 *)((XP) + (OFF)); \
        (XV)[0] = p4[0]; (XV)[1] = p4[1]; (XV)[2] = p4[2]; (XV)[3] = p4[3]; \
        float4 s4 = ((XV)[0] + (XV)[1]) + ((XV)[2] + (XV)[3]); \
        (SX) = (s4.x + s4.y) + (s4.z + s4.w); \
    } while (0)

    if (p.bits == 4u) {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) >> p.gs_shift, off = ig << 4u;
            float sc = bf16_to_f32(scp[g]), bi = bf16_to_f32(bip[g]);
            uint2 wv = ((device const uint2 *)wr)[ig];
            float4 xv[4]; float sx;
            BM8_LD16(x0, off, xv, sx); a0 += qdot_aff4_16(wv, xv, sx, sc, bi);
            if (m_cnt > 1u) { BM8_LD16(x1, off, xv, sx); a1 += qdot_aff4_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 2u) { BM8_LD16(x2, off, xv, sx); a2 += qdot_aff4_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 3u) { BM8_LD16(x3, off, xv, sx); a3 += qdot_aff4_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 4u) { BM8_LD16(x4, off, xv, sx); a4 += qdot_aff4_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 5u) { BM8_LD16(x5, off, xv, sx); a5 += qdot_aff4_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 6u) { BM8_LD16(x6, off, xv, sx); a6 += qdot_aff4_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 7u) { BM8_LD16(x7, off, xv, sx); a7 += qdot_aff4_16(wv, xv, sx, sc, bi); }
        }
    } else if (p.bits == 6u) {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) >> p.gs_shift, off = ig << 4u, o = ig * 3u;
            float sc = bf16_to_f32(scp[g]), bi = bf16_to_f32(bip[g]);
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            float4 xv[4]; float sx;
            BM8_LD16(x0, off, xv, sx); a0 += qdot_aff6_16(w0, w1, w2, xv, sx, sc, bi);
            if (m_cnt > 1u) { BM8_LD16(x1, off, xv, sx); a1 += qdot_aff6_16(w0, w1, w2, xv, sx, sc, bi); }
            if (m_cnt > 2u) { BM8_LD16(x2, off, xv, sx); a2 += qdot_aff6_16(w0, w1, w2, xv, sx, sc, bi); }
            if (m_cnt > 3u) { BM8_LD16(x3, off, xv, sx); a3 += qdot_aff6_16(w0, w1, w2, xv, sx, sc, bi); }
            if (m_cnt > 4u) { BM8_LD16(x4, off, xv, sx); a4 += qdot_aff6_16(w0, w1, w2, xv, sx, sc, bi); }
            if (m_cnt > 5u) { BM8_LD16(x5, off, xv, sx); a5 += qdot_aff6_16(w0, w1, w2, xv, sx, sc, bi); }
            if (m_cnt > 6u) { BM8_LD16(x6, off, xv, sx); a6 += qdot_aff6_16(w0, w1, w2, xv, sx, sc, bi); }
            if (m_cnt > 7u) { BM8_LD16(x7, off, xv, sx); a7 += qdot_aff6_16(w0, w1, w2, xv, sx, sc, bi); }
        }
    } else if (p.bits == 8u) {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) >> p.gs_shift, off = ig << 4u;
            float sc = bf16_to_f32(scp[g]), bi = bf16_to_f32(bip[g]);
            uint4 wv = ((device const uint4 *)wr)[ig];
            float4 xv[4]; float sx;
            BM8_LD16(x0, off, xv, sx); a0 += qdot_aff8_16(wv, xv, sx, sc, bi);
            if (m_cnt > 1u) { BM8_LD16(x1, off, xv, sx); a1 += qdot_aff8_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 2u) { BM8_LD16(x2, off, xv, sx); a2 += qdot_aff8_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 3u) { BM8_LD16(x3, off, xv, sx); a3 += qdot_aff8_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 4u) { BM8_LD16(x4, off, xv, sx); a4 += qdot_aff8_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 5u) { BM8_LD16(x5, off, xv, sx); a5 += qdot_aff8_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 6u) { BM8_LD16(x6, off, xv, sx); a6 += qdot_aff8_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 7u) { BM8_LD16(x7, off, xv, sx); a7 += qdot_aff8_16(wv, xv, sx, sc, bi); }
        }
    } else {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) >> p.gs_shift, off = ig << 4u;
            float sc = bf16_to_f32(scp[g]), bi = bf16_to_f32(bip[g]);
            uint wv = wr[ig];
            float4 xv[4]; float sx;
            BM8_LD16(x0, off, xv, sx); a0 += qdot_aff2_16(wv, xv, sx, sc, bi);
            if (m_cnt > 1u) { BM8_LD16(x1, off, xv, sx); a1 += qdot_aff2_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 2u) { BM8_LD16(x2, off, xv, sx); a2 += qdot_aff2_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 3u) { BM8_LD16(x3, off, xv, sx); a3 += qdot_aff2_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 4u) { BM8_LD16(x4, off, xv, sx); a4 += qdot_aff2_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 5u) { BM8_LD16(x5, off, xv, sx); a5 += qdot_aff2_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 6u) { BM8_LD16(x6, off, xv, sx); a6 += qdot_aff2_16(wv, xv, sx, sc, bi); }
            if (m_cnt > 7u) { BM8_LD16(x7, off, xv, sx); a7 += qdot_aff2_16(wv, xv, sx, sc, bi); }
        }
    }
    #undef BM8_LD16
    m_bm8_store(y, m0, p.M, p.N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

/* Zero-Bank-Conflict Shared-X (sx_tile[4][32][17], 8.5 KiB <= 16 KiB TG SRAM) 16-col x 4-row 0-ULP Verify Kernel for 3/5-bit */
kernel void be_m_qmm_aff32_sx4(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const uint16_t *biases [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 2u, m0 = tgid.y * 4u;
    if (m0 >= p.M) return;
    threadgroup float sx_tile[4][32][17];
    uint m_cnt = min(4u, p.M - m0), gpr = p.K >> p.gs_shift, n32 = p.K >> 5u;
    bool v0 = (r0 < p.N), v1 = (r0 + 1u < p.N);
    uint sr0 = v0 ? r0 : (p.N - 1u), sr1 = v1 ? (r0 + 1u) : sr0;
    device const uint *wr0 = w + ulong(sr0) * p.wpr, *wr1 = w + ulong(sr1) * p.wpr;
    device const uint16_t *sc0p = scales + ulong(sr0) * gpr, *bi0p = biases + ulong(sr0) * gpr;
    device const uint16_t *sc1p = scales + ulong(sr1) * gpr, *bi1p = biases + ulong(sr1) * gpr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 1024u) {
        uint ig = (kb >> 5u) + lane;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint sub_kb = kb + half_i * 512u, c_load = tid << 1u;
            for (uint u = 0u; u < m_cnt; ++u) {
                device const float *xr = x + ulong(m0 + u) * p.K + sub_kb;
                sx_tile[u][c_load >> 4u][c_load & 15u] = (sub_kb + c_load < p.K) ? xr[c_load] : 0.0f;
                sx_tile[u][c_load >> 4u][(c_load & 15u) + 1u] = (sub_kb + c_load + 1u < p.K) ? xr[c_load + 1u] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (v0 && ((lane >> 4u) == half_i) && ig < n32) {
                uint g = (ig << 5u) >> p.gs_shift, c16 = (lane & 15u) << 1u;
                float sc0 = bf16_to_f32(sc0p[g]), bi0 = bf16_to_f32(bi0p[g]);
                float sc1 = bf16_to_f32(sc1p[g]), bi1 = bf16_to_f32(bi1p[g]);
                float4 xv[8], lo[4], hi[4];
                if (p.bits == 3u) {
                    uint o = ig * 3u;
                    uint w00 = wr0[o], w01 = wr0[o + 1u], w02 = wr0[o + 2u];
                    uint w10 = wr1[o], w11 = wr1[o + 1u], w12 = wr1[o + 2u];
                    for (uint u = 0u; u < m_cnt; ++u) {
                        float sx = load_tg_x16_sum(sx_tile[u][c16], lo) + load_tg_x16_sum(sx_tile[u][c16 + 1u], hi);
                        for (uint j = 0u; j < 4u; ++j) { xv[j] = lo[j]; xv[4u + j] = hi[j]; }
                        float d0 = qdot_aff3_32(w00, w01, w02, xv, sx, sc0, bi0), d1 = qdot_aff3_32(w10, w11, w12, xv, sx, sc1, bi1);
                        if (u == 0u) { a0 += d0; b0 += d1; } else if (u == 1u) { a1 += d0; b1 += d1; } else if (u == 2u) { a2 += d0; b2 += d1; } else { a3 += d0; b3 += d1; }
                    }
                } else {
                    uint o = ig * 5u;
                    uint w00 = wr0[o], w01 = wr0[o + 1u], w02 = wr0[o + 2u], w03 = wr0[o + 3u], w04 = wr0[o + 4u];
                    uint w10 = wr1[o], w11 = wr1[o + 1u], w12 = wr1[o + 2u], w13 = wr1[o + 3u], w14 = wr1[o + 4u];
                    for (uint u = 0u; u < m_cnt; ++u) {
                        float sx = load_tg_x16_sum(sx_tile[u][c16], lo) + load_tg_x16_sum(sx_tile[u][c16 + 1u], hi);
                        for (uint j = 0u; j < 4u; ++j) { xv[j] = lo[j]; xv[4u + j] = hi[j]; }
                        float d0 = qdot_aff5_32(w00, w01, w02, w03, w04, xv, sx, sc0, bi0), d1 = qdot_aff5_32(w10, w11, w12, w13, w14, xv, sx, sc1, bi1);
                        if (u == 0u) { a0 += d0; b0 += d1; } else if (u == 1u) { a1 += d0; b1 += d1; } else if (u == 2u) { a2 += d0; b2 += d1; } else { a3 += d0; b3 += d1; }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
    if (lane == 0u) {
        if (v0) {
            if (m0 + 0u < p.M) y[ulong(m0 + 0u) * p.N + r0] = a0;
            if (m0 + 1u < p.M) y[ulong(m0 + 1u) * p.N + r0] = a1;
            if (m0 + 2u < p.M) y[ulong(m0 + 2u) * p.N + r0] = a2;
            if (m0 + 3u < p.M) y[ulong(m0 + 3u) * p.N + r0] = a3;
        }
        if (v1) {
            if (m0 + 0u < p.M) y[ulong(m0 + 0u) * p.N + r0 + 1u] = b0;
            if (m0 + 1u < p.M) y[ulong(m0 + 1u) * p.N + r0 + 1u] = b1;
            if (m0 + 2u < p.M) y[ulong(m0 + 2u) * p.N + r0 + 1u] = b2;
            if (m0 + 3u < p.M) y[ulong(m0 + 3u) * p.N + r0 + 1u] = b3;
        }
    }
}

inline float msl_fp4_e2m1(uint nib) {
    float sign = (nib & 8u) ? -1.0f : 1.0f;
    uint mag = nib & 7u;
    float v = (mag == 0u) ? 0.0f : ((mag == 1u) ? 0.5f : ((mag == 2u) ? 1.0f : ((mag == 3u) ? 1.5f :
              ((mag == 4u) ? 2.0f : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f))))));
    return sign * v;
}

/* Vectorized 16-element row-major unpacker helper into threadgroup half row (0 bank conflicts!) */
inline void unpack_row16_to_half(
    device const uint8_t *w, device const uint8_t *s, device const uint8_t *b,
    uint kind, uint gn, uint gk0, uint N, uint K, uint bits, uint gs, uint wpr, uint gs_shift, uint gpr, float gm_mult,
    threadgroup half *dst)
{
    if (gn >= N || gk0 >= K) {
        for (uint j = 0u; j < 16u; ++j) dst[j] = half(0.0h);
        return;
    }
    if (gk0 + 15u < K) {
        if (kind == 4u && (gs & 15u) == 0u) {
            device const uint *wr = ((device const uint *)w) + ulong(gn) * wpr;
            uint g = gk0 >> gs_shift;
            float sc = bf16_to_f32(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
            float bi = bf16_to_f32(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
            if (bits == 4u) {
                uint2 w2 = ((device const uint2 *)wr)[gk0 >> 4u];
                for (uint j = 0u; j < 8u; ++j) {
                    dst[j]      = half(clamp(fma(float((w2.x >> (j * 4u)) & 0xFu), sc, bi), -65504.0f, 65504.0f));
                    dst[8u + j] = half(clamp(fma(float((w2.y >> (j * 4u)) & 0xFu), sc, bi), -65504.0f, 65504.0f));
                }
                return;
            } else if (bits == 2u) {
                uint word = wr[gk0 >> 4u];
                for (uint j = 0u; j < 16u; ++j)
                    dst[j] = half(clamp(fma(float((word >> (j * 2u)) & 0x3u), sc, bi), -65504.0f, 65504.0f));
                return;
            } else if (bits == 8u) {
                uint4 w4 = ((device const uint4 *)wr)[gk0 >> 4u];
                uint rw[4] = { w4.x, w4.y, w4.z, w4.w };
                for (uint u = 0u; u < 4u; ++u)
                    for (uint j = 0u; j < 4u; ++j)
                        dst[u * 4u + j] = half(clamp(fma(float((rw[u] >> (j * 8u)) & 0xFFu), sc, bi), -65504.0f, 65504.0f));
                return;
            } else if (bits == 6u) {
                uint o = (gk0 >> 4u) * 3u;
                uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
                uint q[16] = {
                    w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u, (w0 >> 24u) & 63u,
                    ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u, (w1 >> 16u) & 63u, (w1 >> 22u) & 63u,
                    ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u, (w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u
                };
                for (uint j = 0u; j < 16u; ++j) dst[j] = half(clamp(fma(float(q[j]), sc, bi), -65504.0f, 65504.0f));
                return;
            } else if (bits == 3u && (gs & 31u) == 0u) {
                uint blk32 = gk0 >> 5u, hi16 = (gk0 >> 4u) & 1u, o = blk32 * 3u;
                uint a = (hi16 == 0u) ? wr[o] : ((wr[o + 1u] >> 16u) | (wr[o + 2u] << 16u));
                uint c = (hi16 == 0u) ? wr[o + 1u] : (wr[o + 2u] >> 16u);
                for (uint j = 0u; j < 10u; ++j) dst[j] = half(clamp(fma(float((a >> (j * 3u)) & 7u), sc, bi), -65504.0f, 65504.0f));
                dst[10] = half(clamp(fma(float(((a >> 30u) | (c << 2u)) & 7u), sc, bi), -65504.0f, 65504.0f));
                for (uint j = 0u; j < 5u; ++j) dst[11u + j] = half(clamp(fma(float((c >> (1u + j * 3u)) & 7u), sc, bi), -65504.0f, 65504.0f));
                return;
            } else if (bits == 5u && (gs & 31u) == 0u) {
                uint blk32 = gk0 >> 5u, hi16 = (gk0 >> 4u) & 1u, o = blk32 * 5u;
                uint u0 = (hi16 == 0u) ? wr[o]      : ((wr[o + 2u] >> 16u) | (wr[o + 3u] << 16u));
                uint u1 = (hi16 == 0u) ? wr[o + 1u] : ((wr[o + 3u] >> 16u) | (wr[o + 4u] << 16u));
                uint u2 = (hi16 == 0u) ? wr[o + 2u] : (wr[o + 4u] >> 16u);
                for (uint j = 0u; j < 6u; ++j) dst[j] = half(clamp(fma(float((u0 >> (j * 5u)) & 31u), sc, bi), -65504.0f, 65504.0f));
                dst[6] = half(clamp(fma(float(((u0 >> 30u) | (u1 << 2u)) & 31u), sc, bi), -65504.0f, 65504.0f));
                for (uint j = 0u; j < 5u; ++j) dst[7u + j] = half(clamp(fma(float((u1 >> (3u + j * 5u)) & 31u), sc, bi), -65504.0f, 65504.0f));
                dst[12] = half(clamp(fma(float(((u1 >> 28u) | (u2 << 4u)) & 31u), sc, bi), -65504.0f, 65504.0f));
                dst[13] = half(clamp(fma(float((u2 >> 1u) & 31u), sc, bi), -65504.0f, 65504.0f));
                dst[14] = half(clamp(fma(float((u2 >> 6u) & 31u), sc, bi), -65504.0f, 65504.0f));
                dst[15] = half(clamp(fma(float((u2 >> 11u) & 31u), sc, bi), -65504.0f, 65504.0f));
                return;
            }
        } else if (kind == 2u) {
            device const uint4 *w4p = (device const uint4 *)(((device const uint16_t *)w) + ulong(gn) * K + gk0);
            uint4 r0 = w4p[0], r1 = w4p[1];
            uint rw[8] = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w };
            for (uint j = 0u; j < 8u; ++j) {
                dst[j * 2u + 0u] = half(clamp(bf16_to_f32(uint16_t(rw[j] & 0xFFFFu)), -65504.0f, 65504.0f));
                dst[j * 2u + 1u] = half(clamp(bf16_to_f32(uint16_t(rw[j] >> 16u)), -65504.0f, 65504.0f));
            }
            return;
        } else if (kind == 3u) {
            device const half4 *h4p = (device const half4 *)(((device const half *)w) + ulong(gn) * K + gk0);
            *(threadgroup half4 *)(dst + 0)  = h4p[0];
            *(threadgroup half4 *)(dst + 4)  = h4p[1];
            *(threadgroup half4 *)(dst + 8)  = h4p[2];
            *(threadgroup half4 *)(dst + 12) = h4p[3];
            return;
        } else if (kind == 20u && bits == 2u) {
            uint word = (((device const uint *)w) + ulong(gn) * wpr)[gk0 >> 4u];
            float sc = fp16_to_f32(((device const uint16_t *)s)[gn]);
            for (uint j = 0u; j < 16u; ++j) {
                uint q = (word >> (j * 2u)) & 3u;
                float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
                dst[j] = half(clamp(((q & 2u) != 0u) ? (mag * sc) : (-mag * sc), -65504.0f, 65504.0f));
            }
            return;
        } else if (kind == 22u) {
            uint e = s[ulong(gn) * gpr + (gk0 >> 5u)];
            float sc = (e == 255u) ? 0.0f : as_type<float>((e == 0u) ? 0x00400000u : (e << 23u));
            uint4 w4 = *(device const uint4 *)(w + ulong(gn) * K + gk0);
            uint rw[4] = { w4.x, w4.y, w4.z, w4.w };
            for (uint u = 0u; u < 4u; ++u)
                for (uint j = 0u; j < 4u; ++j)
                    dst[u * 4u + j] = half(clamp(msl_fp8_e4m3(uint8_t((rw[u] >> (j * 8u)) & 0xFFu)) * sc, -65504.0f, 65504.0f));
            return;
        } else if (kind == 17u) {
            uint2 w2 = ((device const uint2 *)(((device const uint *)w) + ulong(gn) * (K >> 3u)))[gk0 >> 4u];
            uint sb = s[ulong(gn) * ((bits != 0u) ? (K >> 4u) : (K >> 5u)) + ((bits != 0u) ? (gk0 >> 4u) : (gk0 >> 5u))];
            float sc = ((bits != 0u) ? msl_fp8_e4m3(uint8_t(sb)) : ((sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u)))) * gm_mult;
            for (uint j = 0u; j < 8u; ++j) {
                dst[j]      = half(clamp(msl_fp4_e2m1((w2.x >> (j * 4u)) & 0xFu) * sc, -65504.0f, 65504.0f));
                dst[8u + j] = half(clamp(msl_fp4_e2m1((w2.y >> (j * 4u)) & 0xFu) * sc, -65504.0f, 65504.0f));
            }
            return;
        }
    }

    uint mask = (bits > 0u && bits < 32u) ? ((1u << bits) - 1u) : 0u;
    float jh_ctr = 0.5f * float(mask);
    float jh_a = (bits == 2u) ? 0.893f : ((bits == 3u) ? 0.47125f : ((bits == 4u) ? 0.2405f : ((bits == 5u) ? 0.18813936f : ((bits == 6u) ? 0.10413534f : 0.03078008f))));
    float jh_b = (bits == 2u) ? 0.05065f : ((bits == 3u) ? 0.0116f : ((bits == 4u) ? 0.0021f : 0.0f));
    for (uint j = 0u; j < 16u; ++j) {
        uint gk = gk0 + j;
        float wv = 0.0f;
        if (gk < K) {
            if (kind == 4u) {
                device const uint *wr = ((device const uint *)w) + ulong(gn) * wpr;
                uint bit = gk * bits, wi = bit >> 5u, sh = bit & 31u;
                uint q = wr[wi] >> sh;
                if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                uint g = gk >> gs_shift;
                wv = fma(float(q & mask), bf16_to_f32(((device const uint16_t *)s)[ulong(gn) * gpr + g]),
                         bf16_to_f32(((device const uint16_t *)b)[ulong(gn) * gpr + g]));
            } else if (kind == 2u) {
                wv = bf16_to_f32(((device const uint16_t *)w)[ulong(gn) * K + gk]);
            } else if (kind == 3u) {
                wv = fp16_to_f32(((device const uint16_t *)w)[ulong(gn) * K + gk]);
            } else if (kind == 20u) {
                device const uint *wr = ((device const uint *)w) + ulong(gn) * wpr;
                uint bit = gk * bits, wi = bit >> 5u, sh = bit & 31u;
                uint q = wr[wi] >> sh;
                if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                float u = float(q & mask) - jh_ctr;
                wv = (u * fma(jh_b, u * u, jh_a)) * fp16_to_f32(((device const uint16_t *)s)[gn]);
            } else if (kind == 22u) {
                uint e = s[ulong(gn) * gpr + (gk >> 5u)];
                wv = msl_fp8_e4m3(w[ulong(gn) * K + gk]) * ((e == 255u) ? 0.0f : as_type<float>((e == 0u) ? 0x00400000u : (e << 23u)));
            } else if (kind == 17u) {
                uint word = ((device const uint *)w)[ulong(gn) * (K >> 3u) + (gk >> 3u)];
                uint sb = s[ulong(gn) * ((bits != 0u) ? (K >> 4u) : (K >> 5u)) + ((bits != 0u) ? (gk >> 4u) : (gk >> 5u))];
                float sc = ((bits != 0u) ? msl_fp8_e4m3(uint8_t(sb)) : ((sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u)))) * gm_mult;
                wv = msl_fp4_e2m1((word >> ((gk & 7u) * 4u)) & 0xFu) * sc;
            } else if (kind == 11u) {
                uint bn = (bits > 0u) ? bits : 1u, bk = (gs > 0u) ? gs : K;
                wv = msl_fp8_e4m3(w[ulong(gn) * K + gk]) * ((device const float *)s)[ulong(gn / bn) * gpr + (gk / bk)];
            }
        }
        dst[j] = half(clamp(wv, -65504.0f, 65504.0f));
    }
}

/* Hardware Matrix-Core BM=64 x BN=64 x BK=32 Cold Prefill GEMM (11.0 KiB <= 16 KiB TG SRAM!)
 * Zero bank conflicts (row-major sA[64][40] + row-major sB[64][40] + hardware transpose_matrix=true in simdgroup_load!),
 * 16 simdgroup_float8x8 accumulators per simdgroup (64 MMAs per barrier), direct simdgroup_store to device memory! */
struct SimdQmmP { uint kind; uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint gs_shift; float gm; };
kernel void be_m_qmm_simd_32x32(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant SimdQmmP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    threadgroup half sA[64][40];
    threadgroup half sB[64][40];
    threadgroup float s_edge[4][64];

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    for (uint mi = 0u; mi < 4u; ++mi)
        for (uint ni = 0u; ni < 4u; ++ni)
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint gpr = (p.kind == 4u) ? (p.K >> p.gs_shift) : ((p.kind == 22u) ? (p.K >> 5u) : ((p.kind == 11u && p.gs > 0u) ? ((p.K + p.gs - 1u) / p.gs) : 1u));
    const uint r = tid >> 1u, kc = (tid & 1u) << 4u;
    const uint gm = m0 + r, gn = n0 + r;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint gk0 = k0 + kc;
        if (gm < p.M && gk0 + 15u < p.K) {
            device const float4 *x4 = (device const float4 *)(x + ulong(gm) * p.K + gk0);
            for (uint u = 0u; u < 4u; ++u) {
                float4 v = x4[u];
                *(threadgroup half4 *)(&sA[r][kc + u * 4u]) = half4(
                    half(clamp(v.x, -65504.0f, 65504.0f)), half(clamp(v.y, -65504.0f, 65504.0f)),
                    half(clamp(v.z, -65504.0f, 65504.0f)), half(clamp(v.w, -65504.0f, 65504.0f)));
            }
        } else {
            for (uint j = 0u; j < 16u; ++j)
                sA[r][kc + j] = (gm < p.M && gk0 + j < p.K) ? half(clamp(x[ulong(gm) * p.K + gk0 + j], -65504.0f, 65504.0f)) : half(0.0h);
        }

        unpack_row16_to_half(w, s, b, p.kind, gn, gk0, p.N, p.K, p.bits, p.gs, p.wpr, p.gs_shift, gpr, p.gm, &sB[r][kc]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 fA[4], fB[4];
            for (uint mi = 0u; mi < 4u; ++mi)
                simdgroup_load(fA[mi], &sA[sg_m * 32u + mi * 8u][ks], 40);
            for (uint ni = 0u; ni < 4u; ++ni)
                simdgroup_load(fB[ni], &sB[sg_n * 32u + ni * 8u][ks], 40, ulong2(0, 0), true);
            for (uint mi = 0u; mi < 4u; ++mi)
                for (uint ni = 0u; ni < 4u; ++ni)
                    simdgroup_multiply_accumulate(acc[mi][ni], fA[mi], fB[ni], acc[mi][ni]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint mi = 0u; mi < 4u; ++mi) {
        uint om = m0 + sg_m * 32u + mi * 8u;
        if (om >= p.M) continue;
        for (uint ni = 0u; ni < 4u; ++ni) {
            uint on = n0 + sg_n * 32u + ni * 8u;
            if (on >= p.N) continue;
            if (om + 8u <= p.M && on + 8u <= p.N) {
                simdgroup_store(acc[mi][ni], y + ulong(om) * p.N + on, p.N);
            } else {
                simdgroup_store(acc[mi][ni], &s_edge[sg][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = lane; e < 64u; e += 32u) {
                    uint lr = e >> 3u, lc = e & 7u;
                    if (om + lr < p.M && on + lc < p.N) y[ulong(om + lr) * p.N + (on + lc)] = s_edge[sg][e];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void be_m_qmm_jangh_bm8(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_max = p.M - 1u, mask = (1u << p.bits) - 1u;
    device const uint *wr = w + ulong(row) * p.wpr;
    float ctr = 0.5f * float(mask);
    float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
    float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint c = lane; c < p.K; c += 32u) {
        uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        float u = float(q & mask) - ctr;
        float cv = u * fma(beta, u * u, alpha);
        a0 = fma(cv, m_bm8_xrow(x, m0, 0u, m_max, p.K)[c], a0); a1 = fma(cv, m_bm8_xrow(x, m0, 1u, m_max, p.K)[c], a1);
        a2 = fma(cv, m_bm8_xrow(x, m0, 2u, m_max, p.K)[c], a2); a3 = fma(cv, m_bm8_xrow(x, m0, 3u, m_max, p.K)[c], a3);
        a4 = fma(cv, m_bm8_xrow(x, m0, 4u, m_max, p.K)[c], a4); a5 = fma(cv, m_bm8_xrow(x, m0, 5u, m_max, p.K)[c], a5);
        a6 = fma(cv, m_bm8_xrow(x, m0, 6u, m_max, p.K)[c], a6); a7 = fma(cv, m_bm8_xrow(x, m0, 7u, m_max, p.K)[c], a7);
    }
    m_bm8_store(y, m0, p.M, p.N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7, fp16_to_f32(scales[row]));
}

kernel void be_m_qmm_jangt_bm8(
    device const uint *jt_packed [[buffer(0)]], device const float *jt_scale [[buffer(1)]],
    device const int *jt_ocol [[buffer(2)]], device const uint16_t *jt_wout [[buffer(3)]],
    device const float *x_orig [[buffer(4)]], device const float *x_rot [[buffer(5)]],
    device float *y [[buffer(6)]], constant JangtGemvP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_max = p.M - 1u, hk = p.K >> 1u;
    device const uint *wr = jt_packed + ulong(row) * p.W;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint t = lane; t < hk; t += 32u) {
        uint off = t * p.b2 - ((p.b2 & 1u) * (t & 1u));
        uint wi = off >> 5u, sh = off & 31u;
        uint st = wr[wi] >> sh;
        if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
        uint pr = (((st & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
        float w0 = (fp16_to_f32(uint16_t(pr & 0xFFFFu)) - p.mu0) * p.isd0;
        float w1 = (fp16_to_f32(uint16_t(pr >> 16u)) - p.mu1) * p.isd1;
        uint c = 2u * t;
        auto mac2 = [&](uint u, thread float &acc) {
            device const float *xr = m_bm8_xrow(x_rot, m0, u, m_max, p.K);
            acc = fma(w0, xr[c], fma(w1, xr[c + 1u], acc));
        };
        mac2(0u, a0); mac2(1u, a1); mac2(2u, a2); mac2(3u, a3);
        mac2(4u, a4); mac2(5u, a5); mac2(6u, a6); mac2(7u, a7);
    }
    float sc = jt_scale[row];
    a0 = simd_sum(a0) * sc; a1 = simd_sum(a1) * sc; a2 = simd_sum(a2) * sc; a3 = simd_sum(a3) * sc;
    a4 = simd_sum(a4) * sc; a5 = simd_sum(a5) * sc; a6 = simd_sum(a6) * sc; a7 = simd_sum(a7) * sc;
    if (p.has_out != 0u && p.O > 0u) {
        device const uint16_t *wo = jt_wout + ulong(row) * p.O;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        for (uint o = lane; o < p.O; o += 32u) {
            int col = jt_ocol[o];
            if (col >= 0 && uint(col) < p.K) {
                float wv = fp16_to_f32(wo[o]);
                o0 = fma(m_bm8_xrow(x_orig, m0, 0u, m_max, p.K)[col], wv, o0); o1 = fma(m_bm8_xrow(x_orig, m0, 1u, m_max, p.K)[col], wv, o1);
                o2 = fma(m_bm8_xrow(x_orig, m0, 2u, m_max, p.K)[col], wv, o2); o3 = fma(m_bm8_xrow(x_orig, m0, 3u, m_max, p.K)[col], wv, o3);
                o4 = fma(m_bm8_xrow(x_orig, m0, 4u, m_max, p.K)[col], wv, o4); o5 = fma(m_bm8_xrow(x_orig, m0, 5u, m_max, p.K)[col], wv, o5);
                o6 = fma(m_bm8_xrow(x_orig, m0, 6u, m_max, p.K)[col], wv, o6); o7 = fma(m_bm8_xrow(x_orig, m0, 7u, m_max, p.K)[col], wv, o7);
            }
        }
        a0 += simd_sum(o0); a1 += simd_sum(o1); a2 += simd_sum(o2); a3 += simd_sum(o3);
        a4 += simd_sum(o4); a5 += simd_sum(o5); a6 += simd_sum(o6); a7 += simd_sum(o7);
    }
    if (lane == 0u) {
        if (m0 + 0u < p.M) y[ulong(m0 + 0u) * p.N + row] = a0;
        if (m0 + 1u < p.M) y[ulong(m0 + 1u) * p.N + row] = a1;
        if (m0 + 2u < p.M) y[ulong(m0 + 2u) * p.N + row] = a2;
        if (m0 + 3u < p.M) y[ulong(m0 + 3u) * p.N + row] = a3;
        if (m0 + 4u < p.M) y[ulong(m0 + 4u) * p.N + row] = a4;
        if (m0 + 5u < p.M) y[ulong(m0 + 5u) * p.N + row] = a5;
        if (m0 + 6u < p.M) y[ulong(m0 + 6u) * p.N + row] = a6;
        if (m0 + 7u < p.M) y[ulong(m0 + 7u) * p.N + row] = a7;
    }
}

kernel void be_m_qmm_mxfp8_bm8(
    device const uint8_t *w [[buffer(0)]], device const uint8_t *scales [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
    constant GemvP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_max = p.M - 1u, gpr = p.K >> 5u;
    device const uint8_t *wr = w + ulong(row) * p.K, *sr = scales + ulong(row) * gpr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = 0; g < gpr; ++g) {
        uint e = sr[g], c = g * 32u + lane;
        float sc = (e == 0u) ? 0.0f : as_type<float>(e << 23u);
        float wv = msl_fp8_e4m3(wr[c]) * sc;
        a0 = fma(wv, m_bm8_xrow(x, m0, 0u, m_max, p.K)[c], a0); a1 = fma(wv, m_bm8_xrow(x, m0, 1u, m_max, p.K)[c], a1);
        a2 = fma(wv, m_bm8_xrow(x, m0, 2u, m_max, p.K)[c], a2); a3 = fma(wv, m_bm8_xrow(x, m0, 3u, m_max, p.K)[c], a3);
        a4 = fma(wv, m_bm8_xrow(x, m0, 4u, m_max, p.K)[c], a4); a5 = fma(wv, m_bm8_xrow(x, m0, 5u, m_max, p.K)[c], a5);
        a6 = fma(wv, m_bm8_xrow(x, m0, 6u, m_max, p.K)[c], a6); a7 = fma(wv, m_bm8_xrow(x, m0, 7u, m_max, p.K)[c], a7);
    }
    m_bm8_store(y, m0, p.M, p.N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}
)MSL";

/* Minimal JSON parser */
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false; double num = 0.0; std::string str;
    std::vector<JVal> arr; std::map<std::string, JVal> obj;
    const JVal* get(const std::string& k) const { auto it = obj.find(k); return (it == obj.end()) ? nullptr : &it->second; }
    int64_t i64(const std::string& k, int64_t d = 0) const { auto v = get(k); return (v && v->kind == Num) ? (int64_t)llround(v->num) : d; }
    double f64(const std::string& k, double d = 0.0) const { auto v = get(k); return (v && v->kind == Num) ? v->num : d; }
    bool boolean(const std::string& k, bool d = false) const { auto v = get(k); return (v && v->kind == Bool) ? v->b : d; }
    std::string string(const std::string& k, const std::string& d = "") const { auto v = get(k); return (v && v->kind == Str) ? v->str : d; }
};

struct JParser {
    const char* s; size_t len; size_t pos = 0;
    void ws() { while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos; }
    bool pstr(std::string& o) {
        if (pos >= len || s[pos] != '"') return false;
        ++pos; o.clear();
        while (pos < len && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < len) { ++pos; o.push_back(s[pos++]); }
            else o.push_back(s[pos++]);
        }
        if (pos >= len) return false;
        ++pos; return true;
    }
    bool pval(JVal& v) {
        ws(); if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') { v.kind = JVal::Str; return pstr(v.str); }
        if (c == '{') {
            v.kind = JVal::Obj; ++pos; ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                ws(); std::string k; if (!pstr(k)) return false;
                ws(); if (pos >= len || s[pos] != ':') return false;
                ++pos; JVal ch; if (!pval(ch)) return false;
                v.obj[std::move(k)] = std::move(ch);
                ws(); if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.kind = JVal::Arr; ++pos; ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                JVal ch; if (!pval(ch)) return false;
                v.arr.push_back(std::move(ch));
                ws(); if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && pos + 4 <= len && memcmp(s + pos, "true", 4) == 0) { v.kind = JVal::Bool; v.b = true; pos += 4; return true; }
        if (c == 'f' && pos + 5 <= len && memcmp(s + pos, "false", 5) == 0) { v.kind = JVal::Bool; v.b = false; pos += 5; return true; }
        if (c == 'n' && pos + 4 <= len && memcmp(s + pos, "null", 4) == 0) { v.kind = JVal::Null; pos += 4; return true; }
        char* ep = nullptr; v.num = strtod(s + pos, &ep);
        if (ep == s + pos) return false;
        v.kind = JVal::Num; pos = (size_t)(ep - s); return true;
    }
};

struct TensorInfo { std::string file, dtype; std::vector<uint64_t> shape; uint64_t off = 0, len = 0; };

/* Persistent F_NOCACHE FD cache (thread-safe lookup + lock-free pread!) */
struct MetalFdCache {
    std::mutex mu;
    std::unordered_map<std::string, int> fds;
    bool use_nocache = true;
    ~MetalFdCache() { for (auto& kv : fds) if (kv.second >= 0) close(kv.second); }
    int get_fd(const std::string& path) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = fds.find(path);
        if (it != fds.end()) return it->second;
        int fd = open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            if (use_nocache) (void)fcntl(fd, F_NOCACHE, 1);
            fds[path] = fd;
        }
        return fd;
    }
    bool read_at_fd(int fd, uint64_t off, void* dst, size_t len) {
        if (fd < 0) return false;
        uint8_t* p = (uint8_t*)dst;
        size_t done = 0;
        while (done < len) {
            ssize_t n = pread(fd, p + done, len - done, (off_t)(off + done));
            if (n <= 0) return false;
            done += (size_t)n;
        }
        return true;
    }
    bool read_at(const std::string& path, uint64_t off, void* dst, size_t len) {
        return read_at_fd(get_fd(path), off, dst, len);
    }
};
static MetalFdCache g_mtl_fds;

/* Zero-copy pread + F_NOCACHE directly into MTLBuffer(StorageModeShared)! */
static id<MTLBuffer> load_mtl_buf_nocache(id<MTLDevice> dev, const TensorInfo& t, uint64_t& tot_bytes) {
    if (t.len == 0) return nil;
    id<MTLBuffer> buf = [dev newBufferWithLength:t.len options:MTLResourceStorageModeShared];
    if (!buf) return nil;
    if (!g_mtl_fds.read_at(t.file, t.off, [buf contents], t.len)) return nil;
    tot_bytes += t.len;
    return buf;
}

static id<MTLBuffer> load_vec_f32_mtl(id<MTLDevice> dev, const std::unordered_map<std::string, TensorInfo>& ts, const std::string& name, uint64_t& tot_bytes, uint32_t* out_len = nullptr) {
    auto it = ts.find(name);
    if (it == ts.end()) return nil;
    const TensorInfo& t = it->second;
    uint64_t n = 1; for (auto d : t.shape) n *= d;
    std::vector<uint8_t> raw(t.len);
    if (!g_mtl_fds.read_at(t.file, t.off, raw.data(), t.len)) return nil;
    id<MTLBuffer> buf = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    float* dst = (float*)[buf contents];
    if (t.dtype == "F32") memcpy(dst, raw.data(), n * 4);
    else if (t.dtype == "BF16") {
        const uint16_t* p = (const uint16_t*)raw.data();
        for (uint64_t i = 0; i < n; ++i) { uint32_t u = (uint32_t)p[i] << 16; memcpy(&dst[i], &u, 4); }
    } else if (t.dtype == "F16") {
        const __fp16* p = (const __fp16*)raw.data();
        for (uint64_t i = 0; i < n; ++i) dst[i] = (float)p[i];
    }
    if (out_len) *out_len = (uint32_t)n;
    tot_bytes += n * 4;
    return buf;
}

static inline uint16_t mtl_f32_to_bf16(float v) {
    uint32_t u = 0; memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float mtl_elem_to_f32(const uint8_t* raw, const std::string& dt, size_t idx) {
    if (dt == "F32") { float v = 0.0f; memcpy(&v, raw + idx * 4, 4); return v; }
    if (dt == "BF16") { uint16_t b = 0; memcpy(&b, raw + idx * 2, 2); uint32_t u = (uint32_t)b << 16; float v = 0.0f; memcpy(&v, &u, 4); return v; }
    __fp16 h; memcpy(&h, raw + idx * 2, 2); return (float)h;
}

static inline float mtl_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (uint32_t)(b >> 7u) << 31u, e = (b >> 3u) & 0xFu, m = b & 0x7u;
    uint32_t u = 0u;
    if (e == 0u) {
        if (m == 0u) { u = s; float v = 0.0f; memcpy(&v, &u, 4); return v; }
        u = s | 0x3F800000u; float v = 0.0f; memcpy(&v, &u, 4); return v * ((float)m * (1.0f / 512.0f));
    }
    if (e == 15u && m == 7u) return 0.0f;
    u = s | ((e + 120u) << 23u) | (m << 20u);
    float v = 0.0f; memcpy(&v, &u, 4); return v;
}

static inline float mtl_ue8m0_to_f32(uint8_t sb) {
    if (sb == 255u) return 0.0f;
    uint32_t u = (sb == 0u) ? 0x00400000u : ((uint32_t)sb << 23u);
    float v = 0.0f; memcpy(&v, &u, 4); return v;
}

static inline float mtl_fp4_e2m1_to_f32(uint32_t nib) {
    static constexpr float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    return (nib & 8u) ? -kMag[nib & 7u] : kMag[nib & 7u];
}

static bool mtl_has_any(const std::unordered_map<std::string, TensorInfo>& ts, const std::string& pref) {
    return ts.count(pref + ".weight") || ts.count(pref + ".qweight") || ts.count(pref + ".weight_packed") ||
           ts.count(pref + "._weight_qdata") || ts.count(pref + ".trellis") ||
           ts.count(pref + ".tq2_packed") || ts.count(pref + ".jt_packed") || ts.count(pref);
}

static inline float mtl_fp16_bits_to_f32(uint16_t b) { __fp16 h; memcpy(&h, &b, 2); return (float)h; }
static inline uint16_t mtl_f32_to_fp16_bits(float v) { __fp16 h = (__fp16)v; uint16_t b = 0; memcpy(&b, &h, 2); return b; }

static void mtl_fwht128_inplace(double* v) {
    for (uint32_t h = 1u; h < 128u; h <<= 1u)
        for (uint32_t i = 0u; i < 128u; i += (h << 1u))
            for (uint32_t j = i; j < i + h; ++j) { double a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
}

struct MetalMatrix {
    /* 1=F32, 2=BF16, 3=F16, 4=JANG_AFFINE, 5=GGUF_Q4_0, 6=GGUF_Q5_0, 7=GGUF_Q8_0,
     * 8=GGUF_Q4_K, 9=GGUF_Q5_K, 10=GGUF_Q6_K, 11=BLOCK_FP8, 12=GGUF_IQ4_NL,
     * 13=GGUF_Q4_1, 14=GGUF_Q5_1, 15=GGUF_Q2_K, 16=GGUF_Q3_K,
     * 17=FP4_MICRO (NVFP4/MXFP4), 18=NF4 (bitsandbytes),
     * 19=GGUF_EXT (IQ1/2/3/4_XS/TQ1/TQ2/MXFP4/NVFP4/Q1_0/Q2_0/PQ2_0/PTQ1_0),
     * 20=JANGH (2/3/4/6/8-bit tq2_packed), 21=JANGT (jt_packed), 22=MXFP8 */
    uint32_t kind = 0;
    uint32_t N = 0, K = 0, bits = 0, gs = 0, wpr = 0, had_block = 0;
    float global_mult = 1.0f;
    BeJangtParams jangt_p{};
    id<MTLBuffer> w = nil, s = nil, b = nil, b_eff = nil, bias = nil, signs = nil, jt_cs = nil, jt_ocol = nil;
};

static id<MTLBuffer> mtl_build_beff_bf16(
    id<MTLDevice> dev, id<MTLBuffer> s_buf, id<MTLBuffer> b_buf, size_t cnt, uint32_t bits, uint64_t& tot)
{
    if (!s_buf || !b_buf || cnt == 0u || bits < 2u || bits > 8u) return nil;
    id<MTLBuffer> out = [dev newBufferWithLength:cnt * 2 options:MTLResourceStorageModeShared];
    const uint16_t* sp = (const uint16_t*)[s_buf contents];
    const uint16_t* bp = (const uint16_t*)[b_buf contents];
    uint16_t* dp = (uint16_t*)[out contents];
    const float off_f = (float)(1u << (bits - 1u));
    for (size_t i = 0; i < cnt; ++i) {
        uint32_t su = (uint32_t)sp[i] << 16u, bu = (uint32_t)bp[i] << 16u;
        float sv, bv; memcpy(&sv, &su, 4); memcpy(&bv, &bu, 4);
        dp[i] = mtl_f32_to_bf16(bv + off_f * sv);
    }
    tot += cnt * 2;
    return out;
}

static bool load_mtl_matrix(
    id<MTLDevice> dev, const std::unordered_map<std::string, TensorInfo>& ts,
    const std::string& pref, uint32_t N, uint32_t K, MetalMatrix& out, uint64_t& tot,
    uint32_t sub_r0 = 0, bool allow_bias = true)
{
    out.N = N; out.K = K;
    auto attach_bias = [&]() {
        if (allow_bias && ts.count(pref + ".bias")) {
            uint32_t blen = 0;
            id<MTLBuffer> fb = load_vec_f32_mtl(dev, ts, pref + ".bias", tot, &blen);
            if (fb && (sub_r0 > 0 || N < blen)) {
                id<MTLBuffer> sb = [dev newBufferWithLength:(size_t)N * 4 options:MTLResourceStorageModeShared];
                memcpy([sb contents], (const float*)[fb contents] + sub_r0, (size_t)N * 4);
                out.bias = sb;
            } else out.bias = fb;
        }
        if (!out.signs && ts.count(pref + ".signs")) {
            out.signs = load_vec_f32_mtl(dev, ts, pref + ".signs", tot);
            if (out.had_block == 0u) out.had_block = 512u;
        }
    };

    /* 0a. JANGH (.tq2_packed U32 + .tq2_scales F16, 2/3/4/6/8-bit OddCubicV2 + FWHT-32) */
    if (ts.count(pref + ".tq2_packed") && ts.count(pref + ".tq2_scales")) {
        const auto& tw = ts.at(pref + ".tq2_packed");
        const auto& ts_ = ts.at(pref + ".tq2_scales");
        out.kind = 20; out.wpr = (uint32_t)tw.shape.back();
        out.bits = (out.wpr * 32u) / K; out.gs = 32u; out.had_block = 32u;
        size_t wb = (size_t)N * out.wpr * 4, sb = (size_t)N * 2;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * out.wpr * 4, [out.w contents], wb)) return false;
        if (!g_mtl_fds.read_at(ts_.file, ts_.off + (uint64_t)sub_r0 * 2, [out.s contents], sb)) return false;
        tot += wb + sb; attach_bias(); return true;
    }

    /* 0b. JANGT (.jt_packed U32 + .jt_scale F32 + .jt_su F32 + .jt_ocol I32 + .jt_wout F16 [+ .jt_cs F32]) */
    if (ts.count(pref + ".jt_packed") && ts.count(pref + ".jt_scale") && ts.count(pref + ".jt_su")) {
        const auto& tw = ts.at(pref + ".jt_packed");
        const auto& ts_ = ts.at(pref + ".jt_scale");
        uint32_t W = (uint32_t)tw.shape.back();
        if ((K % 128u) != 0u || !be_jangt_resolve_rate(K, W, &out.jangt_p)) return false;
        size_t wb = (size_t)N * W * 4;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * W * 4, [out.w contents], wb)) return false;
        std::vector<uint8_t> rs(ts_.len);
        if (!g_mtl_fds.read_at(ts_.file, ts_.off, rs.data(), ts_.len)) return false;
        out.s = [dev newBufferWithLength:(size_t)N * 4 options:MTLResourceStorageModeShared];
        float* ds = (float*)[out.s contents];
        for (uint32_t r = 0; r < N; ++r) ds[r] = mtl_elem_to_f32(rs.data(), ts_.dtype, sub_r0 + r);
        out.signs = load_vec_f32_mtl(dev, ts, pref + ".jt_su", tot);
        if (ts.count(pref + ".jt_cs")) out.jt_cs = load_vec_f32_mtl(dev, ts, pref + ".jt_cs", tot);
        uint32_t O = 0;
        if (ts.count(pref + ".jt_ocol") && ts.count(pref + ".jt_wout")) {
            const auto& to = ts.at(pref + ".jt_ocol");
            const auto& two = ts.at(pref + ".jt_wout");
            if (!to.shape.empty()) {
                O = (uint32_t)to.shape.back();
                out.jt_ocol = load_mtl_buf_nocache(dev, to, tot);
                size_t wob = (size_t)N * O * 2;
                out.b = [dev newBufferWithLength:wob options:MTLResourceStorageModeShared];
                if (!g_mtl_fds.read_at(two.file, two.off + (uint64_t)sub_r0 * O * 2, [out.b contents], wob)) return false;
                tot += wob;
            }
        }
        out.kind = 21; out.wpr = W; out.gs = O; out.bits = out.jangt_p.b2;
        tot += wb + (size_t)N * 4; attach_bias(); return true;
    }

    /* 1. JANG / MLX Affine (.weight U32 + .scales [BF16/F16/F32] + .biases [BF16/F16/F32]) -> Normalized to BF16! */
    if (ts.count(pref + ".scales") && ts.count(pref + ".biases") && ts.count(pref + ".weight")) {
        const auto& tw = ts.at(pref + ".weight");
        const auto& ts_ = ts.at(pref + ".scales");
        const auto& tb = ts.at(pref + ".biases");
        if (tw.dtype != "U32") return false;
        out.kind = 4;
        out.wpr = (uint32_t)tw.shape.back();
        out.bits = (out.wpr * 32u) / K;
        uint32_t gpr = (uint32_t)ts_.shape.back();
        out.gs = K / gpr;

        size_t wb = (size_t)N * out.wpr * 4;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * out.wpr * 4, [out.w contents], wb)) return false;

        size_t sc_cnt = (size_t)N * gpr;
        out.s = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
        out.b = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
        if (ts_.dtype == "BF16" && tb.dtype == "BF16") {
            if (!g_mtl_fds.read_at(ts_.file, ts_.off + (uint64_t)sub_r0 * gpr * 2, [out.s contents], sc_cnt * 2)) return false;
            if (!g_mtl_fds.read_at(tb.file,  tb.off  + (uint64_t)sub_r0 * gpr * 2, [out.b contents], sc_cnt * 2)) return false;
        } else {
            size_t es = (ts_.dtype == "F32") ? 4 : 2, eb = (tb.dtype == "F32") ? 4 : 2;
            std::vector<uint8_t> rs(sc_cnt * es), rb(sc_cnt * eb);
            if (!g_mtl_fds.read_at(ts_.file, ts_.off + (uint64_t)sub_r0 * gpr * es, rs.data(), rs.size())) return false;
            if (!g_mtl_fds.read_at(tb.file,  tb.off  + (uint64_t)sub_r0 * gpr * eb, rb.data(), rb.size())) return false;
            uint16_t* ds = (uint16_t*)[out.s contents];
            uint16_t* db = (uint16_t*)[out.b contents];
            for (size_t i = 0; i < sc_cnt; ++i) {
                ds[i] = mtl_f32_to_bf16(mtl_elem_to_f32(rs.data(), ts_.dtype, i));
                db[i] = mtl_f32_to_bf16(mtl_elem_to_f32(rb.data(), tb.dtype, i));
            }
        }
        tot += wb + sc_cnt * 4;
        if (out.gs == 64u && out.bits >= 2u && out.bits <= 8u) {
            out.b_eff = mtl_build_beff_bf16(dev, out.s, out.b, sc_cnt, out.bits, tot);
        }
        attach_bias();
        return true;
    }

    /* 1b. MLX NVFP4 / MXFP4 (.weight U32/U8 + .scales U8/F8_E4M3 without .biases!) */
    if (ts.count(pref + ".scales") && !ts.count(pref + ".biases") && ts.count(pref + ".weight")) {
        const auto& tw = ts.at(pref + ".weight");
        const auto& ts_ = ts.at(pref + ".scales");
        if ((tw.dtype == "U32" || tw.dtype == "U8") && (ts_.dtype == "U8" || ts_.dtype == "F8_E4M3")) {
            uint32_t gpr = (uint32_t)ts_.shape.back();
            uint32_t gs = K / gpr;
            if (gs == 16u || gs == 32u) {
                bool is_nvfp4 = (gs == 16u || ts_.dtype == "F8_E4M3");
                size_t wb = (size_t)N * (K / 2u), sb = (size_t)N * gpr;
                out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
                out.s = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
                if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * (K / 2u), [out.w contents], wb)) return false;
                if (!g_mtl_fds.read_at(ts_.file, ts_.off + (uint64_t)sub_r0 * gpr, [out.s contents], sb)) return false;
                out.kind = 17; out.bits = is_nvfp4 ? 1u : 0u; out.gs = gs; out.wpr = K / 8u; out.global_mult = 1.0f;
                tot += wb + sb; attach_bias(); return true;
            }
        }
        if ((tw.dtype == "F8_E4M3" || tw.dtype == "U32" || tw.dtype == "U8") &&
            (ts_.dtype == "U8" || ts_.dtype == "F8_E8M0") &&
            (K / (uint32_t)ts_.shape.back()) == 32u &&
            (tw.dtype == "F8_E4M3" || tw.shape.back() * 4ULL == K || tw.shape.back() == K)) {
            uint32_t gpr = K / 32u;
            size_t wb = (size_t)N * K, sb = (size_t)N * gpr;
            out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
            out.s = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
            if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * K, [out.w contents], wb)) return false;
            if (!g_mtl_fds.read_at(ts_.file, ts_.off + (uint64_t)sub_r0 * gpr, [out.s contents], sb)) return false;
            out.kind = 22; out.gs = 32u; tot += wb + sb; attach_bias(); return true;
        }
    }

    /* 1c. TorchAO _weight_qdata (F8_E4M3 -> kind 11, I8 -> kind 4 8-bit Affine) */
    if (ts.count(pref + "._weight_qdata") && ts.count(pref + "._weight_scale")) {
        const auto& tw = ts.at(pref + "._weight_qdata");
        const auto& ts_ = ts.at(pref + "._weight_scale");
        std::vector<uint8_t> rsc(ts_.len);
        if (!g_mtl_fds.read_at(ts_.file, ts_.off, rsc.data(), ts_.len)) return false;
        if (tw.dtype == "F8_E4M3") {
            size_t wb = (size_t)N * K;
            out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
            if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * K, [out.w contents], wb)) return false;
            out.s = [dev newBufferWithLength:(size_t)N * 4 options:MTLResourceStorageModeShared];
            float* ds = (float*)[out.s contents];
            for (uint32_t r = 0; r < N; ++r) ds[r] = mtl_elem_to_f32(rsc.data(), ts_.dtype, sub_r0 + r);
            out.kind = 11; out.bits = 1u; out.gs = K; tot += wb + (size_t)N * 4; attach_bias(); return true;
        } else if (tw.dtype == "I8") {
            std::vector<int8_t> ri8((size_t)N * K);
            if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * K, ri8.data(), ri8.size())) return false;
            std::vector<uint8_t> rzp; bool has_zp = false;
            if (ts.count(pref + "._weight_zero_point")) {
                const auto& tz = ts.at(pref + "._weight_zero_point"); rzp.resize(tz.len);
                has_zp = g_mtl_fds.read_at(tz.file, tz.off, rzp.data(), tz.len);
            }
            out.kind = 4; out.bits = 8u; out.wpr = K / 4u;
            out.gs = ((K % 128u) == 0u) ? 128u : (((K % 64u) == 0u) ? 64u : 16u);
            uint32_t gpr = K / out.gs;
            size_t wb = (size_t)N * out.wpr * 4, sc_cnt = (size_t)N * gpr;
            out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
            out.s = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
            out.b = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
            uint8_t* du8 = (uint8_t*)[out.w contents];
            for (size_t i = 0; i < ri8.size(); ++i) du8[i] = (uint8_t)((int)ri8[i] + 128);
            uint16_t* ds = (uint16_t*)[out.s contents]; uint16_t* db = (uint16_t*)[out.b contents];
            for (uint32_t r = 0; r < N; ++r) {
                float sc = mtl_elem_to_f32(rsc.data(), ts_.dtype, sub_r0 + r);
                float zp = has_zp ? (float)((const int8_t*)rzp.data())[sub_r0 + r] : 0.0f;
                uint16_t bs = mtl_f32_to_bf16(sc), bb = mtl_f32_to_bf16((-128.0f - zp) * sc);
                for (uint32_t g = 0; g < gpr; ++g) { ds[(size_t)r * gpr + g] = bs; db[(size_t)r * gpr + g] = bb; }
            }
            tot += wb + sc_cnt * 4; attach_bias(); return true;
        }
    }

    /* 1d. bitsandbytes NF4 / FP4 (single & nested double-quant!) */
    if (ts.count(pref + ".weight.absmax") && ts.count(pref + ".weight.quant_map") && ts.count(pref + ".weight")) {
        const auto& tw = ts.at(pref + ".weight");
        const auto& ta = ts.at(pref + ".weight.absmax");
        const auto& tqm = ts.at(pref + ".weight.quant_map");
        uint32_t gs = 64u, nested_gs = 256u; float nested_off = 0.0f;
        for (const char* qst : { ".weight.quant_state.bitsandbytes__nf4", ".weight.quant_state.bitsandbytes__fp4" }) {
            if (ts.count(pref + qst)) {
                const auto& tq = ts.at(pref + qst); std::vector<uint8_t> rjs(tq.len);
                if (g_mtl_fds.read_at(tq.file, tq.off, rjs.data(), tq.len)) {
                    std::string jstr((const char*)rjs.data(), rjs.size());
                    JVal jv; JParser jp{ jstr.c_str(), jstr.size(), 0 };
                    if (jp.pval(jv)) {
                        gs = (uint32_t)jv.i64("blocksize", 64);
                        nested_gs = (uint32_t)jv.i64("nested_blocksize", 256);
                        nested_off = (float)jv.f64("nested_offset", 0.0);
                    }
                }
            }
        }
        std::vector<uint8_t> rw(tw.len), ra(ta.len), rqm(tqm.len);
        if (!g_mtl_fds.read_at(tw.file, tw.off, rw.data(), tw.len) ||
            !g_mtl_fds.read_at(ta.file, ta.off, ra.data(), ta.len) ||
            !g_mtl_fds.read_at(tqm.file, tqm.off, rqm.data(), tqm.len)) return false;
        uint32_t full_N = (uint32_t)((tw.len * 2ULL) / K);
        size_t num_blks = ((size_t)full_N * K) / gs;
        std::vector<float> abs_f32(num_blks);
        if (ts.count(pref + ".weight.nested_absmax") && ts.count(pref + ".weight.nested_quant_map")) {
            const auto& tna = ts.at(pref + ".weight.nested_absmax");
            const auto& tnqm = ts.at(pref + ".weight.nested_quant_map");
            std::vector<uint8_t> rna(tna.len), rnqm(tnqm.len);
            if (!g_mtl_fds.read_at(tna.file, tna.off, rna.data(), tna.len) ||
                !g_mtl_fds.read_at(tnqm.file, tnqm.off, rnqm.data(), tnqm.len)) return false;
            const float* nabs = (const float*)rna.data(); const float* nqm = (const float*)rnqm.data();
            for (size_t b = 0; b < num_blks; ++b) abs_f32[b] = nqm[ra[b]] * nabs[b / nested_gs] + nested_off;
        } else {
            for (size_t b = 0; b < num_blks; ++b) abs_f32[b] = mtl_elem_to_f32(ra.data(), ta.dtype, b);
        }
        out.kind = 18; out.bits = 4u; out.gs = gs; out.wpr = K / 8u;
        uint32_t gpr = K / gs;
        size_t wb = (size_t)N * out.wpr * 4, sb = (size_t)N * gpr * 2;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        out.b = [dev newBufferWithBytes:rqm.data() length:64 options:MTLResourceStorageModeShared];
        uint32_t* dw = (uint32_t*)[out.w contents]; memset(dw, 0, wb);
        uint16_t* ds = (uint16_t*)[out.s contents];
        for (uint32_t r = 0; r < N; ++r) {
            size_t src0 = (size_t)(sub_r0 + r) * K;
            uint32_t* drow = dw + (size_t)r * out.wpr;
            for (uint32_t c = 0; c < K; c += 2u) {
                uint8_t byte = rw[(src0 + c) >> 1u];
                uint32_t q0 = (byte >> 4u) & 0xFu, q1 = byte & 0xFu;
                drow[c >> 3u] |= (q0 << ((c & 7u) * 4u)) | (q1 << (((c + 1u) & 7u) * 4u));
            }
            for (uint32_t g = 0; g < gpr; ++g) ds[(size_t)r * gpr + g] = mtl_f32_to_bf16(abs_f32[(size_t)(sub_r0 + r) * gpr + g]);
        }
        tot += wb + sb + 64; attach_bias(); return true;
    }

    /* 1e. ExLlamaV3 EXL3 (.trellis I16 + .suh/.su + .svh/.sv + .mcg/.mul1) -> Multi-threaded FWHT-128 decode into BF16! */
    if (ts.count(pref + ".trellis") && (ts.count(pref + ".suh") || ts.count(pref + ".su"))) {
        const auto& tt = ts.at(pref + ".trellis");
        if (tt.shape.size() != 3) return false;
        uint32_t tk = (uint32_t)tt.shape[0], tn = (uint32_t)tt.shape[1], words = (uint32_t)tt.shape[2];
        uint32_t bits2 = words / 8u;
        uint32_t variant = ts.count(pref + ".mul1") ? 2u : (ts.count(pref + ".mcg") ? 1u : 0u);
        static std::vector<float> cb_cache[3];
        if (cb_cache[variant].empty()) {
            cb_cache[variant].resize(65536);
            for (uint32_t x = 0; x < 65536u; ++x) {
                double val = 0.0;
                if (variant <= 1u) {
                    uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
                    uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
                    val = (double)mtl_fp16_bits_to_f32((uint16_t)h) + (double)mtl_fp16_bits_to_f32((uint16_t)(h >> 16));
                } else {
                    uint32_t p = x * 0x83dcd12du;
                    uint32_t s = (p & 0xffu) + ((p >> 8) & 0xffu) + ((p >> 16) & 0xffu) + (p >> 24);
                    val = (double)(1024u + s) * (double)mtl_fp16_bits_to_f32(0x1eeeu) + (double)mtl_fp16_bits_to_f32(0xc931u);
                }
                cb_cache[variant][x] = mtl_fp16_bits_to_f32(mtl_f32_to_fp16_bits((float)val));
            }
        }
        const float* cb = cb_cache[variant].data();
        std::vector<uint8_t> rt(tt.len);
        if (!g_mtl_fds.read_at(tt.file, tt.off, rt.data(), tt.len)) return false;
        std::vector<float> su(tk * 16u), sv(tn * 16u);
        auto rd_side = [&](const std::string& sf, const std::string& si, std::vector<float>& dst) -> bool {
            if (ts.count(sf)) {
                const auto& te = ts.at(sf); std::vector<uint8_t> r(te.len);
                if (!g_mtl_fds.read_at(te.file, te.off, r.data(), te.len)) return false;
                for (size_t i = 0; i < dst.size(); ++i) dst[i] = mtl_elem_to_f32(r.data(), te.dtype, i);
                return true;
            }
            if (ts.count(si)) {
                const auto& te = ts.at(si); std::vector<uint8_t> r(te.len);
                if (!g_mtl_fds.read_at(te.file, te.off, r.data(), te.len)) return false;
                const uint16_t* pk = (const uint16_t*)r.data();
                for (size_t i = 0; i < dst.size(); ++i) dst[i] = ((pk[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
                return true;
            }
            return false;
        };
        if (!rd_side(pref + ".suh", pref + ".su", su) || !rd_side(pref + ".svh", pref + ".sv", sv)) return false;
        out.kind = 2;
        size_t wb = (size_t)N * K * 2;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        uint16_t* dbf = (uint16_t*)[out.w contents];
        const uint16_t* trel = (const uint16_t*)rt.data();
        uint32_t kb128 = tk / 8u, nb128 = tn / 8u, ring_bits = words * 16u;
        uint32_t nth = std::min<uint32_t>(8u, std::max(1u, kb128));
        std::vector<std::thread> pool;
        for (uint32_t th = 0; th < nth; ++th) {
            pool.emplace_back([&, th]() {
                std::vector<double> blk(128 * 128); double col[128];
                for (uint32_t bk = th; bk < kb128; bk += nth) {
                    uint32_t k0 = bk * 128u;
                    for (uint32_t bn = 0; bn < nb128; ++bn) {
                        uint32_t n0 = bn * 128u;
                        if (n0 + 128u <= sub_r0 || n0 >= sub_r0 + N) continue;
                        for (uint32_t sk = 0; sk < 8u; ++sk) for (uint32_t sn = 0; sn < 8u; ++sn) {
                            const uint16_t* pk = trel + ((size_t)(bk * 8u + sk) * tn + (bn * 8u + sn)) * words;
                            uint32_t end = 0;
                            for (uint32_t i = 0; i < 256u; ++i) {
                                end += (bits2 >> 1u) + (((bits2 & 1u) != 0u) ? (i & 1u) : 0u);
                                uint16_t state = 0;
                                for (uint32_t b = 0; b < 16u; ++b) {
                                    uint32_t pos = (end + ring_bits - 16u + b) % ring_bits, wi = pos >> 5u;
                                    uint32_t wd = (uint32_t)pk[2u * wi] | ((uint32_t)pk[2u * wi + 1u] << 16u);
                                    state = (uint16_t)((state << 1u) | ((wd >> (31u - (pos & 31u))) & 1u));
                                }
                                uint32_t ln = i >> 3u, j = i & 7u;
                                uint32_t tr = 2u * (ln & 3u) + (j & 1u) + 8u * ((j >> 1u) & 1u);
                                uint32_t tc = (ln >> 2u) + 8u * (j >> 2u);
                                blk[(sk * 16u + tr) * 128u + (sn * 16u + tc)] = (double)cb[state];
                            }
                        }
                        for (uint32_t nl = 0; nl < 128u; ++nl) {
                            for (uint32_t kl = 0; kl < 128u; ++kl) col[kl] = blk[kl * 128u + nl];
                            mtl_fwht128_inplace(col);
                            for (uint32_t kl = 0; kl < 128u; ++kl) blk[kl * 128u + nl] = col[kl];
                        }
                        for (uint32_t kl = 0; kl < 128u; ++kl) mtl_fwht128_inplace(&blk[kl * 128u]);
                        for (uint32_t nl = 0; nl < 128u; ++nl) {
                            uint32_t gn = n0 + nl;
                            if (gn < sub_r0 || gn >= sub_r0 + N) continue;
                            double sv_v = (double)sv[gn] * (1.0 / 128.0);
                            uint16_t* drow = dbf + (size_t)(gn - sub_r0) * K;
                            for (uint32_t kl = 0; kl < 128u; ++kl) {
                                if (k0 + kl < K) drow[k0 + kl] = mtl_f32_to_bf16((float)(blk[kl * 128u + nl] * (double)su[k0 + kl] * sv_v));
                            }
                        }
                    }
                }
            });
        }
        for (auto& t : pool) t.join();
        tot += wb; attach_bias(); return true;
    }

    /* 2a. Compressed-Tensors NVFP4 / MXFP4 (.weight_packed U8 + .weight_scale F8_E4M3/U8) */
    if (ts.count(pref + ".weight_packed") && ts.count(pref + ".weight_scale") && ts.at(pref + ".weight_packed").dtype == "U8") {
        const auto& tw = ts.at(pref + ".weight_packed");
        const auto& ts_ = ts.at(pref + ".weight_scale");
        bool is_nvfp4 = (ts_.dtype == "F8_E4M3" || ts.count(pref + ".weight_global_scale") || ts.count(pref + ".weight_scale_2"));
        uint32_t gs = is_nvfp4 ? 16u : 32u, gpr = K / gs;
        float gmult = 1.0f;
        if (ts.count(pref + ".weight_global_scale")) {
            const auto& tg = ts.at(pref + ".weight_global_scale"); float gv = 1.0f;
            if (tg.len >= 4 && g_mtl_fds.read_at(tg.file, tg.off, &gv, 4) && gv != 0.0f) gmult = 1.0f / gv;
        } else if (ts.count(pref + ".weight_scale_2")) {
            const auto& tg = ts.at(pref + ".weight_scale_2");
            if (tg.len >= 4) (void)g_mtl_fds.read_at(tg.file, tg.off, &gmult, 4);
        }
        size_t wb = (size_t)N * (K / 2u), sb = (size_t)N * gpr;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
        if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * (K / 2u), [out.w contents], wb)) return false;
        if (!g_mtl_fds.read_at(ts_.file, ts_.off + (uint64_t)sub_r0 * gpr, [out.s contents], sb)) return false;
        out.kind = 17; out.bits = is_nvfp4 ? 1u : 0u; out.gs = gs; out.wpr = K / 8u; out.global_mult = gmult;
        tot += wb + sb; attach_bias(); return true;
    }

    /* 2. Compressed-Tensors W8A16 pack-quantized (.weight_packed I32 [N, K/4] + .weight_scale [N, 1]) */
    if (ts.count(pref + ".weight_packed") && ts.count(pref + ".weight_scale")) {
        const auto& tw = ts.at(pref + ".weight_packed");
        const auto& ts_ = ts.at(pref + ".weight_scale");
        out.kind = 4;
        out.wpr = (uint32_t)tw.shape.back();
        out.bits = (out.wpr * 32u) / K;
        out.gs = ((K % 128u) == 0u) ? 128u : (((K % 64u) == 0u) ? 64u : (((K % 32u) == 0u) ? 32u : 16u));
        uint32_t gpr = K / out.gs;
        float zp = (out.bits == 8u) ? 128.0f : 8.0f;

        size_t wb = (size_t)N * out.wpr * 4;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * out.wpr * 4, [out.w contents], wb)) return false;

        std::vector<uint8_t> rs(ts_.len);
        if (!g_mtl_fds.read_at(ts_.file, ts_.off, rs.data(), ts_.len)) return false;
        uint32_t s_cols = (ts_.shape.size() >= 2) ? (uint32_t)ts_.shape[1] : 1u;
        size_t sc_cnt = (size_t)N * gpr;
        out.s = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
        out.b = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
        uint16_t* ds = (uint16_t*)[out.s contents];
        uint16_t* db = (uint16_t*)[out.b contents];
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t g = 0; g < gpr; ++g) {
                uint32_t sc_c = (s_cols > 1u) ? ((g * out.gs) * s_cols / K) : 0u;
                float sc = mtl_elem_to_f32(rs.data(), ts_.dtype, (size_t)(sub_r0 + r) * s_cols + sc_c);
                ds[(size_t)r * gpr + g] = mtl_f32_to_bf16(sc);
                db[(size_t)r * gpr + g] = mtl_f32_to_bf16(-zp * sc);
            }
        }
        tot += wb + sc_cnt * 4;
        if (out.gs == 64u && out.bits >= 2u && out.bits <= 8u) {
            out.b_eff = mtl_build_beff_bf16(dev, out.s, out.b, sc_cnt, out.bits, tot);
        }
        attach_bias();
        return true;
    }

    /* 3. GPTQ-Int4 & AWQ-Int4 (.qweight + .qzeros + .scales) -> Repack to row-major 4-bit Affine! */
    if (ts.count(pref + ".qweight") && ts.count(pref + ".qzeros") && ts.count(pref + ".scales")) {
        const auto& tqw = ts.at(pref + ".qweight");
        const auto& tqz = ts.at(pref + ".qzeros");
        const auto& tsc = ts.at(pref + ".scales");
        std::vector<uint8_t> rqw(tqw.len), rqz(tqz.len), rsc(tsc.len);
        if (!g_mtl_fds.read_at(tqw.file, tqw.off, rqw.data(), tqw.len) ||
            !g_mtl_fds.read_at(tqz.file, tqz.off, rqz.data(), tqz.len) ||
            !g_mtl_fds.read_at(tsc.file, tsc.off, rsc.data(), tsc.len)) return false;
        const uint32_t* qw = (const uint32_t*)rqw.data();
        const uint32_t* qz = (const uint32_t*)rqz.data();
        uint32_t tot_N = (uint32_t)tsc.shape[1], tot_G = (uint32_t)tsc.shape[0];
        out.kind = 4; out.bits = 4u; out.gs = K / tot_G; out.wpr = K / 8u;
        bool is_awq = (tqw.shape[0] == K && tqw.shape[1] * 8ULL == tot_N);
        constexpr uint32_t kAwqShift[8] = { 0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u };

        size_t wb = (size_t)N * out.wpr * 4, sc_cnt = (size_t)N * tot_G;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
        out.b = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
        uint32_t* dw = (uint32_t*)[out.w contents];
        memset(dw, 0, wb);
        uint16_t* ds = (uint16_t*)[out.s contents];
        uint16_t* db = (uint16_t*)[out.b contents];
        uint32_t n_words = tot_N >> 3u;

        for (uint32_t r = 0; r < N; ++r) {
            uint32_t n = sub_r0 + r;
            uint32_t* drow = dw + (size_t)r * out.wpr;
            if (is_awq) {
                uint32_t nw = n >> 3u, nsh = kAwqShift[n & 7u];
                for (uint32_t c = 0; c < K; ++c) {
                    uint32_t q4 = (qw[(size_t)c * n_words + nw] >> nsh) & 0xFu;
                    drow[c >> 3u] |= (q4 << ((c & 7u) * 4u));
                }
                for (uint32_t g = 0; g < tot_G; ++g) {
                    float sc = mtl_elem_to_f32(rsc.data(), tsc.dtype, (size_t)g * tot_N + n);
                    uint32_t z = (qz[(size_t)g * n_words + nw] >> nsh) & 0xFu;
                    ds[(size_t)r * tot_G + g] = mtl_f32_to_bf16(sc);
                    db[(size_t)r * tot_G + g] = mtl_f32_to_bf16(-sc * (float)z);
                }
            } else {
                uint32_t nw = n >> 3u, nsh = (n & 7u) * 4u;
                for (uint32_t c = 0; c < K; ++c) {
                    uint32_t q4 = (qw[(size_t)(c >> 3u) * tot_N + n] >> ((c & 7u) * 4u)) & 0xFu;
                    drow[c >> 3u] |= (q4 << ((c & 7u) * 4u));
                }
                for (uint32_t g = 0; g < tot_G; ++g) {
                    float sc = mtl_elem_to_f32(rsc.data(), tsc.dtype, (size_t)g * tot_N + n);
                    uint32_t z = ((qz[(size_t)g * n_words + nw] >> nsh) + 1u) & 0xFu;
                    ds[(size_t)r * tot_G + g] = mtl_f32_to_bf16(sc);
                    db[(size_t)r * tot_G + g] = mtl_f32_to_bf16(-sc * (float)z);
                }
            }
        }
        tot += wb + sc_cnt * 4;
        if (out.gs == 64u && out.bits >= 2u && out.bits <= 8u) {
            out.b_eff = mtl_build_beff_bf16(dev, out.s, out.b, sc_cnt, out.bits, tot);
        }
        attach_bias();
        return true;
    }

    std::string wn = ts.count(pref + ".weight") ? (pref + ".weight") : pref;
    auto it = ts.find(wn);
    if (it == ts.end()) return false;
    const auto& tw = it->second;

    /* 3b. Compressed-Tensors int-quantized W8A8 / W8A16 (.weight I8 [N, K] + .weight_scale) */
    if (tw.dtype == "I8" && ts.count(pref + ".weight_scale")) {
        const auto& ts_ = ts.at(pref + ".weight_scale");
        std::vector<int8_t> ri8((size_t)N * K);
        if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * K, ri8.data(), ri8.size())) return false;
        std::vector<uint8_t> rsc(ts_.len);
        if (!g_mtl_fds.read_at(ts_.file, ts_.off, rsc.data(), ts_.len)) return false;
        size_t sc_len = 1; for (auto d : ts_.shape) sc_len *= d;
        out.kind = 4; out.bits = 8u; out.wpr = K / 4u;
        out.gs = ((K % 128u) == 0u) ? 128u : (((K % 64u) == 0u) ? 64u : 16u);
        uint32_t gpr = K / out.gs;
        size_t wb = (size_t)N * out.wpr * 4, sc_cnt = (size_t)N * gpr;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
        out.b = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
        uint8_t* du8 = (uint8_t*)[out.w contents];
        for (size_t i = 0; i < ri8.size(); ++i) du8[i] = (uint8_t)((int)ri8[i] + 128);
        uint16_t* ds = (uint16_t*)[out.s contents]; uint16_t* db = (uint16_t*)[out.b contents];
        for (uint32_t r = 0; r < N; ++r) {
            size_t si = (sc_len > 1u) ? std::min<size_t>(sub_r0 + r, sc_len - 1u) : 0u;
            float sc = mtl_elem_to_f32(rsc.data(), ts_.dtype, si);
            uint16_t bs = mtl_f32_to_bf16(sc), bb = mtl_f32_to_bf16(-128.0f * sc);
            for (uint32_t g = 0; g < gpr; ++g) { ds[(size_t)r * gpr + g] = bs; db[(size_t)r * gpr + g] = bb; }
        }
        tot += wb + sc_cnt * 4; attach_bias(); return true;
    }

    /* 4. Block / Per-Channel FP8 (F8_E4M3 + .weight_scale / .weight_scale_inv) */
    if (tw.dtype == "F8_E4M3" && (ts.count(pref + ".weight_scale_inv") || ts.count(pref + ".weight_scale"))) {
        std::string sn = ts.count(pref + ".weight_scale_inv") ? (pref + ".weight_scale_inv") : (pref + ".weight_scale");
        const auto& ts_ = ts.at(sn);
        uint32_t tot_N = (uint32_t)tw.shape[0];
        uint32_t s_rows = (ts_.shape.size() >= 1) ? (uint32_t)ts_.shape[0] : 1u;
        uint32_t s_cols = (ts_.shape.size() >= 2) ? (uint32_t)ts_.shape[1] : 1u;
        uint32_t blk_n = (s_rows >= tot_N) ? 1u : ((tot_N + s_rows - 1u) / s_rows);
        uint32_t blk_k = (s_cols == 1u) ? K : ((K + s_cols - 1u) / s_cols);
        if (blk_n > 1u && blk_n < 128u && (tot_N % 128u) == 0u) blk_n = 128u;
        if (blk_k > 1u && blk_k < 128u && (K % 128u) == 0u) blk_k = 128u;

        size_t wb = (size_t)N * K;
        out.w = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * K, [out.w contents], wb)) return false;

        std::vector<uint8_t> rs(ts_.len);
        if (!g_mtl_fds.read_at(ts_.file, ts_.off, rs.data(), ts_.len)) return false;
        uint32_t sr0 = sub_r0 / blk_n, sn_loc = (N + blk_n - 1u) / blk_n, sk_loc = (K + blk_k - 1u) / blk_k;
        out.s = [dev newBufferWithLength:(size_t)sn_loc * sk_loc * 4 options:MTLResourceStorageModeShared];
        float* ds = (float*)[out.s contents];
        for (uint32_t r = 0; r < sn_loc; ++r) for (uint32_t c = 0; c < sk_loc; ++c) {
            uint32_t sri = std::min(sr0 + r, s_rows - 1u), sci = std::min(c, s_cols - 1u);
            ds[(size_t)r * sk_loc + c] = mtl_elem_to_f32(rs.data(), ts_.dtype, (size_t)sri * s_cols + sci);
        }
        out.kind = 11; out.bits = blk_n; out.gs = blk_k;
        tot += wb + (size_t)sn_loc * sk_loc * 4;
        attach_bias();
        return true;
    }

    if (tw.dtype == "GGUF_Q4_0") out.kind = 5;
    else if (tw.dtype == "GGUF_Q5_0") out.kind = 6;
    else if (tw.dtype == "GGUF_Q8_0") out.kind = 7;
    else if (tw.dtype == "GGUF_Q4_K") out.kind = 8;
    else if (tw.dtype == "GGUF_Q5_K") out.kind = 9;
    else if (tw.dtype == "GGUF_Q6_K") out.kind = 10;
    else if (tw.dtype == "GGUF_IQ4_NL") out.kind = 12;
    else if (tw.dtype == "GGUF_Q4_1") out.kind = 13;
    else if (tw.dtype == "GGUF_Q5_1") out.kind = 14;
    else if (tw.dtype == "GGUF_Q2_K") out.kind = 15;
    else if (tw.dtype == "GGUF_Q3_K") out.kind = 16;
    else if (tw.dtype.rfind("GGUF_EXT:", 0) == 0) {
        uint32_t gt = (uint32_t)atoi(tw.dtype.c_str() + 9);
        uint32_t qk32 = 0, b32 = 0;
        if (!be_gguf_ext_geom(gt, &qk32, &b32)) return false;
        out.kind = 19; out.bits = gt; out.gs = qk32; out.wpr = b32;
    }
    else out.kind = (tw.dtype == "F32") ? 1 : ((tw.dtype == "BF16") ? 2 : 3);

    if (sub_r0 == 0 && (tw.shape.empty() || tw.shape[0] == N)) {
        out.w = load_mtl_buf_nocache(dev, tw, tot);
    } else {
        size_t row_b = tw.len / tw.shape[0];
        size_t slice_b = (size_t)N * row_b;
        out.w = [dev newBufferWithLength:slice_b options:MTLResourceStorageModeShared];
        if (!g_mtl_fds.read_at(tw.file, tw.off + (uint64_t)sub_r0 * row_b, [out.w contents], slice_b)) return false;
        tot += slice_b;
    }
    attach_bias();
    return out.w != nil;
}

static bool mtl_gguf_skip_val(FILE* f, uint32_t vt, std::string* s_out, uint64_t* u_out, double* f_out) {
    auto rd = [&](void* p, size_t n) { return fread(p, 1, n, f) == n; };
    switch (vt) {
        case 0: { uint8_t x; if (!rd(&x, 1)) return false; if (u_out) *u_out = x; return true; }
        case 1: { int8_t x; if (!rd(&x, 1)) return false; if (u_out) *u_out = (uint64_t)x; return true; }
        case 2: { uint16_t x; if (!rd(&x, 2)) return false; if (u_out) *u_out = x; return true; }
        case 3: { int16_t x; if (!rd(&x, 2)) return false; if (u_out) *u_out = (uint64_t)x; return true; }
        case 4: { uint32_t x; if (!rd(&x, 4)) return false; if (u_out) *u_out = x; return true; }
        case 5: { int32_t x; if (!rd(&x, 4)) return false; if (u_out) *u_out = (uint64_t)x; return true; }
        case 6: { float x; if (!rd(&x, 4)) return false; if (f_out) *f_out = x; return true; }
        case 7: { uint8_t x; if (!rd(&x, 1)) return false; if (u_out) *u_out = x; return true; }
        case 8: {
            uint64_t sl = 0; if (!rd(&sl, 8)) return false;
            if (s_out) { s_out->resize(sl); return sl == 0 || rd(s_out->data(), sl); }
            return fseek(f, (long)sl, SEEK_CUR) == 0;
        }
        case 9: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
            for (uint64_t i = 0; i < cnt; ++i) if (!mtl_gguf_skip_val(f, et, nullptr, nullptr, nullptr)) return false;
            return true;
        }
        case 10: { uint64_t x; if (!rd(&x, 8)) return false; if (u_out) *u_out = x; return true; }
        case 11: { int64_t x; if (!rd(&x, 8)) return false; if (u_out) *u_out = (uint64_t)x; return true; }
        case 12: { double x; if (!rd(&x, 8)) return false; if (f_out) *f_out = x; return true; }
        default: return false;
    }
}

struct MetalHcBlock {
    bool active = false;
    id<MTLBuffer> norm = nil;
    MetalMatrix down, up, inject;
};

struct MetalPleShard {
    TensorInfo w, s, b;
    uint32_t rows = 0;
    id<MTLBuffer> res_w = nil, res_s = nil, res_b = nil;
};

struct MetalPleBlock {
    bool active = false;
    bool vram_all_ready = false;
    uint32_t ngram_size = 3, heads_per_ngram = 8, ple_dim = 2048, conv_k = 4;
    int32_t eos_id = 248044, hist_prev2 = 248044, hist_prev1 = 248044;
    std::vector<int64_t> mults, offsets, sizes;
    std::vector<MetalPleShard> shards;
    MetalMatrix key_proj, val_proj;
    id<MTLBuffer> norm_key = nil, norm_query = nil, norm_conv = nil, conv_w = nil, conv_st = nil, b_emb = nil;
    id<MTLBuffer> b_sidx = nil, b_grow = nil, b_shard_table = nil;
    id<MTLBuffer> b_mults = nil, b_sizes = nil, b_offsets = nil, b_shard_rows = nil;
    std::vector<__unsafe_unretained id<MTLResource>> res_list;
};

struct MetalLayer {
    uint32_t kind = 0; /* 0=ATTN, 1=GDN, 2=SHORTCONV, 3=MLA */
    bool fused_q_gate = false;
    bool qk_norm_full = false;
    bool is_moe = false;
    bool moe_use_sigmoid = false;
    bool has_shared_expert = false;
    bool has_shared_expert_gate = false;
    MetalHcBlock hc_attn, hc_mlp;
    MetalPleBlock ple;
    id<MTLBuffer> in_norm = nil, post_norm = nil, pre_ff = nil, post_ff = nil, q_norm = nil, k_norm = nil;
    id<MTLBuffer> q_a_norm = nil, kv_a_norm = nil;
    id<MTLBuffer> rope_inv = nil;
    MetalMatrix q, k, v, o, gate, up, down, moe_router;
    MetalMatrix q_a, q_b, kv_a, kv_b, shared_gate, shared_up, shared_down, shared_expert_gate;
    id<MTLBuffer> expert_bias = nil;
    /* Contiguous 3D Sparse MoE expert buffers (Affine, BF16, JANGT, JANGH!) */
    uint32_t moe_kind = 0, moe_dn_kind = 0, moe_inter = 0;
    uint32_t moe_bits = 0, moe_gs = 0, moe_gu_wpr = 0;
    uint32_t moe_dn_bits = 0, moe_dn_gs = 0, moe_dn_wpr = 0;
    uint32_t moe_jt_ocol_n = 0;
    bool moe_jt_no_ocol = false, moe_jt_same_su = false;
    BeJangtParams moe_jt_p{};
    id<MTLBuffer> moe_gq = nil, moe_gs_b = nil, moe_gb = nil, moe_gb_eff = nil, moe_g_su = nil, moe_g_ocol = nil;
    id<MTLBuffer> moe_uq = nil, moe_us_b = nil, moe_ub = nil, moe_ub_eff = nil, moe_u_su = nil, moe_u_ocol = nil;
    id<MTLBuffer> moe_dq = nil, moe_ds_b = nil, moe_db = nil, moe_db_eff = nil;

    MetalMatrix sc_in, sc_out, gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_out;
    id<MTLBuffer> sc_w = nil, sc_st = nil;
    id<MTLBuffer> gdn_cw = nil, gdn_alog = nil, gdn_dtb = nil, gdn_nw = nil, gdn_cst = nil, gdn_sst = nil;
    id<MTLBuffer> gdn_r_qkv = nil, gdn_r_a = nil, gdn_r_b = nil, ple_r_ub = nil;
    uint32_t sc_k = 3, gdn_hk = 0, gdn_hv = 0, gdn_dk = 0, gdn_dv = 0, gdn_ck = 4;
    id<MTLBuffer> k_cache = nil, v_cache = nil, k_scale = nil, v_scale = nil;
    float rope_theta = 10000.0f, rope_scale = 1.0f, rope_mscale = 1.0f;
    uint32_t window = 0;
};

#include "metal_dflash2.h"
#include "metal_mtp.h"

int main(int argc, char** argv) {
    @autoreleasepool {
        struct BeLatencyGuard {
            id<NSObject> tok = nil;
            BeLatencyGuard() {
                tok = [[NSProcessInfo processInfo]
                    beginActivityWithOptions:(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)
                                      reason:@"BloodEngine Metal Inference"];
            }
            ~BeLatencyGuard() {
                if (tok) [[NSProcessInfo processInfo] endActivity:tok];
            }
        } latency_guard;
        (void)latency_guard;
        std::string model_dir, ids_str = "166100,954,7963,323,11698,373", ssd_cache_dir, engram_bench_path;
        std::string kv_mode = "auto", weights_mode = "auto", vision_mode = "auto";
        std::string expert_offload = getenv("BE_EXPERT_OFFLOAD") ? getenv("BE_EXPERT_OFFLOAD") : "auto";
        std::string expert_ssd_dir = getenv("BE_EXPERT_SSD_DIR") ? getenv("BE_EXPERT_SSD_DIR") : "";
        std::string prefix_cache_mode = "auto", prefix_file;
        std::string engram_mode = "auto", engram_dir, ple_mode = "auto";
        std::string spec_mode = "off", draft_dir, peer_host, fabric_mode = "auto";
        double expert_ram_gb = getenv("BE_EXPERT_RAM_GB") ? atof(getenv("BE_EXPERT_RAM_GB")) : 0.0;
        double engram_ram_gb = getenv("BE_ENGRAM_RAM_GB") ? atof(getenv("BE_ENGRAM_RAM_GB")) : 0.0;
        bool expert_lookahead = (getenv("BE_EXPERT_LOOKAHEAD") == nullptr || strcmp(getenv("BE_EXPERT_LOOKAHEAD"), "off") != 0);
        bool direct_io = true, spec_parity = false, replay_on = false;
        uint32_t gen_n = 16, max_seq = 1024, ssd_cache_mb = 512, prompt_len_arg = 0, prefill_chunk_arg = 0;
        uint32_t draft_k_arg = 0, max_batch = 1, tp_world = 1, dcp_world = 1, local_rank = 0, port_arg = 29520;
        bool bench_dual_path = false, selftest_codecs = false, engram_vram = false, spec_on = false, no_chunked_gdn = false, profile_ms = false;
        auto parse_bool_str = [](const char* s, bool def_v) -> bool {
            if (!s || !*s) return def_v;
            if (strcmp(s, "0") == 0 || strcmp(s, "off") == 0 || strcmp(s, "false") == 0 || strcmp(s, "no") == 0) return false;
            if (strcmp(s, "1") == 0 || strcmp(s, "on") == 0 || strcmp(s, "true") == 0 || strcmp(s, "yes") == 0) return true;
            return def_v;
        };
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nxt = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
            auto has_val = [&]() -> bool { return (i + 1 < argc) && argv[i + 1][0] != '-'; };
            if (a == "--help" || a == "-h") {
                printf("BloodEngine Metal Native CLI (Standardized Cross-Backend Flags — docs/CLI-FLAGS.md)\n"
                       "  --model <path>                 Model directory or .gguf file\n"
                       "  --ids <csv> | --prompt-len <N> Prompt token IDs or synthetic prefill length\n"
                       "  --gen <N>                      Tokens to generate (default 16)\n"
                       "  --max-context <N> (--max-seq)  Maximum KV context window (default 1024)\n"
                       "  --kv-cache <mode> (--kv)       auto|int8|fp8|bf16|tq4|fp4 (Metal auto=int8 Q8_0)\n"
                       "  --weights <mode> (--bf12)      auto|native|bf12|mxfp8|nvfp4\n"
                       "  --vision <auto|on|off>         Multimodal vision tower control\n"
                       "  --prefill-chunk <auto|N>       SLC-tiled prefill chunk size (64..2048)\n"
                       "  --expert-offload <mode>        auto|off|ram|ssd (advisory, BE_EXPERT_OFFLOAD)\n"
                       "  --expert-ram-gb <G>            Host RAM budget for expert cache (BE_EXPERT_RAM_GB)\n"
                       "  --expert-ssd-dir <dir>         Direct-I/O NVMe dir for cold experts\n"
                       "  --expert-lookahead <on|off>    Enable LookaheadRouter layer-ahead prefetch\n"
                       "  --prefix-cache <mode>          auto|ram|ssd|off\n"
                       "  --prefix-cache-dir <dir>       (--ssd-cache-dir) O(1) oldest-evict SSD cache dir\n"
                       "  --prefix-cache-gb <G>          (--ssd-cache-mb) SSD prefix cache disk quota\n"
                       "  --prefix-file <path>           (--ssd-prefix) Single-session checkpoint file\n"
                       "  --engram <mode>                auto|vram|ram|ssd|off (--engram-vram)\n"
                       "  --engram-dir <dir>             SSD Engram shard directory\n"
                       "  --engram-ram-gb <G>            Engram LRU RAM budget (BE_ENGRAM_RAM_GB)\n"
                       "  --ple <auto|vram|ssd>          Per-Layer Embeddings placement (--ple-vram)\n"
                       "  --spec <mode>                  auto|off|on|dflash2|dfly2|dspark|mtp|ngram|sam\n"
                       "  --draft-dir <dir>              Explicit drafter directory\n"
                       "  --draft-k <N>                  0=Rule-0 adaptive, or 1..32\n"
                       "  --spec-parity                  Verify strict 0-ULP AR == SpecDec parity\n"
                       "  --max-batch <N>                (--batch, --max-conc) Max concurrent sequences\n"
                       "  --direct-io <on|off> (--dio)   F_NOCACHE direct I/O weight & cache loading\n"
                       "  --profile-ms | --replay        Per-component GPU ms breakdown / replay parity check\n");
                return 0;
            }
            else if (a == "--model") model_dir = nxt();
            else if (a == "--ids") ids_str = nxt();
            else if (a == "--prompt-len") prompt_len_arg = (uint32_t)atoi(nxt());
            else if (a == "--gen") gen_n = (uint32_t)atoi(nxt());
            else if (a == "--max-context" || a == "--max-seq") {
                const char* v = nxt();
                if (strcmp(v, "auto") != 0) max_seq = (uint32_t)atoi(v);
            }
            else if (a == "--kv-cache" || a == "--kv") kv_mode = nxt();
            else if (a == "--weights") weights_mode = nxt();
            else if (a == "--bf12") weights_mode = "bf12";
            else if (a == "--vision") vision_mode = has_val() ? nxt() : "on";
            else if (a == "--prefill-chunk") {
                const char* v = nxt();
                if (strcmp(v, "auto") != 0) prefill_chunk_arg = (uint32_t)atoi(v);
            }
            else if (a == "--expert-offload") expert_offload = nxt();
            else if (a == "--expert-ram-gb") expert_ram_gb = atof(nxt());
            else if (a == "--expert-ssd-dir") expert_ssd_dir = nxt();
            else if (a == "--expert-lookahead") expert_lookahead = parse_bool_str(nxt(), true);
            else if (a == "--prefix-cache") prefix_cache_mode = nxt();
            else if (a == "--prefix-cache-dir" || a == "--ssd-cache-dir") ssd_cache_dir = nxt();
            else if (a == "--prefix-cache-gb") {
                const char* v = nxt();
                if (strcmp(v, "auto") != 0) ssd_cache_mb = (uint32_t)std::max(1.0, atof(v) * 1024.0);
            }
            else if (a == "--ssd-cache-mb") ssd_cache_mb = (uint32_t)atoi(nxt());
            else if (a == "--prefix-file" || a == "--ssd-prefix") prefix_file = nxt();
            else if (a == "--engram") {
                engram_mode = nxt();
                if (engram_mode == "vram") { engram_vram = true; ple_mode = "vram"; }
                else if (engram_mode == "ssd" || engram_mode == "off") { engram_vram = false; }
            }
            else if (a == "--engram-dir") engram_dir = nxt();
            else if (a == "--engram-ram-gb") engram_ram_gb = atof(nxt());
            else if (a == "--ple") {
                ple_mode = nxt();
                if (ple_mode == "vram") engram_vram = true;
                else if (ple_mode == "ssd") engram_vram = false;
            }
            else if (a == "--engram-vram" || a == "--ple-vram") { engram_vram = true; ple_mode = "vram"; engram_mode = "vram"; }
            else if (a == "--spec") {
                spec_mode = nxt();
                spec_on = (spec_mode != "0" && spec_mode != "off" && spec_mode != "false" && spec_mode != "none");
            }
            else if (a == "--draft-dir") draft_dir = nxt();
            else if (a == "--draft-k") draft_k_arg = (uint32_t)atoi(nxt());
            else if (a == "--spec-parity") spec_parity = true;
            else if (a == "--max-batch" || a == "--batch" || a == "--max-conc") max_batch = (uint32_t)std::max(1, atoi(nxt()));
            else if (a == "--tp") tp_world = (uint32_t)std::max(1, atoi(nxt()));
            else if (a == "--dcp") dcp_world = (uint32_t)std::max(1, atoi(nxt()));
            else if (a == "--rank") local_rank = (uint32_t)atoi(nxt());
            else if (a == "--peer") peer_host = nxt();
            else if (a == "--port") port_arg = (uint32_t)atoi(nxt());
            else if (a == "--fabric") fabric_mode = nxt();
            else if (a == "--direct-io" || a == "--dio") direct_io = parse_bool_str(nxt(), true);
            else if (a == "--cuda-graph" || a == "--graph") { (void)nxt(); }
            else if (a == "--fast-pages") { (void)nxt(); }
            else if (a == "--bench-m3-vs-m5") bench_dual_path = true;
            else if (a == "--selftest-codecs") selftest_codecs = true;
            else if (a == "--engram-bench") engram_bench_path = nxt();
            else if (a == "--no-chunked-gdn") no_chunked_gdn = true;
            else if (a == "--profile-ms") profile_ms = true;
            else if (a == "--replay") replay_on = true;
        }
        g_mtl_fds.use_nocache = direct_io;
        if (prefix_cache_mode == "off") ssd_cache_dir.clear();
        (void)kv_mode; (void)weights_mode; (void)vision_mode; (void)expert_offload; (void)expert_ssd_dir;
        (void)expert_ram_gb; (void)engram_ram_gb; (void)expert_lookahead; (void)prefix_file; (void)engram_dir;
        (void)draft_dir; (void)draft_k_arg; (void)spec_parity; (void)max_batch; (void)tp_world; (void)dcp_world;
        (void)local_rank; (void)peer_host; (void)port_arg; (void)fabric_mode;
        if (spec_mode == "auto" || spec_mode == "dflash2" || spec_mode == "on" || spec_mode == "1") spec_on = true;
        if (prompt_len_arg > 0u && max_seq < prompt_len_arg + gen_n + 32u) max_seq = prompt_len_arg + gen_n + 32u;
        if (prompt_len_arg == 0u && !ids_str.empty()) {
            uint32_t csv_n = 1u;
            for (char c : ids_str) if (c == ',') ++csv_n;
            if (max_seq < csv_n + gen_n + 32u) max_seq = csv_n + gen_n + 32u;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalEngineMSL] options:[[MTLCompileOptions alloc] init] error:&err];
        if (!lib) { fprintf(stderr, "MSL compile error: %s\n", [[err localizedDescription] UTF8String]); return 1; }

        auto mk = [&](const char* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };
        BeMetalNaxEngine nax_eng;
        if (!nax_eng.init(dev)) { fprintf(stderr, "Failed to init BeMetalNaxEngine\n"); return 1; }

        if (bench_dual_path) {
            /* Verify BOTH M1-M4 Metal 3 simdgroup_half8x8 -> float8x8 AND M5 INT8 x INT8 -> INT32 prefill vs CPU FP64! */
            id<MTLComputePipelineState> p_m3 = mk("be_m3_half8x8_gemm");
            id<MTLComputePipelineState> p_i8 = mk("be_m5_i8_quant_gemm");
            const uint32_t M = 64, N = 64, K = 128;
            id<MTLBuffer> bA = [dev newBufferWithLength:M * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [dev newBufferWithLength:N * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bC = [dev newBufferWithLength:M * N * 4 options:MTLResourceStorageModeShared];
            __fp16* pA = (__fp16*)[bA contents]; __fp16* pB = (__fp16*)[bB contents];
            for (uint32_t i = 0; i < M * K; ++i) pA[i] = (__fp16)(sinf((float)i * 0.13f) * 0.5f);
            for (uint32_t i = 0; i < N * K; ++i) pB[i] = (__fp16)(cosf((float)i * 0.09f) * 0.5f);
            struct { uint32_t M, N, K; } mp = { M, N, K };
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_m3];
            [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1]; [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N / 16, M / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double m3_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            float* outC = (float*)[bC contents];
            double max_m3 = 0.0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (uint32_t k = 0; k < K; ++k) ref += (double)pA[m * K + k] * (double)pB[n * K + k];
                double e = fabs((double)outC[m * N + n] - ref); if (e > max_m3) max_m3 = e;
            }

            id<MTLBuffer> iA = [dev newBufferWithLength:M * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> iB = [dev newBufferWithLength:N * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> sA = [dev newBufferWithLength:M * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> sB = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
            int8_t* qa = (int8_t*)[iA contents]; int8_t* qb = (int8_t*)[iB contents];
            float* psa = (float*)[sA contents]; float* psb = (float*)[sB contents];
            for (uint32_t i = 0; i < M * K; ++i) qa[i] = (int8_t)(((int)(i * 7 + 3) % 21) - 10);
            for (uint32_t i = 0; i < N * K; ++i) qb[i] = (int8_t)(((int)(i * 11 + 5) % 21) - 10);
            for (uint32_t i = 0; i < M; ++i) psa[i] = 0.02f + 0.001f * i;
            for (uint32_t i = 0; i < N; ++i) psb[i] = 0.03f + 0.001f * i;
            auto t1 = std::chrono::steady_clock::now();
            cb = [queue commandBuffer]; enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_i8];
            [enc setBuffer:iA offset:0 atIndex:0]; [enc setBuffer:sA offset:0 atIndex:1];
            [enc setBuffer:iB offset:0 atIndex:2]; [enc setBuffer:sB offset:0 atIndex:3];
            [enc setBuffer:bC offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double i8_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count();
            double max_i8 = 0.0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                int64_t acc = 0;
                for (uint32_t k = 0; k < K; ++k) acc += (int64_t)qa[m * K + k] * (int64_t)qb[n * K + k];
                double ref = (double)acc * (double)psa[m] * (double)psb[n];
                double e = fabs((double)outC[m * N + n] - ref); if (e > max_i8) max_i8 = e;
            }
            printf("METAL_DUAL_PATH device=%s m3_half8x8_err=%.3e (%.1fus) m5_int8_quant_err=%.3e (%.1fus)\n",
                   [[dev name] UTF8String], max_m3, m3_us, max_i8, i8_us);

            /* Hardware Apple M5 Metal 4.0 NAX Cooperative execution_simdgroups<8> (ZERO TG staging, ZERO K-loop barriers!)
             * Benchmarks BOTH INT8 x INT8 -> INT32 (2x peak TOPS!) AND BF16 -> F32 NAX side-by-side on M5 (excluding g17p). */
            const char *arch_name = [[dev.architecture name] UTF8String];
            bool is_m5_nax = (arch_name && strstr(arch_name, "g17") != nullptr && strstr(arch_name, "g17p") == nullptr);
            if (is_m5_nax) {
                MTLCompileOptions *opt4 = [MTLCompileOptions new];
                opt4.languageVersion = (MTLLanguageVersion)0x40000;
                NSString *naxSrc = @R"(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct NaxP { uint M; uint N; uint K; };

kernel void be_m5_nax_i8_coop(
    device int8_t *A [[buffer(0)]],
    device int8_t *B [[buffer(1)]],
    device int32_t *C [[buffer(2)]],
    constant NaxP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 64u, y_row = tgid.y * 128u;
    if (y_row >= p.M || y_col >= p.N) return;
    uint rows = min(128u, p.M - y_row);
    uint cols = min(64u, p.N - y_col);
    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_i8_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct_c = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0;
    op.run(tA, tB, ct_c);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) C[ulong(y_row + lr) * p.N + (y_col + lc)] = ct_c[i];
        }
    }
}

kernel void be_m5_nax_bf16_coop(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant NaxP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 64u, y_row = tgid.y * 128u;
    if (y_row >= p.M || y_col >= p.N) return;
    uint rows = min(128u, p.M - y_row);
    uint cols = min(64u, p.N - y_col);
    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    dev_bf_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_bf_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct_c = op.get_destination_cooperative_tensor<dev_bf_t, dev_bf_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    op.run(tA, tB, ct_c);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) C[ulong(y_row + lr) * p.N + (y_col + lc)] = ct_c[i];
        }
    }
}
)";
                NSError *e4 = nil;
                id<MTLLibrary> lib4 = [dev newLibraryWithSource:naxSrc options:opt4 error:&e4];
                if (!lib4) fprintf(stderr, "Metal 4 NAX compile err: %s\n", [[e4 localizedDescription] UTF8String]);
                if (lib4) {
                    id<MTLComputePipelineState> p_nax_i8 = [dev newComputePipelineStateWithFunction:[lib4 newFunctionWithName:@"be_m5_nax_i8_coop"] error:&e4];
                    id<MTLComputePipelineState> p_nax_bf = [dev newComputePipelineStateWithFunction:[lib4 newFunctionWithName:@"be_m5_nax_bf16_coop"] error:&e4];
                    if (p_nax_i8) {
                        uint32_t NM = 128, NN = 128, NK = 256;
                        id<MTLBuffer> nA = [dev newBufferWithLength:NM*NK options:MTLResourceStorageModeShared];
                        id<MTLBuffer> nB = [dev newBufferWithLength:NN*NK options:MTLResourceStorageModeShared];
                        id<MTLBuffer> nC = [dev newBufferWithLength:NM*NN*4 options:MTLResourceStorageModeShared];
                        int8_t *pna = (int8_t*)[nA contents], *pnb = (int8_t*)[nB contents];
                        for (uint32_t i = 0; i < NM*NK; ++i) pna[i] = (int8_t)((int)(i * 37 % 251) - 125);
                        for (uint32_t i = 0; i < NN*NK; ++i) pnb[i] = (int8_t)((int)(i * 53 % 239) - 119);
                        struct { uint32_t M, N, K; } np = { NM, NN, NK };
                        cb = [queue commandBuffer]; enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_nax_i8];
                        [enc setBuffer:nA offset:0 atIndex:0]; [enc setBuffer:nB offset:0 atIndex:1];
                        [enc setBuffer:nC offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NN+63)/64, (NM+127)/128, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const int32_t *pnc = (const int32_t*)[nC contents];
                        int64_t nax_err = 0;
                        for (uint32_t m = 0; m < NM; ++m) for (uint32_t n = 0; n < NN; ++n) {
                            int32_t ref = 0; for (uint32_t k = 0; k < NK; ++k) ref += (int32_t)pna[m*NK+k] * (int32_t)pnb[n*NK+k];
                            int64_t d = llabs((int64_t)pnc[m*NN+n] - (int64_t)ref); if (d > nax_err) nax_err = d;
                        }
                        uint32_t BM = 2048, BN = 2048, BK = 2048;
                        id<MTLBuffer> gA = [dev newBufferWithLength:(size_t)BM*BK options:MTLResourceStorageModeShared];
                        id<MTLBuffer> gB = [dev newBufferWithLength:(size_t)BN*BK options:MTLResourceStorageModeShared];
                        id<MTLBuffer> gC = [dev newBufferWithLength:(size_t)BM*BN*4 options:MTLResourceStorageModeShared];
                        struct { uint32_t M, N, K; } gp2 = { BM, BN, BK };
                        auto run_i8 = [&](int reps) {
                            id<MTLCommandBuffer> c2 = [queue commandBuffer]; id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
                            [e2 setComputePipelineState:p_nax_i8];
                            [e2 setBuffer:gA offset:0 atIndex:0]; [e2 setBuffer:gB offset:0 atIndex:1];
                            [e2 setBuffer:gC offset:0 atIndex:2]; [e2 setBytes:&gp2 length:sizeof(gp2) atIndex:3];
                            for (int r = 0; r < reps; ++r) {
                                [e2 dispatchThreadgroups:MTLSizeMake(BN/64, BM/128, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                            [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                        };
                        run_i8(2);
                        auto tn0 = std::chrono::steady_clock::now();
                        run_i8(20);
                        double nax_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count() / 20.0;
                        double i8_tops = (2.0 * BM * BN * BK) / (nax_ms * 1e9);

                        double bf_tflops = 0.0, bf_ms = 0.0;
                        if (p_nax_bf) {
                            id<MTLBuffer> fA = [dev newBufferWithLength:(size_t)BM*BK*2 options:MTLResourceStorageModeShared];
                            id<MTLBuffer> fB = [dev newBufferWithLength:(size_t)BN*BK*2 options:MTLResourceStorageModeShared];
                            auto run_bf = [&](int reps) {
                                id<MTLCommandBuffer> c2 = [queue commandBuffer]; id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
                                [e2 setComputePipelineState:p_nax_bf];
                                [e2 setBuffer:fA offset:0 atIndex:0]; [e2 setBuffer:fB offset:0 atIndex:1];
                                [e2 setBuffer:gC offset:0 atIndex:2]; [e2 setBytes:&gp2 length:sizeof(gp2) atIndex:3];
                                for (int r = 0; r < reps; ++r) {
                                    [e2 dispatchThreadgroups:MTLSizeMake(BN/64, BM/128, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                }
                                [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                            };
                            run_bf(2);
                            auto tb0 = std::chrono::steady_clock::now();
                            run_bf(20);
                            bf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count() / 20.0;
                            bf_tflops = (2.0 * BM * BN * BK) / (bf_ms * 1e9);
                        }
                        printf("METAL4_M5_NAX_COOP arch=%s bit_exact_err=%lld int8_2048=%.3fms (%.2f INT8 TOPS!) bf16_2048=%.3fms (%.2f BF16 TFLOPS) ratio=%.2fx\n",
                               arch_name, (long long)nax_err, nax_ms, i8_tops, bf_ms, bf_tflops, (bf_tflops > 0.0 ? i8_tops / bf_tflops : 0.0));
                    }
                }
                /* M5 Metal 4.0 Staged Threadgroup INT8 x INT8 -> INT32 NAX Zero-DRAM-Roundtrip Roofline Benchmark! */
                if (nax_eng.has_m5_nax && nax_eng.p_nax_i8_128x64 && nax_eng.p_nax_i8_64x64) {
                    /* 1. Exact INT8xINT8->INT32 numerical parity on Affine 4-bit (M=130, N=192, K=256, gs=64) */
                    const uint32_t TM = 130, TN = 192, TK = 256, TGS = 64, TWPR = TK / 8;
                    id<MTLBuffer> tw = [dev newBufferWithLength:TN * TWPR * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    id<MTLBuffer> ts_b = [dev newBufferWithLength:TN * (TK / TGS) * 2 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    id<MTLBuffer> tb_b = [dev newBufferWithLength:TN * (TK / TGS) * 2 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    id<MTLBuffer> tx = [dev newBufferWithLength:TM * TK * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    id<MTLBuffer> txi8 = [dev newBufferWithLength:TM * TK options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    id<MTLBuffer> txsb = [dev newBufferWithLength:TM * (TK / 32) * 8 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    id<MTLBuffer> ty = [dev newBufferWithLength:TM * TN * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    id<MTLBuffer> tdum = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    uint32_t *pw = (uint32_t*)[tw contents];
                    uint16_t *ps = (uint16_t*)[ts_b contents], *pb = (uint16_t*)[tb_b contents];
                    float *px = (float*)[tx contents];
                    auto f2bf = [](float f) -> uint16_t { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); };
                    auto bf2f = [](uint16_t h) -> float { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; };
                    for (uint32_t i = 0; i < TN * TWPR; ++i) pw[i] = 0xA5C39671u ^ (i * 2654435761u);
                    for (uint32_t i = 0; i < TN * (TK / TGS); ++i) { ps[i] = f2bf(0.02f + 0.0005f * (i % 31)); pb[i] = f2bf(-0.15f + 0.002f * (i % 19)); }
                    for (uint32_t i = 0; i < TM * TK; ++i) px[i] = 0.5f * sinf((float)i * 0.037f);
                    {
                        id<MTLCommandBuffer> c2 = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
                        struct { uint32_t M, K, fw; } qp = { TM, TK, 0u };
                        [e2 setComputePipelineState:nax_eng.p_quant_rows_qi8];
                        [e2 setBuffer:tx offset:0 atIndex:0]; [e2 setBuffer:txi8 offset:0 atIndex:1];
                        [e2 setBuffer:txsb offset:0 atIndex:2]; [e2 setBytes:&qp length:sizeof(qp) atIndex:3];
                        [e2 dispatchThreadgroups:MTLSizeMake(((TK / 32) + 7) / 8, TM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        struct {
                            uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; uint32_t hb;
                            uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                        } np = { 4u, TM, TN, TK, 4u, TGS, TWPR, 6u, 1.0f, 0u, 0u, 0u, 0u, 0u, 0, 0, 0, 0 };
                        [e2 setComputePipelineState:nax_eng.p_nax_i8_128x64];
                        [e2 setBuffer:tw offset:0 atIndex:0]; [e2 setBuffer:ts_b offset:0 atIndex:1]; [e2 setBuffer:tb_b offset:0 atIndex:2];
                        [e2 setBuffer:txi8 offset:0 atIndex:3]; [e2 setBuffer:txsb offset:0 atIndex:4];
                        [e2 setBuffer:tdum offset:0 atIndex:5]; [e2 setBuffer:tdum offset:0 atIndex:6];
                        [e2 setBuffer:tdum offset:0 atIndex:7]; [e2 setBuffer:tdum offset:0 atIndex:8]; [e2 setBuffer:tdum offset:0 atIndex:9];
                        [e2 setBuffer:ty offset:0 atIndex:10]; [e2 setBytes:&np length:sizeof(np) atIndex:11];
                        [e2 dispatchThreadgroups:MTLSizeMake((TN + 63) / 64, (TM + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                    }
                    const int8_t *pxi8 = (const int8_t*)[txi8 contents];
                    const float *pxsb = (const float*)[txsb contents];
                    const float *py = (const float*)[ty contents];
                    double max_exact_i8_diff = 0.0, max_f32_rel = 0.0, norm_ref = 0.0, norm_err = 0.0;
                    for (uint32_t m = 0; m < TM; ++m) {
                        for (uint32_t n = 0; n < TN; ++n) {
                            double ref_i8 = 0.0, ref_f32 = 0.0;
                            for (uint32_t g32 = 0; g32 < TK / 32; ++g32) {
                                float sx = pxsb[(m * (TK / 32) + g32) * 2 + 0];
                                float sumx = pxsb[(m * (TK / 32) + g32) * 2 + 1];
                                uint32_t g64 = (g32 * 32) / TGS;
                                float sw = bf2f(ps[n * (TK / TGS) + g64]);
                                float bw = bf2f(pb[n * (TK / TGS) + g64]);
                                int32_t dot_i = 0;
                                for (uint32_t j = 0; j < 32; ++j) {
                                    uint32_t k = g32 * 32 + j;
                                    uint32_t q = (pw[n * TWPR + (k >> 3)] >> ((k & 7) * 4)) & 15u;
                                    dot_i += (int32_t)pxi8[m * TK + k] * ((int32_t)q - 8);
                                    ref_f32 += (double)px[m * TK + k] * ((double)q * (double)sw + (double)bw);
                                }
                                ref_i8 += (double)dot_i * ((double)sx * (double)sw) + (double)sumx * (double)(8.0f * sw + bw);
                            }
                            max_exact_i8_diff = std::max(max_exact_i8_diff, fabs((double)py[m * TN + n] - ref_i8));
                            norm_ref += ref_f32 * ref_f32;
                            norm_err += ((double)py[m * TN + n] - ref_f32) * ((double)py[m * TN + n] - ref_f32);
                        }
                    }
                    max_f32_rel = sqrt(norm_err / std::max(norm_ref, 1e-30));

                    /* 2. Roofline TOPS on (2048 x 2048 x 2048) AND Nanbeige-33B MLP (2048 x 22016 x 7168) Affine 4-bit! */
                    auto bench_shape = [&](uint32_t SM, uint32_t SN, uint32_t SK, bool use_128, int reps) -> double {
                        uint32_t swpr = SK / 8, sgpr = SK / 64;
                        id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)SN * swpr * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)SN * sgpr * 2 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)SN * sgpr * 2 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> bxi = [dev newBufferWithLength:(size_t)SM * SK options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> bxs = [dev newBufferWithLength:(size_t)SM * (SK / 32) * 8 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> by = [dev newBufferWithLength:(size_t)SM * SN * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        struct {
                            uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; uint32_t hb;
                            uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                        } np = { 4u, SM, SN, SK, 4u, 64u, swpr, 6u, 1.0f, 0u, 0u, 0u, 0u, 0u, 0, 0, 0, 0 };
                        auto launch = [&](int rcnt) -> double {
                            id<MTLCommandBuffer> c2 = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                            [e2 setComputePipelineState:(use_128 ? nax_eng.p_nax_i8_128x64 : nax_eng.p_nax_i8_64x64)];
                            [e2 setBuffer:bw offset:0 atIndex:0]; [e2 setBuffer:bs offset:0 atIndex:1]; [e2 setBuffer:bb offset:0 atIndex:2];
                            [e2 setBuffer:bxi offset:0 atIndex:3]; [e2 setBuffer:bxs offset:0 atIndex:4];
                            [e2 setBuffer:tdum offset:0 atIndex:5]; [e2 setBuffer:tdum offset:0 atIndex:6];
                            [e2 setBuffer:tdum offset:0 atIndex:7]; [e2 setBuffer:tdum offset:0 atIndex:8]; [e2 setBuffer:tdum offset:0 atIndex:9];
                            [e2 setBuffer:by offset:0 atIndex:10]; [e2 setBytes:&np length:sizeof(np) atIndex:11];
                            uint32_t bm_t = use_128 ? 128u : 64u;
                            for (int r = 0; r < rcnt; ++r) {
                                [e2 dispatchThreadgroups:MTLSizeMake((SN + 63) / 64, (SM + bm_t - 1) / bm_t, 1)
                                   threadsPerThreadgroup:MTLSizeMake(use_128 ? 256 : 128, 1, 1)];
                            }
                            [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                            double dt = ([c2 GPUEndTime] - [c2 GPUStartTime]) * 1000.0 / (double)rcnt;
                            return (2.0 * (double)SM * (double)SN * (double)SK) / (dt * 1e9);
                        };
                        (void)launch(2);
                        return launch(reps);
                    };
                    auto bench_aff_fast = [&](uint32_t SM, uint32_t SN, uint32_t SK, bool use_128, int reps) -> double {
                        uint32_t swpr = SK / 8, sgpr = SK / 64;
                        id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)SN * swpr * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)SN * sgpr * 2 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)SN * sgpr * 2 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> bxi = [dev newBufferWithLength:(size_t)SM * SK options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> bxs = [dev newBufferWithLength:(size_t)SM * (SK / 64) * 8 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> by = [dev newBufferWithLength:(size_t)SM * SN * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        struct {
                            uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; uint32_t hb;
                            uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                        } np = { 4u, SM, SN, SK, 4u, 64u, swpr, 6u, 1.0f, 0u, 0u, 0u, 0u, 0u, 0, 0, 0, 0 };
                        auto launch = [&](int rcnt) -> double {
                            id<MTLCommandBuffer> c2 = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                            [e2 setComputePipelineState:(use_128 ? nax_eng.p_nax_aff128[4] : nax_eng.p_nax_aff64[4])];
                            [e2 setBuffer:bw offset:0 atIndex:0]; [e2 setBuffer:bs offset:0 atIndex:1]; [e2 setBuffer:bb offset:0 atIndex:2];
                            [e2 setBuffer:bxi offset:0 atIndex:3]; [e2 setBuffer:bxs offset:0 atIndex:4];
                            [e2 setBuffer:tdum offset:0 atIndex:5]; [e2 setBuffer:by offset:0 atIndex:6];
                            [e2 setBytes:&np length:sizeof(np) atIndex:7];
                            uint32_t bm_t = use_128 ? 128u : 64u;
                            for (int r = 0; r < rcnt; ++r) {
                                [e2 dispatchThreadgroups:MTLSizeMake((SN + 63) / 64, (SM + bm_t - 1) / bm_t, 1)
                                   threadsPerThreadgroup:MTLSizeMake(use_128 ? 256 : 128, 1, 1)];
                            }
                            [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                            double dt = ([c2 GPUEndTime] - [c2 GPUStartTime]) * 1000.0 / (double)rcnt;
                            return (2.0 * (double)SM * (double)SN * (double)SK) / (dt * 1e9);
                        };
                        (void)launch(2);
                        return launch(reps);
                    };
                    /* Verify exact parity of fast g64 kernel too */
                    double fast_g64_err = 0.0;
                    {
                        id<MTLBuffer> txsb64 = [dev newBufferWithLength:TM * (TK / 64) * 8 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLBuffer> ty2 = [dev newBufferWithLength:TM * TN * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                        id<MTLCommandBuffer> c2 = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
                        struct { uint32_t M, K, fw; } qp = { TM, TK, 0u };
                        [e2 setComputePipelineState:nax_eng.p_quant_rows_qi8_g64];
                        [e2 setBuffer:tx offset:0 atIndex:0]; [e2 setBuffer:txi8 offset:0 atIndex:1];
                        [e2 setBuffer:txsb64 offset:0 atIndex:2]; [e2 setBytes:&qp length:sizeof(qp) atIndex:3];
                        [e2 dispatchThreadgroups:MTLSizeMake(((TK / 64) + 7) / 8, TM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        struct {
                            uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; uint32_t hb;
                            uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                        } np = { 4u, TM, TN, TK, 4u, TGS, TWPR, 6u, 1.0f, 0u, 0u, 0u, 0u, 0u, 0, 0, 0, 0 };
                        [e2 setComputePipelineState:nax_eng.p_nax_aff128[4]];
                        [e2 setBuffer:tw offset:0 atIndex:0]; [e2 setBuffer:ts_b offset:0 atIndex:1]; [e2 setBuffer:tb_b offset:0 atIndex:2];
                        [e2 setBuffer:txi8 offset:0 atIndex:3]; [e2 setBuffer:txsb64 offset:0 atIndex:4];
                        [e2 setBuffer:tdum offset:0 atIndex:5]; [e2 setBuffer:ty2 offset:0 atIndex:6];
                        [e2 setBytes:&np length:sizeof(np) atIndex:7];
                        [e2 dispatchThreadgroups:MTLSizeMake((TN + 63) / 64, (TM + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                        const int8_t *q2 = (const int8_t*)[txi8 contents];
                        const float *sb2 = (const float*)[txsb64 contents];
                        const float *y2 = (const float*)[ty2 contents];
                        uint32_t Kg_t = TK / 64;
                        for (uint32_t m = 0; m < TM; ++m) for (uint32_t n = 0; n < TN; ++n) {
                            double ref = 0.0;
                            const float *rf = sb2 + m * (2 * Kg_t);
                            const uint16_t *rbf = (const uint16_t *)(rf + Kg_t);
                            for (uint32_t g = 0; g < Kg_t; ++g) {
                                float sx = rf[g];
                                float smx = bf2f(rbf[g]) + bf2f(rbf[Kg_t + g]);
                                float sw = bf2f(ps[n * Kg_t + g]), bw = bf2f(pb[n * Kg_t + g]);
                                int32_t dot = 0;
                                for (uint32_t j = 0; j < 64; ++j) {
                                    uint32_t k = g * 64 + j;
                                    uint32_t q = (pw[n * TWPR + (k >> 3)] >> ((k & 7) * 4)) & 15u;
                                    dot += (int32_t)q2[m * TK + k] * ((int32_t)q - 8);
                                }
                                ref += (double)dot * ((double)sx * (double)sw) + (double)smx * (double)(8.0f * sw + bw);
                            }
                            fast_g64_err = std::max(fast_g64_err, fabs((double)y2[m * TN + n] - ref));
                        }
                    }
                    double fast_2k_128  = bench_aff_fast(2048, 2048, 2048, true, 16);
                    double fast_2k_64   = bench_aff_fast(2048, 2048, 2048, false, 16);
                    double fast_33b_128 = bench_aff_fast(2048, 22016, 7168, true, 6);
                    double fast_33b_64  = bench_aff_fast(2048, 22016, 7168, false, 6);
                    double tops_2k_128 = bench_shape(2048, 2048, 2048, true, 16);
                    double tops_33b_128 = bench_shape(2048, 22016, 7168, true, 6);
                    printf("METAL4_M5_QMM_INT8_STAGED exact_i8_err=%.3e fast_g64_err=%.3e rel_l2_vs_f32=%.4e FAST_2048_128x64=%.2f_TOPS FAST_2048_64x64=%.2f_TOPS FAST_33B_128x64=%.2f_TOPS FAST_33B_64x64=%.2f_TOPS (univ_2k=%.2f univ_33b=%.2f)\n",
                           max_exact_i8_diff, fast_g64_err, max_f32_rel, fast_2k_128, fast_2k_64, fast_33b_128, fast_33b_64, tops_2k_128, tops_33b_128);
                }
            }
            if (model_dir.empty()) return (max_m3 < 1e-3 && max_i8 < 1e-4) ? 0 : 1;
        }

        if (!engram_bench_path.empty()) {
            BeEngramStore s_ssd, s_vram;
            int r0 = s_ssd.init(engram_bench_path.c_str(), BE_ENGRAM_MODE_SSD);
            if (r0 != 0) { fprintf(stderr, "Engram SSD init failed rc=%d\n", r0); return 1; }
            std::vector<int32_t> qids(32);
            for (int i = 0; i < 32; ++i) qids[i] = 100 + (i % 7) * 13;
            std::vector<uint16_t> out_ssd(32 * BE_ENGRAM_TOK_DIM, 0);
            auto ts0 = std::chrono::steady_clock::now();
            s_ssd.gather_bf16(s_ssd.shards[0].layer_id, qids.data(), 32u, 1, 2, out_ssd.data());
            double pf_ssd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            auto td0 = std::chrono::steady_clock::now();
            s_ssd.gather_bf16(s_ssd.shards[0].layer_id, qids.data(), 1u, 1, 2, out_ssd.data());
            double dec_ssd_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - td0).count();
            printf("METAL_ENGRAM_SSD shards=%u disk=%.3fGiB res=0.000GiB pf32=%.3fms dec1=%.1fus reads=%llu dedup=%llu\n",
                   s_ssd.stats.num_shards, (double)s_ssd.stats.total_disk_bytes / (1024.0*1024.0*1024.0),
                   pf_ssd_ms, dec_ssd_us, (unsigned long long)s_ssd.stats.ssd_reads_issued, (unsigned long long)s_ssd.stats.dedup_page_hits);
            if (engram_vram) {
                int r1 = s_vram.init(engram_bench_path.c_str(), BE_ENGRAM_MODE_VRAM, 1u);
                if (r1 != 0) { fprintf(stderr, "Engram VRAM init failed rc=%d\n", r1); return 1; }
                s_ssd.gather_bf16(s_ssd.shards[0].layer_id, qids.data(), 32u, 1, 2, out_ssd.data());
                std::vector<uint16_t> out_vram(32 * BE_ENGRAM_TOK_DIM, 0);
                auto tv0 = std::chrono::steady_clock::now();
                s_vram.gather_bf16(s_vram.shards[0].layer_id, qids.data(), 32u, 1, 2, out_vram.data());
                double pf_vram_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv0).count();
                auto tv1 = std::chrono::steady_clock::now();
                s_vram.gather_bf16(s_vram.shards[0].layer_id, qids.data(), 1u, 1, 2, out_vram.data());
                double dec_vram_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv1).count();
                s_ssd.gather_bf16(s_ssd.shards[0].layer_id, qids.data(), 1u, 1, 2, out_ssd.data());
                size_t diffs = 0;
                for (size_t i = 0; i < BE_ENGRAM_TOK_DIM; ++i) if (out_ssd[i] != out_vram[i]) ++diffs;
                printf("METAL_ENGRAM_VRAM res=%.3fGiB preload=%.1fms pf32=%.1fus dec1=%.2fus bit_exact_diffs=%zu\n",
                       (double)s_vram.stats.resident_vram_bytes / (1024.0*1024.0*1024.0), s_vram.stats.preload_ms,
                       pf_vram_us, dec_vram_us, diffs);
                if (diffs != 0) return 1;
            }
            if (model_dir.empty()) return 0;
        }

        if (selftest_codecs) {
            /* Bit-Exact / FP64-Parity GPU Self-Test: JANGT (1.0..3.0b + FWHT128 + Outliers), JANGH (2..8b), MXFP8, KDA, Chunked GDN WY-32 */
            id<MTLComputePipelineState> st_jt_r = mk("be_m_jangt_rot128"), st_jt_g = mk("be_m_gemv_jangt");
            id<MTLComputePipelineState> st_jh_f = mk("be_m_fwht32_rows"), st_jh_g = mk("be_m_gemv_jangh");
            id<MTLComputePipelineState> st_mx = mk("be_m_gemv_mxfp8");
            id<MTLComputePipelineState> st_gdn_seq = mk("be_m_gdn_step"), st_gdn_wy = mk("be_m_gdn_chunked_wy32");
            id<MTLComputePipelineState> st_kda = mk("be_m_kda_step");

            /* 1. JANGT 1.5b (b2=3, K=128, W=6, O=2) GPU vs FP64 CPU reference */
            const uint32_t K_jt = 128, N_jt = 16, W_jt = 6, O_jt = 2;
            BeJangtParams jp{}; be_jangt_resolve_rate(K_jt, W_jt, &jp);
            id<MTLBuffer> b_jpk = [dev newBufferWithLength:N_jt * W_jt * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jsc = [dev newBufferWithLength:N_jt * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jsu = [dev newBufferWithLength:K_jt * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_joc = [dev newBufferWithLength:O_jt * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jwo = [dev newBufferWithLength:N_jt * O_jt * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jx  = [dev newBufferWithLength:K_jt * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jxr = [dev newBufferWithLength:K_jt * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jy  = [dev newBufferWithLength:N_jt * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dm  = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            uint32_t* p_jpk = (uint32_t*)[b_jpk contents]; float* p_jsc = (float*)[b_jsc contents];
            float* p_jsu = (float*)[b_jsu contents]; int32_t* p_joc = (int32_t*)[b_joc contents];
            uint16_t* p_jwo = (uint16_t*)[b_jwo contents]; float* p_jx = (float*)[b_jx contents];
            for (uint32_t i = 0; i < N_jt * W_jt; ++i) p_jpk[i] = 0x9E3779B9u * (i + 1u) ^ (i * 7919u);
            for (uint32_t r = 0; r < N_jt; ++r) p_jsc[r] = 0.05f + 0.01f * (float)r;
            for (uint32_t k = 0; k < K_jt; ++k) { p_jsu[k] = (k & 1u) ? -1.0f : 1.0f; p_jx[k] = sinf((float)k * 0.17f); }
            p_joc[0] = 13; p_joc[1] = 97;
            for (uint32_t i = 0; i < N_jt * O_jt; ++i) { __fp16 h = (__fp16)(0.25f * cosf((float)i)); memcpy(&p_jwo[i], &h, 2); }
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t M, K, O, hc, ho; } rp = { 1u, K_jt, O_jt, 0u, 1u };
                [enc setComputePipelineState:st_jt_r];
                [enc setBuffer:b_jx offset:0 atIndex:0]; [enc setBuffer:b_jsu offset:0 atIndex:1];
                [enc setBuffer:b_dm offset:0 atIndex:2]; [enc setBuffer:b_joc offset:0 atIndex:3];
                [enc setBuffer:b_jxr offset:0 atIndex:4]; [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                struct { uint32_t M, N, K, W, O, b2, mul, ho; float mu0, mu1, isd0, isd1; } gp = {
                    1u, N_jt, K_jt, W_jt, O_jt, jp.b2, jp.mul, 1u, jp.mu0, jp.mu1, jp.inv_sd0, jp.inv_sd1
                };
                [enc setComputePipelineState:st_jt_g];
                [enc setBuffer:b_jpk offset:0 atIndex:0]; [enc setBuffer:b_jsc offset:0 atIndex:1];
                [enc setBuffer:b_joc offset:0 atIndex:2]; [enc setBuffer:b_jwo offset:0 atIndex:3];
                [enc setBuffer:b_jx offset:0 atIndex:4];  [enc setBuffer:b_jxr offset:0 atIndex:5];
                [enc setBuffer:b_jy offset:0 atIndex:6];  [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            /* CPU FP64 JANGT reference */
            double xr_cpu[128];
            for (uint32_t k = 0; k < K_jt; ++k) xr_cpu[k] = (k == 13u || k == 97u) ? 0.0 : ((double)p_jx[k] * (double)p_jsu[k]);
            for (uint32_t st = 1; st < 128; st <<= 1) {
                for (uint32_t i = 0; i < 128; i += (st << 1)) for (uint32_t j = 0; j < st; ++j) {
                    double a = xr_cpu[i + j], b = xr_cpu[i + j + st];
                    xr_cpu[i + j] = a + b; xr_cpu[i + j + st] = a - b;
                }
            }
            for (uint32_t k = 0; k < 128; ++k) xr_cpu[k] *= (1.0 / sqrt(128.0));
            auto f16f = [](uint16_t u) -> float { __fp16 h; memcpy(&h, &u, 2); return (float)h; };
            double max_jt_err = 0.0;
            const float* p_jy = (const float*)[b_jy contents];
            for (uint32_t r = 0; r < N_jt; ++r) {
                const uint32_t* wr = p_jpk + r * W_jt;
                double acc = 0.0;
                for (uint32_t t = 0; t < (K_jt >> 1); ++t) {
                    uint32_t off = t * jp.b2 - ((jp.b2 & 1u) * (t & 1u));
                    uint32_t wi = off >> 5u, sh = off & 31u;
                    uint32_t st = wr[wi] >> sh; if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
                    uint32_t pr = (((st & 0xFFFu) * jp.mul) & 0x8FFF8FFFu) | 0x30003000u;
                    float a0 = (f16f((uint16_t)(pr & 0xFFFFu)) - jp.mu0) * jp.inv_sd0;
                    float a1 = (f16f((uint16_t)(pr >> 16u)) - jp.mu1) * jp.inv_sd1;
                    acc += (double)a0 * xr_cpu[2 * t] + (double)a1 * xr_cpu[2 * t + 1];
                }
                double ref = acc * (double)p_jsc[r]
                           + (double)p_jx[13] * (double)f16f(p_jwo[r * 2 + 0])
                           + (double)p_jx[97] * (double)f16f(p_jwo[r * 2 + 1]);
                max_jt_err = std::max(max_jt_err, fabs((double)p_jy[r] - ref));
            }

            /* 2. Parallel Chunked GDN (WY-32, M=40) vs Sequential Recurrent GDN */
            const uint32_t M_g = 40, hk_g = 2, hv_g = 4, dk_g = 128, dv_g = 128;
            const uint32_t cdim_g = 2 * hk_g * dk_g + hv_g * dv_g;
            id<MTLBuffer> g_qkv = [dev newBufferWithLength:M_g * cdim_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_z   = [dev newBufferWithLength:M_g * hv_g * dv_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_a   = [dev newBufferWithLength:M_g * hv_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_b   = [dev newBufferWithLength:M_g * hv_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_al  = [dev newBufferWithLength:hv_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_dt  = [dev newBufferWithLength:hv_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_nw  = [dev newBufferWithLength:dv_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_s1  = [dev newBufferWithLength:hv_g * dk_g * dv_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_s2  = [dev newBufferWithLength:hv_g * dk_g * dv_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_o1  = [dev newBufferWithLength:M_g * hv_g * dv_g * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> g_o2  = [dev newBufferWithLength:M_g * hv_g * dv_g * 4 options:MTLResourceStorageModeShared];
            for (uint32_t i = 0; i < M_g * cdim_g; ++i) ((float*)[g_qkv contents])[i] = 0.2f * sinf((float)i * 0.07f);
            for (uint32_t i = 0; i < M_g * hv_g * dv_g; ++i) ((float*)[g_z contents])[i] = 0.3f * cosf((float)i * 0.11f);
            for (uint32_t i = 0; i < M_g * hv_g; ++i) { ((float*)[g_a contents])[i] = -0.5f + 0.1f * sinf((float)i); ((float*)[g_b contents])[i] = -1.0f + 0.2f * cosf((float)i); }
            for (uint32_t i = 0; i < hv_g; ++i) { ((float*)[g_al contents])[i] = -1.5f; ((float*)[g_dt contents])[i] = 0.1f; }
            for (uint32_t i = 0; i < dv_g; ++i) ((float*)[g_nw contents])[i] = 1.0f;
            memset([g_s1 contents], 0, hv_g * dk_g * dv_g * 4);
            memset([g_s2 contents], 0, hv_g * dk_g * dv_g * 4);
            struct { uint32_t M, hk, hv, dk, dv; float eps; uint32_t z_sig; } gp_g = { M_g, hk_g, hv_g, dk_g, dv_g, 1e-6f, 1u };
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:st_gdn_seq];
                [enc setBuffer:g_qkv offset:0 atIndex:0]; [enc setBuffer:g_z offset:0 atIndex:1];
                [enc setBuffer:g_a offset:0 atIndex:2];   [enc setBuffer:g_b offset:0 atIndex:3];
                [enc setBuffer:g_al offset:0 atIndex:4];  [enc setBuffer:g_dt offset:0 atIndex:5];
                [enc setBuffer:g_nw offset:0 atIndex:6];  [enc setBuffer:g_s1 offset:0 atIndex:7];
                [enc setBuffer:g_o1 offset:0 atIndex:8];  [enc setBytes:&gp_g length:sizeof(gp_g) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(hv_g, 1, 1) threadsPerThreadgroup:MTLSizeMake(dv_g, 1, 1)];
                [enc setComputePipelineState:st_gdn_wy];
                [enc setBuffer:g_s2 offset:0 atIndex:7];  [enc setBuffer:g_o2 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(hv_g, 1, 1) threadsPerThreadgroup:MTLSizeMake(dv_g, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            double max_wy_err = 0.0, max_st_err = 0.0;
            for (uint32_t i = 0; i < M_g * hv_g * dv_g; ++i) max_wy_err = std::max(max_wy_err, fabs((double)((float*)[g_o1 contents])[i] - (double)((float*)[g_o2 contents])[i]));
            for (uint32_t i = 0; i < hv_g * dk_g * dv_g; ++i) max_st_err = std::max(max_st_err, fabs((double)((float*)[g_s1 contents])[i] - (double)((float*)[g_s2 contents])[i]));
            (void)st_jh_f; (void)st_jh_g; (void)st_mx; (void)st_kda;
            printf("METAL_SELFTEST_CODECS jangt_1.5b_err=%.3e gdn_wy32_out_err=%.3e gdn_wy32_state_err=%.3e\n",
                   max_jt_err, max_wy_err, max_st_err);
            if (nax_eng.has_m5_nax && nax_eng.p_nax_gdn_c16) {
                id<MTLBuffer> g_qkn = [dev newBufferWithLength:M_g * 2 * hk_g * dk_g * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> g_yr  = [dev newBufferWithLength:M_g * hv_g * dv_g * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> g_s3  = [dev newBufferWithLength:hv_g * dk_g * dv_g * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> g_o3  = [dev newBufferWithLength:M_g * hv_g * dv_g * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> g_dm  = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
                memset([g_s3 contents], 0, hv_g * dk_g * dv_g * 4);
                id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:nax_eng.p_nax_gdn_l2];
                [enc setBuffer:g_qkv offset:0 atIndex:0]; [enc setBuffer:g_qkn offset:0 atIndex:1];
                [enc setBytes:&gp_g length:sizeof(gp_g) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(2 * hk_g, M_g, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:nax_eng.p_nax_gdn_c16];
                [enc setBuffer:g_qkn offset:0 atIndex:0]; [enc setBuffer:g_qkv offset:0 atIndex:1];
                [enc setBuffer:g_a offset:0 atIndex:2];   [enc setBuffer:g_b offset:0 atIndex:3];
                [enc setBuffer:g_al offset:0 atIndex:4];  [enc setBuffer:g_dt offset:0 atIndex:5];
                [enc setBuffer:g_s3 offset:0 atIndex:6];  [enc setBuffer:g_yr offset:0 atIndex:7];
                [enc setBytes:&gp_g length:sizeof(gp_g) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(dv_g / 64, hv_g, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                struct { uint32_t M, hv, dv; float eps; uint32_t z_sig, wi8, ug64; } ngp = { M_g, hv_g, dv_g, 1e-6f, 1u, 0u, 0u };
                [enc setComputePipelineState:nax_eng.p_nax_gdn_ng];
                [enc setBuffer:g_yr offset:0 atIndex:0]; [enc setBuffer:g_z offset:0 atIndex:1];
                [enc setBuffer:g_nw offset:0 atIndex:2]; [enc setBuffer:g_o3 offset:0 atIndex:3];
                [enc setBuffer:g_dm offset:0 atIndex:4]; [enc setBuffer:g_dm offset:0 atIndex:5];
                [enc setBytes:&ngp length:sizeof(ngp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(hv_g, M_g, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double max_nax_gdn_o = 0.0, max_nax_gdn_s = 0.0;
                for (uint32_t i = 0; i < M_g * hv_g * dv_g; ++i) max_nax_gdn_o = std::max(max_nax_gdn_o, fabs((double)((float*)[g_o1 contents])[i] - (double)((float*)[g_o3 contents])[i]));
                for (uint32_t i = 0; i < hv_g * dk_g * dv_g; ++i) max_nax_gdn_s = std::max(max_nax_gdn_s, fabs((double)((float*)[g_s1 contents])[i] - (double)((float*)[g_s3 contents])[i]));
                printf("METAL4_M5_NAX_GDN_C16 out_err=%.3e state_err=%.3e\n", max_nax_gdn_o, max_nax_gdn_s);
                if (max_nax_gdn_o > 1e-3 || max_nax_gdn_s > 1e-4) return 1;
                if (nax_eng.p_nax_gdn_wy32_prep && nax_eng.p_nax_gdn_wy32_recur) {
                    uint32_t nc32 = (M_g + 31u) >> 5u;
                    id<MTLBuffer> g_ti = [dev newBufferWithLength:(size_t)hv_g * nc32 * 768u * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> g_qk = [dev newBufferWithLength:(size_t)hv_g * nc32 * 768u * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> g_gm = [dev newBufferWithLength:(size_t)hv_g * nc32 * 32u * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> g_bt = [dev newBufferWithLength:(size_t)hv_g * nc32 * 32u * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> g_s4 = [dev newBufferWithLength:hv_g * dk_g * dv_g * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> g_o4 = [dev newBufferWithLength:M_g * hv_g * dv_g * 4 options:MTLResourceStorageModeShared];
                    memset([g_s4 contents], 0, hv_g * dk_g * dv_g * 4);
                    id<MTLCommandBuffer> cb4 = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
                    [enc4 setComputePipelineState:nax_eng.p_nax_gdn_wy32_prep];
                    [enc4 setBuffer:g_qkn offset:0 atIndex:0]; [enc4 setBuffer:g_a offset:0 atIndex:1];
                    [enc4 setBuffer:g_b offset:0 atIndex:2];   [enc4 setBuffer:g_al offset:0 atIndex:3];
                    [enc4 setBuffer:g_dt offset:0 atIndex:4];  [enc4 setBuffer:g_ti offset:0 atIndex:5];
                    [enc4 setBuffer:g_qk offset:0 atIndex:6];  [enc4 setBuffer:g_gm offset:0 atIndex:7];
                    [enc4 setBuffer:g_bt offset:0 atIndex:8];  [enc4 setBytes:&gp_g length:sizeof(gp_g) atIndex:9];
                    [enc4 dispatchThreadgroups:MTLSizeMake(nc32, hv_g, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc4 setComputePipelineState:nax_eng.p_nax_gdn_wy32_recur];
                    [enc4 setBuffer:g_qkn offset:0 atIndex:0]; [enc4 setBuffer:g_qkv offset:0 atIndex:1];
                    [enc4 setBuffer:g_ti offset:0 atIndex:2];  [enc4 setBuffer:g_qk offset:0 atIndex:3];
                    [enc4 setBuffer:g_gm offset:0 atIndex:4];  [enc4 setBuffer:g_bt offset:0 atIndex:5];
                    [enc4 setBuffer:g_s4 offset:0 atIndex:6];  [enc4 setBuffer:g_yr offset:0 atIndex:7];
                    [enc4 setBytes:&gp_g length:sizeof(gp_g) atIndex:8];
                    [enc4 dispatchThreadgroups:MTLSizeMake(dv_g / 64, hv_g, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc4 setComputePipelineState:nax_eng.p_nax_gdn_ng];
                    [enc4 setBuffer:g_yr offset:0 atIndex:0]; [enc4 setBuffer:g_z offset:0 atIndex:1];
                    [enc4 setBuffer:g_nw offset:0 atIndex:2]; [enc4 setBuffer:g_o4 offset:0 atIndex:3];
                    [enc4 setBuffer:g_dm offset:0 atIndex:4]; [enc4 setBuffer:g_dm offset:0 atIndex:5];
                    [enc4 setBytes:&ngp length:sizeof(ngp) atIndex:6];
                    [enc4 dispatchThreadgroups:MTLSizeMake(hv_g, M_g, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc4 endEncoding]; [cb4 commit]; [cb4 waitUntilCompleted];
                    double max_wy32_o = 0.0, max_wy32_s = 0.0;
                    for (uint32_t i = 0; i < M_g * hv_g * dv_g; ++i) max_wy32_o = std::max(max_wy32_o, fabs((double)((float*)[g_o1 contents])[i] - (double)((float*)[g_o4 contents])[i]));
                    for (uint32_t i = 0; i < hv_g * dk_g * dv_g; ++i) max_wy32_s = std::max(max_wy32_s, fabs((double)((float*)[g_s1 contents])[i] - (double)((float*)[g_s4 contents])[i]));
                    printf("METAL4_M5_NAX_GDN_WY32 out_err=%.3e state_err=%.3e\n", max_wy32_o, max_wy32_s);
                    if (max_wy32_o > 1e-3 || max_wy32_s > 1e-4) return 1;
                }
            }
            if (nax_eng.p_gdn_m1_recur_vrow && nax_eng.p_gdn_m1_ng) {
                /* Verify M=1 coalesced 1-SG/4-vrow GDN recurrence vs sequential reference! */
                id<MTLBuffer> g_s_ref = [dev newBufferWithLength:hv_g * dk_g * dv_g * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> g_s_v   = [dev newBufferWithLength:hv_g * dk_g * dv_g * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> g_o_ref = [dev newBufferWithLength:hv_g * dv_g * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> g_o_v   = [dev newBufferWithLength:hv_g * dv_g * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> g_yr1   = [dev newBufferWithLength:hv_g * dv_g * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> g_q1    = [dev newBufferWithLength:cdim_g * 4 options:MTLResourceStorageModeShared];
                memcpy([g_s_ref contents], [g_s1 contents], hv_g * dk_g * dv_g * 4);
                memcpy([g_s_v contents],   [g_s1 contents], hv_g * dk_g * dv_g * 4);
                memcpy([g_q1 contents],    [g_qkv contents], cdim_g * 4);
                float* q1p = (float*)[g_q1 contents];
                uint32_t qd_g = hk_g * dk_g;
                for (uint32_t h = 0; h < hk_g; ++h) {
                    double nq = 0.0, nk = 0.0;
                    for (uint32_t d = 0; d < dk_g; ++d) {
                        double qv = q1p[h * dk_g + d], kv = q1p[qd_g + h * dk_g + d];
                        nq += qv * qv; nk += kv * kv;
                    }
                    float iq = (float)(1.0 / sqrt(nq + 1e-6) / sqrt((double)dk_g));
                    float ik = (float)(1.0 / sqrt(nk + 1e-6));
                    for (uint32_t d = 0; d < dk_g; ++d) { q1p[h * dk_g + d] *= iq; q1p[qd_g + h * dk_g + d] *= ik; }
                }
                struct { uint32_t M, hk, hv, dk, dv; float eps; uint32_t z_sig; } gp1 = { 1u, hk_g, hv_g, dk_g, dv_g, 1e-6f, 1u };
                struct { uint32_t M, hk, hv, dk, dv, wy; } rp1 = { 1u, hk_g, hv_g, dk_g, dv_g, 1u };
                struct { uint32_t M, hv, dv; float eps; uint32_t z_sig; } np1 = { 1u, hv_g, dv_g, 1e-6f, 1u };
                id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:st_gdn_seq];
                [enc setBuffer:g_qkv offset:0 atIndex:0]; [enc setBuffer:g_z offset:0 atIndex:1];
                [enc setBuffer:g_a offset:0 atIndex:2];   [enc setBuffer:g_b offset:0 atIndex:3];
                [enc setBuffer:g_al offset:0 atIndex:4];  [enc setBuffer:g_dt offset:0 atIndex:5];
                [enc setBuffer:g_nw offset:0 atIndex:6];  [enc setBuffer:g_s_ref offset:0 atIndex:7];
                [enc setBuffer:g_o_ref offset:0 atIndex:8]; [enc setBytes:&gp1 length:sizeof(gp1) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(hv_g, 1, 1) threadsPerThreadgroup:MTLSizeMake(dv_g, 1, 1)];
                [enc setComputePipelineState:nax_eng.p_gdn_m1_recur_vrow];
                [enc setBuffer:g_q1 offset:0 atIndex:0]; [enc setBuffer:g_a offset:0 atIndex:1];
                [enc setBuffer:g_b offset:0 atIndex:2];  [enc setBuffer:g_al offset:0 atIndex:3];
                [enc setBuffer:g_dt offset:0 atIndex:4]; [enc setBuffer:g_s_v offset:0 atIndex:5];
                [enc setBuffer:g_yr1 offset:0 atIndex:6]; [enc setBytes:&rp1 length:sizeof(rp1) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(dv_g / 16u, hv_g, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:nax_eng.p_gdn_m1_ng];
                [enc setBuffer:g_yr1 offset:0 atIndex:0]; [enc setBuffer:g_z offset:0 atIndex:1];
                [enc setBuffer:g_nw offset:0 atIndex:2];  [enc setBuffer:g_o_v offset:0 atIndex:3];
                [enc setBytes:&np1 length:sizeof(np1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(hv_g, 1, 1) threadsPerThreadgroup:MTLSizeMake(dv_g, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double e_o1 = 0.0, e_s1 = 0.0;
                for (uint32_t i = 0; i < hv_g * dv_g; ++i) e_o1 = std::max(e_o1, fabs((double)((float*)[g_o_ref contents])[i] - (double)((float*)[g_o_v contents])[i]));
                for (uint32_t i = 0; i < hv_g * dk_g * dv_g; ++i) e_s1 = std::max(e_s1, fabs((double)((float*)[g_s_ref contents])[i] - (double)((float*)[g_s_v contents])[i]));
                printf("METAL_GDN_M1_VROW out_err=%.3e state_err=%.3e\n", e_o1, e_s1);
                if (e_o1 > 1e-4 || e_s1 > 1e-4) return 1;
            }
            if (nax_eng.has_m5_nax && nax_eng.p_quant_rows_qi8 && nax_eng.p_nax_i8_64x64) {
                /* Verify Universal M5 INT8 NAX prefill parity across GGUF (Q4_0/Q8_0/Q4_K/Q6_K/IQ4_NL), NF4, and Dense JANGT! */
                const uint32_t UM = 64, UN = 64, UK = 256;
                id<MTLBuffer> u_x    = [dev newBufferWithLength:UM * UK * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> u_xi8  = [dev newBufferWithLength:UM * UK options:MTLResourceStorageModeShared];
                id<MTLBuffer> u_xsb  = [dev newBufferWithLength:UM * (UK / 32) * 8 options:MTLResourceStorageModeShared];
                id<MTLBuffer> u_y    = [dev newBufferWithLength:UM * UN * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> u_dm   = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                float* ux = (float*)[u_x contents];
                for (uint32_t i = 0; i < UM * UK; ++i) ux[i] = 0.25f * sinf((float)i * 0.031f + 0.1f);
                auto run_univ_nax = [&](uint32_t kind, id<MTLBuffer> bw, id<MTLBuffer> bs, id<MTLBuffer> bb,
                                        uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t gsh,
                                        const float* ref_w, double& max_rel_err) {
                    struct { uint32_t M, K, fw; } qp = { UM, UK, 0u };
                    struct {
                        uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; uint32_t hb;
                        uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                    } np = { kind, UM, UN, UK, bits, gs, wpr, gsh, 1.0f, 0u, 0u, 0u, 0u, 0u, 0, 0, 0, 0 };
                    id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:nax_eng.p_quant_rows_qi8];
                    [enc setBuffer:u_x offset:0 atIndex:0]; [enc setBuffer:u_xi8 offset:0 atIndex:1];
                    [enc setBuffer:u_xsb offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(((UK / 32u) + 7u) / 8u, UM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:nax_eng.p_nax_i8_64x64];
                    [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bs offset:0 atIndex:1]; [enc setBuffer:bb offset:0 atIndex:2];
                    [enc setBuffer:u_xi8 offset:0 atIndex:3]; [enc setBuffer:u_xsb offset:0 atIndex:4]; [enc setBuffer:u_dm offset:0 atIndex:5];
                    [enc setBuffer:u_dm offset:0 atIndex:6]; [enc setBuffer:u_dm offset:0 atIndex:7]; [enc setBuffer:u_dm offset:0 atIndex:8];
                    [enc setBuffer:u_dm offset:0 atIndex:9]; [enc setBuffer:u_y offset:0 atIndex:10]; [enc setBytes:&np length:sizeof(np) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(UN / 64u, UM / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* got = (const float*)[u_y contents];
                    double num = 0.0, den = 1e-12;
                    for (uint32_t m = 0; m < UM; ++m) for (uint32_t n = 0; n < UN; ++n) {
                        double ref = 0.0;
                        for (uint32_t k = 0; k < UK; ++k) ref += (double)ux[m * UK + k] * (double)ref_w[n * UK + k];
                        double d = (double)got[m * UN + n] - ref;
                        num += d * d; den += ref * ref;
                    }
                    max_rel_err = sqrt(num / den);
                };
                /* (a) GGUF Q4_0 (kind=5, 18B/32) */
                id<MTLBuffer> b_q40 = [dev newBufferWithLength:UN * (UK / 32) * 18 options:MTLResourceStorageModeShared];
                std::vector<float> rw_q40(UN * UK);
                uint8_t* p40 = (uint8_t*)[b_q40 contents];
                for (uint32_t n = 0; n < UN; ++n) for (uint32_t b = 0; b < UK / 32; ++b) {
                    uint8_t* blk = p40 + (n * (UK / 32) + b) * 18;
                    uint16_t dh = mtl_f32_to_fp16_bits(0.05f * (1.0f + (float)((n + b) % 5)));
                    memcpy(blk, &dh, 2); float sc = mtl_fp16_bits_to_f32(dh);
                    for (uint32_t j = 0; j < 16; ++j) {
                        uint8_t q0 = (uint8_t)((n * 7 + b * 3 + j) & 15u), q1 = (uint8_t)((n * 5 + b * 11 + j + 3) & 15u);
                        blk[2 + j] = (uint8_t)(q0 | (q1 << 4));
                        rw_q40[n * UK + b * 32 + j]      = (float)((int)q0 - 8) * sc;
                        rw_q40[n * UK + b * 32 + 16 + j] = (float)((int)q1 - 8) * sc;
                    }
                }
                double e_q40 = 0.0, e_q80 = 0.0, e_q4k = 0.0, e_iq4 = 0.0, e_nf4 = 0.0;
                run_univ_nax(5u, b_q40, u_dm, u_dm, 0u, 32u, 0u, 5u, rw_q40.data(), e_q40);
                /* (b) GGUF Q8_0 (kind=7, 34B/32) */
                id<MTLBuffer> b_q80 = [dev newBufferWithLength:UN * (UK / 32) * 34 options:MTLResourceStorageModeShared];
                std::vector<float> rw_q80(UN * UK);
                uint8_t* p80 = (uint8_t*)[b_q80 contents];
                for (uint32_t n = 0; n < UN; ++n) for (uint32_t b = 0; b < UK / 32; ++b) {
                    uint8_t* blk = p80 + (n * (UK / 32) + b) * 34;
                    uint16_t dh = mtl_f32_to_fp16_bits(0.01f * (1.0f + (float)((n + b) % 7)));
                    memcpy(blk, &dh, 2); float sc = mtl_fp16_bits_to_f32(dh);
                    for (uint32_t j = 0; j < 32; ++j) {
                        int8_t q = (int8_t)(((int)(n * 13 + b * 17 + j * 19) % 241) - 120);
                        blk[2 + j] = (uint8_t)q;
                        rw_q80[n * UK + b * 32 + j] = (float)q * sc;
                    }
                }
                run_univ_nax(7u, b_q80, u_dm, u_dm, 0u, 32u, 0u, 5u, rw_q80.data(), e_q80);
                /* (c) GGUF Q4_K (kind=8, 144B/256) */
                id<MTLBuffer> b_q4k = [dev newBufferWithLength:UN * 144 options:MTLResourceStorageModeShared];
                std::vector<float> rw_q4k(UN * UK);
                uint8_t* p4k = (uint8_t*)[b_q4k contents];
                for (uint32_t n = 0; n < UN; ++n) {
                    uint8_t* bp = p4k + n * 144;
                    uint16_t dh = mtl_f32_to_fp16_bits(0.02f), dmh = mtl_f32_to_fp16_bits(0.015f);
                    memcpy(bp, &dh, 2); memcpy(bp + 2, &dmh, 2);
                    float d = mtl_fp16_bits_to_f32(dh), dm = mtl_fp16_bits_to_f32(dmh);
                    for (uint32_t i = 0; i < 12; ++i) bp[4 + i] = (uint8_t)((n * 3 + i * 7 + 5) & 0xFFu);
                    const uint8_t* sc = bp + 4;
                    for (uint32_t grp = 0; grp < 4; ++grp) {
                        uint32_t is0 = grp * 2u, is1 = is0 + 1u; uint8_t s0, m0, s1, m1;
                        if (is0 < 4u) { s0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u; }
                        else { s0 = (sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u); m0 = (sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u); }
                        if (is1 < 4u) { s1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u; }
                        else { s1 = (sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u); m1 = (sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u); }
                        for (uint32_t l = 0; l < 32; ++l) {
                            uint8_t qb = (uint8_t)((n * 11 + grp * 29 + l * 5) & 0xFFu);
                            bp[16 + grp * 32 + l] = qb;
                            rw_q4k[n * UK + grp * 64 + l]      = d * s0 * (qb & 15u) - dm * m0;
                            rw_q4k[n * UK + grp * 64 + 32 + l] = d * s1 * (qb >> 4u) - dm * m1;
                        }
                    }
                }
                run_univ_nax(8u, b_q4k, u_dm, u_dm, 0u, 256u, 0u, 8u, rw_q4k.data(), e_q4k);
                /* (d) GGUF IQ4_NL (kind=12, 18B/32) */
                static constexpr int8_t kStIq4[16] = { -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113 };
                std::vector<float> rw_iq4(UN * UK);
                for (uint32_t n = 0; n < UN; ++n) for (uint32_t b = 0; b < UK / 32; ++b) {
                    const uint8_t* blk = p40 + (n * (UK / 32) + b) * 18;
                    uint16_t dh; memcpy(&dh, blk, 2); float sc = mtl_fp16_bits_to_f32(dh);
                    for (uint32_t j = 0; j < 16; ++j) {
                        rw_iq4[n * UK + b * 32 + j]      = (float)kStIq4[blk[2 + j] & 15u] * sc;
                        rw_iq4[n * UK + b * 32 + 16 + j] = (float)kStIq4[blk[2 + j] >> 4u] * sc;
                    }
                }
                run_univ_nax(12u, b_q40, u_dm, u_dm, 0u, 32u, 0u, 5u, rw_iq4.data(), e_iq4);
                /* (e) NF4 (kind=18, gs=64) */
                static constexpr float kStNf4[16] = { -1.0f,-0.6961928f,-0.52507305f,-0.39491749f,-0.28444138f,-0.18477343f,-0.09105004f,0.0f,0.0795803f,0.1609302f,0.2461123f,0.33791524f,0.44070983f,0.562617f,0.72295684f,1.0f };
                id<MTLBuffer> b_nf4w = [dev newBufferWithLength:UN * (UK / 8) * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nf4s = [dev newBufferWithLength:UN * (UK / 64) * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nf4b = [dev newBufferWithBytes:kStNf4 length:64 options:MTLResourceStorageModeShared];
                std::vector<float> rw_nf4(UN * UK);
                uint32_t* pnw = (uint32_t*)[b_nf4w contents]; memset(pnw, 0, UN * (UK / 8) * 4);
                uint16_t* pns = (uint16_t*)[b_nf4s contents];
                for (uint32_t n = 0; n < UN; ++n) {
                    for (uint32_t g = 0; g < UK / 64; ++g) pns[n * (UK / 64) + g] = mtl_f32_to_bf16(0.25f + 0.05f * (float)((n + g) % 5));
                    for (uint32_t k = 0; k < UK; ++k) {
                        uint32_t q = (n * 7 + k * 13) & 15u;
                        pnw[n * (UK / 8) + (k >> 3u)] |= (q << ((k & 7u) * 4u));
                        uint32_t u32 = (uint32_t)pns[n * (UK / 64) + (k >> 6u)] << 16u; float sc; memcpy(&sc, &u32, 4);
                        rw_nf4[n * UK + k] = kStNf4[q] * sc;
                    }
                }
                run_univ_nax(18u, b_nf4w, b_nf4s, b_nf4b, 4u, 64u, UK / 8u, 6u, rw_nf4.data(), e_nf4);
                printf("METAL4_M5_NAX_UNIV_CODECS q4_0=%.3e q8_0=%.3e q4_k=%.3e iq4_nl=%.3e nf4=%.3e\n",
                       e_q40, e_q80, e_q4k, e_iq4, e_nf4);
                if (e_q40 > 0.02 || e_q80 > 0.02 || e_q4k > 0.02 || e_iq4 > 0.02 || e_nf4 > 0.02) return 1;
            }
            if (model_dir.empty()) return (max_jt_err < 1e-5 && max_wy_err < 1e-4 && max_st_err < 1e-4) ? 0 : 1;
        }

        if (model_dir.empty()) { fprintf(stderr, "Missing --model\n"); return 2; }
        auto t_load0 = std::chrono::steady_clock::now();

        bool is_gguf = (model_dir.size() > 5 && model_dir.substr(model_dir.size() - 5) == ".gguf");
        std::string mt = "llama";
        uint32_t L = 1, H = 1024, I = 4096, QH = 16, KVH = 16, HD = 64, V = 32000, swa_win = 0, rope_dim = 0;
        uint32_t num_experts = 0, top_k = 0;
        uint32_t mla_q_lora = 0, mla_kv_lora = 0, mla_nope_dim = 0, mla_pe_dim = 0, mla_v_dim = 0;
        float routed_scaling_factor = 1.0f;
        float eps = 1e-5f, theta = 10000.0f, local_theta = 10000.0f, emb_scale = 1.0f;
        float direct_attn_scale = 0.0f, attn_scale_mult = 1.0f, attn_softcap = 0.0f, final_softcap = 0.0f, output_mult = 1.0f, residual_mult = 1.0f;
        uint32_t unit_off = 0, mlp_act = 0, num_loops = 1, gdn_z_sig = 0;
        bool tie = false, is_gemma = false, moe_norm_topk = true, skip_loop_final_norm = false;
        std::unordered_map<std::string, TensorInfo> ts;
        uint64_t tot_bytes = 0, kv_bytes = 0, ple_ssd_bytes = 0;
        MetalMatrix emb, head;
        id<MTLBuffer> final_norm = nil;
        uint32_t hc_count = 0, hc_lowrank = 0;
        MetalHcBlock hc_final;
        std::vector<MetalLayer> layers;
        BeMetalNativeMtp mtp;
        uint32_t gph = 2;

        if (is_gguf) {
            FILE* f = fopen(model_dir.c_str(), "rb");
            if (!f) { fprintf(stderr, "Cannot open GGUF %s\n", model_dir.c_str()); return 1; }
            char magic[4]; uint32_t ver = 0; uint64_t nt = 0, nkv = 0, align = 32;
            fread(magic, 1, 4, f); fread(&ver, 4, 1, f); fread(&nt, 8, 1, f); fread(&nkv, 8, 1, f);
            std::unordered_map<std::string, std::string> gstr;
            std::unordered_map<std::string, uint64_t> gu64;
            std::unordered_map<std::string, double> gf64;
            for (uint64_t i = 0; i < nkv; ++i) {
                uint64_t kl = 0; uint32_t vt = 0;
                fread(&kl, 8, 1, f); std::string key(kl, '\0'); if (kl) fread(key.data(), 1, kl, f);
                fread(&vt, 4, 1, f);
                std::string sv; uint64_t uv = 0; double fv = 0.0;
                mtl_gguf_skip_val(f, vt, (vt == 8) ? &sv : nullptr, &uv, &fv);
                if (vt == 8) gstr[key] = sv;
                else if (vt == 6 || vt == 12) gf64[key] = fv;
                else if (vt != 9) { gu64[key] = uv; if (key == "general.alignment" && uv > 0) align = uv; }
            }
            struct RT { std::string name; std::vector<uint64_t> dims; uint32_t gt; uint64_t rel; };
            std::vector<RT> raw(nt);
            for (uint64_t i = 0; i < nt; ++i) {
                uint64_t nl = 0; uint32_t nd = 0;
                fread(&nl, 8, 1, f); raw[i].name.resize(nl); if (nl) fread(raw[i].name.data(), 1, nl, f);
                fread(&nd, 4, 1, f); raw[i].dims.resize(nd);
                for (uint32_t d = 0; d < nd; ++d) fread(&raw[i].dims[d], 8, 1, f);
                fread(&raw[i].gt, 4, 1, f); fread(&raw[i].rel, 8, 1, f);
            }
            uint64_t cur = (uint64_t)ftell(f); fclose(f);
            uint64_t dbase = (cur + align - 1ULL) & ~(align - 1ULL);
            for (const auto& r : raw) {
                TensorInfo ti; ti.file = model_dir;
                for (int d = (int)r.dims.size() - 1; d >= 0; --d) ti.shape.push_back(r.dims[d]);
                uint64_t ne = 1; for (auto x : ti.shape) ne *= x;
                if (r.gt == 0) { ti.dtype = "F32"; ti.len = ne * 4; }
                else if (r.gt == 1) { ti.dtype = "F16"; ti.len = ne * 2; }
                else if (r.gt == 30) { ti.dtype = "BF16"; ti.len = ne * 2; }
                else if (r.gt == 2) { ti.dtype = "GGUF_Q4_0"; ti.len = (ne / 32) * 18; }
                else if (r.gt == 3) { ti.dtype = "GGUF_Q4_1"; ti.len = (ne / 32) * 20; }
                else if (r.gt == 6) { ti.dtype = "GGUF_Q5_0"; ti.len = (ne / 32) * 22; }
                else if (r.gt == 7) { ti.dtype = "GGUF_Q5_1"; ti.len = (ne / 32) * 24; }
                else if (r.gt == 8) { ti.dtype = "GGUF_Q8_0"; ti.len = (ne / 32) * 34; }
                else if (r.gt == 10) { ti.dtype = "GGUF_Q2_K"; ti.len = (ne / 256) * 84; }
                else if (r.gt == 11) { ti.dtype = "GGUF_Q3_K"; ti.len = (ne / 256) * 110; }
                else if (r.gt == 12) { ti.dtype = "GGUF_Q4_K"; ti.len = (ne / 256) * 144; }
                else if (r.gt == 13) { ti.dtype = "GGUF_Q5_K"; ti.len = (ne / 256) * 176; }
                else if (r.gt == 14) { ti.dtype = "GGUF_Q6_K"; ti.len = (ne / 256) * 210; }
                else if (r.gt == 20) { ti.dtype = "GGUF_IQ4_NL"; ti.len = (ne / 32) * 18; }
                else {
                    uint32_t qk = 0, bsz = 0;
                    if (be_gguf_ext_geom(r.gt, &qk, &bsz)) {
                        ti.dtype = "GGUF_EXT:" + std::to_string(r.gt);
                        ti.len = (ne / qk) * bsz;
                    } else continue;
                }
                ti.off = dbase + r.rel;
                ts[r.name] = std::move(ti);
            }
            std::string arch = gstr["general.architecture"];
            mt = "gguf:" + arch;
            L   = (uint32_t)gu64[arch + ".block_count"];
            H   = (uint32_t)gu64[arch + ".embedding_length"];
            I   = (uint32_t)gu64[arch + ".feed_forward_length"];
            QH  = (uint32_t)gu64[arch + ".attention.head_count"];
            KVH = gu64[arch + ".attention.head_count_kv"] ? (uint32_t)gu64[arch + ".attention.head_count_kv"] : QH;
            HD  = gu64[arch + ".attention.key_length"] ? (uint32_t)gu64[arch + ".attention.key_length"] : (H / QH);
            rope_dim = HD; gph = HD >> 5u;
            eps = gf64.count(arch + ".attention.layer_norm_rms_epsilon") ? (float)gf64[arch + ".attention.layer_norm_rms_epsilon"] : 1e-5f;
            theta = gf64.count(arch + ".rope.freq_base") ? (float)gf64[arch + ".rope.freq_base"] : 10000.0f;
            const auto& et = ts.at("token_embd.weight");
            V = (uint32_t)et.shape[0];
            if (et.dtype.rfind("GGUF_", 0) == 0) {
                static constexpr int8_t kHostIq4[16] = { -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113 };
                std::vector<uint8_t> rbuf(et.len);
                g_mtl_fds.read_at(et.file, et.off, rbuf.data(), et.len);
                id<MTLBuffer> eb = [dev newBufferWithLength:(size_t)V * H * 4 options:MTLResourceStorageModeShared];
                float* ef = (float*)[eb contents];
                if (et.dtype == "GGUF_Q4_0" || et.dtype == "GGUF_Q4_1" || et.dtype == "GGUF_Q5_0" ||
                    et.dtype == "GGUF_Q5_1" || et.dtype == "GGUF_Q8_0" || et.dtype == "GGUF_IQ4_NL") {
                    uint32_t bpr = H / 32u;
                    for (uint32_t r = 0; r < V; ++r) for (uint32_t b = 0; b < bpr; ++b) {
                        size_t dst0 = (size_t)r * H + b * 32u;
                        if (et.dtype == "GGUF_Q4_0") {
                            const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 18;
                            __fp16 dh; memcpy(&dh, p, 2); float sc = (float)dh;
                            for (uint32_t j = 0; j < 16; ++j) { ef[dst0 + j] = ((int)(p[2+j]&15u)-8)*sc; ef[dst0 + j + 16] = ((int)(p[2+j]>>4u)-8)*sc; }
                        } else if (et.dtype == "GGUF_IQ4_NL") {
                            const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 18;
                            __fp16 dh; memcpy(&dh, p, 2); float sc = (float)dh;
                            for (uint32_t j = 0; j < 16; ++j) { ef[dst0 + j] = kHostIq4[p[2+j]&15u]*sc; ef[dst0 + j + 16] = kHostIq4[p[2+j]>>4u]*sc; }
                        } else if (et.dtype == "GGUF_Q4_1") {
                            const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 20;
                            __fp16 dh, mh; memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2); float sc = (float)dh, mn = (float)mh;
                            for (uint32_t j = 0; j < 16; ++j) { ef[dst0 + j] = (p[4+j]&15u)*sc+mn; ef[dst0 + j + 16] = (p[4+j]>>4u)*sc+mn; }
                        } else if (et.dtype == "GGUF_Q5_0") {
                            const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 22;
                            __fp16 dh; memcpy(&dh, p, 2); float sc = (float)dh; uint32_t qh = 0; memcpy(&qh, p + 2, 4);
                            for (uint32_t j = 0; j < 16; ++j) {
                                uint32_t lo = (p[6+j]&15u) | (((qh>>j)&1u)<<4u), hi = (p[6+j]>>4u) | (((qh>>(j+16u))&1u)<<4u);
                                ef[dst0 + j] = ((int)lo - 16) * sc; ef[dst0 + j + 16] = ((int)hi - 16) * sc;
                            }
                        } else if (et.dtype == "GGUF_Q5_1") {
                            const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 24;
                            __fp16 dh, mh; memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2); float sc = (float)dh, mn = (float)mh;
                            uint32_t qh = 0; memcpy(&qh, p + 4, 4);
                            for (uint32_t j = 0; j < 16; ++j) {
                                uint32_t lo = (p[8+j]&15u) | (((qh>>j)&1u)<<4u), hi = (p[8+j]>>4u) | (((qh>>(j+16u))&1u)<<4u);
                                ef[dst0 + j] = lo * sc + mn; ef[dst0 + j + 16] = hi * sc + mn;
                            }
                        } else {
                            const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 34;
                            __fp16 dh; memcpy(&dh, p, 2); float sc = (float)dh; const int8_t* qs = (const int8_t*)(p + 2);
                            for (uint32_t j = 0; j < 32; ++j) ef[dst0 + j] = qs[j] * sc;
                        }
                    }
                } else if (et.dtype == "GGUF_Q2_K") {
                    uint32_t bpr = H / 256u;
                    for (uint32_t r = 0; r < V; ++r) for (uint32_t b = 0; b < bpr; ++b) {
                        const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 84;
                        __fp16 dh, dmh; memcpy(&dh, p + 80, 2); memcpy(&dmh, p + 82, 2); float d = (float)dh, dm = (float)dmh;
                        for (uint32_t g = 0; g < 2u; ++g) for (uint32_t s = 0; s < 4u; ++s) for (uint32_t l = 0; l < 32u; ++l) {
                            uint8_t scb = p[g * 8u + s * 2u + (l >> 4u)]; uint32_t q = (p[16 + g * 32u + l] >> (2u * s)) & 3u;
                            ef[(size_t)r * H + b * 256u + g * 128u + s * 32u + l] = d * (scb & 15u) * q - dm * (scb >> 4u);
                        }
                    }
                } else if (et.dtype == "GGUF_Q3_K") {
                    uint32_t bpr = H / 256u;
                    for (uint32_t r = 0; r < V; ++r) for (uint32_t b = 0; b < bpr; ++b) {
                        const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 110;
                        __fp16 dh; memcpy(&dh, p + 108, 2); float d = (float)dh; const uint8_t* sc12 = p + 96;
                        for (uint32_t g = 0; g < 2u; ++g) for (uint32_t s = 0; s < 4u; ++s) for (uint32_t l = 0; l < 32u; ++l) {
                            uint32_t is = g * 8u + s * 2u + (l >> 4u);
                            uint32_t low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
                            uint32_t hi2 = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                            int sc = (int)(low4 | (hi2 << 4u)) - 32;
                            int q = (int)(((p[32 + g * 32u + l] >> (2u * s)) & 3u) | (((p[l] >> (4u * g + s)) & 1u) << 2u)) - 4;
                            ef[(size_t)r * H + b * 256u + g * 128u + s * 32u + l] = d * (float)(sc * q);
                        }
                    }
                } else if (et.dtype == "GGUF_Q4_K" || et.dtype == "GGUF_Q5_K") {
                    bool is5 = (et.dtype == "GGUF_Q5_K"); size_t bsz = is5 ? 176 : 144; uint32_t bpr = H / 256u;
                    for (uint32_t r = 0; r < V; ++r) for (uint32_t b = 0; b < bpr; ++b) {
                        const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * bsz;
                        __fp16 dh, dmh; memcpy(&dh, p, 2); memcpy(&dmh, p + 2, 2); float d = (float)dh, dm = (float)dmh;
                        const uint8_t* sc = p + 4; const uint8_t* qh = is5 ? (p + 16) : nullptr; const uint8_t* qs = p + (is5 ? 48 : 16);
                        for (uint32_t grp = 0; grp < 4u; ++grp) {
                            uint32_t is0 = grp * 2u, is1 = is0 + 1u; uint8_t s0, m0, s1, m1;
                            if (is0 < 4u) { s0 = sc[is0]&63u; m0 = sc[is0+4u]&63u; }
                            else { s0 = (sc[is0+4u]&15u)|((sc[is0-4u]>>6u)<<4u); m0 = (sc[is0+4u]>>4u)|((sc[is0]>>6u)<<4u); }
                            if (is1 < 4u) { s1 = sc[is1]&63u; m1 = sc[is1+4u]&63u; }
                            else { s1 = (sc[is1+4u]&15u)|((sc[is1-4u]>>6u)<<4u); m1 = (sc[is1+4u]>>4u)|((sc[is1]>>6u)<<4u); }
                            for (uint32_t l = 0; l < 32u; ++l) {
                                uint8_t qb = qs[grp * 32u + l];
                                uint32_t q0 = (qb & 15u) + (is5 && ((qh[l] >> (grp * 2u)) & 1u) ? 16u : 0u);
                                uint32_t q1 = (qb >> 4u) + (is5 && ((qh[l] >> (grp * 2u + 1u)) & 1u) ? 16u : 0u);
                                size_t base = (size_t)r * H + b * 256u + grp * 64u + l;
                                ef[base] = d * s0 * q0 - dm * m0; ef[base + 32u] = d * s1 * q1 - dm * m1;
                            }
                        }
                    }
                } else if (et.dtype == "GGUF_Q6_K") {
                    uint32_t bpr = H / 256u;
                    for (uint32_t r = 0; r < V; ++r) for (uint32_t b = 0; b < bpr; ++b) {
                        const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 210;
                        const uint8_t* ql = p; const uint8_t* qh = p + 128; const int8_t* sc = (const int8_t*)(p + 192);
                        __fp16 dh; memcpy(&dh, p + 208, 2); float d = (float)dh;
                        for (uint32_t h = 0; h < 2u; ++h) for (uint32_t l = 0; l < 32u; ++l) {
                            uint32_t is = l >> 4u; uint8_t qhb = qh[h * 32u + l];
                            size_t base = (size_t)r * H + b * 256u + h * 128u + l;
                            ef[base +  0u] = d * sc[h*8+is+0] * (int(((ql[h*64+l] & 15u) | (((qhb>>0)&3u)<<4))) - 32);
                            ef[base + 32u] = d * sc[h*8+is+2] * (int(((ql[h*64+l+32] & 15u) | (((qhb>>2)&3u)<<4))) - 32);
                            ef[base + 64u] = d * sc[h*8+is+4] * (int(((ql[h*64+l] >> 4u) | (((qhb>>4)&3u)<<4))) - 32);
                            ef[base + 96u] = d * sc[h*8+is+6] * (int(((ql[h*64+l+32] >> 4u) | (((qhb>>6)&3u)<<4))) - 32);
                        }
                    }
                } else if (et.dtype.rfind("GGUF_EXT:", 0) == 0) {
                    uint32_t gt = (uint32_t)atoi(et.dtype.c_str() + 9);
                    uint32_t qk32 = 0, b32 = 0;
                    if (be_gguf_ext_geom(gt, &qk32, &b32) && qk32 > 0) {
                        size_t rb = ((size_t)H / qk32) * b32;
                        for (uint32_t r = 0; r < V; ++r) be_dequant_gguf_ext_row(gt, rbuf.data() + (size_t)r * rb, H, &ef[(size_t)r * H]);
                    }
                }
                emb.kind = 1; emb.N = V; emb.K = H; emb.w = eb; tot_bytes += (uint64_t)V * H * 4;
            } else {
                load_mtl_matrix(dev, ts, "token_embd", V, H, emb, tot_bytes);
            }
            final_norm = load_vec_f32_mtl(dev, ts, "output_norm.weight", tot_bytes);
            if (ts.count("output.weight")) load_mtl_matrix(dev, ts, "output", V, H, head, tot_bytes);
            else tie = true;
            layers.resize(L);
            for (uint32_t li = 0; li < L; ++li) {
                auto& ly = layers[li]; ly.rope_theta = theta;
                std::string lp = "blk." + std::to_string(li);
                ly.in_norm   = load_vec_f32_mtl(dev, ts, lp + ".attn_norm.weight", tot_bytes);
                ly.post_norm = load_vec_f32_mtl(dev, ts, lp + ".ffn_norm.weight", tot_bytes);
                ly.q_norm    = load_vec_f32_mtl(dev, ts, lp + ".attn_q_norm.weight", tot_bytes);
                ly.k_norm    = load_vec_f32_mtl(dev, ts, lp + ".attn_k_norm.weight", tot_bytes);
                load_mtl_matrix(dev, ts, lp + ".attn_q", QH * HD, H, ly.q, tot_bytes);
                load_mtl_matrix(dev, ts, lp + ".attn_k", KVH * HD, H, ly.k, tot_bytes);
                load_mtl_matrix(dev, ts, lp + ".attn_v", KVH * HD, H, ly.v, tot_bytes);
                load_mtl_matrix(dev, ts, lp + ".attn_output", H, QH * HD, ly.o, tot_bytes);
                load_mtl_matrix(dev, ts, lp + ".ffn_gate", I, H, ly.gate, tot_bytes);
                load_mtl_matrix(dev, ts, lp + ".ffn_up",   I, H, ly.up, tot_bytes);
                load_mtl_matrix(dev, ts, lp + ".ffn_down", H, I, ly.down, tot_bytes);
                size_t kv_el = (size_t)max_seq * KVH * HD, kv_gr = (size_t)max_seq * KVH * gph;
                ly.k_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                ly.v_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                ly.k_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                ly.v_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                kv_bytes += 2 * (kv_el + kv_gr * 4);
            }
        } else {
            /* Parse config.json */
            FILE* cf = fopen((model_dir + "/config.json").c_str(), "rb");
            if (!cf) { fprintf(stderr, "Cannot open config.json\n"); return 1; }
            fseek(cf, 0, SEEK_END); long csz = ftell(cf); fseek(cf, 0, SEEK_SET);
            std::string ctxt(csz, '\0'); fread(ctxt.data(), 1, csz, cf); fclose(cf);
            JVal rcfg; JParser jp{ ctxt.data(), ctxt.size(), 0 };
            if (!jp.pval(rcfg)) { fprintf(stderr, "Bad config.json\n"); return 1; }
            const JVal* cfg = rcfg.get("text_config") ? rcfg.get("text_config")
                            : (rcfg.get("llm_config") ? rcfg.get("llm_config") : &rcfg);

            mt = cfg->string("model_type", rcfg.string("model_type", "llama"));
            std::string tmt = cfg->string("text_model_type", rcfg.string("text_model_type", ""));
            L = (uint32_t)cfg->i64("num_hidden_layers", 1);
            H = (uint32_t)cfg->i64("hidden_size", 1024);
            I = (uint32_t)cfg->i64("intermediate_size", cfg->i64("block_ff_dim", H * 4));
            QH = (uint32_t)cfg->i64("num_attention_heads", 16);
            KVH = (uint32_t)cfg->i64("num_key_value_heads", QH);
            HD = (uint32_t)cfg->i64("head_dim", H / QH);
            V = (uint32_t)cfg->i64("vocab_size", 32000);
            num_experts = (uint32_t)cfg->i64("num_experts", cfg->i64("num_local_experts", cfg->i64("n_routed_experts", 0)));
            top_k = (uint32_t)cfg->i64("num_experts_per_tok", 0);
            moe_norm_topk = cfg->boolean("norm_topk_prob", mt != "olmoe");
            num_loops = (uint32_t)std::max<int64_t>(1, cfg->i64("num_loops", 1));
            skip_loop_final_norm = cfg->boolean("skip_loop_final_norm", false);
            uint32_t num_dense_layers = (uint32_t)cfg->i64("num_dense_layers", cfg->i64("first_k_dense_replace", 0));
            uint32_t n_shared_experts = (uint32_t)cfg->i64("n_shared_experts", 0);
            routed_scaling_factor = (float)cfg->f64("routed_scaling_factor", 1.0);
            bool use_expert_bias = cfg->boolean("use_expert_bias", false) || (cfg->string("scoring_func", "softmax") == "sigmoid");
            bool is_lfm2 = (mt == "lfm2" || mt == "lfm2_moe");
            bool is_dsv2 = (mt == "deepseek_v2" || mt == "deepseek_v3");
            if (is_dsv2 || cfg->get("kv_lora_rank")) {
                mla_q_lora = (uint32_t)cfg->i64("q_lora_rank", 0);
                mla_kv_lora = (uint32_t)cfg->i64("kv_lora_rank", 512);
                mla_nope_dim = (uint32_t)cfg->i64("qk_nope_head_dim", 128);
                mla_pe_dim = (uint32_t)cfg->i64("qk_rope_head_dim", 64);
                mla_v_dim = (uint32_t)cfg->i64("v_head_dim", 128);
                HD = mla_nope_dim + mla_pe_dim;
                KVH = QH;
            }
            uint32_t prism_had_blk = 512u;
            if (FILE* hf = fopen((model_dir + "/hadamard.json").c_str(), "rb")) {
                fseek(hf, 0, SEEK_END); long hsz = ftell(hf); fseek(hf, 0, SEEK_SET);
                std::string htxt(hsz, '\0'); fread(htxt.data(), 1, hsz, hf); fclose(hf);
                JVal hc; JParser hjp{ htxt.data(), htxt.size(), 0 };
                if (hjp.pval(hc)) {
                    uint32_t hb = (uint32_t)hc.i64("prism.hadamard.block_size", hc.i64("block_size", 512));
                    if (hb >= 64u && hb <= 1024u) prism_had_blk = hb;
                }
            }
            uint32_t moe_inter = (uint32_t)cfg->i64("moe_intermediate_size", I);
            eps = (float)cfg->f64("rms_norm_eps", cfg->f64("norm_eps", 1e-5));
            theta = (float)cfg->f64("rope_theta", 10000.0);
            float prf = (float)cfg->f64("partial_rotary_factor", 1.0);
            const JVal* rs_obj = cfg->get("rope_scaling");
            if (!rs_obj || rs_obj->kind != JVal::Obj) rs_obj = cfg->get("rope_parameters");
            if (const JVal* rp = cfg->get("rope_parameters")) {
                theta = (float)rp->f64("rope_theta", theta);
                prf = (float)rp->f64("partial_rotary_factor", prf);
            }
            rope_dim = (mla_pe_dim > 0u) ? mla_pe_dim : (uint32_t)llround((double)HD * (double)prf);
            if (rope_dim == 0 || rope_dim > HD) rope_dim = HD;
            uint32_t half_r = rope_dim >> 1u;
            float base_rope_scale = 1.0f, base_rope_mscale = 1.0f;
            std::vector<float> custom_inv;
            if (rs_obj && rs_obj->kind == JVal::Obj) {
                std::string rtype = rs_obj->string("rope_type", rs_obj->string("type", ""));
                if (rtype == "linear") base_rope_scale = (float)rs_obj->f64("factor", 1.0);
                else if (rtype == "llama3") {
                    double factor = rs_obj->f64("factor", 8.0), low_f = rs_obj->f64("low_freq_factor", 1.0);
                    double high_f = rs_obj->f64("high_freq_factor", 4.0), orig = rs_obj->f64("original_max_position_embeddings", 8192.0);
                    double low_wl = orig / low_f, high_wl = orig / high_f;
                    custom_inv.resize(half_r);
                    for (uint32_t p = 0; p < half_r; ++p) {
                        double inv = pow((double)theta, -(double)(2u * p) / (double)rope_dim);
                        double wl = 2.0 * 3.14159265358979323846 / inv;
                        if (wl > low_wl) inv /= factor;
                        else if (wl >= high_wl && high_f != low_f) {
                            double sm = (orig / wl - low_f) / (high_f - low_f);
                            inv = (1.0 - sm) * (inv / factor) + sm * inv;
                        }
                        custom_inv[p] = (float)inv;
                    }
                } else if (rtype == "longrope" || rtype == "su") {
                    double orig = rs_obj->get("original_max_position_embeddings") ? rs_obj->f64("original_max_position_embeddings", 4096.0) : cfg->f64("original_max_position_embeddings", 4096.0);
                    double maxp = cfg->f64("max_position_embeddings", orig);
                    double factor = rs_obj->get("factor") ? rs_obj->f64("factor", maxp / orig) : (maxp / orig);
                    if (rs_obj->get("attention_factor")) base_rope_mscale = (float)rs_obj->f64("attention_factor", 1.0);
                    else if (factor > 1.0 && orig > 1.0) base_rope_mscale = (float)sqrt(1.0 + log(factor) / log(orig));
                    const JVal* farr = (max_seq > (uint32_t)orig && rs_obj->get("long_factor")) ? rs_obj->get("long_factor") : rs_obj->get("short_factor");
                    if (farr && farr->kind == JVal::Arr && farr->arr.size() == half_r) {
                        custom_inv.resize(half_r);
                        for (uint32_t p = 0; p < half_r; ++p) custom_inv[p] = (float)(pow((double)theta, -(double)(2u * p) / (double)rope_dim) / farr->arr[p].num);
                    }
                } else if (rtype == "yarn" || rtype == "deepseek_yarn") {
                    double factor = rs_obj->f64("factor", 40.0), orig = rs_obj->f64("original_max_position_embeddings", 4096.0);
                    double bfast = rs_obj->f64("beta_fast", 32.0), bslow = rs_obj->f64("beta_slow", 1.0);
                    double msc = rs_obj->f64("mscale", 1.0), msc_all = rs_obj->f64("mscale_all_dim", 0.0);
                    auto ym = [](double s, double m) { return (s <= 1.0 || m == 0.0) ? 1.0 : (0.1 * m * log(s) + 1.0); };
                    base_rope_mscale = (float)(ym(factor, msc) / ym(factor, msc_all));
                    if (msc_all > 0.0 && factor > 1.0) {
                        double sa = ym(factor, msc_all);
                        direct_attn_scale = (float)((1.0 / sqrt((double)HD)) * sa * sa);
                    }
                    auto cdim = [&](double nr) { return (double)rope_dim * log(orig / (nr * 2.0 * 3.14159265358979323846)) / (2.0 * log((double)theta)); };
                    double low = std::max(floor(cdim(bfast)), 0.0), high = std::min(ceil(cdim(bslow)), (double)(rope_dim - 1u));
                    if (high <= low) high = low + 0.001;
                    custom_inv.resize(half_r);
                    for (uint32_t p = 0; p < half_r; ++p) {
                        double ie = pow((double)theta, -(double)(2u * p) / (double)rope_dim);
                        double ramp = std::min(1.0, std::max(0.0, ((double)p - low) / (high - low)));
                        custom_inv[p] = (float)(ie * (1.0 - ramp) + (ie / factor) * ramp);
                    }
                }
            }
            local_theta = (float)cfg->f64("rope_local_base_freq", 10000.0);
            swa_win = (uint32_t)cfg->i64("sliding_window", 0);
            const JVal* lt_arr = cfg->get("layer_types");
            tie = cfg->boolean("tie_word_embeddings", rcfg.boolean("tie_word_embeddings", false));
            is_gemma = (mt == "gemma2" || mt == "gemma3" || mt == "gemma3_text");
            bool is_qwen35 = (mt == "qwen3_5" || mt == "qwen3_5_text" || mt == "qwen3_5_moe" ||
                              mt == "minicpmo" || tmt == "qwen3_5_text" || tmt == "qwen3_5_moe_text");
            bool is_qwen4 = (mt == "qwen4_moe" || mt == "qwen4_moe_text" || mt == "qwen4_exp" || mt == "qwen4_exp_text" || mt == "qwen4_vl");
            hc_count = (uint32_t)cfg->i64("hc_count", 0);
            hc_lowrank = (uint32_t)cfg->i64("hc_lowrank", 0);
            bool jang_plus1_applied = false;
            if (const JVal* jc = rcfg.get("jang_config")) {
                if (jc->string("norm_convention") == "runtime_plus1_applied") jang_plus1_applied = true;
            }
            if (!jang_plus1_applied) {
                if (FILE* jf = fopen((model_dir + "/jang_config.json").c_str(), "rb")) {
                    fseek(jf, 0, SEEK_END); long jsz = ftell(jf); fseek(jf, 0, SEEK_SET);
                    std::string jtxt(jsz, '\0'); fread(jtxt.data(), 1, jsz, jf); fclose(jf);
                    JVal jv; JParser jjp{ jtxt.data(), jtxt.size(), 0 };
                    if (jjp.pval(jv) && jv.string("norm_convention") == "runtime_plus1_applied") jang_plus1_applied = true;
                }
            }
            emb_scale = is_gemma ? sqrtf((float)H) : 1.0f;
            if (cfg->get("embedding_multiplier")) emb_scale = (float)cfg->f64("embedding_multiplier", emb_scale);
            if (cfg->get("attention_multiplier")) direct_attn_scale = (float)cfg->f64("attention_multiplier", 0.0);
            attn_scale_mult = (float)cfg->f64("qk_scale_factor", 1.0);
            if (is_gemma && cfg->get("query_pre_attn_scalar")) {
                attn_scale_mult = sqrtf((float)HD / (float)cfg->f64("query_pre_attn_scalar", HD));
            }
            attn_softcap = (float)cfg->f64("attn_logit_softcapping", 0.0);
            final_softcap = (float)cfg->f64("final_logit_softcapping", 0.0);
            output_mult = (float)cfg->f64("output_multiplier", 1.0);
            if (cfg->get("logits_scaling")) {
                double ls = cfg->f64("logits_scaling", 1.0);
                if (ls > 0.0) output_mult = (float)(1.0 / ls);
            }
            if (cfg->get("residual_multiplier")) residual_mult = (float)cfg->f64("residual_multiplier", 1.0);
            unit_off = (is_gemma || is_qwen35 || (is_qwen4 && !jang_plus1_applied)) ? 1u : 0u;
            gdn_z_sig = (is_qwen4 || cfg->string("output_gate_type", "") == "sigmoid") ? 1u : 0u;
            mlp_act = is_gemma ? 1u : 0u;

            /* Index safetensors shards */
            DIR* dp = opendir(model_dir.c_str());
            std::vector<std::string> shards;
            while (struct dirent* e = readdir(dp)) {
                std::string n = e->d_name;
                if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") shards.push_back(model_dir + "/" + n);
            }
            closedir(dp);
            std::sort(shards.begin(), shards.end());
            for (const auto& sp : shards) {
                FILE* f = fopen(sp.c_str(), "rb"); uint64_t hl = 0; fread(&hl, 8, 1, f);
                std::string ht(hl, '\0'); fread(ht.data(), 1, hl, f); fclose(f);
                JVal hv; JParser hp{ ht.data(), ht.size(), 0 }; hp.pval(hv);
                for (const auto& kv : hv.obj) {
                    if (kv.first == "__metadata__" || kv.second.kind != JVal::Obj) continue;
                    TensorInfo ti; ti.file = sp; ti.dtype = kv.second.string("dtype");
                    if (auto sh = kv.second.get("shape")) for (auto& x : sh->arr) ti.shape.push_back((uint64_t)llround(x.num));
                    if (auto of = kv.second.get("data_offsets")) {
                        uint64_t s0 = (uint64_t)llround(of->arr[0].num), s1 = (uint64_t)llround(of->arr[1].num);
                        ti.off = 8 + hl + s0; ti.len = s1 - s0;
                    }
                    ts[kv.first] = std::move(ti);
                }
            }

            std::string mpref = mtl_has_any(ts, "language_model.model.embed_tokens") ? "language_model.model."
                              : (mtl_has_any(ts, "model.language_model.embed_tokens") ? "model.language_model."
                              : (mtl_has_any(ts, "llm.model.embed_tokens") ? "llm.model."
                              : (mtl_has_any(ts, "language_model.embed_tokens") ? "language_model." : "model.")));
            std::string hpref = mtl_has_any(ts, "language_model.lm_head") ? "language_model."
                              : (mtl_has_any(ts, "llm.lm_head") ? "llm."
                              : (mtl_has_any(ts, "lm_head") ? "" : mpref));
            if (ple_mode == "auto" && hc_count > 0u) {
                uint64_t est_tot = 0, est_ple = 0;
                for (const auto& kv : ts) {
                    est_tot += kv.second.len;
                    if (kv.first.find(".ple.ngram_embedding.shards.") != std::string::npos) est_ple += kv.second.len;
                }
                if (est_ple > 0u) {
                    uint64_t ws_lim = (uint64_t)((double)[dev recommendedMaxWorkingSetSize] * 0.84);
                    engram_vram = (est_tot <= ws_lim);
                }
            }
            for (const char* pff : { "layers.0.feed_forward.w1.weight", "layers.0.feed_forward.gate_proj.weight", "layers.0.mlp.gate_proj.weight" }) {
                if (ts.count(mpref + pff)) {
                    const auto& fte = ts.at(mpref + pff);
                    if (fte.shape.size() == 2 && fte.shape[0] > 0 && fte.shape[1] > 1 && !ts.count(mpref + std::string(pff) + ".absmax")) {
                        I = (uint32_t)fte.shape[0]; break;
                    }
                }
            }
            load_mtl_matrix(dev, ts, mpref + "embed_tokens", V, H, emb, tot_bytes, 0u, false);
            final_norm = load_vec_f32_mtl(dev, ts, mpref + "norm.weight", tot_bytes);
            if (!final_norm) final_norm = load_vec_f32_mtl(dev, ts, mpref + "embedding_norm.weight", tot_bytes);
            if (!tie && mtl_has_any(ts, hpref + "lm_head")) load_mtl_matrix(dev, ts, hpref + "lm_head", V, H, head, tot_bytes, 0u, false);
            else tie = true;

            auto load_hc_block = [&](const std::string& hp, MetalHcBlock& hcb, bool has_inject) {
                if (!ts.count(hp + ".hc_norm.weight") || hc_count == 0u || hc_lowrank == 0u) return;
                hcb.norm = load_vec_f32_mtl(dev, ts, hp + ".hc_norm.weight", tot_bytes);
                uint32_t hd_hc = hc_count * H;
                if (mtl_has_any(ts, hp + ".input_mix_down_inject")) {
                    load_mtl_matrix(dev, ts, hp + ".input_mix_down_inject", hc_lowrank, hd_hc, hcb.down, tot_bytes, 0u, false);
                    if (has_inject) load_mtl_matrix(dev, ts, hp + ".input_mix_down_inject", hc_count, hd_hc, hcb.inject, tot_bytes, hc_lowrank, false);
                } else {
                    load_mtl_matrix(dev, ts, hp + ".input_mix_weight_down", hc_lowrank, hd_hc, hcb.down, tot_bytes, 0u, false);
                    if (has_inject) load_mtl_matrix(dev, ts, hp + ".block_inject_weight", hc_count, hd_hc, hcb.inject, tot_bytes, 0u, false);
                }
                load_mtl_matrix(dev, ts, hp + ".input_mix_weight_up", hd_hc, hc_lowrank, hcb.up, tot_bytes, 0u, false);
                hcb.active = (hcb.norm != nil && hcb.down.kind != 0 && hcb.up.kind != 0);
            };
            if (hc_count > 0u) load_hc_block(mpref + "hyper_connection_mixer", hc_final, false);

            if (is_qwen35 && ts.count(mpref + "layers.0.input_layernorm.weight")) {
                const auto& ne = ts.at(mpref + "layers.0.input_layernorm.weight");
                std::vector<uint8_t> rn(ne.len);
                if (!ne.shape.empty() && g_mtl_fds.read_at(ne.file, ne.off, rn.data(), rn.size())) {
                    size_t cnt = (size_t)ne.shape[0];
                    double s = 0.0;
                    for (size_t i = 0; i < cnt; ++i) s += (double)mtl_elem_to_f32(rn.data(), ne.dtype, i);
                    unit_off = ((s / (double)cnt) <= 0.85) ? 1u : 0u;
                }
            }

            id<MTLBuffer> shared_rope_inv = nil;
            if (!custom_inv.empty()) {
                shared_rope_inv = [dev newBufferWithBytes:custom_inv.data() length:custom_inv.size() * 4 options:MTLResourceStorageModeShared];
                tot_bytes += custom_inv.size() * 4;
            }

            gph = HD >> 5u;
            auto load_one_layer = [&](const std::string& lp, uint32_t li, MetalLayer& ly, bool is_mtp_ly) {
                ly.rope_theta = theta; ly.rope_scale = base_rope_scale; ly.rope_mscale = base_rope_mscale;
                if (is_mtp_ly) {
                    if (auto mc = cfg->get("mtp")) {
                        float mt = (float)mc->f64("rope_theta", (double)theta);
                        if (mt > 0.0f) ly.rope_theta = mt;
                    }
                }
                std::string ltype = is_mtp_ly ? "full_attention" : ((lt_arr && li < lt_arr->arr.size()) ? lt_arr->arr[li].str : "");
                if (ltype == "conv" || mtl_has_any(ts, lp + ".conv.in_proj")) ly.kind = 2;
                else if (ltype == "linear_attention" || mtl_has_any(ts, lp + ".linear_attn.in_proj_qkv")) ly.kind = 1;
                else if (mla_kv_lora > 0u && mtl_has_any(ts, lp + ".self_attn.kv_a_proj_with_mqa")) ly.kind = 3;
                else if (!is_mtp_ly && (ltype == "sliding_attention" || (is_gemma && ltype.empty() && ((li + 1u) % 6u != 0u)))) {
                    ly.window = swa_win;
                    if (is_gemma) ly.rope_theta = local_theta;
                }
                if ((ly.kind == 0 || ly.kind == 3) && shared_rope_inv && !(is_gemma && ly.window > 0) &&
                    (!is_mtp_ly || fabsf(ly.rope_theta - theta) < 1e-3f)) ly.rope_inv = shared_rope_inv;

                ly.in_norm   = load_vec_f32_mtl(dev, ts, lp + ".input_layernorm.weight", tot_bytes);
                if (!ly.in_norm) ly.in_norm = load_vec_f32_mtl(dev, ts, lp + ".operator_norm.weight", tot_bytes);
                ly.post_norm = load_vec_f32_mtl(dev, ts, lp + ".post_attention_layernorm.weight", tot_bytes);
                if (!ly.post_norm) ly.post_norm = load_vec_f32_mtl(dev, ts, lp + ".ffn_norm.weight", tot_bytes);
                ly.pre_ff    = load_vec_f32_mtl(dev, ts, lp + ".pre_feedforward_layernorm.weight", tot_bytes);
                ly.post_ff   = load_vec_f32_mtl(dev, ts, lp + ".post_feedforward_layernorm.weight", tot_bytes);
                if (hc_count > 0u) {
                    load_hc_block(lp + ".attn_hyper_connection", ly.hc_attn, true);
                    load_hc_block(lp + ".mlp_hyper_connection",  ly.hc_mlp,  true);
                }
                /* Qwen4 PLE (Per-Layer N-Gram Embedding — Dual-Mode F_NOCACHE SSD vs Resident VRAM!) */
                std::string pp = lp + ".ple";
                if (hc_count > 0u && mtl_has_any(ts, pp + ".key_proj") && mtl_has_any(ts, pp + ".value_proj")) {
                    auto& pl = ly.ple;
                    pl.ngram_size = (uint32_t)cfg->i64("ngram_size", 3);
                    pl.heads_per_ngram = (uint32_t)cfg->i64("heads_per_ngram", 8);
                    pl.ple_dim = (uint32_t)cfg->i64("ple_embed_dim", H);
                    pl.conv_k = (uint32_t)cfg->i64("ple_conv_kernel_size", 4);
                    pl.eos_id = (int32_t)cfg->i64("ple_eos_token_id", cfg->i64("eos_token_id", 248044));
                    pl.hist_prev2 = pl.eos_id; pl.hist_prev1 = pl.eos_id;
                    auto rd_i64_vec = [&](const std::string& tname, std::vector<int64_t>& dst) {
                        auto it = ts.find(tname);
                        if (it == ts.end() || it->second.dtype != "I64") return;
                        dst.resize(it->second.len / 8);
                        g_mtl_fds.read_at(it->second.file, it->second.off, dst.data(), it->second.len);
                    };
                    rd_i64_vec(pp + ".layer_multipliers", pl.mults);
                    rd_i64_vec(pp + ".ngram_heads_offsets", pl.offsets);
                    if (pl.offsets.empty()) rd_i64_vec(pp + ".head_offsets", pl.offsets);
                    rd_i64_vec(pp + ".ngram_heads_vocab_sizes", pl.sizes);
                    if (pl.sizes.empty()) rd_i64_vec(pp + ".head_vocab_sizes", pl.sizes);
                    load_mtl_matrix(dev, ts, pp + ".key_proj",   hc_count * H, pl.ple_dim, pl.key_proj, tot_bytes, 0u, false);
                    load_mtl_matrix(dev, ts, pp + ".value_proj", H,            pl.ple_dim, pl.val_proj, tot_bytes, 0u, false);
                    pl.norm_key   = load_vec_f32_mtl(dev, ts, pp + ".norm_key.weight", tot_bytes);
                    pl.norm_query = load_vec_f32_mtl(dev, ts, pp + ".norm_query.weight", tot_bytes);
                    pl.norm_conv  = load_vec_f32_mtl(dev, ts, pp + ".norm_conv.weight", tot_bytes);
                    pl.conv_w     = load_vec_f32_mtl(dev, ts, ts.count(pp + ".conv1d_weight") ? (pp + ".conv1d_weight") : (pp + ".conv1d.weight"), tot_bytes);
                    size_t c_hist = (size_t)(pl.conv_k - 1u) * pl.ngram_size * hc_count * H * 4;
                    pl.conv_st = [dev newBufferWithLength:c_hist options:MTLResourceStorageModeShared];
                    memset([pl.conv_st contents], 0, c_hist);
                    for (uint32_t si = 0; ; ++si) {
                        std::string sp = pp + ".ngram_embedding.shards." + std::to_string(si);
                        if (!ts.count(sp + ".weight")) break;
                        MetalPleShard psh;
                        psh.w = ts.at(sp + ".weight");
                        if (ts.count(sp + ".scales")) psh.s = ts.at(sp + ".scales");
                        if (ts.count(sp + ".biases")) psh.b = ts.at(sp + ".biases");
                        psh.rows = psh.w.shape.empty() ? 0u : (uint32_t)psh.w.shape[0];
                        if (engram_vram) {
                            psh.res_w = load_mtl_buf_nocache(dev, psh.w, tot_bytes);
                            if (psh.s.len) psh.res_s = load_mtl_buf_nocache(dev, psh.s, tot_bytes);
                            if (psh.b.len) psh.res_b = load_mtl_buf_nocache(dev, psh.b, tot_bytes);
                        } else {
                            ple_ssd_bytes += psh.w.len + psh.s.len + psh.b.len;
                        }
                        pl.shards.push_back(std::move(psh));
                    }
                    pl.active = (!pl.shards.empty() && !pl.mults.empty() && !pl.sizes.empty() && pl.conv_w != nil);
                    pl.vram_all_ready = pl.active;
                    for (const auto& psh : pl.shards) if (!psh.res_w) { pl.vram_all_ready = false; break; }
                }
                if (ly.kind == 2) {
                    ly.sc_k = (uint32_t)cfg->i64("conv_L_cache", 3);
                    load_mtl_matrix(dev, ts, lp + ".conv.in_proj", 3u * H, H, ly.sc_in, tot_bytes);
                    load_mtl_matrix(dev, ts, lp + ".conv.out_proj", H, H, ly.sc_out, tot_bytes);
                    ly.sc_w = load_vec_f32_mtl(dev, ts, lp + ".conv.conv.weight", tot_bytes);
                    ly.sc_st = [dev newBufferWithLength:(size_t)H * (ly.sc_k - 1u) * 4 options:MTLResourceStorageModeShared];
                    memset([ly.sc_st contents], 0, (size_t)H * (ly.sc_k - 1u) * 4);
                } else if (ly.kind == 1) {
                    ly.gdn_hk = (uint32_t)cfg->i64("linear_num_key_heads", 16);
                    ly.gdn_hv = (uint32_t)cfg->i64("linear_num_value_heads", 16);
                    ly.gdn_dk = (uint32_t)cfg->i64("linear_key_head_dim", 128);
                    ly.gdn_dv = (uint32_t)cfg->i64("linear_value_head_dim", 128);
                    ly.gdn_ck = (uint32_t)cfg->i64("linear_conv_kernel_dim", 4);
                    uint32_t cdim = ly.gdn_hk * ly.gdn_dk * 2u + ly.gdn_hv * ly.gdn_dv;
                    uint32_t vdim = ly.gdn_hv * ly.gdn_dv;
                    std::string gp = lp + ".linear_attn";
                    load_mtl_matrix(dev, ts, gp + ".in_proj_qkv", cdim, H, ly.gdn_qkv, tot_bytes);
                    load_mtl_matrix(dev, ts, gp + ".in_proj_z",   vdim, H, ly.gdn_z, tot_bytes);
                    load_mtl_matrix(dev, ts, gp + ".in_proj_a",   ly.gdn_hv, H, ly.gdn_a, tot_bytes);
                    load_mtl_matrix(dev, ts, gp + ".in_proj_b",   ly.gdn_hv, H, ly.gdn_b, tot_bytes);
                    load_mtl_matrix(dev, ts, gp + ".out_proj",    H, vdim, ly.gdn_out, tot_bytes);
                    ly.gdn_cw   = load_vec_f32_mtl(dev, ts, gp + ".conv1d.weight", tot_bytes);
                    ly.gdn_alog = load_vec_f32_mtl(dev, ts, gp + ".A_log", tot_bytes);
                    ly.gdn_dtb  = load_vec_f32_mtl(dev, ts, gp + ".dt_bias", tot_bytes);
                    ly.gdn_nw   = load_vec_f32_mtl(dev, ts, gp + ".norm.weight", tot_bytes);
                    ly.gdn_cst  = [dev newBufferWithLength:(size_t)cdim * (ly.gdn_ck - 1u) * 4 options:MTLResourceStorageModeShared];
                    ly.gdn_sst  = [dev newBufferWithLength:(size_t)ly.gdn_hv * ly.gdn_dk * ly.gdn_dv * 4 options:MTLResourceStorageModeShared];
                    memset([ly.gdn_cst contents], 0, (size_t)cdim * (ly.gdn_ck - 1u) * 4);
                    memset([ly.gdn_sst contents], 0, (size_t)ly.gdn_hv * ly.gdn_dk * ly.gdn_dv * 4);
                } else if (ly.kind == 3) {
                    std::string ap = lp + ".self_attn";
                    uint32_t q_dim = QH * HD;
                    if (mla_q_lora > 0u && mtl_has_any(ts, ap + ".q_a_proj")) {
                        load_mtl_matrix(dev, ts, ap + ".q_a_proj", mla_q_lora, H, ly.q_a, tot_bytes);
                        ly.q_a_norm = load_vec_f32_mtl(dev, ts, ap + ".q_a_layernorm.weight", tot_bytes);
                        load_mtl_matrix(dev, ts, ap + ".q_b_proj", q_dim, mla_q_lora, ly.q_b, tot_bytes);
                    } else {
                        load_mtl_matrix(dev, ts, ap + ".q_proj", q_dim, H, ly.q, tot_bytes);
                    }
                    load_mtl_matrix(dev, ts, ap + ".kv_a_proj_with_mqa", mla_kv_lora + mla_pe_dim, H, ly.kv_a, tot_bytes);
                    ly.kv_a_norm = load_vec_f32_mtl(dev, ts, ap + ".kv_a_layernorm.weight", tot_bytes);
                    load_mtl_matrix(dev, ts, ap + ".kv_b_proj", QH * (mla_nope_dim + mla_v_dim), mla_kv_lora, ly.kv_b, tot_bytes);
                    load_mtl_matrix(dev, ts, ap + ".o_proj", H, QH * mla_v_dim, ly.o, tot_bytes);
                    size_t kv_el = (size_t)num_loops * max_seq * KVH * HD, kv_gr = (size_t)num_loops * max_seq * KVH * gph;
                    ly.k_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                    ly.v_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                    ly.k_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                    ly.v_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                    kv_bytes += 2 * (kv_el + kv_gr * 4);
                } else {
                    uint32_t qn_len = 0;
                    ly.q_norm = load_vec_f32_mtl(dev, ts, lp + ".self_attn.q_norm.weight", tot_bytes, &qn_len);
                    if (!ly.q_norm) ly.q_norm = load_vec_f32_mtl(dev, ts, lp + ".self_attn.q_layernorm.weight", tot_bytes, &qn_len);
                    ly.k_norm = load_vec_f32_mtl(dev, ts, lp + ".self_attn.k_norm.weight", tot_bytes);
                    if (!ly.k_norm) ly.k_norm = load_vec_f32_mtl(dev, ts, lp + ".self_attn.k_layernorm.weight", tot_bytes);
                    if (qn_len > HD && qn_len == QH * HD) ly.qk_norm_full = true;

                    uint32_t q_dim = QH * HD, kv_dim = KVH * HD;
                    if (mtl_has_any(ts, lp + ".self_attn.qkv_proj")) {
                        load_mtl_matrix(dev, ts, lp + ".self_attn.qkv_proj", q_dim,  H, ly.q, tot_bytes, 0u);
                        load_mtl_matrix(dev, ts, lp + ".self_attn.qkv_proj", kv_dim, H, ly.k, tot_bytes, q_dim);
                        load_mtl_matrix(dev, ts, lp + ".self_attn.qkv_proj", kv_dim, H, ly.v, tot_bytes, q_dim + kv_dim);
                    } else {
                        auto qit = ts.find(lp + ".self_attn.q_proj.weight");
                        uint32_t q_rows = (qit != ts.end() && qit->second.shape.size() == 2 && qit->second.shape[1] > 1 &&
                                           !ts.count(lp + ".self_attn.q_proj.weight.absmax"))
                                          ? (uint32_t)qit->second.shape[0] : q_dim;
                        if (q_rows == 2u * q_dim) ly.fused_q_gate = true;
                        load_mtl_matrix(dev, ts, lp + ".self_attn.q_proj", q_rows, H, ly.q, tot_bytes);
                        load_mtl_matrix(dev, ts, lp + ".self_attn.k_proj", kv_dim, H, ly.k, tot_bytes);
                        load_mtl_matrix(dev, ts, lp + ".self_attn.v_proj", kv_dim, H, ly.v, tot_bytes);
                    }
                    std::string oname = mtl_has_any(ts, lp + ".self_attn.o_proj") ? (lp + ".self_attn.o_proj") : (lp + ".self_attn.out_proj");
                    load_mtl_matrix(dev, ts, oname, H, q_dim, ly.o, tot_bytes);
                    size_t kv_el = (size_t)num_loops * max_seq * KVH * HD, kv_gr = (size_t)num_loops * max_seq * KVH * gph;
                    ly.k_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                    ly.v_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                    ly.k_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                    ly.v_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                    kv_bytes += 2 * (kv_el + kv_gr * 4);
                }

                std::string mp = (mtl_has_any(ts, lp + ".feed_forward.w1") || mtl_has_any(ts, lp + ".feed_forward.gate_proj") || mtl_has_any(ts, lp + ".feed_forward.gate"))
                                 ? (lp + ".feed_forward") : (lp + ".mlp");
                std::string alt_sw = is_mtp_ly ? "" : ("model.layers." + std::to_string(li) + ".mlp.switch_mlp");
                std::string sw_pref = mtl_has_any(ts, mp + ".switch_mlp.gate_proj") ? (mp + ".switch_mlp")
                                    : ((!alt_sw.empty() && mtl_has_any(ts, alt_sw + ".gate_proj")) ? alt_sw : "");
                bool layer_moe = (num_experts > 0) && (is_mtp_ly || li >= num_dense_layers) && mtl_has_any(ts, mp + ".gate") &&
                                 (!sw_pref.empty() || mtl_has_any(ts, mp + ".experts.0.gate_proj") || mtl_has_any(ts, mp + ".experts.0.w1"));
                if (layer_moe) {
                    ly.is_moe = true;
                    ly.moe_inter = moe_inter;
                    load_mtl_matrix(dev, ts, mp + ".gate", num_experts, H, ly.moe_router, tot_bytes);
                    /* Dequantize quantized/F16 router -> BF16 once at load time! */
                    if (ly.moe_router.kind == 4) {
                        id<MTLBuffer> rbf = [dev newBufferWithLength:(size_t)num_experts * H * 2 options:MTLResourceStorageModeShared];
                        uint16_t* dst = (uint16_t*)[rbf contents];
                        const uint32_t* rw = (const uint32_t*)[ly.moe_router.w contents];
                        const uint16_t* rs = (const uint16_t*)[ly.moe_router.s contents];
                        const uint16_t* rb = (const uint16_t*)[ly.moe_router.b contents];
                        uint32_t gpr = H / ly.moe_router.gs, mask = (1u << ly.moe_router.bits) - 1u;
                        for (uint32_t e = 0; e < num_experts; ++e) {
                            const uint32_t* wr = rw + (size_t)e * ly.moe_router.wpr;
                            for (uint32_t c = 0; c < H; ++c) {
                                uint32_t bit = c * ly.moe_router.bits, wi = bit >> 5u, sh = bit & 31u;
                                uint32_t q = wr[wi] >> sh; if (sh + ly.moe_router.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                                float sc = mtl_elem_to_f32((const uint8_t*)rs, "BF16", (size_t)e * gpr + c / ly.moe_router.gs);
                                float bi = mtl_elem_to_f32((const uint8_t*)rb, "BF16", (size_t)e * gpr + c / ly.moe_router.gs);
                                dst[(size_t)e * H + c] = mtl_f32_to_bf16((float)(q & mask) * sc + bi);
                            }
                        }
                        ly.moe_router.kind = 2; ly.moe_router.w = rbf; ly.moe_router.s = nil; ly.moe_router.b = nil;
                    } else if (ly.moe_router.kind == 3) {
                        uint16_t* p = (uint16_t*)[ly.moe_router.w contents];
                        for (size_t i = 0; i < (size_t)num_experts * H; ++i) p[i] = mtl_f32_to_bf16(mtl_elem_to_f32((const uint8_t*)p, "F16", i));
                        ly.moe_router.kind = 2;
                    } else if (ly.moe_router.kind == 11) {
                        id<MTLBuffer> rbf = [dev newBufferWithLength:(size_t)num_experts * H * 2 options:MTLResourceStorageModeShared];
                        uint16_t* dst = (uint16_t*)[rbf contents];
                        const uint8_t* rw = (const uint8_t*)[ly.moe_router.w contents];
                        const float* rs = (const float*)[ly.moe_router.s contents];
                        uint32_t bn = ly.moe_router.bits ? ly.moe_router.bits : 1u;
                        uint32_t bk = ly.moe_router.gs ? ly.moe_router.gs : H;
                        uint32_t sk = (H + bk - 1u) / bk;
                        for (uint32_t e = 0; e < num_experts; ++e) {
                            for (uint32_t c = 0; c < H; ++c) {
                                float v = mtl_fp8_e4m3_to_f32(rw[(size_t)e * H + c]) * rs[(size_t)(e / bn) * sk + (c / bk)];
                                dst[(size_t)e * H + c] = mtl_f32_to_bf16(v);
                            }
                        }
                        ly.moe_router.kind = 2; ly.moe_router.w = rbf; ly.moe_router.s = nil; ly.moe_router.b = nil;
                    } else if (ly.moe_router.kind == 17) {
                        id<MTLBuffer> rbf = [dev newBufferWithLength:(size_t)num_experts * H * 2 options:MTLResourceStorageModeShared];
                        uint16_t* dst = (uint16_t*)[rbf contents];
                        const uint32_t* rw = (const uint32_t*)[ly.moe_router.w contents];
                        const uint8_t* rs = (const uint8_t*)[ly.moe_router.s contents];
                        bool is_nv = (ly.moe_router.bits != 0u);
                        uint32_t gs = is_nv ? 16u : 32u, gpr = H / gs, wpr = H >> 3u;
                        for (uint32_t e = 0; e < num_experts; ++e) {
                            const uint32_t* wr = rw + (size_t)e * wpr;
                            for (uint32_t c = 0; c < H; ++c) {
                                uint32_t nib = (wr[c >> 3u] >> ((c & 7u) * 4u)) & 0xFu;
                                uint8_t sb = rs[(size_t)e * gpr + (c / gs)];
                                float sc = (is_nv ? mtl_fp8_e4m3_to_f32(sb) : mtl_ue8m0_to_f32(sb)) * ly.moe_router.global_mult;
                                dst[(size_t)e * H + c] = mtl_f32_to_bf16(mtl_fp4_e2m1_to_f32(nib) * sc);
                            }
                        }
                        ly.moe_router.kind = 2; ly.moe_router.w = rbf; ly.moe_router.s = nil; ly.moe_router.b = nil;
                    } else if (ly.moe_router.kind == 18) {
                        id<MTLBuffer> rbf = [dev newBufferWithLength:(size_t)num_experts * H * 2 options:MTLResourceStorageModeShared];
                        uint16_t* dst = (uint16_t*)[rbf contents];
                        const uint32_t* rw = (const uint32_t*)[ly.moe_router.w contents];
                        const uint8_t* rs = (const uint8_t*)[ly.moe_router.s contents];
                        const float* lut = (const float*)[ly.moe_router.b contents];
                        uint32_t gs = ly.moe_router.gs ? ly.moe_router.gs : 64u, gpr = H / gs, wpr = H >> 3u;
                        for (uint32_t e = 0; e < num_experts; ++e) {
                            const uint32_t* wr = rw + (size_t)e * wpr;
                            for (uint32_t c = 0; c < H; ++c) {
                                uint32_t nib = (wr[c >> 3u] >> ((c & 7u) * 4u)) & 0xFu;
                                float sc = mtl_elem_to_f32(rs, "BF16", (size_t)e * gpr + (c / gs));
                                dst[(size_t)e * H + c] = mtl_f32_to_bf16(lut[nib] * sc);
                            }
                        }
                        ly.moe_router.kind = 2; ly.moe_router.w = rbf; ly.moe_router.s = nil; ly.moe_router.b = nil;
                    } else if (ly.moe_router.kind == 22) {
                        id<MTLBuffer> rbf = [dev newBufferWithLength:(size_t)num_experts * H * 2 options:MTLResourceStorageModeShared];
                        uint16_t* dst = (uint16_t*)[rbf contents];
                        const uint8_t* rw = (const uint8_t*)[ly.moe_router.w contents];
                        const uint8_t* rs = (const uint8_t*)[ly.moe_router.s contents];
                        uint32_t gpr = H >> 5u;
                        for (uint32_t e = 0; e < num_experts; ++e) {
                            for (uint32_t c = 0; c < H; ++c) {
                                float sc = mtl_ue8m0_to_f32(rs[(size_t)e * gpr + (c >> 5u)]);
                                dst[(size_t)e * H + c] = mtl_f32_to_bf16(mtl_fp8_e4m3_to_f32(rw[(size_t)e * H + c]) * sc);
                            }
                        }
                        ly.moe_router.kind = 2; ly.moe_router.w = rbf; ly.moe_router.s = nil; ly.moe_router.b = nil;
                    } else if (ly.moe_router.kind == 5 || ly.moe_router.kind == 7) {
                        id<MTLBuffer> rbf = [dev newBufferWithLength:(size_t)num_experts * H * 2 options:MTLResourceStorageModeShared];
                        uint16_t* dst = (uint16_t*)[rbf contents];
                        const uint8_t* rw = (const uint8_t*)[ly.moe_router.w contents];
                        uint32_t bpr = H >> 5u, bsz = (ly.moe_router.kind == 7) ? 34u : 18u;
                        for (uint32_t e = 0; e < num_experts; ++e) {
                            for (uint32_t blk = 0; blk < bpr; ++blk) {
                                const uint8_t* bp = rw + ((size_t)e * bpr + blk) * bsz;
                                float d = mtl_elem_to_f32(bp, "F16", 0);
                                if (ly.moe_router.kind == 7) {
                                    for (uint32_t j = 0; j < 32u; ++j) dst[(size_t)e * H + blk * 32u + j] = mtl_f32_to_bf16(d * (float)(int8_t)bp[2u + j]);
                                } else {
                                    for (uint32_t j = 0; j < 16u; ++j) {
                                        uint8_t byte = bp[2u + j];
                                        dst[(size_t)e * H + blk * 32u + j]       = mtl_f32_to_bf16(d * (float)((int)(byte & 15u) - 8));
                                        dst[(size_t)e * H + blk * 32u + 16u + j] = mtl_f32_to_bf16(d * (float)((int)(byte >> 4u) - 8));
                                    }
                                }
                            }
                        }
                        ly.moe_router.kind = 2; ly.moe_router.w = rbf; ly.moe_router.s = nil; ly.moe_router.b = nil;
                    }
                    ly.expert_bias = load_vec_f32_mtl(dev, ts, mp + ".expert_bias", tot_bytes);
                    if (!ly.expert_bias) ly.expert_bias = load_vec_f32_mtl(dev, ts, mp + ".gate.expert_bias", tot_bytes);
                    if (!ly.expert_bias) ly.expert_bias = load_vec_f32_mtl(dev, ts, mp + ".gate.e_score_correction_bias", tot_bytes);
                    ly.moe_use_sigmoid = use_expert_bias || (ly.expert_bias != nil) || is_lfm2;
                    std::string sh_pref = mtl_has_any(ts, mp + ".shared_experts.gate_proj") ? (mp + ".shared_experts")
                                        : (mtl_has_any(ts, mp + ".shared_expert.gate_proj") ? (mp + ".shared_expert") : "");
                    if (!sh_pref.empty()) {
                        uint32_t sh_inter = (uint32_t)cfg->i64("shared_expert_intermediate_size", (n_shared_experts > 0u) ? (moe_inter * n_shared_experts) : moe_inter);
                        if (ts.count(sh_pref + ".gate_proj.weight") && !ts.at(sh_pref + ".gate_proj.weight").shape.empty()) {
                            sh_inter = (uint32_t)ts.at(sh_pref + ".gate_proj.weight").shape[0];
                        }
                        ly.has_shared_expert = true;
                        load_mtl_matrix(dev, ts, sh_pref + ".gate_proj", sh_inter, H, ly.shared_gate, tot_bytes, 0u, false);
                        load_mtl_matrix(dev, ts, sh_pref + ".up_proj",   sh_inter, H, ly.shared_up,   tot_bytes, 0u, false);
                        load_mtl_matrix(dev, ts, sh_pref + ".down_proj", H, sh_inter, ly.shared_down, tot_bytes, 0u, false);
                        if (mtl_has_any(ts, mp + ".shared_expert_gate")) {
                            load_mtl_matrix(dev, ts, mp + ".shared_expert_gate", 1u, H, ly.shared_expert_gate, tot_bytes, 0u, false);
                            ly.has_shared_expert_gate = (ly.shared_expert_gate.kind != 0);
                        }
                    }

                    auto load_sw3d = [&](const std::string& sp, uint32_t eN, uint32_t eK, __strong id<MTLBuffer>& oq, __strong id<MTLBuffer>& os, __strong id<MTLBuffer>& ob, uint32_t& obits, uint32_t& ogs, uint32_t& owpr) {
                        const auto& tw = ts.at(sp + ".weight"); const auto& ts_ = ts.at(sp + ".scales"); const auto& tb = ts.at(sp + ".biases");
                        owpr = (uint32_t)tw.shape[2]; uint32_t gpr = (uint32_t)ts_.shape[2];
                        obits = (owpr * 32u) / eK; ogs = eK / gpr;
                        oq = load_mtl_buf_nocache(dev, tw, tot_bytes);
                        size_t sc_cnt = (size_t)num_experts * eN * gpr;
                        if (ts_.dtype == "BF16" && tb.dtype == "BF16") {
                            os = load_mtl_buf_nocache(dev, ts_, tot_bytes); ob = load_mtl_buf_nocache(dev, tb, tot_bytes);
                        } else {
                            os = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
                            ob = [dev newBufferWithLength:sc_cnt * 2 options:MTLResourceStorageModeShared];
                            std::vector<uint8_t> rs(ts_.len), rb(tb.len);
                            g_mtl_fds.read_at(ts_.file, ts_.off, rs.data(), ts_.len);
                            g_mtl_fds.read_at(tb.file, tb.off, rb.data(), tb.len);
                            uint16_t* ds = (uint16_t*)[os contents]; uint16_t* db = (uint16_t*)[ob contents];
                            for (size_t i = 0; i < sc_cnt; ++i) {
                                ds[i] = mtl_f32_to_bf16(mtl_elem_to_f32(rs.data(), ts_.dtype, i));
                                db[i] = mtl_f32_to_bf16(mtl_elem_to_f32(rb.data(), tb.dtype, i));
                            }
                            tot_bytes += sc_cnt * 4;
                        }
                    };

                    if (!sw_pref.empty() && ts.count(sw_pref + ".gate_proj.jt_packed")) {
                        const auto& gp_t = ts.at(sw_pref + ".gate_proj.jt_packed");
                        ly.moe_gu_wpr = (uint32_t)gp_t.shape[2];
                        be_jangt_resolve_rate(H, ly.moe_gu_wpr, &ly.moe_jt_p);
                        ly.moe_gq   = load_mtl_buf_nocache(dev, gp_t, tot_bytes);
                        ly.moe_gs_b = load_vec_f32_mtl(dev, ts, sw_pref + ".gate_proj.jt_scale", tot_bytes);
                        ly.moe_g_su = load_vec_f32_mtl(dev, ts, sw_pref + ".gate_proj.jt_su", tot_bytes);
                        ly.moe_uq   = load_mtl_buf_nocache(dev, ts.at(sw_pref + ".up_proj.jt_packed"), tot_bytes);
                        ly.moe_us_b = load_vec_f32_mtl(dev, ts, sw_pref + ".up_proj.jt_scale", tot_bytes);
                        ly.moe_u_su = load_vec_f32_mtl(dev, ts, sw_pref + ".up_proj.jt_su", tot_bytes);
                        if (ts.count(sw_pref + ".gate_proj.jt_ocol") && ts.count(sw_pref + ".gate_proj.jt_wout")) {
                            const auto& goc = ts.at(sw_pref + ".gate_proj.jt_ocol");
                            ly.moe_jt_ocol_n = (goc.shape.size() >= 2) ? (uint32_t)goc.shape[1] : 1u;
                            ly.moe_g_ocol = load_mtl_buf_nocache(dev, goc, tot_bytes);
                            ly.moe_gb     = load_mtl_buf_nocache(dev, ts.at(sw_pref + ".gate_proj.jt_wout"), tot_bytes);
                            ly.moe_u_ocol = load_mtl_buf_nocache(dev, ts.at(sw_pref + ".up_proj.jt_ocol"), tot_bytes);
                            ly.moe_ub     = load_mtl_buf_nocache(dev, ts.at(sw_pref + ".up_proj.jt_wout"), tot_bytes);
                            bool all_neg = true;
                            const int32_t* gop = (const int32_t*)[ly.moe_g_ocol contents];
                            const int32_t* uop = (const int32_t*)[ly.moe_u_ocol contents];
                            size_t n_oc = (size_t)num_experts * ly.moe_jt_ocol_n;
                            for (size_t oi = 0; oi < n_oc; ++oi) {
                                if (gop[oi] >= 0 || uop[oi] >= 0) { all_neg = false; break; }
                            }
                            ly.moe_jt_no_ocol = all_neg;
                        } else {
                            ly.moe_jt_no_ocol = true;
                        }
                        if (ly.moe_g_su && ly.moe_u_su && [ly.moe_g_su length] == [ly.moe_u_su length]) {
                            ly.moe_jt_same_su = (memcmp([ly.moe_g_su contents], [ly.moe_u_su contents], [ly.moe_g_su length]) == 0);
                        }
                        ly.moe_kind = 21;
                        if (ts.count(sw_pref + ".down_proj.tq2_packed")) {
                            const auto& dp_t = ts.at(sw_pref + ".down_proj.tq2_packed");
                            const auto& ds_t = ts.at(sw_pref + ".down_proj.tq2_scales");
                            ly.moe_dn_wpr = (uint32_t)dp_t.shape[2];
                            ly.moe_dn_bits = (ly.moe_dn_wpr * 32u) / moe_inter;
                            ly.moe_dq = load_mtl_buf_nocache(dev, dp_t, tot_bytes);
                            if (ds_t.dtype == "F16") ly.moe_ds_b = load_mtl_buf_nocache(dev, ds_t, tot_bytes);
                            else {
                                size_t nsc = (size_t)num_experts * H;
                                ly.moe_ds_b = [dev newBufferWithLength:nsc * 2 options:MTLResourceStorageModeShared];
                                std::vector<uint8_t> rs(ds_t.len); g_mtl_fds.read_at(ds_t.file, ds_t.off, rs.data(), ds_t.len);
                                __fp16* d16 = (__fp16*)[ly.moe_ds_b contents];
                                for (size_t i = 0; i < nsc; ++i) d16[i] = (__fp16)mtl_elem_to_f32(rs.data(), ds_t.dtype, i);
                                tot_bytes += nsc * 2;
                            }
                            ly.moe_dn_kind = 20;
                        } else if (ts.count(sw_pref + ".down_proj.weight") && ts.count(sw_pref + ".down_proj.scales")) {
                            load_sw3d(sw_pref + ".down_proj", H, moe_inter, ly.moe_dq, ly.moe_ds_b, ly.moe_db, ly.moe_dn_bits, ly.moe_dn_gs, ly.moe_dn_wpr);
                            ly.moe_dn_kind = 4;
                        }
                    } else if (!sw_pref.empty() && ts.count(sw_pref + ".gate_proj.tq2_packed")) {
                        auto load_tq3d = [&](const std::string& sp, uint32_t eN, uint32_t eK, __strong id<MTLBuffer>& oq, __strong id<MTLBuffer>& os, uint32_t& obits, uint32_t& owpr) {
                            const auto& tp = ts.at(sp + ".tq2_packed");
                            const auto& ts_ = ts.at(sp + ".tq2_scales");
                            owpr = (uint32_t)tp.shape[2];
                            obits = (owpr * 32u) / eK;
                            oq = load_mtl_buf_nocache(dev, tp, tot_bytes);
                            if (ts_.dtype == "F16") os = load_mtl_buf_nocache(dev, ts_, tot_bytes);
                            else {
                                size_t nsc = (size_t)num_experts * eN;
                                os = [dev newBufferWithLength:nsc * 2 options:MTLResourceStorageModeShared];
                                std::vector<uint8_t> rs(ts_.len); g_mtl_fds.read_at(ts_.file, ts_.off, rs.data(), ts_.len);
                                __fp16* d16 = (__fp16*)[os contents];
                                for (size_t i = 0; i < nsc; ++i) d16[i] = (__fp16)mtl_elem_to_f32(rs.data(), ts_.dtype, i);
                                tot_bytes += nsc * 2;
                            }
                        };
                        uint32_t bu = 0, wu = 0;
                        load_tq3d(sw_pref + ".gate_proj", moe_inter, H, ly.moe_gq, ly.moe_gs_b, ly.moe_bits, ly.moe_gu_wpr);
                        load_tq3d(sw_pref + ".up_proj",   moe_inter, H, ly.moe_uq, ly.moe_us_b, bu, wu);
                        ly.moe_kind = 20; ly.moe_gs = 32u;
                        if (ts.count(sw_pref + ".down_proj.tq2_packed")) {
                            load_tq3d(sw_pref + ".down_proj", H, moe_inter, ly.moe_dq, ly.moe_ds_b, ly.moe_dn_bits, ly.moe_dn_wpr);
                            ly.moe_dn_kind = 20; ly.moe_dn_gs = 32u;
                        } else if (ts.count(sw_pref + ".down_proj.weight") && ts.count(sw_pref + ".down_proj.scales")) {
                            load_sw3d(sw_pref + ".down_proj", H, moe_inter, ly.moe_dq, ly.moe_ds_b, ly.moe_db, ly.moe_dn_bits, ly.moe_dn_gs, ly.moe_dn_wpr);
                            ly.moe_dn_kind = 4;
                        }
                    } else if (!sw_pref.empty() && ts.count(sw_pref + ".gate_proj.weight") && ts.count(sw_pref + ".gate_proj.scales")) {
                        uint32_t bu = 0, gu = 0, wu = 0;
                        load_sw3d(sw_pref + ".gate_proj", moe_inter, H, ly.moe_gq, ly.moe_gs_b, ly.moe_gb, ly.moe_bits, ly.moe_gs, ly.moe_gu_wpr);
                        load_sw3d(sw_pref + ".up_proj",   moe_inter, H, ly.moe_uq, ly.moe_us_b, ly.moe_ub, bu, gu, wu);
                        load_sw3d(sw_pref + ".down_proj", H, moe_inter, ly.moe_dq, ly.moe_ds_b, ly.moe_db, ly.moe_dn_bits, ly.moe_dn_gs, ly.moe_dn_wpr);
                        ly.moe_kind = 4; ly.moe_dn_kind = 4;
                        if (ly.moe_gs == 64u) {
                            size_t gu_cnt = (size_t)num_experts * moe_inter * (H / 64u);
                            ly.moe_gb_eff = mtl_build_beff_bf16(dev, ly.moe_gs_b, ly.moe_gb, gu_cnt, ly.moe_bits, tot_bytes);
                            ly.moe_ub_eff = mtl_build_beff_bf16(dev, ly.moe_us_b, ly.moe_ub, gu_cnt, ly.moe_bits, tot_bytes);
                        }
                        if (ly.moe_dn_gs == 64u) {
                            size_t dn_cnt = (size_t)num_experts * H * (moe_inter / 64u);
                            ly.moe_db_eff = mtl_build_beff_bf16(dev, ly.moe_ds_b, ly.moe_db, dn_cnt, ly.moe_dn_bits, tot_bytes);
                        }
                    } else {
                        bool w123 = mtl_has_any(ts, mp + ".experts.0.w1");
                        std::vector<MetalMatrix> eg(num_experts), eu(num_experts), ed(num_experts);
                        uint64_t dummy_b = 0;
                        for (uint32_t ex = 0; ex < num_experts; ++ex) {
                            std::string ep = mp + ".experts." + std::to_string(ex);
                            load_mtl_matrix(dev, ts, ep + (w123 ? ".w1" : ".gate_proj"), moe_inter, H, eg[ex], dummy_b, 0u, false);
                            load_mtl_matrix(dev, ts, ep + (w123 ? ".w3" : ".up_proj"),   moe_inter, H, eu[ex], dummy_b, 0u, false);
                            load_mtl_matrix(dev, ts, ep + (w123 ? ".w2" : ".down_proj"), H, moe_inter, ed[ex], dummy_b, 0u, false);
                        }
                        if (eg[0].kind == 4) {
                            ly.moe_kind = 4; ly.moe_dn_kind = 4;
                            ly.moe_bits = eg[0].bits; ly.moe_gs = eg[0].gs;
                            ly.moe_dn_bits = ed[0].bits; ly.moe_dn_gs = ed[0].gs;
                            ly.moe_gu_wpr = eg[0].wpr; ly.moe_dn_wpr = ed[0].wpr;
                            size_t gu_wb = (size_t)moe_inter * ly.moe_gu_wpr * 4, gu_sb = (size_t)moe_inter * (H / ly.moe_gs) * 2;
                            size_t dn_wb = (size_t)H * ly.moe_dn_wpr * 4, dn_sb = (size_t)H * (moe_inter / ly.moe_dn_gs) * 2;
                            ly.moe_gq = [dev newBufferWithLength:num_experts * gu_wb options:MTLResourceStorageModeShared];
                            ly.moe_gs_b = [dev newBufferWithLength:num_experts * gu_sb options:MTLResourceStorageModeShared];
                            ly.moe_gb = [dev newBufferWithLength:num_experts * gu_sb options:MTLResourceStorageModeShared];
                            ly.moe_uq = [dev newBufferWithLength:num_experts * gu_wb options:MTLResourceStorageModeShared];
                            ly.moe_us_b = [dev newBufferWithLength:num_experts * gu_sb options:MTLResourceStorageModeShared];
                            ly.moe_ub = [dev newBufferWithLength:num_experts * gu_sb options:MTLResourceStorageModeShared];
                            ly.moe_dq = [dev newBufferWithLength:num_experts * dn_wb options:MTLResourceStorageModeShared];
                            ly.moe_ds_b = [dev newBufferWithLength:num_experts * dn_sb options:MTLResourceStorageModeShared];
                            ly.moe_db = [dev newBufferWithLength:num_experts * dn_sb options:MTLResourceStorageModeShared];
                            for (uint32_t ex = 0; ex < num_experts; ++ex) {
                                memcpy((uint8_t*)[ly.moe_gq contents] + ex * gu_wb, [eg[ex].w contents], gu_wb);
                                memcpy((uint8_t*)[ly.moe_gs_b contents] + ex * gu_sb, [eg[ex].s contents], gu_sb);
                                memcpy((uint8_t*)[ly.moe_gb contents] + ex * gu_sb, [eg[ex].b contents], gu_sb);
                                memcpy((uint8_t*)[ly.moe_uq contents] + ex * gu_wb, [eu[ex].w contents], gu_wb);
                                memcpy((uint8_t*)[ly.moe_us_b contents] + ex * gu_sb, [eu[ex].s contents], gu_sb);
                                memcpy((uint8_t*)[ly.moe_ub contents] + ex * gu_sb, [eu[ex].b contents], gu_sb);
                                memcpy((uint8_t*)[ly.moe_dq contents] + ex * dn_wb, [ed[ex].w contents], dn_wb);
                                memcpy((uint8_t*)[ly.moe_ds_b contents] + ex * dn_sb, [ed[ex].s contents], dn_sb);
                                memcpy((uint8_t*)[ly.moe_db contents] + ex * dn_sb, [ed[ex].b contents], dn_sb);
                            }
                            tot_bytes += num_experts * (2 * (gu_wb + 2 * gu_sb) + dn_wb + 2 * dn_sb);
                            if (ly.moe_gs == 64u) {
                                size_t gu_cnt = (size_t)num_experts * moe_inter * (H / 64u);
                                ly.moe_gb_eff = mtl_build_beff_bf16(dev, ly.moe_gs_b, ly.moe_gb, gu_cnt, ly.moe_bits, tot_bytes);
                                ly.moe_ub_eff = mtl_build_beff_bf16(dev, ly.moe_us_b, ly.moe_ub, gu_cnt, ly.moe_bits, tot_bytes);
                            }
                            if (ly.moe_dn_gs == 64u) {
                                size_t dn_cnt = (size_t)num_experts * H * (moe_inter / 64u);
                                ly.moe_db_eff = mtl_build_beff_bf16(dev, ly.moe_ds_b, ly.moe_db, dn_cnt, ly.moe_dn_bits, tot_bytes);
                            }
                        } else if (eg[0].kind == 2) {
                            ly.moe_kind = 2; ly.moe_dn_kind = 2;
                            size_t gu_b = (size_t)moe_inter * H * 2, dn_b = (size_t)H * moe_inter * 2;
                            ly.moe_gq = [dev newBufferWithLength:num_experts * gu_b options:MTLResourceStorageModeShared];
                            ly.moe_uq = [dev newBufferWithLength:num_experts * gu_b options:MTLResourceStorageModeShared];
                            ly.moe_dq = [dev newBufferWithLength:num_experts * dn_b options:MTLResourceStorageModeShared];
                            for (uint32_t ex = 0; ex < num_experts; ++ex) {
                                memcpy((uint8_t*)[ly.moe_gq contents] + ex * gu_b, [eg[ex].w contents], gu_b);
                                memcpy((uint8_t*)[ly.moe_uq contents] + ex * gu_b, [eu[ex].w contents], gu_b);
                                memcpy((uint8_t*)[ly.moe_dq contents] + ex * dn_b, [ed[ex].w contents], dn_b);
                            }
                            tot_bytes += num_experts * (2 * gu_b + dn_b);
                        }
                    }
                } else if (mtl_has_any(ts, mp + ".gate_up_proj")) {
                    load_mtl_matrix(dev, ts, mp + ".gate_up_proj", I, H, ly.gate, tot_bytes, 0u, false);
                    load_mtl_matrix(dev, ts, mp + ".gate_up_proj", I, H, ly.up,   tot_bytes, I, false);
                    load_mtl_matrix(dev, ts, mp + ".down_proj",    H, I, ly.down, tot_bytes, 0u, false);
                } else {
                    std::string gn = mtl_has_any(ts, mp + ".w1") ? (mp + ".w1") : (mp + ".gate_proj");
                    std::string un = mtl_has_any(ts, mp + ".w3") ? (mp + ".w3") : (mp + ".up_proj");
                    std::string dn = mtl_has_any(ts, mp + ".w2") ? (mp + ".w2") : (mp + ".down_proj");
                    load_mtl_matrix(dev, ts, gn, I, H, ly.gate, tot_bytes, 0u, false);
                    load_mtl_matrix(dev, ts, un, I, H, ly.up,   tot_bytes, 0u, false);
                    load_mtl_matrix(dev, ts, dn, H, I, ly.down, tot_bytes, 0u, false);
                }
            };
            layers.resize(L);
            for (uint32_t li = 0; li < L; ++li) {
                load_one_layer(mpref + "layers." + std::to_string(li), li, layers[li], false);
            }

            /* Native MTP Head Loader (activated on --spec mtp, or --spec auto when no dflash2/ sidecar exists!) */
            bool has_df2_dir = !draft_dir.empty();
            if (!has_df2_dir && (spec_mode == "auto" || spec_mode == "dflash2" || spec_mode == "on" || spec_mode == "1")) {
                for (const char* sub : { "/dflash2", "/dflash" }) {
                    FILE* tf = fopen((model_dir + sub + "/config.json").c_str(), "rb");
                    if (tf) { fclose(tf); has_df2_dir = true; break; }
                }
            }
            bool want_mtp = spec_on && (spec_mode == "mtp" ||
                                        ((spec_mode == "auto" || spec_mode == "on" || spec_mode == "1") && !has_df2_dir));
            if (want_mtp && (mtl_has_any(ts, "mtp.layers.0.self_attn.q_proj") || mtl_has_any(ts, "mtp.layers.0.self_attn.qkv_proj"))) {
                bool mhc_mtp = (hc_count > 0u) && mtl_has_any(ts, "mtp.fc_hidden") && mtl_has_any(ts, "mtp.fc_embedding");
                bool cls_mtp = !mhc_mtp && mtl_has_any(ts, "mtp.fc");
                if (mhc_mtp || cls_mtp) {
                    mtp.is_mhc = mhc_mtp;
                    mtp.H = H; mtp.hc_count = mhc_mtp ? hc_count : 1u; mtp.V = V;
                    mtp.max_seq = max_seq; mtp.eps = eps; mtp.unit_off = unit_off;
                    mtp.pre_norm_emb = load_vec_f32_mtl(dev, ts, "mtp.pre_fc_norm_embedding.weight", tot_bytes);
                    mtp.pre_norm_hid = load_vec_f32_mtl(dev, ts, "mtp.pre_fc_norm_hidden.weight", tot_bytes);
                    auto detect_zero_centered = [](id<MTLBuffer> buf, uint32_t def_uo) -> uint32_t {
                        if (!buf || [buf length] < 4u) return def_uo;
                        uint32_t n = (uint32_t)([buf length] / 4u);
                        const float* p = (const float*)[buf contents];
                        double s = 0.0;
                        for (uint32_t i = 0u; i < n; ++i) s += (double)p[i];
                        return ((s / (double)n) <= 0.5) ? 1u : 0u;
                    };
                    mtp.pre_norm_emb_uo = detect_zero_centered(mtp.pre_norm_emb, unit_off);
                    mtp.pre_norm_hid_uo = detect_zero_centered(mtp.pre_norm_hid, unit_off);
                    if (mhc_mtp) {
                        load_mtl_matrix(dev, ts, "mtp.fc_embedding", H, H, mtp.fc_emb, tot_bytes, 0u, false);
                        load_mtl_matrix(dev, ts, "mtp.fc_hidden",    H, H, mtp.fc_hid, tot_bytes, 0u, false);
                        load_hc_block("mtp.hyper_connection_mixer", mtp.hc_final, false);
                        mtp.final_norm = load_vec_f32_mtl(dev, ts, "mtp.norm.weight", tot_bytes);
                    } else {
                        load_mtl_matrix(dev, ts, "mtp.fc", H, 2u * H, mtp.fc_cat, tot_bytes, 0u, false);
                        mtp.final_norm = load_vec_f32_mtl(dev, ts, "mtp.norm.weight", tot_bytes);
                        if (!mtp.final_norm) mtp.final_norm = final_norm;
                    }
                    uint32_t n_mtp = 0u;
                    while (mtl_has_any(ts, "mtp.layers." + std::to_string(n_mtp) + ".self_attn.q_proj") ||
                           mtl_has_any(ts, "mtp.layers." + std::to_string(n_mtp) + ".self_attn.qkv_proj")) ++n_mtp;
                    mtp.layers.resize(n_mtp);
                    for (uint32_t mi = 0u; mi < n_mtp; ++mi) {
                        load_one_layer("mtp.layers." + std::to_string(mi), mi, mtp.layers[mi], true);
                    }
                    bool ok_fc = mhc_mtp ? (mtp.fc_emb.kind != 0 && mtp.fc_hid.kind != 0 && mtp.hc_final.active)
                                         : (mtp.fc_cat.kind != 0);
                    mtp.loaded = ok_fc && !mtp.layers.empty() && mtp.pre_norm_emb && mtp.pre_norm_hid;
                }
            }
            auto fix_had = [&](MetalMatrix& m) { if (m.signs && m.kind != 21) m.had_block = prism_had_blk; };
            fix_had(emb); fix_had(head);
            auto fix_layer_had = [&](MetalLayer& ly) {
                fix_had(ly.q); fix_had(ly.k); fix_had(ly.v); fix_had(ly.o);
                fix_had(ly.q_a); fix_had(ly.q_b); fix_had(ly.kv_a); fix_had(ly.kv_b);
                fix_had(ly.gdn_qkv); fix_had(ly.gdn_z); fix_had(ly.gdn_a); fix_had(ly.gdn_b); fix_had(ly.gdn_out);
                fix_had(ly.sc_in); fix_had(ly.sc_out);
                fix_had(ly.gate); fix_had(ly.up); fix_had(ly.down);
                fix_had(ly.shared_gate); fix_had(ly.shared_up); fix_had(ly.shared_down);
            };
            for (auto& ly : layers) fix_layer_had(ly);
            if (mtp.loaded) {
                fix_had(mtp.fc_emb); fix_had(mtp.fc_hid); fix_had(mtp.fc_cat);
                for (auto& ly : mtp.layers) fix_layer_had(ly);
            }
        }
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
        printf("METAL_LOADED device=%s arch=%s L=%u H=%u I=%u Q/KV=%u/%u HD=%u V=%u hc=%u ple_mode=%s ple_ssd=%.2fGB kv=Q8_0_INT8 wt=%.2fGB kv=%.1fMB load=%.1fms\n",
               [[dev name] UTF8String], mt.c_str(), L, H, I, QH, KVH, HD, V, hc_count,
               (engram_vram ? "VRAM_RESIDENT" : "SSD_FNOCACHE"), (double)ple_ssd_bytes / (1024.0 * 1024.0 * 1024.0),
               (double)tot_bytes / (1024.0 * 1024.0 * 1024.0), (double)kv_bytes / (1024.0 * 1024.0), load_ms);

        /* Pipelines */
        id<MTLComputePipelineState> p_emb_d = mk("be_m_embed_dense"), p_emb_a = mk("be_m_embed_affine"), p_emb_fp4 = mk("be_m_embed_fp4_micro");
        id<MTLComputePipelineState> p_rms = mk("be_m_rmsnorm"), p_rms_str = mk("be_m_rmsnorm_strided"), p_add_rms = mk("be_m_add_rmsnorm"), p_hrms = mk("be_m_head_rmsnorm"), p_rope = mk("be_m_rope");
        id<MTLComputePipelineState> p_gbf = mk("be_m_gemv_bf16"), p_gbf_2r = mk("be_m_gemv_bf16_2r"), p_gf16 = mk("be_m_gemv_f16"), p_gf32 = mk("be_m_gemv_f32"), p_gfp8 = mk("be_m_qmv_fp8_4r");
        id<MTLComputePipelineState> p_gfp4 = mk("be_m_qmv_fp4_micro_4r"), p_gnf4 = mk("be_m_qmv_nf4_4r"), p_phad = mk("be_m_prism_fwht_rows");
        id<MTLComputePipelineState> p_mla_rope = mk("be_m_mla_rope_pe"), p_mla_pk = mk("be_m_mla_pack_kv"), p_mla_sl = mk("be_m_mla_slice_v");
        id<MTLComputePipelineState> p_gaff = mk("be_m_gemv_jang_affine"), p_qmv4r = mk("be_m_qmv_fast_4r"), p_qmv5_2r = mk("be_m_qmv_fast_5b_2r");
        id<MTLComputePipelineState> p_gq40 = mk("be_m_gemv_gguf_q4_0"), p_gq41 = mk("be_m_gemv_gguf_q4_1"), p_gq50 = mk("be_m_gemv_gguf_q5_0"), p_gq51 = mk("be_m_gemv_gguf_q5_1"), p_gq80 = mk("be_m_gemv_gguf_q8_0");
        id<MTLComputePipelineState> p_giq4 = mk("be_m_gemv_gguf_iq4_nl"), p_gq2k = mk("be_m_gemv_gguf_q2_k"), p_gq3k = mk("be_m_gemv_gguf_q3_k");
        id<MTLComputePipelineState> p_gq4k = mk("be_m_gemv_gguf_q4_k"), p_gq5k = mk("be_m_gemv_gguf_q5_k"), p_gq6k = mk("be_m_gemv_gguf_q6_k");
        id<MTLComputePipelineState> p_gguf_ext = mk("be_m_gemv_gguf_ext"), p_fwht32 = mk("be_m_fwht32_rows"), p_gjangh = mk("be_m_gemv_jangh");
        id<MTLComputePipelineState> p_jt_rot = mk("be_m_jangt_rot128"), p_gjangt = mk("be_m_gemv_jangt"), p_gmxfp8 = mk("be_m_gemv_mxfp8");
        id<MTLBuffer> b_iq_grids = [dev newBufferWithBytes:&kBeHostIqGrids length:sizeof(BeIqGrids) options:MTLResourceStorageModeShared];
        id<MTLComputePipelineState> p_bias = mk("be_m_add_bias_rows"), p_sqg = mk("be_m_split_q_gate");
        id<MTLComputePipelineState> p_sc = mk("be_m_shortconv_rows"), p_c1d = mk("be_m_conv1d_silu"), p_gdn = mk("be_m_gdn_step"), p_gdn_wy = mk("be_m_gdn_chunked_wy32");
        id<MTLComputePipelineState> p_fgu_aff = mk("be_m_fused_gate_up_act_affine"), p_fgu_bf = mk("be_m_fused_gate_up_act_bf16"), p_fgu_fp8 = mk("be_m_fused_gate_up_act_fp8");
        id<MTLComputePipelineState> p_fgu_fp4 = mk("be_m_fused_gate_up_act_fp4_micro"), p_fgu_nf4 = mk("be_m_fused_gate_up_act_nf4");
        id<MTLComputePipelineState> p_fgu_iq4 = mk("be_m_fused_gate_up_act_gguf_iq4_nl"), p_fgu_q4k = mk("be_m_fused_gate_up_act_gguf_q4_k"), p_fgu_q6k = mk("be_m_fused_gate_up_act_gguf_q6_k");
        id<MTLComputePipelineState> p_moe_rt = mk("be_m_moe_route_topk");
        id<MTLComputePipelineState> p_moe_gu_aff = mk("be_m_moe_gate_up_act_affine"), p_moe_dn_aff = mk("be_m_moe_down_weighted_affine");
        id<MTLComputePipelineState> p_moe_gu_bf = mk("be_m_moe_gate_up_act_bf16"), p_moe_dn_bf = mk("be_m_moe_down_weighted_bf16");
        id<MTLComputePipelineState> p_moe_jt_rot2 = mk("be_m_moe_jangt_rot128_dual"), p_moe_gu_jt = mk("be_m_moe_gu_jangt"), p_moe_dn_jh = mk("be_m_moe_dn_jangh");
        id<MTLComputePipelineState> p_hc_tile = mk("be_m_hc_tile"), p_hc_nu = mk("be_m_hc_norm_ubar"), p_hc_col = mk("be_m_hc_collapse"), p_hc_inj = mk("be_m_hc_inject");
        id<MTLComputePipelineState> p_silu_ip = mk("be_m_silu_inplace"), p_sg_add = mk("be_m_shared_gate_add"), p_ple_inj = mk("be_m_ple_inject");
        id<MTLComputePipelineState> p_kva = mk("be_m_kv_append_q8"), p_sdpa = mk("be_m_sdpa_q8");
        id<MTLComputePipelineState> p_add_f = mk("be_m_add_f32"), p_add_s = mk("be_m_add_scaled_f32"), p_lpost = mk("be_m_logits_post"), p_act = mk("be_m_mlp_act"), p_argmax = mk("be_m_argmax_f32");
        id<MTLComputePipelineState> p_gbf_bm8 = mk("be_m_gemm_bf16_bm8"), p_qaff16_sx4 = mk("be_m_qmm_aff16_sx4"), p_qaff16_bm8 = mk("be_m_qmm_aff16_bm8"), p_qaff32_sx4 = mk("be_m_qmm_aff32_sx4"), p_qsimd32 = mk("be_m_qmm_simd_32x32"), p_qjh_bm8 = mk("be_m_qmm_jangh_bm8"), p_qjt_bm8 = mk("be_m_qmm_jangt_bm8"), p_qmxfp8_bm8 = mk("be_m_qmm_mxfp8_bm8");

        /* Apple M5 Metal 4.0 NAX Hardware Neural Accelerator Cold Prefill Pipelines:
         *   1. `be_m5_qmm_nax_64x64` (M = 16..63): single-pass BM=64x64x64 16x32x16 matmul2d, 0 scratch!
         *   2. `be_m5_nax_bf16_coop_strided` (M >= 64): SLC-Chunked (n_tile = 2048, ~28 MiB <= 64 MiB M5 Max SLC!)
         *      2-Stage Cooperative `execution_simdgroups<8>` (BM=128, BN=64, dynamic_extent, 0 TG SRAM, 0 K-barriers, 100+ TFLOPS)!
         * Auto-detected via Apple MLX's exact `gen >= (suffix == 'p' ? 18 : 17)` guard; falls back to Metal 3 64x64 on M1-M4. */
        id<MTLComputePipelineState> p_qnax64 = nil, p_nax_f2bf = nil, p_nax_deq_bf = nil, p_nax_coop = nil;
        {
            bool has_m5_nax = nax_eng.has_m5_nax;
            if (has_m5_nax) {
                MTLCompileOptions *opt4 = [MTLCompileOptions new];
                opt4.languageVersion = (MTLLanguageVersion)0x40000;
                NSString *naxQmmSrc = @R"(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float nax_bf16(uint16_t b) { return as_type<float>(uint(b) << 16u); }
inline float nax_fp16(uint16_t h) { return float(as_type<half>(h)); }
inline float nax_fp8(uint8_t b) {
    uint s = uint(b >> 7u) << 31u, e = (b >> 3u) & 0xFu, m = b & 0x7u;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return as_type<float>(0x7FC00000u);
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}
inline float nax_fp4(uint nib) {
    float sign = (nib & 8u) ? -1.0f : 1.0f;
    uint mag = nib & 7u;
    float v = (mag == 0u) ? 0.0f : ((mag == 1u) ? 0.5f : ((mag == 2u) ? 1.0f : ((mag == 3u) ? 1.5f :
              ((mag == 4u) ? 2.0f : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f))))));
    return sign * v;
}

template <typename ElemT, typename DstPtr>
inline void nax_unpack16_any(
    device const uint8_t *w, device const uint8_t *s, device const uint8_t *b,
    uint kind, uint gn, uint gk0, uint N, uint K, uint bits, uint gs, uint wpr, uint gs_shift, uint gpr, float gm,
    DstPtr dst, bool clamp_f16)
{
    if (gn >= N || gk0 >= K) {
        for (uint j = 0u; j < 16u; ++j) dst[j] = ElemT(0.0f);
        return;
    }
    auto cv = [&](float x) -> ElemT {
        return ElemT(clamp_f16 ? clamp(x, -65504.0f, 65504.0f) : x);
    };
    if (gk0 + 15u < K) {
        if (kind == 4u && (gs & 15u) == 0u) {
            device const uint *wr = ((device const uint *)w) + ulong(gn) * wpr;
            uint g = gk0 >> gs_shift;
            float sc = nax_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
            float bi = nax_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
            if (bits == 4u) {
                uint2 w2 = ((device const uint2 *)wr)[gk0 >> 4u];
                for (uint j = 0u; j < 8u; ++j) {
                    dst[j]      = cv(fma(float((w2.x >> (j * 4u)) & 0xFu), sc, bi));
                    dst[8u + j] = cv(fma(float((w2.y >> (j * 4u)) & 0xFu), sc, bi));
                }
                return;
            } else if (bits == 2u) {
                uint word = wr[gk0 >> 4u];
                for (uint j = 0u; j < 16u; ++j) dst[j] = cv(fma(float((word >> (j * 2u)) & 0x3u), sc, bi));
                return;
            } else if (bits == 8u) {
                uint4 w4 = ((device const uint4 *)wr)[gk0 >> 4u];
                uint rw[4] = { w4.x, w4.y, w4.z, w4.w };
                for (uint u = 0u; u < 4u; ++u)
                    for (uint j = 0u; j < 4u; ++j)
                        dst[u * 4u + j] = cv(fma(float((rw[u] >> (j * 8u)) & 0xFFu), sc, bi));
                return;
            } else if (bits == 6u) {
                uint o = (gk0 >> 4u) * 3u;
                uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
                uint q[16] = {
                    w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u, (w0 >> 24u) & 63u,
                    ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u, (w1 >> 16u) & 63u, (w1 >> 22u) & 63u,
                    ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u, (w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u
                };
                for (uint j = 0u; j < 16u; ++j) dst[j] = cv(fma(float(q[j]), sc, bi));
                return;
            } else if (bits == 3u && (gs & 31u) == 0u) {
                uint blk32 = gk0 >> 5u, hi16 = (gk0 >> 4u) & 1u, o = blk32 * 3u;
                uint a = (hi16 == 0u) ? wr[o] : ((wr[o + 1u] >> 16u) | (wr[o + 2u] << 16u));
                uint c = (hi16 == 0u) ? wr[o + 1u] : (wr[o + 2u] >> 16u);
                for (uint j = 0u; j < 10u; ++j) dst[j] = cv(fma(float((a >> (j * 3u)) & 7u), sc, bi));
                dst[10] = cv(fma(float(((a >> 30u) | (c << 2u)) & 7u), sc, bi));
                for (uint j = 0u; j < 5u; ++j) dst[11u + j] = cv(fma(float((c >> (1u + j * 3u)) & 7u), sc, bi));
                return;
            } else if (bits == 5u && (gs & 31u) == 0u) {
                uint blk32 = gk0 >> 5u, hi16 = (gk0 >> 4u) & 1u, o = blk32 * 5u;
                uint u0 = (hi16 == 0u) ? wr[o]      : ((wr[o + 2u] >> 16u) | (wr[o + 3u] << 16u));
                uint u1 = (hi16 == 0u) ? wr[o + 1u] : ((wr[o + 3u] >> 16u) | (wr[o + 4u] << 16u));
                uint u2 = (hi16 == 0u) ? wr[o + 2u] : (wr[o + 4u] >> 16u);
                for (uint j = 0u; j < 6u; ++j) dst[j] = cv(fma(float((u0 >> (j * 5u)) & 31u), sc, bi));
                dst[6] = cv(fma(float(((u0 >> 30u) | (u1 << 2u)) & 31u), sc, bi));
                for (uint j = 0u; j < 5u; ++j) dst[7u + j] = cv(fma(float((u1 >> (3u + j * 5u)) & 31u), sc, bi));
                dst[12] = cv(fma(float(((u1 >> 28u) | (u2 << 4u)) & 31u), sc, bi));
                dst[13] = cv(fma(float((u2 >> 1u) & 31u), sc, bi));
                dst[14] = cv(fma(float((u2 >> 6u) & 31u), sc, bi));
                dst[15] = cv(fma(float((u2 >> 11u) & 31u), sc, bi));
                return;
            }
        } else if (kind == 2u) {
            device const uint4 *w4p = (device const uint4 *)(((device const uint16_t *)w) + ulong(gn) * K + gk0);
            uint4 r0 = w4p[0], r1 = w4p[1];
            uint rw[8] = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w };
            for (uint j = 0u; j < 8u; ++j) {
                dst[j * 2u + 0u] = cv(nax_bf16(uint16_t(rw[j] & 0xFFFFu)));
                dst[j * 2u + 1u] = cv(nax_bf16(uint16_t(rw[j] >> 16u)));
            }
            return;
        } else if (kind == 3u) {
            device const half *hp = ((device const half *)w) + ulong(gn) * K + gk0;
            for (uint j = 0u; j < 16u; ++j) dst[j] = ElemT(float(hp[j]));
            return;
        } else if (kind == 20u && bits == 2u) {
            uint word = (((device const uint *)w) + ulong(gn) * wpr)[gk0 >> 4u];
            float sc = nax_fp16(((device const uint16_t *)s)[gn]);
            for (uint j = 0u; j < 16u; ++j) {
                uint q = (word >> (j * 2u)) & 3u;
                float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
                dst[j] = cv(((q & 2u) != 0u) ? (mag * sc) : (-mag * sc));
            }
            return;
        } else if (kind == 22u) {
            uint e = s[ulong(gn) * gpr + (gk0 >> 5u)];
            float sc = (e == 255u) ? 0.0f : as_type<float>((e == 0u) ? 0x00400000u : (e << 23u));
            uint4 w4 = *(device const uint4 *)(w + ulong(gn) * K + gk0);
            uint rw[4] = { w4.x, w4.y, w4.z, w4.w };
            for (uint u = 0u; u < 4u; ++u)
                for (uint j = 0u; j < 4u; ++j)
                    dst[u * 4u + j] = cv(nax_fp8(uint8_t((rw[u] >> (j * 8u)) & 0xFFu)) * sc);
            return;
        } else if (kind == 17u) {
            uint2 w2 = ((device const uint2 *)(((device const uint *)w) + ulong(gn) * (K >> 3u)))[gk0 >> 4u];
            uint sb = s[ulong(gn) * ((bits != 0u) ? (K >> 4u) : (K >> 5u)) + ((bits != 0u) ? (gk0 >> 4u) : (gk0 >> 5u))];
            float sc = ((bits != 0u) ? nax_fp8(uint8_t(sb)) : ((sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u)))) * gm;
            for (uint j = 0u; j < 8u; ++j) {
                dst[j]      = cv(nax_fp4((w2.x >> (j * 4u)) & 0xFu) * sc);
                dst[8u + j] = cv(nax_fp4((w2.y >> (j * 4u)) & 0xFu) * sc);
            }
            return;
        }
    }
    uint mask = (bits > 0u && bits < 32u) ? ((1u << bits) - 1u) : 0u;
    float jh_ctr = 0.5f * float(mask);
    float jh_a = (bits == 2u) ? 0.893f : ((bits == 3u) ? 0.47125f : ((bits == 4u) ? 0.2405f : ((bits == 5u) ? 0.18813936f : ((bits == 6u) ? 0.10413534f : 0.03078008f))));
    float jh_b = (bits == 2u) ? 0.05065f : ((bits == 3u) ? 0.0116f : ((bits == 4u) ? 0.0021f : 0.0f));
    for (uint j = 0u; j < 16u; ++j) {
        uint gk = gk0 + j;
        float wv = 0.0f;
        if (gk < K) {
            if (kind == 4u) {
                device const uint *wr = ((device const uint *)w) + ulong(gn) * wpr;
                uint bit = gk * bits, wi = bit >> 5u, sh = bit & 31u;
                uint q = wr[wi] >> sh;
                if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                uint g = gk >> gs_shift;
                wv = fma(float(q & mask), nax_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]),
                         nax_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g]));
            } else if (kind == 2u) wv = nax_bf16(((device const uint16_t *)w)[ulong(gn) * K + gk]);
            else if (kind == 3u) wv = nax_fp16(((device const uint16_t *)w)[ulong(gn) * K + gk]);
            else if (kind == 20u) {
                device const uint *wr = ((device const uint *)w) + ulong(gn) * wpr;
                uint bit = gk * bits, wi = bit >> 5u, sh = bit & 31u;
                uint q = wr[wi] >> sh;
                if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                float u = float(q & mask) - jh_ctr;
                wv = (u * fma(jh_b, u * u, jh_a)) * nax_fp16(((device const uint16_t *)s)[gn]);
            } else if (kind == 22u) {
                uint e = s[ulong(gn) * gpr + (gk >> 5u)];
                wv = nax_fp8(w[ulong(gn) * K + gk]) * ((e == 255u) ? 0.0f : as_type<float>((e == 0u) ? 0x00400000u : (e << 23u)));
            } else if (kind == 17u) {
                uint word = ((device const uint *)w)[ulong(gn) * (K >> 3u) + (gk >> 3u)];
                uint sb = s[ulong(gn) * ((bits != 0u) ? (K >> 4u) : (K >> 5u)) + ((bits != 0u) ? (gk >> 4u) : (gk >> 5u))];
                float sc = ((bits != 0u) ? nax_fp8(uint8_t(sb)) : ((sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u)))) * gm;
                wv = nax_fp4((word >> ((gk & 7u) * 4u)) & 0xFu) * sc;
            } else if (kind == 11u) {
                uint bn = (bits > 0u) ? bits : 1u, bk = (gs > 0u) ? gs : K;
                wv = nax_fp8(w[ulong(gn) * K + gk]) * ((device const float *)s)[ulong(gn / bn) * gpr + (gk / bk)];
            }
        }
        dst[j] = cv(wv);
    }
}

struct SimdQmmP { uint kind; uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint gs_shift; float gm; };
struct NaxDeqP  { uint kind; uint n0; uint nc; uint N; uint K; uint bits; uint gs; uint wpr; uint gs_shift; float gm; };
struct NaxCoopP { uint M; uint nc; uint N; uint n0; uint K; };

kernel void be_m5_f32_to_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint i4 = idx << 2u;
    if (i4 + 3u < n) {
        float4 v = *(device const float4 *)(src + i4);
        dst[i4 + 0u] = bfloat(v.x); dst[i4 + 1u] = bfloat(v.y);
        dst[i4 + 2u] = bfloat(v.z); dst[i4 + 3u] = bfloat(v.w);
    } else {
        for (uint j = 0u; j < 4u && (i4 + j) < n; ++j) dst[i4 + j] = bfloat(src[i4 + j]);
    }
}

kernel void be_m5_deq_rows_bf16(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device bfloat *dst [[buffer(3)]],
    constant NaxDeqP &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    uint k16 = (p.K + 15u) >> 4u;
    uint tot16 = p.nc * k16;
    if (idx >= tot16) return;
    uint lr = idx / k16, c16 = idx - lr * k16;
    uint gn = p.n0 + lr, gk0 = c16 << 4u;
    uint gpr = (p.kind == 4u) ? (p.K >> p.gs_shift) : ((p.kind == 22u) ? (p.K >> 5u) : ((p.kind == 11u && p.gs > 0u) ? ((p.K + p.gs - 1u) / p.gs) : 1u));
    nax_unpack16_any<bfloat>(w, s, b, p.kind, gn, gk0, p.N, p.K, p.bits, p.gs, p.wpr, p.gs_shift, gpr, p.gm, dst + ulong(lr) * p.K + gk0, false);
}

kernel void be_m5_nax_bf16_coop_strided(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant NaxCoopP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 64u, y_row = tgid.y * 128u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(128u, p.M - y_row);
    uint cols = min(64u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    dev_bf_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_bf_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct_c = op.get_destination_cooperative_tensor<dev_bf_t, dev_bf_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    op.run(tA, tB, ct_c);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) C[ulong(y_row + lr) * p.N + (p.n0 + y_col + lc)] = ct_c[i];
        }
    }
}

kernel void be_m5_qmm_nax_64x64(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant SimdQmmP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    threadgroup half Ws[64][72];

    uint gpr = (p.kind == 4u) ? (p.K >> p.gs_shift) : ((p.kind == 22u) ? (p.K >> 5u) : ((p.kind == 11u && p.gs > 0u) ? ((p.K + p.gs - 1u) / p.gs) : 1u));
    const uint wr_row = tid >> 1u, wr_kc = (tid & 1u) << 5u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint sm = sg * 16u;
    const uint rm0 = m0 + sm + fm, rm1 = m0 + sm + fm + 8u;

    vec<float, 8> acc[4];
    for (uint j = 0u; j < 4u; ++j) acc[j] = vec<float, 8>(0.0f);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        nax_unpack16_any<half>(w, s, b, p.kind, n0 + wr_row, k0 + wr_kc,       p.N, p.K, p.bits, p.gs, p.wpr, p.gs_shift, gpr, p.gm, &Ws[wr_row][wr_kc],       true);
        nax_unpack16_any<half>(w, s, b, p.kind, n0 + wr_row, k0 + wr_kc + 16u, p.N, p.K, p.bits, p.gs, p.wpr, p.gs_shift, gpr, p.gm, &Ws[wr_row][wr_kc + 16u], true);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m0 + sm < p.M) {
            for (uint ks = 0u; ks < 4u; ++ks) {
                uint gk = k0 + ks * 16u + fn;
                vec<half, 8> fa(half(0.0h));
                if (rm0 < p.M && gk + 3u < p.K) {
                    float4 v0 = *(device const float4 *)(x + ulong(rm0) * p.K + gk);
                    fa[0] = half(clamp(v0.x, -65504.0f, 65504.0f)); fa[1] = half(clamp(v0.y, -65504.0f, 65504.0f));
                    fa[2] = half(clamp(v0.z, -65504.0f, 65504.0f)); fa[3] = half(clamp(v0.w, -65504.0f, 65504.0f));
                } else if (rm0 < p.M) {
                    for (uint c = 0u; c < 4u; ++c) if (gk + c < p.K) fa[c] = half(clamp(x[ulong(rm0) * p.K + gk + c], -65504.0f, 65504.0f));
                }
                if (rm1 < p.M && gk + 3u < p.K) {
                    float4 v1 = *(device const float4 *)(x + ulong(rm1) * p.K + gk);
                    fa[4] = half(clamp(v1.x, -65504.0f, 65504.0f)); fa[5] = half(clamp(v1.y, -65504.0f, 65504.0f));
                    fa[6] = half(clamp(v1.z, -65504.0f, 65504.0f)); fa[7] = half(clamp(v1.w, -65504.0f, 65504.0f));
                } else if (rm1 < p.M) {
                    for (uint c = 0u; c < 4u; ++c) if (gk + c < p.K) fa[4u + c] = half(clamp(x[ulong(rm1) * p.K + gk + c], -65504.0f, 65504.0f));
                }

                for (uint j = 0u; j < 4u; j += 2u) {
                    half4 u00 = *(const threadgroup half4 *)(&Ws[j * 16u + fm][ks * 16u + fn]);
                    half4 u01 = *(const threadgroup half4 *)(&Ws[j * 16u + fm + 8u][ks * 16u + fn]);
                    half4 u10 = *(const threadgroup half4 *)(&Ws[(j + 1u) * 16u + fm][ks * 16u + fn]);
                    half4 u11 = *(const threadgroup half4 *)(&Ws[(j + 1u) * 16u + fm + 8u][ks * 16u + fn]);
                    auto ct_a = gemm_op.get_left_input_cooperative_tensor<half, half, float>();
                    auto ct_b = gemm_op.get_right_input_cooperative_tensor<half, half, float>();
                    auto ct_c = gemm_op.get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(ct_a)>,
                        metal::remove_addrspace_t<decltype(ct_b)>,
                        float>();
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 8; ++i) ct_a[i] = fa[i];
                    ct_b[0] = u00.x; ct_b[1] = u00.y; ct_b[2] = u00.z; ct_b[3] = u00.w;
                    ct_b[4] = u01.x; ct_b[5] = u01.y; ct_b[6] = u01.z; ct_b[7] = u01.w;
                    ct_b[8] = u10.x; ct_b[9] = u10.y; ct_b[10] = u10.z; ct_b[11] = u10.w;
                    ct_b[12] = u11.x; ct_b[13] = u11.y; ct_b[14] = u11.z; ct_b[15] = u11.w;
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 8; ++i) { ct_c[i] = acc[j][i]; ct_c[8 + i] = acc[j + 1u][i]; }
                    gemm_op.run(ct_a, ct_b, ct_c);
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 8; ++i) { acc[j][i] = ct_c[i]; acc[j + 1u][i] = ct_c[8 + i]; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint j = 0u; j < 4u; ++j) {
        uint cn = n0 + j * 16u + fn;
        if (rm0 < p.M) {
            for (uint c = 0u; c < 4u; ++c) if (cn + c < p.N) y[ulong(rm0) * p.N + cn + c] = acc[j][c];
        }
        if (rm1 < p.M) {
            for (uint c = 0u; c < 4u; ++c) if (cn + c < p.N) y[ulong(rm1) * p.N + cn + c] = acc[j][4u + c];
        }
    }
}
)";
                NSError *e4 = nil;
                id<MTLLibrary> lib4 = [dev newLibraryWithSource:naxQmmSrc options:opt4 error:&e4];
                if (!lib4 && e4) fprintf(stderr, "M5 NAX QMM compile err: %s\n", [[e4 localizedDescription] UTF8String]);
                if (lib4) {
                    id<MTLFunction> f0 = [lib4 newFunctionWithName:@"be_m5_qmm_nax_64x64"];
                    id<MTLFunction> f1 = [lib4 newFunctionWithName:@"be_m5_f32_to_bf16"];
                    id<MTLFunction> f2 = [lib4 newFunctionWithName:@"be_m5_deq_rows_bf16"];
                    id<MTLFunction> f3 = [lib4 newFunctionWithName:@"be_m5_nax_bf16_coop_strided"];
                    if (f0) p_qnax64      = [dev newComputePipelineStateWithFunction:f0 error:&e4];
                    if (f1) p_nax_f2bf    = [dev newComputePipelineStateWithFunction:f1 error:&e4];
                    if (f2) p_nax_deq_bf  = [dev newComputePipelineStateWithFunction:f2 error:&e4];
                    if (f3) p_nax_coop    = [dev newComputePipelineStateWithFunction:f3 error:&e4];
                }
            }
        }

        /* Right-sized scratch buffers: max_m = 2048 on >=48 GB working-set Macs (4x fewer MoE weight reloads!),
         * 1024 on 24-48 GB, 512 on <=24 GB (Sentry 16 GB OOM-safe!). */
        uint64_t ws_bytes = [dev recommendedMaxWorkingSetSize];
        uint32_t max_m = (ws_bytes >= (48ULL << 30)) ? 2048u : ((ws_bytes >= (24ULL << 30)) ? 1024u : 512u);
        if (prefill_chunk_arg >= 64u && prefill_chunk_arg <= 2048u) max_m = prefill_chunk_arg;
        if (const char* em = getenv("BE_MAX_M")) {
            uint32_t v = (uint32_t)atoi(em);
            if (v >= 64u && v <= 2048u) max_m = v;
        }
        uint32_t max_mla = (mla_kv_lora > 0u) ? std::max(mla_kv_lora + mla_pe_dim, QH * (mla_nope_dim + mla_v_dim)) : 0u;
        uint32_t max_q = std::max(QH * HD, max_mla);
        uint32_t max_kv = std::max(KVH * HD, max_mla);
        uint32_t max_ag = (mla_kv_lora > 0u) ? (mla_kv_lora + mla_pe_dim) : 1u;
        uint32_t max_moe_i = 0, max_ple_d = H;
        for (const auto& ly : layers) {
            if (ly.fused_q_gate) { max_q = std::max(max_q, QH * HD * 2u); max_ag = std::max(max_ag, QH * HD); }
            if (ly.kind == 1) {
                uint32_t qd = ly.gdn_hk * ly.gdn_dk;
                max_q  = std::max(max_q, 2u * qd + ly.gdn_hv * ly.gdn_dv);
                max_ag = std::max(max_ag, ly.gdn_hv * ly.gdn_dv);
                max_kv = std::max(max_kv, ly.gdn_hv);
            }
            if (ly.kind == 2 && ly.sc_in.N > 0u) { max_q = std::max(max_q, ly.sc_in.N); max_kv = std::max(max_kv, H); }
            if (ly.kind == 3) max_kv = std::max(max_kv, QH * HD);
            if (ly.is_moe) max_moe_i = std::max(max_moe_i, std::max(top_k, 1u) * ly.moe_inter);
            if (ly.has_shared_expert) max_moe_i = std::max(max_moe_i, ly.shared_gate.N);
            if (ly.ple.active) max_ple_d = std::max(max_ple_d, ly.ple.ple_dim);
        }
        uint32_t eff_I = std::max(std::max(I, max_moe_i), std::max(num_experts, max_mla));
        if (eff_I == 0u) eff_I = H;
        uint32_t hd_hc = std::max(1u, hc_count) * H;
        id<MTLBuffer> b_ids  = [dev newBufferWithLength:max_m * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_argm = [dev newBufferWithLength:max_m * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tok_hist = [dev newBufferWithLength:(size_t)(max_seq + 32u) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_moe_ids = [dev newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_moe_w   = [dev newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x    = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_norm = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q    = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k    = [dev newBufferWithLength:(size_t)max_m * max_kv * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v    = [dev newBufferWithLength:(size_t)max_m * max_kv * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ag   = [dev newBufferWithLength:(size_t)max_m * max_ag * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_attn = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o    = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gate = [dev newBufferWithLength:(size_t)max_m * eff_I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up   = [dev newBufferWithLength:(size_t)max_m * eff_I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_act  = [dev newBufferWithLength:(size_t)max_m * eff_I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_down = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xhad = [dev newBufferWithLength:(size_t)max_m * std::max(std::max(H, eff_I), std::max(top_k, 1u) * H) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x_row_sc  = [dev newBufferWithLength:(size_t)max_m * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_w_row_sc  = [dev newBufferWithLength:(size_t)2048u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_wu_row_sc = [dev newBufferWithLength:(size_t)2048u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_jt_rg = [dev newBufferWithLength:(size_t)16u * std::max(top_k, 1u) * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_jt_ru = [dev newBufferWithLength:(size_t)16u * std::max(top_k, 1u) * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sg   = [dev newBufferWithLength:(size_t)max_m * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hc   = [dev newBufferWithLength:(size_t)max_m * hd_hc * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hc_u = [dev newBufferWithLength:(size_t)max_m * hd_hc * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hc_ub = [dev newBufferWithLength:(size_t)max_m * hd_hc * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hc_m = [dev newBufferWithLength:(size_t)max_m * hd_hc * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hc_low = [dev newBufferWithLength:(size_t)max_m * std::max(hc_lowrank, 1u) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hc_alp = [dev newBufferWithLength:(size_t)max_m * std::max(hc_count, 1u) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ple_emb = [dev newBufferWithLength:(size_t)max_m * max_ple_d * 4 options:MTLResourceStorageModeShared];
        for (auto& ly : layers) {
            if (ly.ple.active) {
                ly.ple.b_emb = [dev newBufferWithLength:(size_t)max_m * ly.ple.ple_dim * 4 options:MTLResourceStorageModeShared];
                if (ly.ple.vram_all_ready) {
                    size_t n_slots = (size_t)max_m * std::max<size_t>(1u, ly.ple.sizes.size());
                    ly.ple.b_sidx = [dev newBufferWithLength:n_slots * 4 options:MTLResourceStorageModeShared];
                    ly.ple.b_grow = [dev newBufferWithLength:n_slots * 4 options:MTLResourceStorageModeShared];
                    struct PleShardDescHost {
                        uint64_t sh_w, sh_s, sh_b;
                        uint32_t is_affine, bits, gs, wpr, gpr, w_dt, s_dt, b_dt, pad;
                    };
                    auto dt_c = [](const std::string& dt) -> uint32_t { return (dt == "F32") ? 0u : ((dt == "BF16") ? 1u : 2u); };
                    const uint32_t nh = (uint32_t)ly.ple.sizes.size();
                    const uint32_t hd = (nh > 0u) ? (ly.ple.ple_dim / nh) : 1u;
                    ly.ple.b_shard_table = [dev newBufferWithLength:ly.ple.shards.size() * sizeof(PleShardDescHost) options:MTLResourceStorageModeShared];
                    auto* tbl = (PleShardDescHost*)[ly.ple.b_shard_table contents];
                    ly.ple.res_list.clear();
                    ly.ple.res_list.reserve(ly.ple.shards.size() * 3u);
                    for (size_t si = 0; si < ly.ple.shards.size(); ++si) {
                        const auto& psh = ly.ple.shards[si];
                        bool is_aff = (psh.w.dtype == "U32" && psh.s.len > 0 && psh.b.len > 0);
                        uint32_t wpr = is_aff ? (uint32_t)psh.w.shape[1] : 0u;
                        uint32_t gpr = is_aff ? (uint32_t)psh.s.shape[1] : 1u;
                        uint32_t bits = is_aff ? ((wpr * 32u) / hd) : 0u;
                        uint32_t gs = is_aff ? (hd / gpr) : 1u;
                        tbl[si] = {
                            [psh.res_w gpuAddress],
                            psh.res_s ? [psh.res_s gpuAddress] : [b_dummy gpuAddress],
                            psh.res_b ? [psh.res_b gpuAddress] : [b_dummy gpuAddress],
                            is_aff ? 1u : 0u, bits, gs, wpr, gpr,
                            dt_c(psh.w.dtype), dt_c(psh.s.dtype), dt_c(psh.b.dtype), 0u
                        };
                        ly.ple.res_list.push_back(psh.res_w);
                        if (psh.res_s) ly.ple.res_list.push_back(psh.res_s);
                        if (psh.res_b) ly.ple.res_list.push_back(psh.res_b);
                    }
                    if (!ly.ple.mults.empty() && !ly.ple.sizes.empty() && !ly.ple.shards.empty()) {
                        ly.ple.b_mults = [dev newBufferWithBytes:ly.ple.mults.data() length:ly.ple.mults.size() * 8 options:MTLResourceStorageModeShared];
                        ly.ple.b_sizes = [dev newBufferWithBytes:ly.ple.sizes.data() length:ly.ple.sizes.size() * 8 options:MTLResourceStorageModeShared];
                        std::vector<int64_t> offs_full(ly.ple.sizes.size(), 0);
                        for (size_t hi = 0; hi < ly.ple.offsets.size() && hi < offs_full.size(); ++hi) offs_full[hi] = ly.ple.offsets[hi];
                        ly.ple.b_offsets = [dev newBufferWithBytes:offs_full.data() length:offs_full.size() * 8 options:MTLResourceStorageModeShared];
                        std::vector<uint64_t> sh_rows(ly.ple.shards.size(), 0);
                        for (size_t si = 0; si < ly.ple.shards.size(); ++si) sh_rows[si] = ly.ple.shards[si].rows;
                        ly.ple.b_shard_rows = [dev newBufferWithBytes:sh_rows.data() length:sh_rows.size() * 8 options:MTLResourceStorageModeShared];
                    }
                }
            }
        }
        id<MTLBuffer> b_ple_k   = [dev newBufferWithLength:(size_t)max_m * hd_hc * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ple_v   = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_log  = [dev newBufferWithLength:(size_t)17u * V * 4 options:MTLResourceStorageModeShared];
        /* Auto-load DFlash2 block-diffusion drafter when --spec auto|dflash2|on (or explicit --draft-dir)! */
        BeMetalDFlash2Drafter df2;
        if (spec_on && (spec_mode == "auto" || spec_mode == "dflash2" || spec_mode == "on" || spec_mode == "1")) {
            std::string ddir = draft_dir;
            if (ddir.empty()) {
                for (const char* sub : { "/dflash2", "/dflash" }) {
                    std::string cand = model_dir + sub;
                    FILE* tf = fopen((cand + "/config.json").c_str(), "rb");
                    if (tf) { fclose(tf); ddir = cand; break; }
                }
            }
            if (!ddir.empty()) {
                (void)df2.load(dev, ddir, H, V, L, max_m);
            }
        }

        /* Zero-DRAM-Weight-Staging M5 Metal 4.0 INT8 NAX + GPU-Resident Grouped MoE Scratch */
        uint32_t max_k_nax = std::max(std::max(H, eff_I), hd_hc);
        if (df2.loaded) {
            max_k_nax = std::max(max_k_nax, (uint32_t)df2.target_layer_ids.size() * H);
            max_k_nax = std::max(max_k_nax, df2.inter_size);
        }
        if (mtp.loaded) {
            if (df2.loaded) {
                mtp.loaded = false;
            } else if (!mtp.init_pipelines(dev)) {
                mtp.loaded = false;
            } else {
                mtp.max_m = max_m;
                mtp.init_active_vocab(dev, V);
                uint32_t m_hd = std::max(1u, mtp.hc_count) * H;
                mtp.b_h_cap  = [dev newBufferWithLength:(size_t)max_m * m_hd * 4u options:MTLResourceStorageModeShared];
                mtp.b_h_last = [dev newBufferWithLength:(size_t)m_hd * 4u options:MTLResourceStorageModeShared];
                mtp.b_hn     = [dev newBufferWithLength:(size_t)max_m * H * 4u options:MTLResourceStorageModeShared];
                mtp.b_fe     = [dev newBufferWithLength:(size_t)max_m * H * 4u options:MTLResourceStorageModeShared];
                if (!mtp.is_mhc) {
                    mtp.b_cat = [dev newBufferWithLength:(size_t)max_m * 2u * H * 4u options:MTLResourceStorageModeShared];
                    max_k_nax = std::max(max_k_nax, 2u * H);
                }
                mtp.b_ids = [dev newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
                mtp.b_out = [dev newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
                printf("METAL_MTP_LOADED mode=%s layers=%zu active_vocab=%u/%u\n",
                       mtp.is_mhc ? "mhc_expanded" : "classic_cat2", mtp.layers.size(),
                       mtp.active_base_vocab, mtp.V);
            }
        }
        id<MTLBuffer> b_sdpa_split = [dev newBufferWithLength:(size_t)16u * QH * 16u * (HD + 4u) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nax_x   = p_nax_coop ? [dev newBufferWithLength:(size_t)max_m * max_k_nax * 2 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_nax_w   = p_nax_coop ? [dev newBufferWithLength:(size_t)2048u * max_k_nax * 2 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_nax_xi8 = nax_eng.has_m5_nax ? [dev newBufferWithLength:(size_t)max_m * max_k_nax options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_nax_xsb = nax_eng.has_m5_nax ? [dev newBufferWithLength:(size_t)max_m * ((max_k_nax + 31u) / 32u) * 8 options:MTLResourceStorageModeShared] : nil;
        uint32_t max_gdn_cdim = 0u, max_gdn_qk = 0u, max_gdn_vd = 0u, max_gdn_hv = 0u;
        for (const auto& ly : layers) {
            if (ly.kind == 1) {
                uint32_t qd = ly.gdn_hk * ly.gdn_dk;
                max_gdn_cdim = std::max(max_gdn_cdim, 2u * qd + ly.gdn_hv * ly.gdn_dv);
                max_gdn_qk   = std::max(max_gdn_qk, 2u * qd);
                max_gdn_vd   = std::max(max_gdn_vd, ly.gdn_hv * ly.gdn_dv);
                max_gdn_hv   = std::max(max_gdn_hv, ly.gdn_hv);
            }
        }
        id<MTLBuffer> b_gdn_conv = (max_gdn_cdim > 0u) ? [dev newBufferWithLength:(size_t)max_m * max_gdn_cdim * 4 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_gdn_qkn  = (max_gdn_qk > 0u) ? [dev newBufferWithLength:(size_t)max_m * max_gdn_qk * 4 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_gdn_yraw = (max_gdn_vd > 0u) ? [dev newBufferWithLength:(size_t)max_m * max_gdn_vd * 4 options:MTLResourceStorageModeShared] : nil;
        uint32_t max_gdn_c32 = (max_m + 31u) >> 5u;
        id<MTLBuffer> b_gdn_tinv = (max_gdn_hv > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_gdn_hv * max_gdn_c32 * 768u * 4u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_gdn_qkt  = (max_gdn_hv > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_gdn_hv * max_gdn_c32 * 768u * 4u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_gdn_gam  = (max_gdn_hv > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_gdn_hv * max_gdn_c32 * 32u * 4u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_gdn_beta = (max_gdn_hv > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_gdn_hv * max_gdn_c32 * 32u * 4u options:MTLResourceStorageModeShared] : nil;
        uint32_t max_moe_slots = std::max(1u, max_m * std::max(top_k, 1u));
        uint32_t max_moe_tiles = ((max_moe_slots + 15u) / 16u) + std::max(num_experts, 1u);
        uint32_t max_moe_inter = 1u;
        for (const auto& ly : layers) if (ly.is_moe) max_moe_inter = std::max(max_moe_inter, ly.moe_inter);
        id<MTLBuffer> b_hc_low_bf   = (hc_count > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_m * std::max(hc_lowrank, 64u) * 2 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_hc_low_i8   = (hc_count > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_m * std::max(hc_lowrank, 64u) options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_hc_low_sb   = (hc_count > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_m * ((std::max(hc_lowrank, 64u) + 31u) / 32u) * 8 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_ids_bat = (num_experts > 0u) ? [dev newBufferWithLength:(size_t)max_moe_slots * 4 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_w_bat   = (num_experts > 0u) ? [dev newBufferWithLength:(size_t)max_moe_slots * 4 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_stoks   = (num_experts > 0u) ? [dev newBufferWithLength:(size_t)max_moe_slots * 4 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_inv     = (num_experts > 0u) ? [dev newBufferWithLength:(size_t)max_moe_slots * 4 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_tiles   = (num_experts > 0u) ? [dev newBufferWithLength:(size_t)max_moe_tiles * 16 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_ntiles  = (num_experts > 0u) ? [dev newBufferWithLength:16 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_act_i8  = (num_experts > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_moe_slots * max_moe_inter options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_act_sb  = (num_experts > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_moe_slots * ((max_moe_inter + 31u) / 32u) * 8 options:MTLResourceStorageModeShared] : nil;
        uint32_t sdn_slots = nax_eng.has_m5_nax ? max_moe_slots : std::min<uint32_t>(max_moe_slots, 16u * std::max(top_k, 1u));
        id<MTLBuffer> b_moe_sdn     = (num_experts > 0u) ? [dev newBufferWithLength:(size_t)sdn_slots * H * 4 options:MTLResourceStorageModeShared] : nil;
        if (spec_on) {
            for (auto& ly : layers) {
                if (ly.kind == 1) {
                    uint32_t cdim = ly.gdn_hk * ly.gdn_dk * 2u + ly.gdn_hv * ly.gdn_dv;
                    ly.gdn_r_qkv = [dev newBufferWithLength:(size_t)16u * cdim * 4 options:MTLResourceStorageModePrivate];
                    ly.gdn_r_a   = [dev newBufferWithLength:(size_t)16u * ly.gdn_hv * 4 options:MTLResourceStorageModePrivate];
                    ly.gdn_r_b   = [dev newBufferWithLength:(size_t)16u * ly.gdn_hv * 4 options:MTLResourceStorageModePrivate];
                }
                if (ly.ple.active && hc_count > 0u) {
                    ly.ple_r_ub = [dev newBufferWithLength:(size_t)16u * hc_count * H * 4 options:MTLResourceStorageModePrivate];
                }
            }
        }
        id<MTLBuffer> b_moe_rot_gi8 = (num_experts > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_moe_slots * H options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_rot_gsb = (num_experts > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_moe_slots * ((H + 31u) / 32u) * 8 options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_rot_ui8 = (num_experts > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_moe_slots * H options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> b_moe_rot_usb = (num_experts > 0u && nax_eng.has_m5_nax) ? [dev newBufferWithLength:(size_t)max_moe_slots * ((H + 31u) / 32u) * 8 options:MTLResourceStorageModeShared] : nil;

        /* Pre-wire all model, PLE, KV, and scratch allocations via MTLResidencySet (eliminates 50-130ms first-CB IOGPU wiring stall!) */
        bool rset_active = false;
        id<MTLResidencySet> model_rset = nil;
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *rdesc = [MTLResidencySetDescriptor new];
            rdesc.label = @"be_model_residency";
            rdesc.initialCapacity = 4096;
            NSError *rerr = nil;
            model_rset = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (model_rset) {
                auto add_b = [&](id<MTLBuffer> b) { if (b != nil) [model_rset addAllocation:b]; };
                auto add_m = [&](const MetalMatrix& m) {
                    add_b(m.w); add_b(m.s); add_b(m.b); add_b(m.b_eff);
                    add_b(m.bias); add_b(m.signs); add_b(m.jt_cs); add_b(m.jt_ocol);
                };
                auto add_hc = [&](const MetalHcBlock& hc) {
                    if (!hc.active) return;
                    add_b(hc.norm); add_m(hc.down); add_m(hc.up); add_m(hc.inject);
                };
                add_m(emb); add_m(head); add_b(final_norm); add_hc(hc_final); add_b(b_iq_grids);
                for (const auto& ly : layers) {
                    add_hc(ly.hc_attn); add_hc(ly.hc_mlp);
                    if (ly.ple.active) {
                        add_m(ly.ple.key_proj); add_m(ly.ple.val_proj);
                        add_b(ly.ple.norm_key); add_b(ly.ple.norm_query); add_b(ly.ple.norm_conv);
                        add_b(ly.ple.conv_w); add_b(ly.ple.conv_st); add_b(ly.ple.b_emb);
                        add_b(ly.ple.b_sidx); add_b(ly.ple.b_grow); add_b(ly.ple.b_shard_table);
                        add_b(ly.ple.b_mults); add_b(ly.ple.b_sizes); add_b(ly.ple.b_offsets); add_b(ly.ple.b_shard_rows);
                        for (const auto& psh : ly.ple.shards) {
                            add_b(psh.res_w); add_b(psh.res_s); add_b(psh.res_b);
                        }
                    }
                    add_b(ly.in_norm); add_b(ly.post_norm); add_b(ly.pre_ff); add_b(ly.post_ff);
                    add_b(ly.q_norm); add_b(ly.k_norm); add_b(ly.q_a_norm); add_b(ly.kv_a_norm);
                    add_b(ly.rope_inv); add_b(ly.expert_bias);
                    add_m(ly.q); add_m(ly.k); add_m(ly.v); add_m(ly.o);
                    add_m(ly.gate); add_m(ly.up); add_m(ly.down); add_m(ly.moe_router);
                    add_m(ly.q_a); add_m(ly.q_b); add_m(ly.kv_a); add_m(ly.kv_b);
                    add_m(ly.shared_gate); add_m(ly.shared_up); add_m(ly.shared_down); add_m(ly.shared_expert_gate);
                    add_b(ly.moe_gq); add_b(ly.moe_gs_b); add_b(ly.moe_gb); add_b(ly.moe_gb_eff); add_b(ly.moe_g_su); add_b(ly.moe_g_ocol);
                    add_b(ly.moe_uq); add_b(ly.moe_us_b); add_b(ly.moe_ub); add_b(ly.moe_ub_eff); add_b(ly.moe_u_su); add_b(ly.moe_u_ocol);
                    add_b(ly.moe_dq); add_b(ly.moe_ds_b); add_b(ly.moe_db); add_b(ly.moe_db_eff);
                    add_m(ly.sc_in); add_m(ly.sc_out);
                    add_m(ly.gdn_qkv); add_m(ly.gdn_z); add_m(ly.gdn_a); add_m(ly.gdn_b); add_m(ly.gdn_out);
                    add_b(ly.sc_w); add_b(ly.sc_st);
                    add_b(ly.gdn_cw); add_b(ly.gdn_alog); add_b(ly.gdn_dtb); add_b(ly.gdn_nw); add_b(ly.gdn_cst); add_b(ly.gdn_sst);
                    add_b(ly.gdn_r_qkv); add_b(ly.gdn_r_a); add_b(ly.gdn_r_b); add_b(ly.ple_r_ub);
                    add_b(ly.k_cache); add_b(ly.v_cache); add_b(ly.k_scale); add_b(ly.v_scale);
                }
                id<MTLBuffer> scratch_all[] = {
                    b_ids, b_argm, b_tok_hist, b_dummy, b_moe_ids, b_moe_w, b_x, b_norm, b_q, b_k, b_v, b_ag, b_attn,
                    b_o, b_gate, b_up, b_act, b_down, b_xhad, b_x_row_sc, b_w_row_sc, b_wu_row_sc, b_jt_rg, b_jt_ru, b_sg,
                    b_hc, b_hc_u, b_hc_ub, b_hc_m, b_hc_low, b_hc_alp, b_hc_low_bf, b_hc_low_i8, b_hc_low_sb,
                    b_ple_emb, b_ple_k, b_ple_v, b_log, b_sdpa_split,
                    b_nax_x, b_nax_w, b_nax_xi8, b_nax_xsb, b_gdn_conv, b_gdn_qkn, b_gdn_yraw,
                    b_gdn_tinv, b_gdn_qkt, b_gdn_gam, b_gdn_beta,
                    b_moe_ids_bat, b_moe_w_bat, b_moe_stoks, b_moe_inv, b_moe_tiles, b_moe_ntiles,
                    b_moe_act_i8, b_moe_act_sb, b_moe_sdn, b_moe_rot_gi8, b_moe_rot_gsb, b_moe_rot_ui8, b_moe_rot_usb
                };
                for (id<MTLBuffer> sb : scratch_all) add_b(sb);
                if (df2.loaded) df2.add_to_rset(model_rset);
                [model_rset commit];
                [model_rset requestResidency];
                [queue addResidencySet:model_rset];
                rset_active = true;
            }
        }

        auto ctz_gs = [](uint32_t gs) -> uint32_t {
            uint32_t s = 0; while ((gs >> s) > 1u) ++s; return s;
        };

        struct ActCache {
            id<MTLBuffer> i8_buf = nil;
            id<MTLBuffer> i8_data = nil;
            id<MTLBuffer> i8_scales = nil;
            NSUInteger i8_off = 0;
            uint32_t i8_M = 0, i8_K = 0, i8_mode = 0; /* 0=none, 1=g32, 2=g64, 3=g32_fwht32 */
            id<MTLBuffer> bf_buf = nil;
            NSUInteger bf_off = 0;
            uint32_t bf_M = 0, bf_K = 0;

            void reset() {
                i8_buf = nil; i8_data = nil; i8_scales = nil; i8_off = 0; i8_M = 0; i8_K = 0; i8_mode = 0;
                bf_buf = nil; bf_off = 0; bf_M = 0; bf_K = 0;
            }
            bool hit_i8(id<MTLBuffer> x, NSUInteger x_off, uint32_t M, uint32_t K, uint32_t mode) const {
                return i8_mode != 0u && i8_buf == x && i8_off == x_off && i8_M == M && i8_K == K && i8_mode == mode;
            }
            void set_i8(id<MTLBuffer> x, NSUInteger x_off, uint32_t M, uint32_t K, uint32_t mode,
                        id<MTLBuffer> data_b = nil, id<MTLBuffer> scale_b = nil) {
                i8_buf = x; i8_off = x_off; i8_M = M; i8_K = K; i8_mode = mode;
                i8_data = data_b; i8_scales = scale_b;
            }
            bool hit_bf(id<MTLBuffer> x, NSUInteger x_off, uint32_t M, uint32_t K) const {
                return bf_buf != nil && bf_buf == x && bf_off == x_off && bf_M == M && bf_K == K;
            }
            void set_bf(id<MTLBuffer> x, NSUInteger x_off, uint32_t M, uint32_t K) {
                bf_buf = x; bf_off = x_off; bf_M = M; bf_K = K;
            }
        } ac;
        auto inv_i8 = [&](id<MTLBuffer> buf) {
            if (buf == nil || buf == ac.i8_buf || buf == ac.i8_data || buf == ac.i8_scales || buf == b_nax_xi8) {
                ac.i8_buf = nil; ac.i8_data = nil; ac.i8_scales = nil; ac.i8_off = 0; ac.i8_M = 0; ac.i8_K = 0; ac.i8_mode = 0;
            }
            if (buf == nil || buf == ac.bf_buf || buf == b_nax_x) {
                ac.bf_buf = nil; ac.bf_off = 0; ac.bf_M = 0; ac.bf_K = 0;
            }
        };
        const bool allow_fullk_i8 = (getenv("BE_FULLK_I8") == nullptr || atoi(getenv("BE_FULLK_I8")) != 0);
        auto can_fullk_aff = [&](const MetalMatrix& w, uint32_t M, bool allow_row_i8 = true) -> bool {
            return allow_row_i8 && allow_fullk_i8 && (M >= 256u) && nax_eng.has_m5_nax &&
                   nax_eng.p_nax_quant_x_row_i8 && nax_eng.p_nax_deq_aff_row_i8 && nax_eng.p_nax_i8_fullk_coop &&
                   b_nax_xi8 && b_nax_w && b_x_row_sc && b_w_row_sc &&
                   w.kind == 4u && w.gs >= 32u && (w.K & 63u) == 0u && w.K <= max_k_nax &&
                   w.N >= 256u && w.K >= 2048u && !w.signs;
        };
        auto can_univ_i8 = [&](const MetalMatrix& w) -> bool {
            if ((w.K & 31u) != 0u) return false;
            if (w.kind == 3u || w.kind == 4u || w.kind == 5u || w.kind == 6u || w.kind == 7u ||
                w.kind == 11u || w.kind == 12u || w.kind == 13u || w.kind == 14u ||
                w.kind == 17u || w.kind == 20u || w.kind == 22u) return true;
            if (w.kind == 18u) return (w.gs > 0u) && ((w.gs & (w.gs - 1u)) == 0u);
            if (w.kind == 8u || w.kind == 9u || w.kind == 10u || w.kind == 15u || w.kind == 16u) return (w.K & 255u) == 0u;
            if (w.kind == 19u) return (w.gs > 0u) && ((w.K % w.gs) == 0u);
            return false;
        };
        auto lin_i8_mode = [&](const MetalMatrix& w, uint32_t M, bool allow_row_i8 = true) -> uint32_t {
            if (M < 64u || !nax_eng.has_m5_nax || !b_nax_xi8 || !b_nax_xsb || w.K > max_k_nax) return 0u;
            if (w.signs && w.kind != 21 && w.had_block >= 64u && (w.K % w.had_block) == 0u) return 0u;
            if (w.kind == 4u && w.N <= 16u && (w.K & 63u) == 0u && (w.gs & 31u) == 0u && nax_eng.p_aff_smalln) return 0u;
            if (can_fullk_aff(w, M, allow_row_i8)) return 0u;
            if (w.kind == 4u && w.gs == 64u && (w.K & 63u) == 0u && w.bits <= 8u &&
                nax_eng.p_quant_rows_qi8_g64 && nax_eng.p_nax_aff64[w.bits]) return 2u;
            if (nax_eng.p_quant_rows_qi8 && nax_eng.p_nax_i8_64x64 && can_univ_i8(w)) {
                return (w.kind == 20u && w.had_block == 32u) ? 3u : 1u;
            }
            return 0u;
        };

        enum ProfComp { PC_EMBED = 0, PC_NORM_HC, PC_QKV, PC_ATTN_KV, PC_GDN_SSM, PC_MOE_MLP, PC_PLE_GPU, PC_LM_HEAD, PC_COUNT };
        struct MetalProfAcc {
            double total_ms = 0.0, gpu_ms = 0.0, ple_ssd_ms = 0.0, draft_ms = 0.0, verify_ms = 0.0;
            double comp[PC_COUNT] = {0.0};
            uint64_t dispatches = 0, barriers = 0, steps = 0;
        } prof_pf, prof_dec;
        MetalProfAcc* cur_prof = &prof_pf;
        bool g_use_conc = false;
        auto conc_barrier = [&](id<MTLComputeCommandEncoder> enc) {
            if (g_use_conc) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (cur_prof) cur_prof->barriers++;
            }
        };
        auto uses_xhad = [](const MetalMatrix& w) -> bool {
            return (w.signs != nil && w.kind != 21) || w.kind == 20 || w.kind == 21;
        };

        auto enc_lin = [&](id<MTLComputeCommandEncoder> enc, const MetalMatrix& w, id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off, uint32_t M, bool allow_row_i8 = true) {
            bool bias_done = false;
            if (w.signs && w.kind != 21 && w.had_block >= 64u && (w.K % w.had_block) == 0u) {
                struct { uint32_t M, K, blk, inv; } php = { M, w.K, w.had_block, 0u };
                [enc setComputePipelineState:p_phad];
                [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:w.signs offset:0 atIndex:1];
                [enc setBuffer:b_xhad offset:0 atIndex:2]; [enc setBytes:&php length:sizeof(php) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(w.K / w.had_block, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                conc_barrier(enc);
                inv_i8(b_xhad);
                x = b_xhad; x_off = 0;
            }
            uint32_t gsh = w.gs ? ctz_gs(w.gs) : 6u;
            struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } gp = { M, w.N, w.K, w.bits, w.gs, w.wpr, 0u, gsh };
            const bool simd_eligible = (M >= 17u) && (w.kind == 2u || w.kind == 3u || w.kind == 4u || w.kind == 11u || w.kind == 17u || w.kind == 22u);
            if (M >= 17u && w.kind == 2u && w.N <= 32u && (w.K & 3u) == 0u && nax_eng.p_bf16_smalln) {
                bool use_bf_x = ac.hit_bf(x, x_off, M, w.K);
                struct { uint32_t M, N, K, xbf; } snp = { M, w.N, w.K, use_bf_x ? 1u : 0u };
                [enc setComputePipelineState:nax_eng.p_bf16_smalln];
                [enc setBuffer:w.w offset:0 atIndex:0];
                [enc setBuffer:(use_bf_x ? b_nax_x : x) offset:(use_bf_x ? 0 : x_off) atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2];
                [enc setBytes:&snp length:sizeof(snp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (M >= 17u && w.kind == 4u && w.N <= 16u && (w.K & 63u) == 0u && (w.gs & 31u) == 0u && nax_eng.p_aff_smalln) {
                struct { uint32_t M, N, K, bits, gs, wpr, gsh; } snp = { M, w.N, w.K, w.bits, w.gs, w.wpr, gsh };
                [enc setComputePipelineState:nax_eng.p_aff_smalln];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4];
                [enc setBytes:&snp length:sizeof(snp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (can_fullk_aff(w, M, allow_row_i8)) {
                /* Wave 7B-2 SLC-Tiled (n_tile=1024) Full-K INT8 x INT8 -> INT32 execution_simdgroups<8> (smooth RMSNorm inputs!) */
                id<MTLBuffer> xi8_use = b_nax_xi8, xsc_use = b_x_row_sc;
                if (ac.hit_i8(x, x_off, M, w.K, 4u)) {
                    if (ac.i8_data != nil) xi8_use = ac.i8_data;
                    if (ac.i8_scales != nil) xsc_use = ac.i8_scales;
                } else {
                    struct { uint32_t M, K, is_bf; } qp = { M, w.K, 0u };
                    [enc setComputePipelineState:nax_eng.p_nax_quant_x_row_i8];
                    [enc setBuffer:x offset:x_off atIndex:0];
                    [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                    [enc setBuffer:b_x_row_sc offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ac.set_i8(x, x_off, M, w.K, 4u, b_nax_xi8, b_x_row_sc);
                }
                const uint32_t n_tile = 1024u;
                for (uint32_t n0 = 0u; n0 < w.N; n0 += n_tile) {
                    uint32_t nc = std::min(n_tile, w.N - n0);
                    struct { uint32_t n0, nc, N, K, bits, wpr, gsh; } dp = { n0, nc, w.N, w.K, w.bits, w.wpr, gsh };
                    [enc setComputePipelineState:nax_eng.p_nax_deq_aff_row_i8];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                    [enc setBuffer:b_nax_w offset:0 atIndex:3]; [enc setBuffer:b_w_row_sc offset:0 atIndex:4];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((nc + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    struct { uint32_t M, nc, N, n0, K, hb, ak; } cp = { M, nc, w.N, n0, w.K, w.bias ? 1u : 0u, 0u };
                    [enc setComputePipelineState:nax_eng.p_nax_i8_fullk_coop];
                    [enc setBuffer:xi8_use offset:0 atIndex:0]; [enc setBuffer:xsc_use offset:0 atIndex:1];
                    [enc setBuffer:b_nax_w offset:0 atIndex:2]; [enc setBuffer:b_w_row_sc offset:0 atIndex:3];
                    [enc setBuffer:(w.bias ? w.bias : b_dummy) offset:0 atIndex:4];
                    [enc setBuffer:y offset:y_off atIndex:5]; [enc setBytes:&cp length:sizeof(cp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((nc + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bias_done = true;
            } else if (M >= 64u && nax_eng.has_m5_nax && b_nax_xi8 && b_nax_xsb && w.K <= max_k_nax &&
                w.kind == 4u && w.gs == 64u && (w.K & 63u) == 0u && w.bits <= 8u &&
                nax_eng.p_quant_rows_qi8_g64 && nax_eng.p_nax_aff64[w.bits]) {
                /* Zero-DRAM-Weight-Staging M5 Metal 4.0 INT8 NAX (cached activation quant + 1-fop b_eff!) */
                id<MTLBuffer> xi8_use = b_nax_xi8, xsb_use = b_nax_xsb;
                if (ac.hit_i8(x, x_off, M, w.K, 2u)) {
                    if (ac.i8_data != nil) xi8_use = ac.i8_data;
                    if (ac.i8_scales != nil) xsb_use = ac.i8_scales;
                } else {
                    struct { uint32_t M, K, fw; } qp = { M, w.K, 0u };
                    [enc setComputePipelineState:nax_eng.p_quant_rows_qi8_g64];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                    [enc setBuffer:b_nax_xsb offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(((w.K / 64u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ac.set_i8(x, x_off, M, w.K, 2u, b_nax_xi8, b_nax_xsb);
                }
                const uint32_t hb_flags = ((w.b_eff != nil) ? 6u : 0u) | (w.bias ? 1u : 0u);
                struct {
                    uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; uint32_t hb;
                    uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                } np = { 4u, M, w.N, w.K, w.bits, w.gs, w.wpr, gsh, 1.0f, hb_flags, 0u, 0u, 0u, 0u, 0, 0, 0, 0 };
                const uint32_t tg128 = ((w.N + 63u) / 64u) * ((M + 127u) / 128u);
                const bool use_bm128 = (M >= 128u) && (nax_eng.p_nax_aff128[w.bits] != nil) && (tg128 >= 40u);
                [enc setComputePipelineState:(use_bm128 ? nax_eng.p_nax_aff128[w.bits] : nax_eng.p_nax_aff64[w.bits])];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                [enc setBuffer:(w.b_eff ? w.b_eff : w.b) offset:0 atIndex:2];
                [enc setBuffer:xi8_use offset:0 atIndex:3]; [enc setBuffer:xsb_use offset:0 atIndex:4];
                [enc setBuffer:(w.bias ? w.bias : b_dummy) offset:0 atIndex:5]; [enc setBuffer:y offset:y_off atIndex:6];
                [enc setBytes:&np length:sizeof(np) atIndex:7];
                if (use_bm128) {
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                bias_done = true;
            } else if (M >= 64u && nax_eng.has_m5_nax && b_nax_xi8 && b_nax_xsb && w.K <= max_k_nax &&
                       nax_eng.p_quant_rows_qi8 && nax_eng.p_nax_i8_64x64 && can_univ_i8(w)) {
                /* Zero-DRAM-Weight-Staging Universal M5 INT8 NAX (ALL 31 GGUF codecs + NF4 + FP8 + NVFP4/MXFP4/MXFP8 + JANGH2 + Affine!) */
                uint32_t need_fw = (w.kind == 20u && w.had_block == 32u) ? 1u : 0u;
                uint32_t need_mode = need_fw ? 3u : 1u;
                id<MTLBuffer> xi8_use = b_nax_xi8, xsb_use = b_nax_xsb;
                if (ac.hit_i8(x, x_off, M, w.K, need_mode)) {
                    if (ac.i8_data != nil) xi8_use = ac.i8_data;
                    if (ac.i8_scales != nil) xsb_use = ac.i8_scales;
                } else {
                    struct { uint32_t M, K, fw; } qp = { M, w.K, need_fw };
                    [enc setComputePipelineState:nax_eng.p_quant_rows_qi8];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                    [enc setBuffer:b_nax_xsb offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(((w.K / 32u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ac.set_i8(x, x_off, M, w.K, need_mode, b_nax_xi8, b_nax_xsb);
                }
                struct {
                    uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; uint32_t hb;
                    uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                } np = { (uint32_t)w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, gsh, w.global_mult, w.bias ? 1u : 0u, 0u, 0u, 0u, 0u, 0, 0, 0, 0 };
                const uint32_t tg128 = ((w.N + 63u) / 64u) * ((M + 127u) / 128u);
                const bool use_bm128 = (M >= 128u) && (nax_eng.p_nax_i8_128x64 != nil) && (tg128 >= 40u);
                [enc setComputePipelineState:(use_bm128 ? nax_eng.p_nax_i8_128x64 : nax_eng.p_nax_i8_64x64)];
                [enc setBuffer:w.w offset:0 atIndex:0];
                [enc setBuffer:(w.s ? w.s : b_dummy) offset:0 atIndex:1];
                [enc setBuffer:(w.b ? w.b : b_dummy) offset:0 atIndex:2];
                [enc setBuffer:xi8_use offset:0 atIndex:3]; [enc setBuffer:xsb_use offset:0 atIndex:4];
                [enc setBuffer:(w.bias ? w.bias : b_dummy) offset:0 atIndex:5];
                [enc setBuffer:b_iq_grids offset:0 atIndex:6]; [enc setBuffer:b_dummy offset:0 atIndex:7];
                [enc setBuffer:b_dummy offset:0 atIndex:8]; [enc setBuffer:b_dummy offset:0 atIndex:9];
                [enc setBuffer:y offset:y_off atIndex:10]; [enc setBytes:&np length:sizeof(np) atIndex:11];
                if (use_bm128) {
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                bias_done = true;
            } else if (simd_eligible && M >= 64u && p_nax_coop && p_nax_f2bf && p_nax_deq_bf && b_nax_x && b_nax_w && w.K <= max_k_nax) {
                if (!ac.hit_bf(x, x_off, M, w.K)) {
                    uint32_t nx = M * w.K, nx4 = (nx + 3u) >> 2u;
                    [enc setComputePipelineState:p_nax_f2bf];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_nax_x offset:0 atIndex:1];
                    [enc setBytes:&nx length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ac.set_bf(x, x_off, M, w.K);
                }
                if (w.kind == 2u) {
                    struct { uint32_t M, nc, N, n0, K; } cp = { M, w.N, w.N, 0u, w.K };
                    const uint32_t tg128 = ((w.N + 63u) / 64u) * ((M + 127u) / 128u);
                    const bool use_bf64 = (nax_eng.p_nax_bf16_64 != nil) && (tg128 < 40u);
                    [enc setComputePipelineState:(use_bf64 ? nax_eng.p_nax_bf16_64 : p_nax_coop)];
                    [enc setBuffer:b_nax_x offset:0 atIndex:0]; [enc setBuffer:w.w offset:0 atIndex:1];
                    [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                    if (use_bf64) {
                        [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    for (uint32_t n0 = 0u; n0 < w.N; n0 += 2048u) {
                        uint32_t nc = std::min<uint32_t>(2048u, w.N - n0);
                        uint32_t tot16 = nc * ((w.K + 15u) >> 4u);
                        struct { uint32_t kind, n0, nc, N, K, bits, gs, wpr, gsh; float gm; } dp = {
                            (uint32_t)w.kind, n0, nc, w.N, w.K, w.bits, w.gs, w.wpr, gsh, w.global_mult
                        };
                        [enc setComputePipelineState:p_nax_deq_bf];
                        [enc setBuffer:w.w offset:0 atIndex:0];
                        [enc setBuffer:(w.s ? w.s : b_dummy) offset:0 atIndex:1];
                        [enc setBuffer:(w.b ? w.b : b_dummy) offset:0 atIndex:2];
                        [enc setBuffer:b_nax_w offset:0 atIndex:3];
                        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(tot16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        struct { uint32_t M, nc, N, n0, K; } cp = { M, nc, w.N, n0, w.K };
                        [enc setComputePipelineState:p_nax_coop];
                        [enc setBuffer:b_nax_x offset:0 atIndex:0]; [enc setBuffer:b_nax_w offset:0 atIndex:1];
                        [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((nc + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            } else if (simd_eligible) {
                struct { uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; } sp = { (uint32_t)w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, gsh, w.global_mult };
                [enc setComputePipelineState:(p_qnax64 ? p_qnax64 : p_qsimd32)];
                [enc setBuffer:w.w offset:0 atIndex:0];
                [enc setBuffer:(w.s ? w.s : b_dummy) offset:0 atIndex:1];
                [enc setBuffer:(w.b ? w.b : b_dummy) offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (w.kind == 4 && M >= 2u && M <= 16u && p_qaff16_bm8 &&
                       (getenv("BE_NO_AFF_BM8") == nullptr || atoi(getenv("BE_NO_AFF_BM8")) == 0) &&
                       (w.bits == 2u || w.bits == 4u || w.bits == 6u || w.bits == 8u) &&
                       (w.K & 15u) == 0u && (w.gs & 15u) == 0u) {
                [enc setComputePipelineState:p_qaff16_bm8];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (w.kind == 4 && M >= 2u && (w.bits == 2u || w.bits == 4u || w.bits == 6u || w.bits == 8u) && (w.K & 15u) == 0u && (w.gs & 15u) == 0u) {
                [enc setComputePipelineState:p_qaff16_sx4];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 15u) / 16u, (M + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (w.kind == 4 && M >= 2u && (w.bits == 3u || w.bits == 5u) && (w.K & 31u) == 0u && (w.gs & 31u) == 0u) {
                [enc setComputePipelineState:p_qaff32_sx4];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 15u) / 16u, (M + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (w.kind == 4 && (w.bits == 2u || w.bits == 4u || w.bits == 6u || w.bits == 8u) && (w.K & 15u) == 0u && (w.gs & 15u) == 0u) {
                [enc setComputePipelineState:p_qmv4r];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (w.kind == 4 && (w.bits == 3u || w.bits == 5u) && (w.K & 31u) == 0u && (w.gs & 31u) == 0u) {
                [enc setComputePipelineState:p_qmv5_2r];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (w.kind == 4) {
                [enc setComputePipelineState:p_gaff];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (w.kind == 11) {
                [enc setComputePipelineState:p_gfp8];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3]; [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (w.kind == 17) {
                struct { uint32_t M, N, K, nv, ak; float gm0, gm1; } fp4p = { M, w.N, w.K, w.bits, 0u, w.global_mult, 1.0f };
                [enc setComputePipelineState:p_gfp4];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3]; [enc setBytes:&fp4p length:sizeof(fp4p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (w.kind == 18) {
                [enc setComputePipelineState:p_gnf4];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:x_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (w.kind == 19) {
                [enc setComputePipelineState:p_gguf_ext];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:b_iq_grids offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3]; [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (w.kind == 20) {
                id<MTLBuffer> xin = x; NSUInteger xin_off = x_off;
                if (w.had_block == 32u) {
                    struct { uint32_t n, kind; } fp = { w.K, 0u };
                    [enc setComputePipelineState:p_fwht32];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xhad offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(w.K >> 5u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    conc_barrier(enc);
                    inv_i8(b_xhad);
                    xin = b_xhad; xin_off = 0;
                }
                if (M >= 64u && p_nax_coop && p_nax_f2bf && p_nax_deq_bf && b_nax_x && b_nax_w && w.K <= max_k_nax) {
                    if (!ac.hit_bf(xin, xin_off, M, w.K)) {
                        uint32_t nx = M * w.K, nx4 = (nx + 3u) >> 2u;
                        [enc setComputePipelineState:p_nax_f2bf];
                        [enc setBuffer:xin offset:xin_off atIndex:0]; [enc setBuffer:b_nax_x offset:0 atIndex:1];
                        [enc setBytes:&nx length:4 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ac.set_bf(xin, xin_off, M, w.K);
                    }
                    for (uint32_t n0 = 0u; n0 < w.N; n0 += 2048u) {
                        uint32_t nc = std::min<uint32_t>(2048u, w.N - n0);
                        uint32_t tot16 = nc * ((w.K + 15u) >> 4u);
                        struct { uint32_t kind, n0, nc, N, K, bits, gs, wpr, gsh; float gm; } dp = {
                            20u, n0, nc, w.N, w.K, w.bits, w.gs, w.wpr, gsh, 1.0f
                        };
                        [enc setComputePipelineState:p_nax_deq_bf];
                        [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:b_dummy offset:0 atIndex:2];
                        [enc setBuffer:b_nax_w offset:0 atIndex:3]; [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(tot16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        struct { uint32_t M, nc, N, n0, K; } cp = { M, nc, w.N, n0, w.K };
                        [enc setComputePipelineState:p_nax_coop];
                        [enc setBuffer:b_nax_x offset:0 atIndex:0]; [enc setBuffer:b_nax_w offset:0 atIndex:1];
                        [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((nc + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else if (M >= 17u) {
                    struct { uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; } sp = { 20u, M, w.N, w.K, w.bits, w.gs, w.wpr, gsh, 1.0f };
                    [enc setComputePipelineState:(p_qnax64 ? p_qnax64 : p_qsimd32)];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:b_dummy offset:0 atIndex:2];
                    [enc setBuffer:xin offset:xin_off atIndex:3]; [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (M >= 2u) {
                    [enc setComputePipelineState:p_qjh_bm8];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                    [enc setBuffer:xin offset:xin_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3]; [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_gjangh];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                    [enc setBuffer:xin offset:xin_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3]; [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (w.kind == 21) {
                struct { uint32_t M, K, O, hc, ho; } rp = { M, w.K, w.gs, w.jt_cs ? 1u : 0u, w.jt_ocol ? 1u : 0u };
                [enc setComputePipelineState:p_jt_rot];
                [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:w.signs offset:0 atIndex:1];
                [enc setBuffer:(w.jt_cs ? w.jt_cs : b_dummy) offset:0 atIndex:2];
                [enc setBuffer:(w.jt_ocol ? w.jt_ocol : b_dummy) offset:0 atIndex:3];
                [enc setBuffer:b_xhad offset:0 atIndex:4]; [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(w.K >> 7u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                conc_barrier(enc);
                inv_i8(b_xhad);
                struct { uint32_t M, N, K, W, O, b2, mul, ho; float mu0, mu1, isd0, isd1; } jp = {
                    M, w.N, w.K, w.wpr, w.gs, w.jangt_p.b2, w.jangt_p.mul, (w.jt_ocol && w.b) ? 1u : 0u,
                    w.jangt_p.mu0, w.jangt_p.mu1, w.jangt_p.inv_sd0, w.jangt_p.inv_sd1
                };
                if (M >= 64u && nax_eng.has_m5_nax && b_nax_xi8 && b_nax_xsb && w.K <= max_k_nax &&
                    (w.K & 31u) == 0u && nax_eng.p_quant_rows_qi8 && nax_eng.p_nax_i8_64x64) {
                    struct { uint32_t M, K, fw; } qp = { M, w.K, 0u };
                    [enc setComputePipelineState:nax_eng.p_quant_rows_qi8];
                    [enc setBuffer:b_xhad offset:0 atIndex:0]; [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                    [enc setBuffer:b_nax_xsb offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(((w.K / 32u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    struct {
                        uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; uint32_t hb;
                        uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                    } np = {
                        21u, M, w.N, w.K, w.bits, w.gs, w.wpr, gsh, 1.0f, w.bias ? 1u : 0u,
                        w.gs, w.jangt_p.b2, w.jangt_p.mul, (w.jt_ocol && w.b) ? 1u : 0u,
                        w.jangt_p.mu0, w.jangt_p.mu1, w.jangt_p.inv_sd0, w.jangt_p.inv_sd1
                    };
                    const uint32_t tg128 = ((w.N + 63u) / 64u) * ((M + 127u) / 128u);
                    const bool use_bm128 = (M >= 128u) && (nax_eng.p_nax_i8_128x64 != nil) && (tg128 >= 40u);
                    [enc setComputePipelineState:(use_bm128 ? nax_eng.p_nax_i8_128x64 : nax_eng.p_nax_i8_64x64)];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                    [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_nax_xi8 offset:0 atIndex:3];
                    [enc setBuffer:b_nax_xsb offset:0 atIndex:4]; [enc setBuffer:(w.bias ? w.bias : b_dummy) offset:0 atIndex:5];
                    [enc setBuffer:b_iq_grids offset:0 atIndex:6]; [enc setBuffer:x offset:x_off atIndex:7];
                    [enc setBuffer:(w.jt_ocol ? w.jt_ocol : b_dummy) offset:0 atIndex:8];
                    [enc setBuffer:(w.b ? w.b : b_dummy) offset:0 atIndex:9];
                    [enc setBuffer:y offset:y_off atIndex:10]; [enc setBytes:&np length:sizeof(np) atIndex:11];
                    if (use_bm128) {
                        [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    bias_done = true;
                } else if (M >= 2u) {
                    [enc setComputePipelineState:p_qjt_bm8];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                    [enc setBuffer:(w.jt_ocol ? w.jt_ocol : b_dummy) offset:0 atIndex:2];
                    [enc setBuffer:(w.b ? w.b : b_dummy) offset:0 atIndex:3];
                    [enc setBuffer:x offset:x_off atIndex:4]; [enc setBuffer:b_xhad offset:0 atIndex:5];
                    [enc setBuffer:y offset:y_off atIndex:6]; [enc setBytes:&jp length:sizeof(jp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_gjangt];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                    [enc setBuffer:(w.jt_ocol ? w.jt_ocol : b_dummy) offset:0 atIndex:2];
                    [enc setBuffer:(w.b ? w.b : b_dummy) offset:0 atIndex:3];
                    [enc setBuffer:x offset:x_off atIndex:4]; [enc setBuffer:b_xhad offset:0 atIndex:5];
                    [enc setBuffer:y offset:y_off atIndex:6]; [enc setBytes:&jp length:sizeof(jp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (w.kind == 22) {
                if (M >= 64u && nax_eng.has_m5_nax && b_nax_xi8 && b_nax_xsb && w.K <= max_k_nax &&
                    (w.K & 31u) == 0u && nax_eng.p_quant_rows_qi8 && nax_eng.p_nax_i8_64x64) {
                    struct { uint32_t M, K, fw; } qp = { M, w.K, 0u };
                    [enc setComputePipelineState:nax_eng.p_quant_rows_qi8];
                    [enc setBuffer:b_xhad offset:0 atIndex:0]; [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                    [enc setBuffer:b_nax_xsb offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(((w.K / 32u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    struct {
                        uint32_t kind, M, N, K, bits, gs, wpr, gsh; float gm; uint32_t hb;
                        uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                    } np = {
                        21u, M, w.N, w.K, w.bits, w.gs, w.wpr, gsh, 1.0f, w.bias ? 1u : 0u,
                        w.gs, w.jangt_p.b2, w.jangt_p.mul, (w.jt_ocol && w.b) ? 1u : 0u,
                        w.jangt_p.mu0, w.jangt_p.mu1, w.jangt_p.inv_sd0, w.jangt_p.inv_sd1
                    };
                    const uint32_t tg128 = ((w.N + 63u) / 64u) * ((M + 127u) / 128u);
                    const bool use_bm128 = (M >= 128u) && (nax_eng.p_nax_i8_128x64 != nil) && (tg128 >= 40u);
                    [enc setComputePipelineState:(use_bm128 ? nax_eng.p_nax_i8_128x64 : nax_eng.p_nax_i8_64x64)];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                    [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_nax_xi8 offset:0 atIndex:3];
                    [enc setBuffer:b_nax_xsb offset:0 atIndex:4]; [enc setBuffer:(w.bias ? w.bias : b_dummy) offset:0 atIndex:5];
                    [enc setBuffer:b_iq_grids offset:0 atIndex:6]; [enc setBuffer:x offset:x_off atIndex:7];
                    [enc setBuffer:(w.jt_ocol ? w.jt_ocol : b_dummy) offset:0 atIndex:8];
                    [enc setBuffer:(w.b ? w.b : b_dummy) offset:0 atIndex:9];
                    [enc setBuffer:y offset:y_off atIndex:10]; [enc setBytes:&np length:sizeof(np) atIndex:11];
                    if (use_bm128) {
                        [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    bias_done = true;
                } else if (M >= 2u) {
                    [enc setComputePipelineState:p_qmxfp8_bm8];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                    [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3]; [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_gmxfp8];
                    [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1];
                    [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3]; [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (w.kind == 2 && M == 1u && w.N <= 512u && (w.K & 7u) == 0u && p_gbf_2r) {
                [enc setComputePipelineState:p_gbf_2r];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1]; [enc setBuffer:y offset:y_off atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (w.kind == 2 && M >= 2u) {
                [enc setComputePipelineState:p_gbf_bm8];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1]; [enc setBuffer:y offset:y_off atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                id<MTLComputePipelineState> pl = p_gbf;
                NSUInteger tptg = 256;
                if (w.kind == 1) pl = p_gf32;
                else if (w.kind == 2) { pl = p_gbf; tptg = 64; }
                else if (w.kind == 3) { pl = p_gf16; tptg = 64; }
                else if (w.kind == 5) pl = p_gq40;
                else if (w.kind == 6) pl = p_gq50;
                else if (w.kind == 7) pl = p_gq80;
                else if (w.kind == 8) pl = p_gq4k;
                else if (w.kind == 9) pl = p_gq5k;
                else if (w.kind == 10) pl = p_gq6k;
                else if (w.kind == 12) pl = p_giq4;
                else if (w.kind == 13) pl = p_gq41;
                else if (w.kind == 14) pl = p_gq51;
                else if (w.kind == 15) pl = p_gq2k;
                else if (w.kind == 16) pl = p_gq3k;
                [enc setComputePipelineState:pl];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1]; [enc setBuffer:y offset:y_off atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
            }
            if (w.bias && !bias_done) {
                conc_barrier(enc);
                struct { uint32_t M, N; } bp = { M, w.N };
                [enc setComputePipelineState:p_bias];
                [enc setBuffer:y offset:y_off atIndex:0]; [enc setBuffer:w.bias offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * w.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            inv_i8(y);
        };

        const float eff_attn_scale = (direct_attn_scale > 0.0f) ? direct_attn_scale : (attn_scale_mult / sqrtf((float)HD));

        auto gather_ple_rows = [&](MetalPleBlock& pl, const int32_t* toks, uint32_t M) {
            const uint32_t n_heads_tot = (uint32_t)pl.sizes.size();
            const uint32_t head_dim = (n_heads_tot > 0u) ? (pl.ple_dim / n_heads_tot) : 0u;
            std::vector<int32_t> hist;
            hist.reserve(M + 2);
            hist.push_back(pl.hist_prev2);
            hist.push_back(pl.hist_prev1);
            for (uint32_t m = 0; m < M; ++m) hist.push_back(toks[m]);

            const bool use_gpu_vram = pl.vram_all_ready && pl.b_sidx != nil && pl.b_grow != nil && pl.b_shard_table != nil && nax_eng.p_ple_vram_gather != nil;
            if (use_gpu_vram) {
                uint32_t* sidx_out = (uint32_t*)[pl.b_sidx contents];
                uint32_t* grow_out = (uint32_t*)[pl.b_grow contents];
                size_t tot_slots = (size_t)M * n_heads_tot;
                memset(sidx_out, 0xFF, tot_slots * 4);
                memset(grow_out, 0, tot_slots * 4);
                for (uint32_t m = 0; m < M; ++m) {
                    uint32_t t = 2u + m;
                    int32_t sh[4] = { pl.eos_id, pl.eos_id, pl.eos_id, pl.eos_id };
                    sh[0] = hist[t];
                    for (uint32_t shift = 1u; shift < pl.ngram_size && shift < 4u; ++shift) {
                        if (shift <= t) {
                            bool hit_eos = false;
                            for (uint32_t k = t - shift; k < t; ++k) if (hist[k] == pl.eos_id) { hit_eos = true; break; }
                            if (!hit_eos) sh[shift] = hist[t - shift];
                        }
                    }
                    uint64_t umixed = (uint64_t)(int64_t)sh[0] * (uint64_t)pl.mults[0];
                    for (uint32_t pos = 1u; pos < pl.ngram_size && pos < pl.mults.size(); ++pos) {
                        umixed ^= (uint64_t)(int64_t)sh[pos] * (uint64_t)pl.mults[pos];
                        int64_t smixed = (int64_t)umixed;
                        for (uint32_t j = 0; j < pl.heads_per_ngram; ++j) {
                            uint32_t h = (pos - 1u) * pl.heads_per_ngram + j;
                            if (h >= n_heads_tot) break;
                            int64_t sz = pl.sizes[h];
                            int64_t rem = smixed % sz;
                            if (rem < 0) rem += sz;
                            uint64_t grow = (uint64_t)(rem + (h < pl.offsets.size() ? pl.offsets[h] : 0));
                            uint32_t sidx = 0;
                            while (sidx < pl.shards.size() && grow >= pl.shards[sidx].rows) {
                                grow -= pl.shards[sidx].rows;
                                ++sidx;
                            }
                            size_t slot = (size_t)m * n_heads_tot + h;
                            if (sidx < pl.shards.size()) {
                                sidx_out[slot] = sidx;
                                grow_out[slot] = (uint32_t)grow;
                            }
                        }
                    }
                }
                pl.hist_prev2 = hist[hist.size() - 2];
                pl.hist_prev1 = hist[hist.size() - 1];
                return;
            }

            /* SSD_FNOCACHE (or mixed) path: compute all keys, sort + deduplicate (sidx, grow) for SSD locality,
             * then issue up to 8 parallel lock-free pread() threads and scatter unpacked rows into dst! */
            float* dst = (float*)[(pl.b_emb ? pl.b_emb : b_ple_emb) contents];
            struct PleReq { uint64_t key; uint32_t m, h; };
            std::vector<PleReq> reqs;
            reqs.reserve((size_t)M * n_heads_tot);
            for (uint32_t m = 0; m < M; ++m) {
                uint32_t t = 2u + m;
                int32_t sh[4] = { pl.eos_id, pl.eos_id, pl.eos_id, pl.eos_id };
                sh[0] = hist[t];
                for (uint32_t shift = 1u; shift < pl.ngram_size && shift < 4u; ++shift) {
                    if (shift <= t) {
                        bool hit_eos = false;
                        for (uint32_t k = t - shift; k < t; ++k) if (hist[k] == pl.eos_id) { hit_eos = true; break; }
                        if (!hit_eos) sh[shift] = hist[t - shift];
                    }
                }
                uint64_t umixed = (uint64_t)(int64_t)sh[0] * (uint64_t)pl.mults[0];
                for (uint32_t pos = 1u; pos < pl.ngram_size && pos < pl.mults.size(); ++pos) {
                    umixed ^= (uint64_t)(int64_t)sh[pos] * (uint64_t)pl.mults[pos];
                    int64_t smixed = (int64_t)umixed;
                    for (uint32_t j = 0; j < pl.heads_per_ngram; ++j) {
                        uint32_t h = (pos - 1u) * pl.heads_per_ngram + j;
                        if (h >= n_heads_tot) break;
                        int64_t sz = pl.sizes[h];
                        int64_t rem = smixed % sz;
                        if (rem < 0) rem += sz;
                        uint64_t grow = (uint64_t)(rem + (h < pl.offsets.size() ? pl.offsets[h] : 0));
                        uint32_t sidx = 0;
                        while (sidx < pl.shards.size() && grow >= pl.shards[sidx].rows) {
                            grow -= pl.shards[sidx].rows;
                            ++sidx;
                        }
                        if (sidx >= pl.shards.size()) {
                            memset(dst + (size_t)m * pl.ple_dim + (size_t)h * head_dim, 0, head_dim * 4);
                        } else {
                            reqs.push_back({ ((uint64_t)sidx << 32) | (uint64_t)(uint32_t)grow, m, h });
                        }
                    }
                }
            }
            if (!reqs.empty()) {
                std::sort(reqs.begin(), reqs.end(), [](const PleReq& a, const PleReq& b) { return a.key < b.key; });
                struct PleUnique { uint32_t sidx, grow, first, count; };
                std::vector<PleUnique> uniques;
                uniques.reserve(reqs.size());
                for (size_t i = 0; i < reqs.size(); ) {
                    size_t j = i + 1;
                    while (j < reqs.size() && reqs[j].key == reqs[i].key) ++j;
                    uniques.push_back({ (uint32_t)(reqs[i].key >> 32), (uint32_t)(reqs[i].key & 0xFFFFFFFFu), (uint32_t)i, (uint32_t)(j - i) });
                    i = j;
                }
                struct ShardMeta {
                    int fd_w = -1, fd_s = -1, fd_b = -1;
                    bool is_aff = false;
                    uint32_t wpr = 0, gpr = 0, bits = 0, gs = 0, mask = 0;
                    size_t sc_esz = 2, esz = 2;
                };
                std::vector<ShardMeta> smeta(pl.shards.size());
                for (size_t si = 0; si < pl.shards.size(); ++si) {
                    const auto& psh = pl.shards[si];
                    auto& sm = smeta[si];
                    sm.is_aff = (psh.w.dtype == "U32" && psh.s.len > 0 && psh.b.len > 0);
                    if (sm.is_aff) {
                        sm.wpr = (uint32_t)psh.w.shape[1];
                        sm.gpr = (uint32_t)psh.s.shape[1];
                        sm.bits = (sm.wpr * 32u) / head_dim;
                        sm.gs = head_dim / sm.gpr;
                        sm.mask = (sm.bits >= 32u) ? 0xFFFFFFFFu : ((1u << sm.bits) - 1u);
                        sm.sc_esz = (psh.s.dtype == "F32") ? 4 : 2;
                        if (!psh.res_w) {
                            sm.fd_w = g_mtl_fds.get_fd(psh.w.file);
                            sm.fd_s = g_mtl_fds.get_fd(psh.s.file);
                            sm.fd_b = g_mtl_fds.get_fd(psh.b.file);
                        }
                    } else {
                        sm.esz = (psh.w.dtype == "F32") ? 4 : 2;
                        if (!psh.res_w) sm.fd_w = g_mtl_fds.get_fd(psh.w.file);
                    }
                }
                std::atomic<size_t> next_u{0};
                auto worker = [&]() {
                    std::vector<uint8_t> r_w(512), r_s(128), r_b(128);
                    std::vector<float> tmp(head_dim);
                    for (;;) {
                        size_t ui = next_u.fetch_add(1, std::memory_order_relaxed);
                        if (ui >= uniques.size()) break;
                        const auto& u = uniques[ui];
                        const auto& psh = pl.shards[u.sidx];
                        const auto& sm = smeta[u.sidx];
                        uint64_t grow = (uint64_t)u.grow;
                        if (sm.is_aff) {
                            const uint32_t* wp = nullptr;
                            const uint8_t* sp_b = nullptr;
                            const uint8_t* bp_b = nullptr;
                            if (psh.res_w) {
                                wp = (const uint32_t*)[psh.res_w contents] + grow * sm.wpr;
                                sp_b = (const uint8_t*)[psh.res_s contents] + grow * sm.gpr * sm.sc_esz;
                                bp_b = (const uint8_t*)[psh.res_b contents] + grow * sm.gpr * sm.sc_esz;
                            } else {
                                if (r_w.size() < (size_t)sm.wpr * 4) r_w.resize((size_t)sm.wpr * 4);
                                if (r_s.size() < (size_t)sm.gpr * sm.sc_esz) { r_s.resize((size_t)sm.gpr * sm.sc_esz); r_b.resize((size_t)sm.gpr * sm.sc_esz); }
                                g_mtl_fds.read_at_fd(sm.fd_w, psh.w.off + grow * sm.wpr * 4, r_w.data(), (size_t)sm.wpr * 4);
                                g_mtl_fds.read_at_fd(sm.fd_s, psh.s.off + grow * sm.gpr * sm.sc_esz, r_s.data(), (size_t)sm.gpr * sm.sc_esz);
                                g_mtl_fds.read_at_fd(sm.fd_b, psh.b.off + grow * sm.gpr * sm.sc_esz, r_b.data(), (size_t)sm.gpr * sm.sc_esz);
                                wp = (const uint32_t*)r_w.data();
                                sp_b = r_s.data();
                                bp_b = r_b.data();
                            }
                            for (uint32_t d = 0; d < head_dim; ++d) {
                                uint32_t bit = d * sm.bits, wi = bit >> 5u, sft = bit & 31u;
                                uint32_t q = wp[wi] >> sft;
                                if (sft + sm.bits > 32u) q |= wp[wi + 1u] << (32u - sft);
                                uint32_t g = d / sm.gs;
                                float sc = mtl_elem_to_f32(sp_b, psh.s.dtype, g);
                                float bi = mtl_elem_to_f32(bp_b, psh.b.dtype, g);
                                tmp[d] = (float)(q & sm.mask) * sc + bi;
                            }
                        } else {
                            if (r_w.size() < (size_t)head_dim * sm.esz) r_w.resize((size_t)head_dim * sm.esz);
                            const uint8_t* rp = psh.res_w ? ((const uint8_t*)[psh.res_w contents] + grow * head_dim * sm.esz) : r_w.data();
                            if (!psh.res_w) g_mtl_fds.read_at_fd(sm.fd_w, psh.w.off + grow * head_dim * sm.esz, r_w.data(), (size_t)head_dim * sm.esz);
                            for (uint32_t d = 0; d < head_dim; ++d) tmp[d] = mtl_elem_to_f32(rp, psh.w.dtype, d);
                        }
                        for (uint32_t k = 0; k < u.count; ++k) {
                            const auto& rq = reqs[u.first + k];
                            memcpy(dst + (size_t)rq.m * pl.ple_dim + (size_t)rq.h * head_dim, tmp.data(), (size_t)head_dim * 4);
                        }
                    }
                };
                uint32_t nth = (uniques.size() >= 4u) ? std::min<uint32_t>(8u, (uint32_t)uniques.size()) : 1u;
                if (nth <= 1u) {
                    worker();
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve(nth);
                    for (uint32_t t = 0; t < nth; ++t) pool.emplace_back(worker);
                    for (auto& th : pool) th.join();
                }
            }
            pl.hist_prev2 = hist[hist.size() - 2];
            pl.hist_prev1 = hist[hist.size() - 1];
        };

        auto enc_hc_inject = [&](id<MTLComputeCommandEncoder> enc, uint32_t M, id<MTLBuffer> y_buf) {
            struct { uint32_t M, H, hc; float eps; uint32_t uo; } hcp = { M, H, hc_count, eps, unit_off };
            [enc setComputePipelineState:p_hc_inj];
            [enc setBuffer:b_hc offset:0 atIndex:0]; [enc setBuffer:b_hc_alp offset:0 atIndex:1];
            [enc setBuffer:y_buf offset:0 atIndex:2]; [enc setBytes:&hcp length:sizeof(hcp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(M * hc_count * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            inv_i8(b_hc);
        };

        auto enc_hc_collapse = [&](id<MTLComputeCommandEncoder> enc, const MetalHcBlock& hcb, uint32_t M, id<MTLBuffer> x_dst, bool do_inject_proj, id<MTLBuffer> prev_y, uint32_t col_i8_want, bool col_want_bf16 = false, bool col_skip_f32 = false) -> uint32_t {
            uint32_t disp = 0u;
            const uint32_t hc_k = hc_count * H;
            uint32_t prep_want = lin_i8_mode(hcb.down, M, false);
            uint32_t prep_mode = ((prep_want == 1u && (H & 31u) == 0u) || (prep_want == 2u && (H & 63u) == 0u)) ? prep_want : 0u;
            const bool can_bf_lin = (M >= 64u) && nax_eng.has_m5_nax &&
                                    p_nax_coop && p_nax_f2bf && p_nax_deq_bf && b_nax_x && b_nax_w &&
                                    (hc_k <= max_k_nax) && ((hc_k & 3u) == 0u) && (nax_eng.p_bf16_smalln != nil);
            const bool prep_bf16 = (prep_mode == 0u) && can_bf_lin &&
                                   hcb.down.kind == 2u && !hcb.down.signs &&
                                   (!do_inject_proj || (hcb.inject.kind == 2u && !hcb.inject.signs));
            const bool will_fused_up_bf16 = (M >= 64u) && nax_eng.has_m5_nax && hcb.up.kind == 2u && !hcb.up.bias && !hcb.up.signs &&
                (H & 63u) == 0u && (hc_lowrank & 15u) == 0u && b_hc_low_bf &&
                nax_eng.p_silu_to_bf16 && nax_eng.p_nax_hc_up_col_bf16;
            const bool will_fused_up_aff8 = !will_fused_up_bf16 && (M >= 64u) && nax_eng.has_m5_nax &&
                hcb.up.kind == 4u && hcb.up.bits == 8u && hcb.up.gs == 64u &&
                hcb.up.b_eff != nil && !hcb.up.bias && !hcb.up.signs &&
                (H & 63u) == 0u && (hc_lowrank & 63u) == 0u && b_hc_low_i8 && b_hc_low_sb &&
                nax_eng.p_silu_qi8_g64 && nax_eng.p_nax_hc_up_col_aff8;
            const bool u_bf16 = (will_fused_up_bf16 || will_fused_up_aff8) && (nax_eng.p_mega_hc_prep != nil) &&
                (M == 1u || prev_y != nil || prep_mode != 0u || prep_bf16);
            if (nax_eng.p_mega_hc_prep && (M == 1u || prev_y != nil || prep_mode != 0u || prep_bf16)) {
                uint32_t wi8_f = (prep_bf16 ? 2u : ((prep_mode != 0u) ? 1u : 0u)) | (u_bf16 ? 8u : 0u);
                struct { uint32_t M, H, hc; float eps; uint32_t uo, hpi, wi8, ug64; } mp = {
                    M, H, hc_count, eps, unit_off, (prev_y != nil) ? 1u : 0u,
                    wi8_f, (prep_mode == 2u) ? 1u : 0u
                };
                [enc setComputePipelineState:nax_eng.p_mega_hc_prep];
                [enc setBuffer:b_hc offset:0 atIndex:0];
                [enc setBuffer:b_hc_alp offset:0 atIndex:1];
                [enc setBuffer:(prev_y != nil ? prev_y : b_dummy) offset:0 atIndex:2];
                [enc setBuffer:hcb.norm offset:0 atIndex:3];
                [enc setBuffer:b_hc_u offset:0 atIndex:4];
                [enc setBuffer:b_hc_ub offset:0 atIndex:5];
                [enc setBuffer:(prep_bf16 ? b_nax_x : (prep_mode != 0u ? b_nax_xi8 : b_dummy)) offset:0 atIndex:6];
                [enc setBuffer:(prep_mode != 0u ? b_nax_xsb : b_dummy) offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                conc_barrier(enc);
                inv_i8(b_hc); inv_i8(b_hc_u); inv_i8(b_hc_ub);
                if (prep_bf16) { inv_i8(b_nax_x); ac.set_bf(b_hc_ub, 0, M, hc_k); }
                else if (prep_mode != 0u) { inv_i8(b_nax_xi8); ac.set_i8(b_hc_ub, 0, M, hc_k, prep_mode, b_nax_xi8, b_nax_xsb); }
                disp += 1u;
            } else {
                if (prev_y != nil) { enc_hc_inject(enc, M, prev_y); conc_barrier(enc); disp += 1u; }
                struct { uint32_t M, H, hc; float eps; uint32_t uo; } hcp = { M, H, hc_count, eps, unit_off };
                [enc setComputePipelineState:p_hc_nu];
                [enc setBuffer:b_hc offset:0 atIndex:0]; [enc setBuffer:hcb.norm offset:0 atIndex:1];
                [enc setBuffer:b_hc_u offset:0 atIndex:2]; [enc setBuffer:b_hc_ub offset:0 atIndex:3];
                [enc setBytes:&hcp length:sizeof(hcp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                conc_barrier(enc);
                inv_i8(b_hc_u); inv_i8(b_hc_ub);
                disp += 1u;
            }

            /* Wave 7A M=1 Ultra-Fused 3-Launch 128-Bit mHC (kills inject, p_silu_ip, and b_hc_m DRAM traffic!) */
            if (M == 1u) {
                bool did_silu = false;
                const bool m1_dn_bf16 = (hcb.down.kind == 2u && !hcb.down.bias && !hcb.down.signs && (hc_k & 7u) == 0u &&
                    (hc_lowrank & 3u) == 0u &&
                    (!do_inject_proj || (hcb.inject.kind == 2u && !hcb.inject.bias && !hcb.inject.signs)) &&
                    nax_eng.p_hc_m1_down_bf16 != nil);
                const bool m1_dn_aff8 = (hcb.down.kind == 4u && hcb.down.bits == 8u && hcb.down.gs >= 16u &&
                    !hcb.down.bias && !hcb.down.signs && (hc_k & 15u) == 0u && (hc_lowrank & 3u) == 0u &&
                    (!do_inject_proj || (hcb.inject.kind == 4u && hcb.inject.bits == 8u && hcb.inject.gs == hcb.down.gs &&
                     !hcb.inject.bias && !hcb.inject.signs)) &&
                    nax_eng.p_hc_m1_down_aff8 != nil);
                if (m1_dn_bf16) {
                    uint32_t tot_r = hc_lowrank + (do_inject_proj ? hc_count : 0u);
                    struct { uint32_t lr, hc, K, di, wpr, gsh; } dp = { hc_lowrank, hc_count, hc_k, do_inject_proj ? 1u : 0u, 0u, 6u };
                    [enc setComputePipelineState:nax_eng.p_hc_m1_down_bf16];
                    [enc setBuffer:hcb.down.w offset:0 atIndex:0];
                    [enc setBuffer:(do_inject_proj ? hcb.inject.w : b_dummy) offset:0 atIndex:1];
                    [enc setBuffer:b_hc_ub offset:0 atIndex:2];
                    [enc setBuffer:b_hc_low offset:0 atIndex:3];
                    [enc setBuffer:b_hc_alp offset:0 atIndex:4];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((tot_r + 1u) / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    conc_barrier(enc);
                    inv_i8(b_hc_low);
                    did_silu = true; disp += 1u;
                } else if (m1_dn_aff8) {
                    uint32_t tot_r = hc_lowrank + (do_inject_proj ? hc_count : 0u);
                    uint32_t gsh = ctz_gs(hcb.down.gs);
                    struct { uint32_t lr, hc, K, di, wpr, gsh; } dp = { hc_lowrank, hc_count, hc_k, do_inject_proj ? 1u : 0u, hcb.down.wpr, gsh };
                    [enc setComputePipelineState:nax_eng.p_hc_m1_down_aff8];
                    [enc setBuffer:hcb.down.w offset:0 atIndex:0]; [enc setBuffer:hcb.down.s offset:0 atIndex:1]; [enc setBuffer:hcb.down.b offset:0 atIndex:2];
                    [enc setBuffer:(do_inject_proj ? hcb.inject.w : b_dummy) offset:0 atIndex:3];
                    [enc setBuffer:(do_inject_proj ? hcb.inject.s : b_dummy) offset:0 atIndex:4];
                    [enc setBuffer:(do_inject_proj ? hcb.inject.b : b_dummy) offset:0 atIndex:5];
                    [enc setBuffer:b_hc_ub offset:0 atIndex:6];
                    [enc setBuffer:b_hc_low offset:0 atIndex:7];
                    [enc setBuffer:b_hc_alp offset:0 atIndex:8];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((tot_r + 1u) / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    conc_barrier(enc);
                    inv_i8(b_hc_low);
                    did_silu = true; disp += 1u;
                } else {
                    enc_lin(enc, hcb.down, b_hc_ub, 0, b_hc_low, 0, M); disp += 1u;
                    if (do_inject_proj) {
                        if (uses_xhad(hcb.down) || uses_xhad(hcb.inject)) conc_barrier(enc);
                        enc_lin(enc, hcb.inject, b_hc_ub, 0, b_hc_alp, 0, M); disp += 1u;
                    }
                    conc_barrier(enc);
                    struct { uint32_t n, kind; } sip = { hc_lowrank, 0u };
                    [enc setComputePipelineState:p_silu_ip];
                    [enc setBuffer:b_hc_low offset:0 atIndex:0]; [enc setBytes:&sip length:sizeof(sip) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(hc_lowrank, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    conc_barrier(enc);
                    inv_i8(b_hc_low); did_silu = true; disp += 1u;
                }
                (void)did_silu;
                const bool m1_up_bf16 = (hcb.up.kind == 2u && !hcb.up.bias && !hcb.up.signs &&
                    hc_lowrank <= 512u && (hc_lowrank & 7u) == 0u && nax_eng.p_hc_m1_up_col_bf16 != nil);
                const bool m1_up_aff8 = (hcb.up.kind == 4u && hcb.up.bits == 8u && hcb.up.gs >= 16u &&
                    !hcb.up.bias && !hcb.up.signs && hc_lowrank <= 512u && (hc_lowrank & 15u) == 0u &&
                    nax_eng.p_hc_m1_up_col_aff8 != nil);
                if (m1_up_bf16) {
                    struct { uint32_t H, hc, lr, wpr, gsh; } up = { H, hc_count, hc_lowrank, 0u, 6u };
                    [enc setComputePipelineState:nax_eng.p_hc_m1_up_col_bf16];
                    [enc setBuffer:hcb.up.w offset:0 atIndex:0];
                    [enc setBuffer:b_hc_low offset:0 atIndex:1];
                    [enc setBuffer:b_hc_u offset:0 atIndex:2];
                    [enc setBuffer:x_dst offset:0 atIndex:3];
                    [enc setBytes:&up length:sizeof(up) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((H + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    conc_barrier(enc);
                    inv_i8(x_dst);
                    disp += 1u;
                    return disp;
                }
                if (m1_up_aff8) {
                    uint32_t gsh = ctz_gs(hcb.up.gs);
                    struct { uint32_t H, hc, lr, wpr, gsh; } up = { H, hc_count, hc_lowrank, hcb.up.wpr, gsh };
                    [enc setComputePipelineState:nax_eng.p_hc_m1_up_col_aff8];
                    [enc setBuffer:hcb.up.w offset:0 atIndex:0]; [enc setBuffer:hcb.up.s offset:0 atIndex:1]; [enc setBuffer:hcb.up.b offset:0 atIndex:2];
                    [enc setBuffer:b_hc_low offset:0 atIndex:3];
                    [enc setBuffer:b_hc_u offset:0 atIndex:4];
                    [enc setBuffer:x_dst offset:0 atIndex:5];
                    [enc setBytes:&up length:sizeof(up) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((H + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    conc_barrier(enc);
                    inv_i8(x_dst);
                    disp += 1u;
                    return disp;
                }
                enc_lin(enc, hcb.up, b_hc_low, 0, b_hc_m, 0, M); conc_barrier(enc); disp += 1u;
                struct { uint32_t M, H, hc; float eps; uint32_t uo; } hcp = { M, H, hc_count, eps, unit_off };
                [enc setComputePipelineState:p_hc_col];
                [enc setBuffer:b_hc_u offset:0 atIndex:0]; [enc setBuffer:b_hc_m offset:0 atIndex:1];
                [enc setBuffer:x_dst offset:0 atIndex:2]; [enc setBytes:&hcp length:sizeof(hcp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                conc_barrier(enc);
                inv_i8(x_dst); disp += 1u;
                return disp;
            }
            if (M >= 2u && M <= 16u &&
                hcb.down.kind == 2u && !hcb.down.bias && !hcb.down.signs && (hc_k & 7u) == 0u &&
                (!do_inject_proj || (hcb.inject.kind == 2u && !hcb.inject.bias && !hcb.inject.signs)) &&
                hcb.up.kind == 2u && !hcb.up.bias && !hcb.up.signs && hc_lowrank <= 512u && (hc_lowrank & 7u) == 0u &&
                nax_eng.p_hc_bm8_down_bf16 != nil && nax_eng.p_hc_bm8_up_col_bf16 != nil) {
                uint32_t tot_r = hc_lowrank + (do_inject_proj ? hc_count : 0u);
                struct { uint32_t M, lr, hc, K, di; } dp = { M, hc_lowrank, hc_count, hc_k, do_inject_proj ? 1u : 0u };
                [enc setComputePipelineState:nax_eng.p_hc_bm8_down_bf16];
                [enc setBuffer:hcb.down.w offset:0 atIndex:0];
                [enc setBuffer:(do_inject_proj ? hcb.inject.w : b_dummy) offset:0 atIndex:1];
                [enc setBuffer:b_hc_ub offset:0 atIndex:2];
                [enc setBuffer:b_hc_low offset:0 atIndex:3];
                [enc setBuffer:b_hc_alp offset:0 atIndex:4];
                [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((tot_r + 1u) / 2u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                conc_barrier(enc);
                inv_i8(b_hc_low);
                disp += 1u;

                struct { uint32_t M, H, hc, lr; } up = { M, H, hc_count, hc_lowrank };
                [enc setComputePipelineState:nax_eng.p_hc_bm8_up_col_bf16];
                [enc setBuffer:hcb.up.w offset:0 atIndex:0];
                [enc setBuffer:b_hc_low offset:0 atIndex:1];
                [enc setBuffer:b_hc_u offset:0 atIndex:2];
                [enc setBuffer:x_dst offset:0 atIndex:3];
                [enc setBytes:&up length:sizeof(up) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((H + 3u) / 4u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                conc_barrier(enc);
                inv_i8(x_dst);
                disp += 1u;
                return disp;
            }

            enc_lin(enc, hcb.down, b_hc_ub, 0, b_hc_low, 0, M, false); disp += 1u;
            if (do_inject_proj) {
                if (uses_xhad(hcb.down) || uses_xhad(hcb.inject)) conc_barrier(enc);
                enc_lin(enc, hcb.inject, b_hc_ub, 0, b_hc_alp, 0, M, false); disp += 1u;
            }
            conc_barrier(enc);
            uint32_t col_mode = 0u;
            if (M >= 64u && nax_eng.has_m5_nax && b_nax_xi8 && b_nax_xsb) {
                if (col_i8_want == 2u && (H & 63u) == 0u) col_mode = 2u;
                else if (col_i8_want == 1u && (H & 31u) == 0u) col_mode = 1u;
            }
            if (will_fused_up_bf16) {
                uint32_t nx = M * hc_lowrank, nx4 = (nx + 3u) >> 2u;
                [enc setComputePipelineState:nax_eng.p_silu_to_bf16];
                [enc setBuffer:b_hc_low offset:0 atIndex:0]; [enc setBuffer:b_hc_low_bf offset:0 atIndex:1];
                [enc setBytes:&nx length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                disp += 1u;

                const bool do_bf = col_want_bf16 && b_nax_x != nil && (H <= max_k_nax);
                const bool skip_f32 = col_skip_f32 && (col_mode != 0u) && (!col_want_bf16 || do_bf);
                struct { uint32_t M, H, hc, K, wi8, ug64, wpr, wf32, wbf; } fhp = {
                    M, H, hc_count, hc_lowrank, (col_mode != 0u) ? 1u : 0u, (col_mode == 2u) ? 1u : 0u,
                    0u, skip_f32 ? 0u : 1u, (do_bf ? 1u : 0u) | (u_bf16 ? 2u : 0u)
                };
                [enc setComputePipelineState:nax_eng.p_nax_hc_up_col_bf16];
                [enc setBuffer:hcb.up.w offset:0 atIndex:0];
                [enc setBuffer:b_hc_low_bf offset:0 atIndex:1];
                [enc setBuffer:b_hc_u offset:0 atIndex:2];
                [enc setBuffer:x_dst offset:0 atIndex:3];
                [enc setBuffer:(col_mode != 0u ? b_nax_xi8 : b_dummy) offset:0 atIndex:4];
                [enc setBuffer:(col_mode != 0u ? b_nax_xsb : b_dummy) offset:0 atIndex:5];
                [enc setBuffer:(do_bf ? b_nax_x : b_dummy) offset:0 atIndex:6];
                [enc setBytes:&fhp length:sizeof(fhp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                inv_i8(x_dst);
                if (do_bf) inv_i8(b_nax_x);
                if (col_mode != 0u) inv_i8(b_nax_xi8);
                if (do_bf) ac.set_bf(x_dst, 0, M, H);
                if (col_mode != 0u) ac.set_i8(x_dst, 0, M, H, col_mode, b_nax_xi8, b_nax_xsb);
                disp += 1u;
                return disp;
            }
            if (will_fused_up_aff8) {
                struct { uint32_t M, K; } sqp = { M, hc_lowrank };
                [enc setComputePipelineState:nax_eng.p_silu_qi8_g64];
                [enc setBuffer:b_hc_low offset:0 atIndex:0];
                [enc setBuffer:b_hc_low_i8 offset:0 atIndex:1];
                [enc setBuffer:b_hc_low_sb offset:0 atIndex:2];
                [enc setBytes:&sqp length:sizeof(sqp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(((hc_lowrank / 64u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                disp += 1u;

                const bool do_bf = col_want_bf16 && b_nax_x != nil && (H <= max_k_nax);
                const bool skip_f32 = col_skip_f32 && (col_mode != 0u) && (!col_want_bf16 || do_bf);
                struct { uint32_t M, H, hc, K, wi8, ug64, wpr, wf32, wbf; } fhp = {
                    M, H, hc_count, hc_lowrank, (col_mode != 0u) ? 1u : 0u, (col_mode == 2u) ? 1u : 0u,
                    hcb.up.wpr, skip_f32 ? 0u : 1u, (do_bf ? 1u : 0u) | (u_bf16 ? 2u : 0u)
                };
                [enc setComputePipelineState:nax_eng.p_nax_hc_up_col_aff8];
                [enc setBuffer:hcb.up.w offset:0 atIndex:0];
                [enc setBuffer:hcb.up.s offset:0 atIndex:1];
                [enc setBuffer:hcb.up.b_eff offset:0 atIndex:2];
                [enc setBuffer:b_hc_low_i8 offset:0 atIndex:3];
                [enc setBuffer:b_hc_low_sb offset:0 atIndex:4];
                [enc setBuffer:b_hc_u offset:0 atIndex:5];
                [enc setBuffer:x_dst offset:0 atIndex:6];
                [enc setBuffer:(col_mode != 0u ? b_nax_xi8 : b_dummy) offset:0 atIndex:7];
                [enc setBuffer:(col_mode != 0u ? b_nax_xsb : b_dummy) offset:0 atIndex:8];
                [enc setBuffer:(do_bf ? b_nax_x : b_dummy) offset:0 atIndex:9];
                [enc setBytes:&fhp length:sizeof(fhp) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                inv_i8(x_dst);
                if (do_bf) inv_i8(b_nax_x);
                if (col_mode != 0u) inv_i8(b_nax_xi8);
                if (do_bf) ac.set_bf(x_dst, 0, M, H);
                if (col_mode != 0u) ac.set_i8(x_dst, 0, M, H, col_mode, b_nax_xi8, b_nax_xsb);
                disp += 1u;
                return disp;
            }
            struct { uint32_t n, kind; } sip = { M * hc_lowrank, 0u };
            [enc setComputePipelineState:p_silu_ip];
            [enc setBuffer:b_hc_low offset:0 atIndex:0]; [enc setBytes:&sip length:sizeof(sip) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(M * hc_lowrank, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            conc_barrier(enc);
            inv_i8(b_hc_low); disp += 1u;
            enc_lin(enc, hcb.up, b_hc_low, 0, b_hc_m, 0, M); conc_barrier(enc); disp += 1u;
            if (col_mode != 0u && nax_eng.p_mega_hc_col) {
                struct { uint32_t M, H, hc, wi8, ug64; } cp = { M, H, hc_count, 1u, (col_mode == 2u) ? 1u : 0u };
                uint32_t nb = (col_mode == 2u) ? ((H + 63u) >> 6u) : ((H + 31u) >> 5u);
                [enc setComputePipelineState:nax_eng.p_mega_hc_col];
                [enc setBuffer:b_hc_u offset:0 atIndex:0]; [enc setBuffer:b_hc_m offset:0 atIndex:1];
                [enc setBuffer:x_dst offset:0 atIndex:2];
                [enc setBuffer:b_nax_xi8 offset:0 atIndex:3]; [enc setBuffer:b_nax_xsb offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((nb + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                conc_barrier(enc);
                inv_i8(x_dst);
                ac.set_i8(x_dst, 0, M, H, col_mode, b_nax_xi8, b_nax_xsb);
            } else {
                struct { uint32_t M, H, hc; float eps; uint32_t uo; } hcp = { M, H, hc_count, eps, unit_off };
                [enc setComputePipelineState:p_hc_col];
                [enc setBuffer:b_hc_u offset:0 atIndex:0]; [enc setBuffer:b_hc_m offset:0 atIndex:1];
                [enc setBuffer:x_dst offset:0 atIndex:2]; [enc setBytes:&hcp length:sizeof(hcp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                conc_barrier(enc);
                inv_i8(x_dst);
            }
            disp += 1u;
            return disp;
        };

        const bool allow_conc = (getenv("BE_CONC") == nullptr || atoi(getenv("BE_CONC")) != 0);
        auto enc_one_layer = [&](__strong id<MTLComputeCommandEncoder>& enc, __strong id<MTLCommandBuffer>& cb,
                                 MetalLayer& ly, uint32_t li, uint32_t cur_L, uint32_t M, uint32_t start_pos,
                                 NSUInteger kv_d_off, NSUInteger kv_s_off,
                                 __strong id<MTLBuffer>& pending_hc_y, bool& pending_res_down,
                                 bool gpu_ple_hash, bool capture_df2, bool save_replay,
                                 auto&& set_pc, auto&& cnt_disp,
                                 std::vector<std::pair<int, id<MTLCommandBuffer>>>& prof_cbs, ProfComp& cur_pc) {
                struct { uint32_t M, H; float eps; uint32_t uo, hw; } rp = { M, H, eps, unit_off, 1u };
                if (ly.ple.active) {
                    if (pending_hc_y != nil) {
                        set_pc(PC_NORM_HC);
                        enc_hc_inject(enc, M, pending_hc_y); cnt_disp();
                        conc_barrier(enc);
                        pending_hc_y = nil;
                    }
                    set_pc(PC_PLE_GPU);
                    id<MTLBuffer> cur_ple_emb = ly.ple.b_emb ? ly.ple.b_emb : b_ple_emb;
                    if (ly.ple.vram_all_ready && ly.ple.b_sidx != nil && ly.ple.b_grow != nil && ly.ple.b_shard_table != nil && nax_eng.p_ple_vram_gather != nil) {
                        const uint32_t n_heads_tot = (uint32_t)ly.ple.sizes.size();
                        const uint32_t head_dim = (n_heads_tot > 0u) ? (ly.ple.ple_dim / n_heads_tot) : 0u;
                        if (gpu_ple_hash && M == 1u && ly.ple.b_mults != nil && nax_eng.p_ple_vram_hash_m1 != nil) {
                            struct { uint32_t hp, ng, hpn, nht, nsh; int32_t eos; uint32_t p0, p1; } hp_ple = {
                                start_pos, ly.ple.ngram_size, ly.ple.heads_per_ngram, n_heads_tot,
                                (uint32_t)ly.ple.shards.size(), ly.ple.eos_id, 0u, 0u
                            };
                            [enc setComputePipelineState:nax_eng.p_ple_vram_hash_m1];
                            [enc setBuffer:b_tok_hist offset:0 atIndex:0];
                            [enc setBuffer:ly.ple.b_mults offset:0 atIndex:1];
                            [enc setBuffer:ly.ple.b_sizes offset:0 atIndex:2];
                            [enc setBuffer:ly.ple.b_offsets offset:0 atIndex:3];
                            [enc setBuffer:ly.ple.b_shard_rows offset:0 atIndex:4];
                            [enc setBuffer:ly.ple.b_sidx offset:0 atIndex:5];
                            [enc setBuffer:ly.ple.b_grow offset:0 atIndex:6];
                            [enc setBytes:&hp_ple length:sizeof(hp_ple) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                            conc_barrier(enc);
                        }
                        const uint32_t tot_slots = M * n_heads_tot;
                        struct { uint32_t M, nh, hd, pd, nsh; } gp_ple = {
                            M, n_heads_tot, head_dim, ly.ple.ple_dim, (uint32_t)ly.ple.shards.size()
                        };
                        if (!rset_active) {
                            [enc useResources:ly.ple.res_list.data() count:ly.ple.res_list.size() usage:MTLResourceUsageRead];
                        }
                        [enc setComputePipelineState:nax_eng.p_ple_vram_gather];
                        [enc setBuffer:ly.ple.b_sidx offset:0 atIndex:0];
                        [enc setBuffer:ly.ple.b_grow offset:0 atIndex:1];
                        [enc setBuffer:ly.ple.b_shard_table offset:0 atIndex:2];
                        [enc setBuffer:cur_ple_emb offset:0 atIndex:3];
                        [enc setBytes:&gp_ple length:sizeof(gp_ple) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(tot_slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(cur_ple_emb);
                    }
                    enc_lin(enc, ly.ple.key_proj, cur_ple_emb, 0, b_ple_k, 0, M); cnt_disp();
                    if (uses_xhad(ly.ple.key_proj) || uses_xhad(ly.ple.val_proj)) conc_barrier(enc);
                    enc_lin(enc, ly.ple.val_proj, cur_ple_emb, 0, b_ple_v, 0, M); cnt_disp();
                    conc_barrier(enc);
                    struct { uint32_t M, H, hc, ck, dil; float eps; uint32_t uo; } plp = {
                        M, H, hc_count, ly.ple.conv_k, ly.ple.ngram_size, eps, unit_off
                    };
                    if ((M >= 4u || (save_replay && M <= 16u && ly.ple_r_ub != nil)) &&
                        nax_eng.p_ple_gs_bat && nax_eng.p_ple_ca_bat && nax_eng.p_ple_up_st &&
                        (ly.ple.conv_k - 1u) * ly.ple.ngram_size <= 16u) {
                        id<MTLBuffer> ple_ub_dst = (save_replay && M <= 16u && ly.ple_r_ub != nil) ? ly.ple_r_ub : b_hc_ub;
                        [enc setComputePipelineState:nax_eng.p_ple_gs_bat];
                        [enc setBuffer:b_hc offset:0 atIndex:0];
                        [enc setBuffer:b_ple_k offset:0 atIndex:1];
                        [enc setBuffer:b_ple_v offset:0 atIndex:2];
                        [enc setBuffer:ly.ple.norm_key offset:0 atIndex:3];
                        [enc setBuffer:ly.ple.norm_query offset:0 atIndex:4];
                        [enc setBuffer:ly.ple.norm_conv offset:0 atIndex:5];
                        [enc setBuffer:b_hc_u offset:0 atIndex:6];
                        [enc setBuffer:ple_ub_dst offset:0 atIndex:7];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);

                        [enc setComputePipelineState:nax_eng.p_ple_ca_bat];
                        [enc setBuffer:b_hc offset:0 atIndex:0];
                        [enc setBuffer:b_hc_u offset:0 atIndex:1];
                        [enc setBuffer:ple_ub_dst offset:0 atIndex:2];
                        [enc setBuffer:ly.ple.conv_w offset:0 atIndex:3];
                        [enc setBuffer:ly.ple.conv_st offset:0 atIndex:4];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(hc_count * H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);

                        [enc setComputePipelineState:nax_eng.p_ple_up_st];
                        [enc setBuffer:ple_ub_dst offset:0 atIndex:0];
                        [enc setBuffer:ly.ple.conv_st offset:0 atIndex:1];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(hc_count * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_hc); inv_i8(b_hc_u); inv_i8(b_hc_ub);
                    } else {
                        [enc setComputePipelineState:p_ple_inj];
                        [enc setBuffer:b_hc offset:0 atIndex:0];
                        [enc setBuffer:b_ple_k offset:0 atIndex:1];
                        [enc setBuffer:b_ple_v offset:0 atIndex:2];
                        [enc setBuffer:ly.ple.norm_key offset:0 atIndex:3];
                        [enc setBuffer:ly.ple.norm_query offset:0 atIndex:4];
                        [enc setBuffer:ly.ple.norm_conv offset:0 atIndex:5];
                        [enc setBuffer:ly.ple.conv_w offset:0 atIndex:6];
                        [enc setBuffer:ly.ple.conv_st offset:0 atIndex:7];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(hc_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_hc);
                    }
                }
                set_pc(PC_NORM_HC);
                const MetalMatrix& attn_first_w = (ly.kind == 1) ? ly.gdn_qkv : ((ly.kind == 2) ? ly.sc_in : ((ly.kind == 3 && mla_q_lora > 0u) ? ly.q_a : ly.q));
                uint32_t attn_want = lin_i8_mode(attn_first_w, M);
                if (attn_want != 1u && attn_want != 2u) attn_want = 0u;
                if (ly.hc_attn.active) {
                    if (pending_res_down) {
                        struct { uint32_t n; float sc, cap; } sap = { M * H, residual_mult, 0.0f };
                        [enc setComputePipelineState:p_add_s]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_down offset:0 atIndex:1]; [enc setBytes:&sap length:sizeof(sap) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_x); pending_res_down = false;
                    }
                    const bool attn_want_bf = (M >= 64u) && (ly.kind == 1) && (H & 3u) == 0u && nax_eng.p_bf16_smalln != nil &&
                                              ((ly.gdn_a.kind == 2u && !ly.gdn_a.signs && ly.gdn_a.N <= 32u) ||
                                               (ly.gdn_b.kind == 2u && !ly.gdn_b.signs && ly.gdn_b.N <= 32u));
                    const bool attn_skip_f32 = (M >= 64u) && (attn_want != 0u) &&
                                               ((ly.kind == 0 && lin_i8_mode(ly.q, M) == attn_want &&
                                                 lin_i8_mode(ly.k, M) == attn_want && lin_i8_mode(ly.v, M) == attn_want) ||
                                                (ly.kind == 1 && lin_i8_mode(ly.gdn_qkv, M) == attn_want &&
                                                 lin_i8_mode(ly.gdn_z, M) == attn_want &&
                                                 (lin_i8_mode(ly.gdn_a, M) == attn_want || (attn_want_bf && ly.gdn_a.kind == 2u && !ly.gdn_a.signs && ly.gdn_a.N <= 32u)) &&
                                                 (lin_i8_mode(ly.gdn_b, M) == attn_want || (attn_want_bf && ly.gdn_b.kind == 2u && !ly.gdn_b.signs && ly.gdn_b.N <= 32u))));
                    const bool need_df2_hc_tap = capture_df2 && df2.loaded && (li > 0u) && (df2.tap_slot_by_layer.count(li - 1u) != 0u);
                    cnt_disp(enc_hc_collapse(enc, ly.hc_attn, M, b_norm, true, pending_hc_y, attn_want, attn_want_bf, attn_skip_f32 && !need_df2_hc_tap));
                    pending_hc_y = nil;
                    if (need_df2_hc_tap) {
                        uint32_t tslot = df2.tap_slot_by_layer[li - 1u];
                        struct { uint32_t M, H, ti, nt; } tp = { M, H, tslot, (uint32_t)df2.target_layer_ids.size() };
                        [enc setComputePipelineState:df2.p_cap_tap];
                        [enc setBuffer:b_norm offset:0 atIndex:0]; [enc setBuffer:df2.b_taps offset:0 atIndex:1];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                    }
                } else {
                    if (pending_hc_y != nil) { enc_hc_inject(enc, M, pending_hc_y); conc_barrier(enc); cnt_disp(); pending_hc_y = nil; }
                    uint32_t attn_qi8 = 0u;
                    if (attn_want != 0u && nax_eng.p_mega_res_rms_qi8 && ((H & (attn_want == 2u ? 63u : 31u)) == 0u)) attn_qi8 = attn_want;
                    if (attn_qi8 != 0u) {
                        bool all_hit = (ly.kind == 0) &&
                                       (lin_i8_mode(ly.q, M) == attn_qi8) &&
                                       (lin_i8_mode(ly.k, M) == attn_qi8) &&
                                       (lin_i8_mode(ly.v, M) == attn_qi8);
                        struct { uint32_t M, H; float rm, eps; uint32_t uo, hd, hw, wf32, ug64; } mp = {
                            M, H, residual_mult, eps, unit_off, pending_res_down ? 1u : 0u,
                            ly.in_norm ? 1u : 0u, all_hit ? 0u : 1u, (attn_qi8 == 2u) ? 1u : 0u
                        };
                        [enc setComputePipelineState:nax_eng.p_mega_res_rms_qi8];
                        [enc setBuffer:b_x offset:0 atIndex:0];
                        [enc setBuffer:(pending_res_down ? b_down : b_dummy) offset:0 atIndex:1];
                        [enc setBuffer:(ly.in_norm ? ly.in_norm : b_dummy) offset:0 atIndex:2];
                        [enc setBuffer:b_norm offset:0 atIndex:3];
                        [enc setBuffer:b_nax_xi8 offset:0 atIndex:4];
                        [enc setBuffer:b_nax_xsb offset:0 atIndex:5];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        if (pending_res_down) inv_i8(b_x);
                        inv_i8(b_norm);
                        ac.set_i8(b_norm, 0, M, H, attn_qi8);
                        pending_res_down = false;
                    } else if (pending_res_down) {
                        struct { uint32_t M, H; float rm, eps; uint32_t uo, hw; } arp = { M, H, residual_mult, eps, unit_off, ly.in_norm ? 1u : 0u };
                        [enc setComputePipelineState:p_add_rms];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_down offset:0 atIndex:1];
                        [enc setBuffer:(ly.in_norm ? ly.in_norm : b_dummy) offset:0 atIndex:2];
                        [enc setBuffer:b_norm offset:0 atIndex:3]; [enc setBytes:&arp length:sizeof(arp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_x); inv_i8(b_norm); pending_res_down = false;
                    } else {
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:ly.in_norm offset:0 atIndex:1]; [enc setBuffer:b_norm offset:0 atIndex:2];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_norm);
                    }
                }

                if (ly.kind == 2) {
                    set_pc(PC_GDN_SSM);
                    enc_lin(enc, ly.sc_in, b_norm, 0, b_q, 0, M); cnt_disp();
                    conc_barrier(enc);
                    struct { uint32_t M, H, K; } scp = { M, H, ly.sc_k };
                    [enc setComputePipelineState:p_sc];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.sc_w offset:0 atIndex:1];
                    [enc setBuffer:ly.sc_st offset:0 atIndex:2]; [enc setBuffer:b_attn offset:0 atIndex:3];
                    [enc setBytes:&scp length:sizeof(scp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                    conc_barrier(enc);
                    inv_i8(b_attn);
                    enc_lin(enc, ly.sc_out, b_attn, 0, b_o, 0, M); cnt_disp();
                    conc_barrier(enc);
                } else if (ly.kind == 1) {
                    set_pc(PC_QKV);
                    uint32_t cdim = ly.gdn_hk * ly.gdn_dk * 2u + ly.gdn_hv * ly.gdn_dv;
                    const bool gdn_xhad = uses_xhad(ly.gdn_qkv) || uses_xhad(ly.gdn_z) || uses_xhad(ly.gdn_a) || uses_xhad(ly.gdn_b);
                    const bool use_m1_vrow_gdn =
                        (M >= 1u && M <= 16u) && nax_eng.p_gdn_m1_conv_qk && nax_eng.p_gdn_m1_recur_vrow &&
                        nax_eng.p_gdn_m1_ng && b_gdn_yraw &&
                        ly.gdn_dk == 128u && ly.gdn_dv == 128u && ly.gdn_ck <= 8u && (cdim & 127u) == 0u;
                    const bool gdn_cap_r = save_replay && use_m1_vrow_gdn && (ly.gdn_r_qkv != nil) && (ly.gdn_r_a != nil) && (ly.gdn_r_b != nil);
                    id<MTLBuffer> gq_dst = gdn_cap_r ? ly.gdn_r_qkv : b_q;
                    id<MTLBuffer> ga_dst = gdn_cap_r ? ly.gdn_r_a   : b_k;
                    id<MTLBuffer> gb_dst = gdn_cap_r ? ly.gdn_r_b   : b_v;
                    enc_lin(enc, ly.gdn_qkv, b_norm, 0, gq_dst, 0, M); cnt_disp();
                    if (gdn_xhad) conc_barrier(enc);
                    enc_lin(enc, ly.gdn_z,   b_norm, 0, b_ag, 0, M); cnt_disp();
                    if (gdn_xhad) conc_barrier(enc);
                    enc_lin(enc, ly.gdn_a,   b_norm, 0, ga_dst, 0, M); cnt_disp();
                    if (gdn_xhad) conc_barrier(enc);
                    enc_lin(enc, ly.gdn_b,   b_norm, 0, gb_dst, 0, M); cnt_disp();
                    conc_barrier(enc);
                    set_pc(PC_GDN_SSM);
                    const bool use_nax_gdn =
                        (M >= 17u) && !no_chunked_gdn && nax_eng.has_m5_nax &&
                        nax_eng.p_c1d_batched && nax_eng.p_c1d_up_st &&
                        nax_eng.p_nax_gdn_l2 && nax_eng.p_nax_gdn_c16 && nax_eng.p_nax_gdn_ng &&
                        b_gdn_conv && b_gdn_qkn && b_gdn_yraw &&
                        ly.gdn_dk == 128u && ly.gdn_dv == 128u && ly.gdn_ck <= 9u;
                    if (use_m1_vrow_gdn) {
                        struct { uint32_t M, hk, hv, dk, dv, ck; } mcp = { M, ly.gdn_hk, ly.gdn_hv, ly.gdn_dk, ly.gdn_dv, ly.gdn_ck };
                        [enc setComputePipelineState:nax_eng.p_gdn_m1_conv_qk];
                        [enc setBuffer:gq_dst offset:0 atIndex:0]; [enc setBuffer:ly.gdn_cw offset:0 atIndex:1];
                        [enc setBuffer:ly.gdn_cst offset:0 atIndex:2]; [enc setBuffer:b_q offset:0 atIndex:3];
                        [enc setBytes:&mcp length:sizeof(mcp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(cdim >> 7u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_q);

                        struct { uint32_t M, hk, hv, dk, dv, wy; } mrp = { M, ly.gdn_hk, ly.gdn_hv, ly.gdn_dk, ly.gdn_dv, 1u };
                        [enc setComputePipelineState:nax_eng.p_gdn_m1_recur_vrow];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ga_dst offset:0 atIndex:1];
                        [enc setBuffer:gb_dst offset:0 atIndex:2]; [enc setBuffer:ly.gdn_alog offset:0 atIndex:3];
                        [enc setBuffer:ly.gdn_dtb offset:0 atIndex:4]; [enc setBuffer:ly.gdn_sst offset:0 atIndex:5];
                        [enc setBuffer:b_gdn_yraw offset:0 atIndex:6]; [enc setBytes:&mrp length:sizeof(mrp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(ly.gdn_dv / 16u, ly.gdn_hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        conc_barrier(enc);

                        struct { uint32_t M, hv, dv; float eps; uint32_t z_sig; } mng = { M, ly.gdn_hv, ly.gdn_dv, eps, gdn_z_sig };
                        [enc setComputePipelineState:nax_eng.p_gdn_m1_ng];
                        [enc setBuffer:b_gdn_yraw offset:0 atIndex:0]; [enc setBuffer:b_ag offset:0 atIndex:1];
                        [enc setBuffer:ly.gdn_nw offset:0 atIndex:2]; [enc setBuffer:b_attn offset:0 atIndex:3];
                        [enc setBytes:&mng length:sizeof(mng) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(ly.gdn_hv, M, 1) threadsPerThreadgroup:MTLSizeMake(ly.gdn_dv, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_attn);
                    } else if (use_nax_gdn) {
                        struct { uint32_t M, C, K, up; } cbp = { M, cdim, ly.gdn_ck, 0u };
                        [enc setComputePipelineState:nax_eng.p_c1d_batched];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.gdn_cw offset:0 atIndex:1];
                        [enc setBuffer:ly.gdn_cst offset:0 atIndex:2]; [enc setBuffer:b_gdn_conv offset:0 atIndex:3];
                        [enc setBytes:&cbp length:sizeof(cbp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(cdim, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();

                        [enc setComputePipelineState:nax_eng.p_c1d_up_st];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.gdn_cst offset:0 atIndex:1];
                        [enc setBytes:&cbp length:sizeof(cbp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(cdim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();

                        struct { uint32_t M, hk, hv, dk, dv; float eps; uint32_t z_sig; } gp = { M, ly.gdn_hk, ly.gdn_hv, ly.gdn_dk, ly.gdn_dv, eps, gdn_z_sig };
                        [enc setComputePipelineState:nax_eng.p_nax_gdn_l2];
                        [enc setBuffer:b_gdn_conv offset:0 atIndex:0]; [enc setBuffer:b_gdn_qkn offset:0 atIndex:1];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(2u * ly.gdn_hk, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();

                        if (M >= 32u && nax_eng.p_nax_gdn_wy32_prep && nax_eng.p_nax_gdn_wy32_recur &&
                            b_gdn_tinv && b_gdn_qkt && b_gdn_gam && b_gdn_beta) {
                            uint32_t nc32 = (M + 31u) >> 5u;
                            [enc setComputePipelineState:nax_eng.p_nax_gdn_wy32_prep];
                            [enc setBuffer:b_gdn_qkn offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                            [enc setBuffer:b_v offset:0 atIndex:2];       [enc setBuffer:ly.gdn_alog offset:0 atIndex:3];
                            [enc setBuffer:ly.gdn_dtb offset:0 atIndex:4]; [enc setBuffer:b_gdn_tinv offset:0 atIndex:5];
                            [enc setBuffer:b_gdn_qkt offset:0 atIndex:6];  [enc setBuffer:b_gdn_gam offset:0 atIndex:7];
                            [enc setBuffer:b_gdn_beta offset:0 atIndex:8]; [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake(nc32, ly.gdn_hv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();

                            [enc setComputePipelineState:nax_eng.p_nax_gdn_wy32_recur];
                            [enc setBuffer:b_gdn_qkn offset:0 atIndex:0]; [enc setBuffer:b_gdn_conv offset:0 atIndex:1];
                            [enc setBuffer:b_gdn_tinv offset:0 atIndex:2]; [enc setBuffer:b_gdn_qkt offset:0 atIndex:3];
                            [enc setBuffer:b_gdn_gam offset:0 atIndex:4];  [enc setBuffer:b_gdn_beta offset:0 atIndex:5];
                            [enc setBuffer:ly.gdn_sst offset:0 atIndex:6]; [enc setBuffer:b_gdn_yraw offset:0 atIndex:7];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(ly.gdn_dv / 64u, ly.gdn_hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        } else {
                            [enc setComputePipelineState:nax_eng.p_nax_gdn_c16];
                            [enc setBuffer:b_gdn_qkn offset:0 atIndex:0]; [enc setBuffer:b_gdn_conv offset:0 atIndex:1];
                            [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBuffer:b_v offset:0 atIndex:3];
                            [enc setBuffer:ly.gdn_alog offset:0 atIndex:4]; [enc setBuffer:ly.gdn_dtb offset:0 atIndex:5];
                            [enc setBuffer:ly.gdn_sst offset:0 atIndex:6]; [enc setBuffer:b_gdn_yraw offset:0 atIndex:7];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(ly.gdn_dv / 64u, ly.gdn_hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        }

                        uint32_t gdn_o_mode = lin_i8_mode(ly.gdn_out, M);
                        if (gdn_o_mode != 1u && gdn_o_mode != 2u) gdn_o_mode = 0u;
                        if (gdn_o_mode == 2u && ly.gdn_dv != 128u) gdn_o_mode = 0u;
                        struct { uint32_t M, hv, dv; float eps; uint32_t z_sig, wi8, ug64; } ngp = {
                            M, ly.gdn_hv, ly.gdn_dv, eps, gdn_z_sig, (gdn_o_mode != 0u) ? 1u : 0u, (gdn_o_mode == 2u) ? 1u : 0u
                        };
                        [enc setComputePipelineState:nax_eng.p_nax_gdn_ng];
                        [enc setBuffer:b_gdn_yraw offset:0 atIndex:0]; [enc setBuffer:b_ag offset:0 atIndex:1];
                        [enc setBuffer:ly.gdn_nw offset:0 atIndex:2]; [enc setBuffer:b_attn offset:0 atIndex:3];
                        [enc setBuffer:(gdn_o_mode != 0u ? b_nax_xi8 : b_dummy) offset:0 atIndex:4];
                        [enc setBuffer:(gdn_o_mode != 0u ? b_nax_xsb : b_dummy) offset:0 atIndex:5];
                        [enc setBytes:&ngp length:sizeof(ngp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(ly.gdn_hv, M, 1) threadsPerThreadgroup:MTLSizeMake(ly.gdn_dv, 1, 1)]; cnt_disp();
                        inv_i8(b_attn);
                        if (gdn_o_mode != 0u) ac.set_i8(b_attn, 0, M, ly.gdn_hv * ly.gdn_dv, gdn_o_mode);
                    } else {
                        struct { uint32_t M, C, K; } cp = { M, cdim, ly.gdn_ck };
                        [enc setComputePipelineState:p_c1d];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.gdn_cw offset:0 atIndex:1]; [enc setBuffer:ly.gdn_cst offset:0 atIndex:2];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(cdim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_q);
                        struct { uint32_t M, hk, hv, dk, dv; float eps; uint32_t z_sig; } gp = { M, ly.gdn_hk, ly.gdn_hv, ly.gdn_dk, ly.gdn_dv, eps, gdn_z_sig };
                        [enc setComputePipelineState:((M >= 17u && !no_chunked_gdn) ? p_gdn_wy : p_gdn)];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_ag offset:0 atIndex:1];
                        [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBuffer:b_v offset:0 atIndex:3];
                        [enc setBuffer:ly.gdn_alog offset:0 atIndex:4]; [enc setBuffer:ly.gdn_dtb offset:0 atIndex:5];
                        [enc setBuffer:ly.gdn_nw offset:0 atIndex:6]; [enc setBuffer:ly.gdn_sst offset:0 atIndex:7];
                        [enc setBuffer:b_attn offset:0 atIndex:8]; [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(ly.gdn_hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(ly.gdn_dv, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_attn);
                    }
                    set_pc(PC_QKV);
                    enc_lin(enc, ly.gdn_out, b_attn, 0, b_o, 0, M); cnt_disp();
                    conc_barrier(enc);
                } else if (ly.kind == 3) {
                    if (mla_q_lora > 0u) {
                        enc_lin(enc, ly.q_a, b_norm, 0, b_attn, 0, M); conc_barrier(enc);
                        struct { uint32_t M, H; float eps; uint32_t uo, hw; } qarp = { M, mla_q_lora, eps, 0u, 1u };
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:b_attn offset:0 atIndex:0]; [enc setBuffer:ly.q_a_norm offset:0 atIndex:1]; [enc setBuffer:b_attn offset:0 atIndex:2];
                        [enc setBytes:&qarp length:sizeof(qarp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; conc_barrier(enc);
                        inv_i8(b_attn);
                        enc_lin(enc, ly.q_b, b_attn, 0, b_q, 0, M); conc_barrier(enc);
                    } else {
                        enc_lin(enc, ly.q, b_norm, 0, b_q, 0, M); conc_barrier(enc);
                    }
                    enc_lin(enc, ly.kv_a, b_norm, 0, b_ag, 0, M); conc_barrier(enc);
                    struct { uint32_t M, nh, hs, poff, pdim, sp; float th, msc; uint32_t hinv; } mrq = {
                        M, QH, HD, mla_nope_dim, mla_pe_dim, start_pos, ly.rope_theta, ly.rope_mscale, ly.rope_inv ? 1u : 0u
                    };
                    [enc setComputePipelineState:p_mla_rope];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:(ly.rope_inv ? ly.rope_inv : b_dummy) offset:0 atIndex:1];
                    [enc setBytes:&mrq length:sizeof(mrq) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    struct { uint32_t M, nh, hs, poff, pdim, sp; float th, msc; uint32_t hinv; } mrk = {
                        M, 1u, mla_kv_lora + mla_pe_dim, mla_kv_lora, mla_pe_dim, start_pos, ly.rope_theta, ly.rope_mscale, ly.rope_inv ? 1u : 0u
                    };
                    [enc setBuffer:b_ag offset:0 atIndex:0]; [enc setBuffer:(ly.rope_inv ? ly.rope_inv : b_dummy) offset:0 atIndex:1];
                    [enc setBytes:&mrk length:sizeof(mrk) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    conc_barrier(enc);

                    struct { uint32_t M, H, stride; float eps; } rsp = { M, mla_kv_lora, mla_kv_lora + mla_pe_dim, eps };
                    [enc setComputePipelineState:p_rms_str];
                    [enc setBuffer:b_ag offset:0 atIndex:0]; [enc setBuffer:ly.kv_a_norm offset:0 atIndex:1]; [enc setBuffer:b_attn offset:0 atIndex:2];
                    [enc setBytes:&rsp length:sizeof(rsp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    conc_barrier(enc);
                    inv_i8(b_q); inv_i8(b_ag); inv_i8(b_attn);

                    enc_lin(enc, ly.kv_b, b_attn, 0, b_gate, 0, M); conc_barrier(enc);
                    struct { uint32_t M, qh, nope, pe, vd, kl; } pkp = { M, QH, mla_nope_dim, mla_pe_dim, mla_v_dim, mla_kv_lora };
                    [enc setComputePipelineState:p_mla_pk];
                    [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_ag offset:0 atIndex:1];
                    [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBuffer:b_v offset:0 atIndex:3]; [enc setBytes:&pkp length:sizeof(pkp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(M * QH * HD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    conc_barrier(enc);

                    struct { uint32_t M, sp, kvh, hd, ms; } kvp = { M, start_pos, KVH, HD, max_seq };
                    [enc setComputePipelineState:p_kva];
                    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b_v offset:0 atIndex:1];
                    [enc setBuffer:ly.k_cache offset:kv_d_off atIndex:2]; [enc setBuffer:ly.k_scale offset:kv_s_off atIndex:3];
                    [enc setBuffer:ly.v_cache offset:kv_d_off atIndex:4]; [enc setBuffer:ly.v_scale offset:kv_s_off atIndex:5];
                    [enc setBytes:&kvp length:sizeof(kvp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(KVH * gph, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    conc_barrier(enc);

                    struct { uint32_t M, sp, qh, kvh, hd; float sc, cap; uint32_t win, hg; } sp = {
                        M, start_pos, QH, KVH, HD, eff_attn_scale, attn_softcap, 0u, 0u
                    };
                    [enc setComputePipelineState:p_sdpa];
                    [enc setBuffer:b_q offset:0 atIndex:0];
                    [enc setBuffer:ly.k_cache offset:kv_d_off atIndex:1]; [enc setBuffer:ly.k_scale offset:kv_s_off atIndex:2];
                    [enc setBuffer:ly.v_cache offset:kv_d_off atIndex:3]; [enc setBuffer:ly.v_scale offset:kv_s_off atIndex:4];
                    [enc setBuffer:b_dummy offset:0 atIndex:5];
                    [enc setBuffer:b_attn offset:0 atIndex:6]; [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    conc_barrier(enc);

                    struct { uint32_t M, qh, hd, vd; } slp = { M, QH, HD, mla_v_dim };
                    [enc setComputePipelineState:p_mla_sl];
                    [enc setBuffer:b_attn offset:0 atIndex:0]; [enc setBuffer:b_gate offset:0 atIndex:1]; [enc setBytes:&slp length:sizeof(slp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(M * QH * mla_v_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    conc_barrier(enc);
                    inv_i8(b_k); inv_i8(b_v); inv_i8(b_attn); inv_i8(b_gate);
                    enc_lin(enc, ly.o, b_gate, 0, b_o, 0, M); conc_barrier(enc);
                } else {
                    set_pc(PC_QKV);
                    const bool use_mega_qkv = (!ly.qk_norm_full) && (HD <= 256u) && ((HD & 31u) == 0u) && (nax_eng.p_mega_qkv_prep != nil);
                    const bool qkv_xhad = uses_xhad(ly.q) || uses_xhad(ly.k) || uses_xhad(ly.v);
                    enc_lin(enc, ly.q, b_norm, 0, (ly.fused_q_gate ? b_attn : b_q), 0, M); cnt_disp();
                    if (qkv_xhad) conc_barrier(enc);
                    enc_lin(enc, ly.k, b_norm, 0, b_k, 0, M); cnt_disp();
                    if (qkv_xhad) conc_barrier(enc);
                    enc_lin(enc, ly.v, b_norm, 0, b_v, 0, M); cnt_disp();
                    conc_barrier(enc);

                    set_pc(PC_ATTN_KV);
                    if (use_mega_qkv) {
                        /* 1-Launch Mega-Fused SplitQGate + QKNorm + RoPE + Q8_0 KV Write (kills 5 serial dispatches!) */
                        struct {
                            uint32_t M, qh, kvh, hd, rdim, sp, ms;
                            float eps; uint32_t uo, fqg, hqn, hkn, qkf;
                            float th, sc, msc; uint32_t hinv;
                            uint32_t hmr, mri, st, sh, sw, wqh;
                        } mqp = {
                            M, QH, KVH, HD, rope_dim, start_pos, max_seq,
                            eps, unit_off, ly.fused_q_gate ? 1u : 0u, ly.q_norm ? 1u : 0u, ly.k_norm ? 1u : 0u, 0u,
                            ly.rope_theta, ly.rope_scale, ly.rope_mscale, ly.rope_inv ? 1u : 0u,
                            0u, 0u, 0u, 0u, 0u, 0u
                        };
                        [enc setComputePipelineState:nax_eng.p_mega_qkv_prep];
                        [enc setBuffer:(ly.fused_q_gate ? b_attn : b_q) offset:0 atIndex:0];
                        [enc setBuffer:b_k offset:0 atIndex:1];
                        [enc setBuffer:b_v offset:0 atIndex:2];
                        [enc setBuffer:(ly.q_norm ? ly.q_norm : b_dummy) offset:0 atIndex:3];
                        [enc setBuffer:(ly.k_norm ? ly.k_norm : b_dummy) offset:0 atIndex:4];
                        [enc setBuffer:(ly.rope_inv ? ly.rope_inv : b_dummy) offset:0 atIndex:5];
                        [enc setBuffer:b_dummy offset:0 atIndex:6];
                        [enc setBuffer:b_q offset:0 atIndex:7];
                        [enc setBuffer:(ly.fused_q_gate ? b_ag : b_dummy) offset:0 atIndex:8];
                        [enc setBuffer:b_dummy offset:0 atIndex:9];
                        [enc setBuffer:ly.k_cache offset:kv_d_off atIndex:10];
                        [enc setBuffer:ly.k_scale offset:kv_s_off atIndex:11];
                        [enc setBuffer:ly.v_cache offset:kv_d_off atIndex:12];
                        [enc setBuffer:ly.v_scale offset:kv_s_off atIndex:13];
                        [enc setBytes:&mqp length:sizeof(mqp) atIndex:14];
                        [enc dispatchThreadgroups:MTLSizeMake(QH + KVH, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        if (ly.fused_q_gate) { inv_i8(b_q); inv_i8(b_ag); }
                    } else {
                        if (ly.fused_q_gate) {
                            struct { uint32_t M, qh, hd; } sqp = { M, QH, HD };
                            [enc setComputePipelineState:p_sqg];
                            [enc setBuffer:b_attn offset:0 atIndex:0]; [enc setBuffer:b_q offset:0 atIndex:1]; [enc setBuffer:b_ag offset:0 atIndex:2];
                            [enc setBytes:&sqp length:sizeof(sqp) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(M * QH * HD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                            conc_barrier(enc);
                            inv_i8(b_q); inv_i8(b_ag);
                        }
                        if (ly.q_norm) {
                            if (ly.qk_norm_full) {
                                struct { uint32_t M, H; float eps; uint32_t uo, hw; } qrp = { M, QH * HD, eps, unit_off, 1u };
                                [enc setComputePipelineState:p_rms]; [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.q_norm offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&qrp length:sizeof(qrp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                            } else {
                                struct { uint32_t M, nh, hd; float eps; uint32_t uo, hw; } hp = { M, QH, HD, eps, unit_off, 1u };
                                [enc setComputePipelineState:p_hrms]; [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.q_norm offset:0 atIndex:1]; [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                            }
                        }
                        if (ly.k_norm) {
                            if (ly.qk_norm_full) {
                                struct { uint32_t M, H; float eps; uint32_t uo, hw; } krp = { M, KVH * HD, eps, unit_off, 1u };
                                [enc setComputePipelineState:p_rms]; [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:ly.k_norm offset:0 atIndex:1]; [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBytes:&krp length:sizeof(krp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                            } else {
                                struct { uint32_t M, nh, hd; float eps; uint32_t uo, hw; } hp = { M, KVH, HD, eps, unit_off, 1u };
                                [enc setComputePipelineState:p_hrms]; [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:ly.k_norm offset:0 atIndex:1]; [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake(KVH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                            }
                        }
                        if (ly.q_norm || ly.k_norm) conc_barrier(enc);
                        struct { uint32_t M, nh, hd, rdim, sp; float th, sc, msc; uint32_t hinv; } rop = {
                            M, QH, HD, rope_dim, start_pos, ly.rope_theta, ly.rope_scale, ly.rope_mscale, ly.rope_inv ? 1u : 0u
                        };
                        [enc setComputePipelineState:p_rope];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:(ly.rope_inv ? ly.rope_inv : b_dummy) offset:0 atIndex:1]; [enc setBytes:&rop length:sizeof(rop) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        rop.nh = KVH;
                        [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:(ly.rope_inv ? ly.rope_inv : b_dummy) offset:0 atIndex:1]; [enc setBytes:&rop length:sizeof(rop) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(KVH, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        conc_barrier(enc);

                        struct { uint32_t M, sp, kvh, hd, ms; } kvp = { M, start_pos, KVH, HD, max_seq };
                        [enc setComputePipelineState:p_kva];
                        [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b_v offset:0 atIndex:1];
                        [enc setBuffer:ly.k_cache offset:kv_d_off atIndex:2]; [enc setBuffer:ly.k_scale offset:kv_s_off atIndex:3];
                        [enc setBuffer:ly.v_cache offset:kv_d_off atIndex:4]; [enc setBuffer:ly.v_scale offset:kv_s_off atIndex:5];
                        [enc setBytes:&kvp length:sizeof(kvp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(KVH * gph, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                    }

                    struct { uint32_t M, sp, qh, kvh, hd; float sc, cap; uint32_t win, hg; } sp = {
                        M, start_pos, QH, KVH, HD, eff_attn_scale, attn_softcap, ly.window, ly.fused_q_gate ? 1u : 0u
                    };
                    if (M >= 17u && nax_eng.has_m5_nax && ((HD == 64u && nax_eng.p_nax_fa_d64) || (HD == 128u && nax_eng.p_nax_fa_d128))) {
                        [enc setComputePipelineState:(HD == 64u ? nax_eng.p_nax_fa_d64 : nax_eng.p_nax_fa_d128)];
                        [enc setBuffer:b_q offset:0 atIndex:0];
                        [enc setBuffer:ly.k_cache offset:kv_d_off atIndex:1]; [enc setBuffer:ly.k_scale offset:kv_s_off atIndex:2];
                        [enc setBuffer:ly.v_cache offset:kv_d_off atIndex:3]; [enc setBuffer:ly.v_scale offset:kv_s_off atIndex:4];
                        [enc setBuffer:(ly.fused_q_gate ? b_ag : b_dummy) offset:0 atIndex:5];
                        [enc setBuffer:b_attn offset:0 atIndex:6]; [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((M + 63u) / 64u, QH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                    } else if (M >= 17u && nax_eng.has_m5_nax && HD == 256u && nax_eng.p_nax_fa_d256) {
                        [enc setComputePipelineState:nax_eng.p_nax_fa_d256];
                        [enc setBuffer:b_q offset:0 atIndex:0];
                        [enc setBuffer:ly.k_cache offset:kv_d_off atIndex:1]; [enc setBuffer:ly.k_scale offset:kv_s_off atIndex:2];
                        [enc setBuffer:ly.v_cache offset:kv_d_off atIndex:3]; [enc setBuffer:ly.v_scale offset:kv_s_off atIndex:4];
                        [enc setBuffer:(ly.fused_q_gate ? b_ag : b_dummy) offset:0 atIndex:5];
                        [enc setBuffer:b_attn offset:0 atIndex:6]; [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, QH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                    } else if (M <= 16u && (start_pos + M) >= 256u && HD <= 256u && (HD & 3u) == 0u &&
                               nax_eng.p_sdpa_split_part && nax_eng.p_sdpa_split_merge && b_sdpa_split) {
                        uint32_t eff_span = (ly.window > 0u) ? std::min(start_pos + M, ly.window) : (start_pos + M);
                        uint32_t nsp = std::min<uint32_t>(16u, std::max<uint32_t>(4u, eff_span / 128u));
                        struct { uint32_t M, sp, qh, kvh, hd; float sc, cap; uint32_t win, hg, nsp; } ssp = {
                            M, start_pos, QH, KVH, HD, eff_attn_scale, attn_softcap, ly.window, ly.fused_q_gate ? 1u : 0u, nsp
                        };
                        [enc setComputePipelineState:nax_eng.p_sdpa_split_part];
                        [enc setBuffer:b_q offset:0 atIndex:0];
                        [enc setBuffer:ly.k_cache offset:kv_d_off atIndex:1]; [enc setBuffer:ly.k_scale offset:kv_s_off atIndex:2];
                        [enc setBuffer:ly.v_cache offset:kv_d_off atIndex:3]; [enc setBuffer:ly.v_scale offset:kv_s_off atIndex:4];
                        [enc setBuffer:b_sdpa_split offset:0 atIndex:5]; [enc setBytes:&ssp length:sizeof(ssp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(nsp, QH, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        conc_barrier(enc);

                        [enc setComputePipelineState:nax_eng.p_sdpa_split_merge];
                        [enc setBuffer:b_sdpa_split offset:0 atIndex:0];
                        [enc setBuffer:(ly.fused_q_gate ? b_ag : b_dummy) offset:0 atIndex:1];
                        [enc setBuffer:b_attn offset:0 atIndex:2]; [enc setBytes:&ssp length:sizeof(ssp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                    } else if (HD <= 256u && (HD & 3u) == 0u && nax_eng.p_sdpa_fast4sg) {
                        [enc setComputePipelineState:nax_eng.p_sdpa_fast4sg];
                        [enc setBuffer:b_q offset:0 atIndex:0];
                        [enc setBuffer:ly.k_cache offset:kv_d_off atIndex:1]; [enc setBuffer:ly.k_scale offset:kv_s_off atIndex:2];
                        [enc setBuffer:ly.v_cache offset:kv_d_off atIndex:3]; [enc setBuffer:ly.v_scale offset:kv_s_off atIndex:4];
                        [enc setBuffer:(ly.fused_q_gate ? b_ag : b_dummy) offset:0 atIndex:5];
                        [enc setBuffer:b_attn offset:0 atIndex:6]; [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                    } else {
                        [enc setComputePipelineState:p_sdpa];
                        [enc setBuffer:b_q offset:0 atIndex:0];
                        [enc setBuffer:ly.k_cache offset:kv_d_off atIndex:1]; [enc setBuffer:ly.k_scale offset:kv_s_off atIndex:2];
                        [enc setBuffer:ly.v_cache offset:kv_d_off atIndex:3]; [enc setBuffer:ly.v_scale offset:kv_s_off atIndex:4];
                        [enc setBuffer:(ly.fused_q_gate ? b_ag : b_dummy) offset:0 atIndex:5];
                        [enc setBuffer:b_attn offset:0 atIndex:6]; [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                    }
                    conc_barrier(enc);
                    inv_i8(b_q); inv_i8(b_k); inv_i8(b_attn);

                    set_pc(PC_QKV);
                    enc_lin(enc, ly.o, b_attn, 0, b_o, 0, M); cnt_disp();
                    conc_barrier(enc);
                }

                const bool can_grouped_nax =
                    ly.is_moe && (M >= 17u) && nax_eng.has_m5_nax &&
                    nax_eng.p_moe_rt_bat && nax_eng.p_moe_sort_plan &&
                    nax_eng.p_nax_moe_gu && nax_eng.p_nax_moe_dn && nax_eng.p_moe_unsort_comb &&
                    b_moe_ids_bat && b_moe_act_i8 && b_moe_sdn &&
                    num_experts <= 512u && top_k <= 32u && (H & 31u) == 0u && (ly.moe_inter & 31u) == 0u &&
                    (ly.moe_kind == 4u || ly.moe_kind == 2u || ly.moe_kind == 20u || (ly.moe_kind == 21u && nax_eng.p_nax_moe_jt_rot && (H & 127u) == 0u)) &&
                    (ly.moe_dn_kind == 4u || ly.moe_dn_kind == 2u || ly.moe_dn_kind == 20u);

                const uint32_t moe_d_bits = ly.moe_dn_bits ? ly.moe_dn_bits : ly.moe_bits;
                const uint32_t moe_d_gs   = ly.moe_dn_gs ? ly.moe_dn_gs : ly.moe_gs;
                const bool can_moe_aff_g64_bm16 =
                    can_grouped_nax && ly.moe_kind == 4u && ly.moe_dn_kind == 4u &&
                    ly.moe_gs == 64u && moe_d_gs == 64u &&
                    (H & 63u) == 0u && H <= 8192u && (ly.moe_inter & 63u) == 0u &&
                    ly.moe_bits <= 8u && moe_d_bits <= 8u &&
                    ly.moe_gb_eff != nil && ly.moe_ub_eff != nil && ly.moe_db_eff != nil &&
                    nax_eng.p_nax_moe_gu_aff_g64[ly.moe_bits] != nil &&
                    nax_eng.p_nax_moe_dn_aff_g64[moe_d_bits] != nil;
                const bool can_moe_aff_g64_bm64 =
                    can_moe_aff_g64_bm16 && (M >= 128u) && (H <= 2560u) &&
                    nax_eng.p_nax_moe_gu_aff_g64_bm64[ly.moe_bits] != nil &&
                    nax_eng.p_nax_moe_dn_aff_g64_bm64[moe_d_bits] != nil;
                const bool can_moe_janght_bm16 =
                    can_grouped_nax && ly.moe_kind == 21u && ly.moe_dn_kind == 20u && ly.moe_dn_bits == 2u &&
                    (H & 127u) == 0u && (ly.moe_inter & 63u) == 0u &&
                    nax_eng.p_nax_moe_jt_rot_g64 != nil &&
                    nax_eng.p_nax_moe_gu_jt_bm16 != nil &&
                    nax_eng.p_nax_moe_dn_jh2_bm16 != nil;
                const bool can_moe_janght_bm64 =
                    can_moe_janght_bm16 && (M >= 128u) &&
                    nax_eng.p_nax_moe_gu_jt_bm64 != nil &&
                    nax_eng.p_nax_moe_dn_jh2_bm64 != nil;

                const bool use_nax_router =
                    can_grouped_nax && (M >= 64u) && (ly.moe_router.kind == 2u) && !ly.moe_router.signs &&
                    ly.moe_router.N == num_experts && ly.moe_router.K == H && (num_experts <= eff_I) &&
                    nax_eng.p_moe_topk_log && p_nax_coop && p_nax_f2bf && p_nax_deq_bf && b_nax_x && b_nax_w && (H <= max_k_nax) &&
                    (num_experts > 32u || (nax_eng.p_bf16_smalln != nil && (H & 3u) == 0u));

                /* Fused Residual #1 (+ residual_mult) + Pre-FF RMSNorm + Qi8 OR Mega-Fused mHC Inject+Collapse! */
                set_pc(PC_NORM_HC);
                uint32_t mlp_want = 0u;
                if (ly.is_moe) {
                    if (can_moe_aff_g64_bm16) mlp_want = 2u;
                    else if (can_grouped_nax && ly.moe_kind != 21u) mlp_want = 1u;
                    else if (ly.has_shared_expert) {
                        uint32_t sm = lin_i8_mode(ly.shared_gate, M);
                        if (sm == 1u || sm == 2u) mlp_want = sm;
                    }
                } else {
                    uint32_t gm = lin_i8_mode(ly.gate, M);
                    if (gm == 1u || gm == 2u) mlp_want = gm;
                }
                if (ly.hc_attn.active && ly.hc_mlp.active) {
                    const bool sg_bf_ok = !ly.has_shared_expert_gate ||
                                          (ly.shared_expert_gate.kind == 2u && !ly.shared_expert_gate.signs &&
                                           ly.shared_expert_gate.N <= 32u && (H & 3u) == 0u && nax_eng.p_bf16_smalln != nil);
                    const bool mlp_want_bf = (M >= 64u) && ly.is_moe &&
                                             (use_nax_router || (ly.has_shared_expert_gate && sg_bf_ok));
                    const bool mlp_skip_f32 = (M >= 64u) && can_moe_aff_g64_bm16 && use_nax_router &&
                                              (mlp_want == 2u) && mlp_want_bf &&
                                              (!ly.has_shared_expert ||
                                               (lin_i8_mode(ly.shared_gate, M) == 2u && lin_i8_mode(ly.shared_up, M) == 2u && sg_bf_ok));
                    cnt_disp(enc_hc_collapse(enc, ly.hc_mlp, M, b_norm, true, b_o, mlp_want, mlp_want_bf, mlp_skip_f32));
                } else {
                    if (ly.pre_ff) {
                        [enc setComputePipelineState:p_rms]; [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBuffer:ly.post_norm offset:0 atIndex:1]; [enc setBuffer:b_o offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_o);
                    }
                    id<MTLBuffer> ff_nw = ly.pre_ff ? ly.pre_ff : ly.post_norm;
                    uint32_t mlp_qi8 = 0u;
                    if (mlp_want != 0u && M >= 64u && nax_eng.has_m5_nax && b_nax_xi8 && b_nax_xsb &&
                        nax_eng.p_mega_res_rms_qi8 && ((H & (mlp_want == 2u ? 63u : 31u)) == 0u)) mlp_qi8 = mlp_want;
                    if (mlp_qi8 != 0u) {
                        bool all_hit = !ly.is_moe && (lin_i8_mode(ly.gate, M) == mlp_qi8) && (lin_i8_mode(ly.up, M) == mlp_qi8);
                        struct { uint32_t M, H; float rm, eps; uint32_t uo, hd, hw, wf32, ug64; } mp = {
                            M, H, residual_mult, eps, unit_off, 1u, ff_nw ? 1u : 0u, all_hit ? 0u : 1u, (mlp_qi8 == 2u) ? 1u : 0u
                        };
                        [enc setComputePipelineState:nax_eng.p_mega_res_rms_qi8];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1];
                        [enc setBuffer:(ff_nw ? ff_nw : b_dummy) offset:0 atIndex:2];
                        [enc setBuffer:b_norm offset:0 atIndex:3];
                        [enc setBuffer:b_nax_xi8 offset:0 atIndex:4];
                        [enc setBuffer:b_nax_xsb offset:0 atIndex:5];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_x); inv_i8(b_norm);
                        ac.set_i8(b_norm, 0, M, H, mlp_qi8);
                    } else {
                        struct { uint32_t M, H; float rm, eps; uint32_t uo, hw; } arp = { M, H, residual_mult, eps, unit_off, ff_nw ? 1u : 0u };
                        [enc setComputePipelineState:p_add_rms];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1];
                        [enc setBuffer:(ff_nw ? ff_nw : b_dummy) offset:0 atIndex:2];
                        [enc setBuffer:b_norm offset:0 atIndex:3]; [enc setBytes:&arp length:sizeof(arp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_x); inv_i8(b_norm);
                    }
                }

                set_pc(PC_MOE_MLP);
                bool used_grouped_moe = false, used_fgu_nax = false, did_down_already = false;
                if (ly.is_moe) {
                    /* Zero-Host-Sync GPU-Resident Sparse MoE:
                     *   - M >= 16 on M5 NAX: 6-dispatch Expert-Grouped INT8 NAX (kills 73K-147K serial dispatches!)
                     *   - M < 16 or M1-M4:   Direct-indexed per-slot zero-host-sync MoE */
                    uint32_t rfmt = (ly.moe_router.kind == 2) ? 1u : 0u;
                    if (can_grouped_nax) {
                        used_grouped_moe = true;
                        const uint32_t tot_slots = M * top_k;
                        const uint32_t bm_moe = (can_moe_aff_g64_bm64 || can_moe_janght_bm64) ? 64u : ((can_moe_aff_g64_bm16 || can_moe_janght_bm16) ? 16u : 32u);
                        const uint32_t disp_tiles = ((tot_slots + bm_moe - 1u) / bm_moe) + num_experts;
                        struct { uint32_t M, E, H, tk, rfmt, ntk, usig, hrb, heb; } brp = {
                            M, num_experts, H, top_k, rfmt, moe_norm_topk ? 1u : 0u, ly.moe_use_sigmoid ? 1u : 0u,
                            ly.moe_router.bias ? 1u : 0u, ly.expert_bias ? 1u : 0u
                        };
                        if (use_nax_router) {
                            enc_lin(enc, ly.moe_router, b_norm, 0, b_gate, 0, M); cnt_disp();
                            [enc setComputePipelineState:nax_eng.p_moe_topk_log];
                            [enc setBuffer:b_gate offset:0 atIndex:0];
                            [enc setBuffer:(ly.expert_bias ? ly.expert_bias : b_dummy) offset:0 atIndex:1];
                            [enc setBuffer:b_moe_ids_bat offset:0 atIndex:2];
                            [enc setBuffer:b_moe_w_bat offset:0 atIndex:3];
                            [enc setBytes:&brp length:sizeof(brp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        } else {
                            [enc setComputePipelineState:nax_eng.p_moe_rt_bat];
                            [enc setBuffer:ly.moe_router.w offset:0 atIndex:0];
                            [enc setBuffer:(ly.moe_router.bias ? ly.moe_router.bias : b_dummy) offset:0 atIndex:1];
                            [enc setBuffer:(ly.expert_bias ? ly.expert_bias : b_dummy) offset:0 atIndex:2];
                            [enc setBuffer:b_norm offset:0 atIndex:3];
                            [enc setBuffer:b_moe_ids_bat offset:0 atIndex:4];
                            [enc setBuffer:b_moe_w_bat offset:0 atIndex:5];
                            [enc setBytes:&brp length:sizeof(brp) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        }

                        struct { uint32_t tot_slots, E, bm; } spp = { tot_slots, num_experts, bm_moe };
                        [enc setComputePipelineState:nax_eng.p_moe_sort_plan];
                        [enc setBuffer:b_moe_ids_bat offset:0 atIndex:0];
                        [enc setBuffer:b_moe_stoks offset:0 atIndex:1];
                        [enc setBuffer:b_moe_inv offset:0 atIndex:2];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:3];
                        [enc setBuffer:b_moe_ntiles offset:0 atIndex:4];
                        [enc setBytes:&spp length:sizeof(spp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();

                        if (can_moe_aff_g64_bm64) {
                            if (!ac.hit_i8(b_norm, 0, M, H, 2u)) {
                                struct { uint32_t M, K, fw; } qp = { M, H, 0u };
                                [enc setComputePipelineState:nax_eng.p_quant_rows_qi8_g64];
                                [enc setBuffer:b_norm offset:0 atIndex:0];
                                [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                                [enc setBuffer:b_nax_xsb offset:0 atIndex:2];
                                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(((H / 64u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                                ac.set_i8(b_norm, 0, M, H, 2u, b_nax_xi8, b_nax_xsb);
                            }
                            id<MTLBuffer> xi8_m = ac.i8_data ? ac.i8_data : b_nax_xi8;
                            id<MTLBuffer> xsb_m = ac.i8_scales ? ac.i8_scales : b_nax_xsb;
                            struct { uint32_t tk, N, K, wpr, ak; } gup = { top_k, ly.moe_inter, H, ly.moe_gu_wpr, mlp_act };
                            [enc setComputePipelineState:nax_eng.p_nax_moe_gu_aff_g64_bm64[ly.moe_bits]];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_gb_eff offset:0 atIndex:2];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:3]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:4]; [enc setBuffer:ly.moe_ub_eff offset:0 atIndex:5];
                            [enc setBuffer:xi8_m offset:0 atIndex:6]; [enc setBuffer:xsb_m offset:0 atIndex:7];
                            [enc setBuffer:b_moe_stoks offset:0 atIndex:8]; [enc setBuffer:b_moe_tiles offset:0 atIndex:9]; [enc setBuffer:b_moe_ntiles offset:0 atIndex:10];
                            [enc setBuffer:b_moe_act_i8 offset:0 atIndex:11]; [enc setBuffer:b_moe_act_sb offset:0 atIndex:12];
                            [enc setBytes:&gup length:sizeof(gup) atIndex:13];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 63u) / 64u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();

                            struct { uint32_t tk, N, K, wpr, ak; } dnp = { top_k, H, ly.moe_inter, ly.moe_dn_wpr, 0u };
                            [enc setComputePipelineState:nax_eng.p_nax_moe_dn_aff_g64_bm64[moe_d_bits]];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_db_eff offset:0 atIndex:2];
                            [enc setBuffer:b_moe_act_i8 offset:0 atIndex:3]; [enc setBuffer:b_moe_act_sb offset:0 atIndex:4];
                            [enc setBuffer:b_moe_tiles offset:0 atIndex:5]; [enc setBuffer:b_moe_ntiles offset:0 atIndex:6];
                            [enc setBuffer:b_moe_sdn offset:0 atIndex:7]; [enc setBytes:&dnp length:sizeof(dnp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        } else if (can_moe_aff_g64_bm16) {
                            if (!ac.hit_i8(b_norm, 0, M, H, 2u)) {
                                struct { uint32_t M, K, fw; } qp = { M, H, 0u };
                                [enc setComputePipelineState:nax_eng.p_quant_rows_qi8_g64];
                                [enc setBuffer:b_norm offset:0 atIndex:0];
                                [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                                [enc setBuffer:b_nax_xsb offset:0 atIndex:2];
                                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(((H / 64u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                                ac.set_i8(b_norm, 0, M, H, 2u, b_nax_xi8, b_nax_xsb);
                            }
                            id<MTLBuffer> xi8_m = ac.i8_data ? ac.i8_data : b_nax_xi8;
                            id<MTLBuffer> xsb_m = ac.i8_scales ? ac.i8_scales : b_nax_xsb;
                            struct { uint32_t tk, N, K, wpr, ak; } gup = { top_k, ly.moe_inter, H, ly.moe_gu_wpr, mlp_act };
                            [enc setComputePipelineState:nax_eng.p_nax_moe_gu_aff_g64[ly.moe_bits]];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_gb_eff offset:0 atIndex:2];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:3]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:4]; [enc setBuffer:ly.moe_ub_eff offset:0 atIndex:5];
                            [enc setBuffer:xi8_m offset:0 atIndex:6]; [enc setBuffer:xsb_m offset:0 atIndex:7];
                            [enc setBuffer:b_moe_stoks offset:0 atIndex:8]; [enc setBuffer:b_moe_tiles offset:0 atIndex:9]; [enc setBuffer:b_moe_ntiles offset:0 atIndex:10];
                            [enc setBuffer:b_moe_act_i8 offset:0 atIndex:11]; [enc setBuffer:b_moe_act_sb offset:0 atIndex:12];
                            [enc setBytes:&gup length:sizeof(gup) atIndex:13];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 63u) / 64u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();

                            struct { uint32_t tk, N, K, wpr, ak; } dnp = { top_k, H, ly.moe_inter, ly.moe_dn_wpr, 0u };
                            [enc setComputePipelineState:nax_eng.p_nax_moe_dn_aff_g64[moe_d_bits]];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_db_eff offset:0 atIndex:2];
                            [enc setBuffer:b_moe_act_i8 offset:0 atIndex:3]; [enc setBuffer:b_moe_act_sb offset:0 atIndex:4];
                            [enc setBuffer:b_moe_tiles offset:0 atIndex:5]; [enc setBuffer:b_moe_ntiles offset:0 atIndex:6];
                            [enc setBuffer:b_moe_sdn offset:0 atIndex:7]; [enc setBytes:&dnp length:sizeof(dnp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 127u) / 128u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else if (can_moe_janght_bm16) {
                            const bool use_jt_tok = can_moe_janght_bm64 && ly.moe_jt_no_ocol &&
                                                    nax_eng.p_nax_moe_jt_tok_rot_g64 && nax_eng.p_nax_moe_gu_jt_bm64_tok;
                            if (use_jt_tok) {
                                /* Wave 7B-3: 8x-16x faster Token-Level Hadamard-128 + ALU/NAX Overlapped BM=64 JANGT! */
                                struct { uint32_t M, K, same_su; } trp = { M, H, ly.moe_jt_same_su ? 1u : 0u };
                                [enc setComputePipelineState:nax_eng.p_nax_moe_jt_tok_rot_g64];
                                [enc setBuffer:b_norm offset:0 atIndex:0];
                                [enc setBuffer:ly.moe_g_su offset:0 atIndex:1];
                                [enc setBuffer:ly.moe_u_su offset:0 atIndex:2];
                                [enc setBuffer:b_moe_rot_gi8 offset:0 atIndex:3];
                                [enc setBuffer:b_moe_rot_gsb offset:0 atIndex:4];
                                [enc setBuffer:b_moe_rot_ui8 offset:0 atIndex:5];
                                [enc setBuffer:b_moe_rot_usb offset:0 atIndex:6];
                                [enc setBytes:&trp length:sizeof(trp) atIndex:7];
                                [enc dispatchThreadgroups:MTLSizeMake((H + 511u) / 512u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();

                                struct {
                                    uint32_t tk, N, K, wpr, ak, dfw, jO, jb2, jmul, jho;
                                    float m0, m1, i0, i1;
                                } gup = {
                                    top_k, ly.moe_inter, H, ly.moe_gu_wpr, mlp_act, 1u,
                                    0u, ly.moe_jt_p.b2, ly.moe_jt_p.mul, ly.moe_jt_same_su ? 1u : 0u,
                                    ly.moe_jt_p.mu0, ly.moe_jt_p.mu1, ly.moe_jt_p.inv_sd0, ly.moe_jt_p.inv_sd1
                                };
                                [enc setComputePipelineState:nax_eng.p_nax_moe_gu_jt_bm64_tok];
                                [enc setBuffer:ly.moe_gq offset:0 atIndex:0];
                                [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1];
                                [enc setBuffer:ly.moe_uq offset:0 atIndex:2];
                                [enc setBuffer:ly.moe_us_b offset:0 atIndex:3];
                                [enc setBuffer:b_moe_rot_gi8 offset:0 atIndex:4]; [enc setBuffer:b_moe_rot_gsb offset:0 atIndex:5];
                                [enc setBuffer:b_moe_rot_ui8 offset:0 atIndex:6]; [enc setBuffer:b_moe_rot_usb offset:0 atIndex:7];
                                [enc setBuffer:b_moe_stoks offset:0 atIndex:8];
                                [enc setBuffer:b_moe_tiles offset:0 atIndex:9];
                                [enc setBuffer:b_moe_ntiles offset:0 atIndex:10];
                                [enc setBuffer:b_moe_act_i8 offset:0 atIndex:11];
                                [enc setBuffer:b_moe_act_sb offset:0 atIndex:12];
                                [enc setBytes:&gup length:sizeof(gup) atIndex:13];
                                [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 63u) / 64u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                            } else {
                                struct { uint32_t ts, tk, K, O, ho; } jrp = {
                                    tot_slots, top_k, H, ly.moe_jt_ocol_n, (ly.moe_g_ocol != nil) ? 1u : 0u
                                };
                                [enc setComputePipelineState:nax_eng.p_nax_moe_jt_rot_g64];
                                [enc setBuffer:b_norm offset:0 atIndex:0];
                                [enc setBuffer:ly.moe_g_su offset:0 atIndex:1];
                                [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:2];
                                [enc setBuffer:ly.moe_u_su offset:0 atIndex:3];
                                [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:4];
                                [enc setBuffer:b_moe_stoks offset:0 atIndex:5];
                                [enc setBuffer:b_moe_ids_bat offset:0 atIndex:6];
                                [enc setBuffer:b_moe_rot_gi8 offset:0 atIndex:7];
                                [enc setBuffer:b_moe_rot_gsb offset:0 atIndex:8];
                                [enc setBuffer:b_moe_rot_ui8 offset:0 atIndex:9];
                                [enc setBuffer:b_moe_rot_usb offset:0 atIndex:10];
                                [enc setBytes:&jrp length:sizeof(jrp) atIndex:11];
                                [enc dispatchThreadgroups:MTLSizeMake((H + 511u) / 512u, tot_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();

                                struct {
                                    uint32_t tk, N, K, wpr, ak, dfw, jO, jb2, jmul, jho;
                                    float m0, m1, i0, i1;
                                } gup = {
                                    top_k, ly.moe_inter, H, ly.moe_gu_wpr, mlp_act, 1u,
                                    ly.moe_jt_ocol_n, ly.moe_jt_p.b2, ly.moe_jt_p.mul, (ly.moe_g_ocol && ly.moe_gb) ? 1u : 0u,
                                    ly.moe_jt_p.mu0, ly.moe_jt_p.mu1, ly.moe_jt_p.inv_sd0, ly.moe_jt_p.inv_sd1
                                };
                                [enc setComputePipelineState:(can_moe_janght_bm64 ? nax_eng.p_nax_moe_gu_jt_bm64 : nax_eng.p_nax_moe_gu_jt_bm16)];
                                [enc setBuffer:ly.moe_gq offset:0 atIndex:0];
                                [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1];
                                [enc setBuffer:(ly.moe_gb ? ly.moe_gb : b_dummy) offset:0 atIndex:2];
                                [enc setBuffer:ly.moe_uq offset:0 atIndex:3];
                                [enc setBuffer:ly.moe_us_b offset:0 atIndex:4];
                                [enc setBuffer:(ly.moe_ub ? ly.moe_ub : b_dummy) offset:0 atIndex:5];
                                [enc setBuffer:b_moe_rot_gi8 offset:0 atIndex:6]; [enc setBuffer:b_moe_rot_gsb offset:0 atIndex:7];
                                [enc setBuffer:b_moe_rot_ui8 offset:0 atIndex:8]; [enc setBuffer:b_moe_rot_usb offset:0 atIndex:9];
                                [enc setBuffer:b_norm offset:0 atIndex:10];
                                [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:11];
                                [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:12];
                                [enc setBuffer:b_moe_stoks offset:0 atIndex:13];
                                [enc setBuffer:b_moe_tiles offset:0 atIndex:14];
                                [enc setBuffer:b_moe_ntiles offset:0 atIndex:15];
                                [enc setBuffer:b_moe_act_i8 offset:0 atIndex:16];
                                [enc setBuffer:b_moe_act_sb offset:0 atIndex:17];
                                [enc setBytes:&gup length:sizeof(gup) atIndex:18];
                                [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 63u) / 64u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(can_moe_janght_bm64 ? 128u : 64u, 1, 1)]; cnt_disp();
                            }

                            struct { uint32_t N, K, wpr; } dnp = { H, ly.moe_inter, ly.moe_dn_wpr };
                            [enc setComputePipelineState:(can_moe_janght_bm64 ? nax_eng.p_nax_moe_dn_jh2_bm64 : nax_eng.p_nax_moe_dn_jh2_bm16)];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0];
                            [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1];
                            [enc setBuffer:b_moe_act_i8 offset:0 atIndex:2];
                            [enc setBuffer:b_moe_act_sb offset:0 atIndex:3];
                            [enc setBuffer:b_moe_tiles offset:0 atIndex:4];
                            [enc setBuffer:b_moe_ntiles offset:0 atIndex:5];
                            [enc setBuffer:b_moe_sdn offset:0 atIndex:6];
                            [enc setBytes:&dnp length:sizeof(dnp) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(can_moe_janght_bm64 ? ((H + 63u) / 64u) : ((H + 127u) / 128u), disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(can_moe_janght_bm64 ? 128u : 64u, 1, 1)]; cnt_disp();
                        } else {
                        id<MTLBuffer> xg_i8 = b_nax_xi8, xg_sb = b_nax_xsb, xu_i8 = b_nax_xi8, xu_sb = b_nax_xsb;
                        if (ly.moe_kind == 21u) {
                            struct {
                                uint32_t kind, tk, N, K, bits, gs, wpr, gsh, ak, dfw, wi8;
                                uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                            } jrp = {
                                21u, top_k, tot_slots, H, 0u, 0u, ly.moe_gu_wpr, 5u, mlp_act, 0u, 1u,
                                ly.moe_jt_ocol_n, ly.moe_jt_p.b2, ly.moe_jt_p.mul, (ly.moe_g_ocol != nil) ? 1u : 0u,
                                ly.moe_jt_p.mu0, ly.moe_jt_p.mu1, ly.moe_jt_p.inv_sd0, ly.moe_jt_p.inv_sd1
                            };
                            [enc setComputePipelineState:nax_eng.p_nax_moe_jt_rot];
                            [enc setBuffer:b_norm offset:0 atIndex:0];
                            [enc setBuffer:ly.moe_g_su offset:0 atIndex:1];
                            [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:2];
                            [enc setBuffer:ly.moe_u_su offset:0 atIndex:3];
                            [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:4];
                            [enc setBuffer:b_moe_stoks offset:0 atIndex:5];
                            [enc setBuffer:b_moe_ids_bat offset:0 atIndex:6];
                            [enc setBuffer:b_moe_rot_gi8 offset:0 atIndex:7];
                            [enc setBuffer:b_moe_rot_gsb offset:0 atIndex:8];
                            [enc setBuffer:b_moe_rot_ui8 offset:0 atIndex:9];
                            [enc setBuffer:b_moe_rot_usb offset:0 atIndex:10];
                            [enc setBytes:&jrp length:sizeof(jrp) atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake(H >> 7u, tot_slots, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                            xg_i8 = b_moe_rot_gi8; xg_sb = b_moe_rot_gsb;
                            xu_i8 = b_moe_rot_ui8; xu_sb = b_moe_rot_usb;
                        } else if (!ac.hit_i8(b_norm, 0, M, H, (ly.moe_kind == 20u) ? 3u : 1u)) {
                            uint32_t need_fw = (ly.moe_kind == 20u) ? 1u : 0u;
                            struct { uint32_t M, K, fw; } qp = { M, H, need_fw };
                            [enc setComputePipelineState:nax_eng.p_quant_rows_qi8];
                            [enc setBuffer:b_norm offset:0 atIndex:0];
                            [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                            [enc setBuffer:b_nax_xsb offset:0 atIndex:2];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(((H / 32u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                            ac.set_i8(b_norm, 0, M, H, need_fw ? 3u : 1u, b_nax_xi8, b_nax_xsb);
                        }

                        uint32_t gsh = ly.moe_gs ? ctz_gs(ly.moe_gs) : 6u;
                        struct {
                            uint32_t kind, tk, N, K, bits, gs, wpr, gsh, ak, dfw, wi8;
                            uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                        } gup = {
                            ly.moe_kind, top_k, ly.moe_inter, H, ly.moe_bits, ly.moe_gs, ly.moe_gu_wpr, gsh,
                            mlp_act, (ly.moe_dn_kind == 20u) ? 1u : 0u, 1u,
                            ly.moe_jt_ocol_n, ly.moe_jt_p.b2, ly.moe_jt_p.mul, (ly.moe_g_ocol && ly.moe_gb) ? 1u : 0u,
                            ly.moe_jt_p.mu0, ly.moe_jt_p.mu1, ly.moe_jt_p.inv_sd0, ly.moe_jt_p.inv_sd1
                        };
                        [enc setComputePipelineState:nax_eng.p_nax_moe_gu];
                        [enc setBuffer:ly.moe_gq offset:0 atIndex:0];
                        [enc setBuffer:(ly.moe_gs_b ? ly.moe_gs_b : b_dummy) offset:0 atIndex:1];
                        [enc setBuffer:(ly.moe_gb ? ly.moe_gb : b_dummy) offset:0 atIndex:2];
                        [enc setBuffer:ly.moe_uq offset:0 atIndex:3];
                        [enc setBuffer:(ly.moe_us_b ? ly.moe_us_b : b_dummy) offset:0 atIndex:4];
                        [enc setBuffer:(ly.moe_ub ? ly.moe_ub : b_dummy) offset:0 atIndex:5];
                        [enc setBuffer:xg_i8 offset:0 atIndex:6]; [enc setBuffer:xg_sb offset:0 atIndex:7];
                        [enc setBuffer:xu_i8 offset:0 atIndex:8]; [enc setBuffer:xu_sb offset:0 atIndex:9];
                        [enc setBuffer:b_norm offset:0 atIndex:10];
                        [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:11];
                        [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:12];
                        [enc setBuffer:b_moe_stoks offset:0 atIndex:13];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:14];
                        [enc setBuffer:b_moe_ntiles offset:0 atIndex:15];
                        [enc setBuffer:b_moe_act_i8 offset:0 atIndex:16];
                        [enc setBuffer:b_moe_act_sb offset:0 atIndex:17];
                        [enc setBuffer:b_act offset:0 atIndex:18];
                        [enc setBytes:&gup length:sizeof(gup) atIndex:19];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 31u) / 32u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();

                        uint32_t d_bits = ly.moe_dn_bits ? ly.moe_dn_bits : ly.moe_bits;
                        uint32_t d_gs   = (ly.moe_dn_kind == 20u) ? 32u : (ly.moe_dn_gs ? ly.moe_dn_gs : ly.moe_gs);
                        uint32_t dsh    = d_gs ? ctz_gs(d_gs) : 6u;
                        struct {
                            uint32_t kind, tk, N, K, bits, gs, wpr, gsh, ak, dfw, wi8;
                            uint32_t jO, jb2, jmul, jho; float jmu0, jmu1, jis0, jis1;
                        } dnp = {
                            ly.moe_dn_kind, top_k, H, ly.moe_inter, d_bits, d_gs, ly.moe_dn_wpr, dsh,
                            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, 0, 0
                        };
                        [enc setComputePipelineState:nax_eng.p_nax_moe_dn];
                        [enc setBuffer:ly.moe_dq offset:0 atIndex:0];
                        [enc setBuffer:(ly.moe_ds_b ? ly.moe_ds_b : b_dummy) offset:0 atIndex:1];
                        [enc setBuffer:(ly.moe_db ? ly.moe_db : b_dummy) offset:0 atIndex:2];
                        [enc setBuffer:b_moe_act_i8 offset:0 atIndex:3];
                        [enc setBuffer:b_moe_act_sb offset:0 atIndex:4];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:5];
                        [enc setBuffer:b_moe_ntiles offset:0 atIndex:6];
                        [enc setBuffer:b_moe_sdn offset:0 atIndex:7];
                        [enc setBytes:&dnp length:sizeof(dnp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        }

                        if (ly.has_shared_expert) {
                            enc_lin(enc, ly.shared_gate, b_norm, 0, b_gate, 0, M);
                            enc_lin(enc, ly.shared_up,   b_norm, 0, b_up, 0, M);
                            if (ly.has_shared_expert_gate) enc_lin(enc, ly.shared_expert_gate, b_norm, 0, b_sg, 0, M);
                            uint32_t sh_dn_mode = lin_i8_mode(ly.shared_down, M);
                            if (sh_dn_mode != 0u && nax_eng.p_mega_act_qi8 &&
                                ((ly.shared_down.K & (sh_dn_mode == 2u ? 63u : 31u)) == 0u)) {
                                struct { uint32_t M, K, ak, fw, wf32, ug64; } ap = {
                                    M, ly.shared_gate.N, mlp_act, (sh_dn_mode == 3u) ? 1u : 0u, 0u, (sh_dn_mode == 2u) ? 1u : 0u
                                };
                                uint32_t nb = (sh_dn_mode == 2u) ? ((ly.shared_gate.N + 63u) >> 6u) : ((ly.shared_gate.N + 31u) >> 5u);
                                [enc setComputePipelineState:nax_eng.p_mega_act_qi8];
                                [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1];
                                [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBuffer:b_nax_xi8 offset:0 atIndex:3];
                                [enc setBuffer:b_nax_xsb offset:0 atIndex:4]; [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake((nb + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                inv_i8(b_act);
                                ac.set_i8(b_act, 0, M, ly.shared_down.K, sh_dn_mode);
                            } else {
                                struct { uint32_t n, kind; } sep = { M * ly.shared_gate.N, mlp_act };
                                [enc setComputePipelineState:p_act]; [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1]; [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBytes:&sep length:sizeof(sep) atIndex:3];
                                [enc dispatchThreads:MTLSizeMake(M * ly.shared_gate.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                inv_i8(b_act);
                            }
                            enc_lin(enc, ly.shared_down, b_act, 0, b_o, 0, M, false);
                        }
                        struct { uint32_t M, H, tk; float rsc; uint32_t hs, hsg; } ucp = {
                            M, H, top_k, routed_scaling_factor, ly.has_shared_expert ? 1u : 0u, ly.has_shared_expert_gate ? 1u : 0u
                        };
                        [enc setComputePipelineState:nax_eng.p_moe_unsort_comb];
                        [enc setBuffer:b_moe_sdn offset:0 atIndex:0];
                        [enc setBuffer:b_moe_inv offset:0 atIndex:1];
                        [enc setBuffer:b_moe_w_bat offset:0 atIndex:2];
                        [enc setBuffer:b_o offset:0 atIndex:3];
                        [enc setBuffer:b_sg offset:0 atIndex:4];
                        [enc setBuffer:b_down offset:0 atIndex:5];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:6];
                        [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        inv_i8(b_down);
                    } else if (M == 1u && num_experts <= 512u && nax_eng.p_moe_topk_log != nil) {
                        /* Wave 7A Concurrent Multi-TG M=1 MoE + 2-Launch Fused Shared Expert!
                         * Wave 1: moe_router (64 TGs!) || shared_fgu -> b_gate || shared_expert_gate -> b_sg
                         * Wave 2: p_moe_topk_log (1 SG) || shared_down (b_gate -> b_o)
                         * Wave 3: routed_gu (dual JANGT rot / 128-bit Affine / BF16)
                         * Wave 4: routed_down (2-slot half-warp / inline FWHT-32 JANGH) + fused routed_scale + shared! */
                        used_grouped_moe = true; /* accurate dispatch count tracked inline below */
                        const bool can_sh_fgu =
                            ly.has_shared_expert && !ly.shared_gate.bias && !ly.shared_up.bias &&
                            !ly.shared_gate.signs && !ly.shared_up.signs &&
                            !uses_xhad(ly.shared_down) &&
                            (!ly.has_shared_expert_gate || !uses_xhad(ly.shared_expert_gate)) &&
                            (ly.shared_gate.kind == ly.shared_up.kind) &&
                            (ly.shared_gate.kind == 4 || ly.shared_gate.kind == 2) &&
                            (ly.shared_gate.N == ly.shared_up.N) && (ly.shared_gate.K == ly.shared_up.K) &&
                            (ly.shared_gate.bits == ly.shared_up.bits) && (ly.shared_gate.gs == ly.shared_up.gs);

                        /* Wave 1 */
                        enc_lin(enc, ly.moe_router, b_norm, 0, b_up, 0, 1u); cnt_disp();
                        if (can_sh_fgu) {
                            if (uses_xhad(ly.moe_router)) conc_barrier(enc);
                            if (ly.shared_gate.kind == 4) {
                                uint32_t gsh = ly.shared_gate.gs ? ctz_gs(ly.shared_gate.gs) : 6u;
                                struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = {
                                    1u, ly.shared_gate.N, ly.shared_gate.K, ly.shared_gate.bits, ly.shared_gate.gs, ly.shared_gate.wpr, mlp_act, gsh
                                };
                                [enc setComputePipelineState:p_fgu_aff];
                                [enc setBuffer:ly.shared_gate.w offset:0 atIndex:0]; [enc setBuffer:ly.shared_gate.s offset:0 atIndex:1]; [enc setBuffer:ly.shared_gate.b offset:0 atIndex:2];
                                [enc setBuffer:ly.shared_up.w offset:0 atIndex:3];   [enc setBuffer:ly.shared_up.s offset:0 atIndex:4];   [enc setBuffer:ly.shared_up.b offset:0 atIndex:5];
                                [enc setBuffer:b_norm offset:0 atIndex:6]; [enc setBuffer:b_gate offset:0 atIndex:7]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:8];
                                [enc dispatchThreadgroups:MTLSizeMake((ly.shared_gate.N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                            } else {
                                struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = {
                                    1u, ly.shared_gate.N, ly.shared_gate.K, 0u, 0u, 0u, mlp_act, 6u
                                };
                                [enc setComputePipelineState:p_fgu_bf];
                                [enc setBuffer:ly.shared_gate.w offset:0 atIndex:0]; [enc setBuffer:ly.shared_up.w offset:0 atIndex:1];
                                [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_gate offset:0 atIndex:3]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((ly.shared_gate.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                            }
                            if (ly.has_shared_expert_gate) {
                                enc_lin(enc, ly.shared_expert_gate, b_norm, 0, b_sg, 0, 1u); cnt_disp();
                            }
                        }
                        conc_barrier(enc);

                        /* Wave 2 */
                        struct { uint32_t M, E, H, tk, rfmt, ntk, usig, hrb, heb; } brp = {
                            1u, num_experts, H, top_k, rfmt, moe_norm_topk ? 1u : 0u, ly.moe_use_sigmoid ? 1u : 0u,
                            ly.moe_router.bias ? 1u : 0u, ly.expert_bias ? 1u : 0u
                        };
                        [enc setComputePipelineState:nax_eng.p_moe_topk_log];
                        [enc setBuffer:b_up offset:0 atIndex:0];
                        [enc setBuffer:(ly.expert_bias ? ly.expert_bias : b_dummy) offset:0 atIndex:1];
                        [enc setBuffer:b_moe_ids offset:0 atIndex:2];
                        [enc setBuffer:b_moe_w offset:0 atIndex:3];
                        [enc setBytes:&brp length:sizeof(brp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        if (can_sh_fgu) {
                            enc_lin(enc, ly.shared_down, b_gate, 0, b_o, 0, 1u); cnt_disp();
                        }
                        conc_barrier(enc);

                        /* Wave 3 */
                        if (ly.moe_kind == 21) {
                            struct { uint32_t tk, K, O, ho; } rtp = { top_k, H, ly.moe_jt_ocol_n, (ly.moe_g_ocol != nil) ? 1u : 0u };
                            [enc setComputePipelineState:p_moe_jt_rot2];
                            [enc setBuffer:b_norm offset:0 atIndex:0];
                            [enc setBuffer:ly.moe_g_su offset:0 atIndex:1];
                            [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:2];
                            [enc setBuffer:ly.moe_u_su offset:0 atIndex:3];
                            [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:4];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:5];
                            [enc setBuffer:b_jt_rg offset:0 atIndex:6];
                            [enc setBuffer:b_jt_ru offset:0 atIndex:7];
                            [enc setBytes:&rtp length:sizeof(rtp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(H >> 7u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                            conc_barrier(enc);

                            struct {
                                uint32_t tk, N, K, W, O, b2, mul, ho, ak;
                                float mu0, mu1, isd0, isd1;
                            } jgp = {
                                top_k, ly.moe_inter, H, ly.moe_gu_wpr, ly.moe_jt_ocol_n,
                                ly.moe_jt_p.b2, ly.moe_jt_p.mul, (ly.moe_g_ocol && ly.moe_gb) ? 1u : 0u, mlp_act,
                                ly.moe_jt_p.mu0, ly.moe_jt_p.mu1, ly.moe_jt_p.inv_sd0, ly.moe_jt_p.inv_sd1
                            };
                            [enc setComputePipelineState:p_moe_gu_jt];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1];
                            [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:2];
                            [enc setBuffer:(ly.moe_gb ? ly.moe_gb : b_dummy) offset:0 atIndex:3];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:4]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:5];
                            [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:6];
                            [enc setBuffer:(ly.moe_ub ? ly.moe_ub : b_dummy) offset:0 atIndex:7];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:8];
                            [enc setBuffer:b_norm offset:0 atIndex:9];
                            [enc setBuffer:b_jt_rg offset:0 atIndex:10];
                            [enc setBuffer:b_jt_ru offset:0 atIndex:11];
                            [enc setBuffer:b_act offset:0 atIndex:12];
                            [enc setBytes:&jgp length:sizeof(jgp) atIndex:13];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 3u) / 4u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else if (ly.moe_kind == 20 && nax_eng.p_moe_gu_jh != nil) {
                            struct { uint32_t n, kind; } fp = { H, 0u };
                            [enc setComputePipelineState:p_fwht32];
                            [enc setBuffer:b_norm offset:0 atIndex:0]; [enc setBuffer:b_xhad offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(H >> 5u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                            conc_barrier(enc);
                            struct { uint32_t tk, N, K, bits, wpr, ak; } jhp = {
                                top_k, ly.moe_inter, H, ly.moe_bits, ly.moe_gu_wpr, mlp_act
                            };
                            [enc setComputePipelineState:nax_eng.p_moe_gu_jh];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:2]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:3];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:4]; [enc setBuffer:b_xhad offset:0 atIndex:5];
                            [enc setBuffer:b_act offset:0 atIndex:6]; [enc setBytes:&jhp length:sizeof(jhp) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 3u) / 4u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else if (ly.moe_kind == 4) {
                            uint32_t gsh = ly.moe_gs ? ctz_gs(ly.moe_gs) : 6u;
                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; } mgp = {
                                top_k, ly.moe_inter, H, ly.moe_bits, ly.moe_gs, ly.moe_gu_wpr, mlp_act, gsh
                            };
                            [enc setComputePipelineState:p_moe_gu_aff];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_gb offset:0 atIndex:2];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:3]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:4]; [enc setBuffer:ly.moe_ub offset:0 atIndex:5];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:6]; [enc setBuffer:b_norm offset:0 atIndex:7];
                            [enc setBuffer:b_act offset:0 atIndex:8]; [enc setBytes:&mgp length:sizeof(mgp) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 3u) / 4u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else {
                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; } mgp = { top_k, ly.moe_inter, H, 0u, 0u, 0u, mlp_act, 6u };
                            [enc setComputePipelineState:p_moe_gu_bf];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_uq offset:0 atIndex:1];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:2]; [enc setBuffer:b_norm offset:0 atIndex:3];
                            [enc setBuffer:b_act offset:0 atIndex:4]; [enc setBytes:&mgp length:sizeof(mgp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 7u) / 8u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        }
                        conc_barrier(enc);

                        /* Wave 4 (Fused routed_scale + shared_expert epilogue!) */
                        const uint32_t fuse_sh = can_sh_fgu ? 1u : 0u;
                        const uint32_t fuse_sg = (can_sh_fgu && ly.has_shared_expert_gate) ? 1u : 0u;
                        if (ly.moe_dn_kind == 20) {
                            const bool inline_fwht = (ly.moe_inter <= 512u && (ly.moe_inter & 31u) == 0u);
                            id<MTLBuffer> jh_act = b_act;
                            if (!inline_fwht) {
                                struct { uint32_t n, kind; } fp = { ly.moe_inter, 0u };
                                [enc setComputePipelineState:p_fwht32];
                                [enc setBuffer:b_act offset:0 atIndex:0]; [enc setBuffer:b_xhad offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake(ly.moe_inter >> 5u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                                conc_barrier(enc);
                                jh_act = b_xhad;
                            }
                            struct { uint32_t M, N, K, bits, wpr, dfw; float rsc; uint32_t hsh, hsg; } mdp = {
                                top_k, H, ly.moe_inter, ly.moe_dn_bits, ly.moe_dn_wpr, inline_fwht ? 1u : 0u,
                                routed_scaling_factor, fuse_sh, fuse_sg
                            };
                            [enc setComputePipelineState:p_moe_dn_jh];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:2]; [enc setBuffer:b_moe_w offset:0 atIndex:3];
                            [enc setBuffer:jh_act offset:0 atIndex:4]; [enc setBuffer:b_down offset:0 atIndex:5];
                            [enc setBuffer:(fuse_sh ? b_o : b_dummy) offset:0 atIndex:6];
                            [enc setBuffer:(fuse_sg ? b_sg : b_dummy) offset:0 atIndex:7];
                            [enc setBytes:&mdp length:sizeof(mdp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else if (ly.moe_dn_kind == 4) {
                            uint32_t d_bits = ly.moe_dn_bits ? ly.moe_dn_bits : ly.moe_bits;
                            uint32_t d_gs   = ly.moe_dn_gs ? ly.moe_dn_gs : ly.moe_gs;
                            uint32_t dsh = d_gs ? ctz_gs(d_gs) : 6u;
                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; float rsc; uint32_t hsh, hsg; } mdp = {
                                top_k, H, ly.moe_inter, d_bits, d_gs, ly.moe_dn_wpr, 0u, dsh,
                                routed_scaling_factor, fuse_sh, fuse_sg
                            };
                            [enc setComputePipelineState:p_moe_dn_aff];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_db offset:0 atIndex:2];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:3]; [enc setBuffer:b_moe_w offset:0 atIndex:4];
                            [enc setBuffer:b_act offset:0 atIndex:5]; [enc setBuffer:b_down offset:0 atIndex:6];
                            [enc setBuffer:(fuse_sh ? b_o : b_dummy) offset:0 atIndex:7];
                            [enc setBuffer:(fuse_sg ? b_sg : b_dummy) offset:0 atIndex:8];
                            [enc setBytes:&mdp length:sizeof(mdp) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else {
                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; float rsc; uint32_t hsh, hsg; } mdp = {
                                top_k, H, ly.moe_inter, 0u, 0u, 0u, 0u, 6u,
                                routed_scaling_factor, fuse_sh, fuse_sg
                            };
                            [enc setComputePipelineState:p_moe_dn_bf];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:b_moe_ids offset:0 atIndex:1];
                            [enc setBuffer:b_moe_w offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3];
                            [enc setBuffer:b_down offset:0 atIndex:4];
                            [enc setBuffer:(fuse_sh ? b_o : b_dummy) offset:0 atIndex:5];
                            [enc setBuffer:(fuse_sg ? b_sg : b_dummy) offset:0 atIndex:6];
                            [enc setBytes:&mdp length:sizeof(mdp) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        }
                        conc_barrier(enc);
                        if (ly.has_shared_expert && !can_sh_fgu) {
                            enc_lin(enc, ly.shared_gate, b_norm, 0, b_gate, 0, 1u); cnt_disp();
                            if (uses_xhad(ly.shared_gate) || uses_xhad(ly.shared_up)) conc_barrier(enc);
                            enc_lin(enc, ly.shared_up,   b_norm, 0, b_up, 0, 1u); cnt_disp();
                            conc_barrier(enc);
                            struct { uint32_t n, kind; } sep = { ly.shared_gate.N, mlp_act };
                            [enc setComputePipelineState:p_act]; [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1]; [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBytes:&sep length:sizeof(sep) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(ly.shared_gate.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                            conc_barrier(enc);
                            enc_lin(enc, ly.shared_down, b_act, 0, b_o, 0, 1u); cnt_disp();
                            conc_barrier(enc);
                            if (ly.has_shared_expert_gate) {
                                enc_lin(enc, ly.shared_expert_gate, b_norm, 0, b_sg, 0, 1u); cnt_disp();
                                conc_barrier(enc);
                                struct { uint32_t M, H; } sgp = { 1u, H };
                                [enc setComputePipelineState:p_sg_add];
                                [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1];
                                [enc setBuffer:b_sg offset:0 atIndex:2]; [enc setBytes:&sgp length:sizeof(sgp) atIndex:3];
                                [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                            } else {
                                struct { uint32_t n, kind; } adp = { H, 0u };
                                [enc setComputePipelineState:p_add_f]; [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBytes:&adp length:sizeof(adp) atIndex:2];
                                [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                            }
                            conc_barrier(enc);
                        }
                        inv_i8(b_act); inv_i8(b_xhad); inv_i8(b_down);
                    } else if (M >= 2u && M <= 16u && num_experts <= 512u && top_k <= 32u &&
                               b_moe_ids_bat && b_moe_sdn && nax_eng.p_moe_rt_bat && nax_eng.p_moe_sort_plan && nax_eng.p_moe_unsort_comb &&
                               ((ly.moe_kind == 4u && nax_eng.p_moe_dedup_gu_aff) ||
                                (ly.moe_kind == 21u && nax_eng.p_moe_dedup_gu_jt && nax_eng.p_moe_tok_jt_rot_f32 && nax_eng.p_moe_bat_jt_rot) ||
                                (ly.moe_kind == 20u && nax_eng.p_moe_dedup_gu_jh)) &&
                               ((ly.moe_dn_kind == 4u && nax_eng.p_moe_dedup_dn_aff) ||
                                (ly.moe_dn_kind == 20u && nax_eng.p_moe_dedup_dn_jh))) {
                        /* Wave 7E/7F 0-ULP Exact Deduplicated Single-Wave M=2..16 MoE + Concurrent Shared Expert! */
                        used_grouped_moe = true;
                        const uint32_t tot_slots = M * top_k;
                        const uint32_t bm_dedup = 4u;
                        const uint32_t disp_tiles = tot_slots;
                        struct { uint32_t M, E, H, tk, rfmt, ntk, usig, hrb, heb; } brp = {
                            M, num_experts, H, top_k, rfmt, moe_norm_topk ? 1u : 0u, ly.moe_use_sigmoid ? 1u : 0u,
                            ly.moe_router.bias ? 1u : 0u, ly.expert_bias ? 1u : 0u
                        };
                        const bool allow_fast_rt = (getenv("BE_NO_FAST_RT") == nullptr || atoi(getenv("BE_NO_FAST_RT")) == 0);
                        const bool use_fast_rt = allow_fast_rt && (nax_eng.p_moe_topk_log != nil) && (num_experts <= H) && (num_experts <= eff_I) && !uses_xhad(ly.moe_router);
                        const bool conc_shared = allow_fast_rt && ly.has_shared_expert && !uses_xhad(ly.shared_gate) && !uses_xhad(ly.shared_up) &&
                                                 !uses_xhad(ly.shared_down) && (!ly.has_shared_expert_gate || !uses_xhad(ly.shared_expert_gate));
                        /* Wave 1: Router (64 TGs!) || Shared Gate/Up/ExpertGate */
                        if (use_fast_rt) {
                            enc_lin(enc, ly.moe_router, b_norm, 0, b_o, 0, M); cnt_disp();
                        } else {
                            [enc setComputePipelineState:nax_eng.p_moe_rt_bat];
                            [enc setBuffer:ly.moe_router.w offset:0 atIndex:0];
                            [enc setBuffer:(ly.moe_router.bias ? ly.moe_router.bias : b_dummy) offset:0 atIndex:1];
                            [enc setBuffer:(ly.expert_bias ? ly.expert_bias : b_dummy) offset:0 atIndex:2];
                            [enc setBuffer:b_norm offset:0 atIndex:3];
                            [enc setBuffer:b_moe_ids_bat offset:0 atIndex:4];
                            [enc setBuffer:b_moe_w_bat offset:0 atIndex:5];
                            [enc setBytes:&brp length:sizeof(brp) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        }
                        if (conc_shared) {
                            enc_lin(enc, ly.shared_gate, b_norm, 0, b_gate, 0, M); cnt_disp();
                            enc_lin(enc, ly.shared_up,   b_norm, 0, b_up,   0, M); cnt_disp();
                            if (ly.has_shared_expert_gate) { enc_lin(enc, ly.shared_expert_gate, b_norm, 0, b_sg, 0, M); cnt_disp(); }
                        }
                        conc_barrier(enc);

                        /* Wave 2: Top-K (if fast_rt) || Shared SwiGLU (in-place -> b_gate) */
                        if (use_fast_rt) {
                            [enc setComputePipelineState:nax_eng.p_moe_topk_log];
                            [enc setBuffer:b_o offset:0 atIndex:0];
                            [enc setBuffer:(ly.expert_bias ? ly.expert_bias : b_dummy) offset:0 atIndex:1];
                            [enc setBuffer:b_moe_ids_bat offset:0 atIndex:2];
                            [enc setBuffer:b_moe_w_bat offset:0 atIndex:3];
                            [enc setBytes:&brp length:sizeof(brp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; cnt_disp();
                        }
                        if (conc_shared) {
                            struct { uint32_t n, kind; } sep = { M * ly.shared_gate.N, mlp_act };
                            [enc setComputePipelineState:p_act];
                            [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1];
                            [enc setBuffer:b_gate offset:0 atIndex:2]; [enc setBytes:&sep length:sizeof(sep) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(M * ly.shared_gate.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        }
                        if (use_fast_rt || conc_shared) conc_barrier(enc);

                        /* Wave 3: Sort Plan || Shared Down (-> b_o) || Token-Level JANGT/JANGH Rotation */
                        struct { uint32_t tot_slots, E, bm; } spp = { tot_slots, num_experts, bm_dedup };
                        [enc setComputePipelineState:nax_eng.p_moe_sort_plan];
                        [enc setBuffer:b_moe_ids_bat offset:0 atIndex:0];
                        [enc setBuffer:b_moe_stoks offset:0 atIndex:1];
                        [enc setBuffer:b_moe_inv offset:0 atIndex:2];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:3];
                        [enc setBuffer:b_moe_ntiles offset:0 atIndex:4];
                        [enc setBytes:&spp length:sizeof(spp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        if (conc_shared) {
                            enc_lin(enc, ly.shared_down, b_gate, 0, b_o, 0, M, false); cnt_disp();
                        }
                        id<MTLBuffer> xrg_use = b_jt_rg, xru_use = b_jt_ru;
                        if (ly.moe_kind == 21u) {
                            if (ly.moe_jt_no_ocol) {
                                struct { uint32_t M, K, same_su; } trp = { M, H, ly.moe_jt_same_su ? 1u : 0u };
                                [enc setComputePipelineState:nax_eng.p_moe_tok_jt_rot_f32];
                                [enc setBuffer:b_norm offset:0 atIndex:0];
                                [enc setBuffer:ly.moe_g_su offset:0 atIndex:1]; [enc setBuffer:ly.moe_u_su offset:0 atIndex:2];
                                [enc setBuffer:b_jt_rg offset:0 atIndex:3]; [enc setBuffer:b_jt_ru offset:0 atIndex:4];
                                [enc setBytes:&trp length:sizeof(trp) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(H >> 7u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                                if (ly.moe_jt_same_su) xru_use = b_jt_rg;
                            } else {
                                struct { uint32_t ts, tk, K, O, ho; } br = { tot_slots, top_k, H, ly.moe_jt_ocol_n, (ly.moe_g_ocol != nil) ? 1u : 0u };
                                [enc setComputePipelineState:nax_eng.p_moe_bat_jt_rot];
                                [enc setBuffer:b_norm offset:0 atIndex:0]; [enc setBuffer:ly.moe_g_su offset:0 atIndex:1];
                                [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:2];
                                [enc setBuffer:b_moe_ids_bat offset:0 atIndex:3]; [enc setBuffer:b_jt_rg offset:0 atIndex:4];
                                [enc setBytes:&br length:sizeof(br) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(H >> 7u, tot_slots, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                                [enc setBuffer:ly.moe_u_su offset:0 atIndex:1];
                                [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:2];
                                [enc setBuffer:b_jt_ru offset:0 atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(H >> 7u, tot_slots, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                            }
                        } else if (ly.moe_kind == 20u) {
                            struct { uint32_t n, kind; } fp = { H, 0u };
                            [enc setComputePipelineState:p_fwht32];
                            [enc setBuffer:b_norm offset:0 atIndex:0]; [enc setBuffer:b_xhad offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(H >> 5u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                        }
                        conc_barrier(enc);

                        /* Wave 4: 0-ULP Deduplicated Gate+Up+Act */
                        if (ly.moe_kind == 4u) {
                            uint32_t gsh = ly.moe_gs ? ctz_gs(ly.moe_gs) : 6u;
                            struct { uint32_t tk, N, K, bits, gs, wpr, ak, gsh; } gp_d = {
                                top_k, ly.moe_inter, H, ly.moe_bits, ly.moe_gs, ly.moe_gu_wpr, mlp_act, gsh
                            };
                            [enc setComputePipelineState:nax_eng.p_moe_dedup_gu_aff];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_gb offset:0 atIndex:2];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:3]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:4]; [enc setBuffer:ly.moe_ub offset:0 atIndex:5];
                            [enc setBuffer:b_norm offset:0 atIndex:6];
                            [enc setBuffer:b_moe_stoks offset:0 atIndex:7]; [enc setBuffer:b_moe_tiles offset:0 atIndex:8];
                            [enc setBuffer:b_moe_ntiles offset:0 atIndex:9]; [enc setBuffer:b_act offset:0 atIndex:10];
                            [enc setBytes:&gp_d length:sizeof(gp_d) atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 3u) / 4u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else if (ly.moe_kind == 21u) {
                            struct {
                                uint32_t tk, N, K, W, O, b2, mul, ho, ak, trot;
                                float mu0, mu1, isd0, isd1;
                            } jgp = {
                                top_k, ly.moe_inter, H, ly.moe_gu_wpr, ly.moe_jt_ocol_n,
                                ly.moe_jt_p.b2, ly.moe_jt_p.mul, (!ly.moe_jt_no_ocol && ly.moe_g_ocol && ly.moe_gb) ? 1u : 0u,
                                mlp_act, ly.moe_jt_no_ocol ? 1u : 0u,
                                ly.moe_jt_p.mu0, ly.moe_jt_p.mu1, ly.moe_jt_p.inv_sd0, ly.moe_jt_p.inv_sd1
                            };
                            [enc setComputePipelineState:nax_eng.p_moe_dedup_gu_jt];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1];
                            [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:2];
                            [enc setBuffer:(ly.moe_gb ? ly.moe_gb : b_dummy) offset:0 atIndex:3];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:4]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:5];
                            [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:6];
                            [enc setBuffer:(ly.moe_ub ? ly.moe_ub : b_dummy) offset:0 atIndex:7];
                            [enc setBuffer:b_norm offset:0 atIndex:8];
                            [enc setBuffer:xrg_use offset:0 atIndex:9]; [enc setBuffer:xru_use offset:0 atIndex:10];
                            [enc setBuffer:b_moe_stoks offset:0 atIndex:11]; [enc setBuffer:b_moe_tiles offset:0 atIndex:12];
                            [enc setBuffer:b_moe_ntiles offset:0 atIndex:13]; [enc setBuffer:b_act offset:0 atIndex:14];
                            [enc setBytes:&jgp length:sizeof(jgp) atIndex:15];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 1u) / 2u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else {
                            struct { uint32_t tk, N, K, bits, wpr, ak; } jhp = {
                                top_k, ly.moe_inter, H, ly.moe_bits, ly.moe_gu_wpr, mlp_act
                            };
                            [enc setComputePipelineState:nax_eng.p_moe_dedup_gu_jh];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:2]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:3];
                            [enc setBuffer:b_xhad offset:0 atIndex:4];
                            [enc setBuffer:b_moe_stoks offset:0 atIndex:5]; [enc setBuffer:b_moe_tiles offset:0 atIndex:6];
                            [enc setBuffer:b_moe_ntiles offset:0 atIndex:7]; [enc setBuffer:b_act offset:0 atIndex:8];
                            [enc setBytes:&jhp length:sizeof(jhp) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 1u) / 2u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        }
                        conc_barrier(enc);

                        /* Wave 5: 0-ULP Deduplicated 4-Row/SG Zero-SRAM Down Projection */
                        if (ly.moe_dn_kind == 4u) {
                            uint32_t d_bits = ly.moe_dn_bits ? ly.moe_dn_bits : ly.moe_bits;
                            uint32_t d_gs   = ly.moe_dn_gs ? ly.moe_dn_gs : ly.moe_gs;
                            uint32_t dsh = d_gs ? ctz_gs(d_gs) : 6u;
                            struct { uint32_t tk, N, K, bits, gs, wpr, ak, gsh; } dp_d = {
                                top_k, H, ly.moe_inter, d_bits, d_gs, ly.moe_dn_wpr, 0u, dsh
                            };
                            [enc setComputePipelineState:nax_eng.p_moe_dedup_dn_aff];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_db offset:0 atIndex:2];
                            [enc setBuffer:b_act offset:0 atIndex:3]; [enc setBuffer:b_moe_tiles offset:0 atIndex:4];
                            [enc setBuffer:b_moe_ntiles offset:0 atIndex:5]; [enc setBuffer:b_moe_sdn offset:0 atIndex:6];
                            [enc setBytes:&dp_d length:sizeof(dp_d) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else {
                            struct { uint32_t n, kind; } fp = { ly.moe_inter, 0u };
                            [enc setComputePipelineState:p_fwht32];
                            [enc setBuffer:b_act offset:0 atIndex:0]; [enc setBuffer:b_xhad offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(ly.moe_inter >> 5u, tot_slots, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                            conc_barrier(enc);
                            struct { uint32_t N, K, bits, wpr, dfw; } djp = {
                                H, ly.moe_inter, ly.moe_dn_bits, ly.moe_dn_wpr, 0u
                            };
                            [enc setComputePipelineState:nax_eng.p_moe_dedup_dn_jh];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1];
                            [enc setBuffer:b_xhad offset:0 atIndex:2]; [enc setBuffer:b_moe_tiles offset:0 atIndex:3];
                            [enc setBuffer:b_moe_ntiles offset:0 atIndex:4]; [enc setBuffer:b_moe_sdn offset:0 atIndex:5];
                            [enc setBytes:&djp length:sizeof(djp) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        }
                        if (ly.has_shared_expert && !conc_shared) {
                            enc_lin(enc, ly.shared_gate, b_norm, 0, b_gate, 0, M); cnt_disp();
                            if (uses_xhad(ly.shared_gate) || uses_xhad(ly.shared_up)) conc_barrier(enc);
                            enc_lin(enc, ly.shared_up,   b_norm, 0, b_up, 0, M); cnt_disp();
                            if (ly.has_shared_expert_gate) { enc_lin(enc, ly.shared_expert_gate, b_norm, 0, b_sg, 0, M); cnt_disp(); }
                            conc_barrier(enc);
                            struct { uint32_t n, kind; } sep = { M * ly.shared_gate.N, mlp_act };
                            [enc setComputePipelineState:p_act]; [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1]; [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBytes:&sep length:sizeof(sep) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(M * ly.shared_gate.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                            conc_barrier(enc);
                            enc_lin(enc, ly.shared_down, b_act, 0, b_o, 0, M, false); cnt_disp();
                        }
                        conc_barrier(enc);

                        /* Wave 6: Deterministic Unsort + Weighted Combine + Shared Expert Epilogue */
                        struct { uint32_t M, H, tk; float rsc; uint32_t hs, hsg; } ucp = {
                            M, H, top_k, routed_scaling_factor, ly.has_shared_expert ? 1u : 0u, ly.has_shared_expert_gate ? 1u : 0u
                        };
                        [enc setComputePipelineState:nax_eng.p_moe_unsort_comb];
                        [enc setBuffer:b_moe_sdn offset:0 atIndex:0];
                        [enc setBuffer:b_moe_inv offset:0 atIndex:1];
                        [enc setBuffer:b_moe_w_bat offset:0 atIndex:2];
                        [enc setBuffer:b_o offset:0 atIndex:3];
                        [enc setBuffer:b_sg offset:0 atIndex:4];
                        [enc setBuffer:b_down offset:0 atIndex:5];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:6];
                        [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_act); inv_i8(b_xhad); inv_i8(b_down);
                    } else {
                    struct { uint32_t E, H, tk, rfmt, ntk, usig, hrb, heb; } mrp = {
                        num_experts, H, top_k, rfmt, moe_norm_topk ? 1u : 0u, ly.moe_use_sigmoid ? 1u : 0u,
                        ly.moe_router.bias ? 1u : 0u, ly.expert_bias ? 1u : 0u
                    };
                    for (uint32_t m = 0; m < M; ++m) {
                        NSUInteger xm_off = (NSUInteger)m * H * 4;
                        [enc setComputePipelineState:p_moe_rt];
                        [enc setBuffer:ly.moe_router.w offset:0 atIndex:0];
                        [enc setBuffer:(ly.moe_router.bias ? ly.moe_router.bias : b_dummy) offset:0 atIndex:1];
                        [enc setBuffer:(ly.expert_bias ? ly.expert_bias : b_dummy) offset:0 atIndex:2];
                        [enc setBuffer:b_norm offset:xm_off atIndex:3];
                        [enc setBuffer:b_moe_ids offset:0 atIndex:4];
                        [enc setBuffer:b_moe_w offset:0 atIndex:5];
                        [enc setBytes:&mrp length:sizeof(mrp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        conc_barrier(enc);

                        if (ly.moe_kind == 21) {
                            struct { uint32_t tk, K, O, ho; } rtp = { top_k, H, ly.moe_jt_ocol_n, (ly.moe_g_ocol != nil) ? 1u : 0u };
                            [enc setComputePipelineState:p_moe_jt_rot2];
                            [enc setBuffer:b_norm offset:xm_off atIndex:0];
                            [enc setBuffer:ly.moe_g_su offset:0 atIndex:1];
                            [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:2];
                            [enc setBuffer:ly.moe_u_su offset:0 atIndex:3];
                            [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:4];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:5];
                            [enc setBuffer:b_jt_rg offset:0 atIndex:6];
                            [enc setBuffer:b_jt_ru offset:0 atIndex:7];
                            [enc setBytes:&rtp length:sizeof(rtp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(H >> 7u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            conc_barrier(enc);

                            struct {
                                uint32_t tk, N, K, W, O, b2, mul, ho, ak;
                                float mu0, mu1, isd0, isd1;
                            } jgp = {
                                top_k, ly.moe_inter, H, ly.moe_gu_wpr, ly.moe_jt_ocol_n,
                                ly.moe_jt_p.b2, ly.moe_jt_p.mul, (ly.moe_g_ocol && ly.moe_gb) ? 1u : 0u, mlp_act,
                                ly.moe_jt_p.mu0, ly.moe_jt_p.mu1, ly.moe_jt_p.inv_sd0, ly.moe_jt_p.inv_sd1
                            };
                            [enc setComputePipelineState:p_moe_gu_jt];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1];
                            [enc setBuffer:(ly.moe_g_ocol ? ly.moe_g_ocol : b_dummy) offset:0 atIndex:2];
                            [enc setBuffer:(ly.moe_gb ? ly.moe_gb : b_dummy) offset:0 atIndex:3];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:4]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:5];
                            [enc setBuffer:(ly.moe_u_ocol ? ly.moe_u_ocol : b_dummy) offset:0 atIndex:6];
                            [enc setBuffer:(ly.moe_ub ? ly.moe_ub : b_dummy) offset:0 atIndex:7];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:8];
                            [enc setBuffer:b_norm offset:xm_off atIndex:9];
                            [enc setBuffer:b_jt_rg offset:0 atIndex:10];
                            [enc setBuffer:b_jt_ru offset:0 atIndex:11];
                            [enc setBuffer:b_act offset:0 atIndex:12];
                            [enc setBytes:&jgp length:sizeof(jgp) atIndex:13];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 3u) / 4u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else if (ly.moe_kind == 20 && nax_eng.p_moe_gu_jh != nil) {
                            struct { uint32_t n, kind; } fp = { H, 0u };
                            [enc setComputePipelineState:p_fwht32];
                            [enc setBuffer:b_norm offset:0 atIndex:0]; [enc setBuffer:b_xhad offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(H >> 5u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; cnt_disp();
                            conc_barrier(enc);
                            struct { uint32_t tk, N, K, bits, wpr, ak; } jhp = {
                                top_k, ly.moe_inter, H, ly.moe_bits, ly.moe_gu_wpr, mlp_act
                            };
                            [enc setComputePipelineState:nax_eng.p_moe_gu_jh];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:2]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:3];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:4]; [enc setBuffer:b_xhad offset:0 atIndex:5];
                            [enc setBuffer:b_act offset:0 atIndex:6]; [enc setBytes:&jhp length:sizeof(jhp) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 3u) / 4u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; cnt_disp();
                        } else if (ly.moe_kind == 4) {
                            uint32_t gsh = ly.moe_gs ? ctz_gs(ly.moe_gs) : 6u;
                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; } mgp = {
                                top_k, ly.moe_inter, H, ly.moe_bits, ly.moe_gs, ly.moe_gu_wpr, mlp_act, gsh
                            };
                            [enc setComputePipelineState:p_moe_gu_aff];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_gs_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_gb offset:0 atIndex:2];
                            [enc setBuffer:ly.moe_uq offset:0 atIndex:3]; [enc setBuffer:ly.moe_us_b offset:0 atIndex:4]; [enc setBuffer:ly.moe_ub offset:0 atIndex:5];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:6]; [enc setBuffer:b_norm offset:xm_off atIndex:7];
                            [enc setBuffer:b_act offset:0 atIndex:8]; [enc setBytes:&mgp length:sizeof(mgp) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 3u) / 4u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else {
                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; } mgp = { top_k, ly.moe_inter, H, 0u, 0u, 0u, mlp_act, 6u };
                            [enc setComputePipelineState:p_moe_gu_bf];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_uq offset:0 atIndex:1];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:2]; [enc setBuffer:b_norm offset:xm_off atIndex:3];
                            [enc setBuffer:b_act offset:0 atIndex:4]; [enc setBytes:&mgp length:sizeof(mgp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 7u) / 8u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        conc_barrier(enc);

                        if (ly.moe_dn_kind == 20) {
                            const bool inline_fwht = (ly.moe_inter <= 512u && (ly.moe_inter & 31u) == 0u);
                            id<MTLBuffer> jh_act = b_act;
                            if (!inline_fwht) {
                                struct { uint32_t n, kind; } fp = { ly.moe_inter, 0u };
                                [enc setComputePipelineState:p_fwht32];
                                [enc setBuffer:b_act offset:0 atIndex:0]; [enc setBuffer:b_xhad offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake(ly.moe_inter >> 5u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                conc_barrier(enc);
                                jh_act = b_xhad;
                            }
                            struct { uint32_t M, N, K, bits, wpr, dfw; float rsc; uint32_t hsh, hsg; } mdp = {
                                top_k, H, ly.moe_inter, ly.moe_dn_bits, ly.moe_dn_wpr, inline_fwht ? 1u : 0u, 1.0f, 0u, 0u
                            };
                            [enc setComputePipelineState:p_moe_dn_jh];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:2]; [enc setBuffer:b_moe_w offset:0 atIndex:3];
                            [enc setBuffer:jh_act offset:0 atIndex:4]; [enc setBuffer:b_down offset:xm_off atIndex:5];
                            [enc setBuffer:b_dummy offset:0 atIndex:6]; [enc setBuffer:b_dummy offset:0 atIndex:7];
                            [enc setBytes:&mdp length:sizeof(mdp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else if (ly.moe_dn_kind == 4) {
                            uint32_t d_bits = ly.moe_dn_bits ? ly.moe_dn_bits : ly.moe_bits;
                            uint32_t d_gs   = ly.moe_dn_gs ? ly.moe_dn_gs : ly.moe_gs;
                            uint32_t dsh = d_gs ? ctz_gs(d_gs) : 6u;
                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; float rsc; uint32_t hsh, hsg; } mdp = {
                                top_k, H, ly.moe_inter, d_bits, d_gs, ly.moe_dn_wpr, 0u, dsh, 1.0f, 0u, 0u
                            };
                            [enc setComputePipelineState:p_moe_dn_aff];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_db offset:0 atIndex:2];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:3]; [enc setBuffer:b_moe_w offset:0 atIndex:4];
                            [enc setBuffer:b_act offset:0 atIndex:5]; [enc setBuffer:b_down offset:xm_off atIndex:6];
                            [enc setBuffer:b_dummy offset:0 atIndex:7]; [enc setBuffer:b_dummy offset:0 atIndex:8];
                            [enc setBytes:&mdp length:sizeof(mdp) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else {
                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; float rsc; uint32_t hsh, hsg; } mdp = {
                                top_k, H, ly.moe_inter, 0u, 0u, 0u, 0u, 6u, 1.0f, 0u, 0u
                            };
                            [enc setComputePipelineState:p_moe_dn_bf];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:b_moe_ids offset:0 atIndex:1];
                            [enc setBuffer:b_moe_w offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3];
                            [enc setBuffer:b_down offset:xm_off atIndex:4];
                            [enc setBuffer:b_dummy offset:0 atIndex:5]; [enc setBuffer:b_dummy offset:0 atIndex:6];
                            [enc setBytes:&mdp length:sizeof(mdp) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        conc_barrier(enc);
                    }
                    if (routed_scaling_factor != 1.0f) {
                        struct { uint32_t n; float sc, cap; } rscp = { M * H, routed_scaling_factor, 0.0f };
                        [enc setComputePipelineState:p_lpost]; [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBytes:&rscp length:sizeof(rscp) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        conc_barrier(enc);
                    }
                    if (ly.has_shared_expert) {
                        enc_lin(enc, ly.shared_gate, b_norm, 0, b_gate, 0, M);
                        if (uses_xhad(ly.shared_gate) || uses_xhad(ly.shared_up)) conc_barrier(enc);
                        enc_lin(enc, ly.shared_up,   b_norm, 0, b_up, 0, M);
                        conc_barrier(enc);
                        struct { uint32_t n, kind; } sep = { M * ly.shared_gate.N, mlp_act };
                        [enc setComputePipelineState:p_act]; [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1]; [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBytes:&sep length:sizeof(sep) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(M * ly.shared_gate.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        conc_barrier(enc);
                        inv_i8(b_act);
                        enc_lin(enc, ly.shared_down, b_act, 0, b_o, 0, M, false);
                        conc_barrier(enc);
                        if (ly.has_shared_expert_gate) {
                            enc_lin(enc, ly.shared_expert_gate, b_norm, 0, b_sg, 0, M);
                            conc_barrier(enc);
                            struct { uint32_t M, H; } sgp = { M, H };
                            [enc setComputePipelineState:p_sg_add];
                            [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1];
                            [enc setBuffer:b_sg offset:0 atIndex:2]; [enc setBytes:&sgp length:sizeof(sgp) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            struct { uint32_t n, kind; } adp = { M * H, 0u };
                            [enc setComputePipelineState:p_add_f]; [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBytes:&adp length:sizeof(adp) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        conc_barrier(enc);
                    }
                    inv_i8(b_act); inv_i8(b_xhad); inv_i8(b_down);
                    } /* end !can_grouped_nax */
                } else {
                    const bool can_fuse = (M == 1u) && !ly.gate.bias && !ly.up.bias && !ly.gate.signs && !ly.up.signs &&
                                          (ly.gate.kind == ly.up.kind) &&
                                          (ly.gate.N == ly.up.N) && (ly.gate.K == ly.up.K) &&
                                          (ly.gate.bits == ly.up.bits) && (ly.gate.gs == ly.up.gs);
                    if (can_fuse && ly.gate.kind == 4) {
                        uint32_t gsh = ly.gate.gs ? ctz_gs(ly.gate.gs) : 6u;
                        struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, ly.gate.bits, ly.gate.gs, ly.gate.wpr, mlp_act, gsh };
                        [enc setComputePipelineState:p_fgu_aff];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1]; [enc setBuffer:ly.gate.b offset:0 atIndex:2];
                        [enc setBuffer:ly.up.w offset:0 atIndex:3];   [enc setBuffer:ly.up.s offset:0 atIndex:4];   [enc setBuffer:ly.up.b offset:0 atIndex:5];
                        [enc setBuffer:b_norm offset:0 atIndex:6]; [enc setBuffer:b_act offset:0 atIndex:7]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        inv_i8(b_act);
                    } else if (can_fuse && ly.gate.kind == 2 && (ly.gate.K & 3u) == 0u) {
                        struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, 0u, 0u, 0u, mlp_act, 6u };
                        [enc setComputePipelineState:p_fgu_bf];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.up.w offset:0 atIndex:1];
                        [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        inv_i8(b_act);
                    } else if (can_fuse && ly.gate.kind == 11 && (ly.gate.K & 3u) == 0u) {
                        struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, ly.gate.bits, ly.gate.gs, 0u, mlp_act, 6u };
                        [enc setComputePipelineState:p_fgu_fp8];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1];
                        [enc setBuffer:ly.up.w offset:0 atIndex:2];   [enc setBuffer:ly.up.s offset:0 atIndex:3];
                        [enc setBuffer:b_norm offset:0 atIndex:4]; [enc setBuffer:b_act offset:0 atIndex:5]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        inv_i8(b_act);
                    } else if (can_fuse && ly.gate.kind == 17 && (ly.gate.K & 7u) == 0u) {
                        struct { uint32_t M, N, K, nv, ak; float gm0, gm1; } fgp = { M, ly.gate.N, ly.gate.K, ly.gate.bits, mlp_act, ly.gate.global_mult, ly.up.global_mult };
                        [enc setComputePipelineState:p_fgu_fp4];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1];
                        [enc setBuffer:ly.up.w offset:0 atIndex:2];   [enc setBuffer:ly.up.s offset:0 atIndex:3];
                        [enc setBuffer:b_norm offset:0 atIndex:4]; [enc setBuffer:b_act offset:0 atIndex:5]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        inv_i8(b_act);
                    } else if (can_fuse && ly.gate.kind == 18 && (ly.gate.K & 7u) == 0u) {
                        uint32_t gsh = ly.gate.gs ? ctz_gs(ly.gate.gs) : 6u;
                        struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, 4u, ly.gate.gs, ly.gate.wpr, mlp_act, gsh };
                        [enc setComputePipelineState:p_fgu_nf4];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1]; [enc setBuffer:ly.gate.b offset:0 atIndex:2];
                        [enc setBuffer:ly.up.w offset:0 atIndex:3];   [enc setBuffer:ly.up.s offset:0 atIndex:4];   [enc setBuffer:ly.up.b offset:0 atIndex:5];
                        [enc setBuffer:b_norm offset:0 atIndex:6]; [enc setBuffer:b_act offset:0 atIndex:7]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        inv_i8(b_act);
                    } else if (can_fuse && (ly.gate.kind == 8 || ly.gate.kind == 10 || ly.gate.kind == 12)) {
                        struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, 0u, 0u, 0u, mlp_act, 6u };
                        [enc setComputePipelineState:(ly.gate.kind == 8 ? p_fgu_q4k : (ly.gate.kind == 10 ? p_fgu_q6k : p_fgu_iq4))];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.up.w offset:0 atIndex:1];
                        [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        inv_i8(b_act);
                    } else {
                        const bool can_fullk_fgu =
                            can_fullk_aff(ly.gate, M, true) && can_fullk_aff(ly.up, M, true) &&
                            lin_i8_mode(ly.down, M, false) == 2u &&
                            nax_eng.p_nax_i8_fullk_fgu_coop != nil && nax_eng.p_quant_bf16_qi8_g64 != nil &&
                            b_wu_row_sc != nil &&
                            !ly.gate.bias && !ly.up.bias && ly.gate.N == ly.up.N && ly.gate.K == ly.up.K &&
                            ly.gate.N <= max_k_nax;
                        const bool can_fgu_nax =
                            !can_fullk_fgu &&
                            (M >= 64u) && nax_eng.has_m5_nax && nax_eng.p_quant_bf16_qi8_g64 &&
                            ly.gate.kind == 4u && ly.up.kind == 4u &&
                            ly.gate.bits == ly.up.bits && ly.gate.bits <= 8u &&
                            nax_eng.p_nax_aff_fgu_128x32[ly.gate.bits] != nil &&
                            ly.gate.gs == 64u && ly.up.gs == 64u &&
                            ly.gate.b_eff != nil && ly.up.b_eff != nil &&
                            !ly.gate.bias && !ly.up.bias && !ly.gate.signs && !ly.up.signs &&
                            ly.gate.N == ly.up.N && ly.gate.K == ly.up.K &&
                            (ly.gate.N & 63u) == 0u && (ly.gate.K & 63u) == 0u &&
                            ly.gate.K <= max_k_nax && ly.gate.N <= max_k_nax && lin_i8_mode(ly.down, M, false) == 2u;
                        if (can_fullk_fgu) {
                            /* Wave 7B-2 SLC-Tiled (n_tile=1024) Full-K INT8 Fused Gate+Up -> Exact g64 INT8 Quant for SwiGLU down_proj! */
                            if (!ac.hit_i8(b_norm, 0, M, ly.gate.K, 4u)) {
                                struct { uint32_t M, K, is_bf; } qp = { M, ly.gate.K, 0u };
                                [enc setComputePipelineState:nax_eng.p_nax_quant_x_row_i8];
                                [enc setBuffer:b_norm offset:0 atIndex:0];
                                [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                                [enc setBuffer:b_x_row_sc offset:0 atIndex:2];
                                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                ac.set_i8(b_norm, 0, M, ly.gate.K, 4u, b_nax_xi8, b_x_row_sc);
                            }
                            id<MTLBuffer> xi8_in = ac.i8_data ? ac.i8_data : b_nax_xi8;
                            id<MTLBuffer> xsc_in = ac.i8_scales ? ac.i8_scales : b_x_row_sc;
                            const uint32_t gsh_g = ctz_gs(ly.gate.gs), gsh_u = ctz_gs(ly.up.gs);
                            const uint32_t n_tile = 1024u;
                            const NSUInteger wu_off = (NSUInteger)n_tile * (NSUInteger)ly.gate.K;
                            for (uint32_t n0 = 0u; n0 < ly.gate.N; n0 += n_tile) {
                                uint32_t nc = std::min(n_tile, ly.gate.N - n0);
                                struct { uint32_t n0, nc, N, K, bits, wpr, gsh; } dpg = { n0, nc, ly.gate.N, ly.gate.K, ly.gate.bits, ly.gate.wpr, gsh_g };
                                [enc setComputePipelineState:nax_eng.p_nax_deq_aff_row_i8];
                                [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1]; [enc setBuffer:ly.gate.b offset:0 atIndex:2];
                                [enc setBuffer:b_nax_w offset:0 atIndex:3]; [enc setBuffer:b_w_row_sc offset:0 atIndex:4];
                                [enc setBytes:&dpg length:sizeof(dpg) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake((nc + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                struct { uint32_t n0, nc, N, K, bits, wpr, gsh; } dpu = { n0, nc, ly.up.N, ly.up.K, ly.up.bits, ly.up.wpr, gsh_u };
                                [enc setComputePipelineState:nax_eng.p_nax_deq_aff_row_i8];
                                [enc setBuffer:ly.up.w offset:0 atIndex:0]; [enc setBuffer:ly.up.s offset:0 atIndex:1]; [enc setBuffer:ly.up.b offset:0 atIndex:2];
                                [enc setBuffer:b_nax_w offset:wu_off atIndex:3]; [enc setBuffer:b_wu_row_sc offset:0 atIndex:4];
                                [enc setBytes:&dpu length:sizeof(dpu) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake((nc + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                struct { uint32_t M, nc, N, n0, K, hb, ak; } cp = { M, nc, ly.gate.N, n0, ly.gate.K, 0u, mlp_act };
                                [enc setComputePipelineState:nax_eng.p_nax_i8_fullk_fgu_coop];
                                [enc setBuffer:xi8_in offset:0 atIndex:0]; [enc setBuffer:xsc_in offset:0 atIndex:1];
                                [enc setBuffer:b_nax_w offset:0 atIndex:2]; [enc setBuffer:b_w_row_sc offset:0 atIndex:3];
                                [enc setBuffer:b_nax_w offset:wu_off atIndex:4]; [enc setBuffer:b_wu_row_sc offset:0 atIndex:5];
                                [enc setBuffer:b_act offset:0 atIndex:6]; [enc setBytes:&cp length:sizeof(cp) atIndex:7];
                                [enc dispatchThreadgroups:MTLSizeMake((nc + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                            const bool use_bf16_down = false;
                            if (use_bf16_down) {
                                /* Zero-Quantize Lossless Full-K BF16 NAX down_proj directly on BF16 b_act (SLC n_tile=512)! */
                                uint32_t dgsh = ly.down.gs ? ctz_gs(ly.down.gs) : 6u;
                                const uint32_t dn_tile = 512u;
                                for (uint32_t n0 = 0u; n0 < ly.down.N; n0 += dn_tile) {
                                    uint32_t nc = std::min(dn_tile, ly.down.N - n0);
                                    uint32_t tot16 = nc * ((ly.down.K + 15u) >> 4u);
                                    struct { uint32_t kind, n0, nc, N, K, bits, gs, wpr, gsh; float gm; } ddp = {
                                        4u, n0, nc, ly.down.N, ly.down.K, ly.down.bits, ly.down.gs, ly.down.wpr, dgsh, 1.0f
                                    };
                                    [enc setComputePipelineState:p_nax_deq_bf];
                                    [enc setBuffer:ly.down.w offset:0 atIndex:0];
                                    [enc setBuffer:ly.down.s offset:0 atIndex:1];
                                    [enc setBuffer:ly.down.b offset:0 atIndex:2];
                                    [enc setBuffer:b_nax_w offset:0 atIndex:3];
                                    [enc setBytes:&ddp length:sizeof(ddp) atIndex:4];
                                    [enc dispatchThreads:MTLSizeMake(tot16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                                    struct { uint32_t M, nc, N, n0, K; } dcp = { M, nc, ly.down.N, n0, ly.down.K };
                                    [enc setComputePipelineState:p_nax_coop];
                                    [enc setBuffer:b_act offset:0 atIndex:0]; [enc setBuffer:b_nax_w offset:0 atIndex:1];
                                    [enc setBuffer:b_down offset:0 atIndex:2]; [enc setBytes:&dcp length:sizeof(dcp) atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake((nc + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                }
                                inv_i8(b_act); inv_i8(b_down);
                                used_fgu_nax = true;
                                did_down_already = true;
                            } else {
                                struct { uint32_t M, K; } sqp = { M, ly.down.K };
                                [enc setComputePipelineState:nax_eng.p_quant_bf16_qi8_g64];
                                [enc setBuffer:b_act offset:0 atIndex:0];
                                [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                                [enc setBuffer:b_nax_xsb offset:0 atIndex:2];
                                [enc setBytes:&sqp length:sizeof(sqp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(((ly.down.K / 64u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                inv_i8(b_act); inv_i8(b_nax_xi8);
                                ac.set_i8(b_act, 0, M, ly.down.K, 2u, b_nax_xi8, b_nax_xsb);
                                used_fgu_nax = true;
                            }
                        } else if (can_fgu_nax) {
                            if (!ac.hit_i8(b_norm, 0, M, ly.gate.K, 2u)) {
                                struct { uint32_t M, K, fw; } qp = { M, ly.gate.K, 0u };
                                [enc setComputePipelineState:nax_eng.p_quant_rows_qi8_g64];
                                [enc setBuffer:b_norm offset:0 atIndex:0];
                                [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                                [enc setBuffer:b_nax_xsb offset:0 atIndex:2];
                                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(((ly.gate.K / 64u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                ac.set_i8(b_norm, 0, M, ly.gate.K, 2u, b_nax_xi8, b_nax_xsb);
                            }
                            id<MTLBuffer> xi8_in = ac.i8_data ? ac.i8_data : b_nax_xi8;
                            id<MTLBuffer> xsb_in = ac.i8_scales ? ac.i8_scales : b_nax_xsb;
                            struct { uint32_t M, N, K, wpr, ak, one_fop; } fgp = { M, ly.gate.N, ly.gate.K, ly.gate.wpr, mlp_act, 1u };
                            [enc setComputePipelineState:nax_eng.p_nax_aff_fgu_128x32[ly.gate.bits]];
                            [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1]; [enc setBuffer:ly.gate.b_eff offset:0 atIndex:2];
                            [enc setBuffer:ly.up.w offset:0 atIndex:3];   [enc setBuffer:ly.up.s offset:0 atIndex:4];   [enc setBuffer:ly.up.b_eff offset:0 atIndex:5];
                            [enc setBuffer:xi8_in offset:0 atIndex:6];   [enc setBuffer:xsb_in offset:0 atIndex:7];
                            [enc setBuffer:b_act offset:0 atIndex:8];
                            [enc setBytes:&fgp length:sizeof(fgp) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 31u) / 32u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            const bool use_bf16_down = false;
                            if (use_bf16_down) {
                                /* Zero-Quantize Lossless Full-K BF16 NAX down_proj directly on BF16 b_act (SLC n_tile=512)! */
                                uint32_t dgsh = ly.down.gs ? ctz_gs(ly.down.gs) : 6u;
                                const uint32_t dn_tile = 512u;
                                for (uint32_t n0 = 0u; n0 < ly.down.N; n0 += dn_tile) {
                                    uint32_t nc = std::min(dn_tile, ly.down.N - n0);
                                    uint32_t tot16 = nc * ((ly.down.K + 15u) >> 4u);
                                    struct { uint32_t kind, n0, nc, N, K, bits, gs, wpr, gsh; float gm; } ddp = {
                                        4u, n0, nc, ly.down.N, ly.down.K, ly.down.bits, ly.down.gs, ly.down.wpr, dgsh, 1.0f
                                    };
                                    [enc setComputePipelineState:p_nax_deq_bf];
                                    [enc setBuffer:ly.down.w offset:0 atIndex:0];
                                    [enc setBuffer:ly.down.s offset:0 atIndex:1];
                                    [enc setBuffer:ly.down.b offset:0 atIndex:2];
                                    [enc setBuffer:b_nax_w offset:0 atIndex:3];
                                    [enc setBytes:&ddp length:sizeof(ddp) atIndex:4];
                                    [enc dispatchThreads:MTLSizeMake(tot16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                                    struct { uint32_t M, nc, N, n0, K; } dcp = { M, nc, ly.down.N, n0, ly.down.K };
                                    [enc setComputePipelineState:p_nax_coop];
                                    [enc setBuffer:b_act offset:0 atIndex:0]; [enc setBuffer:b_nax_w offset:0 atIndex:1];
                                    [enc setBuffer:b_down offset:0 atIndex:2]; [enc setBytes:&dcp length:sizeof(dcp) atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake((nc + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                }
                                inv_i8(b_act); inv_i8(b_down);
                                used_fgu_nax = true;
                                did_down_already = true;
                            } else {
                                struct { uint32_t M, K; } sqp = { M, ly.down.K };
                                [enc setComputePipelineState:nax_eng.p_quant_bf16_qi8_g64];
                                [enc setBuffer:b_act offset:0 atIndex:0];
                                [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                                [enc setBuffer:b_nax_xsb offset:0 atIndex:2];
                                [enc setBytes:&sqp length:sizeof(sqp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(((ly.down.K / 64u) + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                inv_i8(b_act); inv_i8(b_nax_xi8);
                                ac.set_i8(b_act, 0, M, ly.down.K, 2u, b_nax_xi8, b_nax_xsb);
                                used_fgu_nax = true;
                            }
                        } else {
                            enc_lin(enc, ly.gate, b_norm, 0, b_gate, 0, M);
                            if (uses_xhad(ly.gate) || uses_xhad(ly.up)) conc_barrier(enc);
                            enc_lin(enc, ly.up,   b_norm, 0, b_up, 0, M);
                            conc_barrier(enc);
                            uint32_t dn_mode = lin_i8_mode(ly.down, M, false);
                            if (dn_mode != 0u && nax_eng.p_mega_act_qi8 &&
                                ((ly.down.K & (dn_mode == 2u ? 63u : 31u)) == 0u)) {
                                struct { uint32_t M, K, ak, fw, wf32, ug64; } ap = {
                                    M, ly.gate.N, mlp_act, (dn_mode == 3u) ? 1u : 0u, 0u, (dn_mode == 2u) ? 1u : 0u
                                };
                                uint32_t nb = (dn_mode == 2u) ? ((ly.gate.N + 63u) >> 6u) : ((ly.gate.N + 31u) >> 5u);
                                [enc setComputePipelineState:nax_eng.p_mega_act_qi8];
                                [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1];
                                [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBuffer:b_nax_xi8 offset:0 atIndex:3];
                                [enc setBuffer:b_nax_xsb offset:0 atIndex:4]; [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake((nb + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                inv_i8(b_act);
                                ac.set_i8(b_act, 0, M, ly.down.K, dn_mode, b_nax_xi8, b_nax_xsb);
                            } else {
                                struct { uint32_t n, kind; } ep_i = { M * ly.gate.N, mlp_act };
                                [enc setComputePipelineState:p_act]; [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1]; [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBytes:&ep_i length:sizeof(ep_i) atIndex:3];
                                [enc dispatchThreads:MTLSizeMake(M * ly.gate.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                inv_i8(b_act);
                            }
                        }
                    }
                    conc_barrier(enc);
                    if (!did_down_already) enc_lin(enc, ly.down, b_act, 0, b_down, 0, M, false);
                    conc_barrier(enc);
                }

                if (ly.hc_mlp.active) {
                    pending_hc_y = b_down;
                } else {
                    if (ly.post_ff) {
                        set_pc(PC_NORM_HC);
                        [enc setComputePipelineState:p_rms]; [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBuffer:ly.post_ff offset:0 atIndex:1]; [enc setBuffer:b_down offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_down);
                    }
                    pending_res_down = true;
                    if (capture_df2 && df2.loaded && hc_count == 0u && df2.tap_slot_by_layer.count(li) != 0u) {
                        struct { uint32_t n; float sc, cap; } sap = { M * H, residual_mult, 0.0f };
                        [enc setComputePipelineState:p_add_s]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_down offset:0 atIndex:1]; [enc setBytes:&sap length:sizeof(sap) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc); inv_i8(b_x); pending_res_down = false;
                        uint32_t tslot = df2.tap_slot_by_layer[li];
                        struct { uint32_t M, H, ti, nt; } tp = { M, H, tslot, (uint32_t)df2.target_layer_ids.size() };
                        [enc setComputePipelineState:df2.p_cap_tap];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:df2.b_taps offset:0 atIndex:1];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                    }
                }
                if (ly.is_moe) {
                    if (!used_grouped_moe) cnt_disp((uint64_t)M * (ly.moe_kind == 21 ? 5 : 3) + (ly.has_shared_expert ? 6 : 0));
                    else if (can_grouped_nax && ly.has_shared_expert) cnt_disp(5);
                } else cnt_disp(used_fgu_nax ? 3 : ((M == 1u) ? 2 : 4));
                if (!profile_ms && M >= 17u && ((li & 3u) == 3u) && (li + 1u < cur_L)) {
                    [enc endEncoding];
                    [cb commit];
                    prof_cbs.push_back({(int)cur_pc, cb});
                    cb = [queue commandBufferWithUnretainedReferences];
                    enc = [cb computeCommandEncoder];
                }
        }; /* end enc_one_layer */

        auto step_multi = [&](const int32_t* toks, uint32_t M, uint32_t start_pos, bool all_logits, int32_t* out_argm, bool eval_logits = true,
                              id<MTLCommandBuffer>* out_async_cb = nullptr,
                              id<MTLBuffer> id_in_buf = nil, NSUInteger id_in_off = 0,
                              id<MTLBuffer> id_out_buf = nil, NSUInteger id_out_off = 0,
                              bool gpu_ple_hash = false, bool capture_df2 = false, bool save_replay = false,
                              bool capture_mtp = false) -> int32_t {
            auto t_step0 = std::chrono::steady_clock::now();
            if (!gpu_ple_hash) {
                auto t_ple0 = std::chrono::steady_clock::now();
                for (auto& ly : layers) if (ly.ple.active) gather_ple_rows(ly.ple, toks, M);
                if (cur_prof) cur_prof->ple_ssd_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ple0).count();
            }
            if (!id_in_buf) memcpy([b_ids contents], toks, M * 4);
            id<MTLBuffer> use_id_in = id_in_buf ? id_in_buf : b_ids;
            NSUInteger use_id_in_off = id_in_buf ? id_in_off : 0;
            g_use_conc = allow_conc && (M <= 16u);
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = g_use_conc
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
            ProfComp cur_pc = PC_EMBED;
            std::vector<std::pair<int, id<MTLCommandBuffer>>> prof_cbs;
            auto set_pc = [&](ProfComp pc) {
                if (__builtin_expect(profile_ms, 0) && pc != cur_pc) {
                    [enc endEncoding];
                    [cb commit];
                    prof_cbs.push_back({(int)cur_pc, cb});
                    cb = [queue commandBufferWithUnretainedReferences];
                    enc = g_use_conc
                        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                        : [cb computeCommandEncoder];
                    cur_pc = pc;
                }
            };
            auto cnt_disp = [&](uint64_t n = 1) { if (cur_prof) cur_prof->dispatches += n; };
            ac.reset();
            id<MTLBuffer> pending_hc_y = nil;
            bool pending_res_down = false;
            set_pc(PC_EMBED);
            if (emb.kind == 4) {
                struct { uint32_t M, H, bits, gs, wpr; float scale; } ep = { M, H, emb.bits, emb.gs, emb.wpr, emb_scale };
                [enc setComputePipelineState:p_emb_a];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:emb.s offset:0 atIndex:1]; [enc setBuffer:emb.b offset:0 atIndex:2];
                [enc setBuffer:use_id_in offset:use_id_in_off atIndex:3]; [enc setBuffer:b_x offset:0 atIndex:4]; [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
            } else if (emb.kind == 17) {
                struct { uint32_t M, H, nv; float gm, scale; } ep = { M, H, emb.bits, emb.global_mult, emb_scale };
                [enc setComputePipelineState:p_emb_fp4];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:emb.s offset:0 atIndex:1];
                [enc setBuffer:use_id_in offset:use_id_in_off atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3]; [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
            } else {
                uint32_t dt = (emb.kind == 1) ? 0 : ((emb.kind == 2) ? 1 : 2);
                struct { uint32_t M, H, dtype; float scale; } ep = { M, H, dt, emb_scale };
                [enc setComputePipelineState:p_emb_d];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:use_id_in offset:use_id_in_off atIndex:1]; [enc setBuffer:b_x offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
            }
            if (emb.signs && emb.had_block >= 64u && (H % emb.had_block) == 0u) {
                conc_barrier(enc);
                struct { uint32_t M, K, blk, inv; } php = { M, H, emb.had_block, 1u };
                [enc setComputePipelineState:p_phad];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:emb.signs offset:0 atIndex:1];
                [enc setBuffer:b_x offset:0 atIndex:2]; [enc setBytes:&php length:sizeof(php) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(H / emb.had_block, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
            }
            conc_barrier(enc);
            if (hc_count > 0u) {
                set_pc(PC_NORM_HC);
                struct { uint32_t M, H, hc; float eps; uint32_t uo; } hcp = { M, H, hc_count, eps, unit_off };
                [enc setComputePipelineState:p_hc_tile];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_hc offset:0 atIndex:1];
                [enc setBytes:&hcp length:sizeof(hcp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * hc_count * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                conc_barrier(enc);
                inv_i8(b_hc);
            }
            for (uint32_t loop_idx = 0; loop_idx < num_loops; ++loop_idx) {
                const NSUInteger kv_d_off = (NSUInteger)loop_idx * (size_t)max_seq * KVH * HD;
                const NSUInteger kv_s_off = (NSUInteger)loop_idx * (size_t)max_seq * KVH * gph * 4;
                for (uint32_t li = 0; li < L; ++li) {
                    enc_one_layer(enc, cb, layers[li], li, L, M, start_pos, kv_d_off, kv_s_off,
                                  pending_hc_y, pending_res_down, gpu_ple_hash, capture_df2, save_replay,
                                  set_pc, cnt_disp, prof_cbs, cur_pc);
                }
                if (num_loops > 1u && !skip_loop_final_norm) {
                    set_pc(PC_NORM_HC);
                    if (pending_res_down) {
                        struct { uint32_t n; float sc, cap; } sap = { M * H, residual_mult, 0.0f };
                        [enc setComputePipelineState:p_add_s]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_down offset:0 atIndex:1]; [enc setBytes:&sap length:sizeof(sap) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_x); pending_res_down = false;
                    }
                    struct { uint32_t M, H; float eps; uint32_t uo, hw; } lrp = { M, H, eps, unit_off, 1u };
                    [enc setComputePipelineState:p_rms];
                    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:final_norm offset:0 atIndex:1]; [enc setBuffer:b_x offset:0 atIndex:2];
                    [enc setBytes:&lrp length:sizeof(lrp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                    conc_barrier(enc);
                    inv_i8(b_x);
                }
            } /* end loop_idx */

            if (capture_mtp && mtp.loaded && (!eval_logits || !hc_final.active)) {
                set_pc(PC_NORM_HC);
                if (mtp.is_mhc && hc_count > 0u) {
                    if (pending_hc_y != nil) {
                        enc_hc_inject(enc, M, pending_hc_y); cnt_disp();
                        conc_barrier(enc);
                        pending_hc_y = nil;
                    }
                    uint32_t n_floats = M * hc_count * H;
                    [enc setComputePipelineState:mtp.p_copy_f32];
                    [enc setBuffer:b_hc offset:0 atIndex:0]; [enc setBuffer:mtp.b_h_cap offset:0 atIndex:1];
                    [enc setBytes:&n_floats length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((n_floats + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                    conc_barrier(enc);
                } else {
                    if (pending_res_down) {
                        struct { uint32_t n; float sc, cap; } sap = { M * H, residual_mult, 0.0f };
                        [enc setComputePipelineState:p_add_s]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_down offset:0 atIndex:1]; [enc setBytes:&sap length:sizeof(sap) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc); inv_i8(b_x); pending_res_down = false;
                    }
                    uint32_t n_floats = M * H;
                    [enc setComputePipelineState:mtp.p_copy_f32];
                    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:mtp.b_h_cap offset:0 atIndex:1];
                    [enc setBytes:&n_floats length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((n_floats + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                    conc_barrier(enc);
                }
            }

            if (eval_logits) {
                /* Final Readout (mHC collapse OR RMSNorm) + LM Head on 1 or M rows */
                uint32_t m_eval = (all_logits && M <= 17u) ? M : 1u;
                uint32_t m0 = M - m_eval;
                id<MTLBuffer> head_in_buf = b_x;
                NSUInteger head_in_off = (size_t)m0 * H * 4;
                set_pc(PC_NORM_HC);
                if (hc_final.active) {
                    cnt_disp(enc_hc_collapse(enc, hc_final, M, b_norm, false, pending_hc_y, 0u));
                    pending_hc_y = nil;
                    if (capture_mtp && mtp.loaded && mtp.is_mhc && hc_count > 0u) {
                        uint32_t n_floats = M * hc_count * H;
                        [enc setComputePipelineState:mtp.p_copy_f32];
                        [enc setBuffer:b_hc offset:0 atIndex:0]; [enc setBuffer:mtp.b_h_cap offset:0 atIndex:1];
                        [enc setBytes:&n_floats length:4 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake((n_floats + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                    }
                    if (final_norm) {
                        struct { uint32_t M, H; float eps; uint32_t uo, hw; } frp = { m_eval, H, eps, unit_off, 1u };
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:b_norm offset:(size_t)m0 * H * 4 atIndex:0]; [enc setBuffer:final_norm offset:0 atIndex:1];
                        [enc setBuffer:b_norm offset:(size_t)m0 * H * 4 atIndex:2]; [enc setBytes:&frp length:sizeof(frp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(m_eval, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_norm);
                    }
                    head_in_buf = b_norm;
                    head_in_off = (size_t)m0 * H * 4;
                } else if (final_norm && (num_loops == 1u || skip_loop_final_norm)) {
                    if (pending_res_down) {
                        struct { uint32_t M, H; float rm, eps; uint32_t uo, hw; } arp = { m_eval, H, residual_mult, eps, unit_off, 1u };
                        [enc setComputePipelineState:p_add_rms];
                        [enc setBuffer:b_x offset:(size_t)m0 * H * 4 atIndex:0]; [enc setBuffer:b_down offset:(size_t)m0 * H * 4 atIndex:1];
                        [enc setBuffer:final_norm offset:0 atIndex:2]; [enc setBuffer:b_norm offset:0 atIndex:3];
                        [enc setBytes:&arp length:sizeof(arp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(m_eval, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_x); inv_i8(b_norm); pending_res_down = false;
                    } else {
                        struct { uint32_t M, H; float eps; uint32_t uo, hw; } frp = { m_eval, H, eps, unit_off, 1u };
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:b_x offset:(size_t)m0 * H * 4 atIndex:0]; [enc setBuffer:final_norm offset:0 atIndex:1]; [enc setBuffer:b_norm offset:0 atIndex:2];
                        [enc setBytes:&frp length:sizeof(frp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(m_eval, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                        conc_barrier(enc);
                        inv_i8(b_norm);
                    }
                    head_in_buf = b_norm;
                    head_in_off = 0;
                } else if (pending_res_down) {
                    struct { uint32_t n; float sc, cap; } sap = { m_eval * H, residual_mult, 0.0f };
                    [enc setComputePipelineState:p_add_s];
                    [enc setBuffer:b_x offset:(size_t)m0 * H * 4 atIndex:0]; [enc setBuffer:b_down offset:(size_t)m0 * H * 4 atIndex:1];
                    [enc setBytes:&sap length:sizeof(sap) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(m_eval * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                    conc_barrier(enc);
                    inv_i8(b_x); pending_res_down = false;
                }
                set_pc(PC_LM_HEAD);
                enc_lin(enc, tie ? emb : head, head_in_buf, head_in_off, b_log, 0, m_eval); cnt_disp();
                conc_barrier(enc);
                if (output_mult != 1.0f || final_softcap > 0.0f) {
                    struct { uint32_t n; float sc, cap; } lpp = { m_eval * V, output_mult, final_softcap };
                    [enc setComputePipelineState:p_lpost]; [enc setBuffer:b_log offset:0 atIndex:0]; [enc setBytes:&lpp length:sizeof(lpp) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(m_eval * V, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                    conc_barrier(enc);
                }
                for (uint32_t r = 0; r < m_eval; ++r) {
                    struct { uint32_t n, kind; } ap = { V, 0u };
                    [enc setComputePipelineState:p_argmax];
                    [enc setBuffer:b_log offset:(size_t)r * V * 4 atIndex:0];
                    [enc setBuffer:(id_out_buf ? id_out_buf : b_argm) offset:(id_out_buf ? (id_out_off + (size_t)r * 4) : ((size_t)r * 4)) atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; cnt_disp();
                }
            }

            [enc endEncoding];
            [cb commit];
            if (out_async_cb) {
                *out_async_cb = cb;
                if (cur_prof) cur_prof->steps++;
                return 0;
            }
            prof_cbs.push_back({(int)cur_pc, cb});
            [cb waitUntilCompleted];
            if (cur_prof) {
                cur_prof->steps++;
                cur_prof->total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
                for (const auto& pr : prof_cbs) {
                    double gs = [pr.second GPUStartTime], ge = [pr.second GPUEndTime];
                    if (ge > gs && gs > 0.0) {
                        double dt = (ge - gs) * 1000.0;
                        cur_prof->gpu_ms += dt;
                        if (profile_ms) cur_prof->comp[pr.first] += dt;
                    }
                }
            }

            if (!eval_logits) return 0;
            uint32_t m_eval = (all_logits && M <= 17u) ? M : 1u;
            const int32_t* res = (const int32_t*)[b_argm contents];
            if (out_argm) for (uint32_t r = 0; r < m_eval; ++r) out_argm[r] = res[r];
            return res[m_eval - 1u];
        };

        auto step = [&](const int32_t* toks, uint32_t M, uint32_t start_pos) -> int32_t {
            return step_multi(toks, M, start_pos, false, nullptr);
        };

        /* DFlash2 Single-Command-Buffer GPU Commit Taps & Parallel Block-Diffusion Proposal! */
        auto df2_commit_taps = [&](uint32_t M_taps) {
            if (!df2.loaded || M_taps == 0u) return;
            uint32_t n_taps = (uint32_t)df2.target_layer_ids.size();
            uint32_t tap_w = n_taps * H;
            NSUInteger src_off = 0u;
            if (M_taps > df2.sliding_window) {
                uint32_t drop = M_taps - df2.sliding_window;
                src_off = (NSUInteger)drop * tap_w * 4u;
                df2.kv_len += drop;
                M_taps = df2.sliding_window;
            }
            bool saved_conc = g_use_conc;
            g_use_conc = false;
            ac.reset();
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t off = 0u; off < M_taps; off += df2.commit_chunk) {
                uint32_t n = std::min(df2.commit_chunk, M_taps - off);
                enc_lin(enc, df2.fc, df2.b_taps, src_off + (NSUInteger)off * tap_w * 4u, df2.b_h, 0, n);
                struct { uint32_t M, H; float eps; uint32_t uo, hw; } rp = { n, H, df2.rms_eps, 0u, 1u };
                [enc setComputePipelineState:p_rms];
                [enc setBuffer:df2.b_h offset:0 atIndex:0]; [enc setBuffer:df2.hidden_norm offset:0 atIndex:1];
                [enc setBuffer:df2.b_x offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                inv_i8(df2.b_x);
                for (uint32_t li = 0u; li < df2.num_layers; ++li) {
                    const auto& DL = df2.layers[li];
                    enc_lin(enc, DL.k_proj, df2.b_x, 0, df2.b_k, 0, n);
                    enc_lin(enc, DL.v_proj, df2.b_x, 0, df2.b_v, 0, n);
                    struct { uint32_t M, qh, kvh, hd, cap, sp; float eps; uint32_t hqn, hkn; } qp = {
                        n, 0u, df2.kv_heads, df2.head_dim, df2.kv_cap, df2.kv_len, df2.rms_eps, 0u, DL.k_norm ? 1u : 0u
                    };
                    [enc setComputePipelineState:df2.p_qkr_kv];
                    [enc setBuffer:b_dummy offset:0 atIndex:0];
                    [enc setBuffer:df2.b_k offset:0 atIndex:1]; [enc setBuffer:df2.b_v offset:0 atIndex:2];
                    [enc setBuffer:b_dummy offset:0 atIndex:3]; [enc setBuffer:(DL.k_norm ? DL.k_norm : b_dummy) offset:0 atIndex:4];
                    [enc setBuffer:df2.inv_freq offset:0 atIndex:5];
                    [enc setBuffer:DL.k_cache offset:0 atIndex:6]; [enc setBuffer:DL.v_cache offset:0 atIndex:7];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(df2.kv_heads, n, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                df2.kv_len += n;
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            ac.reset();
            g_use_conc = saved_conc;
        };

        auto df2_propose = [&](int32_t anchor_tok, uint32_t K, std::vector<int32_t>& out_draft) {
            out_draft.clear();
            if (!df2.loaded || K == 0u) return;
            K = std::min<uint32_t>(K, 15u);
            const uint32_t rows = K + 1u;
            const float attn_scale = 1.0f / sqrtf((float)df2.head_dim);
            df2.note_token(anchor_tok);
            const MetalMatrix& d_head = tie ? emb : head;
            const bool use_indexed = ((d_head.kind == 4u && !d_head.signs) || (d_head.kind == 2u && !d_head.signs && (d_head.K & 3u) == 0u)) &&
                                     (df2.active_base_vocab < df2.vocab_size);
            if (use_indexed) df2.sync_active_vocab();

            int32_t* idp = (int32_t*)[df2.b_ids contents];
            idp[0] = anchor_tok;
            for (uint32_t r = 1u; r < rows; ++r) idp[r] = df2.mask_token_id;

            bool saved_conc = g_use_conc;
            g_use_conc = false;
            ac.reset();
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            /* Shared target embedding (2D grid (H, rows) matching be_m_embed_*!) */
            if (emb.kind == 4u) {
                struct { uint32_t M, H, bits, gs, wpr; float sc; } ep = { rows, H, emb.bits, emb.gs, emb.wpr, emb_scale };
                [enc setComputePipelineState:p_emb_a];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:emb.s offset:0 atIndex:1]; [enc setBuffer:emb.b offset:0 atIndex:2];
                [enc setBuffer:df2.b_ids offset:0 atIndex:3]; [enc setBuffer:df2.b_h offset:0 atIndex:4]; [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (emb.kind == 17u) {
                struct { uint32_t M, H, nv; float gm, scale; } ep = { rows, H, emb.bits, emb.global_mult, emb_scale };
                [enc setComputePipelineState:p_emb_fp4];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:emb.s offset:0 atIndex:1];
                [enc setBuffer:df2.b_ids offset:0 atIndex:2]; [enc setBuffer:df2.b_h offset:0 atIndex:3]; [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                struct { uint32_t M, H, dt; float sc; } ep = { rows, H, (emb.kind == 1 ? 0u : (emb.kind == 2 ? 1u : 2u)), emb_scale };
                [enc setComputePipelineState:p_emb_d];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:df2.b_ids offset:0 atIndex:1];
                [enc setBuffer:df2.b_h offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            struct { uint32_t M, H; float eps; uint32_t uo, hw; } rp0 = { rows, H, df2.rms_eps, 0u, 1u };
            [enc setComputePipelineState:p_rms];
            [enc setBuffer:df2.b_h offset:0 atIndex:0]; [enc setBuffer:df2.layers[0].in_norm offset:0 atIndex:1];
            [enc setBuffer:df2.b_x offset:0 atIndex:2]; [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            inv_i8(df2.b_x);

            for (uint32_t li = 0u; li < df2.num_layers; ++li) {
                const auto& DL = df2.layers[li];
                id<MTLBuffer> attn_in = df2.b_x;
                bool has_ac = (DL.attn_conv_base != nil && DL.attn_conv_proj.kind != 0u && df2.conv_kernel_size > 0u);
                if (has_ac) {
                    enc_lin(enc, DL.attn_conv_proj, df2.b_x, 0, df2.b_delta, 0, rows);
                    struct { uint32_t rows, H, taps, gs; float eps; uint32_t sr0, hc; } cp = {
                        rows, H, df2.conv_kernel_size, df2.conv_group_size, df2.rms_eps, 0u, 1u
                    };
                    [enc setComputePipelineState:df2.p_conv0];
                    [enc setBuffer:df2.b_x offset:0 atIndex:0]; [enc setBuffer:df2.b_delta offset:0 atIndex:1];
                    [enc setBuffer:DL.attn_conv_base offset:0 atIndex:2]; [enc setBuffer:df2.b_prep offset:0 atIndex:3];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    inv_i8(df2.b_prep);
                    attn_in = df2.b_prep;
                }
                enc_lin(enc, DL.q_proj, attn_in, 0, df2.b_q, 0, rows);
                enc_lin(enc, DL.k_proj, attn_in, 0, df2.b_k, 0, rows);
                enc_lin(enc, DL.v_proj, attn_in, 0, df2.b_v, 0, rows);
                struct { uint32_t M, qh, kvh, hd, cap, sp; float eps; uint32_t hqn, hkn; } qp = {
                    rows, df2.q_heads, df2.kv_heads, df2.head_dim, df2.kv_cap, df2.kv_len, df2.rms_eps,
                    DL.q_norm ? 1u : 0u, DL.k_norm ? 1u : 0u
                };
                [enc setComputePipelineState:df2.p_qkr_kv];
                [enc setBuffer:df2.b_q offset:0 atIndex:0]; [enc setBuffer:df2.b_k offset:0 atIndex:1];
                [enc setBuffer:df2.b_v offset:0 atIndex:2];
                [enc setBuffer:(DL.q_norm ? DL.q_norm : b_dummy) offset:0 atIndex:3];
                [enc setBuffer:(DL.k_norm ? DL.k_norm : b_dummy) offset:0 atIndex:4];
                [enc setBuffer:df2.inv_freq offset:0 atIndex:5];
                [enc setBuffer:DL.k_cache offset:0 atIndex:6]; [enc setBuffer:DL.v_cache offset:0 atIndex:7];
                [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(df2.q_heads + df2.kv_heads, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                struct { uint32_t M, qh, kvh, hd, cap, bcl, win; float sc; } ap = {
                    rows, df2.q_heads, df2.kv_heads, df2.head_dim, df2.kv_cap, df2.kv_len, df2.sliding_window, attn_scale
                };
                [enc setComputePipelineState:df2.p_attn];
                [enc setBuffer:df2.b_q offset:0 atIndex:0]; [enc setBuffer:DL.k_cache offset:0 atIndex:1];
                [enc setBuffer:DL.v_cache offset:0 atIndex:2]; [enc setBuffer:df2.b_attn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(df2.q_heads, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                inv_i8(df2.b_attn);

                enc_lin(enc, DL.o_proj, df2.b_attn, 0, df2.b_y, 0, rows);
                struct { uint32_t rows, H, taps, gs; float eps; uint32_t sr0, hc; } cp1 = {
                    rows, H, df2.conv_kernel_size, df2.conv_group_size, df2.rms_eps, 0u, has_ac ? 1u : 0u
                };
                [enc setComputePipelineState:df2.p_conv1_rms];
                [enc setBuffer:df2.b_h offset:0 atIndex:0]; [enc setBuffer:df2.b_y offset:0 atIndex:1];
                [enc setBuffer:(has_ac ? df2.b_delta : b_dummy) offset:0 atIndex:2];
                [enc setBuffer:(has_ac ? DL.attn_conv_base : b_dummy) offset:0 atIndex:3];
                [enc setBuffer:DL.post_attn_norm offset:0 atIndex:4]; [enc setBuffer:df2.b_x offset:0 atIndex:5];
                [enc setBytes:&cp1 length:sizeof(cp1) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                inv_i8(df2.b_x);

                id<MTLBuffer> mlp_in = df2.b_x;
                bool has_mc = (DL.mlp_conv_base != nil && DL.mlp_conv_proj.kind != 0u && df2.conv_kernel_size > 0u);
                if (has_mc) {
                    enc_lin(enc, DL.mlp_conv_proj, df2.b_x, 0, df2.b_delta, 0, rows);
                    struct { uint32_t rows, H, taps, gs; float eps; uint32_t sr0, hc; } cp = {
                        rows, H, df2.conv_kernel_size, df2.conv_group_size, df2.rms_eps, 0u, 1u
                    };
                    [enc setComputePipelineState:df2.p_conv0];
                    [enc setBuffer:df2.b_x offset:0 atIndex:0]; [enc setBuffer:df2.b_delta offset:0 atIndex:1];
                    [enc setBuffer:DL.mlp_conv_base offset:0 atIndex:2]; [enc setBuffer:df2.b_prep offset:0 atIndex:3];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    inv_i8(df2.b_prep);
                    mlp_in = df2.b_prep;
                }
                enc_lin(enc, DL.gate_proj, mlp_in, 0, df2.b_gate, 0, rows);
                enc_lin(enc, DL.up_proj,   mlp_in, 0, df2.b_up,   0, rows);
                struct { uint32_t n, kind; } eact = { rows * df2.inter_size, 0u };
                [enc setComputePipelineState:p_act];
                [enc setBuffer:df2.b_gate offset:0 atIndex:0]; [enc setBuffer:df2.b_up offset:0 atIndex:1];
                [enc setBuffer:df2.b_act offset:0 atIndex:2]; [enc setBytes:&eact length:sizeof(eact) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(rows * df2.inter_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                inv_i8(df2.b_act);
                enc_lin(enc, DL.down_proj, df2.b_act, 0, df2.b_y, 0, rows);

                bool is_last = (li + 1u == df2.num_layers);
                id<MTLBuffer> next_nw = is_last ? df2.final_norm : df2.layers[li + 1u].in_norm;
                struct { uint32_t rows, H, taps, gs; float eps; uint32_t sr0, hc; } cp2 = {
                    rows, H, df2.conv_kernel_size, df2.conv_group_size, df2.rms_eps, is_last ? 1u : 0u, has_mc ? 1u : 0u
                };
                [enc setComputePipelineState:df2.p_conv1_rms];
                [enc setBuffer:df2.b_h offset:0 atIndex:0]; [enc setBuffer:df2.b_y offset:0 atIndex:1];
                [enc setBuffer:(has_mc ? df2.b_delta : b_dummy) offset:0 atIndex:2];
                [enc setBuffer:(has_mc ? DL.mlp_conv_base : b_dummy) offset:0 atIndex:3];
                [enc setBuffer:next_nw offset:0 atIndex:4]; [enc setBuffer:df2.b_x offset:0 atIndex:5];
                [enc setBytes:&cp2 length:sizeof(cp2) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                inv_i8(df2.b_x);
            }

            if (df2.has_selector) enc_lin(enc, df2.sel_hidden_proj, df2.b_x, 0, df2.b_sel_h, 0, K);

            float pre_cap = df2.softcap_after_corr ? 0.0f : df2.final_softcap;
            if (use_indexed && df2.active_count > 0u) {
                struct { uint32_t M, na, K, bits, gs, wpr; float om, cap; } ilp = {
                    K, df2.active_count, d_head.K, d_head.bits, d_head.gs, d_head.wpr, df2.output_mult, pre_cap
                };
                if (d_head.kind == 4u) {
                    [enc setComputePipelineState:df2.p_idx_aff];
                    [enc setBuffer:d_head.w offset:0 atIndex:0]; [enc setBuffer:d_head.s offset:0 atIndex:1];
                    [enc setBuffer:d_head.b offset:0 atIndex:2]; [enc setBuffer:df2.b_active_rows offset:0 atIndex:3];
                    [enc setBuffer:df2.b_x offset:0 atIndex:4]; [enc setBuffer:df2.b_logits offset:0 atIndex:5];
                    [enc setBytes:&ilp length:sizeof(ilp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((df2.active_count + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:df2.p_idx_bf16];
                    [enc setBuffer:d_head.w offset:0 atIndex:0]; [enc setBuffer:df2.b_active_rows offset:0 atIndex:1];
                    [enc setBuffer:df2.b_x offset:0 atIndex:2]; [enc setBuffer:df2.b_logits offset:0 atIndex:3];
                    [enc setBytes:&ilp length:sizeof(ilp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((df2.active_count + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                struct { uint32_t depth, nc, hids; } tkp = { K, df2.active_count, 1u };
                [enc setComputePipelineState:df2.p_top16];
                [enc setBuffer:df2.b_logits offset:0 atIndex:0]; [enc setBuffer:df2.b_active_rows offset:0 atIndex:1];
                [enc setBuffer:df2.b_top16 offset:0 atIndex:2]; [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                enc_lin(enc, d_head, df2.b_x, 0, df2.b_logits, 0, K);
                struct { uint32_t depth, nc, hids; } tkp = { K, V, 0u };
                [enc setComputePipelineState:df2.p_top16];
                [enc setBuffer:df2.b_logits offset:0 atIndex:0]; [enc setBuffer:b_dummy offset:0 atIndex:1];
                [enc setBuffer:df2.b_top16 offset:0 atIndex:2]; [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            struct { int32_t aid; uint32_t depth, rank, topk; float cap; uint32_t sc_after, hsel; } mkp = {
                anchor_tok, K, df2.selector_rank, df2.selector_top_k, df2.final_softcap,
                df2.softcap_after_corr ? 1u : 0u, df2.has_selector ? 1u : 0u
            };
            [enc setComputePipelineState:df2.p_markov];
            [enc setBuffer:df2.b_top16 offset:0 atIndex:0];
            [enc setBuffer:(df2.has_selector ? df2.b_sel_h : b_dummy) offset:0 atIndex:1];
            [enc setBuffer:(df2.has_selector ? df2.pred_cb : b_dummy) offset:0 atIndex:2];
            [enc setBuffer:(df2.has_selector ? df2.succ_cb : b_dummy) offset:0 atIndex:3];
            [enc setBuffer:df2.b_out_ids offset:0 atIndex:4]; [enc setBytes:&mkp length:sizeof(mkp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            ac.reset();
            g_use_conc = saved_conc;
            const int32_t* dp = (const int32_t*)[df2.b_out_ids contents];
            out_draft.assign(dp, dp + K);
        };

        /* Native Metal MTP Commit (KV Priming) + Single-CB GPU-Chained Recursive Proposer! */
        auto mtp_copy_row_to_last = [&](id<MTLBuffer> h_src, uint32_t row_idx) {
            if (!mtp.loaded) return;
            size_t row_b = (size_t)std::max(1u, mtp.hc_count) * H * 4u;
            memcpy([mtp.b_h_last contents], (const uint8_t*)[h_src contents] + (size_t)row_idx * row_b, row_b);
        };
        auto mtp_enc_embed = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> id_buf, NSUInteger id_off, uint32_t rows) {
            if (emb.kind == 4u) {
                struct { uint32_t M, H, bits, gs, wpr; float sc; } ep = { rows, H, emb.bits, emb.gs, emb.wpr, emb_scale };
                [enc setComputePipelineState:p_emb_a];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:emb.s offset:0 atIndex:1]; [enc setBuffer:emb.b offset:0 atIndex:2];
                [enc setBuffer:id_buf offset:id_off atIndex:3]; [enc setBuffer:b_x offset:0 atIndex:4]; [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (emb.kind == 17u) {
                struct { uint32_t M, H, nv; float gm, scale; } ep = { rows, H, emb.bits, emb.global_mult, emb_scale };
                [enc setComputePipelineState:p_emb_fp4];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:emb.s offset:0 atIndex:1];
                [enc setBuffer:id_buf offset:id_off atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3]; [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                struct { uint32_t M, H, dt; float sc; } ep = { rows, H, (emb.kind == 1 ? 0u : (emb.kind == 2 ? 1u : 2u)), emb_scale };
                [enc setComputePipelineState:p_emb_d];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:id_buf offset:id_off atIndex:1];
                [enc setBuffer:b_x offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (emb.signs && emb.had_block >= 64u && (H % emb.had_block) == 0u) {
                conc_barrier(enc);
                struct { uint32_t M, K, blk, inv; } php = { rows, H, emb.had_block, 1u };
                [enc setComputePipelineState:p_phad];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:emb.signs offset:0 atIndex:1];
                [enc setBuffer:b_x offset:0 atIndex:2]; [enc setBytes:&php length:sizeof(php) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(H / emb.had_block, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            conc_barrier(enc);
        };
        auto mtp_enc_fuse = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h_src, NSUInteger h_off, uint32_t rows) {
            /* Per-stream grouped RMSNorm on hidden + RMSNorm on embedding -> fc_hidden + fc_embedding (or classic cat2 fc)! */
            struct { uint32_t M, H, hc; float eps; uint32_t uo; } nr_h = { rows, H, mtp.hc_count, mtp.eps, mtp.pre_norm_hid_uo };
            [enc setComputePipelineState:mtp.p_rms_grp];
            [enc setBuffer:h_src offset:h_off atIndex:0]; [enc setBuffer:mtp.pre_norm_hid offset:0 atIndex:1];
            [enc setBuffer:mtp.b_hn offset:0 atIndex:2]; [enc setBytes:&nr_h length:sizeof(nr_h) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(mtp.hc_count, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t M, H, hc; float eps; uint32_t uo; } nr_e = { rows, H, 1u, mtp.eps, mtp.pre_norm_emb_uo };
            [enc setComputePipelineState:mtp.p_rms_grp];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:mtp.pre_norm_emb offset:0 atIndex:1];
            [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBytes:&nr_e length:sizeof(nr_e) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            conc_barrier(enc);
            inv_i8(mtp.b_hn); inv_i8(b_norm);

            if (mtp.is_mhc) {
                enc_lin(enc, mtp.fc_hid, mtp.b_hn, 0, b_hc, 0, rows * mtp.hc_count);
                enc_lin(enc, mtp.fc_emb, b_norm, 0, mtp.b_fe, 0, rows);
                conc_barrier(enc);
                struct { uint32_t M, H, hc; } abp = { rows, H, mtp.hc_count };
                [enc setComputePipelineState:mtp.p_add_bcast];
                [enc setBuffer:b_hc offset:0 atIndex:0]; [enc setBuffer:mtp.b_fe offset:0 atIndex:1];
                [enc setBuffer:b_hc offset:0 atIndex:2]; [enc setBytes:&abp length:sizeof(abp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(rows * mtp.hc_count * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                conc_barrier(enc);
                inv_i8(b_hc);
            } else {
                struct { uint32_t M, H; } c2p = { rows, H };
                [enc setComputePipelineState:mtp.p_cat2];
                [enc setBuffer:b_norm offset:0 atIndex:0]; [enc setBuffer:mtp.b_hn offset:0 atIndex:1];
                [enc setBuffer:mtp.b_cat offset:0 atIndex:2]; [enc setBytes:&c2p length:sizeof(c2p) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(rows * 2u * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                conc_barrier(enc);
                inv_i8(mtp.b_cat);
                enc_lin(enc, mtp.fc_cat, mtp.b_cat, 0, b_x, 0, rows);
                conc_barrier(enc);
                inv_i8(b_x);
            }
        };
        auto mtp_commit = [&](uint32_t M_rows, id<MTLBuffer> h_src, NSUInteger h_src_off, const int32_t* toks, uint32_t start_pos) {
            if (!mtp.loaded || M_rows == 0u) return;
            uint32_t m_chunk = std::max(1u, max_m / std::max(1u, mtp.hc_count));
            size_t row_b = (size_t)std::max(1u, mtp.hc_count) * H * 4u;
            bool saved_conc = g_use_conc;
            for (uint32_t off = 0u; off < M_rows; off += m_chunk) {
                uint32_t n = std::min(m_chunk, M_rows - off);
                memcpy([b_ids contents], toks + off, (size_t)n * 4u);
                g_use_conc = allow_conc && (n <= 16u);
                ac.reset();
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = g_use_conc
                    ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                    : [cb computeCommandEncoder];
                std::vector<std::pair<int, id<MTLCommandBuffer>>> mtp_cbs;
                ProfComp mpc = PC_NORM_HC;
                auto noop_pc = [&](ProfComp) {};
                auto noop_disp = [&](uint64_t = 1) {};
                id<MTLBuffer> p_hc_y = nil;
                bool p_res_d = false;
                mtp_enc_embed(enc, b_ids, 0, n);
                mtp_enc_fuse(enc, h_src, h_src_off + (NSUInteger)off * row_b, n);
                for (uint32_t mi = 0u; mi < (uint32_t)mtp.layers.size(); ++mi) {
                    enc_one_layer(enc, cb, mtp.layers[mi], mi, (uint32_t)mtp.layers.size(), n, start_pos + off,
                                  0, 0, p_hc_y, p_res_d, false, false, false, noop_pc, noop_disp, mtp_cbs, mpc);
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            ac.reset();
            g_use_conc = saved_conc;
            mtp.kv_len = start_pos + M_rows;
        };
        auto mtp_propose = [&](int32_t anchor_tok, uint32_t K, std::vector<int32_t>& out_draft) {
            out_draft.clear();
            if (!mtp.loaded || K == 0u) return;
            K = std::min<uint32_t>(K, 15u);
            mtp.note_token(anchor_tok);
            const MetalMatrix& d_head = tie ? emb : head;
            const bool use_indexed = ((d_head.kind == 4u && !d_head.signs) || (d_head.kind == 2u && !d_head.signs && (d_head.K & 3u) == 0u)) &&
                                     (mtp.active_base_vocab < mtp.V);
            if (use_indexed) mtp.sync_active_vocab();
            uint32_t A = (uint32_t)mtp.active_ids.size();
            ((int32_t*)[mtp.b_ids contents])[0] = anchor_tok;

            bool saved_conc = g_use_conc;
            g_use_conc = allow_conc;
            ac.reset();
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = g_use_conc
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
            std::vector<std::pair<int, id<MTLCommandBuffer>>> mtp_cbs;
            ProfComp mpc = PC_NORM_HC;
            auto noop_pc = [&](ProfComp) {};
            auto noop_disp = [&](uint64_t = 1) {};
            for (uint32_t d = 0u; d < K; ++d) {
                id<MTLBuffer> p_hc_y = nil;
                bool p_res_d = false;
                mtp_enc_embed(enc, mtp.b_ids, (NSUInteger)d * 4u, 1u);
                id<MTLBuffer> h_step = (d == 0u) ? mtp.b_h_last : (mtp.is_mhc ? b_hc : b_x);
                mtp_enc_fuse(enc, h_step, 0, 1u);
                for (uint32_t mi = 0u; mi < (uint32_t)mtp.layers.size(); ++mi) {
                    enc_one_layer(enc, cb, mtp.layers[mi], mi, (uint32_t)mtp.layers.size(), 1u, mtp.kv_len + d,
                                  0, 0, p_hc_y, p_res_d, false, false, false, noop_pc, noop_disp, mtp_cbs, mpc);
                }
                id<MTLBuffer> head_in = b_x;
                if (mtp.is_mhc) {
                    if (p_hc_y != nil) { enc_hc_inject(enc, 1u, p_hc_y); conc_barrier(enc); p_hc_y = nil; }
                    (void)enc_hc_collapse(enc, mtp.hc_final, 1u, b_norm, false, nil, 0u);
                    if (mtp.final_norm) {
                        struct { uint32_t M, H; float eps; uint32_t uo, hw; } frp = { 1u, H, mtp.eps, mtp.unit_off, 1u };
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:b_norm offset:0 atIndex:0]; [enc setBuffer:mtp.final_norm offset:0 atIndex:1];
                        [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBytes:&frp length:sizeof(frp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        conc_barrier(enc);
                    }
                    head_in = b_norm;
                } else {
                    if (p_res_d) {
                        struct { uint32_t n; float sc, cap; } sap = { H, residual_mult, 0.0f };
                        [enc setComputePipelineState:p_add_s]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_down offset:0 atIndex:1]; [enc setBytes:&sap length:sizeof(sap) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        conc_barrier(enc); p_res_d = false;
                    }
                    if (mtp.final_norm) {
                        struct { uint32_t M, H; float eps; uint32_t uo, hw; } frp = { 1u, H, mtp.eps, mtp.unit_off, 1u };
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:mtp.final_norm offset:0 atIndex:1];
                        [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBytes:&frp length:sizeof(frp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        conc_barrier(enc);
                        head_in = b_norm;
                    }
                }
                if (use_indexed && A > 0u) {
                    uint32_t gsh = d_head.gs ? ctz_gs(d_head.gs) : 6u;
                    struct { uint32_t A, K, bits, gs, wpr, gsh; float scale, softcap; } ilp = {
                        A, d_head.K, d_head.bits, d_head.gs, d_head.wpr, gsh, output_mult, final_softcap
                    };
                    if (d_head.kind == 4u) {
                        [enc setComputePipelineState:mtp.p_idx_lm_aff];
                        [enc setBuffer:d_head.w offset:0 atIndex:0]; [enc setBuffer:d_head.s offset:0 atIndex:1];
                        [enc setBuffer:d_head.b offset:0 atIndex:2]; [enc setBuffer:head_in offset:0 atIndex:3];
                        [enc setBuffer:mtp.b_act_ids offset:0 atIndex:4]; [enc setBuffer:mtp.b_idx_log offset:0 atIndex:5];
                        [enc setBytes:&ilp length:sizeof(ilp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((A + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:mtp.p_idx_lm_bf16];
                        [enc setBuffer:d_head.w offset:0 atIndex:0]; [enc setBuffer:head_in offset:0 atIndex:1];
                        [enc setBuffer:mtp.b_act_ids offset:0 atIndex:2]; [enc setBuffer:mtp.b_idx_log offset:0 atIndex:3];
                        [enc setBytes:&ilp length:sizeof(ilp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((A + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    conc_barrier(enc);
                    struct { uint32_t N, step_idx, use_idx; } am = { A, d, 1u };
                    [enc setComputePipelineState:mtp.p_argmax_chain];
                    [enc setBuffer:mtp.b_idx_log offset:0 atIndex:0]; [enc setBuffer:mtp.b_act_ids offset:0 atIndex:1];
                    [enc setBuffer:mtp.b_ids offset:0 atIndex:2]; [enc setBuffer:mtp.b_out offset:0 atIndex:3];
                    [enc setBytes:&am length:sizeof(am) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    enc_lin(enc, d_head, head_in, 0, b_log, 0, 1u);
                    conc_barrier(enc);
                    if (output_mult != 1.0f || final_softcap > 0.0f) {
                        struct { uint32_t n; float sc, cap; } lpp = { V, output_mult, final_softcap };
                        [enc setComputePipelineState:p_lpost]; [enc setBuffer:b_log offset:0 atIndex:0]; [enc setBytes:&lpp length:sizeof(lpp) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(V, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        conc_barrier(enc);
                    }
                    struct { uint32_t N, step_idx, use_idx; } am = { V, d, 0u };
                    [enc setComputePipelineState:mtp.p_argmax_chain];
                    [enc setBuffer:b_log offset:0 atIndex:0]; [enc setBuffer:b_dummy offset:0 atIndex:1];
                    [enc setBuffer:mtp.b_ids offset:0 atIndex:2]; [enc setBuffer:mtp.b_out offset:0 atIndex:3];
                    [enc setBytes:&am length:sizeof(am) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                conc_barrier(enc);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            ac.reset();
            g_use_conc = saved_conc;
            const int32_t* dp = (const int32_t*)[mtp.b_out contents];
            out_draft.assign(dp, dp + K);
        };

        /* Parse prompt IDs */
        std::vector<int32_t> prompt;
        if (prompt_len_arg > 0u) {
            prompt.resize(prompt_len_arg);
            for (uint32_t i = 0; i < prompt_len_arg; ++i) prompt[i] = (int32_t)(100u + ((i * 7919u + 17u) % std::min<uint32_t>(8192u, V > 200u ? V - 200u : 1000u)));
        } else {
            const char* ps = ids_str.c_str();
            while (*ps) { char* ep = nullptr; long v = strtol(ps, &ep, 10); if (ep == ps) break; prompt.push_back((int32_t)v); ps = ep; if (*ps == ',') ++ps; }
        }
        if (prompt.empty()) { fprintf(stderr, "Empty prompt\n"); return 2; }
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (prompt[i] < 0 || (uint32_t)prompt[i] >= V) {
                fprintf(stderr, "Prompt token %zu (%d) outside vocab [0, %u)\n", i, prompt[i], V);
                return 2;
            }
        }

        /* Optional macOS F_NOCACHE + O(1) Oldest-Cache Evicting SSD Prefix Cache (Full Hybrid State: Attn+MLA+GDN+SC+PLE!) */
        be_ssd_cache_t scache{};
        bool has_scache = false;
        uint32_t pfx_hit = 0;
        double ssd_load_ms = 0.0, ssd_save_ms = 0.0;
        uint64_t pfx_key = 0, parent_key = 0;
        size_t kv_per_d = 0, kv_per_s = 0, kv_pay_sz = 0, rec_pay_sz = 0;
        for (uint32_t li = 0; li < L; ++li) {
            if (layers[li].gdn_cst) rec_pay_sz += [layers[li].gdn_cst length];
            if (layers[li].gdn_sst) rec_pay_sz += [layers[li].gdn_sst length];
            if (layers[li].sc_st)   rec_pay_sz += [layers[li].sc_st length];
            if (layers[li].ple.conv_st) rec_pay_sz += [layers[li].ple.conv_st length] + 8u;
        }

        auto pack_prefix_state = [&](std::vector<uint8_t>& pay) {
            pay.resize(kv_pay_sz + rec_pay_sz);
            uint8_t *p = pay.data();
            for (uint32_t loop_idx = 0; loop_idx < num_loops; ++loop_idx) {
                const NSUInteger kv_d_off = (NSUInteger)loop_idx * (size_t)max_seq * KVH * HD;
                const NSUInteger kv_s_off = (NSUInteger)loop_idx * (size_t)max_seq * KVH * gph * 4;
                for (uint32_t li = 0; li < L; ++li) {
                    if (layers[li].kind != 0 && layers[li].kind != 3) continue;
                    memcpy(p, (const uint8_t*)[layers[li].k_cache contents] + kv_d_off, kv_per_d); p += kv_per_d;
                    memcpy(p, (const uint8_t*)[layers[li].v_cache contents] + kv_d_off, kv_per_d); p += kv_per_d;
                    memcpy(p, (const uint8_t*)[layers[li].k_scale contents] + kv_s_off, kv_per_s); p += kv_per_s;
                    memcpy(p, (const uint8_t*)[layers[li].v_scale contents] + kv_s_off, kv_per_s); p += kv_per_s;
                }
            }
            for (uint32_t li = 0; li < L; ++li) {
                if (layers[li].gdn_cst) { size_t n = [layers[li].gdn_cst length]; memcpy(p, [layers[li].gdn_cst contents], n); p += n; }
                if (layers[li].gdn_sst) { size_t n = [layers[li].gdn_sst length]; memcpy(p, [layers[li].gdn_sst contents], n); p += n; }
                if (layers[li].sc_st)   { size_t n = [layers[li].sc_st length];   memcpy(p, [layers[li].sc_st contents], n);   p += n; }
                if (layers[li].ple.conv_st) {
                    size_t n = [layers[li].ple.conv_st length];
                    memcpy(p, [layers[li].ple.conv_st contents], n); p += n;
                    int32_t hh[2] = { layers[li].ple.hist_prev1, layers[li].ple.hist_prev2 };
                    memcpy(p, hh, 8u); p += 8u;
                }
            }
        };
        auto unpack_prefix_state = [&](const uint8_t* p) {
            for (uint32_t loop_idx = 0; loop_idx < num_loops; ++loop_idx) {
                const NSUInteger kv_d_off = (NSUInteger)loop_idx * (size_t)max_seq * KVH * HD;
                const NSUInteger kv_s_off = (NSUInteger)loop_idx * (size_t)max_seq * KVH * gph * 4;
                for (uint32_t li = 0; li < L; ++li) {
                    if (layers[li].kind != 0 && layers[li].kind != 3) continue;
                    memcpy((uint8_t*)[layers[li].k_cache contents] + kv_d_off, p, kv_per_d); p += kv_per_d;
                    memcpy((uint8_t*)[layers[li].v_cache contents] + kv_d_off, p, kv_per_d); p += kv_per_d;
                    memcpy((uint8_t*)[layers[li].k_scale contents] + kv_s_off, p, kv_per_s); p += kv_per_s;
                    memcpy((uint8_t*)[layers[li].v_scale contents] + kv_s_off, p, kv_per_s); p += kv_per_s;
                }
            }
            for (uint32_t li = 0; li < L; ++li) {
                if (layers[li].gdn_cst) { size_t n = [layers[li].gdn_cst length]; memcpy([layers[li].gdn_cst contents], p, n); p += n; }
                if (layers[li].gdn_sst) { size_t n = [layers[li].gdn_sst length]; memcpy([layers[li].gdn_sst contents], p, n); p += n; }
                if (layers[li].sc_st)   { size_t n = [layers[li].sc_st length];   memcpy([layers[li].sc_st contents], p, n);   p += n; }
                if (layers[li].ple.conv_st) {
                    size_t n = [layers[li].ple.conv_st length];
                    memcpy([layers[li].ple.conv_st contents], p, n); p += n;
                    int32_t hh[2] = { 0, 0 };
                    memcpy(hh, p, 8u); p += 8u;
                    layers[li].ple.hist_prev1 = hh[0]; layers[li].ple.hist_prev2 = hh[1];
                }
            }
        };
        auto reset_model_state = [&]() {
            for (auto& ly : layers) {
                if (ly.gdn_cst) memset([ly.gdn_cst contents], 0, [ly.gdn_cst length]);
                if (ly.gdn_sst) memset([ly.gdn_sst contents], 0, [ly.gdn_sst length]);
                if (ly.sc_st)   memset([ly.sc_st contents],   0, [ly.sc_st length]);
                if (ly.ple.conv_st) {
                    memset([ly.ple.conv_st contents], 0, [ly.ple.conv_st length]);
                    ly.ple.hist_prev2 = ly.ple.eos_id; ly.ple.hist_prev1 = ly.ple.eos_id;
                }
            }
        };

        if (!ssd_cache_dir.empty() && prompt.size() > 1) {
            uint64_t b_bytes = (uint64_t)ssd_cache_mb << 20;
            if (be_ssd_cache_init(&scache, ssd_cache_dir.c_str(), b_bytes, 256u, direct_io ? 1u : 0u) == 0) {
                has_scache = true;
                uint64_t h0 = be_ssd_fnv1a_64(mt.c_str(), mt.size());
                pfx_key = h0 ^ be_ssd_fnv1a_64(prompt.data(), (prompt.size() - 1) * 4);
                parent_key = (prompt.size() > 4) ? (h0 ^ be_ssd_fnv1a_64(prompt.data(), ((prompt.size() - 1) / 2) * 4)) : 0ULL;
                uint32_t n_attn = 0;
                for (uint32_t li = 0; li < L; ++li) if (layers[li].kind == 0 || layers[li].kind == 3) ++n_attn;
                size_t seq_want = prompt.size() - 1;
                kv_per_d = seq_want * KVH * HD;
                kv_per_s = seq_want * KVH * gph * 4;
                kv_pay_sz = (size_t)num_loops * n_attn * (2 * kv_per_d + 2 * kv_per_s);
                size_t tot_pay_sz = kv_pay_sz + rec_pay_sz;
                std::vector<uint8_t> pay(tot_pay_sz);
                size_t got_b = 0; uint32_t got_tok = 0;
                auto tl0 = std::chrono::steady_clock::now();
                if (tot_pay_sz > 0 && be_ssd_cache_get(&scache, pfx_key, pay.data(), pay.size(), &got_b, &got_tok) == 0 &&
                    got_b == tot_pay_sz && got_tok == (uint32_t)seq_want) {
                    unpack_prefix_state(pay.data());
                    pfx_hit = got_tok;
                    ssd_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
                }
            }
        }

        auto t_pf0 = std::chrono::steady_clock::now();
        uint32_t pf_rem = (uint32_t)(prompt.size() - pfx_hit);
        uint32_t pf_cur = pfx_hit;
        int32_t tok = 0;
        if (has_scache && pfx_hit == 0 && (kv_pay_sz + rec_pay_sz) > 0 && prompt.size() > 1u) {
            /* Prefill prompt[0 .. N-2] first so saved hybrid recurrent state matches exact prefix boundary! */
            uint32_t p_rem = (uint32_t)(prompt.size() - 1u);
            uint32_t p_cur = 0u;
            while (p_rem > 0u) {
                uint32_t chunk = std::min(p_rem, max_m);
                bool need_df = df2.loaded && (p_cur + chunk + df2.sliding_window > prompt.size());
                (void)step_multi(prompt.data() + p_cur, chunk, p_cur, false, nullptr, false, nullptr, nil, 0, nil, 0, false, need_df, false, mtp.loaded);
                if (need_df) df2_commit_taps(chunk); else if (df2.loaded) df2.kv_len += chunk;
                if (mtp.loaded) {
                    if (p_cur > 0u) mtp_commit(1u, mtp.b_h_last, 0, prompt.data() + p_cur, p_cur - 1u);
                    if (chunk > 1u) mtp_commit(chunk - 1u, mtp.b_h_cap, 0, prompt.data() + p_cur + 1u, p_cur);
                    mtp_copy_row_to_last(mtp.b_h_cap, chunk - 1u);
                }
                p_cur += chunk; p_rem -= chunk;
            }
            auto ts0 = std::chrono::steady_clock::now();
            std::vector<uint8_t> pay;
            pack_prefix_state(pay);
            (void)be_ssd_cache_put(&scache, pfx_key, parent_key, (uint32_t)(prompt.size() - 1), pay.data(), pay.size(), 0u);
            ssd_save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            tok = step_multi(prompt.data() + prompt.size() - 1u, 1u, (uint32_t)(prompt.size() - 1u), false, nullptr, true, nullptr, nil, 0, nil, 0, false, df2.loaded, false, mtp.loaded);
            if (df2.loaded) df2_commit_taps(1u);
            if (mtp.loaded) {
                mtp_commit(1u, mtp.b_h_last, 0, prompt.data() + prompt.size() - 1u, (uint32_t)(prompt.size() - 2u));
                mtp_copy_row_to_last(mtp.b_h_cap, 0u);
            }
        } else {
            if (df2.loaded && pfx_hit > 0u) df2.kv_len = pfx_hit;
            if (mtp.loaded && pfx_hit > 0u) mtp.kv_len = pfx_hit;
            while (pf_rem > 0u) {
                uint32_t chunk = std::min(pf_rem, max_m);
                bool is_last_chunk = (chunk == pf_rem);
                bool need_df = df2.loaded && (pf_cur + chunk + df2.sliding_window > prompt.size());
                tok = step_multi(prompt.data() + pf_cur, chunk, pf_cur, false, nullptr, is_last_chunk, nullptr, nil, 0, nil, 0, false, need_df, false, mtp.loaded);
                if (need_df) df2_commit_taps(chunk); else if (df2.loaded) df2.kv_len += chunk;
                if (mtp.loaded) {
                    if (pf_cur > pfx_hit) mtp_commit(1u, mtp.b_h_last, 0, prompt.data() + pf_cur, pf_cur - 1u);
                    if (chunk > 1u) mtp_commit(chunk - 1u, mtp.b_h_cap, 0, prompt.data() + pf_cur + 1u, pf_cur);
                    mtp_copy_row_to_last(mtp.b_h_cap, chunk - 1u);
                }
                pf_cur += chunk;
                pf_rem -= chunk;
            }
        }
        if (df2.loaded) { df2.note_tokens(prompt.data(), (uint32_t)prompt.size()); df2.note_token(tok); }
        if (mtp.loaded) { mtp.note_tokens(prompt.data(), (uint32_t)prompt.size()); mtp.note_token(tok); }
        double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        double pf_tok_s = (ttft_ms > 0.0) ? ((double)(prompt.size() - pfx_hit) / (ttft_ms / 1000.0)) : 0.0;
        be_ssd_cache_stats_t sst{};
        if (has_scache) be_ssd_cache_get_stats(&scache, &sst);

        std::vector<int32_t> out_ids; out_ids.push_back(tok);
        std::vector<int32_t> full_hist = prompt;
        full_hist.push_back(tok);

        bool has_recurrent = false;
        for (const auto& ly : layers) if (ly.kind == 1 || ly.kind == 2 || ly.ple.active) has_recurrent = true;
        struct RecSnap {
            std::vector<id<MTLBuffer>> gdn_c, gdn_s, sc, ple_c;
            std::vector<int32_t> p1, p2;
        } snap;
        if (spec_on && has_recurrent) {
            snap.gdn_c.resize(L, nil); snap.gdn_s.resize(L, nil); snap.sc.resize(L, nil); snap.ple_c.resize(L, nil);
            snap.p1.resize(L, 0); snap.p2.resize(L, 0);
            for (uint32_t li = 0; li < L; ++li) {
                if (layers[li].gdn_cst) snap.gdn_c[li] = [dev newBufferWithLength:[layers[li].gdn_cst length] options:MTLResourceStorageModePrivate];
                if (layers[li].gdn_sst) snap.gdn_s[li] = [dev newBufferWithLength:[layers[li].gdn_sst length] options:MTLResourceStorageModePrivate];
                if (layers[li].sc_st)   snap.sc[li]    = [dev newBufferWithLength:[layers[li].sc_st length]   options:MTLResourceStorageModePrivate];
                if (layers[li].ple.conv_st) snap.ple_c[li] = [dev newBufferWithLength:[layers[li].ple.conv_st length] options:MTLResourceStorageModePrivate];
            }
        }
        auto save_rec = [&]() {
            if (!has_recurrent) return;
            id<MTLCommandBuffer> bcb = [queue commandBufferWithUnretainedReferences];
            id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
            for (uint32_t li = 0; li < L; ++li) {
                if (layers[li].gdn_cst && snap.gdn_c[li]) [bl copyFromBuffer:layers[li].gdn_cst sourceOffset:0 toBuffer:snap.gdn_c[li] destinationOffset:0 size:[layers[li].gdn_cst length]];
                if (layers[li].gdn_sst && snap.gdn_s[li]) [bl copyFromBuffer:layers[li].gdn_sst sourceOffset:0 toBuffer:snap.gdn_s[li] destinationOffset:0 size:[layers[li].gdn_sst length]];
                if (layers[li].sc_st   && snap.sc[li])    [bl copyFromBuffer:layers[li].sc_st   sourceOffset:0 toBuffer:snap.sc[li]    destinationOffset:0 size:[layers[li].sc_st length]];
                if (layers[li].ple.conv_st && snap.ple_c[li]) {
                    [bl copyFromBuffer:layers[li].ple.conv_st sourceOffset:0 toBuffer:snap.ple_c[li] destinationOffset:0 size:[layers[li].ple.conv_st length]];
                    snap.p1[li] = layers[li].ple.hist_prev1; snap.p2[li] = layers[li].ple.hist_prev2;
                }
            }
            [bl endEncoding]; [bcb commit]; [bcb waitUntilCompleted];
        };
        auto restore_rec = [&]() {
            if (!has_recurrent) return;
            id<MTLCommandBuffer> bcb = [queue commandBufferWithUnretainedReferences];
            id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
            for (uint32_t li = 0; li < L; ++li) {
                if (layers[li].gdn_cst && snap.gdn_c[li]) [bl copyFromBuffer:snap.gdn_c[li] sourceOffset:0 toBuffer:layers[li].gdn_cst destinationOffset:0 size:[layers[li].gdn_cst length]];
                if (layers[li].gdn_sst && snap.gdn_s[li]) [bl copyFromBuffer:snap.gdn_s[li] sourceOffset:0 toBuffer:layers[li].gdn_sst destinationOffset:0 size:[layers[li].gdn_sst length]];
                if (layers[li].sc_st   && snap.sc[li])    [bl copyFromBuffer:snap.sc[li]    sourceOffset:0 toBuffer:layers[li].sc_st   destinationOffset:0 size:[layers[li].sc_st length]];
                if (layers[li].ple.conv_st && snap.ple_c[li]) {
                    [bl copyFromBuffer:snap.ple_c[li] sourceOffset:0 toBuffer:layers[li].ple.conv_st destinationOffset:0 size:[layers[li].ple.conv_st length]];
                    layers[li].ple.hist_prev1 = snap.p1[li]; layers[li].ple.hist_prev2 = snap.p2[li];
                }
            }
            [bl endEncoding]; [bcb commit]; [bcb waitUntilCompleted];
        };

        bool can_fast_rec_replay = spec_on && has_recurrent && nax_eng.p_gdn_m1_conv_qk && nax_eng.p_gdn_m1_recur_vrow;
        for (const auto& ly : layers) {
            if (ly.kind == 2) can_fast_rec_replay = false;
            if (ly.kind == 1 && (ly.gdn_dk != 128u || ly.gdn_dv != 128u || ly.gdn_ck > 8u || ly.gdn_r_qkv == nil)) can_fast_rec_replay = false;
            if (ly.ple.active && (ly.ple_r_ub == nil || nax_eng.p_ple_up_st == nil || (ly.ple.conv_k - 1u) * ly.ple.ngram_size > 16u)) can_fast_rec_replay = false;
        }
        auto replay_rec_fast = [&](uint32_t n_commit, const int32_t* batch_toks) {
            /* 0.35ms Zero-Re-Forward Recurrent State Replay (Restores snapshot + advances ONLY GDN/PLE states!) */
            id<MTLCommandBuffer> rcb = [queue commandBufferWithUnretainedReferences];
            id<MTLBlitCommandEncoder> bl = [rcb blitCommandEncoder];
            for (uint32_t li = 0; li < L; ++li) {
                if (layers[li].gdn_cst && snap.gdn_c[li]) [bl copyFromBuffer:snap.gdn_c[li] sourceOffset:0 toBuffer:layers[li].gdn_cst destinationOffset:0 size:[layers[li].gdn_cst length]];
                if (layers[li].gdn_sst && snap.gdn_s[li]) [bl copyFromBuffer:snap.gdn_s[li] sourceOffset:0 toBuffer:layers[li].gdn_sst destinationOffset:0 size:[layers[li].gdn_sst length]];
                if (layers[li].ple.conv_st && snap.ple_c[li]) [bl copyFromBuffer:snap.ple_c[li] sourceOffset:0 toBuffer:layers[li].ple.conv_st destinationOffset:0 size:[layers[li].ple.conv_st length]];
            }
            [bl endEncoding];
            id<MTLComputeCommandEncoder> renc = [rcb computeCommandEncoder];
            for (uint32_t li = 0; li < L; ++li) {
                auto& ly = layers[li];
                if (ly.ple.active) {
                    struct { uint32_t M, H, hc, ck, dil; float eps; uint32_t uo; } plp = {
                        n_commit, H, hc_count, ly.ple.conv_k, ly.ple.ngram_size, eps, unit_off
                    };
                    [renc setComputePipelineState:nax_eng.p_ple_up_st];
                    [renc setBuffer:ly.ple_r_ub offset:0 atIndex:0];
                    [renc setBuffer:ly.ple.conv_st offset:0 atIndex:1];
                    [renc setBytes:&plp length:sizeof(plp) atIndex:2];
                    [renc dispatchThreads:MTLSizeMake(hc_count * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (n_commit >= 2u) {
                        ly.ple.hist_prev2 = batch_toks[n_commit - 2u];
                        ly.ple.hist_prev1 = batch_toks[n_commit - 1u];
                    } else {
                        ly.ple.hist_prev2 = snap.p1[li];
                        ly.ple.hist_prev1 = batch_toks[0];
                    }
                }
                if (ly.kind == 1) {
                    uint32_t cdim = ly.gdn_hk * ly.gdn_dk * 2u + ly.gdn_hv * ly.gdn_dv;
                    struct { uint32_t M, hk, hv, dk, dv, ck; } mcp = { n_commit, ly.gdn_hk, ly.gdn_hv, ly.gdn_dk, ly.gdn_dv, ly.gdn_ck };
                    [renc setComputePipelineState:nax_eng.p_gdn_m1_conv_qk];
                    [renc setBuffer:ly.gdn_r_qkv offset:0 atIndex:0]; [renc setBuffer:ly.gdn_cw offset:0 atIndex:1];
                    [renc setBuffer:ly.gdn_cst offset:0 atIndex:2]; [renc setBuffer:b_q offset:0 atIndex:3];
                    [renc setBytes:&mcp length:sizeof(mcp) atIndex:4];
                    [renc dispatchThreadgroups:MTLSizeMake(cdim >> 7u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    struct { uint32_t M, hk, hv, dk, dv, wy; } mrp = { n_commit, ly.gdn_hk, ly.gdn_hv, ly.gdn_dk, ly.gdn_dv, 0u };
                    [renc setComputePipelineState:nax_eng.p_gdn_m1_recur_vrow];
                    [renc setBuffer:b_q offset:0 atIndex:0]; [renc setBuffer:ly.gdn_r_a offset:0 atIndex:1];
                    [renc setBuffer:ly.gdn_r_b offset:0 atIndex:2]; [renc setBuffer:ly.gdn_alog offset:0 atIndex:3];
                    [renc setBuffer:ly.gdn_dtb offset:0 atIndex:4]; [renc setBuffer:ly.gdn_sst offset:0 atIndex:5];
                    [renc setBuffer:b_gdn_yraw offset:0 atIndex:6]; [renc setBytes:&mrp length:sizeof(mrp) atIndex:7];
                    [renc dispatchThreadgroups:MTLSizeMake(ly.gdn_dv / 16u, ly.gdn_hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            [renc endEncoding]; [rcb commit]; [rcb waitUntilCompleted];
        };

        /* O(1) 4096-Bucket Intrusive Ring-Hash SkeletonSam Drafter + 0-ULP Batch Target Verification */
        std::vector<int32_t> sam_heads(4096, -1), sam_prev;
        auto sam_push = [&](uint32_t idx) {
            if (idx >= sam_prev.size()) sam_prev.resize(idx + 1, -1);
            if (idx >= 1u) {
                uint32_t h = (((uint32_t)full_hist[idx - 1u] * 0x9E3779B1u) ^ ((uint32_t)full_hist[idx] * 0x85EBCA77u)) & 4095u;
                sam_prev[idx] = sam_heads[h];
                sam_heads[h] = (int32_t)idx;
            }
        };
        if (spec_on) for (uint32_t i = 0; i < full_hist.size(); ++i) sam_push(i);

        uint32_t spec_drafted = 0, spec_accepted = 0, draft_depth = 5u, consec_zero = 0u;
        cur_prof = &prof_dec;
        auto t_dec0 = std::chrono::steady_clock::now();
        uint32_t pos = (uint32_t)prompt.size();
        bool can_async_m1 = (!spec_on && !profile_ms && gen_n > 1u &&
                             (getenv("BE_SYNC_DECODE") == nullptr || atoi(getenv("BE_SYNC_DECODE")) == 0) &&
                             (prompt.size() + gen_n + 4u) <= (size_t)(max_seq + 32u));
        if (can_async_m1) {
            for (const auto& ly : layers) {
                if (ly.ple.active && (!ly.ple.vram_all_ready || ly.ple.b_mults == nil || nax_eng.p_ple_vram_hash_m1 == nil)) {
                    can_async_m1 = false;
                    break;
                }
            }
        }
        if (can_async_m1) {
            /* 3-Deep Async GPU-Chained Decode Ring: ZERO CPU-GPU idle bubble between decode steps! */
            int32_t* th = (int32_t*)[b_tok_hist contents];
            memcpy(th, prompt.data(), prompt.size() * 4);
            th[prompt.size()] = tok;
            const uint32_t n_dec = gen_n - 1u;
            id<MTLCommandBuffer> cb_ring[4] = { nil, nil, nil, nil };
            for (uint32_t s = 0u; s < n_dec; ++s) {
                uint32_t cur_pos = pos + s;
                id<MTLCommandBuffer> cb_s = nil;
                step_multi(nullptr, 1u, cur_pos, false, nullptr, true, &cb_s,
                           b_tok_hist, (size_t)cur_pos * 4,
                           b_tok_hist, (size_t)(cur_pos + 1u) * 4, true);
                cb_ring[s & 3u] = cb_s;
                if (s >= 2u && cb_ring[(s - 2u) & 3u] != nil) {
                    [cb_ring[(s - 2u) & 3u] waitUntilCompleted];
                    cb_ring[(s - 2u) & 3u] = nil;
                }
            }
            id<MTLCommandBuffer> last_cb = cb_ring[(n_dec - 1u) & 3u];
            if (last_cb != nil) [last_cb waitUntilCompleted];
            for (uint32_t s = 0u; s < n_dec; ++s) {
                int32_t nt = th[pos + 1u + s];
                out_ids.push_back(nt);
                full_hist.push_back(nt);
            }
            tok = out_ids.back();
            pos += n_dec;
            if (full_hist.size() >= 2u) {
                for (auto& ly : layers) {
                    if (ly.ple.active) {
                        ly.ple.hist_prev2 = full_hist[full_hist.size() - 2u];
                        ly.ple.hist_prev1 = full_hist[full_hist.size() - 1u];
                    }
                }
            }
        }
        const bool df2_dbg = (getenv("BE_DF2_DEBUG") != nullptr && atoi(getenv("BE_DF2_DEBUG")) != 0);
        uint32_t df2_dbg_cnt = 0;
        bool df2_ar_seeded = false;
        while (out_ids.size() < gen_n) {
            if (spec_on && df2.loaded && (out_ids.size() + 1u) < gen_n) {
                uint32_t rem_gen = gen_n - (uint32_t)out_ids.size();
                uint32_t k_want = (!df2_ar_seeded && draft_k_arg == 0u && rem_gen > 8u)
                    ? 0u : df2.ctrl.choose_depth(rem_gen, draft_k_arg);
                if (!df2_ar_seeded && draft_k_arg == 0u && rem_gen > 8u) df2_ar_seeded = true;
                if (k_want > 0u) {
                    std::vector<int32_t> draft_toks;
                    bool used_lookup = false;
                    auto td0 = std::chrono::steady_clock::now();
                    uint32_t lookup_cap = std::min<uint32_t>(15u, rem_gen - 1u);
                    if (draft_k_arg == 0u && df2.ctrl.try_prompt_lookup(full_hist, lookup_cap, draft_toks) >= 4u) {
                        used_lookup = true;
                    } else {
                        df2_propose(tok, k_want, draft_toks);
                    }
                    double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    prof_dec.draft_ms += d_ms;
                    uint32_t k_draft = (uint32_t)std::min<size_t>(draft_toks.size(), std::min<size_t>(15u, rem_gen - 1u));
                    if (k_draft > 0u) {
                        int32_t batch_toks[16];
                        batch_toks[0] = tok;
                        for (uint32_t j = 0u; j < k_draft; ++j) batch_toks[1u + j] = draft_toks[j];
                        save_rec();
                        int32_t picks[16] = {0};
                        auto tv0 = std::chrono::steady_clock::now();
                        step_multi(batch_toks, 1u + k_draft, pos, true, picks, true, nullptr, nil, 0, nil, 0, false, true, can_fast_rec_replay);
                        uint32_t acc = 0u;
                        while (acc < k_draft && picks[acc] == batch_toks[1u + acc]) ++acc;
                        if (df2_dbg && df2_dbg_cnt < 5u) {
                            fprintf(stderr, "DF2_DBG cyc=%u anchor=%d k=%u acc=%u draft=[", df2_dbg_cnt, tok, k_draft, acc);
                            for (uint32_t j = 0; j < k_draft; ++j) fprintf(stderr, "%s%d", j ? "," : "", draft_toks[j]);
                            fprintf(stderr, "] picks=[");
                            for (uint32_t j = 0; j <= k_draft; ++j) fprintf(stderr, "%s%d", j ? "," : "", picks[j]);
                            fprintf(stderr, "]\n");
                            ++df2_dbg_cnt;
                        }
                        if (acc < k_draft && has_recurrent) {
                            if (can_fast_rec_replay) {
                                replay_rec_fast(1u + acc, batch_toks);
                            } else {
                                restore_rec();
                                step_multi(batch_toks, 1u + acc, pos, false, nullptr, false, nullptr, nil, 0, nil, 0, false, false);
                            }
                        }
                        if (out_ids.size() + 1u + acc < gen_n) df2_commit_taps(1u + acc);
                        double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                        prof_dec.verify_ms += v_ms;
                        df2.ctrl.observe_spec(k_draft, acc, d_ms, v_ms, used_lookup);
                        spec_drafted += k_draft;
                        spec_accepted += acc;
                        for (uint32_t a = 0u; a < acc && out_ids.size() < gen_n; ++a) {
                            int32_t at = batch_toks[1u + a];
                            out_ids.push_back(at); full_hist.push_back(at); df2.note_token(at);
                        }
                        pos += 1u + acc;
                        tok = picks[acc];
                        if (out_ids.size() < gen_n) {
                            out_ids.push_back(tok); full_hist.push_back(tok); df2.note_token(tok);
                        }
                        continue;
                    }
                }
                auto ta0 = std::chrono::steady_clock::now();
                tok = step_multi(&tok, 1u, pos++, false, nullptr, true, nullptr, nil, 0, nil, 0, false, true);
                if (out_ids.size() + 1u < gen_n) df2_commit_taps(1u);
                df2.ctrl.observe_ar(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count());
                out_ids.push_back(tok); full_hist.push_back(tok); df2.note_token(tok);
                continue;
            }
            if (spec_on && mtp.loaded && (out_ids.size() + 1u) < gen_n) {
                uint32_t rem_gen = gen_n - (uint32_t)out_ids.size();
                uint32_t k_want = mtp.ctrl.choose_depth(rem_gen, draft_k_arg);
                if (k_want > 0u) {
                    std::vector<int32_t> draft_toks;
                    bool used_lookup = false;
                    auto td0 = std::chrono::steady_clock::now();
                    uint32_t lookup_cap = std::min<uint32_t>(7u, rem_gen - 1u);
                    if (draft_k_arg == 0u && mtp.ctrl.try_prompt_lookup(full_hist, lookup_cap, draft_toks) >= 4u) {
                        used_lookup = true;
                    } else {
                        mtp_propose(tok, k_want, draft_toks);
                    }
                    double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    prof_dec.draft_ms += d_ms;
                    uint32_t k_draft = (uint32_t)std::min<size_t>(draft_toks.size(), std::min<size_t>(15u, rem_gen - 1u));
                    if (k_draft > 0u) {
                        int32_t batch_toks[16];
                        batch_toks[0] = tok;
                        for (uint32_t j = 0u; j < k_draft; ++j) batch_toks[1u + j] = draft_toks[j];
                        save_rec();
                        int32_t picks[16] = {0};
                        auto tv0 = std::chrono::steady_clock::now();
                        step_multi(batch_toks, 1u + k_draft, pos, true, picks, true, nullptr, nil, 0, nil, 0, false, false, can_fast_rec_replay, true);
                        uint32_t acc = 0u;
                        while (acc < k_draft && picks[acc] == batch_toks[1u + acc]) ++acc;
                        if (df2_dbg && df2_dbg_cnt < 5u) {
                            fprintf(stderr, "MTP_DBG cyc=%u anchor=%d k=%u acc=%u draft=[", df2_dbg_cnt, tok, k_draft, acc);
                            for (uint32_t j = 0; j < k_draft; ++j) fprintf(stderr, "%s%d", j ? "," : "", draft_toks[j]);
                            fprintf(stderr, "] picks=[");
                            for (uint32_t j = 0; j <= k_draft; ++j) fprintf(stderr, "%s%d", j ? "," : "", picks[j]);
                            fprintf(stderr, "]\n");
                            ++df2_dbg_cnt;
                        }
                        if (acc < k_draft && has_recurrent) {
                            if (can_fast_rec_replay) {
                                replay_rec_fast(1u + acc, batch_toks);
                            } else {
                                restore_rec();
                                step_multi(batch_toks, 1u + acc, pos, false, nullptr, false, nullptr, nil, 0, nil, 0, false, false, false, false);
                            }
                        }
                        if (out_ids.size() + 1u + acc < gen_n) {
                            if (used_lookup) mtp_commit(1u, mtp.b_h_last, 0, &batch_toks[0], pos - 1u);
                            else mtp.kv_len = pos;
                            if (acc > 0u) mtp_commit(acc, mtp.b_h_cap, 0, &batch_toks[1], pos);
                            mtp_copy_row_to_last(mtp.b_h_cap, acc);
                        }
                        double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                        prof_dec.verify_ms += v_ms;
                        mtp.ctrl.observe_spec(k_draft, acc, d_ms, v_ms, used_lookup);
                        spec_drafted += k_draft;
                        spec_accepted += acc;
                        for (uint32_t a = 0u; a < acc && out_ids.size() < gen_n; ++a) {
                            int32_t at = batch_toks[1u + a];
                            out_ids.push_back(at); full_hist.push_back(at); mtp.note_token(at);
                        }
                        pos += 1u + acc;
                        tok = picks[acc];
                        if (out_ids.size() < gen_n) {
                            out_ids.push_back(tok); full_hist.push_back(tok); mtp.note_token(tok);
                        }
                        continue;
                    }
                }
                auto ta0 = std::chrono::steady_clock::now();
                int32_t prev_tok = tok;
                tok = step_multi(&tok, 1u, pos, false, nullptr, true, nullptr, nil, 0, nil, 0, false, false, false, true);
                if (out_ids.size() + 1u < gen_n) {
                    mtp_commit(1u, mtp.b_h_last, 0, &prev_tok, pos - 1u);
                    mtp_copy_row_to_last(mtp.b_h_cap, 0u);
                }
                ++pos;
                mtp.ctrl.observe_ar(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count());
                out_ids.push_back(tok); full_hist.push_back(tok); mtp.note_token(tok);
                continue;
            }
            if (spec_on && full_hist.size() >= 3u && (out_ids.size() + 1u) < gen_n) {
                uint32_t cur_i = (uint32_t)full_hist.size() - 1u;
                int32_t t_prev1 = full_hist[cur_i - 1u], t_cur = full_hist[cur_i];
                int32_t t_prev2 = (cur_i >= 2u) ? full_hist[cur_i - 2u] : -1;
                uint32_t bh = (((uint32_t)t_prev1 * 0x9E3779B1u) ^ ((uint32_t)t_cur * 0x85EBCA77u)) & 4095u;
                int32_t walk = sam_heads[bh];
                int32_t best3 = -1, best2 = -1;
                for (int probes = 0; walk >= 1 && probes < 64; ++probes, walk = sam_prev[(size_t)walk]) {
                    if (walk == (int32_t)cur_i || (size_t)(walk + 1) >= full_hist.size()) continue;
                    if (full_hist[(size_t)walk] == t_cur && full_hist[(size_t)walk - 1u] == t_prev1) {
                        if (best2 < 0) best2 = walk;
                        if (walk >= 2 && cur_i >= 2u && full_hist[(size_t)walk - 2u] == t_prev2) { best3 = walk; break; }
                    }
                }
                int32_t cand = (best3 > 0) ? best3 : ((consec_zero < 2u) ? best2 : -1);
                uint32_t k_draft = 0;
                int32_t batch_toks[8];
                batch_toks[0] = tok;
                if (cand > 0 && (size_t)(cand + 1) < full_hist.size()) {
                    uint32_t cap_k = (best3 > 0) ? draft_depth : std::min<uint32_t>(draft_depth, 3u);
                    uint32_t max_k = std::min<uint32_t>(std::min<uint32_t>(cap_k, 7u), gen_n - (uint32_t)out_ids.size() - 1u);
                    for (uint32_t s = 0; s < max_k && (size_t)(cand + 1u + s) < full_hist.size(); ++s) {
                        batch_toks[1u + k_draft++] = full_hist[(size_t)cand + 1u + s];
                    }
                }
                if (k_draft > 0u) {
                    save_rec();
                    int32_t picks[8] = {0};
                    auto tv0 = std::chrono::steady_clock::now();
                    step_multi(batch_toks, 1u + k_draft, pos, true, picks);
                    prof_dec.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                    spec_drafted += k_draft;
                    uint32_t acc = 0;
                    while (acc < k_draft && picks[acc] == batch_toks[1u + acc]) ++acc;
                    spec_accepted += acc;
                    if (acc == k_draft) {
                        consec_zero = 0u;
                        if (draft_depth < 7u) draft_depth = std::min<uint32_t>(7u, draft_depth + 2u);
                    } else if (acc == 0u) {
                        ++consec_zero;
                        if (draft_depth > 2u) draft_depth = std::max<uint32_t>(2u, draft_depth / 2u);
                    } else {
                        consec_zero = 0u;
                    }
                    if (acc < k_draft && has_recurrent) {
                        /* Rollback recurrent SSM/conv/PLE state and replay only the 1 + acc committed tokens! */
                        restore_rec();
                        step_multi(batch_toks, 1u + acc, pos, false, nullptr);
                    }
                    for (uint32_t a = 0; a < acc && out_ids.size() < gen_n; ++a) {
                        int32_t at = batch_toks[1u + a];
                        out_ids.push_back(at);
                        full_hist.push_back(at);
                        sam_push((uint32_t)full_hist.size() - 1u);
                    }
                    pos += 1u + acc;
                    tok = picks[acc];
                    if (out_ids.size() < gen_n) {
                        out_ids.push_back(tok);
                        full_hist.push_back(tok);
                        sam_push((uint32_t)full_hist.size() - 1u);
                    }
                    continue;
                }
            }
            tok = step(&tok, 1u, pos++);
            out_ids.push_back(tok);
            full_hist.push_back(tok);
            if (spec_on) sam_push((uint32_t)full_hist.size() - 1u);
        }
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        if (profile_ms) {
            auto pr_line = [&](const char* ph, const MetalProfAcc& pr) {
                printf("METAL_PROFILE phase=%s total_ms=%.2f gpu_ms=%.2f embed_ms=%.2f norm_hc_ms=%.2f qkv_ms=%.2f attn_kv_ms=%.2f gdn_ssm_ms=%.2f moe_mlp_ms=%.2f ple_ssd_ms=%.2f lm_head_ms=%.2f draft_ms=%.2f verify_ms=%.2f dispatches=%llu barriers=%llu\n",
                       ph, pr.total_ms, pr.gpu_ms, pr.comp[PC_EMBED], pr.comp[PC_NORM_HC], pr.comp[PC_QKV],
                       pr.comp[PC_ATTN_KV], pr.comp[PC_GDN_SSM], pr.comp[PC_MOE_MLP],
                       pr.ple_ssd_ms + pr.comp[PC_PLE_GPU], pr.comp[PC_LM_HEAD], pr.draft_ms, pr.verify_ms,
                       (unsigned long long)pr.dispatches, (unsigned long long)pr.barriers);
            };
            pr_line("prefill", prof_pf);
            pr_line("decode", prof_dec);
        }
        printf("METAL_GEN prompt=%zu hit=%u gen=%u ttft=%.2fms pf=%.2f tok/s dec=%.2f tok/s spec=%u/%u ssd_save=%.2fms ssd_load=%.2fms ssd_evict=%llu ssd_recycle=%llu\nTOKENS=",
               prompt.size(), pfx_hit, gen_n, ttft_ms, pf_tok_s, (gen_n > 1 && dec_s > 0.0) ? ((gen_n - 1) / dec_s) : 0.0,
               spec_accepted, spec_drafted, ssd_save_ms, ssd_load_ms, (unsigned long long)sst.evictions, (unsigned long long)sst.recycled_slabs);
        for (size_t i = 0; i < out_ids.size(); ++i) printf("%s%d", i ? "," : "", out_ids[i]);
        printf("\n");
        if (spec_parity && spec_on) {
            /* Strict 0-ULP Greedy SpecDec Parity Gate (AR M=1 == SpecDec, diff == -1) */
            reset_model_state();
            if (df2.loaded) df2.reset_kv();
            if (mtp.loaded) mtp.reset_kv();
            uint32_t ar_rem = (uint32_t)prompt.size(), ar_cur = 0u;
            int32_t ar_tok = 0;
            while (ar_rem > 0u) {
                uint32_t chunk = std::min(ar_rem, max_m);
                ar_tok = step_multi(prompt.data() + ar_cur, chunk, ar_cur, false, nullptr, chunk == ar_rem);
                ar_cur += chunk; ar_rem -= chunk;
            }
            std::vector<int32_t> ar_out; ar_out.push_back(ar_tok);
            uint32_t ar_pos = (uint32_t)prompt.size();
            while (ar_out.size() < gen_n) {
                ar_tok = step(&ar_tok, 1u, ar_pos++);
                ar_out.push_back(ar_tok);
            }
            int diff_idx = -1;
            for (size_t i = 0; i < ar_out.size() && i < out_ids.size(); ++i) {
                if (ar_out[i] != out_ids[i]) { diff_idx = (int)i; break; }
            }
            printf("METAL_SPEC_PARITY checked=%zu diff=%d parity=%s\n",
                   ar_out.size(), diff_idx, (diff_idx < 0) ? "PASS" : "FAIL");
            if (diff_idx >= 0) {
                fprintf(stderr, "SPEC_PARITY_MISMATCH at idx=%d spec=%d ar=%d\n", diff_idx, out_ids[(size_t)diff_idx], ar_out[(size_t)diff_idx]);
                if (has_scache) be_ssd_cache_free(&scache);
                return 1;
            }
        }
        if (replay_on) {
            reset_model_state();
            uint32_t r_hit = 0u;
            double r_load_ms = 0.0;
            auto tr0 = std::chrono::steady_clock::now();
            if (has_scache && (kv_pay_sz + rec_pay_sz) > 0) {
                std::vector<uint8_t> pay(kv_pay_sz + rec_pay_sz);
                size_t got_b = 0; uint32_t got_tok = 0;
                auto tl0 = std::chrono::steady_clock::now();
                if (be_ssd_cache_get(&scache, pfx_key, pay.data(), pay.size(), &got_b, &got_tok) == 0 &&
                    got_b == pay.size() && got_tok == (uint32_t)(prompt.size() - 1u)) {
                    unpack_prefix_state(pay.data());
                    r_hit = got_tok;
                    r_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
                }
            }
            uint32_t r_rem = (uint32_t)(prompt.size() - r_hit), r_cur = r_hit;
            int32_t r_tok = 0;
            while (r_rem > 0u) {
                uint32_t chunk = std::min(r_rem, max_m);
                r_tok = step_multi(prompt.data() + r_cur, chunk, r_cur, false, nullptr, chunk == r_rem);
                r_cur += chunk; r_rem -= chunk;
            }
            double r_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            std::vector<int32_t> r_out; r_out.push_back(r_tok);
            uint32_t r_pos = (uint32_t)prompt.size();
            uint32_t r_check = std::min<uint32_t>(gen_n, 16u);
            while (r_out.size() < r_check) {
                r_tok = step(&r_tok, 1u, r_pos++);
                r_out.push_back(r_tok);
            }
            int diff_idx = -1;
            for (size_t i = 0; i < r_out.size() && i < out_ids.size(); ++i) {
                if (r_out[i] != out_ids[i]) { diff_idx = (int)i; break; }
            }
            printf("METAL_REPLAY hit=%u load=%.2fms ttft=%.2fms checked=%zu diff=%d parity=%s\n",
                   r_hit, r_load_ms, r_ttft_ms, r_out.size(), diff_idx, (diff_idx < 0) ? "PASS" : "FAIL");
            if (diff_idx >= 0) { if (has_scache) be_ssd_cache_free(&scache); return 1; }
        }
        if (has_scache) be_ssd_cache_free(&scache);
    }
    return 0;
}
