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
#include <chrono>
#include <map>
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

/* 2. RMSNorm & Per-Head QK-Norm */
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
    float bias = p.unit_offset ? 1.0f : 0.0f;
    for (uint i = tid; i < p.H; i += 256u) {
        float wi = p.has_w ? (w[i] + bias) : 1.0f;
        yr[i] = xr[i] * inv * wi;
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

/* Fused Residual Add (+ residual_multiplier) + RMSNorm in ONE dispatch & ONE UMA pass! */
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
    for (uint i = tid; i < p.H; i += 256u) {
        float v = fma(p.res_mult, dr[i], xr[i]);
        xr[i] = v;
        ss = fma(v, v, ss);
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
    for (uint i = tid; i < p.H; i += 256u) {
        float wi = p.has_w ? (w[i] + bias) : 1.0f;
        yr[i] = xr[i] * inv * wi;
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

/* Branchless 8-bit (16 elems = uint4) factored dot */
inline float qdot_aff8_16(uint4 w4, thread const float4 x[4], float sx, float sc, float bi) {
    uint w0 = w4.x, w1 = w4.y, w2 = w4.z, w3 = w4.w;
    float qx = dot(float4(float(w0 & 255u), float((w0 >> 8u) & 255u), float((w0 >> 16u) & 255u), float((w0 >> 24u) & 255u)), x[0])
             + dot(float4(float(w1 & 255u), float((w1 >> 8u) & 255u), float((w1 >> 16u) & 255u), float((w1 >> 24u) & 255u)), x[1])
             + dot(float4(float(w2 & 255u), float((w2 >> 8u) & 255u), float((w2 >> 16u) & 255u), float((w2 >> 24u) & 255u)), x[2])
             + dot(float4(float(w3 & 255u), float((w3 >> 8u) & 255u), float((w3 >> 16u) & 255u), float((w3 >> 24u) & 255u)), x[3]);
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

/* 2-SG x 4-row/SG (= 8 rows/TG, 64 threads/TG) BF16 & F16 & Block-FP8 GEMV (4x activation reuse!) */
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
    device const float *xr = x + ulong(m) * p.K;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const ushort4 *w4[4];
        for (uint r = 0u; r < 4u; ++r) w4[r] = (device const ushort4 *)(w + ulong(r0 + min(r, last)) * p.K);
        device const float4 *x4 = (device const float4 *)xr;
        for (uint c = lane; c < k4; c += 32u) {
            float4 xv = x4[c];
            for (uint r = 0u; r < 4u; ++r) {
                ushort4 v = w4[r][c];
                acc[r] += dot(float4(bf16_to_f32(v.x), bf16_to_f32(v.y), bf16_to_f32(v.z), bf16_to_f32(v.w)), xv);
            }
        }
    } else {
        for (uint c = lane; c < p.K; c += 32u) {
            float xv = xr[c];
            for (uint r = 0u; r < 4u; ++r) acc[r] = fma(bf16_to_f32(w[ulong(r0 + min(r, last)) * p.K + c]), xv, acc[r]);
        }
    }
    for (uint r = 0u; r < 4u; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0 && r <= last) y[ulong(m) * p.N + r0 + r] = s;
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
    uint gpr = p.K >> p.gs_shift;
    device const float *xr = x + ulong(m) * p.K;
    uint n16 = p.K >> 4u;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint *wr[4];
    device const uint16_t *sr[4], *br[4];
    for (uint r = 0u; r < 4u; ++r) {
        uint rr = r0 + min(r, last);
        wr[r] = w + ulong(rr) * p.wpr;
        sr[r] = scales + ulong(rr) * gpr;
        br[r] = biases + ulong(rr) * gpr;
    }

    if (p.bits == 4u) {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            for (uint r = 0u; r < 4u; ++r) {
                uint2 w2 = ((device const uint2 *)wr[r])[ig];
                acc[r] += qdot_aff4_16(w2, xv, sx, bf16_to_f32(sr[r][g]), bf16_to_f32(br[r][g]));
            }
        }
    } else if (p.bits == 6u) {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            uint woff = ig * 3u;
            for (uint r = 0u; r < 4u; ++r) {
                device const uint *p3 = wr[r] + woff;
                acc[r] += qdot_aff6_16(p3[0], p3[1], p3[2], xv, sx, bf16_to_f32(sr[r][g]), bf16_to_f32(br[r][g]));
            }
        }
    } else if (p.bits == 8u) {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            for (uint r = 0u; r < 4u; ++r) {
                uint4 w4 = ((device const uint4 *)wr[r])[ig];
                acc[r] += qdot_aff8_16(w4, xv, sx, bf16_to_f32(sr[r][g]), bf16_to_f32(br[r][g]));
            }
        }
    } else if (p.bits == 2u) {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            for (uint r = 0u; r < 4u; ++r) {
                acc[r] += qdot_aff2_16(wr[r][ig], xv, sx, bf16_to_f32(sr[r][g]), bf16_to_f32(br[r][g]));
            }
        }
    }
    for (uint r = 0u; r < 4u; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0 && r <= last) y[ulong(m) * p.N + r0 + r] = v;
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

    if (p.bits == 4u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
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

    if (p.bits == 4u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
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

kernel void be_m_moe_down_weighted_affine(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd_p [[buffer(1)]], device const uint16_t *bd_p [[buffer(2)]],
    device const int *moe_ids [[buffer(3)]],
    device const float *moe_w [[buffer(4)]],
    device const float *act_topk [[buffer(5)]], /* [top_k, K] */
    device float *y_out [[buffer(6)]],          /* [N] */
    constant GemvP &p [[buffer(7)]],            /* p.M = top_k */
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u;
    if (r0 >= p.N) return;
    uint last = min(3u, p.N - 1u - r0);
    uint gpr = p.K >> p.gs_shift;
    uint n16 = p.K >> 4u;
    float tot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint slot = 0u; slot < p.M; ++slot) {
        uint eid = uint(moe_ids[slot]);
        float wt = moe_w[slot];
        device const float *xr = act_topk + ulong(slot) * p.K;
        ulong e_base = ulong(eid) * p.N;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        device const uint *wr[4];
        device const uint16_t *sr[4], *br[4];
        for (uint r = 0u; r < 4u; ++r) {
            ulong er = e_base + r0 + min(r, last);
            wr[r] = wd + er * p.wpr; sr[r] = sd_p + er * gpr; br[r] = bd_p + er * gpr;
        }
        if (p.bits == 4u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
            for (uint ig = lane; ig < n16; ig += 32u) {
                uint c0 = ig << 4u, g = c0 >> p.gs_shift;
                float4 xv[4]; float sx = load_x16_sum(xr, c0, xv);
                for (uint r = 0u; r < 4u; ++r) {
                    acc[r] += qdot_aff4_16(((device const uint2 *)wr[r])[ig], xv, sx, bf16_to_f32(sr[r][g]), bf16_to_f32(br[r][g]));
                }
            }
        } else if (p.bits == 6u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
            for (uint ig = lane; ig < n16; ig += 32u) {
                uint c0 = ig << 4u, g = c0 >> p.gs_shift, o = ig * 3u;
                float4 xv[4]; float sx = load_x16_sum(xr, c0, xv);
                for (uint r = 0u; r < 4u; ++r) {
                    acc[r] += qdot_aff6_16(wr[r][o], wr[r][o+1], wr[r][o+2], xv, sx, bf16_to_f32(sr[r][g]), bf16_to_f32(br[r][g]));
                }
            }
        } else if (p.bits == 8u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
            for (uint ig = lane; ig < n16; ig += 32u) {
                uint c0 = ig << 4u, g = c0 >> p.gs_shift;
                float4 xv[4]; float sx = load_x16_sum(xr, c0, xv);
                for (uint r = 0u; r < 4u; ++r) {
                    acc[r] += qdot_aff8_16(((device const uint4 *)wr[r])[ig], xv, sx, bf16_to_f32(sr[r][g]), bf16_to_f32(br[r][g]));
                }
            }
        } else {
            uint mask = (1u << p.bits) - 1u;
            for (uint c = lane; c < p.K; c += 32u) {
                uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u, g = c >> p.gs_shift;
                float xv = xr[c];
                for (uint r = 0u; r < 4u; ++r) {
                    uint q = wr[r][wi] >> sh; if (sh + p.bits > 32u) q |= wr[r][wi+1u] << (32u - sh);
                    acc[r] = fma(fma(float(q & mask), bf16_to_f32(sr[r][g]), bf16_to_f32(br[r][g])), xv, acc[r]);
                }
            }
        }
        for (uint r = 0u; r < 4u; ++r) tot[r] = fma(simd_sum(acc[r]), wt, tot[r]);
    }
    for (uint r = 0u; r < 4u; ++r) {
        if (lane == 0 && r <= last) y_out[r0 + r] = tot[r];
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
    device float *y_out [[buffer(4)]], constant GemvP &p [[buffer(5)]],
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
    if (lane == 0) y_out[row] = tot;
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
struct GdnP { uint M; uint hk; uint hv; uint dk; uint dv; float eps; };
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
        for (uint j = 0; j < p.dk; ++j) {
            float sj = S[j * p.dv + col] * decay;
            S[j * p.dv + col] = sj;
            pred = fma(sk[j], sj, pred);
        }
        float b_delta = beta * (v_col - pred);
        float y = 0.0f;
        for (uint j = 0; j < p.dk; ++j) {
            float sj = fma(sk[j], b_delta, S[j * p.dv + col]);
            S[j * p.dv + col] = sj;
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
        out[(ulong(m) * p.hv + hv) * p.dv + col] = (sy[col] * sq[0] * norm_w[col]) * silu_f(z_val);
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

/* GPU Argmax across vocab V (eliminates 150K-260K CPU float scan per decode token!) */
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
    for (uint i = tid; i < p.n; i += 256u) {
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

/* Persistent F_NOCACHE FD cache (eliminates hundreds of open/close syscalls on macOS!) */
struct MetalFdCache {
    std::unordered_map<std::string, int> fds;
    ~MetalFdCache() { for (auto& kv : fds) if (kv.second >= 0) close(kv.second); }
    int get_fd(const std::string& path) {
        auto it = fds.find(path);
        if (it != fds.end()) return it->second;
        int fd = open(path.c_str(), O_RDONLY);
        if (fd >= 0) { (void)fcntl(fd, F_NOCACHE, 1); fds[path] = fd; }
        return fd;
    }
    bool read_at(const std::string& path, uint64_t off, void* dst, size_t len) {
        int fd = get_fd(path);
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

static bool mtl_has_any(const std::unordered_map<std::string, TensorInfo>& ts, const std::string& pref) {
    return ts.count(pref + ".weight") || ts.count(pref + ".qweight") || ts.count(pref + ".weight_packed") ||
           ts.count(pref + "._weight_qdata") || ts.count(pref + ".trellis") || ts.count(pref);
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
     * 17=FP4_MICRO (NVFP4/MXFP4), 18=NF4 (bitsandbytes) */
    uint32_t kind = 0;
    uint32_t N = 0, K = 0, bits = 0, gs = 0, wpr = 0, had_block = 0;
    float global_mult = 1.0f;
    id<MTLBuffer> w = nil, s = nil, b = nil, bias = nil, signs = nil;
};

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
        attach_bias();
        return true;
    }

    std::string wn = ts.count(pref + ".weight") ? (pref + ".weight") : pref;
    auto it = ts.find(wn);
    if (it == ts.end()) return false;
    const auto& tw = it->second;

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

struct MetalLayer {
    uint32_t kind = 0; /* 0=ATTN, 1=GDN, 2=SHORTCONV, 3=MLA */
    bool fused_q_gate = false;
    bool qk_norm_full = false;
    bool is_moe = false;
    bool moe_use_sigmoid = false;
    bool has_shared_expert = false;
    id<MTLBuffer> in_norm = nil, post_norm = nil, pre_ff = nil, post_ff = nil, q_norm = nil, k_norm = nil;
    id<MTLBuffer> q_a_norm = nil, kv_a_norm = nil;
    id<MTLBuffer> rope_inv = nil;
    MetalMatrix q, k, v, o, gate, up, down, moe_router;
    MetalMatrix q_a, q_b, kv_a, kv_b, shared_gate, shared_up, shared_down;
    id<MTLBuffer> expert_bias = nil;
    /* Contiguous 3D Sparse MoE expert buffers (Affine 4/6/8-bit OR BF16!) */
    uint32_t moe_kind = 0, moe_inter = 0, moe_bits = 0, moe_gs = 0, moe_gu_wpr = 0, moe_dn_wpr = 0;
    id<MTLBuffer> moe_gq = nil, moe_gs_b = nil, moe_gb = nil;
    id<MTLBuffer> moe_uq = nil, moe_us_b = nil, moe_ub = nil;
    id<MTLBuffer> moe_dq = nil, moe_ds_b = nil, moe_db = nil;

    MetalMatrix sc_in, sc_out, gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_out;
    id<MTLBuffer> sc_w = nil, sc_st = nil;
    id<MTLBuffer> gdn_cw = nil, gdn_alog = nil, gdn_dtb = nil, gdn_nw = nil, gdn_cst = nil, gdn_sst = nil;
    uint32_t sc_k = 3, gdn_hk = 0, gdn_hv = 0, gdn_dk = 0, gdn_dv = 0, gdn_ck = 4;
    id<MTLBuffer> k_cache = nil, v_cache = nil, k_scale = nil, v_scale = nil;
    float rope_theta = 10000.0f, rope_scale = 1.0f, rope_mscale = 1.0f;
    uint32_t window = 0;
};

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string model_dir, ids_str = "166100,954,7963,323,11698,373", ssd_cache_dir;
        uint32_t gen_n = 16, max_seq = 1024, ssd_cache_mb = 512;
        bool bench_dual_path = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nxt = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
            if (a == "--model") model_dir = nxt();
            else if (a == "--ids") ids_str = nxt();
            else if (a == "--gen") gen_n = (uint32_t)atoi(nxt());
            else if (a == "--max-seq") max_seq = (uint32_t)atoi(nxt());
            else if (a == "--ssd-cache-dir") ssd_cache_dir = nxt();
            else if (a == "--ssd-cache-mb") ssd_cache_mb = (uint32_t)atoi(nxt());
            else if (a == "--bench-m3-vs-m5") bench_dual_path = true;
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
    uint y_col = tgid.x * 64u, y_row = tgid.y * 256u;
    if (y_row >= p.M || y_col >= p.N) return;
    uint rows = min(256u, p.M - y_row);
    uint cols = min(64u, p.N - y_col);
    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<16>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    for (uint sub = 0u; sub < 2u; ++sub) {
        uint sr = sub * 128u;
        if (sr >= rows) break;
        uint rsub = min(128u, rows - sr);
        dev_i8_t tA(A + ulong(y_row + sr) * p.K, dextents<int, 2>(int(p.K), int(rsub)), array<int, 2>{1, int(p.K)});
        auto ct_c = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0;
        op.run(tA, tB, ct_c);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
            if (ct_c.is_valid_element(i)) {
                auto idx = ct_c.get_multidimensional_index(i);
                uint lr = uint(idx[1]), lc = uint(idx[0]);
                if (lr < rsub && lc < cols) C[ulong(y_row + sr + lr) * p.N + (y_col + lc)] = ct_c[i];
            }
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
                        [enc dispatchThreadgroups:MTLSizeMake((NN+63)/64, (NM+255)/256, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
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
                                [e2 dispatchThreadgroups:MTLSizeMake(BN/64, BM/256, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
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
            }
            if (model_dir.empty()) return (max_m3 < 1e-3 && max_i8 < 1e-4) ? 0 : 1;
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
        uint32_t unit_off = 0, mlp_act = 0;
        bool tie = false, is_gemma = false, moe_norm_topk = true;
        std::unordered_map<std::string, TensorInfo> ts;
        uint64_t tot_bytes = 0, kv_bytes = 0;
        MetalMatrix emb, head;
        id<MTLBuffer> final_norm = nil;
        std::vector<MetalLayer> layers;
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
                else continue;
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
            const JVal* cfg = rcfg.get("text_config") ? rcfg.get("text_config") : &rcfg;

            mt = cfg->string("model_type", rcfg.string("model_type", "llama"));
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
            bool is_qwen35 = (mt == "qwen3_5" || mt == "qwen3_5_text" || mt == "qwen3_5_moe");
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
            unit_off = (is_gemma || is_qwen35) ? 1u : 0u;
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
                              : (mtl_has_any(ts, "language_model.embed_tokens") ? "language_model." : "model."));
            std::string hpref = mtl_has_any(ts, "language_model.lm_head") ? "language_model."
                              : (mtl_has_any(ts, "lm_head") ? "" : mpref);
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
            layers.resize(L);
            for (uint32_t li = 0; li < L; ++li) {
                auto& ly = layers[li];
                ly.rope_theta = theta; ly.rope_scale = base_rope_scale; ly.rope_mscale = base_rope_mscale;
                std::string ltype = (lt_arr && li < lt_arr->arr.size()) ? lt_arr->arr[li].str : "";
                std::string lp = mpref + "layers." + std::to_string(li);
                if (ltype == "conv" || mtl_has_any(ts, lp + ".conv.in_proj")) ly.kind = 2;
                else if (ltype == "linear_attention" || mtl_has_any(ts, lp + ".linear_attn.in_proj_qkv")) ly.kind = 1;
                else if (mla_kv_lora > 0u && mtl_has_any(ts, lp + ".self_attn.kv_a_proj_with_mqa")) ly.kind = 3;
                else if (ltype == "sliding_attention" || (is_gemma && ltype.empty() && ((li + 1u) % 6u != 0u))) {
                    ly.window = swa_win;
                    if (is_gemma) ly.rope_theta = local_theta;
                }
                if ((ly.kind == 0 || ly.kind == 3) && shared_rope_inv && !(is_gemma && ly.window > 0)) ly.rope_inv = shared_rope_inv;

                ly.in_norm   = load_vec_f32_mtl(dev, ts, lp + ".input_layernorm.weight", tot_bytes);
                if (!ly.in_norm) ly.in_norm = load_vec_f32_mtl(dev, ts, lp + ".operator_norm.weight", tot_bytes);
                ly.post_norm = load_vec_f32_mtl(dev, ts, lp + ".post_attention_layernorm.weight", tot_bytes);
                if (!ly.post_norm) ly.post_norm = load_vec_f32_mtl(dev, ts, lp + ".ffn_norm.weight", tot_bytes);
                ly.pre_ff    = load_vec_f32_mtl(dev, ts, lp + ".pre_feedforward_layernorm.weight", tot_bytes);
                ly.post_ff   = load_vec_f32_mtl(dev, ts, lp + ".post_feedforward_layernorm.weight", tot_bytes);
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
                    size_t kv_el = (size_t)max_seq * KVH * HD, kv_gr = (size_t)max_seq * KVH * gph;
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
                    size_t kv_el = (size_t)max_seq * KVH * HD, kv_gr = (size_t)max_seq * KVH * gph;
                    ly.k_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                    ly.v_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                    ly.k_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                    ly.v_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                    kv_bytes += 2 * (kv_el + kv_gr * 4);
                }

                std::string mp = (mtl_has_any(ts, lp + ".feed_forward.w1") || mtl_has_any(ts, lp + ".feed_forward.gate_proj") || mtl_has_any(ts, lp + ".feed_forward.gate"))
                                 ? (lp + ".feed_forward") : (lp + ".mlp");
                bool layer_moe = (num_experts > 0) && (li >= num_dense_layers) && mtl_has_any(ts, mp + ".gate") &&
                                 (mtl_has_any(ts, mp + ".experts.0.gate_proj") || mtl_has_any(ts, mp + ".experts.0.w1") || mtl_has_any(ts, mp + ".switch_mlp.gate_proj"));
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
                    }
                    ly.expert_bias = load_vec_f32_mtl(dev, ts, mp + ".expert_bias", tot_bytes);
                    if (!ly.expert_bias) ly.expert_bias = load_vec_f32_mtl(dev, ts, mp + ".gate.expert_bias", tot_bytes);
                    if (!ly.expert_bias) ly.expert_bias = load_vec_f32_mtl(dev, ts, mp + ".gate.e_score_correction_bias", tot_bytes);
                    ly.moe_use_sigmoid = use_expert_bias || (ly.expert_bias != nil) || is_lfm2;
                    if (mtl_has_any(ts, mp + ".shared_experts.gate_proj")) {
                        uint32_t sh_inter = (n_shared_experts > 0u) ? (moe_inter * n_shared_experts) : moe_inter;
                        if (ts.count(mp + ".shared_experts.gate_proj.weight") && !ts.at(mp + ".shared_experts.gate_proj.weight").shape.empty()) {
                            sh_inter = (uint32_t)ts.at(mp + ".shared_experts.gate_proj.weight").shape[0];
                        }
                        ly.has_shared_expert = true;
                        load_mtl_matrix(dev, ts, mp + ".shared_experts.gate_proj", sh_inter, H, ly.shared_gate, tot_bytes, 0u, false);
                        load_mtl_matrix(dev, ts, mp + ".shared_experts.up_proj",   sh_inter, H, ly.shared_up,   tot_bytes, 0u, false);
                        load_mtl_matrix(dev, ts, mp + ".shared_experts.down_proj", H, sh_inter, ly.shared_down, tot_bytes, 0u, false);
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

                    if (ts.count(mp + ".switch_mlp.gate_proj.weight") && ts.count(mp + ".switch_mlp.gate_proj.scales")) {
                        uint32_t bu = 0, gu = 0, wu = 0, bd = 0, gd = 0;
                        load_sw3d(mp + ".switch_mlp.gate_proj", moe_inter, H, ly.moe_gq, ly.moe_gs_b, ly.moe_gb, ly.moe_bits, ly.moe_gs, ly.moe_gu_wpr);
                        load_sw3d(mp + ".switch_mlp.up_proj",   moe_inter, H, ly.moe_uq, ly.moe_us_b, ly.moe_ub, bu, gu, wu);
                        load_sw3d(mp + ".switch_mlp.down_proj", H, moe_inter, ly.moe_dq, ly.moe_ds_b, ly.moe_db, bd, gd, ly.moe_dn_wpr);
                        ly.moe_kind = 4;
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
                            ly.moe_kind = 4; ly.moe_bits = eg[0].bits; ly.moe_gs = eg[0].gs;
                            ly.moe_gu_wpr = eg[0].wpr; ly.moe_dn_wpr = ed[0].wpr;
                            size_t gu_wb = (size_t)moe_inter * ly.moe_gu_wpr * 4, gu_sb = (size_t)moe_inter * (H / ly.moe_gs) * 2;
                            size_t dn_wb = (size_t)H * ly.moe_dn_wpr * 4, dn_sb = (size_t)H * (moe_inter / ly.moe_gs) * 2;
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
                        } else if (eg[0].kind == 2) {
                            ly.moe_kind = 2;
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
            }
            auto fix_had = [&](MetalMatrix& m) { if (m.signs) m.had_block = prism_had_blk; };
            fix_had(emb); fix_had(head);
            for (auto& ly : layers) {
                fix_had(ly.q); fix_had(ly.k); fix_had(ly.v); fix_had(ly.o);
                fix_had(ly.q_a); fix_had(ly.q_b); fix_had(ly.kv_a); fix_had(ly.kv_b);
                fix_had(ly.gdn_qkv); fix_had(ly.gdn_z); fix_had(ly.gdn_a); fix_had(ly.gdn_b); fix_had(ly.gdn_out);
                fix_had(ly.sc_in); fix_had(ly.sc_out);
                fix_had(ly.gate); fix_had(ly.up); fix_had(ly.down);
                fix_had(ly.shared_gate); fix_had(ly.shared_up); fix_had(ly.shared_down);
            }
        }
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
        printf("METAL_LOADED device=%s arch=%s L=%u H=%u I=%u Q/KV=%u/%u HD=%u V=%u kv=Q8_0_INT8 wt=%.2fGB kv=%.1fMB load=%.1fms\n",
               [[dev name] UTF8String], mt.c_str(), L, H, I, QH, KVH, HD, V,
               (double)tot_bytes / (1024.0 * 1024.0 * 1024.0), (double)kv_bytes / (1024.0 * 1024.0), load_ms);

        /* Pipelines */
        id<MTLComputePipelineState> p_emb_d = mk("be_m_embed_dense"), p_emb_a = mk("be_m_embed_affine"), p_emb_fp4 = mk("be_m_embed_fp4_micro");
        id<MTLComputePipelineState> p_rms = mk("be_m_rmsnorm"), p_rms_str = mk("be_m_rmsnorm_strided"), p_add_rms = mk("be_m_add_rmsnorm"), p_hrms = mk("be_m_head_rmsnorm"), p_rope = mk("be_m_rope");
        id<MTLComputePipelineState> p_gbf = mk("be_m_gemv_bf16"), p_gf16 = mk("be_m_gemv_f16"), p_gf32 = mk("be_m_gemv_f32"), p_gfp8 = mk("be_m_qmv_fp8_4r");
        id<MTLComputePipelineState> p_gfp4 = mk("be_m_qmv_fp4_micro_4r"), p_gnf4 = mk("be_m_qmv_nf4_4r"), p_phad = mk("be_m_prism_fwht_rows");
        id<MTLComputePipelineState> p_mla_rope = mk("be_m_mla_rope_pe"), p_mla_pk = mk("be_m_mla_pack_kv"), p_mla_sl = mk("be_m_mla_slice_v");
        id<MTLComputePipelineState> p_gaff = mk("be_m_gemv_jang_affine"), p_qmv4r = mk("be_m_qmv_fast_4r"), p_qmv5_2r = mk("be_m_qmv_fast_5b_2r");
        id<MTLComputePipelineState> p_gq40 = mk("be_m_gemv_gguf_q4_0"), p_gq41 = mk("be_m_gemv_gguf_q4_1"), p_gq50 = mk("be_m_gemv_gguf_q5_0"), p_gq51 = mk("be_m_gemv_gguf_q5_1"), p_gq80 = mk("be_m_gemv_gguf_q8_0");
        id<MTLComputePipelineState> p_giq4 = mk("be_m_gemv_gguf_iq4_nl"), p_gq2k = mk("be_m_gemv_gguf_q2_k"), p_gq3k = mk("be_m_gemv_gguf_q3_k");
        id<MTLComputePipelineState> p_gq4k = mk("be_m_gemv_gguf_q4_k"), p_gq5k = mk("be_m_gemv_gguf_q5_k"), p_gq6k = mk("be_m_gemv_gguf_q6_k");
        id<MTLComputePipelineState> p_bias = mk("be_m_add_bias_rows"), p_sqg = mk("be_m_split_q_gate");
        id<MTLComputePipelineState> p_sc = mk("be_m_shortconv_rows"), p_c1d = mk("be_m_conv1d_silu"), p_gdn = mk("be_m_gdn_step");
        id<MTLComputePipelineState> p_fgu_aff = mk("be_m_fused_gate_up_act_affine"), p_fgu_bf = mk("be_m_fused_gate_up_act_bf16"), p_fgu_fp8 = mk("be_m_fused_gate_up_act_fp8");
        id<MTLComputePipelineState> p_fgu_fp4 = mk("be_m_fused_gate_up_act_fp4_micro"), p_fgu_nf4 = mk("be_m_fused_gate_up_act_nf4");
        id<MTLComputePipelineState> p_fgu_iq4 = mk("be_m_fused_gate_up_act_gguf_iq4_nl"), p_fgu_q4k = mk("be_m_fused_gate_up_act_gguf_q4_k"), p_fgu_q6k = mk("be_m_fused_gate_up_act_gguf_q6_k");
        id<MTLComputePipelineState> p_moe_rt = mk("be_m_moe_route_topk");
        id<MTLComputePipelineState> p_moe_gu_aff = mk("be_m_moe_gate_up_act_affine"), p_moe_dn_aff = mk("be_m_moe_down_weighted_affine");
        id<MTLComputePipelineState> p_moe_gu_bf = mk("be_m_moe_gate_up_act_bf16"), p_moe_dn_bf = mk("be_m_moe_down_weighted_bf16");
        id<MTLComputePipelineState> p_kva = mk("be_m_kv_append_q8"), p_sdpa = mk("be_m_sdpa_q8");
        id<MTLComputePipelineState> p_add_f = mk("be_m_add_f32"), p_add_s = mk("be_m_add_scaled_f32"), p_lpost = mk("be_m_logits_post"), p_act = mk("be_m_mlp_act"), p_argmax = mk("be_m_argmax_f32");

        /* Scratch buffers */
        uint32_t max_m = 64;
        uint32_t max_mla = (mla_kv_lora > 0u) ? std::max(mla_kv_lora + mla_pe_dim, QH * (mla_nope_dim + mla_v_dim)) : 0u;
        uint32_t max_q = std::max(std::max(QH * HD * 2u, 3u * H), std::max(8192u, max_mla));
        uint32_t max_moe_i = 0;
        for (const auto& ly : layers) {
            if (ly.is_moe) max_moe_i = std::max(max_moe_i, std::max(top_k, 1u) * ly.moe_inter);
            if (ly.has_shared_expert) max_moe_i = std::max(max_moe_i, ly.shared_gate.N);
        }
        uint32_t eff_I = std::max(std::max(I, max_moe_i), max_q);
        id<MTLBuffer> b_ids  = [dev newBufferWithLength:max_m * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_argm = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_moe_ids = [dev newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_moe_w   = [dev newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x    = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_norm = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q    = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k    = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v    = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ag   = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_attn = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o    = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gate = [dev newBufferWithLength:(size_t)max_m * eff_I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up   = [dev newBufferWithLength:(size_t)max_m * eff_I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_act  = [dev newBufferWithLength:(size_t)max_m * eff_I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_down = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xhad = [dev newBufferWithLength:(size_t)max_m * std::max(H, eff_I) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_log  = [dev newBufferWithLength:(size_t)V * 4 options:MTLResourceStorageModeShared];

        auto ctz_gs = [](uint32_t gs) -> uint32_t {
            uint32_t s = 0; while ((gs >> s) > 1u) ++s; return s;
        };

        auto enc_lin = [&](id<MTLComputeCommandEncoder> enc, const MetalMatrix& w, id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off, uint32_t M) {
            if (w.signs && w.had_block >= 64u && (w.K % w.had_block) == 0u) {
                struct { uint32_t M, K, blk, inv; } php = { M, w.K, w.had_block, 0u };
                [enc setComputePipelineState:p_phad];
                [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:w.signs offset:0 atIndex:1];
                [enc setBuffer:b_xhad offset:0 atIndex:2]; [enc setBytes:&php length:sizeof(php) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(w.K / w.had_block, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                x = b_xhad; x_off = 0;
            }
            uint32_t gsh = w.gs ? ctz_gs(w.gs) : 6u;
            struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } gp = { M, w.N, w.K, w.bits, w.gs, w.wpr, 0u, gsh };
            if (w.kind == 4 && (w.bits == 2u || w.bits == 4u || w.bits == 6u || w.bits == 8u) && (w.K & 15u) == 0u && (w.gs & 15u) == 0u) {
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
            if (w.bias) {
                struct { uint32_t M, N; } bp = { M, w.N };
                [enc setComputePipelineState:p_bias];
                [enc setBuffer:y offset:y_off atIndex:0]; [enc setBuffer:w.bias offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * w.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };

        const float eff_attn_scale = (direct_attn_scale > 0.0f) ? direct_attn_scale : (attn_scale_mult / sqrtf((float)HD));

        auto step = [&](const int32_t* toks, uint32_t M, uint32_t start_pos) -> int32_t {
            memcpy([b_ids contents], toks, M * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (emb.kind == 4) {
                struct { uint32_t M, H, bits, gs, wpr; float scale; } ep = { M, H, emb.bits, emb.gs, emb.wpr, emb_scale };
                [enc setComputePipelineState:p_emb_a];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:emb.s offset:0 atIndex:1]; [enc setBuffer:emb.b offset:0 atIndex:2];
                [enc setBuffer:b_ids offset:0 atIndex:3]; [enc setBuffer:b_x offset:0 atIndex:4]; [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (emb.kind == 17) {
                struct { uint32_t M, H, nv; float gm, scale; } ep = { M, H, emb.bits, emb.global_mult, emb_scale };
                [enc setComputePipelineState:p_emb_fp4];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:emb.s offset:0 atIndex:1];
                [enc setBuffer:b_ids offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3]; [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t dt = (emb.kind == 1) ? 0 : ((emb.kind == 2) ? 1 : 2);
                struct { uint32_t M, H, dtype; float scale; } ep = { M, H, dt, emb_scale };
                [enc setComputePipelineState:p_emb_d];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:b_ids offset:0 atIndex:1]; [enc setBuffer:b_x offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (emb.signs && emb.had_block >= 64u && (H % emb.had_block) == 0u) {
                struct { uint32_t M, K, blk, inv; } php = { M, H, emb.had_block, 1u };
                [enc setComputePipelineState:p_phad];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:emb.signs offset:0 atIndex:1];
                [enc setBuffer:b_x offset:0 atIndex:2]; [enc setBytes:&php length:sizeof(php) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(H / emb.had_block, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            for (uint32_t li = 0; li < L; ++li) {
                auto& ly = layers[li];
                struct { uint32_t M, H; float eps; uint32_t uo, hw; } rp = { M, H, eps, unit_off, 1u };
                [enc setComputePipelineState:p_rms];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:ly.in_norm offset:0 atIndex:1]; [enc setBuffer:b_norm offset:0 atIndex:2];
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (ly.kind == 2) {
                    enc_lin(enc, ly.sc_in, b_norm, 0, b_q, 0, M);
                    struct { uint32_t M, H, K; } scp = { M, H, ly.sc_k };
                    [enc setComputePipelineState:p_sc];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.sc_w offset:0 atIndex:1];
                    [enc setBuffer:ly.sc_st offset:0 atIndex:2]; [enc setBuffer:b_attn offset:0 atIndex:3];
                    [enc setBytes:&scp length:sizeof(scp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_lin(enc, ly.sc_out, b_attn, 0, b_o, 0, M);
                } else if (ly.kind == 1) {
                    uint32_t cdim = ly.gdn_hk * ly.gdn_dk * 2u + ly.gdn_hv * ly.gdn_dv;
                    enc_lin(enc, ly.gdn_qkv, b_norm, 0, b_q, 0, M);
                    enc_lin(enc, ly.gdn_z,   b_norm, 0, b_ag, 0, M);
                    enc_lin(enc, ly.gdn_a,   b_norm, 0, b_k, 0, M);
                    enc_lin(enc, ly.gdn_b,   b_norm, 0, b_v, 0, M);
                    struct { uint32_t M, C, K; } cp = { M, cdim, ly.gdn_ck };
                    [enc setComputePipelineState:p_c1d];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.gdn_cw offset:0 atIndex:1]; [enc setBuffer:ly.gdn_cst offset:0 atIndex:2];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(cdim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    struct { uint32_t M, hk, hv, dk, dv; float eps; } gp = { M, ly.gdn_hk, ly.gdn_hv, ly.gdn_dk, ly.gdn_dv, eps };
                    [enc setComputePipelineState:p_gdn];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_ag offset:0 atIndex:1];
                    [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBuffer:b_v offset:0 atIndex:3];
                    [enc setBuffer:ly.gdn_alog offset:0 atIndex:4]; [enc setBuffer:ly.gdn_dtb offset:0 atIndex:5];
                    [enc setBuffer:ly.gdn_nw offset:0 atIndex:6]; [enc setBuffer:ly.gdn_sst offset:0 atIndex:7];
                    [enc setBuffer:b_attn offset:0 atIndex:8]; [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(ly.gdn_hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(ly.gdn_dv, 1, 1)];
                    enc_lin(enc, ly.gdn_out, b_attn, 0, b_o, 0, M);
                } else if (ly.kind == 3) {
                    if (mla_q_lora > 0u) {
                        enc_lin(enc, ly.q_a, b_norm, 0, b_attn, 0, M);
                        struct { uint32_t M, H; float eps; uint32_t uo, hw; } qarp = { M, mla_q_lora, eps, 0u, 1u };
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:b_attn offset:0 atIndex:0]; [enc setBuffer:ly.q_a_norm offset:0 atIndex:1]; [enc setBuffer:b_attn offset:0 atIndex:2];
                        [enc setBytes:&qarp length:sizeof(qarp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        enc_lin(enc, ly.q_b, b_attn, 0, b_q, 0, M);
                    } else {
                        enc_lin(enc, ly.q, b_norm, 0, b_q, 0, M);
                    }
                    enc_lin(enc, ly.kv_a, b_norm, 0, b_ag, 0, M);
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

                    struct { uint32_t M, H, stride; float eps; } rsp = { M, mla_kv_lora, mla_kv_lora + mla_pe_dim, eps };
                    [enc setComputePipelineState:p_rms_str];
                    [enc setBuffer:b_ag offset:0 atIndex:0]; [enc setBuffer:ly.kv_a_norm offset:0 atIndex:1]; [enc setBuffer:b_attn offset:0 atIndex:2];
                    [enc setBytes:&rsp length:sizeof(rsp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    enc_lin(enc, ly.kv_b, b_attn, 0, b_gate, 0, M);
                    struct { uint32_t M, qh, nope, pe, vd, kl; } pkp = { M, QH, mla_nope_dim, mla_pe_dim, mla_v_dim, mla_kv_lora };
                    [enc setComputePipelineState:p_mla_pk];
                    [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_ag offset:0 atIndex:1];
                    [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBuffer:b_v offset:0 atIndex:3]; [enc setBytes:&pkp length:sizeof(pkp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(M * QH * HD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    struct { uint32_t M, sp, kvh, hd, ms; } kvp = { M, start_pos, KVH, HD, max_seq };
                    [enc setComputePipelineState:p_kva];
                    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b_v offset:0 atIndex:1];
                    [enc setBuffer:ly.k_cache offset:0 atIndex:2]; [enc setBuffer:ly.k_scale offset:0 atIndex:3];
                    [enc setBuffer:ly.v_cache offset:0 atIndex:4]; [enc setBuffer:ly.v_scale offset:0 atIndex:5];
                    [enc setBytes:&kvp length:sizeof(kvp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(KVH * gph, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    struct { uint32_t M, sp, qh, kvh, hd; float sc, cap; uint32_t win, hg; } sp = {
                        M, start_pos, QH, KVH, HD, eff_attn_scale, attn_softcap, 0u, 0u
                    };
                    [enc setComputePipelineState:p_sdpa];
                    [enc setBuffer:b_q offset:0 atIndex:0];
                    [enc setBuffer:ly.k_cache offset:0 atIndex:1]; [enc setBuffer:ly.k_scale offset:0 atIndex:2];
                    [enc setBuffer:ly.v_cache offset:0 atIndex:3]; [enc setBuffer:ly.v_scale offset:0 atIndex:4];
                    [enc setBuffer:b_dummy offset:0 atIndex:5];
                    [enc setBuffer:b_attn offset:0 atIndex:6]; [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    struct { uint32_t M, qh, hd, vd; } slp = { M, QH, HD, mla_v_dim };
                    [enc setComputePipelineState:p_mla_sl];
                    [enc setBuffer:b_attn offset:0 atIndex:0]; [enc setBuffer:b_gate offset:0 atIndex:1]; [enc setBytes:&slp length:sizeof(slp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(M * QH * mla_v_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_lin(enc, ly.o, b_gate, 0, b_o, 0, M);
                } else {
                    if (ly.fused_q_gate) {
                        enc_lin(enc, ly.q, b_norm, 0, b_attn, 0, M);
                        struct { uint32_t M, qh, hd; } sqp = { M, QH, HD };
                        [enc setComputePipelineState:p_sqg];
                        [enc setBuffer:b_attn offset:0 atIndex:0]; [enc setBuffer:b_q offset:0 atIndex:1]; [enc setBuffer:b_ag offset:0 atIndex:2];
                        [enc setBytes:&sqp length:sizeof(sqp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(M * QH * HD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        enc_lin(enc, ly.q, b_norm, 0, b_q, 0, M);
                    }
                    enc_lin(enc, ly.k, b_norm, 0, b_k, 0, M);
                    enc_lin(enc, ly.v, b_norm, 0, b_v, 0, M);

                    if (ly.q_norm) {
                        if (ly.qk_norm_full) {
                            struct { uint32_t M, H; float eps; uint32_t uo, hw; } qrp = { M, QH * HD, eps, unit_off, 1u };
                            [enc setComputePipelineState:p_rms]; [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.q_norm offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&qrp length:sizeof(qrp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            struct { uint32_t M, nh, hd; float eps; uint32_t uo, hw; } hp = { M, QH, HD, eps, unit_off, 1u };
                            [enc setComputePipelineState:p_hrms]; [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.q_norm offset:0 atIndex:1]; [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                    }
                    if (ly.k_norm) {
                        if (ly.qk_norm_full) {
                            struct { uint32_t M, H; float eps; uint32_t uo, hw; } krp = { M, KVH * HD, eps, unit_off, 1u };
                            [enc setComputePipelineState:p_rms]; [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:ly.k_norm offset:0 atIndex:1]; [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBytes:&krp length:sizeof(krp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            struct { uint32_t M, nh, hd; float eps; uint32_t uo, hw; } hp = { M, KVH, HD, eps, unit_off, 1u };
                            [enc setComputePipelineState:p_hrms]; [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:ly.k_norm offset:0 atIndex:1]; [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(KVH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                    }
                    struct { uint32_t M, nh, hd, rdim, sp; float th, sc, msc; uint32_t hinv; } rop = {
                        M, QH, HD, rope_dim, start_pos, ly.rope_theta, ly.rope_scale, ly.rope_mscale, ly.rope_inv ? 1u : 0u
                    };
                    [enc setComputePipelineState:p_rope];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:(ly.rope_inv ? ly.rope_inv : b_dummy) offset:0 atIndex:1]; [enc setBytes:&rop length:sizeof(rop) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    rop.nh = KVH;
                    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:(ly.rope_inv ? ly.rope_inv : b_dummy) offset:0 atIndex:1]; [enc setBytes:&rop length:sizeof(rop) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(KVH, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    struct { uint32_t M, sp, kvh, hd, ms; } kvp = { M, start_pos, KVH, HD, max_seq };
                    [enc setComputePipelineState:p_kva];
                    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b_v offset:0 atIndex:1];
                    [enc setBuffer:ly.k_cache offset:0 atIndex:2]; [enc setBuffer:ly.k_scale offset:0 atIndex:3];
                    [enc setBuffer:ly.v_cache offset:0 atIndex:4]; [enc setBuffer:ly.v_scale offset:0 atIndex:5];
                    [enc setBytes:&kvp length:sizeof(kvp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(KVH * gph, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    struct { uint32_t M, sp, qh, kvh, hd; float sc, cap; uint32_t win, hg; } sp = {
                        M, start_pos, QH, KVH, HD, eff_attn_scale, attn_softcap, ly.window, ly.fused_q_gate ? 1u : 0u
                    };
                    [enc setComputePipelineState:p_sdpa];
                    [enc setBuffer:b_q offset:0 atIndex:0];
                    [enc setBuffer:ly.k_cache offset:0 atIndex:1]; [enc setBuffer:ly.k_scale offset:0 atIndex:2];
                    [enc setBuffer:ly.v_cache offset:0 atIndex:3]; [enc setBuffer:ly.v_scale offset:0 atIndex:4];
                    [enc setBuffer:(ly.fused_q_gate ? b_ag : b_dummy) offset:0 atIndex:5];
                    [enc setBuffer:b_attn offset:0 atIndex:6]; [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    enc_lin(enc, ly.o, b_attn, 0, b_o, 0, M);
                }

                /* Fused Residual #1 (+ residual_mult) + Pre-FF RMSNorm! */
                if (ly.pre_ff) {
                    [enc setComputePipelineState:p_rms]; [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBuffer:ly.post_norm offset:0 atIndex:1]; [enc setBuffer:b_o offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                struct { uint32_t M, H; float rm, eps; uint32_t uo, hw; } arp = { M, H, residual_mult, eps, unit_off, 1u };
                [enc setComputePipelineState:p_add_rms];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1];
                [enc setBuffer:(ly.pre_ff ? ly.pre_ff : ly.post_norm) offset:0 atIndex:2];
                [enc setBuffer:b_norm offset:0 atIndex:3]; [enc setBytes:&arp length:sizeof(arp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (ly.is_moe) {
                    /* Zero-Host-Sync Single-CommandBuffer GPU-Resident Sparse MoE! */
                    uint32_t rfmt = (ly.moe_router.kind == 2) ? 1u : 0u;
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

                        if (ly.moe_kind == 4) {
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

                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; } mdp = {
                                top_k, H, ly.moe_inter, ly.moe_bits, ly.moe_gs, ly.moe_dn_wpr, 0u, gsh
                            };
                            [enc setComputePipelineState:p_moe_dn_aff];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:ly.moe_ds_b offset:0 atIndex:1]; [enc setBuffer:ly.moe_db offset:0 atIndex:2];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:3]; [enc setBuffer:b_moe_w offset:0 atIndex:4];
                            [enc setBuffer:b_act offset:0 atIndex:5]; [enc setBuffer:b_down offset:xm_off atIndex:6];
                            [enc setBytes:&mdp length:sizeof(mdp) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else {
                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; } mgp = { top_k, ly.moe_inter, H, 0u, 0u, 0u, mlp_act, 6u };
                            [enc setComputePipelineState:p_moe_gu_bf];
                            [enc setBuffer:ly.moe_gq offset:0 atIndex:0]; [enc setBuffer:ly.moe_uq offset:0 atIndex:1];
                            [enc setBuffer:b_moe_ids offset:0 atIndex:2]; [enc setBuffer:b_norm offset:xm_off atIndex:3];
                            [enc setBuffer:b_act offset:0 atIndex:4]; [enc setBytes:&mgp length:sizeof(mgp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((ly.moe_inter + 7u) / 8u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            struct { uint32_t M, N, K, bits, gs, wpr, ak, gsh; } mdp = { top_k, H, ly.moe_inter, 0u, 0u, 0u, 0u, 6u };
                            [enc setComputePipelineState:p_moe_dn_bf];
                            [enc setBuffer:ly.moe_dq offset:0 atIndex:0]; [enc setBuffer:b_moe_ids offset:0 atIndex:1];
                            [enc setBuffer:b_moe_w offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3];
                            [enc setBuffer:b_down offset:xm_off atIndex:4]; [enc setBytes:&mdp length:sizeof(mdp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                    if (routed_scaling_factor != 1.0f) {
                        struct { uint32_t n; float sc, cap; } rscp = { M * H, routed_scaling_factor, 0.0f };
                        [enc setComputePipelineState:p_lpost]; [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBytes:&rscp length:sizeof(rscp) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (ly.has_shared_expert) {
                        enc_lin(enc, ly.shared_gate, b_norm, 0, b_gate, 0, M);
                        enc_lin(enc, ly.shared_up,   b_norm, 0, b_up, 0, M);
                        struct { uint32_t n, kind; } sep = { M * ly.shared_gate.N, mlp_act };
                        [enc setComputePipelineState:p_act]; [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1]; [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBytes:&sep length:sizeof(sep) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(M * ly.shared_gate.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        enc_lin(enc, ly.shared_down, b_act, 0, b_o, 0, M);
                        struct { uint32_t n, kind; } adp = { M * H, 0u };
                        [enc setComputePipelineState:p_add_f]; [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBytes:&adp length:sizeof(adp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    const bool can_fuse = !ly.gate.bias && !ly.up.bias && !ly.gate.signs && !ly.up.signs &&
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
                    } else if (can_fuse && ly.gate.kind == 2 && (ly.gate.K & 3u) == 0u) {
                        struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, 0u, 0u, 0u, mlp_act, 6u };
                        [enc setComputePipelineState:p_fgu_bf];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.up.w offset:0 atIndex:1];
                        [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (can_fuse && ly.gate.kind == 11 && (ly.gate.K & 3u) == 0u) {
                        struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, ly.gate.bits, ly.gate.gs, 0u, mlp_act, 6u };
                        [enc setComputePipelineState:p_fgu_fp8];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1];
                        [enc setBuffer:ly.up.w offset:0 atIndex:2];   [enc setBuffer:ly.up.s offset:0 atIndex:3];
                        [enc setBuffer:b_norm offset:0 atIndex:4]; [enc setBuffer:b_act offset:0 atIndex:5]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (can_fuse && ly.gate.kind == 17 && (ly.gate.K & 7u) == 0u) {
                        struct { uint32_t M, N, K, nv, ak; float gm0, gm1; } fgp = { M, ly.gate.N, ly.gate.K, ly.gate.bits, mlp_act, ly.gate.global_mult, ly.up.global_mult };
                        [enc setComputePipelineState:p_fgu_fp4];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1];
                        [enc setBuffer:ly.up.w offset:0 atIndex:2];   [enc setBuffer:ly.up.s offset:0 atIndex:3];
                        [enc setBuffer:b_norm offset:0 atIndex:4]; [enc setBuffer:b_act offset:0 atIndex:5]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (can_fuse && ly.gate.kind == 18 && (ly.gate.K & 7u) == 0u) {
                        uint32_t gsh = ly.gate.gs ? ctz_gs(ly.gate.gs) : 6u;
                        struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, 4u, ly.gate.gs, ly.gate.wpr, mlp_act, gsh };
                        [enc setComputePipelineState:p_fgu_nf4];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1]; [enc setBuffer:ly.gate.b offset:0 atIndex:2];
                        [enc setBuffer:ly.up.w offset:0 atIndex:3];   [enc setBuffer:ly.up.s offset:0 atIndex:4];   [enc setBuffer:ly.up.b offset:0 atIndex:5];
                        [enc setBuffer:b_norm offset:0 atIndex:6]; [enc setBuffer:b_act offset:0 atIndex:7]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (can_fuse && (ly.gate.kind == 8 || ly.gate.kind == 10 || ly.gate.kind == 12)) {
                        struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, 0u, 0u, 0u, mlp_act, 6u };
                        [enc setComputePipelineState:(ly.gate.kind == 8 ? p_fgu_q4k : (ly.gate.kind == 10 ? p_fgu_q6k : p_fgu_iq4))];
                        [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.up.w offset:0 atIndex:1];
                        [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        enc_lin(enc, ly.gate, b_norm, 0, b_gate, 0, M);
                        enc_lin(enc, ly.up,   b_norm, 0, b_up, 0, M);
                        struct { uint32_t n, kind; } ep_i = { M * ly.gate.N, mlp_act };
                        [enc setComputePipelineState:p_act]; [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1]; [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBytes:&ep_i length:sizeof(ep_i) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(M * ly.gate.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    enc_lin(enc, ly.down, b_act, 0, b_down, 0, M);
                }

                if (ly.post_ff) {
                    [enc setComputePipelineState:p_rms]; [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBuffer:ly.post_ff offset:0 atIndex:1]; [enc setBuffer:b_down offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                struct { uint32_t n; float sc, cap; } sap = { M * H, residual_mult, 0.0f };
                [enc setComputePipelineState:p_add_s]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_down offset:0 atIndex:1]; [enc setBytes:&sap length:sizeof(sap) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* Final RMSNorm + LM Head on last row */
            struct { uint32_t M, H; float eps; uint32_t uo, hw; } frp = { 1u, H, eps, unit_off, 1u };
            [enc setComputePipelineState:p_rms];
            [enc setBuffer:b_x offset:(size_t)(M - 1) * H * 4 atIndex:0]; [enc setBuffer:final_norm offset:0 atIndex:1]; [enc setBuffer:b_norm offset:0 atIndex:2];
            [enc setBytes:&frp length:sizeof(frp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_lin(enc, tie ? emb : head, b_norm, 0, b_log, 0, 1u);
            if (output_mult != 1.0f || final_softcap > 0.0f) {
                struct { uint32_t n; float sc, cap; } lpp = { V, output_mult, final_softcap };
                [enc setComputePipelineState:p_lpost]; [enc setBuffer:b_log offset:0 atIndex:0]; [enc setBytes:&lpp length:sizeof(lpp) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(V, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            struct { uint32_t n, kind; } ap = { V, 0u };
            [enc setComputePipelineState:p_argmax];
            [enc setBuffer:b_log offset:0 atIndex:0]; [enc setBuffer:b_argm offset:0 atIndex:1]; [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            return *(const int32_t*)[b_argm contents];
        };

        /* Parse prompt IDs */
        std::vector<int32_t> prompt;
        const char* ps = ids_str.c_str();
        while (*ps) { char* ep = nullptr; long v = strtol(ps, &ep, 10); if (ep == ps) break; prompt.push_back((int32_t)v); ps = ep; if (*ps == ',') ++ps; }

        /* Optional macOS F_NOCACHE + O(1) Oldest-Cache Evicting SSD Prefix Cache */
        be_ssd_cache_t scache{};
        bool has_scache = false;
        uint32_t pfx_hit = 0;
        double ssd_load_ms = 0.0, ssd_save_ms = 0.0;
        uint64_t pfx_key = 0, parent_key = 0;
        size_t kv_per_d = 0, kv_per_s = 0, kv_pay_sz = 0;

        if (!ssd_cache_dir.empty() && prompt.size() > 1) {
            uint64_t b_bytes = (uint64_t)ssd_cache_mb << 20;
            if (be_ssd_cache_init(&scache, ssd_cache_dir.c_str(), b_bytes, 256u, 1u) == 0) {
                has_scache = true;
                uint64_t h0 = be_ssd_fnv1a_64(mt.c_str(), mt.size());
                pfx_key = h0 ^ be_ssd_fnv1a_64(prompt.data(), (prompt.size() - 1) * 4);
                parent_key = (prompt.size() > 4) ? (h0 ^ be_ssd_fnv1a_64(prompt.data(), ((prompt.size() - 1) / 2) * 4)) : 0ULL;
                uint32_t n_attn = 0;
                for (uint32_t li = 0; li < L; ++li) if (layers[li].kind == 0) ++n_attn;
                size_t seq_want = prompt.size() - 1;
                kv_per_d = seq_want * KVH * HD;
                kv_per_s = seq_want * KVH * gph * 4;
                kv_pay_sz = (size_t)n_attn * (2 * kv_per_d + 2 * kv_per_s);
                std::vector<uint8_t> pay(kv_pay_sz);
                size_t got_b = 0; uint32_t got_tok = 0;
                auto tl0 = std::chrono::steady_clock::now();
                if (kv_pay_sz > 0 && be_ssd_cache_get(&scache, pfx_key, pay.data(), pay.size(), &got_b, &got_tok) == 0 &&
                    got_b == kv_pay_sz && got_tok == (uint32_t)seq_want) {
                    const uint8_t *p = pay.data();
                    for (uint32_t li = 0; li < L; ++li) {
                        if (layers[li].kind != 0) continue;
                        memcpy([layers[li].k_cache contents], p, kv_per_d); p += kv_per_d;
                        memcpy([layers[li].v_cache contents], p, kv_per_d); p += kv_per_d;
                        memcpy([layers[li].k_scale contents], p, kv_per_s); p += kv_per_s;
                        memcpy([layers[li].v_scale contents], p, kv_per_s); p += kv_per_s;
                    }
                    pfx_hit = got_tok;
                    ssd_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
                }
            }
        }

        auto t_pf0 = std::chrono::steady_clock::now();
        int32_t tok = step(prompt.data() + pfx_hit, (uint32_t)(prompt.size() - pfx_hit), pfx_hit);
        double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

        if (has_scache && pfx_hit == 0 && kv_pay_sz > 0) {
            auto ts0 = std::chrono::steady_clock::now();
            std::vector<uint8_t> pay(kv_pay_sz);
            uint8_t *p = pay.data();
            for (uint32_t li = 0; li < L; ++li) {
                if (layers[li].kind != 0) continue;
                memcpy(p, [layers[li].k_cache contents], kv_per_d); p += kv_per_d;
                memcpy(p, [layers[li].v_cache contents], kv_per_d); p += kv_per_d;
                memcpy(p, [layers[li].k_scale contents], kv_per_s); p += kv_per_s;
                memcpy(p, [layers[li].v_scale contents], kv_per_s); p += kv_per_s;
            }
            (void)be_ssd_cache_put(&scache, pfx_key, parent_key, (uint32_t)(prompt.size() - 1), pay.data(), pay.size(), 0u);
            ssd_save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        }
        be_ssd_cache_stats_t sst{};
        if (has_scache) { be_ssd_cache_get_stats(&scache, &sst); be_ssd_cache_free(&scache); }

        std::vector<int32_t> out_ids; out_ids.push_back(tok);

        auto t_dec0 = std::chrono::steady_clock::now();
        uint32_t pos = (uint32_t)prompt.size();
        for (uint32_t g = 1; g < gen_n; ++g) {
            tok = step(&tok, 1u, pos++);
            out_ids.push_back(tok);
        }
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        printf("METAL_GEN prompt=%zu hit=%u gen=%u ttft=%.2fms dec=%.2f tok/s ssd_save=%.2fms ssd_load=%.2fms ssd_evict=%llu ssd_recycle=%llu\nTOKENS=",
               prompt.size(), pfx_hit, gen_n, ttft_ms, (gen_n > 1 && dec_s > 0.0) ? ((gen_n - 1) / dec_s) : 0.0,
               ssd_save_ms, ssd_load_ms, (unsigned long long)sst.evictions, (unsigned long long)sst.recycled_slabs);
        for (size_t i = 0; i < out_ids.size(); ++i) printf("%s%d", i ? "," : "", out_ids[i]);
        printf("\n");
    }
    return 0;
}
