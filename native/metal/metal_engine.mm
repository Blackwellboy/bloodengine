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

inline float scale_to_f32(uint16_t raw, uint is_f16) {
    return is_f16 ? fp16_to_f32(raw) : bf16_to_f32(raw);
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

struct EmbedAffineP { uint M; uint H; uint bits; uint gs; uint wpr; uint is_f16; };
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
    float sc = scale_to_f32(scales[tok * gpr + g], p.is_f16);
    float bi = scale_to_f32(biases[tok * gpr + g], p.is_f16);
    out[ulong(m) * p.H + c] = fma(float(q), sc, bi);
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

/* 3. RoPE (NeoX + YaRN + Partial) */
struct RopeP { uint M; uint nh; uint hd; uint rdim; uint start_pos; float theta; float scale; };
kernel void be_m_rope(
    device float *x [[buffer(0)]],
    constant RopeP &p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M || p.theta <= 0.0f) return;
    uint half_r = p.rdim >> 1u;
    uint pos = p.start_pos + m;
    device float *xp = x + (ulong(m) * p.nh + h) * p.hd;
    for (uint pr = tid; pr < half_r; pr += 64u) {
        float inv_f = pow(p.theta, -float(2u * pr) / float(p.rdim));
        float ang = (float(pos) / p.scale) * inv_f;
        float c = cos(ang), s = sin(ang);
        float x0 = xp[pr], x1 = xp[pr + half_r];
        xp[pr] = x0 * c - x1 * s;
        xp[pr + half_r] = x0 * s + x1 * c;
    }
}

/* 4. MLX-style qmv_fast Vectorized Linear QMVs (BF16, F16, F32, JANG Affine 2..8b, GGUF Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K)
 *    + Branchless 5-bit/6-bit Factored Unpackers + 2-SG 4-Row Activation Reuse + GPU Argmax! */
struct GemvP { uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint act_kind; uint gs_shift; };
/* act_kind bit 7 (0x80) encodes F16 affine scales/biases vs BF16 (0x00) */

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

kernel void be_m_gemv_bf16(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    device const uint16_t *wr = w + ulong(row) * p.K;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const ushort4 *w4 = (device const ushort4 *)wr;
        device const float4 *x4 = (device const float4 *)xr;
        for (uint c = lane; c < k4; c += 32u) {
            ushort4 v = w4[c];
            float4 wf = float4(bf16_to_f32(v.x), bf16_to_f32(v.y), bf16_to_f32(v.z), bf16_to_f32(v.w));
            acc += dot(wf, x4[c]);
        }
    } else {
        for (uint c = lane; c < p.K; c += 32u) acc = fma(bf16_to_f32(wr[c]), xr[c], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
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
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    device const half *wr = w + ulong(row) * p.K;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;
    if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const half4 *w4 = (device const half4 *)wr;
        device const float4 *x4 = (device const float4 *)xr;
        for (uint c = lane; c < k4; c += 32u) acc += dot(float4(w4[c]), x4[c]);
    } else {
        for (uint c = lane; c < p.K; c += 32u) acc = fma(float(wr[c]), xr[c], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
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

    uint is_f16 = (p.act_kind >> 7u) & 1u;
    if (p.bits == 4u) {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            for (uint r = 0u; r < 4u; ++r) {
                uint2 w2 = ((device const uint2 *)wr[r])[ig];
                acc[r] += qdot_aff4_16(w2, xv, sx, scale_to_f32(sr[r][g], is_f16), scale_to_f32(br[r][g], is_f16));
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
                acc[r] += qdot_aff6_16(p3[0], p3[1], p3[2], xv, sx, scale_to_f32(sr[r][g], is_f16), scale_to_f32(br[r][g], is_f16));
            }
        }
    } else if (p.bits == 8u) {
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u, g = c0 >> p.gs_shift;
            float4 xv[4];
            float sx = load_x16_sum(xr, c0, xv);
            for (uint r = 0u; r < 4u; ++r) {
                uint4 w4 = ((device const uint4 *)wr[r])[ig];
                acc[r] += qdot_aff8_16(w4, xv, sx, scale_to_f32(sr[r][g], is_f16), scale_to_f32(br[r][g], is_f16));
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
    uint is_f16 = (p.act_kind >> 7u) & 1u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint ig = lane; ig < n32; ig += 32u) {
        uint c0 = ig << 5u, g = c0 >> p.gs_shift;
        float4 xv[8];
        float sx = load_x32_sum(xr, c0, xv);
        uint o = ig * 5u;
        a0 += qdot_aff5_32(w0[o], w0[o+1], w0[o+2], w0[o+3], w0[o+4], xv, sx, scale_to_f32(s0[g], is_f16), scale_to_f32(b0[g], is_f16));
        a1 += qdot_aff5_32(w1[o], w1[o+1], w1[o+2], w1[o+3], w1[o+4], xv, sx, scale_to_f32(s1[g], is_f16), scale_to_f32(b1[g], is_f16));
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

/* Native GGUF Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K Metal QMVs + Bias + ShortConv + GDN! */
struct MtlGgufQ40 { uint16_t d; uint8_t qs[16]; };
struct MtlGgufQ50 { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct MtlGgufQ80 { uint16_t d; int8_t qs[32]; };
struct MtlGgufQ4K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct MtlGgufQ5K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct MtlGgufQ6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };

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

struct SdpaP { uint M; uint start_pos; uint qh; uint kvh; uint hd; float scale; float softcap; uint window; };
kernel void be_m_sdpa_q8(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant SdpaP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint qh = tgid.x, m = tgid.y;
    if (qh >= p.qh || m >= p.M) return;
    uint seq = p.start_pos + m + 1u;
    uint t0 = (p.window > 0u && seq > p.window) ? (seq - p.window) : 0u;
    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    device const float *qp = q + (ulong(m) * p.qh + qh) * p.hd;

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
    device float *op = out + (ulong(m) * p.qh + qh) * p.hd;
    for (uint g = 0; g < 8u; g++) {
        if (g < gph) op[g * 32u + lane] = acc[g] * inv_l;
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

static id<MTLBuffer> load_vec_f32_mtl(id<MTLDevice> dev, const std::unordered_map<std::string, TensorInfo>& ts, const std::string& name, uint64_t& tot_bytes) {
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
    tot_bytes += n * 4;
    return buf;
}

struct MetalMatrix {
    /* 1=F32, 2=BF16, 3=F16, 4=JANG_AFFINE, 5=GGUF_Q4_0, 6=GGUF_Q5_0, 7=GGUF_Q8_0, 8=GGUF_Q4_K, 9=GGUF_Q5_K, 10=GGUF_Q6_K */
    uint32_t kind = 0;
    uint32_t N = 0, K = 0, bits = 0, gs = 0, wpr = 0;
    bool scales_f16 = false;
    id<MTLBuffer> w = nil, s = nil, b = nil, bias = nil;
};

static bool load_mtl_matrix(id<MTLDevice> dev, const std::unordered_map<std::string, TensorInfo>& ts, const std::string& pref, uint32_t N, uint32_t K, MetalMatrix& out, uint64_t& tot) {
    out.N = N; out.K = K;
    if (ts.count(pref + ".scales") && ts.count(pref + ".biases") && ts.count(pref + ".weight")) {
        const auto& tw = ts.at(pref + ".weight");
        const auto& ts_ = ts.at(pref + ".scales");
        const auto& tb = ts.at(pref + ".biases");
        out.kind = 4;
        out.wpr = (uint32_t)tw.shape[1];
        out.bits = (out.wpr * 32u) / K;
        out.gs = K / (uint32_t)ts_.shape[1];
        out.scales_f16 = (ts_.dtype == "F16");
        out.w = load_mtl_buf_nocache(dev, tw, tot);
        out.s = load_mtl_buf_nocache(dev, ts_, tot);
        out.b = load_mtl_buf_nocache(dev, tb, tot);
        if (ts.count(pref + ".bias")) out.bias = load_vec_f32_mtl(dev, ts, pref + ".bias", tot);
        return out.w != nil && out.s != nil && out.b != nil;
    }
    std::string wn = ts.count(pref + ".weight") ? (pref + ".weight") : pref;
    auto it = ts.find(wn);
    if (it == ts.end()) return false;
    const auto& tw = it->second;
    if (tw.dtype == "GGUF_Q4_0") out.kind = 5;
    else if (tw.dtype == "GGUF_Q5_0") out.kind = 6;
    else if (tw.dtype == "GGUF_Q8_0") out.kind = 7;
    else if (tw.dtype == "GGUF_Q4_K") out.kind = 8;
    else if (tw.dtype == "GGUF_Q5_K") out.kind = 9;
    else if (tw.dtype == "GGUF_Q6_K") out.kind = 10;
    else out.kind = (tw.dtype == "F32") ? 1 : ((tw.dtype == "BF16") ? 2 : 3);
    out.w = load_mtl_buf_nocache(dev, tw, tot);
    if (ts.count(pref + ".bias")) out.bias = load_vec_f32_mtl(dev, ts, pref + ".bias", tot);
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
    uint32_t kind = 0; /* 0=ATTN, 1=GDN, 2=SHORTCONV */
    bool fused_q_gate = false;
    id<MTLBuffer> in_norm = nil, post_norm = nil, pre_ff = nil, post_ff = nil, q_norm = nil, k_norm = nil;
    MetalMatrix q, k, v, o, gate, up, down;
    MetalMatrix sc_in, sc_out, gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_out;
    id<MTLBuffer> sc_w = nil, sc_st = nil;
    id<MTLBuffer> gdn_cw = nil, gdn_alog = nil, gdn_dtb = nil, gdn_nw = nil, gdn_cst = nil, gdn_sst = nil;
    uint32_t sc_k = 3, gdn_hk = 0, gdn_hv = 0, gdn_dk = 0, gdn_dv = 0, gdn_ck = 4;
    id<MTLBuffer> k_cache = nil, v_cache = nil, k_scale = nil, v_scale = nil;
    float rope_theta = 10000.0f;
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
        float eps = 1e-5f, theta = 10000.0f, local_theta = 10000.0f, emb_scale = 1.0f;
        uint32_t unit_off = 0, mlp_act = 0;
        bool tie = false, is_gemma = false;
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
                else if (r.gt == 6) { ti.dtype = "GGUF_Q5_0"; ti.len = (ne / 32) * 22; }
                else if (r.gt == 8) { ti.dtype = "GGUF_Q8_0"; ti.len = (ne / 32) * 34; }
                else if (r.gt == 12) { ti.dtype = "GGUF_Q4_K"; ti.len = (ne / 256) * 144; }
                else if (r.gt == 13) { ti.dtype = "GGUF_Q5_K"; ti.len = (ne / 256) * 176; }
                else if (r.gt == 14) { ti.dtype = "GGUF_Q6_K"; ti.len = (ne / 256) * 210; }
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
                std::vector<uint8_t> rbuf(et.len);
                g_mtl_fds.read_at(et.file, et.off, rbuf.data(), et.len);
                id<MTLBuffer> eb = [dev newBufferWithLength:(size_t)V * H * 4 options:MTLResourceStorageModeShared];
                float* ef = (float*)[eb contents];
                if (et.dtype == "GGUF_Q4_0" || et.dtype == "GGUF_Q5_0" || et.dtype == "GGUF_Q8_0") {
                    uint32_t bpr = H / 32u;
                    for (uint32_t r = 0; r < V; ++r) for (uint32_t b = 0; b < bpr; ++b) {
                        size_t dst0 = (size_t)r * H + b * 32u;
                        if (et.dtype == "GGUF_Q4_0") {
                            const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 18;
                            __fp16 dh; memcpy(&dh, p, 2); float sc = (float)dh;
                            for (uint32_t j = 0; j < 16; ++j) {
                                ef[dst0 + j] = ((int)(p[2 + j] & 15u) - 8) * sc;
                                ef[dst0 + j + 16] = ((int)(p[2 + j] >> 4u) - 8) * sc;
                            }
                        } else if (et.dtype == "GGUF_Q5_0") {
                            const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 22;
                            __fp16 dh; memcpy(&dh, p, 2); float sc = (float)dh;
                            uint32_t qh = 0; memcpy(&qh, p + 2, 4);
                            for (uint32_t j = 0; j < 16; ++j) {
                                uint32_t lo = (p[6 + j] & 15u) | (((qh >> j) & 1u) << 4u);
                                uint32_t hi = (p[6 + j] >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
                                ef[dst0 + j] = ((int)lo - 16) * sc;
                                ef[dst0 + j + 16] = ((int)hi - 16) * sc;
                            }
                        } else {
                            const uint8_t* p = rbuf.data() + ((size_t)r * bpr + b) * 34;
                            __fp16 dh; memcpy(&dh, p, 2); float sc = (float)dh;
                            const int8_t* qs = (const int8_t*)(p + 2);
                            for (uint32_t j = 0; j < 32; ++j) ef[dst0 + j] = qs[j] * sc;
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
            eps = (float)cfg->f64("rms_norm_eps", cfg->f64("norm_eps", 1e-5));
            theta = (float)cfg->f64("rope_theta", 10000.0);
            float prf = (float)cfg->f64("partial_rotary_factor", 1.0);
            if (const JVal* rp = cfg->get("rope_parameters")) {
                theta = (float)rp->f64("rope_theta", theta);
                prf = (float)rp->f64("partial_rotary_factor", prf);
            }
            rope_dim = (uint32_t)llround((double)HD * (double)prf);
            if (rope_dim == 0 || rope_dim > HD) rope_dim = HD;
            local_theta = (float)cfg->f64("rope_local_base_freq", 10000.0);
            swa_win = (uint32_t)cfg->i64("sliding_window", 0);
            const JVal* lt_arr = cfg->get("layer_types");
            tie = cfg->boolean("tie_word_embeddings", rcfg.boolean("tie_word_embeddings", false));
            is_gemma = (mt == "gemma2" || mt == "gemma3" || mt == "gemma3_text");
            bool is_qwen35 = (mt == "qwen3_5" || mt == "qwen3_5_text" || mt == "qwen3_5_moe");
            emb_scale = is_gemma ? sqrtf((float)H) : 1.0f;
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

            std::string mpref = ts.count("model.language_model.embed_tokens.weight") ? "model.language_model."
                              : (ts.count("language_model.embed_tokens.weight") ? "language_model." : "model.");
            if (ts.count(mpref + "layers.0.feed_forward.w1.weight")) {
                I = (uint32_t)ts.at(mpref + "layers.0.feed_forward.w1.weight").shape[0];
            }
            load_mtl_matrix(dev, ts, mpref + "embed_tokens", V, H, emb, tot_bytes);
            final_norm = load_vec_f32_mtl(dev, ts, mpref + "norm.weight", tot_bytes);
            if (!final_norm) final_norm = load_vec_f32_mtl(dev, ts, mpref + "embedding_norm.weight", tot_bytes);
            if (!tie && ts.count("lm_head.weight")) load_mtl_matrix(dev, ts, "lm_head", V, H, head, tot_bytes);
            else tie = true;

            gph = HD >> 5u;
            layers.resize(L);
            for (uint32_t li = 0; li < L; ++li) {
                auto& ly = layers[li];
                ly.rope_theta = theta;
                std::string ltype = (lt_arr && li < lt_arr->arr.size()) ? lt_arr->arr[li].str : "";
                std::string lp = mpref + "layers." + std::to_string(li);
                if (ltype == "conv" || ts.count(lp + ".conv.in_proj.weight")) ly.kind = 2;
                else if (ltype == "linear_attention" || ts.count(lp + ".linear_attn.in_proj_qkv.weight")) ly.kind = 1;
                else if (ltype == "sliding_attention" || (is_gemma && ltype.empty() && ((li + 1u) % 6u != 0u))) {
                    ly.window = swa_win;
                    if (is_gemma) ly.rope_theta = local_theta;
                }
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
                } else {
                    ly.q_norm = load_vec_f32_mtl(dev, ts, lp + ".self_attn.q_norm.weight", tot_bytes);
                    if (!ly.q_norm) ly.q_norm = load_vec_f32_mtl(dev, ts, lp + ".self_attn.q_layernorm.weight", tot_bytes);
                    ly.k_norm = load_vec_f32_mtl(dev, ts, lp + ".self_attn.k_norm.weight", tot_bytes);
                    if (!ly.k_norm) ly.k_norm = load_vec_f32_mtl(dev, ts, lp + ".self_attn.k_layernorm.weight", tot_bytes);
                    auto qit = ts.find(lp + ".self_attn.q_proj.weight");
                    uint32_t q_rows = (qit != ts.end() && !qit->second.shape.empty()) ? (uint32_t)qit->second.shape[0] : (QH * HD);
                    if (q_rows == 2u * QH * HD) ly.fused_q_gate = true;
                    load_mtl_matrix(dev, ts, lp + ".self_attn.q_proj", q_rows, H, ly.q, tot_bytes);
                    load_mtl_matrix(dev, ts, lp + ".self_attn.k_proj", KVH * HD, H, ly.k, tot_bytes);
                    load_mtl_matrix(dev, ts, lp + ".self_attn.v_proj", KVH * HD, H, ly.v, tot_bytes);
                    std::string oname = ts.count(lp + ".self_attn.o_proj.weight") ? (lp + ".self_attn.o_proj") : (lp + ".self_attn.out_proj");
                    load_mtl_matrix(dev, ts, oname, H, QH * HD, ly.o, tot_bytes);
                    size_t kv_el = (size_t)max_seq * KVH * HD, kv_gr = (size_t)max_seq * KVH * gph;
                    ly.k_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                    ly.v_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
                    ly.k_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                    ly.v_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
                    kv_bytes += 2 * (kv_el + kv_gr * 4);
                }
                std::string mp = ts.count(lp + ".feed_forward.w1.weight") ? (lp + ".feed_forward") : (lp + ".mlp");
                std::string gn = ts.count(mp + ".w1.weight") ? (mp + ".w1") : (mp + ".gate_proj");
                std::string un = ts.count(mp + ".w3.weight") ? (mp + ".w3") : (mp + ".up_proj");
                std::string dn = ts.count(mp + ".w2.weight") ? (mp + ".w2") : (mp + ".down_proj");
                load_mtl_matrix(dev, ts, gn, I, H, ly.gate, tot_bytes);
                load_mtl_matrix(dev, ts, un, I, H, ly.up, tot_bytes);
                load_mtl_matrix(dev, ts, dn, H, I, ly.down, tot_bytes);
            }
        }
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
        printf("METAL_LOADED device=%s arch=%s L=%u H=%u I=%u Q/KV=%u/%u HD=%u V=%u kv=Q8_0_INT8 wt=%.2fGB kv=%.1fMB load=%.1fms\n",
               [[dev name] UTF8String], mt.c_str(), L, H, I, QH, KVH, HD, V,
               (double)tot_bytes / (1024.0 * 1024.0 * 1024.0), (double)kv_bytes / (1024.0 * 1024.0), load_ms);

        /* Pipelines */
        id<MTLComputePipelineState> p_emb_d = mk("be_m_embed_dense"), p_emb_a = mk("be_m_embed_affine");
        id<MTLComputePipelineState> p_rms = mk("be_m_rmsnorm"), p_hrms = mk("be_m_head_rmsnorm"), p_rope = mk("be_m_rope");
        id<MTLComputePipelineState> p_gbf = mk("be_m_gemv_bf16"), p_gf16 = mk("be_m_gemv_f16"), p_gf32 = mk("be_m_gemv_f32");
        id<MTLComputePipelineState> p_gaff = mk("be_m_gemv_jang_affine"), p_qmv4r = mk("be_m_qmv_fast_4r"), p_qmv5_2r = mk("be_m_qmv_fast_5b_2r");
        id<MTLComputePipelineState> p_gq40 = mk("be_m_gemv_gguf_q4_0"), p_gq50 = mk("be_m_gemv_gguf_q5_0"), p_gq80 = mk("be_m_gemv_gguf_q8_0");
        id<MTLComputePipelineState> p_gq4k = mk("be_m_gemv_gguf_q4_k"), p_gq5k = mk("be_m_gemv_gguf_q5_k"), p_gq6k = mk("be_m_gemv_gguf_q6_k");
        id<MTLComputePipelineState> p_bias = mk("be_m_add_bias_rows"), p_sqg = mk("be_m_split_q_gate"), p_smul = mk("be_m_sigmoid_mul");
        id<MTLComputePipelineState> p_sc = mk("be_m_shortconv_rows"), p_c1d = mk("be_m_conv1d_silu"), p_gdn = mk("be_m_gdn_step");
        id<MTLComputePipelineState> p_fgu_aff = mk("be_m_fused_gate_up_act_affine"), p_fgu_bf = mk("be_m_fused_gate_up_act_bf16");
        id<MTLComputePipelineState> p_kva = mk("be_m_kv_append_q8"), p_sdpa = mk("be_m_sdpa_q8");
        id<MTLComputePipelineState> p_add = mk("be_m_add_f32"), p_act = mk("be_m_mlp_act"), p_argmax = mk("be_m_argmax_f32");

        /* Scratch buffers */
        uint32_t max_m = 64;
        uint32_t max_q = std::max(std::max(QH * HD * 2u, 3u * H), 8192u);
        id<MTLBuffer> b_ids  = [dev newBufferWithLength:max_m * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_argm = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x    = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_norm = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q    = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k    = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v    = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ag   = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_attn = [dev newBufferWithLength:(size_t)max_m * max_q * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o    = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gate = [dev newBufferWithLength:(size_t)max_m * I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up   = [dev newBufferWithLength:(size_t)max_m * I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_act  = [dev newBufferWithLength:(size_t)max_m * I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_down = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_log  = [dev newBufferWithLength:(size_t)V * 4 options:MTLResourceStorageModeShared];

        auto ctz_gs = [](uint32_t gs) -> uint32_t {
            uint32_t s = 0; while ((gs >> s) > 1u) ++s; return s;
        };

        auto enc_lin = [&](id<MTLComputeCommandEncoder> enc, const MetalMatrix& w, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t M) {
            uint32_t gsh = w.gs ? ctz_gs(w.gs) : 6u;
            uint32_t ak = w.scales_f16 ? 0x80u : 0u;
            struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } gp = { M, w.N, w.K, w.bits, w.gs, w.wpr, ak, gsh };
            if (w.kind == 4 && (w.bits == 4u || w.bits == 6u || w.bits == 8u) && (w.K & 15u) == 0u && (w.gs & 15u) == 0u) {
                [enc setComputePipelineState:p_qmv4r];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (w.kind == 4 && w.bits == 5u && (w.K & 31u) == 0u && (w.gs & 31u) == 0u) {
                [enc setComputePipelineState:p_qmv5_2r];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (w.kind == 4) {
                [enc setComputePipelineState:p_gaff];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                id<MTLComputePipelineState> pl = p_gbf;
                if (w.kind == 1) pl = p_gf32;
                else if (w.kind == 2) pl = p_gbf;
                else if (w.kind == 3) pl = p_gf16;
                else if (w.kind == 5) pl = p_gq40;
                else if (w.kind == 6) pl = p_gq50;
                else if (w.kind == 7) pl = p_gq80;
                else if (w.kind == 8) pl = p_gq4k;
                else if (w.kind == 9) pl = p_gq5k;
                else if (w.kind == 10) pl = p_gq6k;
                [enc setComputePipelineState:pl];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (w.bias) {
                struct { uint32_t M, N; } bp = { M, w.N };
                [enc setComputePipelineState:p_bias];
                [enc setBuffer:y offset:0 atIndex:0]; [enc setBuffer:w.bias offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * w.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };

        auto step = [&](const int32_t* toks, uint32_t M, uint32_t start_pos) -> int32_t {
            memcpy([b_ids contents], toks, M * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (emb.kind == 4) {
                struct { uint32_t M, H, bits, gs, wpr, is_f16; } ep = { M, H, emb.bits, emb.gs, emb.wpr, emb.scales_f16 ? 1u : 0u };
                [enc setComputePipelineState:p_emb_a];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:emb.s offset:0 atIndex:1]; [enc setBuffer:emb.b offset:0 atIndex:2];
                [enc setBuffer:b_ids offset:0 atIndex:3]; [enc setBuffer:b_x offset:0 atIndex:4]; [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t dt = (emb.kind == 1) ? 0 : ((emb.kind == 2) ? 1 : 2);
                struct { uint32_t M, H, dtype; float scale; } ep = { M, H, dt, emb_scale };
                [enc setComputePipelineState:p_emb_d];
                [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:b_ids offset:0 atIndex:1]; [enc setBuffer:b_x offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            for (uint32_t li = 0; li < L; ++li) {
                auto& ly = layers[li];
                struct { uint32_t M, H; float eps; uint32_t uo, hw; } rp = { M, H, eps, unit_off, 1u };
                [enc setComputePipelineState:p_rms];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:ly.in_norm offset:0 atIndex:1]; [enc setBuffer:b_norm offset:0 atIndex:2];
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (ly.kind == 2) {
                    enc_lin(enc, ly.sc_in, b_norm, b_q, M);
                    struct { uint32_t M, H, K; } scp = { M, H, ly.sc_k };
                    [enc setComputePipelineState:p_sc];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.sc_w offset:0 atIndex:1];
                    [enc setBuffer:ly.sc_st offset:0 atIndex:2]; [enc setBuffer:b_attn offset:0 atIndex:3];
                    [enc setBytes:&scp length:sizeof(scp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_lin(enc, ly.sc_out, b_attn, b_o, M);
                } else if (ly.kind == 1) {
                    uint32_t cdim = ly.gdn_hk * ly.gdn_dk * 2u + ly.gdn_hv * ly.gdn_dv;
                    enc_lin(enc, ly.gdn_qkv, b_norm, b_q, M);
                    enc_lin(enc, ly.gdn_z,   b_norm, b_ag, M);
                    enc_lin(enc, ly.gdn_a,   b_norm, b_k, M);
                    enc_lin(enc, ly.gdn_b,   b_norm, b_v, M);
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
                    enc_lin(enc, ly.gdn_out, b_attn, b_o, M);
                } else {
                    if (ly.fused_q_gate) {
                        enc_lin(enc, ly.q, b_norm, b_attn, M);
                        struct { uint32_t M, qh, hd; } sqp = { M, QH, HD };
                        [enc setComputePipelineState:p_sqg];
                        [enc setBuffer:b_attn offset:0 atIndex:0]; [enc setBuffer:b_q offset:0 atIndex:1]; [enc setBuffer:b_ag offset:0 atIndex:2];
                        [enc setBytes:&sqp length:sizeof(sqp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(M * QH * HD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        enc_lin(enc, ly.q, b_norm, b_q, M);
                    }
                    enc_lin(enc, ly.k, b_norm, b_k, M);
                    enc_lin(enc, ly.v, b_norm, b_v, M);

                    if (ly.q_norm) {
                        struct { uint32_t M, nh, hd; float eps; uint32_t uo, hw; } hp = { M, QH, HD, eps, unit_off, 1u };
                        [enc setComputePipelineState:p_hrms]; [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.q_norm offset:0 atIndex:1]; [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    if (ly.k_norm) {
                        struct { uint32_t M, nh, hd; float eps; uint32_t uo, hw; } hp = { M, KVH, HD, eps, unit_off, 1u };
                        [enc setComputePipelineState:p_hrms]; [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:ly.k_norm offset:0 atIndex:1]; [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(KVH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    struct { uint32_t M, nh, hd, rdim, sp; float th, sc; } rop = { M, QH, HD, rope_dim, start_pos, ly.rope_theta, 1.0f };
                    [enc setComputePipelineState:p_rope]; [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBytes:&rop length:sizeof(rop) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    rop.nh = KVH; [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBytes:&rop length:sizeof(rop) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(KVH, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    struct { uint32_t M, sp, kvh, hd, ms; } kvp = { M, start_pos, KVH, HD, max_seq };
                    [enc setComputePipelineState:p_kva];
                    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b_v offset:0 atIndex:1];
                    [enc setBuffer:ly.k_cache offset:0 atIndex:2]; [enc setBuffer:ly.k_scale offset:0 atIndex:3];
                    [enc setBuffer:ly.v_cache offset:0 atIndex:4]; [enc setBuffer:ly.v_scale offset:0 atIndex:5];
                    [enc setBytes:&kvp length:sizeof(kvp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(KVH * gph, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    struct { uint32_t M, sp, qh, kvh, hd; float sc, cap; uint32_t win; } sp = { M, start_pos, QH, KVH, HD, 1.0f / sqrtf((float)HD), 0.0f, ly.window };
                    [enc setComputePipelineState:p_sdpa];
                    [enc setBuffer:b_q offset:0 atIndex:0];
                    [enc setBuffer:ly.k_cache offset:0 atIndex:1]; [enc setBuffer:ly.k_scale offset:0 atIndex:2];
                    [enc setBuffer:ly.v_cache offset:0 atIndex:3]; [enc setBuffer:ly.v_scale offset:0 atIndex:4];
                    [enc setBuffer:b_attn offset:0 atIndex:5]; [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(QH, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (ly.fused_q_gate) {
                        struct { uint32_t n, kind; } eg = { M * QH * HD, 0u };
                        [enc setComputePipelineState:p_smul];
                        [enc setBuffer:b_attn offset:0 atIndex:0]; [enc setBuffer:b_ag offset:0 atIndex:1]; [enc setBytes:&eg length:sizeof(eg) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(M * QH * HD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    enc_lin(enc, ly.o, b_attn, b_o, M);
                }
                struct { uint32_t n, kind; } ep_h = { M * H, 0u };
                if (ly.pre_ff) {
                    [enc setComputePipelineState:p_rms]; [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBuffer:ly.post_norm offset:0 atIndex:1]; [enc setBuffer:b_o offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc setComputePipelineState:p_add]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBytes:&ep_h length:sizeof(ep_h) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_rms]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:(ly.pre_ff ? ly.pre_ff : ly.post_norm) offset:0 atIndex:1]; [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!ly.gate.bias && !ly.up.bias && ly.gate.kind == 4 && ly.up.kind == 4 && ly.gate.bits == ly.up.bits && ly.gate.gs == ly.up.gs && !ly.gate.scales_f16) {
                    uint32_t gsh = ly.gate.gs ? ctz_gs(ly.gate.gs) : 6u;
                    struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, ly.gate.bits, ly.gate.gs, ly.gate.wpr, mlp_act, gsh };
                    [enc setComputePipelineState:p_fgu_aff];
                    [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1]; [enc setBuffer:ly.gate.b offset:0 atIndex:2];
                    [enc setBuffer:ly.up.w offset:0 atIndex:3];   [enc setBuffer:ly.up.s offset:0 atIndex:4];   [enc setBuffer:ly.up.b offset:0 atIndex:5];
                    [enc setBuffer:b_norm offset:0 atIndex:6]; [enc setBuffer:b_act offset:0 atIndex:7]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (ly.gate.kind == 2 && ly.up.kind == 2 && (ly.gate.K & 3u) == 0u) {
                    struct { uint32_t M, N, K, bits, gs, wpr, act_kind, gs_shift; } fgp = { M, ly.gate.N, ly.gate.K, 0u, 0u, 0u, mlp_act, 6u };
                    [enc setComputePipelineState:p_fgu_bf];
                    [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.up.w offset:0 atIndex:1];
                    [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    enc_lin(enc, ly.gate, b_norm, b_gate, M);
                    enc_lin(enc, ly.up,   b_norm, b_up, M);
                    struct { uint32_t n, kind; } ep_i = { M * I, mlp_act };
                    [enc setComputePipelineState:p_act]; [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1]; [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBytes:&ep_i length:sizeof(ep_i) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(M * I, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                enc_lin(enc, ly.down, b_act, b_down, M);
                if (ly.post_ff) {
                    [enc setComputePipelineState:p_rms]; [enc setBuffer:b_down offset:0 atIndex:0]; [enc setBuffer:ly.post_ff offset:0 atIndex:1]; [enc setBuffer:b_down offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc setComputePipelineState:p_add]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_down offset:0 atIndex:1]; [enc setBytes:&ep_h length:sizeof(ep_h) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* Final RMSNorm + LM Head on last row */
            struct { uint32_t M, H; float eps; uint32_t uo, hw; } frp = { 1u, H, eps, unit_off, 1u };
            [enc setComputePipelineState:p_rms];
            [enc setBuffer:b_x offset:(size_t)(M - 1) * H * 4 atIndex:0]; [enc setBuffer:final_norm offset:0 atIndex:1]; [enc setBuffer:b_norm offset:0 atIndex:2];
            [enc setBytes:&frp length:sizeof(frp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_lin(enc, tie ? emb : head, b_norm, b_log, 1u);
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
                size_t seq_want = prompt.size() - 1;
                kv_per_d = seq_want * KVH * HD;
                kv_per_s = seq_want * KVH * gph * 4;
                kv_pay_sz = (size_t)L * (2 * kv_per_d + 2 * kv_per_s);
                std::vector<uint8_t> pay(kv_pay_sz);
                size_t got_b = 0; uint32_t got_tok = 0;
                auto tl0 = std::chrono::steady_clock::now();
                if (be_ssd_cache_get(&scache, pfx_key, pay.data(), pay.size(), &got_b, &got_tok) == 0 &&
                    got_b == kv_pay_sz && got_tok == (uint32_t)seq_want) {
                    const uint8_t *p = pay.data();
                    for (uint32_t li = 0; li < L; ++li) {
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
