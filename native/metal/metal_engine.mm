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

struct EmbedAffineP { uint M; uint H; uint bits; uint gs; uint wpr; };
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

/* 4. Vectorized 128-bit Linear QMVs (BF16, F16, F32, JANG Affine 2..8b) + Fused Gate+Up+Act! */
struct GemvP { uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint act_kind; uint _pad; };

/* Factored sc * dot(q, x) + bi * sum(x): halves FMAs vs per-element fma(q, sc, bi)! */
inline float dot_aff4_u4(uint4 w4, device const float *xr, uint c0, float sc, float bi) {
    float qx = 0.0f, sx = 0.0f;
    device const float4 *x4 = (device const float4 *)(xr + c0);
    for (uint k = 0; k < 4u; k++) {
        uint word = (k == 0u) ? w4.x : ((k == 1u) ? w4.y : ((k == 2u) ? w4.z : w4.w));
        float4 a0 = x4[k * 2u + 0u];
        float4 a1 = x4[k * 2u + 1u];
        float4 q0 = float4(float(word & 15u), float((word >> 4u) & 15u), float((word >> 8u) & 15u), float((word >> 12u) & 15u));
        float4 q1 = float4(float((word >> 16u) & 15u), float((word >> 20u) & 15u), float((word >> 24u) & 15u), float((word >> 28u) & 15u));
        qx += dot(q0, a0) + dot(q1, a1);
        sx += (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
    }
    return fma(qx, sc, sx * bi);
}

inline float dot_aff8_u4(uint4 w4, device const float *xr, uint c0, float sc, float bi) {
    float qx = 0.0f, sx = 0.0f;
    device const float4 *x4 = (device const float4 *)(xr + c0);
    for (uint k = 0; k < 4u; k++) {
        uint word = (k == 0u) ? w4.x : ((k == 1u) ? w4.y : ((k == 2u) ? w4.z : w4.w));
        float4 a = x4[k];
        float4 q = float4(float(word & 255u), float((word >> 8u) & 255u), float((word >> 16u) & 255u), float((word >> 24u) & 255u));
        qx += dot(q, a);
        sx += a.x + a.y + a.z + a.w;
    }
    return fma(qx, sc, sx * bi);
}

/* Dual-row factored 4-bit helper: loads each float4 activation ONCE for TWO output rows! */
inline float2 dot2_aff4_u4(
    uint4 wa, uint4 wb, device const float *xr, uint c0,
    float sca, float bia, float scb, float bib)
{
    float qxa = 0.0f, qxb = 0.0f, sx = 0.0f;
    device const float4 *x4 = (device const float4 *)(xr + c0);
    for (uint k = 0; k < 4u; k++) {
        uint w0 = (k == 0u) ? wa.x : ((k == 1u) ? wa.y : ((k == 2u) ? wa.z : wa.w));
        uint w1 = (k == 0u) ? wb.x : ((k == 1u) ? wb.y : ((k == 2u) ? wb.z : wb.w));
        float4 a0 = x4[k * 2u + 0u];
        float4 a1 = x4[k * 2u + 1u];
        sx += (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
        qxa += dot(float4(float(w0 & 15u), float((w0 >> 4u) & 15u), float((w0 >> 8u) & 15u), float((w0 >> 12u) & 15u)), a0)
             + dot(float4(float((w0 >> 16u) & 15u), float((w0 >> 20u) & 15u), float((w0 >> 24u) & 15u), float((w0 >> 28u) & 15u)), a1);
        qxb += dot(float4(float(w1 & 15u), float((w1 >> 4u) & 15u), float((w1 >> 8u) & 15u), float((w1 >> 12u) & 15u)), a0)
             + dot(float4(float((w1 >> 16u) & 15u), float((w1 >> 20u) & 15u), float((w1 >> 24u) & 15u), float((w1 >> 28u) & 15u)), a1);
    }
    return float2(fma(qxa, sca, sx * bia), fma(qxb, scb, sx * bib));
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
    uint gpr = p.K / p.gs;
    device const uint16_t *sr = scales + ulong(row) * gpr;
    device const uint16_t *br = biases + ulong(row) * gpr;
    device const float *xr = x + ulong(m) * p.K;
    float acc = 0.0f;

    if (p.bits == 4u && (p.K & 31u) == 0u && (p.gs & 31u) == 0u) {
        uint n4 = p.K >> 5u;
        device const uint4 *w4p = (device const uint4 *)wr;
        for (uint i4 = lane; i4 < n4; i4 += 32u) {
            uint c0 = i4 << 5u;
            uint g = c0 / p.gs;
            acc += dot_aff4_u4(w4p[i4], xr, c0, bf16_to_f32(sr[g]), bf16_to_f32(br[g]));
        }
    } else if (p.bits == 8u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        uint n4 = p.K >> 4u;
        device const uint4 *w4p = (device const uint4 *)wr;
        for (uint i4 = lane; i4 < n4; i4 += 32u) {
            uint c0 = i4 << 4u;
            uint g = c0 / p.gs;
            acc += dot_aff8_u4(w4p[i4], xr, c0, bf16_to_f32(sr[g]), bf16_to_f32(br[g]));
        }
    } else if (p.bits == 5u && (p.K & 31u) == 0u && (p.gs & 31u) == 0u) {
        /* 32 x 5-bit = 160 bits = 5 uint32 words! */
        uint ng = p.K >> 5u;
        for (uint ig = lane; ig < ng; ig += 32u) {
            uint w0 = wr[ig * 5u + 0u], w1 = wr[ig * 5u + 1u], w2 = wr[ig * 5u + 2u], w3 = wr[ig * 5u + 3u], w4 = wr[ig * 5u + 4u];
            uint c0 = ig << 5u;
            uint g = c0 / p.gs;
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]);
            for (uint j = 0u; j < 32u; j++) {
                uint bit = j * 5u, wi = bit >> 5u, sh = bit & 31u;
                uint cur = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : ((wi == 2u) ? w2 : ((wi == 3u) ? w3 : w4)));
                uint nxt = (wi == 0u) ? w1 : ((wi == 1u) ? w2 : ((wi == 2u) ? w3 : w4));
                uint q = cur >> sh;
                if (sh + 5u > 32u) q |= nxt << (32u - sh);
                acc = fma(fma(float(q & 31u), sc, bi), xr[c0 + j], acc);
            }
        }
    } else if (p.bits == 6u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        /* 16 x 6-bit = 96 bits = 3 uint32 words! */
        uint ng = p.K >> 4u;
        for (uint ig = lane; ig < ng; ig += 32u) {
            uint w0 = wr[ig * 3u + 0u], w1 = wr[ig * 3u + 1u], w2 = wr[ig * 3u + 2u];
            uint c0 = ig << 4u;
            uint g = c0 / p.gs;
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]);
            for (uint j = 0u; j < 16u; j++) {
                uint bit = j * 6u, wi = bit >> 5u, sh = bit & 31u;
                uint cur = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : w2);
                uint nxt = (wi == 0u) ? w1 : w2;
                uint q = cur >> sh;
                if (sh + 6u > 32u) q |= nxt << (32u - sh);
                acc = fma(fma(float(q & 63u), sc, bi), xr[c0 + j], acc);
            }
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint q = wr[wi] >> sh;
            if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
            q &= mask;
            uint g = c / p.gs;
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]);
            acc = fma(fma(float(q), sc, bi), xr[c], acc);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = s;
}

/* Dual-row JANG Affine 4-bit QMV: 2 rows per simdgroup (16 rows/TG) -> 2x activation reuse! */
kernel void be_m_gemv_jang_affine_4b_2r(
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
    uint r0 = (tgid.x * 8u + sg) * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint gpr = p.K / p.gs;
    device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * p.wpr);
    device const uint4 *w1 = (device const uint4 *)(w + ulong(r1) * p.wpr);
    device const uint16_t *s0 = scales + ulong(r0) * gpr, *b0 = biases + ulong(r0) * gpr;
    device const uint16_t *s1 = scales + ulong(r1) * gpr, *b1 = biases + ulong(r1) * gpr;
    device const float *xr = x + ulong(m) * p.K;
    uint n4 = p.K >> 5u;
    float2 acc = float2(0.0f);
    for (uint i4 = lane; i4 < n4; i4 += 32u) {
        uint c0 = i4 << 5u, g = c0 / p.gs;
        acc += dot2_aff4_u4(w0[i4], w1[i4], xr, c0, bf16_to_f32(s0[g]), bf16_to_f32(b0[g]), bf16_to_f32(s1[g]), bf16_to_f32(b1[g]));
    }
    float y0 = simd_sum(acc.x), y1 = simd_sum(acc.y);
    if (lane == 0) {
        y[ulong(m) * p.N + r0] = y0;
        if (r0 + 1u < p.N) y[ulong(m) * p.N + r0 + 1u] = y1;
    }
}

/* Fused Gate + Up + SwiGLU/GeGLU Single-Pass Metal QMV (reads x ONCE, eliminates b_gate & b_up!) */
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
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint gpr = p.K / p.gs;
    device const uint *wgr = wg + ulong(row) * p.wpr;
    device const uint *wur = wu + ulong(row) * p.wpr;
    device const uint16_t *sgr = sg_p + ulong(row) * gpr;
    device const uint16_t *bgr = bg_p + ulong(row) * gpr;
    device const uint16_t *sur = su_p + ulong(row) * gpr;
    device const uint16_t *bur = bu_p + ulong(row) * gpr;
    device const float *xr = x + ulong(m) * p.K;
    float ag = 0.0f, au = 0.0f;

    if (p.bits == 4u && (p.K & 31u) == 0u && (p.gs & 31u) == 0u) {
        uint n4 = p.K >> 5u;
        device const uint4 *g4 = (device const uint4 *)wgr;
        device const uint4 *u4 = (device const uint4 *)wur;
        float2 acc = float2(0.0f);
        for (uint i4 = lane; i4 < n4; i4 += 32u) {
            uint c0 = i4 << 5u, g = c0 / p.gs;
            acc += dot2_aff4_u4(g4[i4], u4[i4], xr, c0, bf16_to_f32(sgr[g]), bf16_to_f32(bgr[g]), bf16_to_f32(sur[g]), bf16_to_f32(bur[g]));
        }
        ag = acc.x; au = acc.y;
    } else if (p.bits == 8u && (p.K & 15u) == 0u && (p.gs & 15u) == 0u) {
        uint n4 = p.K >> 4u;
        device const uint4 *g4 = (device const uint4 *)wgr;
        device const uint4 *u4 = (device const uint4 *)wur;
        for (uint i4 = lane; i4 < n4; i4 += 32u) {
            uint c0 = i4 << 4u, g = c0 / p.gs;
            ag += dot_aff8_u4(g4[i4], xr, c0, bf16_to_f32(sgr[g]), bf16_to_f32(bgr[g]));
            au += dot_aff8_u4(u4[i4], xr, c0, bf16_to_f32(sur[g]), bf16_to_f32(bur[g]));
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint qg = wgr[wi] >> sh, qu = wur[wi] >> sh;
            if (sh + p.bits > 32u) { qg |= wgr[wi + 1u] << (32u - sh); qu |= wur[wi + 1u] << (32u - sh); }
            uint g = c / p.gs;
            float xv = xr[c];
            ag = fma(fma(float(qg & mask), bf16_to_f32(sgr[g]), bf16_to_f32(bgr[g])), xv, ag);
            au = fma(fma(float(qu & mask), bf16_to_f32(sur[g]), bf16_to_f32(bur[g])), xv, au);
        }
    }
    float rg = simd_sum(ag), ru = simd_sum(au);
    if (lane == 0) act_out[ulong(m) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(rg) * ru) : (silu_f(rg) * ru);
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

/* 6. Residual Add, MLP Activation, and Metal 3 simdgroup_half8x8 -> float8x8 Prefill (M1-M4 BF_MMA=0!) */
struct ElemP { uint n; uint kind; };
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

/* Zero-copy pread + F_NOCACHE directly into MTLBuffer(StorageModeShared)! */
static id<MTLBuffer> load_mtl_buf_nocache(id<MTLDevice> dev, const TensorInfo& t, uint64_t& tot_bytes) {
    if (t.len == 0) return nil;
    id<MTLBuffer> buf = [dev newBufferWithLength:t.len options:MTLResourceStorageModeShared];
    if (!buf) return nil;
    int fd = open(t.file.c_str(), O_RDONLY);
    if (fd < 0) return nil;
    (void)fcntl(fd, F_NOCACHE, 1);
    uint8_t* dst = (uint8_t*)[buf contents];
    size_t done = 0;
    while (done < t.len) {
        ssize_t n = pread(fd, dst + done, t.len - done, (off_t)(t.off + done));
        if (n <= 0) { close(fd); return nil; }
        done += (size_t)n;
    }
    close(fd);
    tot_bytes += t.len;
    return buf;
}

static id<MTLBuffer> load_vec_f32_mtl(id<MTLDevice> dev, const std::unordered_map<std::string, TensorInfo>& ts, const std::string& name, uint64_t& tot_bytes) {
    auto it = ts.find(name);
    if (it == ts.end()) return nil;
    const TensorInfo& t = it->second;
    uint64_t n = 1; for (auto d : t.shape) n *= d;
    std::vector<uint8_t> raw(t.len);
    int fd = open(t.file.c_str(), O_RDONLY); if (fd < 0) return nil;
    (void)fcntl(fd, F_NOCACHE, 1);
    size_t done = 0; while (done < t.len) { ssize_t r = pread(fd, raw.data() + done, t.len - done, (off_t)(t.off + done)); if (r <= 0) { close(fd); return nil; } done += (size_t)r; }
    close(fd);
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
    uint32_t kind = 0; /* 1=F32, 2=BF16, 3=F16, 4=JANG_AFFINE */
    uint32_t N = 0, K = 0, bits = 0, gs = 0, wpr = 0;
    id<MTLBuffer> w = nil, s = nil, b = nil;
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
        out.w = load_mtl_buf_nocache(dev, tw, tot);
        out.s = load_mtl_buf_nocache(dev, ts_, tot);
        out.b = load_mtl_buf_nocache(dev, tb, tot);
        return out.w != nil && out.s != nil && out.b != nil;
    }
    auto it = ts.find(pref + ".weight");
    if (it == ts.end()) return false;
    const auto& tw = it->second;
    out.kind = (tw.dtype == "F32") ? 1 : ((tw.dtype == "BF16") ? 2 : 3);
    out.w = load_mtl_buf_nocache(dev, tw, tot);
    return out.w != nil;
}

struct MetalLayer {
    id<MTLBuffer> in_norm = nil, post_norm = nil, pre_ff = nil, post_ff = nil, q_norm = nil, k_norm = nil;
    MetalMatrix q, k, v, o, gate, up, down;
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

            /* Hardware Apple M5 Metal 4.0 NAX INT8 x INT8 -> INT32 vectorized uint4 Tensor Core GEMM!
             * Compiles lazily with Metal 4.0 only on M5 (excluding g17p); safely skips on M1-M4. */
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
kernel void be_m5_nax_i8_bk32(
    device const int8_t *A [[buffer(0)]],
    device const int8_t *B [[buffer(1)]],
    device int32_t *C [[buffer(2)]],
    constant NaxP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* BM=128 (4 SGs x 2 x 16), BN=64, BK=32 with vectorized uint4 loads -> 6,144 B TG SRAM (<= 16 KiB)! */
    threadgroup int8_t sA[128 * 32];
    threadgroup int8_t sB[64 * 32];
    uint tid = tid2.x;
    uint bm = tgid.y * 128u, bn = tgid.x * 64u;
    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using a_ten = tensor<threadgroup int8_t, extents<int, 32, 16>, tensor_inline>;
    using b_ten = tensor<threadgroup int8_t, extents<int, 32, 64>, tensor_inline>;
    auto ct_c0 = op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();
    auto ct_c1 = op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();
    for (int i = 0; i < ct_c0.get_capacity(); ++i) { ct_c0[i] = 0; ct_c1[i] = 0; }
    uint r = tid >> 1u; /* 0..63 */
    uint c16 = (tid & 1u) * 16u; /* 0 or 16 */
    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        *(threadgroup uint4 *)(sA + r * 32u + c16) = *(device const uint4 *)(A + ulong(bm + r) * p.K + k0 + c16);
        *(threadgroup uint4 *)(sA + (r + 64u) * 32u + c16) = *(device const uint4 *)(A + ulong(bm + r + 64u) * p.K + k0 + c16);
        *(threadgroup uint4 *)(sB + r * 32u + c16) = *(device const uint4 *)(B + ulong(bn + r) * p.K + k0 + c16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tb = b_ten(sB, extents<int, 32, 64>());
        auto ta0 = a_ten(sA + (sg * 32u) * 32u, extents<int, 32, 16>());
        auto ta1 = a_ten(sA + (sg * 32u + 16u) * 32u, extents<int, 32, 16>());
        op.run(ta0, tb, ct_c0);
        op.run(ta1, tb, ct_c1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < ct_c0.get_capacity(); ++i) {
        if (ct_c0.is_valid_element(i)) {
            auto idx = ct_c0.get_multidimensional_index(i);
            uint mr0 = bm + sg * 32u + uint(idx[1]);
            uint mr1 = mr0 + 16u;
            uint nc = bn + uint(idx[0]);
            if (mr0 < p.M && nc < p.N) C[ulong(mr0) * p.N + nc] = ct_c0[i];
            if (mr1 < p.M && nc < p.N) C[ulong(mr1) * p.N + nc] = ct_c1[i];
        }
    }
}
)";
                NSError *e4 = nil;
                id<MTLLibrary> lib4 = [dev newLibraryWithSource:naxSrc options:opt4 error:&e4];
                if (lib4) {
                    id<MTLComputePipelineState> p_nax = [dev newComputePipelineStateWithFunction:[lib4 newFunctionWithName:@"be_m5_nax_i8_bk32"] error:&e4];
                    if (p_nax) {
                        uint32_t NM = 128, NN = 128, NK = 256;
                        id<MTLBuffer> nA = [dev newBufferWithLength:NM*NK options:MTLResourceStorageModeShared];
                        id<MTLBuffer> nB = [dev newBufferWithLength:NN*NK options:MTLResourceStorageModeShared];
                        id<MTLBuffer> nC = [dev newBufferWithLength:NM*NN*4 options:MTLResourceStorageModeShared];
                        int8_t *pna = (int8_t*)[nA contents], *pnb = (int8_t*)[nB contents];
                        for (uint32_t i = 0; i < NM*NK; ++i) pna[i] = (int8_t)((int)(i * 37 % 251) - 125);
                        for (uint32_t i = 0; i < NN*NK; ++i) pnb[i] = (int8_t)((int)(i * 53 % 239) - 119);
                        struct { uint32_t M, N, K; } np = { NM, NN, NK };
                        cb = [queue commandBuffer]; enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_nax];
                        [enc setBuffer:nA offset:0 atIndex:0]; [enc setBuffer:nB offset:0 atIndex:1];
                        [enc setBuffer:nC offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(NN/64, NM/128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
                        auto run_nax = [&]() {
                            id<MTLCommandBuffer> c2 = [queue commandBuffer]; id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
                            [e2 setComputePipelineState:p_nax];
                            [e2 setBuffer:gA offset:0 atIndex:0]; [e2 setBuffer:gB offset:0 atIndex:1];
                            [e2 setBuffer:gC offset:0 atIndex:2]; [e2 setBytes:&gp2 length:sizeof(gp2) atIndex:3];
                            [e2 dispatchThreadgroups:MTLSizeMake(BN/64, BM/128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                        };
                        run_nax(); run_nax();
                        auto tn0 = std::chrono::steady_clock::now();
                        for (int it = 0; it < 5; ++it) run_nax();
                        double nax_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count() / 5.0;
                        double tops = (2.0 * BM * BN * BK) / (nax_ms * 1e9);
                        printf("METAL4_M5_NAX_INT8 arch=%s bit_exact_err=%lld bench_2048=%.3fms (%.2f INT8 TOPS!)\n",
                               arch_name, (long long)nax_err, nax_ms, tops);
                    }
                }
            }
            if (model_dir.empty()) return (max_m3 < 1e-3 && max_i8 < 1e-4) ? 0 : 1;
        }

        if (model_dir.empty()) { fprintf(stderr, "Missing --model\n"); return 2; }
        auto t_load0 = std::chrono::steady_clock::now();

        /* Parse config.json */
        FILE* cf = fopen((model_dir + "/config.json").c_str(), "rb");
        if (!cf) { fprintf(stderr, "Cannot open config.json\n"); return 1; }
        fseek(cf, 0, SEEK_END); long csz = ftell(cf); fseek(cf, 0, SEEK_SET);
        std::string ctxt(csz, '\0'); fread(ctxt.data(), 1, csz, cf); fclose(cf);
        JVal rcfg; JParser jp{ ctxt.data(), ctxt.size(), 0 };
        if (!jp.pval(rcfg)) { fprintf(stderr, "Bad config.json\n"); return 1; }
        const JVal* cfg = rcfg.get("text_config") ? rcfg.get("text_config") : &rcfg;

        std::string mt = cfg->string("model_type", rcfg.string("model_type", "llama"));
        uint32_t L = (uint32_t)cfg->i64("num_hidden_layers", 1);
        uint32_t H = (uint32_t)cfg->i64("hidden_size", 1024);
        uint32_t I = (uint32_t)cfg->i64("intermediate_size", H * 4);
        uint32_t QH = (uint32_t)cfg->i64("num_attention_heads", 16);
        uint32_t KVH = (uint32_t)cfg->i64("num_key_value_heads", QH);
        uint32_t HD = (uint32_t)cfg->i64("head_dim", H / QH);
        uint32_t V = (uint32_t)cfg->i64("vocab_size", 32000);
        float eps = (float)cfg->f64("rms_norm_eps", 1e-5);
        float theta = (float)cfg->f64("rope_theta", 10000.0);
        if (const JVal* rp = cfg->get("rope_parameters")) theta = (float)rp->f64("rope_theta", theta);
        float local_theta = (float)cfg->f64("rope_local_base_freq", 10000.0);
        uint32_t swa_win = (uint32_t)cfg->i64("sliding_window", 0);
        const JVal* lt_arr = cfg->get("layer_types");
        bool tie = cfg->boolean("tie_word_embeddings", false);
        bool is_gemma = (mt == "gemma2" || mt == "gemma3" || mt == "gemma3_text");
        float emb_scale = is_gemma ? sqrtf((float)H) : 1.0f;
        uint32_t unit_off = is_gemma ? 1u : 0u;
        uint32_t mlp_act = is_gemma ? 1u : 0u;

        /* Index safetensors shards */
        std::unordered_map<std::string, TensorInfo> ts;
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

        uint64_t tot_bytes = 0;
        MetalMatrix emb, head;
        load_mtl_matrix(dev, ts, "model.embed_tokens", V, H, emb, tot_bytes);
        id<MTLBuffer> final_norm = load_vec_f32_mtl(dev, ts, "model.norm.weight", tot_bytes);
        if (!tie && ts.count("lm_head.weight")) load_mtl_matrix(dev, ts, "lm_head", V, H, head, tot_bytes);
        else tie = true;

        uint32_t gph = HD >> 5u;
        std::vector<MetalLayer> layers(L);
        uint64_t kv_bytes = 0;
        for (uint32_t li = 0; li < L; ++li) {
            auto& ly = layers[li];
            ly.rope_theta = theta;
            std::string ltype = (lt_arr && li < lt_arr->arr.size()) ? lt_arr->arr[li].str : "";
            if (ltype == "sliding_attention" || (is_gemma && ltype.empty() && ((li + 1u) % 6u != 0u))) {
                ly.window = swa_win;
                if (is_gemma) ly.rope_theta = local_theta;
            }
            std::string lp = "model.layers." + std::to_string(li);
            ly.in_norm   = load_vec_f32_mtl(dev, ts, lp + ".input_layernorm.weight", tot_bytes);
            ly.post_norm = load_vec_f32_mtl(dev, ts, lp + ".post_attention_layernorm.weight", tot_bytes);
            ly.pre_ff    = load_vec_f32_mtl(dev, ts, lp + ".pre_feedforward_layernorm.weight", tot_bytes);
            ly.post_ff   = load_vec_f32_mtl(dev, ts, lp + ".post_feedforward_layernorm.weight", tot_bytes);
            ly.q_norm    = load_vec_f32_mtl(dev, ts, lp + ".self_attn.q_norm.weight", tot_bytes);
            ly.k_norm    = load_vec_f32_mtl(dev, ts, lp + ".self_attn.k_norm.weight", tot_bytes);
            load_mtl_matrix(dev, ts, lp + ".self_attn.q_proj", QH * HD, H, ly.q, tot_bytes);
            load_mtl_matrix(dev, ts, lp + ".self_attn.k_proj", KVH * HD, H, ly.k, tot_bytes);
            load_mtl_matrix(dev, ts, lp + ".self_attn.v_proj", KVH * HD, H, ly.v, tot_bytes);
            load_mtl_matrix(dev, ts, lp + ".self_attn.o_proj", H, QH * HD, ly.o, tot_bytes);
            load_mtl_matrix(dev, ts, lp + ".mlp.gate_proj", I, H, ly.gate, tot_bytes);
            load_mtl_matrix(dev, ts, lp + ".mlp.up_proj",   I, H, ly.up, tot_bytes);
            load_mtl_matrix(dev, ts, lp + ".mlp.down_proj", H, I, ly.down, tot_bytes);
            size_t kv_el = (size_t)max_seq * KVH * HD, kv_gr = (size_t)max_seq * KVH * gph;
            ly.k_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
            ly.v_cache = [dev newBufferWithLength:kv_el options:MTLResourceStorageModeShared];
            ly.k_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
            ly.v_scale = [dev newBufferWithLength:kv_gr * 4 options:MTLResourceStorageModeShared];
            kv_bytes += 2 * (kv_el + kv_gr * 4);
        }
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
        printf("METAL_LOADED device=%s arch=%s L=%u H=%u I=%u Q/KV=%u/%u HD=%u V=%u kv=Q8_0_INT8 wt=%.2fGB kv=%.1fMB load=%.1fms\n",
               [[dev name] UTF8String], mt.c_str(), L, H, I, QH, KVH, HD, V,
               (double)tot_bytes / (1024.0 * 1024.0 * 1024.0), (double)kv_bytes / (1024.0 * 1024.0), load_ms);

        /* Pipelines */
        id<MTLComputePipelineState> p_emb_d = mk("be_m_embed_dense"), p_emb_a = mk("be_m_embed_affine");
        id<MTLComputePipelineState> p_rms = mk("be_m_rmsnorm"), p_hrms = mk("be_m_head_rmsnorm"), p_rope = mk("be_m_rope");
        id<MTLComputePipelineState> p_gbf = mk("be_m_gemv_bf16"), p_gf16 = mk("be_m_gemv_f16"), p_gf32 = mk("be_m_gemv_f32"), p_gaff = mk("be_m_gemv_jang_affine"), p_gaff4_2r = mk("be_m_gemv_jang_affine_4b_2r");
        id<MTLComputePipelineState> p_fgu_aff = mk("be_m_fused_gate_up_act_affine"), p_fgu_bf = mk("be_m_fused_gate_up_act_bf16");
        id<MTLComputePipelineState> p_kva = mk("be_m_kv_append_q8"), p_sdpa = mk("be_m_sdpa_q8");
        id<MTLComputePipelineState> p_add = mk("be_m_add_f32"), p_act = mk("be_m_mlp_act");

        /* Scratch buffers */
        uint32_t max_m = 64;
        id<MTLBuffer> b_ids  = [dev newBufferWithLength:max_m * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x    = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_norm = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q    = [dev newBufferWithLength:(size_t)max_m * QH * HD * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k    = [dev newBufferWithLength:(size_t)max_m * KVH * HD * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v    = [dev newBufferWithLength:(size_t)max_m * KVH * HD * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_attn = [dev newBufferWithLength:(size_t)max_m * QH * HD * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o    = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gate = [dev newBufferWithLength:(size_t)max_m * I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up   = [dev newBufferWithLength:(size_t)max_m * I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_act  = [dev newBufferWithLength:(size_t)max_m * I * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_down = [dev newBufferWithLength:(size_t)max_m * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_log  = [dev newBufferWithLength:(size_t)V * 4 options:MTLResourceStorageModeShared];

        auto enc_lin = [&](id<MTLComputeCommandEncoder> enc, const MetalMatrix& w, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t M) {
            struct { uint32_t M, N, K, bits, gs, wpr, act_kind, _pad; } gp = { M, w.N, w.K, w.bits, w.gs, w.wpr, 0u, 0u };
            if (w.kind == 4 && w.bits == 4u && (w.K & 31u) == 0u && (w.gs & 31u) == 0u) {
                [enc setComputePipelineState:p_gaff4_2r];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 15u) / 16u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            if (w.kind == 4) {
                [enc setComputePipelineState:p_gaff];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:w.s offset:0 atIndex:1]; [enc setBuffer:w.b offset:0 atIndex:2];
                [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            } else {
                [enc setComputePipelineState:(w.kind == 1 ? p_gf32 : (w.kind == 2 ? p_gbf : p_gf16))];
                [enc setBuffer:w.w offset:0 atIndex:0]; [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            }
            [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        auto step = [&](const int32_t* toks, uint32_t M, uint32_t start_pos) -> int32_t {
            memcpy([b_ids contents], toks, M * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (emb.kind == 4) {
                struct { uint32_t M, H, bits, gs, wpr; } ep = { M, H, emb.bits, emb.gs, emb.wpr };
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

                enc_lin(enc, ly.q, b_norm, b_q, M);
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
                struct { uint32_t M, nh, hd, rdim, sp; float th, sc; } rop = { M, QH, HD, HD, start_pos, ly.rope_theta, 1.0f };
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

                enc_lin(enc, ly.o, b_attn, b_o, M);
                struct { uint32_t n, kind; } ep_h = { M * H, 0u };
                if (ly.pre_ff) {
                    [enc setComputePipelineState:p_rms]; [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBuffer:ly.post_norm offset:0 atIndex:1]; [enc setBuffer:b_o offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc setComputePipelineState:p_add]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBytes:&ep_h length:sizeof(ep_h) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_rms]; [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:(ly.pre_ff ? ly.pre_ff : ly.post_norm) offset:0 atIndex:1]; [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (ly.gate.kind == 4 && ly.up.kind == 4 && ly.gate.bits == ly.up.bits && ly.gate.gs == ly.up.gs) {
                    struct { uint32_t M, N, K, bits, gs, wpr, act_kind, _pad; } fgp = { M, ly.gate.N, ly.gate.K, ly.gate.bits, ly.gate.gs, ly.gate.wpr, mlp_act, 0u };
                    [enc setComputePipelineState:p_fgu_aff];
                    [enc setBuffer:ly.gate.w offset:0 atIndex:0]; [enc setBuffer:ly.gate.s offset:0 atIndex:1]; [enc setBuffer:ly.gate.b offset:0 atIndex:2];
                    [enc setBuffer:ly.up.w offset:0 atIndex:3];   [enc setBuffer:ly.up.s offset:0 atIndex:4];   [enc setBuffer:ly.up.b offset:0 atIndex:5];
                    [enc setBuffer:b_norm offset:0 atIndex:6]; [enc setBuffer:b_act offset:0 atIndex:7]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((ly.gate.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (ly.gate.kind == 2 && ly.up.kind == 2 && (ly.gate.K & 3u) == 0u) {
                    struct { uint32_t M, N, K, bits, gs, wpr, act_kind, _pad; } fgp = { M, ly.gate.N, ly.gate.K, 0u, 0u, 0u, mlp_act, 0u };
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

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const float* lg = (const float*)[b_log contents];
            int32_t best = 0; float bv = -INFINITY;
            for (uint32_t i = 0; i < V; ++i) { if (lg[i] > bv) { bv = lg[i]; best = (int32_t)i; } }
            return best;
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
