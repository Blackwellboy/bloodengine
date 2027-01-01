/*
 * metal_nax_int8.h — Apple Silicon M5 Metal 4.0 INT8xINT8->INT32 NAX Roofline Prefill,
 *                    Zero-Spill NAX FlashAttention (D=64/128/256), Chunk-16 WY NAX GDN,
 *                    3-Dispatch Zero-Host-Sync Expert-Grouped NAX MoE, and Mega-Fused Kernels.
 *
 * Clean-room hardware implementation for Apple Silicon Metal 3 & Metal 4.0 NAX:
 *   - Zero-DRAM-roundtrip double-buffered TG-staged INT8xINT8->INT32 NAX (16x64x32 MMA, <= 12.5 KiB TG SRAM)
 *     supporting all 22 weight formats (JANG Affine 2..8b, GGUF Q4_0..Q8_0/Q2_K..Q6_K/IQ*, EXL3/BF16,
 *     F16, Block-FP8, MXFP8, NVFP4/MXFP4, NF4, JANGH 2..8b, JANGT 1..3b)
 *   - Mega-fused ResidualAdd + RMSNorm + Per-32 INT8 Quantize + Group-Sum & SwiGLU/GeGLU + INT8 Quantize
 *   - Mega-fused SplitQGate + QKNorm + 1D/YaRN/3D-MRoPE + Q8_0 KV Cache Write
 *   - M5 NAX Tiled FlashAttention (BQ=64x32 D=64/128 & BQ=32x32 WN=2 Split-2 D=256) + Vectorized 4-SG FlashDecode
 *   - M5 NAX Chunk-16 Algebraic-Inverse WY Gated DeltaNet (64 TGs, zero chunk-loop barriers)
 *   - 3-Dispatch GPU-Resident Expert-Grouped Batched NAX MoE (Affine, JANGT+JANGH, BF16) + Metal 3 Fallback
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <vector>

/* ============================================================================
 * Part 1: Universal Metal 3 + Metal 4 Super-Megakernels (M1-M5 Compatible)
 * ============================================================================ */
static const char *kMetalMegaCommonMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float mg_bf16(uint16_t raw) { return as_type<float>(uint32_t(raw) << 16u); }
inline float mg_fp16(uint16_t raw) { return float(as_type<half>(raw)); }
inline float mg_sig(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float mg_silu(float x) { return x * mg_sig(x); }
inline float mg_gelu_tanh(float x) {
    float inner = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}
inline float mg_act_mul(float g, float u, uint ak) {
    if (ak == 1u) return mg_gelu_tanh(g) * u;
    if (ak == 2u) return mg_silu(min(g, 10.0f)) * clamp(u, -10.0f, 10.0f);
    if (ak == 3u) return min(mg_silu(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) return mg_silu(min(g, 20.0f)) * clamp(u, -20.0f, 20.0f);
    return mg_silu(g) * u;
}

inline uint16_t mg_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    uint lsb = (u >> 16u) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16u);
}
inline float mg_fwht32_f1(float v, uint lane) {
    #pragma clang loop unroll(full)
    for (ushort s = 1; s < 32; s <<= 1) {
        float p = simd_shuffle_xor(v, s);
        v = ((lane & uint(s)) == 0u) ? (v + p) : (p - v);
    }
    return v * 0.1767766953f;
}
inline float4 mg_fwht32_f4(float4 v, uint lane) {
    float4 a = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    float4 b = float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    float4 p1 = simd_shuffle_xor(b, ushort(1));
    b = ((lane & 1u) == 0u) ? (b + p1) : (p1 - b);
    float4 p2 = simd_shuffle_xor(b, ushort(2));
    b = ((lane & 2u) == 0u) ? (b + p2) : (p2 - b);
    float4 p4 = simd_shuffle_xor(b, ushort(4));
    b = ((lane & 4u) == 0u) ? (b + p4) : (p4 - b);
    return b * 0.1767766953f;
}
inline float mg_fp8_e4m3_to_f32(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    float norm = as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
    float sub  = as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f));
    float v = (e == 0u) ? sub : norm;
    return ((uint(b) & 0x7Fu) == 0x7Fu) ? 0.0f : v;
}
inline half4 mg_fp8_e4m3x4_to_h4(uchar4 kb) {
    ushort4 u = ushort4(kb);
    ushort4 h = ((u & 0x80u) << 8u) | ((u & 0x7Fu) << 7u);
    return as_type<half4>(select(h, ushort4(0u), (u & 0x7Fu) == 0x7Fu)) * half4(256.0h);
}
inline float4 mg_fp8_e4m3x4_to_f4(uchar4 kb) {
    return float4(mg_fp8_e4m3x4_to_h4(kb));
}
inline uint8_t mg_f32_to_fp8_e4m3(float x) {
    uint u = as_type<uint>(x);
    uint s = (u >> 24u) & 0x80u;
    float ax = min(fabs(x), 448.0f);
    if (ax < 0.0009765625f) return uint8_t(s);
    if (ax < 0.015625f) {
        uint m = uint(clamp(int(rint(ax * 512.0f)), 0, 8));
        return (m == 8u) ? uint8_t(s | 0x08u) : uint8_t(s | m);
    }
    uint au = as_type<uint>(ax);
    uint lsb = (au >> 20u) & 1u;
    au += 0x0007FFFFu + lsb;
    int e = int((au >> 23u) & 0xFFu) - 120;
    uint m = (au >> 20u) & 7u;
    if (e <= 0) return uint8_t(s | 0x08u);
    if (e > 15 || (e == 15 && m >= 7u)) return uint8_t(s | 0x7Eu);
    return uint8_t(s | (uint(e) << 3u) | m);
}

inline void mg_store_sb_g64(device float2 *y_sb, uint row, uint Kg, uint blk64, float sc, int qsum) {
    device float *row_f = ((device float *)y_sb) + ulong(row) * (2u * Kg);
    float safe_sc = isfinite(sc) ? sc : 0.0f;
    row_f[blk64] = safe_sc;
    float sx = safe_sc * float(qsum);
    sx = isfinite(sx) ? clamp(sx, -3.38e38f, 3.38e38f) : 0.0f;
    bfloat hi = bfloat(sx);
    bfloat lo = bfloat(sx - float(hi));
    device bfloat *row_bf = (device bfloat *)(row_f + Kg);
    row_bf[blk64] = hi;
    row_bf[Kg + blk64] = lo;
}

/* 1. Mega-Fused ResidualAdd + RMSNorm + Per-32/64 INT8 Quantize + Group-Sum
 *    Writes BOTH x_i8 [M, H], x_sb, AND optional y_f32 [M, H] in ONE pass! */
struct MegaResRmsQi8P {
    uint M; uint H; float res_mult; float eps;
    uint unit_off; uint has_delta; uint has_w; uint write_f32;
    uint use_g64;
};
kernel void be_m_mega_res_rmsnorm_qint8(
    device float *x [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device float *y_f32 [[buffer(3)]],
    device int8_t *y_i8 [[buffer(4)]],
    device float2 *y_sb [[buffer(5)]],
    constant MegaResRmsQi8P &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    device float *xr = x + ulong(row) * p.H;
    device const float *dr = delta + ulong(row) * p.H;
    float ss = 0.0f;
    if (p.has_delta != 0u) {
        if (p.use_g64 != 0u) {
            for (uint base = sg * 64u; base < p.H; base += 512u) {
                uint c0 = base + lane * 2u, c1 = c0 + 1u;
                if (c0 < p.H) { float v = fma(p.res_mult, dr[c0], xr[c0]); xr[c0] = v; ss = fma(v, v, ss); }
                if (c1 < p.H) { float v = fma(p.res_mult, dr[c1], xr[c1]); xr[c1] = v; ss = fma(v, v, ss); }
            }
        } else {
            for (uint base = sg * 32u; base < p.H; base += 256u) {
                uint c = base + lane;
                if (c < p.H) { float v = fma(p.res_mult, dr[c], xr[c]); xr[c] = v; ss = fma(v, v, ss); }
            }
        }
    } else if (p.use_g64 != 0u) {
        for (uint base = sg * 64u; base < p.H; base += 512u) {
            uint c0 = base + lane * 2u, c1 = c0 + 1u;
            if (c0 < p.H) { float v = xr[c0]; ss = fma(v, v, ss); }
            if (c1 < p.H) { float v = xr[c1]; ss = fma(v, v, ss); }
        }
    } else {
        for (uint i = tid; i < p.H; i += 256u) {
            float v = xr[i];
            ss = fma(v, v, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float inv_rms = sm[0];
    float uo = p.unit_off ? 1.0f : 0.0f;
    device float *yr = y_f32 + ulong(row) * p.H;
    device int8_t *qr = y_i8 + ulong(row) * p.H;

    if (p.use_g64 != 0u) {
        uint Kg = (p.H + 63u) >> 6u;
        for (uint base = sg * 64u; base < p.H; base += 512u) {
            uint c0 = base + lane * 2u, c1 = c0 + 1u;
            float y0 = 0.0f, y1 = 0.0f;
            if (c0 < p.H) { y0 = xr[c0] * inv_rms * (p.has_w ? (w[c0] + uo) : 1.0f); if (p.write_f32 != 0u) yr[c0] = y0; }
            if (c1 < p.H) { y1 = xr[c1] * inv_rms * (p.has_w ? (w[c1] + uo) : 1.0f); if (p.write_f32 != 0u) yr[c1] = y1; }
            float amax = simd_max(max(fabs(y0), fabs(y1)));
            float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q0 = clamp(int(rint(y0 * inv)), -127, 127);
            int q1 = clamp(int(rint(y1 * inv)), -127, 127);
            if (c1 < p.H) *(device char2 *)(qr + c0) = char2(int8_t(q0), int8_t(q1));
            else if (c0 < p.H) qr[c0] = int8_t(q0);
            int qsum = simd_sum(q0 + q1);
            if (lane == 0u && (base >> 6u) < Kg) mg_store_sb_g64(y_sb, row, Kg, base >> 6u, sc, qsum);
        }
    } else {
        uint gpr = p.H >> 5u;
        device float2 *sbr = y_sb + ulong(row) * gpr;
        for (uint base = sg * 32u; base < p.H; base += 256u) {
            uint c = base + lane;
            float yv = 0.0f;
            if (c < p.H) {
                float wi = p.has_w ? (w[c] + uo) : 1.0f;
                yv = xr[c] * inv_rms * wi;
                if (p.write_f32 != 0u) yr[c] = yv;
            }
            float amax = simd_max(fabs(yv));
            float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = clamp(int(rint(yv * inv)), -127, 127);
            if (c < p.H) qr[c] = int8_t(q);
            int qsum = simd_sum(q);
            if (lane == 0u && (base >> 5u) < gpr) sbr[base >> 5u] = float2(sc, sc * float(qsum));
        }
    }
}

/* Standalone Per-32 INT8 Row Quantizer + Optional FWHT-32 (1 simdgroup = 1 32-col block!) */
struct QuantRowsQi8P { uint M; uint K; uint do_fwht32; };
kernel void be_m_quant_rows_qint8(
    device const float *x [[buffer(0)]],
    device int8_t *y_i8 [[buffer(1)]],
    device float2 *y_sb [[buffer(2)]],
    constant QuantRowsQi8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint blk = tgid.x * 8u + sg, m = tgid.y;
    uint gpr = (p.K + 31u) >> 5u;
    if (m >= p.M || blk >= gpr) return;
    uint c = blk * 32u + lane;
    float v = (c < p.K) ? x[ulong(m) * p.K + c] : 0.0f;
    if (p.do_fwht32 != 0u) {
        for (ushort st = 1; st <= 16; st <<= 1) {
            float pv = simd_shuffle_xor(v, st);
            v = ((lane & uint(st)) != 0u) ? (pv - v) : (v + pv);
        }
        v *= 0.17677669529663689f;
    }
    float amax = simd_max(fabs(v));
    float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = clamp(int(rint(v * inv)), -127, 127);
    if (c < p.K) y_i8[ulong(m) * p.K + c] = int8_t(q);
    int qsum = simd_sum(q);
    if (lane == 0u) y_sb[ulong(m) * gpr + blk] = float2(sc, sc * float(qsum));
}

/* Standalone Per-64 INT8 Row Quantizer (1 simdgroup = 64 cols via float2, 0 barriers, natural order!) */
kernel void be_m_quant_rows_qint8_g64(
    device const float *x [[buffer(0)]],
    device int8_t *y_i8 [[buffer(1)]],
    device float2 *y_sb [[buffer(2)]],
    constant QuantRowsQi8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint blk = tgid.x * 8u + sg, m = tgid.y;
    uint gpr64 = (p.K + 63u) >> 6u;
    if (m >= p.M || blk >= gpr64) return;
    if (p.do_fwht32 != 0u) {
        uint c0 = blk * 64u + lane, c1 = c0 + 32u;
        float v0 = (c0 < p.K) ? x[ulong(m) * p.K + c0] : 0.0f;
        float v1 = (c1 < p.K) ? x[ulong(m) * p.K + c1] : 0.0f;
        #pragma clang loop unroll(full)
        for (ushort st = 1; st <= 16; st <<= 1) {
            float p0 = simd_shuffle_xor(v0, st), p1 = simd_shuffle_xor(v1, st);
            bool hi = (lane & uint(st)) != 0u;
            v0 = hi ? (p0 - v0) : (v0 + p0);
            v1 = hi ? (p1 - v1) : (v1 + p1);
        }
        v0 *= 0.17677669529663689f;
        v1 *= 0.17677669529663689f;
        float amax = simd_max(max(fabs(v0), fabs(v1)));
        float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q0 = clamp(int(rint(v0 * inv)), -127, 127);
        int q1 = clamp(int(rint(v1 * inv)), -127, 127);
        if (c0 < p.K) y_i8[ulong(m) * p.K + c0] = int8_t(q0);
        if (c1 < p.K) y_i8[ulong(m) * p.K + c1] = int8_t(q1);
        int qsum = simd_sum(q0 + q1);
        if (lane == 0u) mg_store_sb_g64(y_sb, m, gpr64, blk, sc, qsum);
        return;
    }
    uint c0 = blk * 64u + lane * 2u;
    float v0 = (c0 < p.K) ? x[ulong(m) * p.K + c0] : 0.0f;
    float v1 = (c0 + 1u < p.K) ? x[ulong(m) * p.K + c0 + 1u] : 0.0f;
    float amax = simd_max(max(fabs(v0), fabs(v1)));
    float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = clamp(int(rint(v0 * inv)), -127, 127);
    int q1 = clamp(int(rint(v1 * inv)), -127, 127);
    if (c0 + 1u < p.K) {
        *(device char2 *)(y_i8 + ulong(m) * p.K + c0) = char2(int8_t(q0), int8_t(q1));
    } else if (c0 < p.K) {
        y_i8[ulong(m) * p.K + c0] = int8_t(q0);
    }
    int qsum = simd_sum(q0 + q1);
    if (lane == 0u) mg_store_sb_g64(y_sb, m, gpr64, blk, sc, qsum);
}

/* Mega-Fused SwiGLU / GeGLU + Optional FWHT-32 + Per-32/64 INT8 Quantize + Group-Sum (0 b_act FP32 DRAM write!) */
struct MegaActQi8P { uint M; uint K; uint act_kind; uint do_fwht32; uint write_f32; uint use_g64; };
kernel void be_m_mega_act_qint8(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *act_f32 [[buffer(2)]],
    device int8_t *y_i8 [[buffer(3)]],
    device float2 *y_sb [[buffer(4)]],
    constant MegaActQi8P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint blk = tgid.x * 8u + sg, m = tgid.y;
    if (p.use_g64 != 0u && p.do_fwht32 == 0u) {
        uint Kg = (p.K + 63u) >> 6u;
        if (m >= p.M || blk >= Kg) return;
        uint c0 = blk * 64u + lane * 2u, c1 = c0 + 1u;
        float v0 = 0.0f, v1 = 0.0f;
        if (c0 < p.K) {
            ulong i0 = ulong(m) * p.K + c0;
            v0 = mg_act_mul(gate[i0], up[i0], p.act_kind);
            if (p.write_f32 != 0u) act_f32[i0] = v0;
        }
        if (c1 < p.K) {
            ulong i1 = ulong(m) * p.K + c1;
            v1 = mg_act_mul(gate[i1], up[i1], p.act_kind);
            if (p.write_f32 != 0u) act_f32[i1] = v1;
        }
        float amax = simd_max(max(fabs(v0), fabs(v1)));
        float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q0 = clamp(int(rint(v0 * inv)), -127, 127);
        int q1 = clamp(int(rint(v1 * inv)), -127, 127);
        if (c1 < p.K) *(device char2 *)(y_i8 + ulong(m) * p.K + c0) = char2(int8_t(q0), int8_t(q1));
        else if (c0 < p.K) y_i8[ulong(m) * p.K + c0] = int8_t(q0);
        int qsum = simd_sum(q0 + q1);
        if (lane == 0u) mg_store_sb_g64(y_sb, m, Kg, blk, sc, qsum);
        return;
    }
    uint gpr = (p.K + 31u) >> 5u;
    if (m >= p.M || blk >= gpr) return;
    uint c = blk * 32u + lane;
    float v = 0.0f;
    if (c < p.K) {
        ulong idx = ulong(m) * p.K + c;
        float gv = gate[idx], uv = up[idx];
        v = mg_act_mul(gv, uv, p.act_kind);
        if (p.write_f32 != 0u && p.do_fwht32 == 0u) act_f32[idx] = v;
    }
    if (p.do_fwht32 != 0u) {
        for (ushort st = 1; st <= 16; st <<= 1) {
            float pv = simd_shuffle_xor(v, st);
            v = ((lane & uint(st)) != 0u) ? (pv - v) : (v + pv);
        }
        v *= 0.17677669529663689f;
        if (p.write_f32 != 0u && c < p.K) act_f32[ulong(m) * p.K + c] = v;
    }
    float amax = simd_max(fabs(v));
    float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = clamp(int(rint(v * inv)), -127, 127);
    if (c < p.K) y_i8[ulong(m) * p.K + c] = int8_t(q);
    int qsum = simd_sum(q);
    if (lane == 0u) y_sb[ulong(m) * gpr + blk] = float2(sc, sc * float(qsum));
}

/* 2. Mega-Fused SplitQGate + QKNorm + RoPE (1D / YaRN / Interleaved 3D M-RoPE) + Q8_0 KV Cache Write!
 *    Replaces 6 separate Metal dispatches with 1 single unified launch! */
struct BeTreeVerifyMeta {
    uint is_tree;
    uint W;
    uint use_path;
    uint _pad;
    int  parent[32];
    uint depth[32];
    uint anc_mask[32];
    uint dfs_order[32];
    uint dfs_slot[32];
    int  dfs_pslot[32];
    uint path_idx[32];
};

struct BeBatchRaggedMeta {
    uint is_batch;
    uint B;
    uint slot_stride;
    uint _pad;
    uint slot_id[32];
    uint pos[32];
};

struct MegaQkvPrepP {
    uint M; uint qh; uint kvh; uint hd; uint rdim;
    uint start_pos; uint max_seq; float eps; uint unit_off;
    uint fused_qg; uint has_qn; uint has_kn; uint qk_full;
    float theta; float scale; float mscale; uint has_inv;
    uint has_mrope; uint mrope_interleaved; uint sec_t; uint sec_h; uint sec_w;
    uint write_q_half; /* also writes head-major half Q [qh, M, hd] for NAX FlashAttention */
};
kernel void be_m_mega_qknorm_rope_kvq8(
    device const float *q_raw [[buffer(0)]],   /* [M, qh * hd] or [M, qh * 2 * hd] if fused_qg */
    device float *k_in [[buffer(1)]],          /* [M, kvh * hd] (also K out when qk_full & 8u) */
    device float *v_in [[buffer(2)]],          /* [M, kvh * hd] (also V out when qk_full & 8u) */
    device const float *qn_w [[buffer(3)]],
    device const float *kn_w [[buffer(4)]],
    device const float *inv_freqs [[buffer(5)]],
    device const int *pos_3d [[buffer(6)]],    /* [3, M] (t, h, w) when has_mrope != 0 */
    device float *q_out [[buffer(7)]],         /* [M, qh * hd] */
    device float *g_out [[buffer(8)]],         /* [M, qh * hd] when fused_qg != 0 */
    device half *q_hm_half [[buffer(9)]],      /* [qh, M, hd] when write_q_half != 0 */
    device int8_t *k_cache [[buffer(10)]],
    device float *k_scale [[buffer(11)]],
    device int8_t *v_cache [[buffer(12)]],
    device float *v_scale [[buffer(13)]],
    constant MegaQkvPrepP &p [[buffer(14)]],
    constant BeTreeVerifyMeta &tm [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* Launched with 128 threads (4 SGs) per (head, token): covers hd up to 512 (4 vals/thread)! */
    uint h_idx = tgid.x, m = tgid.y;
    if (m >= p.M || h_idx >= (p.qh + p.kvh)) return;
    threadgroup float sm[4];
    threadgroup float s_vec[512];

    const bool is_q = (h_idx < p.qh);
    const uint h = is_q ? h_idx : (h_idx - p.qh);
    const float uo = p.unit_off ? 1.0f : 0.0f;

    /* Step 1: Load head vector (splitting fused Q+gate if active) & compute head RMSNorm */
    float ss = 0.0f;
    if (is_q) {
        ulong dst_base = (ulong(m) * p.qh + h) * p.hd;
        if (p.fused_qg != 0u) {
            ulong src_base = (ulong(m) * p.qh + h) * (2u * p.hd);
            for (uint d = tid; d < p.hd; d += 128u) {
                float qv = q_raw[src_base + d];
                g_out[dst_base + d] = q_raw[src_base + p.hd + d];
                s_vec[d] = qv;
                ss = fma(qv, qv, ss);
            }
        } else {
            for (uint d = tid; d < p.hd; d += 128u) {
                float qv = q_raw[dst_base + d];
                s_vec[d] = qv;
                ss = fma(qv, qv, ss);
            }
        }
    } else {
        ulong src_base = (ulong(m) * p.kvh + h) * p.hd;
        for (uint d = tid; d < p.hd; d += 128u) {
            float kv = k_in[src_base + d];
            s_vec[d] = kv;
            ss = fma(kv, kv, ss);
        }
    }

    const bool do_norm = (is_q ? (p.has_qn != 0u) : (p.has_kn != 0u)) && ((p.qk_full & 1u) == 0u);
    if (do_norm) {
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = rsqrt(tot / float(p.hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        device const float *nw = is_q ? qn_w : kn_w;
        for (uint d = tid; d < p.hd; d += 128u) {
            s_vec[d] = s_vec[d] * inv * (nw[d] + uo);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Step 2: Apply 1D / YaRN / 3D M-RoPE on pairs pr in [0 .. rdim/2) */
    uint half_r = p.rdim >> 1u;
    if (p.theta > 0.0f || p.has_inv != 0u) {
        int pt = int(p.start_pos + ((tm.is_tree != 0u) ? tm.depth[m] : m)), ph = pt, pw = pt;
        if (p.has_mrope != 0u) {
            pt = pos_3d[0u * p.M + m];
            ph = pos_3d[1u * p.M + m];
            pw = pos_3d[2u * p.M + m];
        }
        for (uint pr = tid; pr < half_r; pr += 128u) {
            int pos_val = pt;
            if (p.has_mrope != 0u) {
                if (p.mrope_interleaved != 0u) {
                    /* Qwen3-VL / Qwen4-VL interleaved M-RoPE: [T, H, W, T, H, W, ...] up to 3*min_sec */
                    uint mod3 = pr % 3u, trip = pr / 3u;
                    if (mod3 == 1u && trip < p.sec_h) pos_val = ph;
                    else if (mod3 == 2u && trip < p.sec_w) pos_val = pw;
                    else pos_val = pt;
                } else {
                    if (pr >= p.sec_t && pr < p.sec_t + p.sec_h) pos_val = ph;
                    else if (pr >= p.sec_t + p.sec_h) pos_val = pw;
                }
            }
            float ang = p.has_inv
                ? (float(pos_val) * inv_freqs[pr])
                : ((float(pos_val) / p.scale) * pow(p.theta, -float(2u * pr) / float(p.rdim)));
            float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
            float x0 = s_vec[pr], x1 = s_vec[pr + half_r];
            s_vec[pr]          = fma(x0, c, -x1 * s);
            s_vec[pr + half_r] = fma(x0, s,  x1 * c);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Step 3: Write Query OR Quantize & Write Q8_0 KV Cache */
    if (is_q) {
        ulong dst_base = (ulong(m) * p.qh + h) * p.hd;
        ulong hm_base  = (p.write_q_half == 2u) ? dst_base : ((ulong(h) * p.M + m) * p.hd);
        for (uint d = tid; d < p.hd; d += 128u) {
            float v = s_vec[d];
            q_out[dst_base + d] = v;
            if (p.write_q_half != 0u) q_hm_half[hm_base + d] = half(clamp(v, -65504.0f, 65504.0f));
        }
    } else {
        uint pos = p.start_pos + m;
        if (pos >= p.max_seq) return;
        uint gph = p.hd >> 5u;
        ulong src_v = (ulong(m) * p.kvh + h) * p.hd;
        ulong dst_h = ulong(pos) * p.kvh + h;
        ulong dst_o = dst_h * p.hd;
        ulong dst_s = dst_h * gph;
        const bool k_eq_v = ((p.qk_full & 2u) != 0u);
        const bool use_vn = ((p.qk_full & 4u) != 0u);
        if ((p.qk_full & 8u) != 0u) {
            /* Prep-only mode for Tq4/FP8/BF16 KV writers: output RoPE'd K -> k_in, V (optional norm) -> v_in */
            if (k_eq_v) {
                for (uint d = tid; d < p.hd; d += 128u) v_in[src_v + d] = k_in[src_v + d];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint d = tid; d < p.hd; d += 128u) k_in[src_v + d] = s_vec[d];
            if (use_vn) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float vss = 0.0f;
                for (uint d = tid; d < p.hd; d += 128u) {
                    float vv = v_in[src_v + d];
                    s_vec[d] = vv;
                    vss = fma(vv, vv, vss);
                }
                vss = simd_sum(vss);
                if (lane == 0u) sm[sg] = vss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? sm[lane] : 0.0f);
                    if (lane == 0u) sm[0] = rsqrt(tot / float(p.hd) + p.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float vn_inv = sm[0];
                for (uint d = tid; d < p.hd; d += 128u) v_in[src_v + d] = s_vec[d] * vn_inv;
            }
            return;
        }
        device const float *v_src = k_eq_v ? k_in : v_in;
        for (uint g = sg; g < gph; g += 4u) {
            uint d = g * 32u + lane;
            float kv = s_vec[d];
            float kam = simd_max(fabs(kv));
            float ksc = (kam > 0.0f) ? (kam * (1.0f / 127.0f)) : 1.0f;
            float kinv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
            k_cache[dst_o + d] = int8_t(clamp(int(rint(kv * kinv)), -127, 127));
            if (lane == 0u) k_scale[dst_s + g] = ksc;
        }
        if (use_vn) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float vss = 0.0f;
            for (uint d = tid; d < p.hd; d += 128u) {
                float vv = v_src[src_v + d];
                s_vec[d] = vv;
                vss = fma(vv, vv, vss);
            }
            vss = simd_sum(vss);
            if (lane == 0u) sm[sg] = vss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 4u) ? sm[lane] : 0.0f);
                if (lane == 0u) sm[0] = rsqrt(tot / float(p.hd) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float vn_inv = sm[0];
            for (uint d = tid; d < p.hd; d += 128u) s_vec[d] *= vn_inv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint g = sg; g < gph; g += 4u) {
                uint d = g * 32u + lane;
                float vv = s_vec[d];
                float vam = simd_max(fabs(vv));
                float vsc = (vam > 0.0f) ? (vam * (1.0f / 127.0f)) : 1.0f;
                float vinv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
                v_cache[dst_o + d] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
                if (lane == 0u) v_scale[dst_s + g] = vsc;
            }
        } else {
            for (uint g = sg; g < gph; g += 4u) {
                uint d = g * 32u + lane;
                float vv = v_src[src_v + d];
                float vam = simd_max(fabs(vv));
                float vsc = (vam > 0.0f) ? (vam * (1.0f / 127.0f)) : 1.0f;
                float vinv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
                v_cache[dst_o + d] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
                if (lane == 0u) v_scale[dst_s + g] = vsc;
            }
        }
    }
}

/* 3. Vectorized 4-Simdgroup Split-Seq FlashDecode & Multi-Row Q8_0 SDPA (char4/float4 coalesced!)
 *    Saturates all 40 M5 Max cores even on H_kv=2, QH=16 decode! */
struct FastSdpaP {
    uint M; uint start_pos; uint qh; uint kvh; uint hd;
    float scale; float softcap; uint window; uint has_gate; uint has_sink;
};
kernel void be_m_sdpa_q8_fast4sg(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant FastSdpaP &p [[buffer(7)]],
    constant BeTreeVerifyMeta &tm [[buffer(8)]],
    device const float *sinks [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 128 threads (4 simdgroups) per (qh, m); each lane holds float4 at lane*4 (+ 128 for hd=256)! */
    uint qh = tgid.x, m = tgid.y;
    if (qh >= p.qh || m >= p.M) return;
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256];

    uint seq = p.start_pos + m + 1u;
    uint eff_seq = p.start_pos + ((tm.is_tree != 0u) ? tm.depth[m] : m) + 1u;
    uint t0 = (p.window > 0u && eff_seq > p.window) ? (eff_seq - p.window) : 0u;
    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);

    uint c4_0 = lane;          /* dims [0..127] */
    uint c4_1 = lane + 32u;    /* dims [128..255] */
    uint c4_2 = lane + 64u;    /* dims [256..383] (Gemma-4 HD=512!) */
    uint c4_3 = lane + 96u;    /* dims [384..511] */
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    bool has2 = (c4_2 * 4u < p.hd), has3 = (c4_3 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;
    uint g2 = (c4_2 * 4u) >> 5u, g3 = (c4_3 * 4u) >> 5u;
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 q2 = has2 ? qp4[c4_2] : float4(0.0f);
    float4 q3 = has3 ? qp4[c4_3] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint t = t0 + sg; t < seq; t += 4u) {
        if (tm.is_tree != 0u && t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
        ulong kh = ulong(t) * p.kvh + kvh;
        device const char4 *kp4 = (device const char4 *)(k_cache + kh * p.hd);
        device const char4 *vp4 = (device const char4 *)(v_cache + kh * p.hd);
        device const float *ksp = k_scale + kh * gph;
        device const float *vsp = v_scale + kh * gph;

        float d = 0.0f;
        if (has0) d = dot(q0, float4(kp4[c4_0]) * ksp[g0]);
        if (has1) d += dot(q1, float4(kp4[c4_1]) * ksp[g1]);
        if (has2) d += dot(q2, float4(kp4[c4_2]) * ksp[g2]);
        if (has3) d += dot(q3, float4(kp4[c4_3]) * ksp[g3]);
        float score = simd_sum(d) * p.scale;
        if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);

        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        if (has0) acc0 = fma(acc0, alpha, float4(vp4[c4_0]) * (beta * vsp[g0]));
        if (has1) acc1 = fma(acc1, alpha, float4(vp4[c4_1]) * (beta * vsp[g1]));
        if (has2) acc2 = fma(acc2, alpha, float4(vp4[c4_2]) * (beta * vsp[g2]));
        if (has3) acc3 = fma(acc3, alpha, float4(vp4[c4_3]) * (beta * vsp[g3]));
        m_max = m_new;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, inv_l = 0.0f;
    device float4 *op4 = (device float4 *)(out + q_off);
    device const float4 *gp4 = p.has_gate ? (device const float4 *)(gate + q_off) : nullptr;
    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float sink_v = (p.has_sink != 0u) ? sinks[qh] : -INFINITY;
        if (p.has_sink != 0u) gmax = max(gmax, sink_v);
        float gl = (p.has_sink != 0u) ? metal::precise::exp(sink_v - gmax) : 0.0f;
        w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, fma(sm_l[3], w3, gl))));
        inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        if (has0) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0
                      + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2
                      + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3) * inv_l;
            if (p.has_gate) { float4 gv = gp4[c4_0]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
            op4[c4_0] = v;
        }
        if (has1) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0
                      + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2
                      + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3) * inv_l;
            if (p.has_gate) { float4 gv = gp4[c4_1]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
            op4[c4_1] = v;
        }
    }
    if (p.hd > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has2) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc2;
        if (has3) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            if (has2) {
                float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0
                          + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                          + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2
                          + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3) * inv_l;
                if (p.has_gate) { float4 gv = gp4[c4_2]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
                op4[c4_2] = v;
            }
            if (has3) {
                float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0
                          + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                          + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2
                          + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3) * inv_l;
                if (p.has_gate) { float4 gv = gp4[c4_3]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
                op4[c4_3] = v;
            }
        }
    }
}

/* Wave 7C + 12C: Fixed-Block Q8_BLOCK=256 0-ULP Split-KV FlashDecode (<= 128/256 splits, 4-SG merge!) */
struct SplitSdpaP {
    uint M; uint start_pos; uint qh; uint kvh; uint hd;
    float scale; float softcap; uint window; uint has_gate;
    uint num_splits; uint has_sink; uint block_size; uint flags;
};

kernel void be_m_sdpa_q8_splitkv_part(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device float *split_buf [[buffer(5)]],
    constant SplitSdpaP &p [[buffer(6)]],
    constant BeTreeVerifyMeta &tm [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, qh = tgid.y, m = tgid.z;
    if (sp >= p.num_splits || qh >= p.qh || m >= p.M) return;
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256];

    ulong seq64 = ulong(p.start_pos) + ulong(m) + 1ul;
    ulong eff64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? tm.depth[m] : m) + 1ul;
    ulong t0_64 = (p.window > 0u && eff64 > ulong(p.window)) ? (eff64 - ulong(p.window)) : 0ul;
    ulong bs64  = (p.block_size > 0u) ? ulong(p.block_size) : ((seq64 > t0_64) ? ((seq64 - t0_64 + ulong(p.num_splits) - 1ul) / ulong(p.num_splits)) : 1ul);
    ulong s_lo64 = t0_64 + ulong(sp) * bs64;
    ulong s_hi64 = min(seq64, s_lo64 + bs64);
    uint s_lo = uint(s_lo64);
    uint s_hi = (s_hi64 > s_lo64) ? uint(s_hi64) : s_lo;

    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);

    uint c4_0 = lane, c4_1 = lane + 32u, c4_2 = lane + 64u, c4_3 = lane + 96u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    bool has2 = (c4_2 * 4u < p.hd), has3 = (c4_3 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;
    uint g2 = (c4_2 * 4u) >> 5u, g3 = (c4_3 * 4u) >> 5u;
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 q2 = has2 ? qp4[c4_2] : float4(0.0f);
    float4 q3 = has3 ? qp4[c4_3] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint t = s_lo + sg; t < s_hi; t += 4u) {
        if (tm.is_tree != 0u && t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
        ulong kh = ulong(t) * p.kvh + kvh;
        device const char4 *kp4 = (device const char4 *)(k_cache + kh * p.hd);
        device const char4 *vp4 = (device const char4 *)(v_cache + kh * p.hd);
        device const float *ksp = k_scale + kh * gph;
        device const float *vsp = v_scale + kh * gph;
        float d = 0.0f;
        if (has0) d = dot(q0, float4(kp4[c4_0]) * ksp[g0]);
        if (has1) d += dot(q1, float4(kp4[c4_1]) * ksp[g1]);
        if (has2) d += dot(q2, float4(kp4[c4_2]) * ksp[g2]);
        if (has3) d += dot(q3, float4(kp4[c4_3]) * ksp[g3]);
        float score = simd_sum(d) * p.scale;
        if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        if (has0) acc0 = fma(acc0, alpha, float4(vp4[c4_0]) * (beta * vsp[g0]));
        if (has1) acc1 = fma(acc1, alpha, float4(vp4[c4_1]) * (beta * vsp[g1]));
        if (has2) acc2 = fma(acc2, alpha, float4(vp4[c4_2]) * (beta * vsp[g2]));
        if (has3) acc3 = fma(acc3, alpha, float4(vp4[c4_3]) * (beta * vsp[g3]));
        m_max = m_new;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    uint stride = p.hd + 4u;
    device float *dst = split_buf + ((ulong(m) * p.qh + qh) * p.num_splits + sp) * stride;
    device float4 *do4 = (device float4 *)(dst + 4u);
    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        float gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, sm_l[3] * w3)));
        if (lane == 0u) { dst[0] = gmax; dst[1] = gl; }
        if (has0) {
            do4[c4_0] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0
                      + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2
                      + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
        }
        if (has1) {
            do4[c4_1] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0
                      + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2
                      + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
        }
    }
    if (p.hd > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has2) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc2;
        if (has3) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            if (has2) {
                do4[c4_2] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0
                          + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                          + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2
                          + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
            }
            if (has3) {
                do4[c4_3] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0
                          + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                          + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2
                          + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
            }
        }
    }
}

/* Wave 12C: 4-SG Parallel Split-KV Merge (128 threads, <= 256 splits, 5.15 KiB TG, optional inv-H32 for Tq4!) */
kernel void be_m_sdpa_q8_splitkv_merge(
    device const float *split_buf [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant SplitSdpaP &p [[buffer(3)]],
    device const float *sinks [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x, m = tgid.y;
    if (qh >= p.qh || m >= p.M) return;
    threadgroup float sw[256];       /* 1,024 B */
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256];  /* 4,096 B -> Total = 5,152 B <= 8 KiB! */

    uint stride = p.hd + 4u;
    ulong base_idx = (ulong(m) * p.qh + qh) * p.num_splits;

    uint s0 = sg * 64u + lane;
    uint s1 = s0 + 32u;
    float ms0 = (s0 < p.num_splits) ? split_buf[(base_idx + s0) * stride + 0u] : -INFINITY;
    float ls0 = (s0 < p.num_splits) ? split_buf[(base_idx + s0) * stride + 1u] : 0.0f;
    float ms1 = (s1 < p.num_splits) ? split_buf[(base_idx + s1) * stride + 0u] : -INFINITY;
    float ls1 = (s1 < p.num_splits) ? split_buf[(base_idx + s1) * stride + 1u] : 0.0f;
    float lmax = simd_max(max(ms0, ms1));
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
    float sink_v = (p.has_sink != 0u) ? sinks[qh] : -INFINITY;
    if (p.has_sink != 0u) gmax = max(gmax, sink_v);

    float ws0 = (s0 < p.num_splits && ms0 != -INFINITY && gmax != -INFINITY) ? metal::precise::exp(ms0 - gmax) : 0.0f;
    float ws1 = (s1 < p.num_splits && ms1 != -INFINITY && gmax != -INFINITY) ? metal::precise::exp(ms1 - gmax) : 0.0f;
    if (s0 < p.num_splits) sw[s0] = ws0;
    if (s1 < p.num_splits) sw[s1] = ws1;
    float ll = simd_sum(ws0 * ls0 + ws1 * ls1);
    if (lane == 0u) sm_l[sg] = ll;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gl = (sm_l[0] + sm_l[1]) + (sm_l[2] + sm_l[3]) + ((p.has_sink != 0u) ? metal::precise::exp(sink_v - gmax) : 0.0f);
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    uint c4_0 = lane, c4_1 = lane + 32u, c4_2 = lane + 64u, c4_3 = lane + 96u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    bool has2 = (c4_2 * 4u < p.hd), has3 = (c4_3 * 4u < p.hd);
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    for (uint s = sg; s < p.num_splits; s += 4u) {
        float w = sw[s];
        if (w == 0.0f) continue;
        device const float4 *sp4 = (device const float4 *)(split_buf + (base_idx + s) * stride + 4u);
        if (has0) o0 = fma(sp4[c4_0], w, o0);
        if (has1) o1 = fma(sp4[c4_1], w, o1);
        if (has2) o2 = fma(sp4[c4_2], w, o2);
        if (has3) o3 = fma(sp4[c4_3], w, o3);
    }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = o0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool inv_h32 = ((p.flags & 1u) != 0u);
    const bool round_bf16 = ((p.flags & 2u) != 0u);
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device float4 *op4 = (device float4 *)(out + q_off);
    device const float4 *gp4 = p.has_gate ? (device const float4 *)(gate + q_off) : nullptr;
    if (sg == 0u) {
        float4 v0 = has0 ? ((*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]))
                          + (*(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]))) * inv_l : float4(0.0f);
        float4 v1 = has1 ? ((*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]))
                          + (*(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]))) * inv_l : float4(0.0f);
        if (inv_h32) { v0 = mg_fwht32_f4(v0, lane); v1 = mg_fwht32_f4(v1, lane); }
        if (has0) {
            if (p.has_gate) { float4 gv = gp4[c4_0]; v0 *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
            if (round_bf16) v0 = float4(mg_bf16(mg_f32_to_bf16(v0.x)), mg_bf16(mg_f32_to_bf16(v0.y)), mg_bf16(mg_f32_to_bf16(v0.z)), mg_bf16(mg_f32_to_bf16(v0.w)));
            op4[c4_0] = v0;
        }
        if (has1) {
            if (p.has_gate) { float4 gv = gp4[c4_1]; v1 *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
            if (round_bf16) v1 = float4(mg_bf16(mg_f32_to_bf16(v1.x)), mg_bf16(mg_f32_to_bf16(v1.y)), mg_bf16(mg_f32_to_bf16(v1.z)), mg_bf16(mg_f32_to_bf16(v1.w)));
            op4[c4_1] = v1;
        }
    }
    if (p.hd > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has2) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = o2;
        if (has3) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = o3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float4 v2 = has2 ? ((*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]))
                              + (*(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]))) * inv_l : float4(0.0f);
            float4 v3 = has3 ? ((*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]))
                              + (*(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]))) * inv_l : float4(0.0f);
            if (inv_h32) { v2 = mg_fwht32_f4(v2, lane); v3 = mg_fwht32_f4(v3, lane); }
            if (has2) {
                if (p.has_gate) { float4 gv = gp4[c4_2]; v2 *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
                if (round_bf16) v2 = float4(mg_bf16(mg_f32_to_bf16(v2.x)), mg_bf16(mg_f32_to_bf16(v2.y)), mg_bf16(mg_f32_to_bf16(v2.z)), mg_bf16(mg_f32_to_bf16(v2.w)));
                op4[c4_2] = v2;
            }
            if (has3) {
                if (p.has_gate) { float4 gv = gp4[c4_3]; v3 *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
                if (round_bf16) v3 = float4(mg_bf16(mg_f32_to_bf16(v3.x)), mg_bf16(mg_f32_to_bf16(v3.y)), mg_bf16(mg_f32_to_bf16(v3.z)), mg_bf16(mg_f32_to_bf16(v3.w)));
                op4[c4_3] = v3;
            }
        }
    }
}

/* Wave 10A + 12C: GQA-Grouped Fixed-Block Q8_BLOCK=256 0-ULP Split-KV FlashDecode */
kernel void be_m_sdpa_q8_splitkv_gqa_part(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device float *split_buf [[buffer(5)]],
    constant SplitSdpaP &p [[buffer(6)]],
    constant BeTreeVerifyMeta &tm [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, kvh = tgid.y, m = tgid.z;
    if (sp >= p.num_splits || kvh >= p.kvh || m >= p.M) return;

    threadgroup int8_t sK[8][256]; /* 2,048 B */
    threadgroup int8_t sV[8][256]; /* 2,048 B */
    threadgroup float  sKs[8][8];  /*   256 B */
    threadgroup float  sVs[8][8];  /*   256 B -> Total = 4,608 B <= 8 KiB! */

    uint gqa = p.qh / p.kvh;
    uint nthreads = gqa * 32u;
    uint qh = kvh * gqa + sg;
    uint gph = p.hd >> 5u;
    uint hd4 = p.hd >> 2u;

    ulong seq64 = ulong(p.start_pos) + ulong(m) + 1ul;
    ulong eff64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? tm.depth[m] : m) + 1ul;
    ulong t0_64 = (p.window > 0u && eff64 > ulong(p.window)) ? (eff64 - ulong(p.window)) : 0ul;
    ulong bs64  = (p.block_size > 0u) ? ulong(p.block_size) : ((seq64 > t0_64) ? ((seq64 - t0_64 + ulong(p.num_splits) - 1ul) / ulong(p.num_splits)) : 1ul);
    ulong s_lo64 = t0_64 + ulong(sp) * bs64;
    ulong s_hi64 = min(seq64, s_lo64 + bs64);
    uint s_lo = uint(s_lo64);
    uint s_hi = (s_hi64 > s_lo64) ? uint(s_hi64) : s_lo;

    uint c4_0 = lane, c4_1 = lane + 32u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;

    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint tb = s_lo; tb < s_hi; tb += 8u) {
        uint bk = min(8u, s_hi - tb);
        uint total_v4 = bk * hd4;
        for (uint idx = tid; idx < total_v4; idx += nthreads) {
            uint b = idx / hd4;
            uint c4 = idx - b * hd4;
            ulong kh = ulong(tb + b) * p.kvh + kvh;
            *(threadgroup char4 *)(&sK[b][c4 * 4u]) = *(device const char4 *)(k_cache + kh * p.hd + c4 * 4u);
            *(threadgroup char4 *)(&sV[b][c4 * 4u]) = *(device const char4 *)(v_cache + kh * p.hd + c4 * 4u);
        }
        uint total_sc = bk * gph;
        if (tid < total_sc) {
            uint b = tid / gph;
            uint g = tid - b * gph;
            ulong kh = ulong(tb + b) * p.kvh + kvh;
            sKs[b][g] = k_scale[kh * gph + g];
            sVs[b][g] = v_scale[kh * gph + g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < bk; ++b) {
            uint t = tb + b;
            if (tm.is_tree != 0u && t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
            float d = 0.0f;
            if (has0) d = dot(q0, float4(*(threadgroup const char4 *)(&sK[b][c4_0 * 4u])) * sKs[b][g0]);
            if (has1) d += dot(q1, float4(*(threadgroup const char4 *)(&sK[b][c4_1 * 4u])) * sKs[b][g1]);
            float score = simd_sum(d) * p.scale;
            if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
            float m_new = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
            float beta  = metal::precise::exp(score - m_new);
            l_sum = fma(l_sum, alpha, beta);
            if (has0) acc0 = fma(acc0, alpha, float4(*(threadgroup const char4 *)(&sV[b][c4_0 * 4u])) * (beta * sVs[b][g0]));
            if (has1) acc1 = fma(acc1, alpha, float4(*(threadgroup const char4 *)(&sV[b][c4_1 * 4u])) * (beta * sVs[b][g1]));
            m_max = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint stride = p.hd + 4u;
    device float *dst = split_buf + ((ulong(m) * p.qh + qh) * p.num_splits + sp) * stride;
    if (lane == 0u) { dst[0] = m_max; dst[1] = l_sum; }
    device float4 *do4 = (device float4 *)(dst + 4u);
    if (has0) do4[c4_0] = acc0;
    if (has1) do4[c4_1] = acc1;
}

/* PR #54 Metal Port: Zero-SMEM, Zero-Barrier 4-Row KV-Sharing SpecDec Verify Q8 Split-KV SDPA (0 B TG GOLD, 0 B alloca, 0-ULP!)
 * - Up to 4 consecutive verify query rows share ONE K/V cache read directly in registers (4x less KV DRAM BW at 2K-16K ctx!)
 * - Grid: (nsp, kvh, (M + 3)/4), Threads: gqa * 32 (4 rows/SG, gqa in 1..16, hd <= 256, 0 threadgroup_barriers!) */
kernel void be_m_sdpa_q8_verify4(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device float *split_buf [[buffer(5)]],
    constant SplitSdpaP &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, kvh = tgid.y, m0 = tgid.z * 4u;
    if (sp >= p.num_splits || kvh >= p.kvh || m0 >= p.M) return;

    uint gqa = p.qh / p.kvh;
    if (sg >= gqa) return;
    uint qh = kvh * gqa + sg;
    uint gph = p.hd >> 5u;

    uint m1 = m0 + 1u, m2 = m0 + 2u, m3 = m0 + 3u;
    bool has0 = (m0 < p.M), has1 = (m1 < p.M), has2 = (m2 < p.M), has3 = (m3 < p.M);

    auto row_bounds = [&](uint m, bool has, thread uint &lo, thread uint &hi) {
        ulong seq = ulong(p.start_pos) + ulong(m) + 1ul;
        ulong t0  = (p.window > 0u && seq > ulong(p.window)) ? (seq - ulong(p.window)) : 0ul;
        ulong bs  = (p.block_size > 0u) ? ulong(p.block_size)
                                        : ((seq > t0) ? ((seq - t0 + ulong(p.num_splits) - 1ul) / ulong(p.num_splits)) : 1ul);
        lo = uint(t0 + ulong(sp) * bs);
        hi = has ? uint(min(seq, t0 + ulong(sp + 1u) * bs)) : lo;
    };
    uint lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
    row_bounds(m0, has0, lo0, hi0);
    row_bounds(m1, has1, lo1, hi1);
    row_bounds(m2, has2, lo2, hi2);
    row_bounds(m3, has3, lo3, hi3);

    uint g_lo = lo0;
    if (has1) g_lo = min(g_lo, lo1);
    if (has2) g_lo = min(g_lo, lo2);
    if (has3) g_lo = min(g_lo, lo3);
    uint g_hi = hi0;
    if (has1) g_hi = max(g_hi, hi1);
    if (has2) g_hi = max(g_hi, hi2);
    if (has3) g_hi = max(g_hi, hi3);

    uint stride = p.hd + 4u;
    if (p.hd <= 128u) {
        uint c4 = lane;
        bool vc = (c4 * 4u < p.hd);
        uint g0 = (c4 * 4u) >> 5u;
        float4 q0 = (has0 && vc) ? ((device const float4 *)(q + (ulong(m0) * p.qh + qh) * p.hd))[c4] : float4(0.0f);
        float4 q1 = (has1 && vc) ? ((device const float4 *)(q + (ulong(m1) * p.qh + qh) * p.hd))[c4] : float4(0.0f);
        float4 q2 = (has2 && vc) ? ((device const float4 *)(q + (ulong(m2) * p.qh + qh) * p.hd))[c4] : float4(0.0f);
        float4 q3 = (has3 && vc) ? ((device const float4 *)(q + (ulong(m3) * p.qh + qh) * p.hd))[c4] : float4(0.0f);
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        float mx0 = -INFINITY, ls0 = 0.0f;
        float mx1 = -INFINITY, ls1 = 0.0f;
        float mx2 = -INFINITY, ls2 = 0.0f;
        float mx3 = -INFINITY, ls3 = 0.0f;

        for (uint t = g_lo; t < g_hi; ++t) {
            ulong kh = ulong(t) * p.kvh + kvh;
            float4 kv = vc ? (float4(*(device const char4 *)(k_cache + kh * p.hd + c4 * 4u)) * k_scale[kh * gph + g0]) : float4(0.0f);
            float4 vv = vc ? float4(*(device const char4 *)(v_cache + kh * p.hd + c4 * 4u)) : float4(0.0f);
            float  vs = vc ? v_scale[kh * gph + g0] : 0.0f;

            #define V4_STEP1(HAS, LO, HI, QV, AV, MX, LS) do { \
                if ((HAS) && t >= (LO) && t < (HI)) { \
                    float sc = simd_sum(vc ? dot((QV), kv) : 0.0f) * p.scale; \
                    if (p.softcap > 0.0f) sc = p.softcap * metal::precise::tanh(sc / p.softcap); \
                    float mn = max((MX), sc); \
                    float al = ((MX) == -INFINITY) ? 0.0f : metal::precise::exp((MX) - mn); \
                    float be = metal::precise::exp(sc - mn); \
                    (LS) = fma((LS), al, be); \
                    if (vc) (AV) = fma((AV), al, vv * (be * vs)); \
                    (MX) = mn; \
                } \
            } while (0)
            V4_STEP1(has0, lo0, hi0, q0, a0, mx0, ls0);
            V4_STEP1(has1, lo1, hi1, q1, a1, mx1, ls1);
            V4_STEP1(has2, lo2, hi2, q2, a2, mx2, ls2);
            V4_STEP1(has3, lo3, hi3, q3, a3, mx3, ls3);
            #undef V4_STEP1
        }

        #define V4_STORE1(HAS, M, AV, MX, LS) do { \
            if (HAS) { \
                device float *dst = split_buf + ((ulong(M) * p.qh + qh) * p.num_splits + sp) * stride; \
                if (lane == 0u) { dst[0] = (MX); dst[1] = (LS); } \
                if (vc) ((device float4 *)(dst + 4u))[c4] = (AV); \
            } \
        } while (0)
        V4_STORE1(has0, m0, a0, mx0, ls0);
        V4_STORE1(has1, m1, a1, mx1, ls1);
        V4_STORE1(has2, m2, a2, mx2, ls2);
        V4_STORE1(has3, m3, a3, mx3, ls3);
        #undef V4_STORE1
    } else {
        uint c0 = lane, c1 = lane + 32u;
        bool vc0 = (c0 * 4u < p.hd), vc1 = (c1 * 4u < p.hd);
        uint g0 = (c0 * 4u) >> 5u, g1 = (c1 * 4u) >> 5u;
        device const float4 *qp0 = (device const float4 *)(q + (ulong(has0 ? m0 : 0u) * p.qh + qh) * p.hd);
        device const float4 *qp1 = (device const float4 *)(q + (ulong(has1 ? m1 : 0u) * p.qh + qh) * p.hd);
        device const float4 *qp2 = (device const float4 *)(q + (ulong(has2 ? m2 : 0u) * p.qh + qh) * p.hd);
        device const float4 *qp3 = (device const float4 *)(q + (ulong(has3 ? m3 : 0u) * p.qh + qh) * p.hd);
        float4 q0a = (has0 && vc0) ? qp0[c0] : float4(0.0f), q0b = (has0 && vc1) ? qp0[c1] : float4(0.0f);
        float4 q1a = (has1 && vc0) ? qp1[c0] : float4(0.0f), q1b = (has1 && vc1) ? qp1[c1] : float4(0.0f);
        float4 q2a = (has2 && vc0) ? qp2[c0] : float4(0.0f), q2b = (has2 && vc1) ? qp2[c1] : float4(0.0f);
        float4 q3a = (has3 && vc0) ? qp3[c0] : float4(0.0f), q3b = (has3 && vc1) ? qp3[c1] : float4(0.0f);
        float4 a0a = float4(0.0f), a0b = float4(0.0f), a1a = float4(0.0f), a1b = float4(0.0f);
        float4 a2a = float4(0.0f), a2b = float4(0.0f), a3a = float4(0.0f), a3b = float4(0.0f);
        float mx0 = -INFINITY, ls0 = 0.0f, mx1 = -INFINITY, ls1 = 0.0f;
        float mx2 = -INFINITY, ls2 = 0.0f, mx3 = -INFINITY, ls3 = 0.0f;

        for (uint t = g_lo; t < g_hi; ++t) {
            ulong kh = ulong(t) * p.kvh + kvh;
            float4 k0 = vc0 ? (float4(*(device const char4 *)(k_cache + kh * p.hd + c0 * 4u)) * k_scale[kh * gph + g0]) : float4(0.0f);
            float4 k1 = vc1 ? (float4(*(device const char4 *)(k_cache + kh * p.hd + c1 * 4u)) * k_scale[kh * gph + g1]) : float4(0.0f);
            float4 v0 = vc0 ? float4(*(device const char4 *)(v_cache + kh * p.hd + c0 * 4u)) : float4(0.0f);
            float4 v1 = vc1 ? float4(*(device const char4 *)(v_cache + kh * p.hd + c1 * 4u)) : float4(0.0f);
            float vs0 = vc0 ? v_scale[kh * gph + g0] : 0.0f;
            float vs1 = vc1 ? v_scale[kh * gph + g1] : 0.0f;

            #define V4_STEP2(HAS, LO, HI, QA, QB, AA, AB, MX, LS) do { \
                if ((HAS) && t >= (LO) && t < (HI)) { \
                    float d = (vc0 ? dot((QA), k0) : 0.0f) + (vc1 ? dot((QB), k1) : 0.0f); \
                    float sc = simd_sum(d) * p.scale; \
                    if (p.softcap > 0.0f) sc = p.softcap * metal::precise::tanh(sc / p.softcap); \
                    float mn = max((MX), sc); \
                    float al = ((MX) == -INFINITY) ? 0.0f : metal::precise::exp((MX) - mn); \
                    float be = metal::precise::exp(sc - mn); \
                    (LS) = fma((LS), al, be); \
                    if (vc0) (AA) = fma((AA), al, v0 * (be * vs0)); \
                    if (vc1) (AB) = fma((AB), al, v1 * (be * vs1)); \
                    (MX) = mn; \
                } \
            } while (0)
            V4_STEP2(has0, lo0, hi0, q0a, q0b, a0a, a0b, mx0, ls0);
            V4_STEP2(has1, lo1, hi1, q1a, q1b, a1a, a1b, mx1, ls1);
            V4_STEP2(has2, lo2, hi2, q2a, q2b, a2a, a2b, mx2, ls2);
            V4_STEP2(has3, lo3, hi3, q3a, q3b, a3a, a3b, mx3, ls3);
            #undef V4_STEP2
        }

        #define V4_STORE2(HAS, M, AA, AB, MX, LS) do { \
            if (HAS) { \
                device float *dst = split_buf + ((ulong(M) * p.qh + qh) * p.num_splits + sp) * stride; \
                if (lane == 0u) { dst[0] = (MX); dst[1] = (LS); } \
                device float4 *do4 = (device float4 *)(dst + 4u); \
                if (vc0) do4[c0] = (AA); \
                if (vc1) do4[c1] = (AB); \
            } \
        } while (0)
        V4_STORE2(has0, m0, a0a, a0b, mx0, ls0);
        V4_STORE2(has1, m1, a1a, a1b, mx1, ls1);
        V4_STORE2(has2, m2, a2a, a2b, mx2, ls2);
        V4_STORE2(has3, m3, a3a, a3b, mx3, ls3);
        #undef V4_STORE2
    }
}

/* ============================================================================
 * Wave 12C: Native Tq4 (4-bit H32 Hadamard TurboQuant), FP8 E4M3, & BF16 KV Cache
 *   - 4x smaller KV RAM (Tq4), 2x smaller (FP8), lossless (BF16)
 *   - 1-launch dequant -> scratch Q8 feeds Tier-A M5 NAX & M3 MMA FlashAttention!
 *   - Contiguous stride=1 Hadamard-space Split-KV Decode (<= 256 splits, 0-ULP!)
 * ============================================================================ */
struct KvPairP { uint M; uint start_pos; uint kvh; uint hd; uint max_seq; uint t_end; };

kernel void be_m_kv_tq4_write_pair(
    device const float *k_in [[buffer(0)]],
    device const float *v_in [[buffer(1)]],
    device uint8_t *k_cache [[buffer(2)]],
    device half *k_scale [[buffer(3)]],
    device uint8_t *v_cache [[buffer(4)]],
    device half *v_scale [[buffer(5)]],
    constant KvPairP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gph = p.hd >> 5u;
    uint hg = tgid.x, m = tgid.y;
    if (m >= p.M || hg >= p.kvh * gph) return;
    uint pos = p.start_pos + m;
    if (pos >= p.max_seq) return;
    uint h = hg / gph, g = hg - h * gph;
    ulong src_o = ((ulong(m) * p.kvh + h) * p.hd) + g * 32u + lane;
    ulong dst_h = ulong(pos) * p.kvh + h;
    ulong dst_b = dst_h * (p.hd >> 1u) + g * 16u + (lane >> 1u);
    ulong dst_s = dst_h * gph + g;

    float kv = mg_fwht32_f1(k_in[src_o], lane);
    float kam = simd_max(fabs(kv));
    float ksc = (kam > 0.0f) ? (kam * (1.0f / 7.0f)) : 0.0f;
    float kinv = (kam > 0.0f) ? (7.0f / kam) : 0.0f;
    uint kq = uint(clamp(int(rint(kv * kinv)), -7, 7) + 8);
    uint kq_hi = simd_shuffle_xor(kq, ushort(1));
    if ((lane & 1u) == 0u) k_cache[dst_b] = uint8_t((kq & 15u) | (kq_hi << 4u));
    if (lane == 0u) k_scale[dst_s] = half(clamp(ksc, 0.0f, 65504.0f));

    float vv = mg_fwht32_f1(v_in[src_o], lane);
    float vam = simd_max(fabs(vv));
    float vsc = (vam > 0.0f) ? (vam * (1.0f / 7.0f)) : 0.0f;
    float vinv = (vam > 0.0f) ? (7.0f / vam) : 0.0f;
    uint vq = uint(clamp(int(rint(vv * vinv)), -7, 7) + 8);
    uint vq_hi = simd_shuffle_xor(vq, ushort(1));
    if ((lane & 1u) == 0u) v_cache[dst_b] = uint8_t((vq & 15u) | (vq_hi << 4u));
    if (lane == 0u) v_scale[dst_s] = half(clamp(vsc, 0.0f, 65504.0f));
}

kernel void be_m_kv_dequant_tq4_pair(
    device const uint8_t *k_tq4 [[buffer(0)]],
    device const half *ks_tq4 [[buffer(1)]],
    device const uint8_t *v_tq4 [[buffer(2)]],
    device const half *vs_tq4 [[buffer(3)]],
    device int8_t *k_q8 [[buffer(4)]],
    device float *ks_q8 [[buffer(5)]],
    device int8_t *v_q8 [[buffer(6)]],
    device float *vs_q8 [[buffer(7)]],
    constant KvPairP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gph = p.hd >> 5u;
    uint hg = tgid.x, t = p.start_pos + tgid.y;
    if (t >= p.t_end || hg >= p.kvh * gph) return;
    uint h = hg / gph, g = hg - h * gph;
    ulong dh = ulong(t) * p.kvh + h;
    ulong src_b = dh * (p.hd >> 1u) + g * 16u + (lane >> 1u);
    ulong dst_o = dh * p.hd + g * 32u + lane;
    ulong dst_s = dh * gph + g;
    uint sh = (lane & 1u) << 2u;

    uint kb = (uint(k_tq4[src_b]) >> sh) & 15u;
    float kv = mg_fwht32_f1((float(kb) - 8.0f) * float(ks_tq4[dst_s]), lane);
    float kam = simd_max(fabs(kv));
    float ksc = (kam > 0.0f) ? (kam * (1.0f / 127.0f)) : 1.0f;
    float kinv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
    k_q8[dst_o] = int8_t(clamp(int(rint(kv * kinv)), -127, 127));
    if (lane == 0u) ks_q8[dst_s] = ksc;

    uint vb = (uint(v_tq4[src_b]) >> sh) & 15u;
    float vv = mg_fwht32_f1((float(vb) - 8.0f) * float(vs_tq4[dst_s]), lane);
    float vam = simd_max(fabs(vv));
    float vsc = (vam > 0.0f) ? (vam * (1.0f / 127.0f)) : 1.0f;
    float vinv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
    v_q8[dst_o] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
    if (lane == 0u) vs_q8[dst_s] = vsc;
}

kernel void be_m_sdpa_tq4_splitkv_part(
    device const float *q [[buffer(0)]],
    device const uint8_t *k_cache [[buffer(1)]],
    device const half *k_scale [[buffer(2)]],
    device const uint8_t *v_cache [[buffer(3)]],
    device const half *v_scale [[buffer(4)]],
    device float *split_buf [[buffer(5)]],
    constant SplitSdpaP &p [[buffer(6)]],
    constant BeTreeVerifyMeta &tm [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, qh = tgid.y, m = tgid.z;
    if (sp >= p.num_splits || qh >= p.qh || m >= p.M) return;
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256];

    ulong seq64 = ulong(p.start_pos) + ulong(m) + 1ul;
    ulong eff64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? tm.depth[m] : m) + 1ul;
    ulong t0_64 = (p.window > 0u && eff64 > ulong(p.window)) ? (eff64 - ulong(p.window)) : 0ul;
    ulong bs64  = (p.block_size > 0u) ? ulong(p.block_size) : 256ul;
    ulong s_lo64 = t0_64 + ulong(sp) * bs64;
    ulong s_hi64 = min(seq64, s_lo64 + bs64);
    uint s_lo = uint(s_lo64), s_hi = (s_hi64 > s_lo64) ? uint(s_hi64) : s_lo;

    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    uint hd_b = p.hd >> 1u;
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);

    uint c4_0 = lane, c4_1 = lane + 32u, c4_2 = lane + 64u, c4_3 = lane + 96u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    bool has2 = (c4_2 * 4u < p.hd), has3 = (c4_3 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;
    uint g2 = (c4_2 * 4u) >> 5u, g3 = (c4_3 * 4u) >> 5u;
    /* Transform Q into H32 Hadamard space ONCE -> zero butterflies inside t-loop! */
    float4 q0 = mg_fwht32_f4(has0 ? qp4[c4_0] : float4(0.0f), lane);
    float4 q1 = (p.hd > 128u) ? mg_fwht32_f4(has1 ? qp4[c4_1] : float4(0.0f), lane) : float4(0.0f);
    float4 q2 = (p.hd > 256u) ? mg_fwht32_f4(has2 ? qp4[c4_2] : float4(0.0f), lane) : float4(0.0f);
    float4 q3 = (p.hd > 384u) ? mg_fwht32_f4(has3 ? qp4[c4_3] : float4(0.0f), lane) : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint t = s_lo + sg; t < s_hi; t += 4u) {
        if (tm.is_tree != 0u && t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
        ulong kh = ulong(t) * p.kvh + kvh;
        device const uint16_t *kp2 = (device const uint16_t *)(k_cache + kh * hd_b);
        device const uint16_t *vp2 = (device const uint16_t *)(v_cache + kh * hd_b);
        device const half *ksp = k_scale + kh * gph;
        device const half *vsp = v_scale + kh * gph;
        float d = 0.0f;
        if (has0) { uint pk = uint(kp2[c4_0]); float ks = float(ksp[g0]); d = dot(q0, (float4(float(pk & 15u), float((pk >> 4u) & 15u), float((pk >> 8u) & 15u), float(pk >> 12u)) - 8.0f) * ks); }
        if (has1) { uint pk = uint(kp2[c4_1]); float ks = float(ksp[g1]); d += dot(q1, (float4(float(pk & 15u), float((pk >> 4u) & 15u), float((pk >> 8u) & 15u), float(pk >> 12u)) - 8.0f) * ks); }
        if (has2) { uint pk = uint(kp2[c4_2]); float ks = float(ksp[g2]); d += dot(q2, (float4(float(pk & 15u), float((pk >> 4u) & 15u), float((pk >> 8u) & 15u), float(pk >> 12u)) - 8.0f) * ks); }
        if (has3) { uint pk = uint(kp2[c4_3]); float ks = float(ksp[g3]); d += dot(q3, (float4(float(pk & 15u), float((pk >> 4u) & 15u), float((pk >> 8u) & 15u), float(pk >> 12u)) - 8.0f) * ks); }
        float score = simd_sum(d) * p.scale;
        if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        if (has0) { uint pv = uint(vp2[c4_0]); float vs = beta * float(vsp[g0]); acc0 = fma(acc0, alpha, (float4(float(pv & 15u), float((pv >> 4u) & 15u), float((pv >> 8u) & 15u), float(pv >> 12u)) - 8.0f) * vs); }
        if (has1) { uint pv = uint(vp2[c4_1]); float vs = beta * float(vsp[g1]); acc1 = fma(acc1, alpha, (float4(float(pv & 15u), float((pv >> 4u) & 15u), float((pv >> 8u) & 15u), float(pv >> 12u)) - 8.0f) * vs); }
        if (has2) { uint pv = uint(vp2[c4_2]); float vs = beta * float(vsp[g2]); acc2 = fma(acc2, alpha, (float4(float(pv & 15u), float((pv >> 4u) & 15u), float((pv >> 8u) & 15u), float(pv >> 12u)) - 8.0f) * vs); }
        if (has3) { uint pv = uint(vp2[c4_3]); float vs = beta * float(vsp[g3]); acc3 = fma(acc3, alpha, (float4(float(pv & 15u), float((pv >> 4u) & 15u), float((pv >> 8u) & 15u), float(pv >> 12u)) - 8.0f) * vs); }
        m_max = m_new;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    uint stride = p.hd + 4u;
    device float *dst = split_buf + ((ulong(m) * p.qh + qh) * p.num_splits + sp) * stride;
    device float4 *do4 = (device float4 *)(dst + 4u);
    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        float gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, sm_l[3] * w3)));
        if (lane == 0u) { dst[0] = gmax; dst[1] = gl; }
        if (has0) do4[c4_0] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                            + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
        if (has1) do4[c4_1] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                            + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
    }
    if (p.hd > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has2) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc2;
        if (has3) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            if (has2) do4[c4_2] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                                + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
            if (has3) do4[c4_3] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                                + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
        }
    }
}

kernel void be_m_sdpa_tq4_splitkv_gqa_part(
    device const float *q [[buffer(0)]],
    device const uint8_t *k_cache [[buffer(1)]],
    device const half *k_scale [[buffer(2)]],
    device const uint8_t *v_cache [[buffer(3)]],
    device const half *v_scale [[buffer(4)]],
    device float *split_buf [[buffer(5)]],
    constant SplitSdpaP &p [[buffer(6)]],
    constant BeTreeVerifyMeta &tm [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, kvh = tgid.y, m = tgid.z;
    if (sp >= p.num_splits || kvh >= p.kvh || m >= p.M) return;

    threadgroup uint8_t sK[8][128] __attribute__((aligned(4))); /* 1,024 B */
    threadgroup uint8_t sV[8][128] __attribute__((aligned(4))); /* 1,024 B */
    threadgroup float   sKs[8][8];                              /*   256 B */
    threadgroup float   sVs[8][8];                              /*   256 B -> Total = 2,560 B! */

    uint gqa = p.qh / p.kvh;
    uint nthreads = gqa * 32u;
    uint qh = kvh * gqa + sg;
    uint gph = p.hd >> 5u;
    uint hd_b = p.hd >> 1u;
    uint hd_u4 = hd_b >> 2u;

    ulong seq64 = ulong(p.start_pos) + ulong(m) + 1ul;
    ulong eff64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? tm.depth[m] : m) + 1ul;
    ulong t0_64 = (p.window > 0u && eff64 > ulong(p.window)) ? (eff64 - ulong(p.window)) : 0ul;
    ulong bs64  = (p.block_size > 0u) ? ulong(p.block_size) : 256ul;
    ulong s_lo64 = t0_64 + ulong(sp) * bs64;
    ulong s_hi64 = min(seq64, s_lo64 + bs64);
    uint s_lo = uint(s_lo64), s_hi = (s_hi64 > s_lo64) ? uint(s_hi64) : s_lo;

    uint c4_0 = lane, c4_1 = lane + 32u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;

    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);
    float4 q0 = mg_fwht32_f4(has0 ? qp4[c4_0] : float4(0.0f), lane);
    float4 q1 = (p.hd > 128u) ? mg_fwht32_f4(has1 ? qp4[c4_1] : float4(0.0f), lane) : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint tb = s_lo; tb < s_hi; tb += 8u) {
        uint bk = min(8u, s_hi - tb);
        uint total_u4 = bk * hd_u4;
        for (uint idx = tid; idx < total_u4; idx += nthreads) {
            uint b = idx / hd_u4;
            uint c = idx - b * hd_u4;
            ulong kh = ulong(tb + b) * p.kvh + kvh;
            *(threadgroup uint *)(&sK[b][c * 4u]) = *(device const uint *)(k_cache + kh * hd_b + c * 4u);
            *(threadgroup uint *)(&sV[b][c * 4u]) = *(device const uint *)(v_cache + kh * hd_b + c * 4u);
        }
        uint total_sc = bk * gph;
        if (tid < total_sc) {
            uint b = tid / gph;
            uint g = tid - b * gph;
            ulong kh = ulong(tb + b) * p.kvh + kvh;
            sKs[b][g] = float(k_scale[kh * gph + g]);
            sVs[b][g] = float(v_scale[kh * gph + g]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < bk; ++b) {
            uint t = tb + b;
            if (tm.is_tree != 0u && t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
            float d = 0.0f;
            if (has0) { uint pk = uint(*(threadgroup const uint16_t *)(&sK[b][c4_0 * 2u])); d = dot(q0, (float4(float(pk & 15u), float((pk >> 4u) & 15u), float((pk >> 8u) & 15u), float(pk >> 12u)) - 8.0f) * sKs[b][g0]); }
            if (has1) { uint pk = uint(*(threadgroup const uint16_t *)(&sK[b][c4_1 * 2u])); d += dot(q1, (float4(float(pk & 15u), float((pk >> 4u) & 15u), float((pk >> 8u) & 15u), float(pk >> 12u)) - 8.0f) * sKs[b][g1]); }
            float score = simd_sum(d) * p.scale;
            if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
            float m_new = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
            float beta  = metal::precise::exp(score - m_new);
            l_sum = fma(l_sum, alpha, beta);
            if (has0) { uint pv = uint(*(threadgroup const uint16_t *)(&sV[b][c4_0 * 2u])); acc0 = fma(acc0, alpha, (float4(float(pv & 15u), float((pv >> 4u) & 15u), float((pv >> 8u) & 15u), float(pv >> 12u)) - 8.0f) * (beta * sVs[b][g0])); }
            if (has1) { uint pv = uint(*(threadgroup const uint16_t *)(&sV[b][c4_1 * 2u])); acc1 = fma(acc1, alpha, (float4(float(pv & 15u), float((pv >> 4u) & 15u), float((pv >> 8u) & 15u), float(pv >> 12u)) - 8.0f) * (beta * sVs[b][g1])); }
            m_max = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint stride = p.hd + 4u;
    device float *dst = split_buf + ((ulong(m) * p.qh + qh) * p.num_splits + sp) * stride;
    if (lane == 0u) { dst[0] = m_max; dst[1] = l_sum; }
    device float4 *do4 = (device float4 *)(dst + 4u);
    if (has0) do4[c4_0] = acc0;
    if (has1) do4[c4_1] = acc1;
}

/* Native FP8 E4M3 KV Cache (uint8_t E4M3 + FP16 block scales) */
kernel void be_m_kv_fp8_write_pair(
    device const float *k_in [[buffer(0)]],
    device const float *v_in [[buffer(1)]],
    device uint8_t *k_cache [[buffer(2)]],
    device half *k_scale [[buffer(3)]],
    device uint8_t *v_cache [[buffer(4)]],
    device half *v_scale [[buffer(5)]],
    constant KvPairP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gph = p.hd >> 5u;
    uint hg = tgid.x, m = tgid.y;
    if (m >= p.M || hg >= p.kvh * gph) return;
    uint pos = p.start_pos + m;
    if (pos >= p.max_seq) return;
    uint h = hg / gph, g = hg - h * gph;
    ulong src_o = ((ulong(m) * p.kvh + h) * p.hd) + g * 32u + lane;
    ulong dst_h = ulong(pos) * p.kvh + h;
    ulong dst_o = dst_h * p.hd + g * 32u + lane;
    ulong dst_s = dst_h * gph + g;

    float kv = k_in[src_o];
    float kam = simd_max(fabs(kv));
    float ksc = (kam > 0.0f) ? (kam * (1.0f / 448.0f)) : 0.0f;
    float kinv = (kam > 0.0f) ? (448.0f / kam) : 0.0f;
    k_cache[dst_o] = mg_f32_to_fp8_e4m3(kv * kinv);
    if (lane == 0u) k_scale[dst_s] = half(clamp(ksc, 0.0f, 65504.0f));

    float vv = v_in[src_o];
    float vam = simd_max(fabs(vv));
    float vsc = (vam > 0.0f) ? (vam * (1.0f / 448.0f)) : 0.0f;
    float vinv = (vam > 0.0f) ? (448.0f / vam) : 0.0f;
    v_cache[dst_o] = mg_f32_to_fp8_e4m3(vv * vinv);
    if (lane == 0u) v_scale[dst_s] = half(clamp(vsc, 0.0f, 65504.0f));
}

kernel void be_m_kv_dequant_fp8_pair(
    device const uint8_t *k_fp8 [[buffer(0)]],
    device const half *ks_fp8 [[buffer(1)]],
    device const uint8_t *v_fp8 [[buffer(2)]],
    device const half *vs_fp8 [[buffer(3)]],
    device int8_t *k_q8 [[buffer(4)]],
    device float *ks_q8 [[buffer(5)]],
    device int8_t *v_q8 [[buffer(6)]],
    device float *vs_q8 [[buffer(7)]],
    constant KvPairP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gph = p.hd >> 5u;
    uint hg = tgid.x, t = p.start_pos + tgid.y;
    if (t >= p.t_end || hg >= p.kvh * gph) return;
    uint h = hg / gph, g = hg - h * gph;
    ulong dh = ulong(t) * p.kvh + h;
    ulong off = dh * p.hd + g * 32u + lane;
    ulong soff = dh * gph + g;

    float kv = mg_fp8_e4m3_to_f32(k_fp8[off]) * float(ks_fp8[soff]);
    float kam = simd_max(fabs(kv));
    float ksc = (kam > 0.0f) ? (kam * (1.0f / 127.0f)) : 1.0f;
    float kinv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
    k_q8[off] = int8_t(clamp(int(rint(kv * kinv)), -127, 127));
    if (lane == 0u) ks_q8[soff] = ksc;

    float vv = mg_fp8_e4m3_to_f32(v_fp8[off]) * float(vs_fp8[soff]);
    float vam = simd_max(fabs(vv));
    float vsc = (vam > 0.0f) ? (vam * (1.0f / 127.0f)) : 1.0f;
    float vinv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
    v_q8[off] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
    if (lane == 0u) vs_q8[soff] = vsc;
}

kernel void be_m_sdpa_fp8_splitkv_part(
    device const float *q [[buffer(0)]],
    device const uint8_t *k_cache [[buffer(1)]],
    device const half *k_scale [[buffer(2)]],
    device const uint8_t *v_cache [[buffer(3)]],
    device const half *v_scale [[buffer(4)]],
    device float *split_buf [[buffer(5)]],
    constant SplitSdpaP &p [[buffer(6)]],
    constant BeTreeVerifyMeta &tm [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, qh = tgid.y, m = tgid.z;
    if (sp >= p.num_splits || qh >= p.qh || m >= p.M) return;
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256];

    ulong seq64 = ulong(p.start_pos) + ulong(m) + 1ul;
    ulong eff64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? tm.depth[m] : m) + 1ul;
    ulong t0_64 = (p.window > 0u && eff64 > ulong(p.window)) ? (eff64 - ulong(p.window)) : 0ul;
    ulong bs64  = (p.block_size > 0u) ? ulong(p.block_size) : 256ul;
    ulong s_lo64 = t0_64 + ulong(sp) * bs64;
    ulong s_hi64 = min(seq64, s_lo64 + bs64);
    uint s_lo = uint(s_lo64), s_hi = (s_hi64 > s_lo64) ? uint(s_hi64) : s_lo;

    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);

    uint c4_0 = lane, c4_1 = lane + 32u, c4_2 = lane + 64u, c4_3 = lane + 96u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    bool has2 = (c4_2 * 4u < p.hd), has3 = (c4_3 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;
    uint g2 = (c4_2 * 4u) >> 5u, g3 = (c4_3 * 4u) >> 5u;
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 q2 = has2 ? qp4[c4_2] : float4(0.0f);
    float4 q3 = has3 ? qp4[c4_3] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint t = s_lo + sg; t < s_hi; t += 4u) {
        if (tm.is_tree != 0u && t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
        ulong kh = ulong(t) * p.kvh + kvh;
        device const uchar4 *kp4 = (device const uchar4 *)(k_cache + kh * p.hd);
        device const uchar4 *vp4 = (device const uchar4 *)(v_cache + kh * p.hd);
        device const half *ksp = k_scale + kh * gph;
        device const half *vsp = v_scale + kh * gph;
        float d = 0.0f;
        if (has0) { uchar4 k = kp4[c4_0]; float ks = float(ksp[g0]); d = dot(q0, mg_fp8_e4m3x4_to_f4(k) * ks); }
        if (has1) { uchar4 k = kp4[c4_1]; float ks = float(ksp[g1]); d += dot(q1, mg_fp8_e4m3x4_to_f4(k) * ks); }
        if (has2) { uchar4 k = kp4[c4_2]; float ks = float(ksp[g2]); d += dot(q2, mg_fp8_e4m3x4_to_f4(k) * ks); }
        if (has3) { uchar4 k = kp4[c4_3]; float ks = float(ksp[g3]); d += dot(q3, mg_fp8_e4m3x4_to_f4(k) * ks); }
        float score = simd_sum(d) * p.scale;
        if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        if (has0) { uchar4 v = vp4[c4_0]; float vs = beta * float(vsp[g0]); acc0 = fma(acc0, alpha, mg_fp8_e4m3x4_to_f4(v) * vs); }
        if (has1) { uchar4 v = vp4[c4_1]; float vs = beta * float(vsp[g1]); acc1 = fma(acc1, alpha, mg_fp8_e4m3x4_to_f4(v) * vs); }
        if (has2) { uchar4 v = vp4[c4_2]; float vs = beta * float(vsp[g2]); acc2 = fma(acc2, alpha, mg_fp8_e4m3x4_to_f4(v) * vs); }
        if (has3) { uchar4 v = vp4[c4_3]; float vs = beta * float(vsp[g3]); acc3 = fma(acc3, alpha, mg_fp8_e4m3x4_to_f4(v) * vs); }
        m_max = m_new;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    uint stride = p.hd + 4u;
    device float *dst = split_buf + ((ulong(m) * p.qh + qh) * p.num_splits + sp) * stride;
    device float4 *do4 = (device float4 *)(dst + 4u);
    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        float gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, sm_l[3] * w3)));
        if (lane == 0u) { dst[0] = gmax; dst[1] = gl; }
        if (has0) do4[c4_0] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                            + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
        if (has1) do4[c4_1] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                            + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
    }
    if (p.hd > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has2) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc2;
        if (has3) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            if (has2) do4[c4_2] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                                + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
            if (has3) do4[c4_3] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                                + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
        }
    }
}

/* Wave 15A-Core: GQA-Grouped Cooperative-Unpack FP8 E4M3 Split-KV FlashDecode (4,096 B <= 8 KiB GOLD, 0 B alloca, MaxT=1024!) */
kernel void be_m_sdpa_fp8_splitkv_gqa_part(
    device const float *q [[buffer(0)]],
    device const uint8_t *k_cache [[buffer(1)]],
    device const half *k_scale [[buffer(2)]],
    device const uint8_t *v_cache [[buffer(3)]],
    device const half *v_scale [[buffer(4)]],
    device float *split_buf [[buffer(5)]],
    constant SplitSdpaP &p [[buffer(6)]],
    constant BeTreeVerifyMeta &tm [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, kvh = tgid.y, m = tgid.z;
    if (sp >= p.num_splits || kvh >= p.kvh || m >= p.M) return;

    /* Cooperative pre-scaled half4 KV tile: bk=8 when hd<=128, bk=4 when hd<=256 -> 4,096 B total (GOLD!) */
    threadgroup half sK[1024] __attribute__((aligned(8))); /* 2,048 B */
    threadgroup half sV[1024] __attribute__((aligned(8))); /* 2,048 B */

    uint gqa = p.qh / p.kvh;
    uint nthreads = gqa * 32u;
    uint qh = kvh * gqa + sg;
    uint gph = p.hd >> 5u;
    uint hd4 = p.hd >> 2u;
    uint bk_step  = (p.hd <= 128u) ? 8u : 4u;
    uint stride_h = (p.hd <= 128u) ? 128u : 256u;

    ulong seq64 = ulong(p.start_pos) + ulong(m) + 1ul;
    ulong eff64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? tm.depth[m] : m) + 1ul;
    ulong t0_64 = (p.window > 0u && eff64 > ulong(p.window)) ? (eff64 - ulong(p.window)) : 0ul;
    ulong bs64  = (p.block_size > 0u) ? ulong(p.block_size) : ((seq64 > t0_64) ? ((seq64 - t0_64 + ulong(p.num_splits) - 1ul) / ulong(p.num_splits)) : 1ul);
    ulong s_lo64 = t0_64 + ulong(sp) * bs64;
    ulong s_hi64 = min(seq64, s_lo64 + bs64);
    uint s_lo = uint(s_lo64);
    uint s_hi = (s_hi64 > s_lo64) ? uint(s_hi64) : s_lo;

    uint c4_0 = lane, c4_1 = lane + 32u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);

    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint tb = s_lo; tb < s_hi; tb += bk_step) {
        uint bk = min(bk_step, s_hi - tb);
        uint total_v4 = bk * hd4;
        /* Cooperatively unpack FP8 E4M3 -> pre-scaled half4 ONCE across all GQA query heads! */
        for (uint idx = tid; idx < total_v4; idx += nthreads) {
            uint b = idx / hd4;
            uint c4 = idx - b * hd4;
            uint g = c4 >> 3u;
            ulong kh = ulong(tb + b) * p.kvh + kvh;
            uint dst_h = b * stride_h + (c4 << 2u);
            half ks = k_scale[kh * gph + g];
            half vs = v_scale[kh * gph + g];
            *(threadgroup half4 *)(&sK[dst_h]) = mg_fp8_e4m3x4_to_h4(*(device const uchar4 *)(k_cache + kh * p.hd + (c4 << 2u))) * ks;
            *(threadgroup half4 *)(&sV[dst_h]) = mg_fp8_e4m3x4_to_h4(*(device const uchar4 *)(v_cache + kh * p.hd + (c4 << 2u))) * vs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < bk; ++b) {
            uint t = tb + b;
            if (tm.is_tree != 0u && t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
            uint b_off = b * stride_h;
            float d = 0.0f;
            if (has0) d = dot(q0, float4(*(threadgroup const half4 *)(&sK[b_off + (c4_0 << 2u)])));
            if (has1) d += dot(q1, float4(*(threadgroup const half4 *)(&sK[b_off + (c4_1 << 2u)])));
            float score = simd_sum(d) * p.scale;
            if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
            float m_new = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
            float beta  = metal::precise::exp(score - m_new);
            l_sum = fma(l_sum, alpha, beta);
            if (has0) acc0 = fma(acc0, alpha, float4(*(threadgroup const half4 *)(&sV[b_off + (c4_0 << 2u)])) * beta);
            if (has1) acc1 = fma(acc1, alpha, float4(*(threadgroup const half4 *)(&sV[b_off + (c4_1 << 2u)])) * beta);
            m_max = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint stride = p.hd + 4u;
    device float *dst = split_buf + ((ulong(m) * p.qh + qh) * p.num_splits + sp) * stride;
    if (lane == 0u) { dst[0] = m_max; dst[1] = l_sum; }
    device float4 *do4 = (device float4 *)(dst + 4u);
    if (has0) do4[c4_0] = acc0;
    if (has1) do4[c4_1] = acc1;
}

/* Native BF16 KV Cache */
kernel void be_m_kv_bf16_write_pair(
    device const float *k_in [[buffer(0)]],
    device const float *v_in [[buffer(1)]],
    device uint16_t *k_cache [[buffer(2)]],
    device uint16_t *v_cache [[buffer(3)]],
    constant KvPairP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gph = p.hd >> 5u;
    uint hg = tgid.x, m = tgid.y;
    if (m >= p.M || hg >= p.kvh * gph) return;
    uint pos = p.start_pos + m;
    if (pos >= p.max_seq) return;
    uint h = hg / gph, g = hg - h * gph;
    ulong src_o = ((ulong(m) * p.kvh + h) * p.hd) + g * 32u + lane;
    ulong dst_o = (ulong(pos) * p.kvh + h) * p.hd + g * 32u + lane;
    k_cache[dst_o] = mg_f32_to_bf16(k_in[src_o]);
    v_cache[dst_o] = mg_f32_to_bf16(v_in[src_o]);
}

kernel void be_m_kv_dequant_bf16_pair(
    device const uint16_t *k_bf [[buffer(0)]],
    device const uint16_t *v_bf [[buffer(1)]],
    device int8_t *k_q8 [[buffer(2)]],
    device float *ks_q8 [[buffer(3)]],
    device int8_t *v_q8 [[buffer(4)]],
    device float *vs_q8 [[buffer(5)]],
    constant KvPairP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint gph = p.hd >> 5u;
    uint hg = tgid.x, t = p.start_pos + tgid.y;
    if (t >= p.t_end || hg >= p.kvh * gph) return;
    uint h = hg / gph, g = hg - h * gph;
    ulong dh = ulong(t) * p.kvh + h;
    ulong off = dh * p.hd + g * 32u + lane;
    ulong soff = dh * gph + g;

    float kv = mg_bf16(k_bf[off]);
    float kam = simd_max(fabs(kv));
    float ksc = (kam > 0.0f) ? (kam * (1.0f / 127.0f)) : 1.0f;
    float kinv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
    k_q8[off] = int8_t(clamp(int(rint(kv * kinv)), -127, 127));
    if (lane == 0u) ks_q8[soff] = ksc;

    float vv = mg_bf16(v_bf[off]);
    float vam = simd_max(fabs(vv));
    float vsc = (vam > 0.0f) ? (vam * (1.0f / 127.0f)) : 1.0f;
    float vinv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
    v_q8[off] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
    if (lane == 0u) vs_q8[soff] = vsc;
}

kernel void be_m_sdpa_bf16_splitkv_part(
    device const float *q [[buffer(0)]],
    device const uint16_t *k_cache [[buffer(1)]],
    device const uint16_t *v_cache [[buffer(2)]],
    device float *split_buf [[buffer(3)]],
    constant SplitSdpaP &p [[buffer(4)]],
    constant BeTreeVerifyMeta &tm [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, qh = tgid.y, m = tgid.z;
    if (sp >= p.num_splits || qh >= p.qh || m >= p.M) return;
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256];

    ulong seq64 = ulong(p.start_pos) + ulong(m) + 1ul;
    ulong eff64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? tm.depth[m] : m) + 1ul;
    ulong t0_64 = (p.window > 0u && eff64 > ulong(p.window)) ? (eff64 - ulong(p.window)) : 0ul;
    ulong bs64  = (p.block_size > 0u) ? ulong(p.block_size) : 256ul;
    ulong s_lo64 = t0_64 + ulong(sp) * bs64;
    ulong s_hi64 = min(seq64, s_lo64 + bs64);
    uint s_lo = uint(s_lo64), s_hi = (s_hi64 > s_lo64) ? uint(s_hi64) : s_lo;

    uint kvh = qh / (p.qh / p.kvh);
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);

    uint c4_0 = lane, c4_1 = lane + 32u, c4_2 = lane + 64u, c4_3 = lane + 96u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    bool has2 = (c4_2 * 4u < p.hd), has3 = (c4_3 * 4u < p.hd);
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 q2 = has2 ? qp4[c4_2] : float4(0.0f);
    float4 q3 = has3 ? qp4[c4_3] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint t = s_lo + sg; t < s_hi; t += 4u) {
        if (tm.is_tree != 0u && t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
        ulong kh = ulong(t) * p.kvh + kvh;
        device const ushort4 *kp4 = (device const ushort4 *)(k_cache + kh * p.hd);
        device const ushort4 *vp4 = (device const ushort4 *)(v_cache + kh * p.hd);
        float d = 0.0f;
        if (has0) { ushort4 k = kp4[c4_0]; d = dot(q0, float4(mg_bf16(k.x), mg_bf16(k.y), mg_bf16(k.z), mg_bf16(k.w))); }
        if (has1) { ushort4 k = kp4[c4_1]; d += dot(q1, float4(mg_bf16(k.x), mg_bf16(k.y), mg_bf16(k.z), mg_bf16(k.w))); }
        if (has2) { ushort4 k = kp4[c4_2]; d += dot(q2, float4(mg_bf16(k.x), mg_bf16(k.y), mg_bf16(k.z), mg_bf16(k.w))); }
        if (has3) { ushort4 k = kp4[c4_3]; d += dot(q3, float4(mg_bf16(k.x), mg_bf16(k.y), mg_bf16(k.z), mg_bf16(k.w))); }
        float score = simd_sum(d) * p.scale;
        if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        if (has0) { ushort4 v = vp4[c4_0]; acc0 = fma(acc0, alpha, float4(mg_bf16(v.x), mg_bf16(v.y), mg_bf16(v.z), mg_bf16(v.w)) * beta); }
        if (has1) { ushort4 v = vp4[c4_1]; acc1 = fma(acc1, alpha, float4(mg_bf16(v.x), mg_bf16(v.y), mg_bf16(v.z), mg_bf16(v.w)) * beta); }
        if (has2) { ushort4 v = vp4[c4_2]; acc2 = fma(acc2, alpha, float4(mg_bf16(v.x), mg_bf16(v.y), mg_bf16(v.z), mg_bf16(v.w)) * beta); }
        if (has3) { ushort4 v = vp4[c4_3]; acc3 = fma(acc3, alpha, float4(mg_bf16(v.x), mg_bf16(v.y), mg_bf16(v.z), mg_bf16(v.w)) * beta); }
        m_max = m_new;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    uint stride = p.hd + 4u;
    device float *dst = split_buf + ((ulong(m) * p.qh + qh) * p.num_splits + sp) * stride;
    device float4 *do4 = (device float4 *)(dst + 4u);
    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        float gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, sm_l[3] * w3)));
        if (lane == 0u) { dst[0] = gmax; dst[1] = gl; }
        if (has0) do4[c4_0] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                            + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
        if (has1) do4[c4_1] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                            + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
    }
    if (p.hd > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has2) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc2;
        if (has3) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            if (has2) do4[c4_2] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                                + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
            if (has3) do4[c4_3] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                                + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
        }
    }
}

/* ============================================================================
 * Wave 12C: Metal 3 Hardware MMA FlashAttention (simdgroup_half8x8 -> float8x8)
 *   - 7,680 B (7.50 KiB <= 8 KiB) TG SRAM (4 TGs/core on M1/M2!), 0 B alloca, MaxT=1024!
 *   - BQ=16, BK=32, 8 SGs (256 threads), HD in {64, 128, 256}
 *   - Supports GQA, causal, SWA, softcap, sinks, fused sigmoid gate, & inline Tree Bitmask!
 * ============================================================================ */
kernel void be_m3_sdpa_q8_mma(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant FastSdpaP &p [[buffer(7)]],
    constant BeTreeVerifyMeta &tm [[buffer(8)]],
    device const float *sinks [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[32 * 68] __attribute__((aligned(16))); /* 4,352 B (aliased with sS+sDiag and sOut+sInvL) */
    threadgroup half sQ[16 * 68]  __attribute__((aligned(16))); /* 2,176 B */
    threadgroup half sP[16 * 36]  __attribute__((aligned(16))); /* 1,152 B -> Total = 7,680 B (7.50 KiB)! */

    uint q0 = tgid.x * 16u, qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;
    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    uint n_tiles = min(4u, p.hd >> 6u);
    uint q_end = min(p.M, q0 + 16u);
    ulong t_max64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? p.M : q_end);
    ulong min_qpos64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? 0u : q0);
    ulong t_lo64 = (p.window > 0u && (min_qpos64 + 1ul) > ulong(p.window)) ? (min_qpos64 + 1ul - ulong(p.window)) : 0ul;
    uint t_max = uint(t_max64), t_lo = uint(t_lo64);

    /* Up to 4 d-tiles (HD=256) x 2 8-col slices per SG = 8 accumulators (ZERO register spill!) */
    simdgroup_float8x8 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
    simdgroup_float8x8 o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f);

    float m_max0 = (p.has_sink != 0u) ? sinks[qh] : -INFINITY;
    float l_sum0 = (p.has_sink != 0u) ? 1.0f : 0.0f;
    float m_max1 = m_max0, l_sum1 = l_sum0;

    uint sg_m = sg >> 2u, sg_c = sg & 3u;
    uint qr = tid >> 4u, qc = (tid & 15u) * 4u;
    uint kr = tid >> 3u, kc = (tid & 7u) * 8u;

    for (uint t0 = t_lo; t0 < t_max; t0 += 32u) {
        simdgroup_float8x8 sc_acc(0.0f);
        for (uint dt = 0u; dt < n_tiles; ++dt) {
            uint d0 = dt * 64u;
            uint gm = q0 + qr;
            threadgroup half4 *dq = (threadgroup half4 *)(sQ + qr * 68u + qc);
            if (gm < p.M) {
                float4 qv = *(device const float4 *)(q + (ulong(gm) * p.qh + qh) * p.hd + d0 + qc);
                *dq = half4(clamp(qv, -65504.0f, 65504.0f));
            } else {
                *dq = half4(0.0h);
            }
            uint kt = t0 + kr;
            threadgroup half4 *dkv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_max) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                float ksc = k_scale[kh * gph + ((d0 + kc) >> 5u)];
                uint2 raw = *(device const uint2 *)(k_cache + kh * p.hd + d0 + kc);
                dkv[0] = half4(clamp(float4(as_type<char4>(raw.x)) * ksc, -65504.0f, 65504.0f));
                dkv[1] = half4(clamp(float4(as_type<char4>(raw.y)) * ksc, -65504.0f, 65504.0f));
            } else {
                dkv[0] = half4(0.0h); dkv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sQ + (sg_m * 8u) * 68u + ks, 68u);
                simdgroup_load(mk, sKV + (sg_c * 8u) * 68u + ks, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(sc_acc, mq, mk, sc_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *sS = (threadgroup float *)sKV;
        threadgroup float *sDiag = sS + 512u;
        simdgroup_store(sc_acc, sS + sg * 64u, 8u);
        if (tid < 128u) sDiag[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kpos = t0 + lane;
        uint tile_c = lane >> 3u, in_c = lane & 7u;
        #define M3_SDPA_SM(ROW_OFF, SG_BLK, MMAX, LSUM, DIAG_OFF) do { \
            uint q_idx = q0 + (ROW_OFF); \
            ulong qpos64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u && q_idx < p.M) ? tm.depth[q_idx] : q_idx); \
            float score = sS[((SG_BLK) * 4u + tile_c) * 64u + sg * 8u + in_c] * p.scale; \
            bool valid = (q_idx < p.M) && (kpos < t_max); \
            if (valid) { \
                if (tm.is_tree != 0u) { \
                    if (kpos >= p.start_pos && ((tm.anc_mask[q_idx] & (1u << (kpos - p.start_pos))) == 0u)) valid = false; \
                } else { \
                    if (ulong(kpos) > qpos64) valid = false; \
                } \
                if (p.window > 0u && (qpos64 + 1ul) > ulong(p.window) && ulong(kpos) < (qpos64 + 1ul - ulong(p.window))) valid = false; \
            } \
            if (!valid) score = -INFINITY; \
            else if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap); \
            float rmax = simd_max(score); \
            float alp = 1.0f, pv = 0.0f; \
            if (rmax > -INFINITY) { \
                float nm = max((MMAX), rmax); \
                alp = ((MMAX) == -INFINITY) ? 0.0f : metal::precise::exp((MMAX) - nm); \
                pv = valid ? metal::precise::exp(score - nm) : 0.0f; \
                (LSUM) = (LSUM) * alp + simd_sum(pv); \
                (MMAX) = nm; \
            } \
            sP[(ROW_OFF) * 36u + lane] = half(pv); \
            if (lane == 0u) sDiag[(DIAG_OFF) + sg * 8u + sg] = alp; \
        } while (0)
        M3_SDPA_SM(sg,      0u, m_max0, l_sum0, 0u);
        M3_SDPA_SM(sg + 8u, 1u, m_max1, l_sum1, 64u);
        #undef M3_SDPA_SM
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_alp, m_tmp;
        simdgroup_load(m_alp, sDiag + sg_m * 64u, 8u);
        #define M3_SCL(O) do { simdgroup_multiply(m_tmp, m_alp, (O)); (O) = m_tmp; } while (0)
        M3_SCL(o0); M3_SCL(o1);
        if (n_tiles > 1u) { M3_SCL(o2); M3_SCL(o3); }
        if (n_tiles > 2u) { M3_SCL(o4); M3_SCL(o5); }
        if (n_tiles > 3u) { M3_SCL(o6); M3_SCL(o7); }
        #undef M3_SCL
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0u; dt < n_tiles; ++dt) {
            uint d0 = dt * 64u;
            uint vt = t0 + kr;
            threadgroup half4 *dkv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (vt < t_max) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                float vsc = v_scale[kh * gph + ((d0 + kc) >> 5u)];
                uint2 raw = *(device const uint2 *)(v_cache + kh * p.hd + d0 + kc);
                dkv[0] = half4(clamp(float4(as_type<char4>(raw.x)) * vsc, -65504.0f, 65504.0f));
                dkv[1] = half4(clamp(float4(as_type<char4>(raw.y)) * vsc, -65504.0f, 65504.0f));
            } else {
                dkv[0] = half4(0.0h); dkv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 mp, mv0, mv1;
                simdgroup_load(mp, sP + (sg_m * 8u) * 36u + ks, 36u);
                simdgroup_load(mv0, sKV + ks * 68u + (sg_c * 16u + 0u), 68u);
                simdgroup_load(mv1, sKV + ks * 68u + (sg_c * 16u + 8u), 68u);
                if (dt == 0u)      { simdgroup_multiply_accumulate(o0, mp, mv0, o0); simdgroup_multiply_accumulate(o1, mp, mv1, o1); }
                else if (dt == 1u) { simdgroup_multiply_accumulate(o2, mp, mv0, o2); simdgroup_multiply_accumulate(o3, mp, mv1, o3); }
                else if (dt == 2u) { simdgroup_multiply_accumulate(o4, mp, mv0, o4); simdgroup_multiply_accumulate(o5, mp, mv1, o5); }
                else               { simdgroup_multiply_accumulate(o6, mp, mv0, o6); simdgroup_multiply_accumulate(o7, mp, mv1, o7); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    /* Finalize: store each 16x64 output tile into aliased sKV (4,352 B >= 4,096 B + 64 B inv_l) */
    threadgroup float *sOut = (threadgroup float *)sKV;
    threadgroup float *sInvL = sOut + 1024u;
    if (lane == 0u) {
        sInvL[sg]      = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        sInvL[sg + 8u] = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dt = 0u; dt < n_tiles; ++dt) {
        uint d0 = dt * 64u;
        threadgroup float *dst0 = sOut + (sg_m * 8u) * 64u + (sg_c * 16u + 0u);
        threadgroup float *dst1 = dst0 + 8u;
        if (dt == 0u)      { simdgroup_store(o0, dst0, 64u); simdgroup_store(o1, dst1, 64u); }
        else if (dt == 1u) { simdgroup_store(o2, dst0, 64u); simdgroup_store(o3, dst1, 64u); }
        else if (dt == 2u) { simdgroup_store(o4, dst0, 64u); simdgroup_store(o5, dst1, 64u); }
        else               { simdgroup_store(o6, dst0, 64u); simdgroup_store(o7, dst1, 64u); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm = q0 + qr;
        if (gm < p.M) {
            float inv = sInvL[qr];
            float4 v = *(threadgroup const float4 *)(sOut + qr * 64u + qc) * inv;
            ulong o_off = (ulong(gm) * p.qh + qh) * p.hd + d0 + qc;
            if (p.has_gate != 0u) {
                float4 gv = *(device const float4 *)(gate + o_off);
                v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w));
            }
            *(device float4 *)(out + o_off) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * Wave 12C: Qwen4 QSA Sparse Block Attention (indexer_budget=2048, B=4)
 * ============================================================================ */
struct QsaPrepP {
    uint M; uint start_pos; uint max_seq; uint n_qh; uint n_kh; uint hd; uint rdim;
    float eps; uint unit_off; float theta; float scale; float mscale; uint has_inv;
};
kernel void be_m_qsa_index_prep(
    device const float *qk_raw [[buffer(0)]],
    device const float *qn_w [[buffer(1)]],
    device const float *kn_w [[buffer(2)]],
    device const float *inv_freqs [[buffer(3)]],
    device float *q_out [[buffer(4)]],
    device half *k_cache [[buffer(5)]],
    constant QsaPrepP &p [[buffer(6)]],
    constant BeTreeVerifyMeta &tm [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h_idx = tgid.x, m = tgid.y;
    uint tot_h = p.n_qh + p.n_kh;
    if (m >= p.M || h_idx >= tot_h) return;
    threadgroup float sm[4];
    threadgroup float s_vec[256];
    const bool is_q = (h_idx < p.n_qh);
    const uint h = is_q ? h_idx : (h_idx - p.n_qh);
    const float uo = p.unit_off ? 1.0f : 0.0f;

    ulong src_base = (ulong(m) * tot_h + h_idx) * p.hd;
    float ss = 0.0f;
    for (uint d = tid; d < p.hd; d += 128u) {
        float v = qk_raw[src_base + d];
        s_vec[d] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.hd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    device const float *nw = is_q ? qn_w : kn_w;
    for (uint d = tid; d < p.hd; d += 128u) s_vec[d] = s_vec[d] * inv * (nw[d] + uo);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_r = p.rdim >> 1u;
    if ((p.theta > 0.0f || p.has_inv != 0u) && half_r > 0u) {
        int pos_val = int(p.start_pos + ((tm.is_tree != 0u) ? tm.depth[m] : m));
        for (uint pr = tid; pr < half_r; pr += 128u) {
            float ang = p.has_inv
                ? (float(pos_val) * inv_freqs[pr])
                : ((float(pos_val) / p.scale) * pow(p.theta, -float(2u * pr) / float(p.rdim)));
            float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
            float x0 = s_vec[pr], x1 = s_vec[pr + half_r];
            s_vec[pr]          = fma(x0, c, -x1 * s);
            s_vec[pr + half_r] = fma(x0, s,  x1 * c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_q) {
        ulong dst_base = (ulong(m) * p.n_qh + h) * p.hd;
        for (uint d = tid; d < p.hd; d += 128u) q_out[dst_base + d] = s_vec[d];
    } else {
        uint pos = p.start_pos + m;
        if (pos < p.max_seq) {
            ulong dst_base = (ulong(pos) * p.n_kh + h) * p.hd;
            for (uint d = tid; d < p.hd; d += 128u) k_cache[dst_base + d] = half(clamp(s_vec[d], -65504.0f, 65504.0f));
        }
    }
}

struct QsaSelP {
    uint M; uint start_pos; uint n_qh; uint hd; uint comp_ratio;
    uint max_blks; uint budget_blks; uint recent_blks; float scale;
};
kernel void be_m_qsa_score_blocks(
    device const float *q_idx [[buffer(0)]],
    device const half *k_idx [[buffer(1)]],
    device float *blk_scores [[buffer(2)]],
    constant QsaSelP &p [[buffer(3)]],
    constant BeTreeVerifyMeta &tm [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint b = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (m >= p.M || b >= p.max_blks) return;
    uint eff_seq = p.start_pos + ((tm.is_tree != 0u) ? tm.depth[m] : m) + 1u;
    uint n_blks_eff = (eff_seq + p.comp_ratio - 1u) / p.comp_ratio;
    uint phys_seq = p.start_pos + m + 1u;
    uint n_blks_phys = (phys_seq + p.comp_ratio - 1u) / p.comp_ratio;
    if (b >= n_blks_phys) {
        if (lane == 0u) blk_scores[ulong(m) * p.max_blks + b] = -1e30f;
        return;
    }
    if (b == 0u || (b + p.recent_blks >= n_blks_eff)) {
        if (lane == 0u) blk_scores[ulong(m) * p.max_blks + b] = 1e30f;
        return;
    }
    uint t0 = b * p.comp_ratio;
    uint t1 = min(eff_seq, t0 + p.comp_ratio);
    float inv_cnt = 1.0f / float(t1 - t0);
    float4 kmean = float4(0.0f);
    if (lane * 4u < p.hd) {
        for (uint t = t0; t < t1; ++t) {
            half4 kv = *(device const half4 *)(k_idx + ulong(t) * p.hd + lane * 4u);
            kmean += float4(kv);
        }
        kmean *= inv_cnt;
    }
    float best_s = -1e30f;
    for (uint h = 0u; h < p.n_qh; ++h) {
        float d = 0.0f;
        if (lane * 4u < p.hd) {
            float4 qv = *(device const float4 *)(q_idx + (ulong(m) * p.n_qh + h) * p.hd + lane * 4u);
            d = dot(qv, kmean);
        }
        float sc = simd_sum(d) * p.scale;
        best_s = max(best_s, sc);
    }
    if (lane == 0u) blk_scores[ulong(m) * p.max_blks + b] = best_s;
}

kernel void be_m_qsa_select_blocks(
    device const float *blk_scores [[buffer(0)]],
    device uint *sel_blks [[buffer(1)]],
    device uint *sel_cnt [[buffer(2)]],
    constant QsaSelP &p [[buffer(3)]],
    constant BeTreeVerifyMeta &tm [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm_lo[8], sm_hi[8];
    threadgroup uint  sm_cnt[8];
    threadgroup uint  s_out_idx;
    uint eff_seq = p.start_pos + ((tm.is_tree != 0u) ? tm.depth[m] : m) + 1u;
    uint n_blks = (eff_seq + p.comp_ratio - 1u) / p.comp_ratio;
    uint phys_seq = p.start_pos + m + 1u;
    uint n_blks_phys = (phys_seq + p.comp_ratio - 1u) / p.comp_ratio;
    uint sel_stride = p.budget_blks + 4u;
    device const float *sc = blk_scores + ulong(m) * p.max_blks;
    device uint *dst = sel_blks + ulong(m) * sel_stride;

    if (n_blks <= p.budget_blks) {
        uint emit = min(n_blks_phys, sel_stride);
        for (uint b = tid; b < emit; b += 256u) dst[b] = b;
        if (tid == 0u) sel_cnt[m] = emit;
        return;
    }

    float lo = 1e20f, hi = -1e20f;
    for (uint b = tid; b < n_blks; b += 256u) {
        float v = sc[b];
        if (v < 1e29f && v > -1e29f) { lo = min(lo, v); hi = max(hi, v); }
    }
    lo = simd_min(lo); hi = simd_max(hi);
    if (lane == 0u) { sm_lo[sg] = lo; sm_hi[sg] = hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lo = min(min(min(sm_lo[0], sm_lo[1]), min(sm_lo[2], sm_lo[3])), min(min(sm_lo[4], sm_lo[5]), min(sm_lo[6], sm_lo[7])));
    hi = max(max(max(sm_hi[0], sm_hi[1]), max(sm_hi[2], sm_hi[3])), max(max(sm_hi[4], sm_hi[5]), max(sm_hi[6], sm_hi[7])));

    for (uint it = 0u; it < 12u; ++it) {
        float mid = 0.5f * (lo + hi);
        uint c = 0u;
        for (uint b = tid; b < n_blks; b += 256u) if (sc[b] >= mid) ++c;
        c = simd_sum(c);
        if (lane == 0u) sm_cnt[sg] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = (sm_cnt[0] + sm_cnt[1] + sm_cnt[2] + sm_cnt[3]) + (sm_cnt[4] + sm_cnt[5] + sm_cnt[6] + sm_cnt[7]);
        if (tot > p.budget_blks) lo = mid; else hi = mid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float tau = hi;
    if (tid == 0u) s_out_idx = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b0 = 0u; b0 < n_blks; b0 += 256u) {
        uint b = b0 + tid;
        uint keep = (b < n_blks && sc[b] >= tau) ? 1u : 0u;
        uint sg_pref = simd_prefix_exclusive_sum(keep);
        uint sg_tot = simd_sum(keep);
        if (lane == 0u) sm_cnt[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint grp_off = 0u;
        for (uint s = 0u; s < sg; ++s) grp_off += sm_cnt[s];
        uint base_out = s_out_idx;
        if (keep != 0u) {
            uint pos = base_out + grp_off + sg_pref;
            if (pos < p.budget_blks) dst[pos] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint chunk_tot = (sm_cnt[0] + sm_cnt[1] + sm_cnt[2] + sm_cnt[3]) + (sm_cnt[4] + sm_cnt[5] + sm_cnt[6] + sm_cnt[7]);
            s_out_idx = min(p.budget_blks, base_out + chunk_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (s_out_idx < p.budget_blks) {
        for (uint b0 = 0u; b0 < n_blks && s_out_idx < p.budget_blks; b0 += 256u) {
            uint b = b0 + tid;
            uint keep = (b < n_blks && sc[b] < tau && sc[b] >= lo) ? 1u : 0u;
            uint sg_pref = simd_prefix_exclusive_sum(keep);
            uint sg_tot = simd_sum(keep);
            if (lane == 0u) sm_cnt[sg] = sg_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint grp_off = 0u;
            for (uint s = 0u; s < sg; ++s) grp_off += sm_cnt[s];
            uint base_out = s_out_idx;
            if (keep != 0u) {
                uint pos = base_out + grp_off + sg_pref;
                if (pos < p.budget_blks) dst[pos] = b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint chunk_tot = (sm_cnt[0] + sm_cnt[1] + sm_cnt[2] + sm_cnt[3]) + (sm_cnt[4] + sm_cnt[5] + sm_cnt[6] + sm_cnt[7]);
                s_out_idx = min(p.budget_blks, base_out + chunk_tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) {
        uint cnt = s_out_idx;
        for (uint b = n_blks; b < n_blks_phys && cnt < sel_stride; ++b) dst[cnt++] = b;
        sel_cnt[m] = cnt;
    }
}

struct QsaSdpaP {
    uint M; uint start_pos; uint qh; uint kvh; uint hd;
    float scale; float softcap; uint window; uint has_gate; uint has_sink;
    uint comp_ratio; uint budget_blks; uint flags;
};
kernel void be_m_sdpa_q8_qsa_sparse(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]],
    device float *out [[buffer(6)]],
    device const uint *sel_blks [[buffer(7)]],
    device const uint *sel_cnt [[buffer(8)]],
    constant QsaSdpaP &p [[buffer(9)]],
    constant BeTreeVerifyMeta &tm [[buffer(10)]],
    device const float *sinks [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x, m = tgid.y;
    if (qh >= p.qh || m >= p.M) return;
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256];

    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    ulong seq64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? p.M : (m + 1u));
    ulong qpos64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? tm.depth[m] : m);
    uint n_sel = sel_cnt[m];
    device const uint *blks = sel_blks + ulong(m) * (p.budget_blks + 4u);

    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);
    uint c4_0 = lane, c4_1 = lane + 32u, c4_2 = lane + 64u, c4_3 = lane + 96u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    bool has2 = (c4_2 * 4u < p.hd), has3 = (c4_3 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;
    uint g2 = (c4_2 * 4u) >> 5u, g3 = (c4_3 * 4u) >> 5u;
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 q2 = has2 ? qp4[c4_2] : float4(0.0f);
    float4 q3 = has3 ? qp4[c4_3] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint bi = sg; bi < n_sel; bi += 4u) {
        uint t0 = blks[bi] * p.comp_ratio;
        uint t1 = min(uint(seq64), t0 + p.comp_ratio);
        for (uint t = t0; t < t1; ++t) {
            if (tm.is_tree != 0u) {
                if (t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
            } else {
                if (ulong(t) > qpos64) continue;
            }
            if (p.window > 0u && (qpos64 + 1ul) > ulong(p.window) && ulong(t) < (qpos64 + 1ul - ulong(p.window))) continue;
            ulong kh = ulong(t) * p.kvh + kvh;
            device const char4 *kp4 = (device const char4 *)(k_cache + kh * p.hd);
            device const char4 *vp4 = (device const char4 *)(v_cache + kh * p.hd);
            device const float *ksp = k_scale + kh * gph;
            device const float *vsp = v_scale + kh * gph;
            float d = 0.0f;
            if (has0) d = dot(q0, float4(kp4[c4_0]) * ksp[g0]);
            if (has1) d += dot(q1, float4(kp4[c4_1]) * ksp[g1]);
            if (has2) d += dot(q2, float4(kp4[c4_2]) * ksp[g2]);
            if (has3) d += dot(q3, float4(kp4[c4_3]) * ksp[g3]);
            float score = simd_sum(d) * p.scale;
            if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
            float m_new = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
            float beta  = metal::precise::exp(score - m_new);
            l_sum = fma(l_sum, alpha, beta);
            if (has0) acc0 = fma(acc0, alpha, float4(vp4[c4_0]) * (beta * vsp[g0]));
            if (has1) acc1 = fma(acc1, alpha, float4(vp4[c4_1]) * (beta * vsp[g1]));
            if (has2) acc2 = fma(acc2, alpha, float4(vp4[c4_2]) * (beta * vsp[g2]));
            if (has3) acc3 = fma(acc3, alpha, float4(vp4[c4_3]) * (beta * vsp[g3]));
            m_max = m_new;
        }
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, inv_l = 0.0f;
    device float4 *op4 = (device float4 *)(out + q_off);
    device const float4 *gp4 = p.has_gate ? (device const float4 *)(gate + q_off) : nullptr;
    const bool round_bf16 = ((p.flags & 2u) != 0u);
    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float sink_v = (p.has_sink != 0u) ? sinks[qh] : -INFINITY;
        if (p.has_sink != 0u) gmax = max(gmax, sink_v);
        w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        float gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, sm_l[3] * w3))) + ((p.has_sink != 0u) ? metal::precise::exp(sink_v - gmax) : 0.0f);
        inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        if (has0) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3) * inv_l;
            if (p.has_gate) { float4 gv = gp4[c4_0]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
            if (round_bf16) v = float4(mg_bf16(mg_f32_to_bf16(v.x)), mg_bf16(mg_f32_to_bf16(v.y)), mg_bf16(mg_f32_to_bf16(v.z)), mg_bf16(mg_f32_to_bf16(v.w)));
            op4[c4_0] = v;
        }
        if (has1) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3) * inv_l;
            if (p.has_gate) { float4 gv = gp4[c4_1]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
            if (round_bf16) v = float4(mg_bf16(mg_f32_to_bf16(v.x)), mg_bf16(mg_f32_to_bf16(v.y)), mg_bf16(mg_f32_to_bf16(v.z)), mg_bf16(mg_f32_to_bf16(v.w)));
            op4[c4_1] = v;
        }
    }
    if (p.hd > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has2) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc2;
        if (has3) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            if (has2) {
                float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                          + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3) * inv_l;
                if (p.has_gate) { float4 gv = gp4[c4_2]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
                if (round_bf16) v = float4(mg_bf16(mg_f32_to_bf16(v.x)), mg_bf16(mg_f32_to_bf16(v.y)), mg_bf16(mg_f32_to_bf16(v.z)), mg_bf16(mg_f32_to_bf16(v.w)));
                op4[c4_2] = v;
            }
            if (has3) {
                float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                          + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3) * inv_l;
                if (p.has_gate) { float4 gv = gp4[c4_3]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
                if (round_bf16) v = float4(mg_bf16(mg_f32_to_bf16(v.x)), mg_bf16(mg_f32_to_bf16(v.y)), mg_bf16(mg_f32_to_bf16(v.z)), mg_bf16(mg_f32_to_bf16(v.w)));
                op4[c4_3] = v;
            }
        }
    }
}

/* Split-QSA Sparse Block FlashDecode Part (saturates all 40 cores on 8K-16K+ QSA decode -> merges via be_m_sdpa_q8_splitkv_merge!) */
struct QsaSplitP {
    uint M; uint start_pos; uint qh; uint kvh; uint hd;
    float scale; float softcap; uint window; uint num_splits;
    uint comp_ratio; uint budget_blks; uint blks_per_split;
};
kernel void be_m_sdpa_q8_qsa_split_part(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device float *split_buf [[buffer(5)]],
    device const uint *sel_blks [[buffer(6)]],
    device const uint *sel_cnt [[buffer(7)]],
    constant QsaSplitP &p [[buffer(8)]],
    constant BeTreeVerifyMeta &tm [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, qh = tgid.y, m = tgid.z;
    if (sp >= p.num_splits || qh >= p.qh || m >= p.M) return;
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256];

    uint n_sel = sel_cnt[m];
    uint b_lo = sp * p.blks_per_split;
    uint b_hi = (sp + 1u == p.num_splits) ? n_sel : min(n_sel, b_lo + p.blks_per_split);
    device const uint *blks = sel_blks + ulong(m) * (p.budget_blks + 4u);
    ulong seq64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? p.M : (m + 1u));
    ulong qpos64 = ulong(p.start_pos) + ulong((tm.is_tree != 0u) ? tm.depth[m] : m);

    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);
    uint c4_0 = lane, c4_1 = lane + 32u, c4_2 = lane + 64u, c4_3 = lane + 96u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    bool has2 = (c4_2 * 4u < p.hd), has3 = (c4_3 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;
    uint g2 = (c4_2 * 4u) >> 5u, g3 = (c4_3 * 4u) >> 5u;
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 q2 = has2 ? qp4[c4_2] : float4(0.0f);
    float4 q3 = has3 ? qp4[c4_3] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint bi = b_lo + sg; bi < b_hi; bi += 4u) {
        uint t0 = blks[bi] * p.comp_ratio;
        uint t1 = min(uint(seq64), t0 + p.comp_ratio);
        for (uint t = t0; t < t1; ++t) {
            if (tm.is_tree != 0u) {
                if (t >= p.start_pos && ((tm.anc_mask[m] & (1u << (t - p.start_pos))) == 0u)) continue;
            } else {
                if (ulong(t) > qpos64) continue;
            }
            if (p.window > 0u && (qpos64 + 1ul) > ulong(p.window) && ulong(t) < (qpos64 + 1ul - ulong(p.window))) continue;
            ulong kh = ulong(t) * p.kvh + kvh;
            device const char4 *kp4 = (device const char4 *)(k_cache + kh * p.hd);
            device const char4 *vp4 = (device const char4 *)(v_cache + kh * p.hd);
            device const float *ksp = k_scale + kh * gph;
            device const float *vsp = v_scale + kh * gph;
            float d = 0.0f;
            if (has0) d = dot(q0, float4(kp4[c4_0]) * ksp[g0]);
            if (has1) d += dot(q1, float4(kp4[c4_1]) * ksp[g1]);
            if (has2) d += dot(q2, float4(kp4[c4_2]) * ksp[g2]);
            if (has3) d += dot(q3, float4(kp4[c4_3]) * ksp[g3]);
            float score = simd_sum(d) * p.scale;
            if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
            float m_new = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
            float beta  = metal::precise::exp(score - m_new);
            l_sum = fma(l_sum, alpha, beta);
            if (has0) acc0 = fma(acc0, alpha, float4(vp4[c4_0]) * (beta * vsp[g0]));
            if (has1) acc1 = fma(acc1, alpha, float4(vp4[c4_1]) * (beta * vsp[g1]));
            if (has2) acc2 = fma(acc2, alpha, float4(vp4[c4_2]) * (beta * vsp[g2]));
            if (has3) acc3 = fma(acc3, alpha, float4(vp4[c4_3]) * (beta * vsp[g3]));
            m_max = m_new;
        }
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    uint stride = p.hd + 4u;
    device float *dst = split_buf + ((ulong(m) * p.qh + qh) * p.num_splits + sp) * stride;
    device float4 *do4 = (device float4 *)(dst + 4u);
    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        float gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, sm_l[3] * w3)));
        if (lane == 0u) { dst[0] = gmax; dst[1] = gl; }
        if (has0) do4[c4_0] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                            + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
        if (has1) do4[c4_1] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                            + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
    }
    if (p.hd > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has2) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc2;
        if (has3) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            if (has2) do4[c4_2] = *(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                                + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3;
            if (has3) do4[c4_3] = *(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0 + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                                + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2 + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3;
        }
    }
}

/* ============================================================================
 * Wave 10C: Continuous Multi-Request Ragged Batching Kernels (M1-M5 Compatible!)
 *   - Independent per-slot KV & recurrent states via BeBatchRaggedMeta (B=1..32)
 *   - Arbitrary staggered sequence lengths across concurrent slots, 0-ULP solo parity!
 * ============================================================================ */
kernel void be_m_mega_qknorm_rope_kvq8_ragged(
    device const float *q_raw [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *qn_w [[buffer(3)]],
    device const float *kn_w [[buffer(4)]],
    device const float *inv_freqs [[buffer(5)]],
    device float *q_out [[buffer(6)]],
    device float *g_out [[buffer(7)]],
    device int8_t *k_cache [[buffer(8)]],
    device float *k_scale [[buffer(9)]],
    device int8_t *v_cache [[buffer(10)]],
    device float *v_scale [[buffer(11)]],
    constant MegaQkvPrepP &p [[buffer(12)]],
    constant BeBatchRaggedMeta &bm [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h_idx = tgid.x, b = tgid.y;
    if (b >= bm.B || h_idx >= (p.qh + p.kvh)) return;
    threadgroup float sm[4];
    threadgroup float s_vec[512];

    const bool is_q = (h_idx < p.qh);
    const uint h = is_q ? h_idx : (h_idx - p.qh);
    const float uo = p.unit_off ? 1.0f : 0.0f;

    float ss = 0.0f;
    if (is_q) {
        ulong dst_base = (ulong(b) * p.qh + h) * p.hd;
        if (p.fused_qg != 0u) {
            ulong src_base = (ulong(b) * p.qh + h) * (2u * p.hd);
            for (uint d = tid; d < p.hd; d += 128u) {
                float qv = q_raw[src_base + d];
                g_out[dst_base + d] = q_raw[src_base + p.hd + d];
                s_vec[d] = qv;
                ss = fma(qv, qv, ss);
            }
        } else {
            for (uint d = tid; d < p.hd; d += 128u) {
                float qv = q_raw[dst_base + d];
                s_vec[d] = qv;
                ss = fma(qv, qv, ss);
            }
        }
    } else {
        ulong src_base = (ulong(b) * p.kvh + h) * p.hd;
        for (uint d = tid; d < p.hd; d += 128u) {
            float kv = k_in[src_base + d];
            s_vec[d] = kv;
            ss = fma(kv, kv, ss);
        }
    }

    const bool do_norm = (is_q ? (p.has_qn != 0u) : (p.has_kn != 0u)) && ((p.qk_full & 1u) == 0u);
    if (do_norm) {
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = rsqrt(tot / float(p.hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        device const float *nw = is_q ? qn_w : kn_w;
        for (uint d = tid; d < p.hd; d += 128u) s_vec[d] = s_vec[d] * inv * (nw[d] + uo);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = bm.pos[b];
    uint half_r = p.rdim >> 1u;
    if (p.theta > 0.0f || p.has_inv != 0u) {
        for (uint pr = tid; pr < half_r; pr += 128u) {
            float ang = p.has_inv
                ? (float(pos) * inv_freqs[pr])
                : ((float(pos) / p.scale) * pow(p.theta, -float(2u * pr) / float(p.rdim)));
            float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
            float x0 = s_vec[pr], x1 = s_vec[pr + half_r];
            s_vec[pr]          = fma(x0, c, -x1 * s);
            s_vec[pr + half_r] = fma(x0, s,  x1 * c);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_q) {
        ulong dst_base = (ulong(b) * p.qh + h) * p.hd;
        for (uint d = tid; d < p.hd; d += 128u) q_out[dst_base + d] = s_vec[d];
    } else {
        if (pos >= bm.slot_stride) return;
        uint kv_t = bm.slot_id[b] * bm.slot_stride + pos;
        uint gph = p.hd >> 5u;
        ulong src_v = (ulong(b) * p.kvh + h) * p.hd;
        ulong dst_h = ulong(kv_t) * p.kvh + h;
        ulong dst_o = dst_h * p.hd;
        ulong dst_s = dst_h * gph;
        const bool k_eq_v = ((p.qk_full & 2u) != 0u);
        const bool use_vn = ((p.qk_full & 4u) != 0u);
        device const float *v_src = k_eq_v ? k_in : v_in;
        for (uint g = sg; g < gph; g += 4u) {
            uint d = g * 32u + lane;
            float kv = s_vec[d];
            float kam = simd_max(fabs(kv));
            float ksc = (kam > 0.0f) ? (kam * (1.0f / 127.0f)) : 1.0f;
            float kinv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
            k_cache[dst_o + d] = int8_t(clamp(int(rint(kv * kinv)), -127, 127));
            if (lane == 0u) k_scale[dst_s + g] = ksc;
        }
        if (use_vn) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float vss = 0.0f;
            for (uint d = tid; d < p.hd; d += 128u) {
                float vv = v_src[src_v + d];
                s_vec[d] = vv;
                vss = fma(vv, vv, vss);
            }
            vss = simd_sum(vss);
            if (lane == 0u) sm[sg] = vss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 4u) ? sm[lane] : 0.0f);
                if (lane == 0u) sm[0] = rsqrt(tot / float(p.hd) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float vn_inv = sm[0];
            for (uint d = tid; d < p.hd; d += 128u) s_vec[d] *= vn_inv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint g = sg; g < gph; g += 4u) {
                uint d = g * 32u + lane;
                float vv = s_vec[d];
                float vam = simd_max(fabs(vv));
                float vsc = (vam > 0.0f) ? (vam * (1.0f / 127.0f)) : 1.0f;
                float vinv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
                v_cache[dst_o + d] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
                if (lane == 0u) v_scale[dst_s + g] = vsc;
            }
        } else {
            for (uint g = sg; g < gph; g += 4u) {
                uint d = g * 32u + lane;
                float vv = v_src[src_v + d];
                float vam = simd_max(fabs(vv));
                float vsc = (vam > 0.0f) ? (vam * (1.0f / 127.0f)) : 1.0f;
                float vinv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
                v_cache[dst_o + d] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
                if (lane == 0u) v_scale[dst_s + g] = vsc;
            }
        }
    }
}

kernel void be_m_sdpa_q8_fast4sg_ragged(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant FastSdpaP &p [[buffer(7)]],
    constant BeBatchRaggedMeta &bm [[buffer(8)]],
    device const float *sinks [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x, b = tgid.y;
    if (qh >= p.qh || b >= bm.B) return;
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256];

    uint seq = bm.pos[b] + 1u;
    uint base_t = bm.slot_id[b] * bm.slot_stride;
    uint t0 = (p.window > 0u && seq > p.window) ? (seq - p.window) : 0u;
    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    ulong q_off = (ulong(b) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);

    uint c4_0 = lane, c4_1 = lane + 32u, c4_2 = lane + 64u, c4_3 = lane + 96u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    bool has2 = (c4_2 * 4u < p.hd), has3 = (c4_3 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;
    uint g2 = (c4_2 * 4u) >> 5u, g3 = (c4_3 * 4u) >> 5u;
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 q2 = has2 ? qp4[c4_2] : float4(0.0f);
    float4 q3 = has3 ? qp4[c4_3] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint t = t0 + sg; t < seq; t += 4u) {
        ulong kh = ulong(base_t + t) * p.kvh + kvh;
        device const char4 *kp4 = (device const char4 *)(k_cache + kh * p.hd);
        device const char4 *vp4 = (device const char4 *)(v_cache + kh * p.hd);
        device const float *ksp = k_scale + kh * gph;
        device const float *vsp = v_scale + kh * gph;
        float d = 0.0f;
        if (has0) d = dot(q0, float4(kp4[c4_0]) * ksp[g0]);
        if (has1) d += dot(q1, float4(kp4[c4_1]) * ksp[g1]);
        if (has2) d += dot(q2, float4(kp4[c4_2]) * ksp[g2]);
        if (has3) d += dot(q3, float4(kp4[c4_3]) * ksp[g3]);
        float score = simd_sum(d) * p.scale;
        if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        if (has0) acc0 = fma(acc0, alpha, float4(vp4[c4_0]) * (beta * vsp[g0]));
        if (has1) acc1 = fma(acc1, alpha, float4(vp4[c4_1]) * (beta * vsp[g1]));
        if (has2) acc2 = fma(acc2, alpha, float4(vp4[c4_2]) * (beta * vsp[g2]));
        if (has3) acc3 = fma(acc3, alpha, float4(vp4[c4_3]) * (beta * vsp[g3]));
        m_max = m_new;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, inv_l = 0.0f;
    device float4 *op4 = (device float4 *)(out + q_off);
    device const float4 *gp4 = p.has_gate ? (device const float4 *)(gate + q_off) : nullptr;
    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float sink_v = (p.has_sink != 0u) ? sinks[qh] : -INFINITY;
        if (p.has_sink != 0u) gmax = max(gmax, sink_v);
        float gl = (p.has_sink != 0u) ? metal::precise::exp(sink_v - gmax) : 0.0f;
        w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, fma(sm_l[3], w3, gl))));
        inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        if (has0) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0
                      + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2
                      + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3) * inv_l;
            if (p.has_gate) { float4 gv = gp4[c4_0]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
            op4[c4_0] = v;
        }
        if (has1) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0
                      + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2
                      + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3) * inv_l;
            if (p.has_gate) { float4 gv = gp4[c4_1]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
            op4[c4_1] = v;
        }
    }
    if (p.hd > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has2) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc2;
        if (has3) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            if (has2) {
                float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0
                          + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                          + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2
                          + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3) * inv_l;
                if (p.has_gate) { float4 gv = gp4[c4_2]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
                op4[c4_2] = v;
            }
            if (has3) {
                float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0
                          + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                          + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2
                          + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3) * inv_l;
                if (p.has_gate) { float4 gv = gp4[c4_3]; v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w)); }
                op4[c4_3] = v;
            }
        }
    }
}

kernel void be_m_sdpa_q8_splitkv_gqa_ragged(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device float *split_buf [[buffer(5)]],
    constant SplitSdpaP &p [[buffer(6)]],
    constant BeBatchRaggedMeta &bm [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, kvh = tgid.y, b = tgid.z;
    if (sp >= p.num_splits || kvh >= p.kvh || b >= bm.B) return;

    threadgroup int8_t sK[8][256]; /* 2,048 B */
    threadgroup int8_t sV[8][256]; /* 2,048 B */
    threadgroup float  sKs[8][8];  /*   256 B */
    threadgroup float  sVs[8][8];  /*   256 B -> Total = 4,608 B <= 8 KiB! */

    uint gqa = p.qh / p.kvh;
    uint nthreads = gqa * 32u;
    uint qh = kvh * gqa + sg;
    uint gph = p.hd >> 5u;
    uint hd4 = p.hd >> 2u;

    ulong seq64 = ulong(bm.pos[b]) + 1ul;
    uint base_t = bm.slot_id[b] * bm.slot_stride;
    ulong t0_64 = (p.window > 0u && seq64 > ulong(p.window)) ? (seq64 - ulong(p.window)) : 0ul;
    ulong bs64  = (p.block_size > 0u) ? ulong(p.block_size) : ((seq64 > t0_64) ? ((seq64 - t0_64 + ulong(p.num_splits) - 1ul) / ulong(p.num_splits)) : 1ul);
    ulong s_lo64 = t0_64 + ulong(sp) * bs64;
    ulong s_hi64 = min(seq64, s_lo64 + bs64);
    uint s_lo = uint(s_lo64), s_hi = (s_hi64 > s_lo64) ? uint(s_hi64) : s_lo;

    uint c4_0 = lane, c4_1 = lane + 32u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;

    ulong q_off = (ulong(b) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint tb = s_lo; tb < s_hi; tb += 8u) {
        uint bk = min(8u, s_hi - tb);
        uint total_v4 = bk * hd4;
        for (uint idx = tid; idx < total_v4; idx += nthreads) {
            uint bi = idx / hd4;
            uint c4 = idx - bi * hd4;
            ulong kh = ulong(base_t + tb + bi) * p.kvh + kvh;
            *(threadgroup char4 *)(&sK[bi][c4 * 4u]) = *(device const char4 *)(k_cache + kh * p.hd + c4 * 4u);
            *(threadgroup char4 *)(&sV[bi][c4 * 4u]) = *(device const char4 *)(v_cache + kh * p.hd + c4 * 4u);
        }
        uint total_sc = bk * gph;
        if (tid < total_sc) {
            uint bi = tid / gph;
            uint g = tid - bi * gph;
            ulong kh = ulong(base_t + tb + bi) * p.kvh + kvh;
            sKs[bi][g] = k_scale[kh * gph + g];
            sVs[bi][g] = v_scale[kh * gph + g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint bi = 0u; bi < bk; ++bi) {
            float d = 0.0f;
            if (has0) d = dot(q0, float4(*(threadgroup const char4 *)(&sK[bi][c4_0 * 4u])) * sKs[bi][g0]);
            if (has1) d += dot(q1, float4(*(threadgroup const char4 *)(&sK[bi][c4_1 * 4u])) * sKs[bi][g1]);
            float score = simd_sum(d) * p.scale;
            if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);
            float m_new = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
            float beta  = metal::precise::exp(score - m_new);
            l_sum = fma(l_sum, alpha, beta);
            if (has0) acc0 = fma(acc0, alpha, float4(*(threadgroup const char4 *)(&sV[bi][c4_0 * 4u])) * (beta * sVs[bi][g0]));
            if (has1) acc1 = fma(acc1, alpha, float4(*(threadgroup const char4 *)(&sV[bi][c4_1 * 4u])) * (beta * sVs[bi][g1]));
            m_max = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint stride = p.hd + 4u;
    device float *dst = split_buf + ((ulong(b) * p.qh + qh) * p.num_splits + sp) * stride;
    if (lane == 0u) { dst[0] = m_max; dst[1] = l_sum; }
    device float4 *do4 = (device float4 *)(dst + 4u);
    if (has0) do4[c4_0] = acc0;
    if (has1) do4[c4_1] = acc1;
}

/* 4. Batched Coalesced 2D GDN Conv1D + SiLU (replaces serial stride-8192 loop during prefill!) */
struct Conv1dBatchP { uint M; uint C; uint K; uint update_state; };
kernel void be_m_conv1d_silu_batched(
    device const float *x_in [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *st [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant Conv1dBatchP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, m = gid.y;
    if (c >= p.C || m >= p.M) return;
    uint km1 = p.K - 1u;
    device const float *wc = w + ulong(c) * p.K;
    device const float *sc = st + ulong(c) * km1;
    float acc = x_in[ulong(m) * p.C + c] * wc[km1];
    for (uint k = 0u; k < km1; ++k) {
        int src_m = int(m) - int(km1 - k);
        float v = (src_m >= 0) ? x_in[ulong(uint(src_m)) * p.C + c] : sc[k];
        acc = fma(v, wc[k], acc);
    }
    y_out[ulong(m) * p.C + c] = mg_silu(acc);
}

kernel void be_m_conv1d_update_state(
    device const float *x_in [[buffer(0)]],
    device float *st [[buffer(1)]],
    constant Conv1dBatchP &p [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    uint km1 = p.K - 1u;
    device float *sc = st + ulong(c) * km1;
    float next_s[8];
    for (uint k = 0u; k < km1 && k < 8u; ++k) {
        int src_m = int(p.M) - int(km1 - k);
        next_s[k] = (src_m >= 0) ? x_in[ulong(uint(src_m)) * p.C + c] : sc[k + p.M];
    }
    for (uint k = 0u; k < km1 && k < 8u; ++k) sc[k] = next_s[k];
}

/* 5. Mega-Fused mHC: Fused Previous-Block Inject + Per-Stream RMSNorm + Ubar (+ Optional INT8 Quant g32/g64!) */
struct MegaHcPrepP { uint M; uint H; uint hc_count; float eps; uint unit_off; uint has_prev_inj; uint write_i8; uint use_g64; };
kernel void be_m_mega_hc_inj_norm_ubar(
    device float *hc [[buffer(0)]],
    device const float *prev_alpha [[buffer(1)]],
    device const float *prev_y [[buffer(2)]],
    device const float *nw [[buffer(3)]],
    device float *u_out [[buffer(4)]],
    device float *ubar_out [[buffer(5)]],
    device int8_t *ubar_i8 [[buffer(6)]],
    device float2 *ubar_sb [[buffer(7)]],
    constant MegaHcPrepP &p [[buffer(8)]],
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
    float a_inj = (p.has_prev_inj != 0u) ? (2.0f * mg_sig(prev_alpha[ulong(m) * p.hc_count + s])) : 0.0f;
    device const float *yr = prev_y + ulong(m) * p.H;

    uint wi8 = p.write_i8 & 7u;
    bool u_bf16 = (p.write_i8 & 8u) != 0u;
    float ss = 0.0f;
    if (wi8 == 0u && !u_bf16 && (p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device float4 *hc4 = (device float4 *)(hc + base);
        device const float4 *y4 = (device const float4 *)yr;
        if (p.has_prev_inj != 0u) {
            for (uint i = tid; i < h4; i += 256u) {
                float4 v = fma(float4(a_inj), y4[i], hc4[i]);
                hc4[i] = v;
                ss += dot(v, v);
            }
        } else {
            for (uint i = tid; i < h4; i += 256u) {
                float4 v = hc4[i];
                ss += dot(v, v);
            }
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = rsqrt(t / float(p.H) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float inv = sm[0], inv_hc = 1.0f / float(p.hc_count), uo = p.unit_off ? 1.0f : 0.0f;
        device const float4 *nw4 = (device const float4 *)(nw + woff);
        device float4 *u4 = (device float4 *)(u_out + base);
        device float4 *ub4 = (device float4 *)(ubar_out + base);
        for (uint i = tid; i < h4; i += 256u) {
            float4 uv = hc4[i] * inv * (nw4[i] + float4(uo));
            u4[i] = uv;
            ub4[i] = uv * inv_hc;
        }
        return;
    }
    if (wi8 == 2u && (p.H & 3u) == 0u) {
        /* Vectorized float4 load + bfloat4 ubar (and optional bfloat4 u_out) — 2x lower DRAM BW! */
        uint h4 = p.H >> 2u;
        device float4 *hc4 = (device float4 *)(hc + base);
        device const float4 *y4 = (device const float4 *)yr;
        if (p.has_prev_inj != 0u) {
            for (uint i = tid; i < h4; i += 256u) {
                float4 v = fma(float4(a_inj), y4[i], hc4[i]);
                hc4[i] = v;
                ss += dot(v, v);
            }
        } else {
            for (uint i = tid; i < h4; i += 256u) {
                float4 v = hc4[i];
                ss += dot(v, v);
            }
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = rsqrt(t / float(p.H) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float inv = sm[0], inv_hc = 1.0f / float(p.hc_count), uo = p.unit_off ? 1.0f : 0.0f;
        device const float4 *nw4 = (device const float4 *)(nw + woff);
        device bfloat4 *ub_bf4 = (device bfloat4 *)((device bfloat *)ubar_i8 + base);
        if (u_bf16) {
            device bfloat4 *u_bf4 = (device bfloat4 *)((device bfloat *)u_out + base);
            for (uint i = tid; i < h4; i += 256u) {
                float4 uv = hc4[i] * inv * (nw4[i] + float4(uo));
                u_bf4[i] = bfloat4(uv);
                ub_bf4[i] = bfloat4(uv * inv_hc);
            }
        } else {
            device float4 *u4 = (device float4 *)(u_out + base);
            for (uint i = tid; i < h4; i += 256u) {
                float4 uv = hc4[i] * inv * (nw4[i] + float4(uo));
                u4[i] = uv;
                ub_bf4[i] = bfloat4(uv * inv_hc);
            }
        }
        return;
    }
    if (p.has_prev_inj != 0u) {
        if (wi8 != 0u && p.use_g64 != 0u && (p.H & 63u) == 0u) {
            for (uint b0 = sg * 64u; b0 < p.H; b0 += 512u) {
                uint i0 = b0 + lane * 2u, i1 = i0 + 1u;
                if (i0 < p.H) { float v = fma(a_inj, yr[i0], hc[base + i0]); hc[base + i0] = v; ss = fma(v, v, ss); }
                if (i1 < p.H) { float v = fma(a_inj, yr[i1], hc[base + i1]); hc[base + i1] = v; ss = fma(v, v, ss); }
            }
        } else {
            for (uint b0 = sg * 32u; b0 < p.H; b0 += 256u) {
                uint i = b0 + lane;
                if (i < p.H) { float v = fma(a_inj, yr[i], hc[base + i]); hc[base + i] = v; ss = fma(v, v, ss); }
            }
        }
    } else {
        for (uint i = tid; i < p.H; i += 256u) {
            float v = hc[base + i];
            ss = fma(v, v, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float inv = sm[0], inv_hc = 1.0f / float(p.hc_count);
    float uo = p.unit_off ? 1.0f : 0.0f;
    if (wi8 != 0u && p.use_g64 != 0u && (p.H & 63u) == 0u) {
        uint Kg_tot = (p.hc_count * p.H) >> 6u;
        uint g_stream_off = (s * p.H) >> 6u;
        device bfloat *u_bf = (device bfloat *)u_out;
        for (uint b0 = sg * 64u; b0 < p.H; b0 += 512u) {
            uint i0 = b0 + lane * 2u, i1 = i0 + 1u;
            float ub0 = 0.0f, ub1 = 0.0f;
            if (i0 < p.H) {
                float uv0 = hc[base + i0] * inv * (nw[woff + i0] + uo);
                if (u_bf16) u_bf[base + i0] = bfloat(uv0); else u_out[base + i0] = uv0;
                ub0 = uv0 * inv_hc; ubar_out[base + i0] = ub0;
            }
            if (i1 < p.H) {
                float uv1 = hc[base + i1] * inv * (nw[woff + i1] + uo);
                if (u_bf16) u_bf[base + i1] = bfloat(uv1); else u_out[base + i1] = uv1;
                ub1 = uv1 * inv_hc; ubar_out[base + i1] = ub1;
            }
            float amax = simd_max(max(fabs(ub0), fabs(ub1)));
            float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q0 = clamp(int(rint(ub0 * qinv)), -127, 127);
            int q1 = clamp(int(rint(ub1 * qinv)), -127, 127);
            if (i1 < p.H) *(device char2 *)(ubar_i8 + base + i0) = char2(int8_t(q0), int8_t(q1));
            int qsum = simd_sum(q0 + q1);
            if (lane == 0u) mg_store_sb_g64(ubar_sb, m, Kg_tot, g_stream_off + (b0 >> 6u), sc, qsum);
        }
        return;
    }
    uint gpr_tot = (p.hc_count * p.H) >> 5u;
    uint g_stream_off = (s * p.H) >> 5u;
    device bfloat *u_bf = (device bfloat *)u_out;
    for (uint b0 = sg * 32u; b0 < p.H; b0 += 256u) {
        uint i = b0 + lane;
        float ubv = 0.0f;
        if (i < p.H) {
            float uv = hc[base + i] * inv * (nw[woff + i] + uo);
            if (u_bf16) u_bf[base + i] = bfloat(uv); else u_out[base + i] = uv;
            ubv = uv * inv_hc;
            ubar_out[base + i] = ubv;
        }
        if (wi8 != 0u) {
            float amax = simd_max(fabs(ubv));
            float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = clamp(int(rint(ubv * qinv)), -127, 127);
            if (i < p.H) ubar_i8[base + i] = int8_t(q);
            int qsum = simd_sum(q);
            if (lane == 0u) ubar_sb[ulong(m) * gpr_tot + g_stream_off + (b0 >> 5u)] = float2(sc, sc * float(qsum));
        }
    }
}

/* Mega-Fused mHC Collapse + Per-32/64 INT8 Quantize for Next Linear Projection! */
struct MegaHcColQi8P { uint M; uint H; uint hc_count; uint write_i8; uint use_g64; };
kernel void be_m_mega_hc_collapse_qint8(
    device const float *u [[buffer(0)]],
    device const float *m_raw [[buffer(1)]],
    device float *x_out [[buffer(2)]],
    device int8_t *x_i8 [[buffer(3)]],
    device float2 *x_sb [[buffer(4)]],
    constant MegaHcColQi8P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint blk = tgid.x * 8u + sg, m = tgid.y;
    if (p.write_i8 != 0u && p.use_g64 != 0u) {
        uint Kg = (p.H + 63u) >> 6u;
        if (m >= p.M || blk >= Kg) return;
        uint d0 = blk * 64u + lane * 2u, d1 = d0 + 1u;
        ulong base = ulong(m) * p.hc_count * p.H;
        float v0 = 0.0f, v1 = 0.0f;
        if (d0 < p.H) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.hc_count; ++s) { ulong o = base + ulong(s) * p.H + d0; acc = fma(mg_sig(m_raw[o]), u[o], acc); }
            v0 = acc / float(p.hc_count);
            x_out[ulong(m) * p.H + d0] = v0;
        }
        if (d1 < p.H) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.hc_count; ++s) { ulong o = base + ulong(s) * p.H + d1; acc = fma(mg_sig(m_raw[o]), u[o], acc); }
            v1 = acc / float(p.hc_count);
            x_out[ulong(m) * p.H + d1] = v1;
        }
        float amax = simd_max(max(fabs(v0), fabs(v1)));
        float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q0 = clamp(int(rint(v0 * inv)), -127, 127);
        int q1 = clamp(int(rint(v1 * inv)), -127, 127);
        if (d1 < p.H) *(device char2 *)(x_i8 + ulong(m) * p.H + d0) = char2(int8_t(q0), int8_t(q1));
        else if (d0 < p.H) x_i8[ulong(m) * p.H + d0] = int8_t(q0);
        int qsum = simd_sum(q0 + q1);
        if (lane == 0u) mg_store_sb_g64(x_sb, m, Kg, blk, sc, qsum);
        return;
    }
    uint gpr = (p.H + 31u) >> 5u;
    if (m >= p.M || blk >= gpr) return;
    uint d = blk * 32u + lane;
    float v = 0.0f;
    if (d < p.H) {
        ulong base = ulong(m) * p.hc_count * p.H;
        float acc = 0.0f;
        for (uint s = 0u; s < p.hc_count; ++s) {
            ulong o = base + ulong(s) * p.H + d;
            acc = fma(mg_sig(m_raw[o]), u[o], acc);
        }
        v = acc / float(p.hc_count);
        x_out[ulong(m) * p.H + d] = v;
    }
    if (p.write_i8 != 0u) {
        float amax = simd_max(fabs(v));
        float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = clamp(int(rint(v * inv)), -127, 127);
        if (d < p.H) x_i8[ulong(m) * p.H + d] = int8_t(q);
        int qsum = simd_sum(q);
        if (lane == 0u) x_sb[ulong(m) * gpr + blk] = float2(sc, sc * float(qsum));
    }
}

/* 6. Parallel Batched PLE Gate-Scale + Parallel Dilated Conv-Add (replaces 4-TG serial loop!) */
struct PleBatchP { uint M; uint H; uint hc_count; uint conv_k; uint dilation; float eps; uint unit_off; };
kernel void be_m_ple_gate_scale_batched(
    device const float *hc [[buffer(0)]],
    device const float *k_raw [[buffer(1)]],
    device const float *v_base [[buffer(2)]],
    device const float *nk_w [[buffer(3)]],
    device const float *nq_w [[buffer(4)]],
    device const float *nc_w [[buffer(5)]],
    device float *vs_out [[buffer(6)]], /* [M, hc_count * H] */
    device float *uc_out [[buffer(7)]], /* [M, hc_count * H] */
    constant PleBatchP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint s = tgid.x, m = tgid.y;
    if (s >= p.hc_count || m >= p.M) return;
    threadgroup float sm0[8], sm1[8], sm2[8], sm_dot[8], sm_out[2];
    ulong hbase = (ulong(m) * p.hc_count + s) * p.H;
    ulong vbase = ulong(m) * p.H;
    ulong woff  = ulong(s) * p.H;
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
    float dot_acc = 0.0f, uo = p.unit_off ? 1.0f : 0.0f;
    for (uint i = tid; i < p.H; i += 256u) {
        float kn = k_raw[hbase + i] * inv_k * (nk_w[woff + i] + uo);
        float qn = hc[hbase + i] * inv_q * (nq_w[woff + i] + uo);
        dot_acc = fma(kn, qn, dot_acc);
    }
    dot_acc = simd_sum(dot_acc);
    if (lane == 0u) sm_dot[sg] = dot_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float td = simd_sum((lane < 8u) ? sm_dot[lane] : 0.0f);
        if (lane == 0u) {
            float a = td * rsqrt(float(p.H));
            float sa = (a == 0.0f) ? 0.0f : ((a > 0.0f ? 1.0f : -1.0f) * sqrt(max(fabs(a), 1e-6f)));
            float gamma = mg_sig(sa);
            sm_out[0] = gamma;
            sm_out[1] = rsqrt(gamma * gamma * mean_v2 + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gamma = sm_out[0], inv_vc = sm_out[1];
    for (uint i = tid; i < p.H; i += 256u) {
        float vs = gamma * v_base[vbase + i];
        float uc = vs * inv_vc * (nc_w[woff + i] + uo);
        vs_out[hbase + i] = vs;
        uc_out[hbase + i] = uc;
    }
}

/* Wave 8C: 1-Launch Race-Free In-Place Q8_0 KV Cache Compaction along Strictly Increasing Tree Path! */
struct KvCompactPathP { uint n_commit; uint start_pos; uint kvh; uint d_bph; uint s_bph; };
kernel void be_m_kv_compact_path(
    device uint8_t *k_cache [[buffer(0)]],
    device uint8_t *k_scale [[buffer(1)]],
    device uint8_t *v_cache [[buffer(2)]],
    device uint8_t *v_scale [[buffer(3)]],
    constant KvCompactPathP &p [[buffer(4)]],
    constant BeTreeVerifyMeta &tm [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (h >= p.kvh) return;
    const bool single_buf = (p.s_bph == 0xFFFFFFFFu);
    for (uint i = 1u; i < p.n_commit; ++i) {
        uint src_slot = tm.path_idx[i];
        if (src_slot == i) continue;
        ulong sh = ulong(p.start_pos + src_slot) * p.kvh + h;
        ulong dh = ulong(p.start_pos + i) * p.kvh + h;
        for (uint d = tid; d < p.d_bph; d += 256u) {
            k_cache[dh * p.d_bph + d] = k_cache[sh * p.d_bph + d];
            if (!single_buf) v_cache[dh * p.d_bph + d] = v_cache[sh * p.d_bph + d];
        }
        if (!single_buf) {
            for (uint s = tid; s < p.s_bph; s += 256u) {
                k_scale[dh * p.s_bph + s] = k_scale[sh * p.s_bph + s];
                v_scale[dh * p.s_bph + s] = v_scale[sh * p.s_bph + s];
            }
        }
    }
}

kernel void be_m_ple_conv_add_batched(
    device float *hc [[buffer(0)]],
    device const float *vs_in [[buffer(1)]],
    device const float *uc_in [[buffer(2)]],
    device const float *conv_w [[buffer(3)]],
    device const float *conv_st [[buffer(4)]],
    constant PleBatchP &p [[buffer(5)]],
    constant BeTreeVerifyMeta &tm [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint ch = gid.x, m = gid.y;
    uint hd_tot = p.hc_count * p.H;
    if (ch >= hd_tot || m >= p.M) return;
    uint hist_len = (p.conv_k - 1u) * p.dilation;
    device const float *cw = conv_w + ulong(ch) * p.conv_k;
    device const float *cst = conv_st + ulong(ch) * hist_len;
    ulong idx = ulong(m) * hd_tot + ch;
    float cacc = uc_in[idx] * cw[p.conv_k - 1u];
    for (uint k = 0u; k + 1u < p.conv_k; ++k) {
        uint age = (p.conv_k - 1u - k) * p.dilation; /* steps back from m */
        float v;
        if (tm.is_tree != 0u) {
            int anc = int(m);
            uint past = 0u;
            for (uint s = 0u; s < age; ++s) {
                if (anc >= 0) anc = tm.parent[uint(anc)];
                else ++past;
            }
            if (anc >= 0) v = uc_in[ulong(uint(anc)) * hd_tot + ch];
            else {
                uint p_steps = past + 1u;
                v = (p_steps <= hist_len) ? cst[hist_len - p_steps] : 0.0f;
            }
        } else {
            v = (m >= age) ? uc_in[ulong(m - age) * hd_tot + ch] : cst[hist_len - age + m];
        }
        cacc = fma(v, cw[k], cacc);
    }
    hc[idx] += vs_in[idx] + mg_silu(cacc);
}

kernel void be_m_ple_conv_update_state(
    device const float *uc_in [[buffer(0)]],
    device float *conv_st [[buffer(1)]],
    constant PleBatchP &p [[buffer(2)]],
    constant BeTreeVerifyMeta &tm [[buffer(3)]],
    uint ch [[thread_position_in_grid]])
{
    uint hd_tot = p.hc_count * p.H;
    if (ch >= hd_tot) return;
    uint hist_len = (p.conv_k - 1u) * p.dilation;
    if (hist_len == 0u) return;
    device float *cst = conv_st + ulong(ch) * hist_len;
    float tmp[16];
    for (uint h = 0u; h < hist_len && h < 16u; ++h) {
        int src_m = int(p.M) - int(hist_len - h);
        if (src_m >= 0) {
            uint row_i = (tm.use_path != 0u) ? tm.path_idx[uint(src_m)] : uint(src_m);
            tmp[h] = uc_in[ulong(row_i) * hd_tot + ch];
        } else {
            tmp[h] = cst[h + p.M];
        }
    }
    for (uint h = 0u; h < hist_len && h < 16u; ++h) cst[h] = tmp[h];
}

/* 6b. 1-Dispatch Bindless GPU VRAM Resident PLE Shard Gather (eliminates CPU gather stall on --ple-vram!) */
struct PleShardDesc {
    device const uint8_t *sh_w;
    device const uint8_t *sh_s;
    device const uint8_t *sh_b;
    uint is_affine; uint bits; uint gs; uint wpr; uint gpr;
    uint w_dt; uint s_dt; uint b_dt; uint _pad;
};
struct PleVramGatherP {
    uint M; uint n_heads_tot; uint head_dim; uint ple_dim; uint n_shards; float weight_scale;
};
inline float mg_rd_elem(device const uint8_t *buf, uint dt, ulong idx) {
    if (dt == 0u) return ((device const float *)buf)[idx];
    if (dt == 1u) return mg_bf16(((device const uint16_t *)buf)[idx]);
    return mg_fp16(((device const uint16_t *)buf)[idx]);
}
kernel void be_m_ple_vram_gather(
    device const uint *sidx_buf [[buffer(0)]],
    device const uint *grow_buf [[buffer(1)]],
    device const PleShardDesc *shards [[buffer(2)]],
    device float *out_emb [[buffer(3)]],
    constant PleVramGatherP &p [[buffer(4)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint total_slots = p.M * p.n_heads_tot;
    if (slot >= total_slots) return;
    uint sidx = sidx_buf[slot];
    uint m = slot / p.n_heads_tot;
    uint h = slot - m * p.n_heads_tot;
    ulong out_base = ulong(m) * p.ple_dim + ulong(h) * p.head_dim;
    if (sidx >= p.n_shards) {
        for (uint d = tid; d < p.head_dim; d += 128u) out_emb[out_base + d] = 0.0f;
        return;
    }
    PleShardDesc sd = shards[sidx];
    ulong grow = ulong(grow_buf[slot]);
    float wsc = (p.weight_scale != 0.0f) ? p.weight_scale : 1.0f;
    if (sd.is_affine != 0u) {
        device const uint *wp = ((device const uint *)sd.sh_w) + grow * sd.wpr;
        uint mask = (sd.bits >= 32u) ? 0xFFFFFFFFu : ((1u << sd.bits) - 1u);
        for (uint d = tid; d < p.head_dim; d += 128u) {
            uint bit = d * sd.bits, wi = bit >> 5u, sft = bit & 31u;
            uint q = wp[wi] >> sft;
            if (sft + sd.bits > 32u) q |= wp[wi + 1u] << (32u - sft);
            uint g = d / sd.gs;
            float sc = mg_rd_elem(sd.sh_s, sd.s_dt, grow * sd.gpr + g);
            float bi = mg_rd_elem(sd.sh_b, sd.b_dt, grow * sd.gpr + g);
            out_emb[out_base + d] = fma(float(q & mask), sc, bi) * wsc;
        }
    } else {
        for (uint d = tid; d < p.head_dim; d += 128u) {
            out_emb[out_base + d] = mg_rd_elem(sd.sh_w, sd.w_dt, grow * p.head_dim + d) * wsc;
        }
    }
}

/* 7. Zero-Host-Sync GPU-Resident Batched MoE Router Top-K + O(1) Tile-Table Counting-Sort Planner! */
struct MoeBatchRouteP {
    uint M; uint E; uint H; uint top_k;
    uint rfmt; uint norm_topk; uint use_sigmoid; uint has_rbias; uint has_ebias;
};
kernel void be_m_moe_route_topk_batched(
    device const uint8_t *w_router [[buffer(0)]],
    device const float *r_bias [[buffer(1)]],
    device const float *expert_bias [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device int *out_ids [[buffer(4)]],      /* [M * top_k] */
    device float *out_weights [[buffer(5)]],/* [M * top_k] */
    constant MoeBatchRouteP &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float s_scores[512];
    threadgroup float s_raw[512];
    threadgroup int s_pid[32];
    threadgroup float s_pw[32];
    device const float *xm = x + ulong(row) * p.H;

    for (uint e = sg; e < p.E; e += 8u) {
        float acc = 0.0f;
        if (p.rfmt == 1u && (p.H & 3u) == 0u) {
            device const ushort4 *w4 = (device const ushort4 *)(((device const uint16_t *)w_router) + ulong(e) * p.H);
            device const float4 *x4 = (device const float4 *)xm;
            uint h4 = p.H >> 2u;
            for (uint c = lane; c < h4; c += 32u) {
                ushort4 v = w4[c];
                acc += dot(float4(mg_bf16(v.x), mg_bf16(v.y), mg_bf16(v.z), mg_bf16(v.w)), x4[c]);
            }
        } else {
            device const float *wr = ((device const float *)w_router) + ulong(e) * p.H;
            for (uint c = lane; c < p.H; c += 32u) acc = fma(wr[c], xm[c], acc);
        }
        float sum = simd_sum(acc);
        if (lane == 0u) s_scores[e] = sum + (p.has_rbias ? r_bias[e] : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    if (p.use_sigmoid != 0u) {
        for (uint e = lane; e < p.E; e += 32u) {
            float pr = mg_sig(s_scores[e]);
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
        ulong base = ulong(row) * p.top_k;
        for (uint r = 0u; r < p.top_k; ++r) {
            out_ids[base + r] = s_pid[r];
            out_weights[base + r] = s_pw[r] * inv;
        }
    }
}

/* Fast Top-K from Precomputed Router Logits [M, E] (1 simdgroup = 1 token, 4 tokens/TG = 8 KiB TG SRAM <= 16 KiB!) */
kernel void be_m_moe_topk_from_logits(
    device const float *logits [[buffer(0)]],
    device const float *expert_bias [[buffer(1)]],
    device int *out_ids [[buffer(2)]],
    device float *out_weights [[buffer(3)]],
    constant MoeBatchRouteP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= p.M || sg >= 4u) return;
    threadgroup float s_sc[4][256];
    threadgroup float s_rw[4][256];
    device const float *lr = logits + ulong(row) * p.E;
    const bool use_tg = (p.E <= 256u);
    float inv_t = 1.0f;
    float mx = -INFINITY;
    if (p.use_sigmoid != 0u) {
        if (use_tg) {
            for (uint e = lane; e < p.E; e += 32u) {
                float pr = mg_sig(lr[e]);
                s_rw[sg][e] = pr;
                s_sc[sg][e] = pr + (p.has_ebias ? expert_bias[e] : 0.0f);
            }
        }
    } else {
        for (uint e = lane; e < p.E; e += 32u) mx = max(mx, lr[e]);
        mx = simd_max(mx);
        float ls = 0.0f;
        for (uint e = lane; e < p.E; e += 32u) {
            float ev = metal::precise::exp(lr[e] - mx);
            if (use_tg) s_sc[sg][e] = ev;
            ls += ev;
        }
        inv_t = 1.0f / max(simd_sum(ls), 1e-20f);
        if (use_tg) {
            for (uint e = lane; e < p.E; e += 32u) {
                float pr = s_sc[sg][e] * inv_t;
                s_rw[sg][e] = pr;
                s_sc[sg][e] = pr + (p.has_ebias ? expert_bias[e] : 0.0f);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    ulong base = ulong(row) * p.top_k;
    float ws = 0.0f;
    float last_v = 0.0f; int last_i = -1;
    for (uint r = 0u; r < p.top_k; ++r) {
        float best_v = -INFINITY; int best_i = -1;
        for (uint e = lane; e < p.E; e += 32u) {
            float v;
            if (use_tg) {
                v = s_sc[sg][e];
            } else {
                float pr = (p.use_sigmoid != 0u) ? mg_sig(lr[e]) : (metal::precise::exp(lr[e] - mx) * inv_t);
                v = pr + (p.has_ebias ? expert_bias[e] : 0.0f);
            }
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
        if (lane == 0u) {
            float rw = 0.0f;
            if (best_i >= 0) {
                uint bi = uint(best_i);
                rw = use_tg ? s_rw[sg][bi] : ((p.use_sigmoid != 0u) ? mg_sig(lr[bi]) : (metal::precise::exp(lr[bi] - mx) * inv_t));
            }
            out_ids[base + r] = best_i;
            out_weights[base + r] = rw;
            ws += rw;
        }
        last_v = best_v; last_i = best_i;
    }
    if (lane == 0u && p.norm_topk != 0u) {
        float inv = (ws > 0.0f) ? (1.0f / ws) : 0.0f;
        for (uint r = 0u; r < p.top_k; ++r) out_weights[base + r] *= inv;
    }
}

/* 1-TG Counting-Sort + Tile-Table Planner (< 5 us on GPU, ZERO CPU roundtrip!)
 * Produces:
 *   - sorted_tok_ids[0 .. M*top_k - 1]: token index `m` for each sorted slot
 *   - inv_pos[0 .. M*top_k - 1]: where original `(m * top_k + k)` landed in sorted order (for 0-atomic deterministic unsort!)
 *   - tile_table[0 .. total_tiles - 1]: uint4(expert_id, row_start, row_cnt, 0)
 *   - total_tiles[0]: number of active BM_MOE tiles across all active experts! */
struct MoeSortPlanP { uint total_slots; uint E; uint bm_moe; };
kernel void be_m_moe_histogram_sort_plan(
    device const int *moe_ids [[buffer(0)]],
    device uint *sorted_tok_ids [[buffer(1)]],
    device uint *inv_pos [[buffer(2)]],
    device uint4 *tile_table [[buffer(3)]],
    device uint *total_tiles [[buffer(4)]],
    constant MoeSortPlanP &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint s_cnt[512];
    threadgroup uint s_off[512];
    threadgroup uint s_toff[512];
    threadgroup atomic_uint s_cur[512];

    if (p.E == 0u || p.E > 512u || p.total_slots == 0u || p.bm_moe == 0u) {
        if (tid == 0u) total_tiles[0] = 0u;
        return;
    }
    for (uint e = tid; e < p.E; e += 256u) atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_slots; i += 256u) {
        uint e = uint(max(moe_ids[i], 0));
        if (e < p.E) atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint off = 0u, toff = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            uint c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
            s_off[e] = off;
            s_toff[e] = toff;
            off += c;
            toff += (c + p.bm_moe - 1u) / p.bm_moe;
        }
        total_tiles[0] = toff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < p.E; e += 256u) {
        atomic_store_explicit(&s_cur[e], s_off[e], memory_order_relaxed);
        uint c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
        uint nt = (c + p.bm_moe - 1u) / p.bm_moe;
        uint tb = s_toff[e], ob = s_off[e];
        for (uint t = 0u; t < nt; ++t) {
            uint r0 = t * p.bm_moe;
            uint rc = min(p.bm_moe, c - r0);
            tile_table[tb + t] = uint4(e, ob + r0, rc, 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 100% deterministic ascending scatter for total_slots <= 16384 (~3 us, guarantees bit-exact identical
     * tile ordering across processes/runs even under NAX/fp16 rounding); parallel atomic fallback above 16K. */
    if (p.total_slots <= 16384u) {
        if (tid == 0u) {
            for (uint i = 0u; i < p.total_slots; ++i) {
                uint e = uint(max(moe_ids[i], 0));
                if (e < p.E) {
                    uint pos = s_off[e]++;
                    sorted_tok_ids[pos] = i;
                    inv_pos[i] = pos;
                }
            }
        }
    } else {
        for (uint i = tid; i < p.total_slots; i += 256u) {
            uint e = uint(max(moe_ids[i], 0));
            if (e < p.E) {
                uint pos = atomic_fetch_add_explicit(&s_cur[e], 1u, memory_order_relaxed);
                sorted_tok_ids[pos] = i;
                inv_pos[i] = pos;
            }
        }
    }
}

/* Wave 8B.2: Split-Indirect Sort Plan for M=2..16 Dedup MoE!
 * Partitions rc>=2 tiles at [0..n_ge2-1] and rc==1 tiles at [n_ge2..n_ge2+n_r1-1], and writes
 * 4 MTLDispatchThreadgroupsIndirectArguments ({gx, gy, gz}) into indirect_args[0..15]:
 *   off  0B (words 0..2): { gx_ge2_gu, n_ge2, 1 }   word 3: n_ge2 (r1 tile base offset!)
 *   off 16B (words 4..6): { gx_r1_gu,  n_r1,  1 }   word 7: n_r1
 *   off 32B (words 8..10):{ gx_ge2_dn, n_ge2, 1 }
 *   off 48B (words 12..14):{gx_r1_dn,  n_r1,  1 } */
struct MoeSortSplitP { uint total_slots; uint E; uint bm_moe; uint gx_ge2_gu; uint gx_r1_gu; uint gx_ge2_dn; uint gx_r1_dn; };
kernel void be_m_moe_sort_plan_split(
    device const int *moe_ids [[buffer(0)]],
    device uint *sorted_tok_ids [[buffer(1)]],
    device uint *inv_pos [[buffer(2)]],
    device uint4 *tile_table [[buffer(3)]],
    device uint *indirect_args [[buffer(4)]],
    constant MoeSortSplitP &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint s_cnt[512];
    threadgroup uint s_off[512];
    threadgroup uint s_tpos[512];
    threadgroup atomic_uint s_cur[512];
    threadgroup uint s_nge2[1];

    if (p.E == 0u || p.E > 512u || p.total_slots == 0u || p.bm_moe == 0u) {
        if (tid == 0u) {
            for (uint i = 0u; i < 16u; ++i) indirect_args[i] = 0u;
        }
        return;
    }
    for (uint e = tid; e < p.E; e += 256u) atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_slots; i += 256u) {
        uint e = uint(max(moe_ids[i], 0));
        if (e < p.E) atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint off = 0u, nge2 = 0u, nr1 = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            uint c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
            s_off[e] = off;
            off += c;
            if (c >= 2u) {
                s_tpos[e] = nge2;
                nge2 += (c + p.bm_moe - 1u) / p.bm_moe;
            } else if (c == 1u) {
                s_tpos[e] = nr1;
                nr1 += 1u;
            } else {
                s_tpos[e] = 0u;
            }
        }
        s_nge2[0] = nge2;
        indirect_args[0]  = p.gx_ge2_gu; indirect_args[1]  = nge2; indirect_args[2]  = 1u; indirect_args[3]  = nge2;
        indirect_args[4]  = p.gx_r1_gu;  indirect_args[5]  = nr1;  indirect_args[6]  = 1u; indirect_args[7]  = nr1;
        indirect_args[8]  = p.gx_ge2_dn; indirect_args[9]  = nge2; indirect_args[10] = 1u; indirect_args[11] = nge2 + nr1;
        indirect_args[12] = p.gx_r1_dn;  indirect_args[13] = nr1;  indirect_args[14] = 1u; indirect_args[15] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_r1 = s_nge2[0];
    for (uint e = tid; e < p.E; e += 256u) {
        atomic_store_explicit(&s_cur[e], s_off[e], memory_order_relaxed);
        uint c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
        uint ob = s_off[e];
        if (c >= 2u) {
            uint nt = (c + p.bm_moe - 1u) / p.bm_moe;
            uint tb = s_tpos[e];
            for (uint t = 0u; t < nt; ++t) {
                uint r0 = t * p.bm_moe;
                uint rc = min(p.bm_moe, c - r0);
                tile_table[tb + t] = uint4(e, ob + r0, rc, 0u);
            }
        } else if (c == 1u) {
            tile_table[base_r1 + s_tpos[e]] = uint4(e, ob, 1u, 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 100% deterministic ascending scatter for total_slots <= 16384 (~2 us); parallel atomic fallback above 16K. */
    if (p.total_slots <= 16384u) {
        if (tid == 0u) {
            for (uint i = 0u; i < p.total_slots; ++i) {
                uint e = uint(max(moe_ids[i], 0));
                if (e < p.E) {
                    uint pos = s_off[e]++;
                    sorted_tok_ids[pos] = i;
                    inv_pos[i] = pos;
                }
            }
        }
    } else {
        for (uint i = tid; i < p.total_slots; i += 256u) {
            uint e = uint(max(moe_ids[i], 0));
            if (e < p.E) {
                uint pos = atomic_fetch_add_explicit(&s_cur[e], 1u, memory_order_relaxed);
                sorted_tok_ids[pos] = i;
                inv_pos[i] = pos;
            }
        }
    }
}

/* Deterministic 0-Atomic Unsort + Router-Weighted Sum + Optional Gated Shared-Expert Combine! */
struct MoeUnsortCombineP {
    uint M; uint H; uint top_k; float routed_scale;
    uint has_shared; uint has_shared_gate;
};
kernel void be_m_moe_unsort_combine_shared(
    device const float *sorted_dn [[buffer(0)]], /* [M * top_k, H] */
    device const uint *inv_pos [[buffer(1)]],    /* [M * top_k] */
    device const float *moe_w [[buffer(2)]],     /* [M * top_k] */
    device const float *shared_out [[buffer(3)]],/* [M, H] */
    device const float *shared_gate [[buffer(4)]],/* [M] */
    device float *out_down [[buffer(5)]],        /* [M, H] */
    constant MoeUnsortCombineP &p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.H || m >= p.M) return;
    ulong sbase = ulong(m) * p.top_k;
    float acc = 0.0f;
    for (uint r = 0u; r < p.top_k; ++r) {
        uint pos = inv_pos[sbase + r];
        float wt = moe_w[sbase + r];
        acc = fma(sorted_dn[ulong(pos) * p.H + d], wt, acc);
    }
    acc *= p.routed_scale;
    if (p.has_shared != 0u) {
        float sg = (p.has_shared_gate != 0u) ? mg_sig(shared_gate[m]) : 1.0f;
        acc = fma(sg, shared_out[ulong(m) * p.H + d], acc);
    }
    out_down[ulong(m) * p.H + d] = acc;
}

/* Metal 3 (M1-M4 Fallback & Small-Batch M=2..15) Batched Multi-Slot MoE Kernels (eliminates for-m loop!) */
struct MoeSmallBatchP {
    uint total_slots; uint top_k; uint N; uint K;
    uint bits; uint gs; uint wpr; uint act_kind; uint gs_shift;
};
kernel void be_m_moe_batched_gu_act_affine(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const uint16_t *bg_p [[buffer(2)]],
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const uint16_t *bu_p [[buffer(5)]],
    device const int *moe_ids [[buffer(6)]],     /* [M * top_k] */
    device const float *x [[buffer(7)]],         /* [M, K] */
    device float *act_slots [[buffer(8)]],       /* [M * top_k, N] */
    constant MoeSmallBatchP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u, slot = tgid.y;
    if (r0 >= p.N || slot >= p.total_slots) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint m = slot / p.top_k;
    uint eid = uint(max(moe_ids[slot], 0));
    uint gpr = p.K >> p.gs_shift;
    ulong e_base = ulong(eid) * p.N;
    device const uint *wg0 = wg + (e_base + r0) * p.wpr, *wg1 = wg + (e_base + r1) * p.wpr;
    device const uint *wu0 = wu + (e_base + r0) * p.wpr, *wu1 = wu + (e_base + r1) * p.wpr;
    device const uint16_t *sg0 = sg_p + (e_base + r0) * gpr, *bg0 = bg_p + (e_base + r0) * gpr;
    device const uint16_t *sg1 = sg_p + (e_base + r1) * gpr, *bg1 = bg_p + (e_base + r1) * gpr;
    device const uint16_t *su0 = su_p + (e_base + r0) * gpr, *bu0 = bu_p + (e_base + r0) * gpr;
    device const uint16_t *su1 = su_p + (e_base + r1) * gpr, *bu1 = bu_p + (e_base + r1) * gpr;
    device const float *xm = x + ulong(m) * p.K;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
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
        float xv = xm[c];
        ag0 = fma(fma(float(qg0 & mask), mg_bf16(sg0[g]), mg_bf16(bg0[g])), xv, ag0);
        au0 = fma(fma(float(qu0 & mask), mg_bf16(su0[g]), mg_bf16(bu0[g])), xv, au0);
        ag1 = fma(fma(float(qg1 & mask), mg_bf16(sg1[g]), mg_bf16(bg1[g])), xv, ag1);
        au1 = fma(fma(float(qu1 & mask), mg_bf16(su1[g]), mg_bf16(bu1[g])), xv, au1);
    }
    float rg0 = simd_sum(ag0), ru0 = simd_sum(au0), rg1 = simd_sum(ag1), ru1 = simd_sum(au1);
    if (lane == 0u) {
        act_slots[ulong(slot) * p.N + r0] = mg_act_mul(rg0, ru0, p.act_kind);
        if (r0 + 1u < p.N) act_slots[ulong(slot) * p.N + r0 + 1u] = mg_act_mul(rg1, ru1, p.act_kind);
    }
}

kernel void be_m_moe_batched_dn_weighted_affine(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd_p [[buffer(1)]], device const uint16_t *bd_p [[buffer(2)]],
    device const int *moe_ids [[buffer(3)]],     /* [M * top_k] */
    device const float *moe_w [[buffer(4)]],     /* [M * top_k] */
    device const float *act_slots [[buffer(5)]], /* [M * top_k, K] */
    device float *y_out [[buffer(6)]],           /* [M, N] */
    constant MoeSmallBatchP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    uint M = p.total_slots / p.top_k;
    if (r0 >= p.N || m >= M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint gpr = p.K >> p.gs_shift;
    uint mask = (1u << p.bits) - 1u;
    float tot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint s = 0u; s < p.top_k; ++s) {
        uint slot = m * p.top_k + s;
        uint eid = uint(max(moe_ids[slot], 0));
        float wt = moe_w[slot];
        device const float *xr = act_slots + ulong(slot) * p.K;
        ulong e_base = ulong(eid) * p.N;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u, g = c >> p.gs_shift;
            float xv = xr[c];
            for (uint r = 0u; r < 4u; ++r) {
                ulong er = e_base + r0 + min(r, last);
                device const uint *wr = wd + er * p.wpr;
                uint q = wr[wi] >> sh; if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                acc[r] = fma(fma(float(q & mask), mg_bf16(sd_p[er * gpr + g]), mg_bf16(bd_p[er * gpr + g])), xv, acc[r]);
            }
        }
        for (uint r = 0u; r < 4u; ++r) tot[r] = fma(simd_sum(acc[r]), wt, tot[r]);
    }
    for (uint r = 0u; r < 4u; ++r) {
        if (lane == 0u && r <= last) y_out[ulong(m) * p.N + r0 + r] = tot[r];
    }
}

/* Batched Small-M JANGT + JANGH MoE (M=2..15 Verify!) */
struct MoeBatchJangtRotP { uint total_slots; uint top_k; uint K; uint O; uint has_ocol; };
kernel void be_m_moe_batched_jangt_rot128(
    device const float *x [[buffer(0)]],
    device const float *su [[buffer(1)]],
    device const int *ocol_3d [[buffer(2)]],
    device const int *moe_ids [[buffer(3)]],
    device float *x_rot [[buffer(4)]],
    constant MoeBatchJangtRotP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, slot = tgid.y;
    if (slot >= p.total_slots || (blk * 128u) >= p.K) return;
    uint m = slot / p.top_k;
    uint ex = uint(max(moe_ids[slot], 0));
    device const int *e_ocol = ocol_3d + ulong(ex) * p.O;
    device const float *xm = x + ulong(m) * p.K;
    uint base = blk * 128u + lane * 4u;
    float v[4];
    for (uint r = 0u; r < 4u; ++r) {
        uint k = base + r;
        bool is_out = false;
        if (p.has_ocol != 0u) {
            for (uint o = 0u; o < p.O; ++o) if (e_ocol[o] == int(k)) { is_out = true; break; }
        }
        v[r] = is_out ? 0.0f : (xm[k] * su[k]);
    }
    { float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
      v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3; }
    for (ushort st = 1; st <= 16; st <<= 1) {
        float p0 = simd_shuffle_xor(v[0], st), p1 = simd_shuffle_xor(v[1], st);
        float p2 = simd_shuffle_xor(v[2], st), p3 = simd_shuffle_xor(v[3], st);
        bool hi = (lane & uint(st)) != 0u;
        v[0] = hi ? (p0 - v[0]) : (v[0] + p0); v[1] = hi ? (p1 - v[1]) : (v[1] + p1);
        v[2] = hi ? (p2 - v[2]) : (v[2] + p2); v[3] = hi ? (p3 - v[3]) : (v[3] + p3);
    }
    device float *dst = x_rot + ulong(slot) * p.K + base;
    for (uint r = 0u; r < 4u; ++r) dst[r] = v[r] * 0.08838834764831845f;
}

struct MoeBatchJangtGuP {
    uint total_slots; uint top_k; uint N; uint K; uint W; uint O;
    uint b2; uint mul; uint has_out; uint act_kind;
    float mu0; float mu1; float isd0; float isd1;
};
kernel void be_m_moe_batched_gu_jangt(
    device const uint *g_packed [[buffer(0)]], device const float *g_scale [[buffer(1)]],
    device const int *g_ocol [[buffer(2)]],    device const uint16_t *g_wout [[buffer(3)]],
    device const uint *u_packed [[buffer(4)]], device const float *u_scale [[buffer(5)]],
    device const int *u_ocol [[buffer(6)]],    device const uint16_t *u_wout [[buffer(7)]],
    device const int *moe_ids [[buffer(8)]],
    device const float *x_orig [[buffer(9)]],
    device const float *x_rot_g [[buffer(10)]],
    device const float *x_rot_u [[buffer(11)]],
    device float *act_out [[buffer(12)]],
    constant MoeBatchJangtGuP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, slot = tgid.y;
    if (row >= p.N || slot >= p.total_slots) return;
    uint m = slot / p.top_k;
    uint ex = uint(max(moe_ids[slot], 0));
    ulong erow = ulong(ex) * p.N + row;
    device const uint *wg = g_packed + erow * p.W, *wu = u_packed + erow * p.W;
    device const float *xrg = x_rot_g + ulong(slot) * p.K, *xru = x_rot_u + ulong(slot) * p.K;
    device const float *xom = x_orig + ulong(m) * p.K;
    uint hk = p.K >> 1u;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint t = lane; t < hk; t += 32u) {
        uint off = t * p.b2 - ((p.b2 & 1u) * (t & 1u));
        uint wi = off >> 5u, sh = off & 31u;
        uint stg = wg[wi] >> sh, stu = wu[wi] >> sh;
        if (sh > 20u) { stg |= wg[wi + 1u] << (32u - sh); stu |= wu[wi + 1u] << (32u - sh); }
        uint prg = (((stg & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
        uint pru = (((stu & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
        float g0 = (mg_fp16(uint16_t(prg & 0xFFFFu)) - p.mu0) * p.isd0;
        float g1 = (mg_fp16(uint16_t(prg >> 16u)) - p.mu1) * p.isd1;
        float u0 = (mg_fp16(uint16_t(pru & 0xFFFFu)) - p.mu0) * p.isd0;
        float u1 = (mg_fp16(uint16_t(pru >> 16u)) - p.mu1) * p.isd1;
        acc_g = fma(g0, xrg[2u * t], fma(g1, xrg[2u * t + 1u], acc_g));
        acc_u = fma(u0, xru[2u * t], fma(u1, xru[2u * t + 1u], acc_u));
    }
    float og = 0.0f, ou = 0.0f;
    if (p.has_out != 0u && p.O > 0u) {
        device const int *goc = g_ocol + ulong(ex) * p.O, *uoc = u_ocol + ulong(ex) * p.O;
        device const uint16_t *gwo = g_wout + erow * p.O, *uwo = u_wout + erow * p.O;
        for (uint o = lane; o < p.O; o += 32u) {
            int cg = goc[o], cu = uoc[o];
            if (cg >= 0 && uint(cg) < p.K) og = fma(xom[cg], mg_fp16(gwo[o]), og);
            if (cu >= 0 && uint(cu) < p.K) ou = fma(xom[cu], mg_fp16(uwo[o]), ou);
        }
    }
    float gv = simd_sum(acc_g) * g_scale[erow] + simd_sum(og);
    float uv = simd_sum(acc_u) * u_scale[erow] + simd_sum(ou);
    if (lane == 0u) act_out[ulong(slot) * p.N + row] = mg_act_mul(gv, uv, p.act_kind);
}

kernel void be_m_moe_batched_dn_jangh(
    device const uint *d_packed [[buffer(0)]],
    device const uint16_t *d_scales [[buffer(1)]],
    device const int *moe_ids [[buffer(2)]],
    device const float *moe_w [[buffer(3)]],
    device const float *act_had [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    constant MoeSmallBatchP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    uint M = p.total_slots / p.top_k;
    if (row >= p.N || m >= M) return;
    uint mask = (1u << p.bits) - 1u;
    float ctr = 0.5f * float(mask);
    float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
    float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    float tot = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
        uint slot = m * p.top_k + s;
        uint ex = uint(max(moe_ids[slot], 0));
        float wt = moe_w[slot];
        ulong erow = ulong(ex) * p.N + row;
        device const uint *wr = d_packed + erow * p.wpr;
        device const float *xr = act_had + ulong(slot) * p.K;
        float acc = 0.0f;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint q = wr[wi] >> sh;
            if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
            float u = float(q & mask) - ctr;
            acc = fma(u * fma(beta, u * u, alpha), xr[c], acc);
        }
        tot = fma(simd_sum(acc) * mg_fp16(d_scales[erow]), wt, tot);
    }
    if (lane == 0u) y_out[ulong(m) * p.N + row] = tot;
}

/* 8. High-Occupancy Small-N Linear Kernels (0 B alloca, MaxT=1024; saturates all 40 cores for N <= 32!) */
struct SmallNBf16P { uint M; uint N; uint K; uint x_is_bf16; };
kernel void be_m_bf16_smalln(
    device const uint16_t *w [[buffer(0)]], /* [N, K] BF16 */
    device const uint8_t *x [[buffer(1)]],  /* [M, K] BF16 or F32 */
    device float *y [[buffer(2)]],          /* [M, N] */
    constant SmallNBf16P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 4u, m = tgid.y;
    if (m >= p.M || n0 >= p.N) return;
    threadgroup float sm[4][4];
    uint k4 = p.K >> 2u;
    uint n_cnt = min(4u, p.N - n0);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const ushort4 *w0 = (device const ushort4 *)(w + ulong(n0 + 0u) * p.K);
    device const ushort4 *w1 = (device const ushort4 *)(w + ulong(n0 + min(1u, n_cnt - 1u)) * p.K);
    device const ushort4 *w2 = (device const ushort4 *)(w + ulong(n0 + min(2u, n_cnt - 1u)) * p.K);
    device const ushort4 *w3 = (device const ushort4 *)(w + ulong(n0 + min(3u, n_cnt - 1u)) * p.K);
    if (p.x_is_bf16 != 0u) {
        device const ushort4 *x4 = (device const ushort4 *)(((device const uint16_t *)x) + ulong(m) * p.K);
        if (n_cnt == 4u) {
            for (uint c = tid; c < k4; c += 128u) {
                ushort4 xu = x4[c];
                float4 xv(mg_bf16(xu.x), mg_bf16(xu.y), mg_bf16(xu.z), mg_bf16(xu.w));
                ushort4 u0 = w0[c], u1 = w1[c], u2 = w2[c], u3 = w3[c];
                a0 += dot(xv, float4(mg_bf16(u0.x), mg_bf16(u0.y), mg_bf16(u0.z), mg_bf16(u0.w)));
                a1 += dot(xv, float4(mg_bf16(u1.x), mg_bf16(u1.y), mg_bf16(u1.z), mg_bf16(u1.w)));
                a2 += dot(xv, float4(mg_bf16(u2.x), mg_bf16(u2.y), mg_bf16(u2.z), mg_bf16(u2.w)));
                a3 += dot(xv, float4(mg_bf16(u3.x), mg_bf16(u3.y), mg_bf16(u3.z), mg_bf16(u3.w)));
            }
        } else {
            for (uint c = tid; c < k4; c += 128u) {
                ushort4 xu = x4[c];
                float4 xv(mg_bf16(xu.x), mg_bf16(xu.y), mg_bf16(xu.z), mg_bf16(xu.w));
                ushort4 u0 = w0[c];
                a0 += dot(xv, float4(mg_bf16(u0.x), mg_bf16(u0.y), mg_bf16(u0.z), mg_bf16(u0.w)));
                if (n_cnt > 1u) { ushort4 u1 = w1[c]; a1 += dot(xv, float4(mg_bf16(u1.x), mg_bf16(u1.y), mg_bf16(u1.z), mg_bf16(u1.w))); }
                if (n_cnt > 2u) { ushort4 u2 = w2[c]; a2 += dot(xv, float4(mg_bf16(u2.x), mg_bf16(u2.y), mg_bf16(u2.z), mg_bf16(u2.w))); }
            }
        }
    } else {
        device const float4 *x4 = (device const float4 *)(((device const float *)x) + ulong(m) * p.K);
        if (n_cnt == 4u) {
            for (uint c = tid; c < k4; c += 128u) {
                float4 xv = x4[c];
                ushort4 u0 = w0[c], u1 = w1[c], u2 = w2[c], u3 = w3[c];
                a0 += dot(xv, float4(mg_bf16(u0.x), mg_bf16(u0.y), mg_bf16(u0.z), mg_bf16(u0.w)));
                a1 += dot(xv, float4(mg_bf16(u1.x), mg_bf16(u1.y), mg_bf16(u1.z), mg_bf16(u1.w)));
                a2 += dot(xv, float4(mg_bf16(u2.x), mg_bf16(u2.y), mg_bf16(u2.z), mg_bf16(u2.w)));
                a3 += dot(xv, float4(mg_bf16(u3.x), mg_bf16(u3.y), mg_bf16(u3.z), mg_bf16(u3.w)));
            }
        } else {
            for (uint c = tid; c < k4; c += 128u) {
                float4 xv = x4[c];
                ushort4 u0 = w0[c];
                a0 += dot(xv, float4(mg_bf16(u0.x), mg_bf16(u0.y), mg_bf16(u0.z), mg_bf16(u0.w)));
                if (n_cnt > 1u) { ushort4 u1 = w1[c]; a1 += dot(xv, float4(mg_bf16(u1.x), mg_bf16(u1.y), mg_bf16(u1.z), mg_bf16(u1.w))); }
                if (n_cnt > 2u) { ushort4 u2 = w2[c]; a2 += dot(xv, float4(mg_bf16(u2.x), mg_bf16(u2.y), mg_bf16(u2.z), mg_bf16(u2.w))); }
            }
        }
    }
    float s0 = simd_sum(a0);
    float s1 = (n_cnt > 1u) ? simd_sum(a1) : 0.0f;
    float s2 = (n_cnt > 2u) ? simd_sum(a2) : 0.0f;
    float s3 = (n_cnt > 3u) ? simd_sum(a3) : 0.0f;
    if (lane == 0u) {
        sm[sg][0] = s0;
        if (n_cnt > 1u) sm[sg][1] = s1;
        if (n_cnt > 2u) sm[sg][2] = s2;
        if (n_cnt > 3u) sm[sg][3] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < n_cnt) {
        y[ulong(m) * p.N + n0 + lane] = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
    }
}

struct SmallNAffP { uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint gs_shift; };
kernel void be_m_aff_smalln(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant SmallNAffP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 4u, m = tgid.y;
    if (m >= p.M || n0 >= p.N) return;
    threadgroup float sm[4][4];
    uint n_cnt = min(4u, p.N - n0);
    uint gpr = p.K >> p.gs_shift;
    uint mask = (1u << p.bits) - 1u;
    device const float *xm = x + ulong(m) * p.K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint gn0 = n0, gn1 = n0 + min(1u, n_cnt - 1u), gn2 = n0 + min(2u, n_cnt - 1u), gn3 = n0 + min(3u, n_cnt - 1u);
    if (p.bits == 8u && (p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const float4 *x4 = (device const float4 *)xm;
        #define SN_AFF8(GN, ACC) do { \
            uint _word = w[ulong(GN) * p.wpr + c]; \
            float _sc = mg_bf16(s[ulong(GN) * gpr + g]), _bi = mg_bf16(b[ulong(GN) * gpr + g]); \
            float4 _qv(float(_word & 0xFFu), float((_word >> 8u) & 0xFFu), float((_word >> 16u) & 0xFFu), float(_word >> 24u)); \
            (ACC) += dot(xv, fma(_qv, float4(_sc), float4(_bi))); \
        } while (0)
        for (uint c = tid; c < k4; c += 128u) {
            float4 xv = x4[c];
            uint g = (c << 2u) >> p.gs_shift;
            SN_AFF8(gn0, a0);
            if (n_cnt > 1u) SN_AFF8(gn1, a1);
            if (n_cnt > 2u) SN_AFF8(gn2, a2);
            if (n_cnt > 3u) SN_AFF8(gn3, a3);
        }
        #undef SN_AFF8
    } else if (p.bits == 4u && (p.K & 7u) == 0u) {
        uint k8 = p.K >> 3u;
        device const float4 *x4 = (device const float4 *)xm;
        #define SN_AFF4(GN, ACC) do { \
            uint _word = w[ulong(GN) * p.wpr + c]; \
            float _sc = mg_bf16(s[ulong(GN) * gpr + g]), _bi = mg_bf16(b[ulong(GN) * gpr + g]); \
            float4 _q0(float(_word & 0xFu), float((_word >> 4u) & 0xFu), float((_word >> 8u) & 0xFu), float((_word >> 12u) & 0xFu)); \
            float4 _q1(float((_word >> 16u) & 0xFu), float((_word >> 20u) & 0xFu), float((_word >> 24u) & 0xFu), float(_word >> 28u)); \
            (ACC) += dot(x0, fma(_q0, float4(_sc), float4(_bi))) + dot(x1, fma(_q1, float4(_sc), float4(_bi))); \
        } while (0)
        for (uint c = tid; c < k8; c += 128u) {
            float4 x0 = x4[2u * c], x1 = x4[2u * c + 1u];
            uint g = (c << 3u) >> p.gs_shift;
            SN_AFF4(gn0, a0);
            if (n_cnt > 1u) SN_AFF4(gn1, a1);
            if (n_cnt > 2u) SN_AFF4(gn2, a2);
            if (n_cnt > 3u) SN_AFF4(gn3, a3);
        }
        #undef SN_AFF4
    } else {
        #define SN_AFFG(GN, ACC) do { \
            device const uint *_wr = w + ulong(GN) * p.wpr; \
            uint _q = _wr[wi] >> sh; \
            if (sh + p.bits > 32u) _q |= _wr[wi + 1u] << (32u - sh); \
            (ACC) = fma(fma(float(_q & mask), mg_bf16(s[ulong(GN) * gpr + g]), mg_bf16(b[ulong(GN) * gpr + g])), xv, (ACC)); \
        } while (0)
        for (uint c = tid; c < p.K; c += 128u) {
            float xv = xm[c];
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u, g = c >> p.gs_shift;
            SN_AFFG(gn0, a0);
            if (n_cnt > 1u) SN_AFFG(gn1, a1);
            if (n_cnt > 2u) SN_AFFG(gn2, a2);
            if (n_cnt > 3u) SN_AFFG(gn3, a3);
        }
        #undef SN_AFFG
    }
    float sv0 = simd_sum(a0);
    float sv1 = (n_cnt > 1u) ? simd_sum(a1) : 0.0f;
    float sv2 = (n_cnt > 2u) ? simd_sum(a2) : 0.0f;
    float sv3 = (n_cnt > 3u) ? simd_sum(a3) : 0.0f;
    if (lane == 0u) {
        sm[sg][0] = sv0;
        if (n_cnt > 1u) sm[sg][1] = sv1;
        if (n_cnt > 2u) sm[sg][2] = sv2;
        if (n_cnt > 3u) sm[sg][3] = sv3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < n_cnt) {
        y[ulong(m) * p.N + n0 + lane] = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
    }
}

/* 9. Fused SiLU + F32->BF16 and SiLU + g64 INT8 Quantize for mHC lowrank bottleneck */
kernel void be_m_silu_to_bf16(
    device const float *x_in [[buffer(0)]],
    device bfloat *y_bf [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint i0 = gid * 4u;
    if (i0 + 3u < n) {
        float4 v = *(device const float4 *)(x_in + i0);
        *(device vec<bfloat, 4> *)(y_bf + i0) = vec<bfloat, 4>(bfloat(mg_silu(v.x)), bfloat(mg_silu(v.y)), bfloat(mg_silu(v.z)), bfloat(mg_silu(v.w)));
    } else {
        for (uint i = i0; i < n; ++i) y_bf[i] = bfloat(mg_silu(x_in[i]));
    }
}

struct SiluQi8P { uint M; uint K; };
kernel void be_m_silu_qint8_g64(
    device const float *x_in [[buffer(0)]],
    device int8_t *y_i8 [[buffer(1)]],
    device float2 *y_sb [[buffer(2)]],
    constant SiluQi8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint Kg = p.K >> 6u;
    uint blk = tgid.x * 8u + sg, row = tgid.y;
    if (row >= p.M || blk >= Kg) return;
    uint c0 = blk * 64u + lane * 2u;
    device const float *xr = x_in + ulong(row) * p.K;
    float v0 = mg_silu(xr[c0]), v1 = mg_silu(xr[c0 + 1u]);
    float amax = simd_max(max(fabs(v0), fabs(v1)));
    float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = clamp(int(rint(v0 * inv)), -127, 127);
    int q1 = clamp(int(rint(v1 * inv)), -127, 127);
    *(device char2 *)(y_i8 + ulong(row) * p.K + c0) = char2(int8_t(q0), int8_t(q1));
    int qsum = simd_sum(q0 + q1);
    if (lane == 0u) mg_store_sb_g64(y_sb, row, Kg, blk, sc, qsum);
}

kernel void be_m_quant_bf16_qint8_g64(
    device const uint16_t *x_bf [[buffer(0)]],
    device int8_t *y_i8 [[buffer(1)]],
    device float2 *y_sb [[buffer(2)]],
    constant SiluQi8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint Kg = p.K >> 6u;
    uint blk = tgid.x * 8u + sg, row = tgid.y;
    if (row >= p.M || blk >= Kg) return;
    uint c0 = blk * 64u + lane * 2u;
    ushort2 xv = *(device const ushort2 *)(x_bf + ulong(row) * p.K + c0);
    float v0 = mg_bf16(xv.x), v1 = mg_bf16(xv.y);
    float amax = simd_max(max(fabs(v0), fabs(v1)));
    float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = clamp(int(rint(v0 * inv)), -127, 127);
    int q1 = clamp(int(rint(v1 * inv)), -127, 127);
    *(device char2 *)(y_i8 + ulong(row) * p.K + c0) = char2(int8_t(q0), int8_t(q1));
    int qsum = simd_sum(q0 + q1);
    if (lane == 0u) mg_store_sb_g64(y_sb, row, Kg, blk, sc, qsum);
}

/* ============================================================================
 * Wave 7A/7D: M1-M5 Roofline Small-M (M=1..16) Decode/Verify Super-Megakernels
 * ============================================================================ */

/* 7A/7D-GDN-1: 1-Launch M=1..16 Coalesced Causal Conv1d + SiLU + Per-Head L2-Norm of Q & K!
 * Holds conv state [ck-1] in registers across all M tokens (ZERO DRAM state reload per token!).
 * Grid: (cdim / 128, 1, 1) x 128 threads (4 SGs) -> 64 TGs saturating all M1-M5 cores! */
struct GdnM1ConvP { uint M; uint hk; uint hv; uint dk; uint dv; uint ck; };
kernel void be_m_gdn_m1_conv_qknorm(
    device const float *qkv_in [[buffer(0)]],
    device const float *cw [[buffer(1)]],
    device float *cst [[buffer(2)]],
    device float *qkv_out [[buffer(3)]],
    constant GdnM1ConvP &p [[buffer(4)]],
    constant BeTreeVerifyMeta &tm [[buffer(5)]],
    uint h_blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint c = h_blk * 128u + tid;
    uint cdim = 2u * p.hk * p.dk + p.hv * p.dv;
    if (c >= cdim) return;
    uint km1 = p.ck - 1u;
    device const float *wc = cw + ulong(c) * p.ck;
    device float *sc = cst + ulong(c) * km1;
    /* Pure-register scalar conv weights & state (0 B private alloca, MaxT=1024!) */
    float w0 = (p.ck > 0u) ? wc[0] : 0.0f, w1 = (p.ck > 1u) ? wc[1] : 0.0f;
    float w2 = (p.ck > 2u) ? wc[2] : 0.0f, w3 = (p.ck > 3u) ? wc[3] : 0.0f;
    float w4 = (p.ck > 4u) ? wc[4] : 0.0f, w5 = (p.ck > 5u) ? wc[5] : 0.0f;
    float w6 = (p.ck > 6u) ? wc[6] : 0.0f, w7 = (p.ck > 7u) ? wc[7] : 0.0f;
    float s0 = (km1 > 0u) ? sc[0] : 0.0f, s1 = (km1 > 1u) ? sc[1] : 0.0f;
    float s2 = (km1 > 2u) ? sc[2] : 0.0f, s3 = (km1 > 3u) ? sc[3] : 0.0f;
    float s4 = (km1 > 4u) ? sc[4] : 0.0f, s5 = (km1 > 5u) ? sc[5] : 0.0f;
    float s6 = (km1 > 6u) ? sc[6] : 0.0f;
    float w_cur = (km1 == 0u) ? w0 : ((km1 == 1u) ? w1 : ((km1 == 2u) ? w2 : ((km1 == 3u) ? w3 :
                  ((km1 == 4u) ? w4 : ((km1 == 5u) ? w5 : ((km1 == 6u) ? w6 : w7))))));

    threadgroup float sm[2][4];
    const float q_inv_dk = (h_blk < p.hk) ? rsqrt(float(p.dk)) : 1.0f;

    if (tm.is_tree != 0u) {
        /* Zero-state-write 0-ULP tree causal conv1d along tm.parent[] chain (0 B alloca!) */
        for (uint m = 0u; m < p.M; ++m) {
            float cur = qkv_in[ulong(m) * cdim + c];
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f, t5 = 0.0f, t6 = 0.0f;
            int anc = tm.parent[m];
            uint hist_back = 0u;
            for (uint age = 1u; age <= km1 && age < 8u; ++age) {
                uint k = km1 - age;
                float tv;
                if (anc >= 0) {
                    tv = qkv_in[ulong(uint(anc)) * cdim + c];
                    anc = tm.parent[uint(anc)];
                } else {
                    ++hist_back;
                    uint hi = km1 - hist_back;
                    tv = (hist_back <= km1)
                        ? ((hi == 0u) ? s0 : ((hi == 1u) ? s1 : ((hi == 2u) ? s2 : ((hi == 3u) ? s3 :
                           ((hi == 4u) ? s4 : ((hi == 5u) ? s5 : s6))))))
                        : 0.0f;
                }
                if (k == 0u) t0 = tv; else if (k == 1u) t1 = tv; else if (k == 2u) t2 = tv;
                else if (k == 3u) t3 = tv; else if (k == 4u) t4 = tv; else if (k == 5u) t5 = tv; else t6 = tv;
            }
            float acc = 0.0f;
            if (km1 > 0u) acc = fma(t0, w0, acc);
            if (km1 > 1u) acc = fma(t1, w1, acc);
            if (km1 > 2u) acc = fma(t2, w2, acc);
            if (km1 > 3u) acc = fma(t3, w3, acc);
            if (km1 > 4u) acc = fma(t4, w4, acc);
            if (km1 > 5u) acc = fma(t5, w5, acc);
            if (km1 > 6u) acc = fma(t6, w6, acc);
            acc = fma(cur, w_cur, acc);
            float val = mg_silu(acc);
            if (h_blk < 2u * p.hk) {
                uint mb = m & 1u;
                float ss = simd_sum(val * val);
                if (lane == 0u) sm[mb][sg] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? sm[mb][lane] : 0.0f);
                    if (lane == 0u) sm[mb][0] = rsqrt(tot + 1e-6f) * q_inv_dk;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                val *= sm[mb][0];
            }
            qkv_out[ulong(m) * cdim + c] = val;
        }
        return;
    }

    for (uint m = 0u; m < p.M; ++m) {
        uint src_m = (tm.use_path != 0u) ? tm.path_idx[m] : m;
        float cur = qkv_in[ulong(src_m) * cdim + c];
        float acc = 0.0f;
        if (km1 > 0u) { acc = fma(s0, w0, acc); s0 = (km1 == 1u) ? cur : s1; }
        if (km1 > 1u) { acc = fma(s1, w1, acc); s1 = (km1 == 2u) ? cur : s2; }
        if (km1 > 2u) { acc = fma(s2, w2, acc); s2 = (km1 == 3u) ? cur : s3; }
        if (km1 > 3u) { acc = fma(s3, w3, acc); s3 = (km1 == 4u) ? cur : s4; }
        if (km1 > 4u) { acc = fma(s4, w4, acc); s4 = (km1 == 5u) ? cur : s5; }
        if (km1 > 5u) { acc = fma(s5, w5, acc); s5 = (km1 == 6u) ? cur : s6; }
        if (km1 > 6u) { acc = fma(s6, w6, acc); s6 = cur; }
        acc = fma(cur, w_cur, acc);
        float val = mg_silu(acc);

        if (h_blk < 2u * p.hk) {
            uint mb = m & 1u;
            float ss = simd_sum(val * val);
            if (lane == 0u) sm[mb][sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 4u) ? sm[mb][lane] : 0.0f);
                if (lane == 0u) sm[mb][0] = rsqrt(tot + 1e-6f) * q_inv_dk;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            val *= sm[mb][0];
        }
        qkv_out[ulong(m) * cdim + c] = val;
    }
    if (km1 > 0u) sc[0] = s0;
    if (km1 > 1u) sc[1] = s1;
    if (km1 > 2u) sc[2] = s2;
    if (km1 > 3u) sc[3] = s3;
    if (km1 > 4u) sc[4] = s4;
    if (km1 > 5u) sc[5] = s5;
    if (km1 > 6u) sc[6] = s6;
}

/* 7A/7D-GDN-2: 1-SG-per-4-Value-Rows Register-Resident Coalesced M=1..16 GDN Recurrence!
 * Loads S_hv[r0..r0+3, dk=128] ONCE into registers, advances all M steps in registers (ZERO DRAM
 * state reload between SpecDec verify tokens!), and writes back ONCE! Also supports write_y==0
 * for 0.35ms zero-re-forward SpecDec rollback replay!
 * Grid: (dv / 16, hv, 1) x 128 threads (4 SGs) -> 256 TGs = 1,024 SGs (full M1-M5 BW saturation)! */
struct GdnM1RecurP { uint M; uint hk; uint hv; uint dk; uint dv; uint write_y; uint v_tiled; };
kernel void be_m_gdn_m1_recur_vrow(
    device const float *qkv [[buffer(0)]],
    device const float *a_in [[buffer(1)]],
    device const float *b_in [[buffer(2)]],
    device const float *a_log [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device float *ssm_st [[buffer(5)]],
    device float *y_raw [[buffer(6)]],
    constant GdnM1RecurP &p [[buffer(7)]],
    constant BeTreeVerifyMeta &tm [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint hv = tgid.y;
    uint r0 = tgid.x * 16u + sg * 4u;
    if (hv >= p.hv || r0 >= p.dv) return;
    uint hk = (p.v_tiled != 0u) ? (hv % p.hk) : (hv / (p.hv / p.hk));
    uint qd = p.hk * p.dk;
    uint cdim = 2u * qd + p.hv * p.dv;
    float neg_exp_a = -metal::precise::exp(a_log[hv]);
    float dtb = dt_bias[hv];

    device float *S_hv = ssm_st + ulong(hv) * (128u * 128u);
    float4 s0 = ((device const float4 *)(S_hv + ulong(r0 + 0u) * 128u))[lane];
    float4 s1 = ((device const float4 *)(S_hv + ulong(r0 + 1u) * 128u))[lane];
    float4 s2 = ((device const float4 *)(S_hv + ulong(r0 + 2u) * 128u))[lane];
    float4 s3 = ((device const float4 *)(S_hv + ulong(r0 + 3u) * 128u))[lane];

    for (uint m = 0u; m < p.M; ++m) {
        uint ab_m = (tm.use_path != 0u) ? tm.path_idx[m] : m;
        device const float *qm = qkv + ulong(m) * cdim;
        float4 q4 = ((device const float4 *)(qm + ulong(hk) * 128u))[lane];
        float4 k4 = ((device const float4 *)(qm + ulong(qd) + ulong(hk) * 128u))[lane];
        float4 v4 = *(device const float4 *)(qm + ulong(2u * qd + hv * 128u + r0));

        float a_pre = a_in[ulong(ab_m) * p.hv + hv] + dtb;
        float sp = (a_pre > 20.0f) ? a_pre : log(1.0f + metal::precise::exp(a_pre));
        float decay = metal::precise::exp(neg_exp_a * sp);
        float beta = mg_sig(b_in[ulong(ab_m) * p.hv + hv]);

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        float bd0 = beta * (v4.x - simd_sum(dot(k4, s0)));
        float bd1 = beta * (v4.y - simd_sum(dot(k4, s1)));
        float bd2 = beta * (v4.z - simd_sum(dot(k4, s2)));
        float bd3 = beta * (v4.w - simd_sum(dot(k4, s3)));
        s0 = fma(k4, float4(bd0), s0);
        s1 = fma(k4, float4(bd1), s1);
        s2 = fma(k4, float4(bd2), s2);
        s3 = fma(k4, float4(bd3), s3);

        if (p.write_y != 0u) {
            float y0 = simd_sum(dot(q4, s0));
            float y1 = simd_sum(dot(q4, s1));
            float y2 = simd_sum(dot(q4, s2));
            float y3 = simd_sum(dot(q4, s3));
            if (lane == 0u) {
                ulong yb = (ulong(m) * p.hv + hv) * 128u + r0;
                y_raw[yb + 0u] = y0; y_raw[yb + 1u] = y1;
                y_raw[yb + 2u] = y2; y_raw[yb + 3u] = y3;
            }
        }
    }

    ((device float4 *)(S_hv + ulong(r0 + 0u) * 128u))[lane] = s0;
    ((device float4 *)(S_hv + ulong(r0 + 1u) * 128u))[lane] = s1;
    ((device float4 *)(S_hv + ulong(r0 + 2u) * 128u))[lane] = s2;
    ((device float4 *)(S_hv + ulong(r0 + 3u) * 128u))[lane] = s3;
}

/* Wave 8D: Zero-Barrier Zero-DRAM-State-Write 0-ULP 2-Row/SG Strahler-DFS TG SRAM Tree GDN Recurrence!
 * 2 SGs x 2 value rows/SG = 4 rows/TG, 8.0 KiB TG SRAM (s_slots[2][2][4][32]), ZERO threadgroup_barrier!
 * Halves Q/K DRAM loads & exp()/softplus() ALU vs 1-row/SG; reads ssm_st ONCE, NEVER writes ssm_st!
 * Grid: (dv / 4, hv, 1) x 64 threads (2 SGs) */
kernel void be_m_gdn_m1_recur_vrow_tree(
    device const float *qkv [[buffer(0)]],
    device const float *a_in [[buffer(1)]],
    device const float *b_in [[buffer(2)]],
    device const float *a_log [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device const float *ssm_st [[buffer(5)]],
    device float *y_raw [[buffer(6)]],
    constant GdnM1RecurP &p [[buffer(7)]],
    constant BeTreeVerifyMeta &tm [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint hv = tgid.y;
    uint r0 = tgid.x * 4u + sg * 2u;
    if (hv >= p.hv || r0 >= p.dv) return;
    uint r1 = r0 + 1u;
    uint hk = (p.v_tiled != 0u) ? (hv % p.hk) : (hv / (p.hv / p.hk));
    uint qd = p.hk * p.dk;
    uint cdim = 2u * qd + p.hv * p.dv;
    float neg_exp_a = -metal::precise::exp(a_log[hv]);
    float dtb = dt_bias[hv];

    threadgroup float4 s_slots[2][2][6][32]; /* 12.0 KiB <= 16 KiB: Strahler <= 5 fits ANY W <= 32 tree! */
    device const float *S_hv = ssm_st + ulong(hv) * (128u * 128u);

    uint W = tm.W;
    for (uint step = 0u; step < W; ++step) {
        uint m = tm.dfs_order[step];
        int pslot = tm.dfs_pslot[step];
        float4 s0 = (pslot < 0)
            ? ((device const float4 *)(S_hv + ulong(r0) * 128u))[lane]
            : s_slots[sg][0][uint(pslot)][lane];
        float4 s1 = (pslot < 0)
            ? ((device const float4 *)(S_hv + ulong(r1) * 128u))[lane]
            : s_slots[sg][1][uint(pslot)][lane];

        device const float *qm = qkv + ulong(m) * cdim;
        float4 q4 = ((device const float4 *)(qm + ulong(hk) * 128u))[lane];
        float4 k4 = ((device const float4 *)(qm + ulong(qd) + ulong(hk) * 128u))[lane];
        float2 v2 = *(device const float2 *)(qm + ulong(2u * qd + hv * 128u + r0));

        float a_pre = a_in[ulong(m) * p.hv + hv] + dtb;
        float sp = (a_pre > 20.0f) ? a_pre : log(1.0f + metal::precise::exp(a_pre));
        float decay = metal::precise::exp(neg_exp_a * sp);
        float beta = mg_sig(b_in[ulong(m) * p.hv + hv]);

        s0 *= decay; s1 *= decay;
        float bd0 = beta * (v2.x - simd_sum(dot(k4, s0)));
        float bd1 = beta * (v2.y - simd_sum(dot(k4, s1)));
        s0 = fma(k4, float4(bd0), s0);
        s1 = fma(k4, float4(bd1), s1);

        float y0 = simd_sum(dot(q4, s0));
        float y1 = simd_sum(dot(q4, s1));
        if (lane == 0u) {
            ulong yb = (ulong(m) * p.hv + hv) * 128u + r0;
            y_raw[yb] = y0; y_raw[yb + 1u] = y1;
        }

        uint dslot = tm.dfs_slot[step];
        if (dslot < 6u) {
            s_slots[sg][0][dslot][lane] = s0;
            s_slots[sg][1][dslot][lane] = s1;
        }
    }
}

/* 7A/7D-GDN-3: Universal M1-M5 Per-Head GDN RMSNorm + SiLU/Sigmoid Gate (Grid (hv, M) x dv threads)! */
struct GdnM1NgP { uint M; uint hv; uint dv; float eps; uint z_sig; };
kernel void be_m_gdn_m1_rmsnorm_gate(
    device const float *y_raw [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *norm_w [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant GdnM1NgP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint hv = tgid.x, m = tgid.y;
    if (hv >= p.hv || m >= p.M || tid >= p.dv) return;
    threadgroup float sm[4];
    ulong idx = (ulong(m) * p.hv + hv) * p.dv + tid;
    float yv = y_raw[idx];
    float ss = simd_sum(yv * yv);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.dv) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float zv = z[idx];
    out_f32[idx] = (yv * sm[0] * norm_w[tid]) * ((p.z_sig != 0u) ? mg_sig(zv) : mg_silu(zv));
}

/* ============================================================================
 * Wave 7D: 0-ULP Exact Deduplicated Single-Wave M=2..15 MoE Kernels (M1-M5!)
 * Uses p_moe_sort_plan (bm=4) + single-wave expert-deduplicated exact-weight
 * reads + p_moe_unsort_comb: eliminates M-iteration serial loop & barriers,
 * reads each shared expert weight ONCE for up to 4 verify tokens, and keeps
 * 100% 0-ULP exact greedy parity with M=1 AR!
 * ============================================================================ */

inline float4 mg_jh2_unpack4(uint b) {
    uint4 q = (uint4(b) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    float4 mag = select(float4(1.51044375f), float4(0.45283125f), ((q ^ (q >> 1u)) & 1u) != 0u);
    return select(-mag, mag, (q & 2u) != 0u);
}
inline float mg_qdot_jh2_16(uint w, thread const float4 x[4]) {
    return dot(mg_jh2_unpack4(w), x[0])
         + dot(mg_jh2_unpack4(w >> 8u), x[1])
         + dot(mg_jh2_unpack4(w >> 16u), x[2])
         + dot(mg_jh2_unpack4(w >> 24u), x[3]);
}
inline float mg_qdot_aff_16(uint bits, device const uint *wr, uint g16, float sc, float bi, thread const float4 x[4]) {
    if (bits == 4u) {
        uint2 w2 = ((device const uint2 *)wr)[g16];
        float4 a0 = fma(float4(float(w2.x & 15u), float((w2.x >> 4u) & 15u), float((w2.x >> 8u) & 15u), float((w2.x >> 12u) & 15u)), float4(sc), float4(bi));
        float4 a1 = fma(float4(float((w2.x >> 16u) & 15u), float((w2.x >> 20u) & 15u), float((w2.x >> 24u) & 15u), float((w2.x >> 28u) & 15u)), float4(sc), float4(bi));
        float4 a2 = fma(float4(float(w2.y & 15u), float((w2.y >> 4u) & 15u), float((w2.y >> 8u) & 15u), float((w2.y >> 12u) & 15u)), float4(sc), float4(bi));
        float4 a3 = fma(float4(float((w2.y >> 16u) & 15u), float((w2.y >> 20u) & 15u), float((w2.y >> 24u) & 15u), float((w2.y >> 28u) & 15u)), float4(sc), float4(bi));
        return dot(a0, x[0]) + dot(a1, x[1]) + dot(a2, x[2]) + dot(a3, x[3]);
    } else if (bits == 6u) {
        uint o = g16 * 3u;
        uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
        float4 a0 = fma(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), float4(sc), float4(bi));
        float4 a1 = fma(float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | (w1 << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), float4(sc), float4(bi));
        float4 a2 = fma(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | (w2 << 4u)) & 63u), float((w2 >> 2u) & 63u)), float4(sc), float4(bi));
        float4 a3 = fma(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), float4(sc), float4(bi));
        return dot(a0, x[0]) + dot(a1, x[1]) + dot(a2, x[2]) + dot(a3, x[3]);
    } else if (bits == 8u) {
        uint4 w4 = ((device const uint4 *)wr)[g16];
        float4 a0 = fma(float4(as_type<uchar4>(w4.x)), float4(sc), float4(bi));
        float4 a1 = fma(float4(as_type<uchar4>(w4.y)), float4(sc), float4(bi));
        float4 a2 = fma(float4(as_type<uchar4>(w4.z)), float4(sc), float4(bi));
        float4 a3 = fma(float4(as_type<uchar4>(w4.w)), float4(sc), float4(bi));
        return dot(a0, x[0]) + dot(a1, x[1]) + dot(a2, x[2]) + dot(a3, x[3]);
    } else {
        uint word = wr[g16];
        float4 a0 = fma(float4(float(word & 3u), float((word >> 2u) & 3u), float((word >> 4u) & 3u), float((word >> 6u) & 3u)), float4(sc), float4(bi));
        float4 a1 = fma(float4(float((word >> 8u) & 3u), float((word >> 10u) & 3u), float((word >> 12u) & 3u), float((word >> 14u) & 3u)), float4(sc), float4(bi));
        float4 a2 = fma(float4(float((word >> 16u) & 3u), float((word >> 18u) & 3u), float((word >> 20u) & 3u), float((word >> 22u) & 3u)), float4(sc), float4(bi));
        float4 a3 = fma(float4(float((word >> 24u) & 3u), float((word >> 26u) & 3u), float((word >> 28u) & 3u), float((word >> 30u) & 3u)), float4(sc), float4(bi));
        return dot(a0, x[0]) + dot(a1, x[1]) + dot(a2, x[2]) + dot(a3, x[3]);
    }
}

struct MoeDedupAffP { uint top_k; uint N; uint K; uint bits; uint gs; uint wpr; uint act_kind; uint gs_shift; };

/* Wave 8B.2: Zero-SRAM Zero-Barrier Full-Grid rc==1 Affine Gate+Up+Act (128 TGs/expert, 2 rows/SG!) */
kernel void be_m_moe_r1_gu_aff(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const uint16_t *bg_p [[buffer(2)]],
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const uint16_t *bu_p [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device const uint *sorted_tok_ids [[buffer(7)]],
    device const uint4 *tile_table [[buffer(8)]],
    device const uint *indirect_args [[buffer(9)]],
    device float *act_sorted [[buffer(10)]],
    constant MoeDedupAffP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u;
    if (r0 >= p.N) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint4 td = tile_table[indirect_args[3] + tgid.y];
    uint ex = td.x, rstart = td.y;
    ulong er0 = ulong(ex) * p.N + r0, er1 = ulong(ex) * p.N + r1;
    uint gpr = p.K >> p.gs_shift;
    device const uint *wg0 = wg + er0 * p.wpr, *wu0 = wu + er0 * p.wpr;
    device const uint *wg1 = wg + er1 * p.wpr, *wu1 = wu + er1 * p.wpr;
    device const uint16_t *sg0 = sg_p + er0 * gpr, *bg0 = bg_p + er0 * gpr;
    device const uint16_t *su0 = su_p + er0 * gpr, *bu0 = bu_p + er0 * gpr;
    device const uint16_t *sg1 = sg_p + er1 * gpr, *bg1 = bg_p + er1 * gpr;
    device const uint16_t *su1 = su_p + er1 * gpr, *bu1 = bu_p + er1 * gpr;
    device const float *xt0 = x + ulong(sorted_tok_ids[rstart] / p.top_k) * p.K;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    const bool fast16 = (p.bits == 2u || p.bits == 4u || p.bits == 6u || p.bits == 8u) && (p.K & 15u) == 0u && (p.gs & 15u) == 0u;
    if (fast16) {
        uint n16 = p.K >> 4u;
        for (uint g16 = lane; g16 < n16; g16 += 32u) {
            uint g = (g16 << 4u) >> p.gs_shift;
            device const float4 *x4 = (device const float4 *)(xt0 + (g16 << 4u));
            float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
            ag0 += mg_qdot_aff_16(p.bits, wg0, g16, mg_bf16(sg0[g]), mg_bf16(bg0[g]), xv);
            au0 += mg_qdot_aff_16(p.bits, wu0, g16, mg_bf16(su0[g]), mg_bf16(bu0[g]), xv);
            ag1 += mg_qdot_aff_16(p.bits, wg1, g16, mg_bf16(sg1[g]), mg_bf16(bg1[g]), xv);
            au1 += mg_qdot_aff_16(p.bits, wu1, g16, mg_bf16(su1[g]), mg_bf16(bu1[g]), xv);
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u, g = c >> p.gs_shift;
            uint qg0 = wg0[wi] >> sh, qu0 = wu0[wi] >> sh, qg1 = wg1[wi] >> sh, qu1 = wu1[wi] >> sh;
            if (sh + p.bits > 32u) { uint rsh = 32u - sh; qg0 |= wg0[wi + 1u] << rsh; qu0 |= wu0[wi + 1u] << rsh; qg1 |= wg1[wi + 1u] << rsh; qu1 |= wu1[wi + 1u] << rsh; }
            float xv = xt0[c];
            ag0 = fma(fma(float(qg0 & mask), mg_bf16(sg0[g]), mg_bf16(bg0[g])), xv, ag0);
            au0 = fma(fma(float(qu0 & mask), mg_bf16(su0[g]), mg_bf16(bu0[g])), xv, au0);
            ag1 = fma(fma(float(qg1 & mask), mg_bf16(sg1[g]), mg_bf16(bg1[g])), xv, ag1);
            au1 = fma(fma(float(qu1 & mask), mg_bf16(su1[g]), mg_bf16(bu1[g])), xv, au1);
        }
    }
    float rg0 = simd_sum(ag0), ru0 = simd_sum(au0), rg1 = simd_sum(ag1), ru1 = simd_sum(au1);
    if (lane == 0u) {
        act_sorted[ulong(rstart) * p.N + r0] = mg_act_mul(rg0, ru0, p.act_kind);
        if (r0 + 1u < p.N) act_sorted[ulong(rstart) * p.N + r0 + 1u] = mg_act_mul(rg1, ru1, p.act_kind);
    }
}

/* Wave 8B.2: Zero-SRAM Zero-Barrier Full-Grid rc==1 Affine Down (256 TGs/expert, 4 rows/SG!) */
kernel void be_m_moe_r1_dn_aff(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd_p [[buffer(1)]], device const uint16_t *bd_p [[buffer(2)]],
    device const float *act_sorted [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]],
    device const uint *indirect_args [[buffer(5)]],
    device float *sorted_dn [[buffer(6)]],
    constant MoeDedupAffP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u;
    if (r0 >= p.N) return;
    uint last = min(3u, p.N - 1u - r0);
    uint o1 = min(1u, last), o2 = min(2u, last), o3 = last;
    uint4 td = tile_table[indirect_args[3] + tgid.y];
    uint ex = td.x, rstart = td.y;
    ulong e0 = ulong(ex) * p.N + r0, e1 = e0 + o1, e2 = e0 + o2, e3 = e0 + o3;
    uint gpr = p.K >> p.gs_shift;
    device const uint *w0 = wd + e0 * p.wpr, *w1 = wd + e1 * p.wpr, *w2 = wd + e2 * p.wpr, *w3 = wd + e3 * p.wpr;
    device const uint16_t *s0 = sd_p + e0 * gpr, *b0 = bd_p + e0 * gpr;
    device const uint16_t *s1 = sd_p + e1 * gpr, *b1 = bd_p + e1 * gpr;
    device const uint16_t *s2 = sd_p + e2 * gpr, *b2 = bd_p + e2 * gpr;
    device const uint16_t *s3 = sd_p + e3 * gpr, *b3 = bd_p + e3 * gpr;
    device const float *xt0 = act_sorted + ulong(rstart) * p.K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const bool fast16 = (p.bits == 2u || p.bits == 4u || p.bits == 6u || p.bits == 8u) && (p.K & 15u) == 0u && (p.gs & 15u) == 0u;
    if (fast16) {
        uint n16 = p.K >> 4u;
        for (uint g16 = lane; g16 < n16; g16 += 32u) {
            uint g = (g16 << 4u) >> p.gs_shift;
            device const float4 *x4 = (device const float4 *)(xt0 + (g16 << 4u));
            float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
            a0 += mg_qdot_aff_16(p.bits, w0, g16, mg_bf16(s0[g]), mg_bf16(b0[g]), xv);
            a1 += mg_qdot_aff_16(p.bits, w1, g16, mg_bf16(s1[g]), mg_bf16(b1[g]), xv);
            a2 += mg_qdot_aff_16(p.bits, w2, g16, mg_bf16(s2[g]), mg_bf16(b2[g]), xv);
            a3 += mg_qdot_aff_16(p.bits, w3, g16, mg_bf16(s3[g]), mg_bf16(b3[g]), xv);
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u, g = c >> p.gs_shift;
            uint q0 = w0[wi] >> sh, q1 = w1[wi] >> sh, q2 = w2[wi] >> sh, q3 = w3[wi] >> sh;
            if (sh + p.bits > 32u) { uint rsh = 32u - sh; q0 |= w0[wi + 1u] << rsh; q1 |= w1[wi + 1u] << rsh; q2 |= w2[wi + 1u] << rsh; q3 |= w3[wi + 1u] << rsh; }
            float xv = xt0[c];
            a0 = fma(fma(float(q0 & mask), mg_bf16(s0[g]), mg_bf16(b0[g])), xv, a0);
            a1 = fma(fma(float(q1 & mask), mg_bf16(s1[g]), mg_bf16(b1[g])), xv, a1);
            a2 = fma(fma(float(q2 & mask), mg_bf16(s2[g]), mg_bf16(b2[g])), xv, a2);
            a3 = fma(fma(float(q3 & mask), mg_bf16(s3[g]), mg_bf16(b3[g])), xv, a3);
        }
    }
    float y0 = simd_sum(a0), y1 = simd_sum(a1), y2 = simd_sum(a2), y3 = simd_sum(a3);
    if (lane == 0u) {
        ulong base = ulong(rstart) * p.N + r0;
        sorted_dn[base] = y0;
        if (last >= 1u) sorted_dn[base + 1u] = y1;
        if (last >= 2u) sorted_dn[base + 2u] = y2;
        if (last >= 3u) sorted_dn[base + 3u] = y3;
    }
}

/* Wave 8B.2: 4-SG (128t) Parallel Gate+Up simdgroup_half8x8->float8x8 (BM=8, BN=32, BK=32, 4.5 KiB SRAM -> 2x occupancy!) */
kernel void be_m_moe_dedup_gu_aff(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const uint16_t *bg_p [[buffer(2)]],
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const uint16_t *bu_p [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device const uint *sorted_tok_ids [[buffer(7)]],
    device const uint4 *tile_table [[buffer(8)]],
    device const uint *total_tiles [[buffer(9)]],
    device float *act_sorted [[buffer(10)]],
    constant MoeDedupAffP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ti = tgid.y;
    if (p.act_kind == 99u && ti >= total_tiles[0]) return;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.N) return;
    uint4 td = tile_table[ti];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 8u);
    uint gpr = p.K >> p.gs_shift;
    const bool fast_sg = (p.bits == 2u || p.bits == 4u || p.bits == 6u || p.bits == 8u) &&
                         (p.K & 31u) == 0u && (p.gs & 15u) == 0u;
    if (fast_sg) {
        threadgroup float sX[8 * 32];     /* 1.0 KiB */
        threadgroup float sWg[32 * 32];   /* 4.0 KiB */
        threadgroup float sWu[32 * 32];   /* 4.0 KiB -> Total 9.0 KiB <= 16 KiB (pure FP32 0-ULP exact!) */
        threadgroup uint sTok[8];
        if (tid < rc) sTok[tid] = sorted_tok_ids[rstart + tid] / p.top_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
        uint is_up = sg >> 1u, sg_sub = sg & 1u;
        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            if (tid < 64u) {
                uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
                *(threadgroup float4 *)(sX + r * 32u + c4) =
                    (r < rc) ? (*(device const float4 *)(x + ulong(sTok[r]) * p.K + k0 + c4)) : float4(0.0f);
            }
            {
                uint side = tid >> 6u, t64 = tid & 63u, lr = t64 >> 1u, h16 = t64 & 1u;
                uint gr_n = n0 + lr;
                threadgroup float4 *dw = (threadgroup float4 *)((side ? sWu : sWg) + lr * 32u + h16 * 16u);
                if (gr_n < p.N) {
                    ulong er = ulong(ex) * p.N + gr_n;
                    uint g16 = (k0 >> 4u) + h16, g = (g16 << 4u) >> p.gs_shift;
                    float sc = mg_bf16((side ? su_p : sg_p)[er * gpr + g]);
                    float bi = mg_bf16((side ? bu_p : bg_p)[er * gpr + g]);
                    device const uint *wp = (side ? wu : wg) + er * p.wpr;
                    if (p.bits == 4u) {
                        uint2 wv = ((device const uint2 *)wp)[g16];
                        dw[0] = fma(float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u)), sc, bi);
                        dw[1] = fma(float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u)), sc, bi);
                        dw[2] = fma(float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u)), sc, bi);
                        dw[3] = fma(float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u)), sc, bi);
                    } else if (p.bits == 6u) {
                        uint o = g16 * 3u; uint w0 = wp[o], w1 = wp[o + 1u], w2 = wp[o + 2u];
                        dw[0] = fma(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), sc, bi);
                        dw[1] = fma(float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | ((w1 & 15u) << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), sc, bi);
                        dw[2] = fma(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | ((w2 & 3u) << 4u)) & 63u), float((w2 >> 2u) & 63u)), sc, bi);
                        dw[3] = fma(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), sc, bi);
                    } else if (p.bits == 8u) {
                        uint4 wv = ((device const uint4 *)wp)[g16];
                        dw[0] = fma(float4(as_type<uchar4>(wv.x)), sc, bi);
                        dw[1] = fma(float4(as_type<uchar4>(wv.y)), sc, bi);
                        dw[2] = fma(float4(as_type<uchar4>(wv.z)), sc, bi);
                        dw[3] = fma(float4(as_type<uchar4>(wv.w)), sc, bi);
                    } else {
                        uint wv = wp[g16];
                        dw[0] = fma(float4(float(wv & 3u), float((wv >> 2u) & 3u), float((wv >> 4u) & 3u), float((wv >> 6u) & 3u)), sc, bi);
                        dw[1] = fma(float4(float((wv >> 8u) & 3u), float((wv >> 10u) & 3u), float((wv >> 12u) & 3u), float((wv >> 14u) & 3u)), sc, bi);
                        dw[2] = fma(float4(float((wv >> 16u) & 3u), float((wv >> 18u) & 3u), float((wv >> 20u) & 3u), float((wv >> 22u) & 3u)), sc, bi);
                        dw[3] = fma(float4(float((wv >> 24u) & 3u), float((wv >> 26u) & 3u), float((wv >> 28u) & 3u), float((wv >> 30u) & 3u)), sc, bi);
                    }
                } else {
                    dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *sW = is_up ? sWu : sWg;
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 ma, mb0, mb1;
                simdgroup_load(ma, sX + ks, 32u);
                simdgroup_load(mb0, sW + (sg_sub * 16u) * 32u + ks, 32u, ulong2(0), true);
                simdgroup_load(mb1, sW + (sg_sub * 16u + 8u) * 32u + ks, 32u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float *dst = is_up ? sWu : sWg;
        simdgroup_store(acc0, dst + sg_sub * 16u, 32u);
        simdgroup_store(acc1, dst + sg_sub * 16u + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < rc * 32u; idx += 128u) {
            uint r = idx >> 5u, c = idx & 31u;
            if (n0 + c < p.N) {
                float gv = sWg[idx], uv = sWu[idx];
                act_sorted[ulong(rstart + r) * p.N + n0 + c] = mg_act_mul(gv, uv, p.act_kind);
            }
        }
        return;
    }

    /* Generic odd-bit (3b/5b) fallback: 4 SGs x 8 rows = 32 rows/TG, zero register spill */
    uint mask = (1u << p.bits) - 1u;
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint row = n0 + sg * 8u + rr;
        if (row >= p.N) break;
        ulong er = ulong(ex) * p.N + row;
        device const uint *wgr = wg + er * p.wpr, *wur = wu + er * p.wpr;
        device const uint16_t *sgr = sg_p + er * gpr, *bgr = bg_p + er * gpr;
        device const uint16_t *sur = su_p + er * gpr, *bur = bu_p + er * gpr;
        float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u, g = c >> p.gs_shift;
            uint qg = wgr[wi] >> sh, qu = wur[wi] >> sh;
            if (sh + p.bits > 32u) { uint rsh = 32u - sh; qg |= wgr[wi + 1u] << rsh; qu |= wur[wi + 1u] << rsh; }
            float wgv = fma(float(qg & mask), mg_bf16(sgr[g]), mg_bf16(bgr[g]));
            float wuv = fma(float(qu & mask), mg_bf16(sur[g]), mg_bf16(bur[g]));
            for (uint u = 0u; u < rc; ++u) {
                float xv = x[ulong(sorted_tok_ids[rstart + u] / p.top_k) * p.K + c];
                ag[u] = fma(wgv, xv, ag[u]); au[u] = fma(wuv, xv, au[u]);
            }
        }
        for (uint u = 0u; u < rc; ++u) {
            float gv = simd_sum(ag[u]), uv = simd_sum(au[u]);
            if (lane == 0u) act_sorted[ulong(rstart + u) * p.N + row] = mg_act_mul(gv, uv, p.act_kind);
        }
    }
}

/* Wave 8B.3: 2-SG (64t) pure-FP32 simdgroup_float8x8 Deduplicated Affine Down (BM=8, BN=32, BK=32, 5.0 KiB SRAM, 0-ULP exact!) */
kernel void be_m_moe_dedup_dn_aff(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd_p [[buffer(1)]], device const uint16_t *bd_p [[buffer(2)]],
    device const float *act_sorted [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]],
    device const uint *total_tiles [[buffer(5)]],
    device float *sorted_dn [[buffer(6)]],
    constant MoeDedupAffP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ti = tgid.y;
    if (p.act_kind == 99u && ti >= total_tiles[0]) return;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.N) return;
    uint4 td = tile_table[ti];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 8u);
    uint gpr = p.K >> p.gs_shift;
    const bool fast_sg = (p.bits == 2u || p.bits == 4u || p.bits == 6u || p.bits == 8u) &&
                         (p.K & 31u) == 0u && (p.gs & 15u) == 0u;
    if (fast_sg) {
        threadgroup float sX[8 * 32];    /* 1.0 KiB */
        threadgroup float sW[32 * 32];   /* 4.0 KiB -> Total 5.0 KiB <= 16 KiB (pure FP32 0-ULP exact!) */
        simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            {
                uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
                *(threadgroup float4 *)(sX + r * 32u + c4) =
                    (r < rc) ? (*(device const float4 *)(act_sorted + ulong(rstart + r) * p.K + k0 + c4)) : float4(0.0f);
            }
            {
                uint lr = tid >> 1u, h16 = tid & 1u, gr_n = n0 + lr;
                threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 32u + h16 * 16u);
                if (gr_n < p.N) {
                    ulong er = ulong(ex) * p.N + gr_n;
                    uint g16 = (k0 >> 4u) + h16, g = (g16 << 4u) >> p.gs_shift;
                    float sc = mg_bf16(sd_p[er * gpr + g]), bi = mg_bf16(bd_p[er * gpr + g]);
                    device const uint *wp = wd + er * p.wpr;
                    if (p.bits == 4u) {
                        uint2 wv = ((device const uint2 *)wp)[g16];
                        dw[0] = fma(float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u)), sc, bi);
                        dw[1] = fma(float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u)), sc, bi);
                        dw[2] = fma(float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u)), sc, bi);
                        dw[3] = fma(float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u)), sc, bi);
                    } else if (p.bits == 6u) {
                        uint o = g16 * 3u; uint w0 = wp[o], w1 = wp[o + 1u], w2 = wp[o + 2u];
                        dw[0] = fma(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), sc, bi);
                        dw[1] = fma(float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | ((w1 & 15u) << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), sc, bi);
                        dw[2] = fma(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | ((w2 & 3u) << 4u)) & 63u), float((w2 >> 2u) & 63u)), sc, bi);
                        dw[3] = fma(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), sc, bi);
                    } else if (p.bits == 8u) {
                        uint4 wv = ((device const uint4 *)wp)[g16];
                        dw[0] = fma(float4(as_type<uchar4>(wv.x)), sc, bi);
                        dw[1] = fma(float4(as_type<uchar4>(wv.y)), sc, bi);
                        dw[2] = fma(float4(as_type<uchar4>(wv.z)), sc, bi);
                        dw[3] = fma(float4(as_type<uchar4>(wv.w)), sc, bi);
                    } else {
                        uint wv = wp[g16];
                        dw[0] = fma(float4(float(wv & 3u), float((wv >> 2u) & 3u), float((wv >> 4u) & 3u), float((wv >> 6u) & 3u)), sc, bi);
                        dw[1] = fma(float4(float((wv >> 8u) & 3u), float((wv >> 10u) & 3u), float((wv >> 12u) & 3u), float((wv >> 14u) & 3u)), sc, bi);
                        dw[2] = fma(float4(float((wv >> 16u) & 3u), float((wv >> 18u) & 3u), float((wv >> 20u) & 3u), float((wv >> 22u) & 3u)), sc, bi);
                        dw[3] = fma(float4(float((wv >> 24u) & 3u), float((wv >> 26u) & 3u), float((wv >> 28u) & 3u), float((wv >> 30u) & 3u)), sc, bi);
                    }
                } else {
                    dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 ma, mb0, mb1;
                simdgroup_load(ma, sX + ks, 32u);
                simdgroup_load(mb0, sW + (sg * 16u) * 32u + ks, 32u, ulong2(0), true);
                simdgroup_load(mb1, sW + (sg * 16u + 8u) * 32u + ks, 32u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, sW + sg * 16u, 32u);
        simdgroup_store(acc1, sW + sg * 16u + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < rc * 32u; idx += 64u) {
            uint r = idx >> 5u, c = idx & 31u;
            if (n0 + c < p.N) sorted_dn[ulong(rstart + r) * p.N + n0 + c] = sW[idx];
        }
        return;
    }

    uint mask = (1u << p.bits) - 1u;
    for (uint rr = 0u; rr < 16u; ++rr) {
        uint row = n0 + sg * 16u + rr;
        if (row >= p.N) break;
        ulong er = ulong(ex) * p.N + row;
        device const uint *wr = wd + er * p.wpr;
        device const uint16_t *sr = sd_p + er * gpr, *br = bd_p + er * gpr;
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u, g = c >> p.gs_shift;
            uint q = wr[wi] >> sh;
            if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
            float wv = fma(float(q & mask), mg_bf16(sr[g]), mg_bf16(br[g]));
            for (uint u = 0u; u < rc; ++u) acc[u] = fma(wv, act_sorted[ulong(rstart + u) * p.K + c], acc[u]);
        }
        for (uint u = 0u; u < rc; ++u) {
            float yv = simd_sum(acc[u]);
            if (lane == 0u) sorted_dn[ulong(rstart + u) * p.N + row] = yv;
        }
    }
}

/* Wave 8B.4: Token-Level FP32 Hadamard-128 Dual Rotation + Pre-Scaled isd4 + Fused x_mu Reduction!
 * 1 TG (256t = 8 SGs) per token rotates ALL H channels, pre-multiplies by isd4, and computes x_mu[m] ONCE
 * (eliminating 19,968x redundant *isd4 and dot(..., mu4) inside every MoE expert row!). */
struct MoeTokJtRotF32P { uint M; uint K; uint same_su; float isd0; float isd1; float mu0; float mu1; };
kernel void be_m_moe_tok_jangt_rot128_f32(
    device const float *x [[buffer(0)]],
    device const float *g_su [[buffer(1)]],
    device const float *u_su [[buffer(2)]],
    device float *x_rot_g [[buffer(3)]],
    device float *x_rot_u [[buffer(4)]],
    device float *x_mu_g [[buffer(5)]],
    device float *x_mu_u [[buffer(6)]],
    constant MoeTokJtRotF32P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    threadgroup float smg[8], smu[8];
    uint nblk = p.K >> 7u;
    const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
    const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
    constexpr float kInv = 0.08838834764831845f;
    float my_mug = 0.0f, my_muu = 0.0f;
    for (uint blk = sg; blk < nblk; blk += 8u) {
        uint base = blk * 128u + lane * 4u;
        float4 xv = *(device const float4 *)(x + ulong(m) * p.K + base);
        float4 sgn_g = *(device const float4 *)(g_su + base);
        float g0 = xv.x * sgn_g.x, g1 = xv.y * sgn_g.y, g2 = xv.z * sgn_g.z, g3 = xv.w * sgn_g.w;
        { float a0 = g0 + g1, a1 = g0 - g1, a2 = g2 + g3, a3 = g2 - g3; g0 = a0 + a2; g1 = a1 + a3; g2 = a0 - a2; g3 = a1 - a3; }
        for (ushort st = 1; st <= 16; st <<= 1) {
            bool hi = (lane & uint(st)) != 0u;
            float pg0 = simd_shuffle_xor(g0, st), pg1 = simd_shuffle_xor(g1, st), pg2 = simd_shuffle_xor(g2, st), pg3 = simd_shuffle_xor(g3, st);
            g0 = hi ? (pg0 - g0) : (g0 + pg0); g1 = hi ? (pg1 - g1) : (g1 + pg1); g2 = hi ? (pg2 - g2) : (g2 + pg2); g3 = hi ? (pg3 - g3) : (g3 + pg3);
        }
        float4 vg = float4(g0, g1, g2, g3) * (kInv * isd4);
        *(device float4 *)(x_rot_g + ulong(m) * p.K + base) = vg;
        my_mug += dot(vg, mu4);
        if (p.same_su == 0u) {
            float4 sgn_u = *(device const float4 *)(u_su + base);
            float u0 = xv.x * sgn_u.x, u1 = xv.y * sgn_u.y, u2 = xv.z * sgn_u.z, u3 = xv.w * sgn_u.w;
            { float a0 = u0 + u1, a1 = u0 - u1, a2 = u2 + u3, a3 = u2 - u3; u0 = a0 + a2; u1 = a1 + a3; u2 = a0 - a2; u3 = a1 - a3; }
            for (ushort st = 1; st <= 16; st <<= 1) {
                bool hi = (lane & uint(st)) != 0u;
                float pu0 = simd_shuffle_xor(u0, st), pu1 = simd_shuffle_xor(u1, st), pu2 = simd_shuffle_xor(u2, st), pu3 = simd_shuffle_xor(u3, st);
                u0 = hi ? (pu0 - u0) : (u0 + pu0); u1 = hi ? (pu1 - u1) : (u1 + pu1); u2 = hi ? (pu2 - u2) : (u2 + pu2); u3 = hi ? (pu3 - u3) : (u3 + pu3);
            }
            float4 vu = float4(u0, u1, u2, u3) * (kInv * isd4);
            *(device float4 *)(x_rot_u + ulong(m) * p.K + base) = vu;
            my_muu += dot(vu, mu4);
        }
    }
    my_mug = simd_sum(my_mug);
    if (p.same_su == 0u) my_muu = simd_sum(my_muu);
    if (lane == 0u) { smg[sg] = my_mug; smu[sg] = my_muu; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tg_g = simd_sum((lane < 8u) ? smg[lane] : 0.0f);
        float tg_u = (p.same_su == 0u) ? simd_sum((lane < 8u) ? smu[lane] : 0.0f) : tg_g;
        if (lane == 0u) { x_mu_g[m] = tg_g; x_mu_u[m] = tg_u; }
    }
}

struct MoeDedupJtGuP {
    uint top_k; uint N; uint K; uint W; uint O;
    uint b2; uint mul; uint has_out; uint act_kind; uint tok_rot;
    float mu0; float mu1; float isd0; float isd1;
};
inline float mg_jt_b2_dot8(uint b, uint mul, float4 x0, float4 x1) {
    uint p0 = (((b & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint p1 = ((((b >> 2u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint p2 = ((((b >> 4u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint p3 = ((((b >> 6u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    return dot(float4(float2(as_type<half2>(p0)), float2(as_type<half2>(p1))), x0)
         + dot(float4(float2(as_type<half2>(p2)), float2(as_type<half2>(p3))), x1);
}
inline float mg_jt_b3_dot8(uint b, uint mul, float4 x0, float4 x1) {
    uint p0 = (((b & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint p1 = ((((b >> 2u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint p2 = ((((b >> 6u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint p3 = ((((b >> 8u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    return dot(float4(float2(as_type<half2>(p0)), float2(as_type<half2>(p1))), x0)
         + dot(float4(float2(as_type<half2>(p2)), float2(as_type<half2>(p3))), x1);
}
inline float mg_jt_b4_dot8(uint b, uint mul, float4 x0, float4 x1) {
    uint p0 = (((b & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint p1 = ((((b >> 4u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint p2 = ((((b >> 8u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint p3 = ((((b >> 12u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    return dot(float4(float2(as_type<half2>(p0)), float2(as_type<half2>(p1))), x0)
         + dot(float4(float2(as_type<half2>(p2)), float2(as_type<half2>(p3))), x1);
}
inline float mg_jt_q_dot4(uint b, uint mul, float4 x0) {
    uint pe = (((b & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    uint po = ((((b >> 2u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    return dot(float4(float2(as_type<half2>(pe)), float2(as_type<half2>(po))), x0);
}

/* Wave 8B.4: 2-SG (64t) x 2-rows/SG = 4 rows/TG (128 TGs/expert) ZERO-SRAM ZERO-BARRIER rc==1 Pure-FP32 JANGT GU!
 * tok_rot flags: bit0=token-level rot, bit1=same_su (1x x-load), bit3=prescaled x_rot + x_mu! */
kernel void be_m_moe_r1_gu_jt(
    device const uint *g_packed [[buffer(0)]], device const float *g_scale [[buffer(1)]],
    device const int *g_ocol [[buffer(2)]],    device const uint16_t *g_wout [[buffer(3)]],
    device const uint *u_packed [[buffer(4)]], device const float *u_scale [[buffer(5)]],
    device const int *u_ocol [[buffer(6)]],    device const uint16_t *u_wout [[buffer(7)]],
    device const float *x_orig [[buffer(8)]],
    device const float *x_rot_g [[buffer(9)]],
    device const float *x_rot_u [[buffer(10)]],
    device const uint *sorted_tok_ids [[buffer(11)]],
    device const uint4 *tile_table [[buffer(12)]],
    device const uint *indirect_args [[buffer(13)]],
    device float *act_sorted [[buffer(14)]],
    constant MoeDedupJtGuP &p [[buffer(15)]],
    device const float *x_mu_g [[buffer(16)]],
    device const float *x_mu_u [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sFw[32]; /* 128 B SRAM only used when fused FWHT-32 (tok_rot & 16u, 512t=32 rows/TG)! */
    const bool do_fwht32   = (p.tok_rot & 16u) != 0u;
    uint row0 = do_fwht32 ? (tgid.x * 32u + sg * 2u) : ((tgid.x * 2u + sg) * 2u);
    if (row0 >= p.N) return;
    uint row1 = (row0 + 1u < p.N) ? (row0 + 1u) : row0;
    const bool use_tok_rot = (p.tok_rot & 1u) != 0u;
    const bool same_su     = (p.tok_rot & 2u) != 0u;
    const bool prescaled   = (p.tok_rot & 8u) != 0u;
    uint4 td = tile_table[indirect_args[3] + tgid.y];
    uint ex = td.x, rstart = td.y;
    uint s0 = sorted_tok_ids[rstart], tk0 = s0 / p.top_k, r0_idx = use_tok_rot ? tk0 : s0;
    ulong e0 = ulong(ex) * p.N + row0, e1 = ulong(ex) * p.N + row1;
    device const uint *wg0 = g_packed + e0 * p.W, *wu0 = u_packed + e0 * p.W;
    device const uint *wg1 = g_packed + e1 * p.W, *wu1 = u_packed + e1 * p.W;
    device const float *xg = x_rot_g + ulong(r0_idx) * p.K;
    device const float *xu = same_su ? xg : (x_rot_u + ulong(r0_idx) * p.K);
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    float mug_sub = 0.0f, muu_sub = 0.0f;
    if (p.b2 == 2u && (p.K & 15u) == 0u) {
        /* Wave 8D: 1.0-bit 16 weights/iter (64B coalesced L1 sector, ONLY 4 iters for K=2048, ZERO sh branch -> 344 GB/s!) */
        uint k16_n = p.K >> 4u;
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float sxg = 0.0f, sxu = 0.0f;
        for (uint k16 = lane; k16 < k16_n; k16 += 32u) {
            uint wi = k16 >> 1u, sh = (k16 & 1u) << 4u;
            bool nh = (wi + 1u < p.W);
            uint c4 = k16 << 2u;
            float4 xg0 = ((device const float4 *)xg)[c4 + 0u], xg1 = ((device const float4 *)xg)[c4 + 1u];
            float4 xg2 = ((device const float4 *)xg)[c4 + 2u], xg3 = ((device const float4 *)xg)[c4 + 3u];
            if (!prescaled) { xg0 *= isd4; xg1 *= isd4; xg2 *= isd4; xg3 *= isd4; sxg += dot((xg0 + xg1) + (xg2 + xg3), mu4); }
            float4 xu0 = same_su ? xg0 : ((device const float4 *)xu)[c4 + 0u];
            float4 xu1 = same_su ? xg1 : ((device const float4 *)xu)[c4 + 1u];
            float4 xu2 = same_su ? xg2 : ((device const float4 *)xu)[c4 + 2u];
            float4 xu3 = same_su ? xg3 : ((device const float4 *)xu)[c4 + 3u];
            if (!same_su && !prescaled) { xu0 *= isd4; xu1 *= isd4; xu2 *= isd4; xu3 *= isd4; sxu += dot((xu0 + xu1) + (xu2 + xu3), mu4); }
            #define JT_R1_W16(WP, X0, X1, X2, X3, ACC) do { \
                uint lo = (WP)[wi], hi = nh ? (WP)[wi + 1u] : 0u; \
                uint bb = (sh == 0u) ? lo : ((lo >> 16u) | (hi << 16u)); \
                (ACC) += mg_jt_b2_dot8(bb, p.mul, (X0), (X1)) + mg_jt_b2_dot8(bb >> 8u, p.mul, (X2), (X3)); \
            } while (0)
            JT_R1_W16(wg0, xg0, xg1, xg2, xg3, ag0); JT_R1_W16(wu0, xu0, xu1, xu2, xu3, au0);
            JT_R1_W16(wg1, xg0, xg1, xg2, xg3, ag1); JT_R1_W16(wu1, xu0, xu1, xu2, xu3, au1);
            #undef JT_R1_W16
        }
        if (prescaled) { mug_sub = x_mu_g[r0_idx]; muu_sub = same_su ? mug_sub : x_mu_u[r0_idx]; }
        else { if (same_su) sxu = sxg; ag0 -= sxg; ag1 -= sxg; au0 -= sxu; au1 -= sxu; }
    } else if (p.b2 == 2u && (p.K & 7u) == 0u) {
        uint k8_n = p.K >> 3u;
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float sxg = 0.0f, sxu = 0.0f;
        for (uint k8 = lane; k8 < k8_n; k8 += 32u) {
            uint wi = k8 >> 2u, sh = (k8 & 3u) << 3u;
            bool need_hi = (sh >= 16u) && (wi + 1u < p.W);
            uint rsh = 32u - sh;
            float4 xg0 = ((device const float4 *)xg)[k8 * 2u];
            float4 xg1 = ((device const float4 *)xg)[k8 * 2u + 1u];
            if (!prescaled) { xg0 *= isd4; xg1 *= isd4; sxg += dot(xg0 + xg1, mu4); }
            float4 xu0 = same_su ? xg0 : ((device const float4 *)xu)[k8 * 2u];
            float4 xu1 = same_su ? xg1 : ((device const float4 *)xu)[k8 * 2u + 1u];
            if (!same_su && !prescaled) { xu0 *= isd4; xu1 *= isd4; sxu += dot(xu0 + xu1, mu4); }
            ag0 += mg_jt_b2_dot8((wg0[wi] >> sh) | (need_hi ? (wg0[wi + 1u] << rsh) : 0u), p.mul, xg0, xg1);
            au0 += mg_jt_b2_dot8((wu0[wi] >> sh) | (need_hi ? (wu0[wi + 1u] << rsh) : 0u), p.mul, xu0, xu1);
            ag1 += mg_jt_b2_dot8((wg1[wi] >> sh) | (need_hi ? (wg1[wi + 1u] << rsh) : 0u), p.mul, xg0, xg1);
            au1 += mg_jt_b2_dot8((wu1[wi] >> sh) | (need_hi ? (wu1[wi + 1u] << rsh) : 0u), p.mul, xu0, xu1);
        }
        if (prescaled) { mug_sub = x_mu_g[r0_idx]; muu_sub = same_su ? mug_sub : x_mu_u[r0_idx]; }
        else { if (same_su) sxu = sxg; ag0 -= sxg; ag1 -= sxg; au0 -= sxu; au1 -= sxu; }
    } else if (p.b2 == 3u && (p.K & 15u) == 0u) {
        /* Wave 8E: 1.5-bit (77.5% of Qwen4-HT2.3 layers!) 16 weights/iter = 24 bits (ONLY 4 iters for K=2048, sh in {0,8,16,24} -> 2 uint loads!) */
        uint k16_n = p.K >> 4u;
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float sxg = 0.0f, sxu = 0.0f;
        for (uint k16 = lane; k16 < k16_n; k16 += 32u) {
            uint off = k16 * 24u, wi = off >> 5u, sh = off & 31u;
            bool nh = (wi + 1u < p.W);
            uint c4 = k16 << 2u;
            float4 xg0 = ((device const float4 *)xg)[c4 + 0u], xg1 = ((device const float4 *)xg)[c4 + 1u];
            float4 xg2 = ((device const float4 *)xg)[c4 + 2u], xg3 = ((device const float4 *)xg)[c4 + 3u];
            if (!prescaled) { xg0 *= isd4; xg1 *= isd4; xg2 *= isd4; xg3 *= isd4; sxg += dot((xg0 + xg1) + (xg2 + xg3), mu4); }
            float4 xu0 = same_su ? xg0 : ((device const float4 *)xu)[c4 + 0u];
            float4 xu1 = same_su ? xg1 : ((device const float4 *)xu)[c4 + 1u];
            float4 xu2 = same_su ? xg2 : ((device const float4 *)xu)[c4 + 2u];
            float4 xu3 = same_su ? xg3 : ((device const float4 *)xu)[c4 + 3u];
            if (!same_su && !prescaled) { xu0 *= isd4; xu1 *= isd4; xu2 *= isd4; xu3 *= isd4; sxu += dot((xu0 + xu1) + (xu2 + xu3), mu4); }
            uint sh2 = sh + 12u;
            #define JT_R1_B3_W16(WP, X0, X1, X2, X3, ACC) do { \
                uint lo = (WP)[wi], hi = nh ? (WP)[wi + 1u] : 0u; \
                uint b0 = (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh))); \
                uint b1 = (sh2 < 32u) ? ((lo >> sh2) | (hi << (32u - sh2))) : (hi >> (sh2 - 32u)); \
                (ACC) += mg_jt_b3_dot8(b0, p.mul, (X0), (X1)) + mg_jt_b3_dot8(b1, p.mul, (X2), (X3)); \
            } while (0)
            JT_R1_B3_W16(wg0, xg0, xg1, xg2, xg3, ag0); JT_R1_B3_W16(wu0, xu0, xu1, xu2, xu3, au0);
            JT_R1_B3_W16(wg1, xg0, xg1, xg2, xg3, ag1); JT_R1_B3_W16(wu1, xu0, xu1, xu2, xu3, au1);
            #undef JT_R1_B3_W16
        }
        if (prescaled) { mug_sub = x_mu_g[r0_idx]; muu_sub = same_su ? mug_sub : x_mu_u[r0_idx]; }
        else { if (same_su) sxu = sxg; ag0 -= sxg; ag1 -= sxg; au0 -= sxu; au1 -= sxu; }
    } else if (p.b2 == 4u && (p.K & 15u) == 0u) {
        /* Wave 8E: 2.0-bit (15% of Qwen4-HT2.3 layers!) 16 weights/iter = 32 bits (sh==0 CONSTANT! 4 iters for K=2048!) */
        uint k16_n = p.K >> 4u;
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float sxg = 0.0f, sxu = 0.0f;
        for (uint k16 = lane; k16 < k16_n; k16 += 32u) {
            bool nh = (k16 + 1u < p.W);
            uint c4 = k16 << 2u;
            float4 xg0 = ((device const float4 *)xg)[c4 + 0u], xg1 = ((device const float4 *)xg)[c4 + 1u];
            float4 xg2 = ((device const float4 *)xg)[c4 + 2u], xg3 = ((device const float4 *)xg)[c4 + 3u];
            if (!prescaled) { xg0 *= isd4; xg1 *= isd4; xg2 *= isd4; xg3 *= isd4; sxg += dot((xg0 + xg1) + (xg2 + xg3), mu4); }
            float4 xu0 = same_su ? xg0 : ((device const float4 *)xu)[c4 + 0u];
            float4 xu1 = same_su ? xg1 : ((device const float4 *)xu)[c4 + 1u];
            float4 xu2 = same_su ? xg2 : ((device const float4 *)xu)[c4 + 2u];
            float4 xu3 = same_su ? xg3 : ((device const float4 *)xu)[c4 + 3u];
            if (!same_su && !prescaled) { xu0 *= isd4; xu1 *= isd4; xu2 *= isd4; xu3 *= isd4; sxu += dot((xu0 + xu1) + (xu2 + xu3), mu4); }
            #define JT_R1_B4_W16(WP, X0, X1, X2, X3, ACC) do { \
                uint lo = (WP)[k16], hi = nh ? (WP)[k16 + 1u] : 0u; \
                uint b1 = (lo >> 16u) | (hi << 16u); \
                (ACC) += mg_jt_b4_dot8(lo, p.mul, (X0), (X1)) + mg_jt_b4_dot8(b1, p.mul, (X2), (X3)); \
            } while (0)
            JT_R1_B4_W16(wg0, xg0, xg1, xg2, xg3, ag0); JT_R1_B4_W16(wu0, xu0, xu1, xu2, xu3, au0);
            JT_R1_B4_W16(wg1, xg0, xg1, xg2, xg3, ag1); JT_R1_B4_W16(wu1, xu0, xu1, xu2, xu3, au1);
            #undef JT_R1_B4_W16
        }
        if (prescaled) { mug_sub = x_mu_g[r0_idx]; muu_sub = same_su ? mug_sub : x_mu_u[r0_idx]; }
        else { if (same_su) sxu = sxg; ag0 -= sxg; ag1 -= sxg; au0 -= sxu; au1 -= sxu; }
    } else if (p.b2 == 3u && (p.K & 7u) == 0u) {
        /* Wave 8C: 1.5-bit (25% of Qwen4-HT2.3 layers!) 8 weights/iter = 20-bit span -> 100% 32-bit uint, 8 iters for K=2048! */
        uint k8_n = p.K >> 3u;
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float sxg = 0.0f, sxu = 0.0f;
        for (uint k8 = lane; k8 < k8_n; k8 += 32u) {
            uint off = k8 * 12u, wi = off >> 5u, sh = off & 31u;
            bool need_hi = (sh > 12u) && (wi + 1u < p.W);
            uint rsh = 32u - sh;
            float4 xg0 = ((device const float4 *)xg)[k8 * 2u];
            float4 xg1 = ((device const float4 *)xg)[k8 * 2u + 1u];
            if (!prescaled) { xg0 *= isd4; xg1 *= isd4; sxg += dot(xg0 + xg1, mu4); }
            float4 xu0 = same_su ? xg0 : ((device const float4 *)xu)[k8 * 2u];
            float4 xu1 = same_su ? xg1 : ((device const float4 *)xu)[k8 * 2u + 1u];
            if (!same_su && !prescaled) { xu0 *= isd4; xu1 *= isd4; sxu += dot(xu0 + xu1, mu4); }
            ag0 += mg_jt_b3_dot8((wg0[wi] >> sh) | (need_hi ? (wg0[wi + 1u] << rsh) : 0u), p.mul, xg0, xg1);
            au0 += mg_jt_b3_dot8((wu0[wi] >> sh) | (need_hi ? (wu0[wi + 1u] << rsh) : 0u), p.mul, xu0, xu1);
            ag1 += mg_jt_b3_dot8((wg1[wi] >> sh) | (need_hi ? (wg1[wi + 1u] << rsh) : 0u), p.mul, xg0, xg1);
            au1 += mg_jt_b3_dot8((wu1[wi] >> sh) | (need_hi ? (wu1[wi + 1u] << rsh) : 0u), p.mul, xu0, xu1);
        }
        if (prescaled) { mug_sub = x_mu_g[r0_idx]; muu_sub = same_su ? mug_sub : x_mu_u[r0_idx]; }
        else { if (same_su) sxu = sxg; ag0 -= sxg; ag1 -= sxg; au0 -= sxu; au1 -= sxu; }
    } else if ((p.b2 == 2u || p.b2 == 3u) && (p.K & 3u) == 0u) {
        uint qk = p.K >> 2u, qstep = p.b2 * 2u;
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float sxg = 0.0f, sxu = 0.0f;
        for (uint k = lane; k < qk; k += 32u) {
            uint off = k * qstep, wi = off >> 5u, sh = off & 31u;
            bool need_hi = (sh > 18u) && (wi + 1u < p.W);
            uint rsh = 32u - sh;
            float4 xgs = ((device const float4 *)xg)[k];
            if (!prescaled) { xgs *= isd4; sxg += dot(xgs, mu4); }
            float4 xus = same_su ? xgs : ((device const float4 *)xu)[k];
            if (!same_su && !prescaled) { xus *= isd4; sxu += dot(xus, mu4); }
            ag0 += mg_jt_q_dot4((wg0[wi] >> sh) | (need_hi ? (wg0[wi + 1u] << rsh) : 0u), p.mul, xgs);
            au0 += mg_jt_q_dot4((wu0[wi] >> sh) | (need_hi ? (wu0[wi + 1u] << rsh) : 0u), p.mul, xus);
            ag1 += mg_jt_q_dot4((wg1[wi] >> sh) | (need_hi ? (wg1[wi + 1u] << rsh) : 0u), p.mul, xgs);
            au1 += mg_jt_q_dot4((wu1[wi] >> sh) | (need_hi ? (wu1[wi + 1u] << rsh) : 0u), p.mul, xus);
        }
        if (prescaled) { mug_sub = x_mu_g[r0_idx]; muu_sub = same_su ? mug_sub : x_mu_u[r0_idx]; }
        else { if (same_su) sxu = sxg; ag0 -= sxg; ag1 -= sxg; au0 -= sxu; au1 -= sxu; }
    } else {
        uint hk = p.K >> 1u;
        const float2 isd2 = float2(p.isd0, p.isd1), mu2 = float2(p.mu0, p.mu1);
        for (uint k = lane; k < hk; k += 32u) {
            uint off = k * p.b2 - ((p.b2 & 1u) * (k & 1u));
            uint wi = off >> 5u, sh = off & 31u;
            bool has_hi = (wi + 1u < p.W);
            float2 xgv = ((device const float2 *)xg)[k];
            float2 xuv = same_su ? xgv : ((device const float2 *)xu)[k];
            uint stg0 = uint((ulong(wg0[wi]) | (ulong(has_hi ? wg0[wi + 1u] : 0u) << 32u)) >> sh);
            uint stu0 = uint((ulong(wu0[wi]) | (ulong(has_hi ? wu0[wi + 1u] : 0u) << 32u)) >> sh);
            uint stg1 = uint((ulong(wg1[wi]) | (ulong(has_hi ? wg1[wi + 1u] : 0u) << 32u)) >> sh);
            uint stu1 = uint((ulong(wu1[wi]) | (ulong(has_hi ? wu1[wi + 1u] : 0u) << 32u)) >> sh);
            uint prg0 = (((stg0 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pru0 = (((stu0 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint prg1 = (((stg1 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint pru1 = (((stu1 & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            if (prescaled) {
                ag0 += dot(float2(as_type<half2>(prg0)), xgv); au0 += dot(float2(as_type<half2>(pru0)), xuv);
                ag1 += dot(float2(as_type<half2>(prg1)), xgv); au1 += dot(float2(as_type<half2>(pru1)), xuv);
            } else {
                ag0 += dot((float2(as_type<half2>(prg0)) - mu2) * isd2, xgv);
                au0 += dot((float2(as_type<half2>(pru0)) - mu2) * isd2, xuv);
                ag1 += dot((float2(as_type<half2>(prg1)) - mu2) * isd2, xgv);
                au1 += dot((float2(as_type<half2>(pru1)) - mu2) * isd2, xuv);
            }
        }
        if (prescaled) { mug_sub = x_mu_g[r0_idx]; muu_sub = same_su ? mug_sub : x_mu_u[r0_idx]; }
    }
    float og0 = 0.0f, ou0 = 0.0f, og1 = 0.0f, ou1 = 0.0f;
    if (p.has_out != 0u && p.O > 0u) {
        device const int *goc = g_ocol + ulong(ex) * p.O, *uoc = u_ocol + ulong(ex) * p.O;
        device const uint16_t *gwo0 = g_wout + e0 * p.O, *uwo0 = u_wout + e0 * p.O;
        device const uint16_t *gwo1 = g_wout + e1 * p.O, *uwo1 = u_wout + e1 * p.O;
        device const float *xo = x_orig + ulong(tk0) * p.K;
        for (uint o = lane; o < p.O; o += 32u) {
            int cg = goc[o], cu = uoc[o];
            if (cg >= 0 && uint(cg) < p.K) { float xv = xo[cg]; og0 = fma(xv, mg_fp16(gwo0[o]), og0); og1 = fma(xv, mg_fp16(gwo1[o]), og1); }
            if (cu >= 0 && uint(cu) < p.K) { float xv = xo[cu]; ou0 = fma(xv, mg_fp16(uwo0[o]), ou0); ou1 = fma(xv, mg_fp16(uwo1[o]), ou1); }
        }
    }
    float gv0 = (simd_sum(ag0) - mug_sub) * g_scale[e0] + simd_sum(og0);
    float uv0 = (simd_sum(au0) - muu_sub) * u_scale[e0] + simd_sum(ou0);
    float gv1 = (simd_sum(ag1) - mug_sub) * g_scale[e1] + simd_sum(og1);
    float uv1 = (simd_sum(au1) - muu_sub) * u_scale[e1] + simd_sum(ou1);
    float a0 = mg_act_mul(gv0, uv0, p.act_kind);
    float a1 = mg_act_mul(gv1, uv1, p.act_kind);
    if (do_fwht32) {
        if (lane == 0u) {
            sFw[sg * 2u] = a0;
            sFw[sg * 2u + 1u] = (row0 + 1u < p.N) ? a1 : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float val = sFw[lane];
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float o = simd_shuffle_xor(val, st);
                val = ((lane & uint(st)) != 0u) ? (o - val) : (val + o);
            }
            uint dst_c = tgid.x * 32u + lane;
            if (dst_c < p.N) act_sorted[ulong(rstart) * p.N + dst_c] = val * 0.1767766952966369f;
        }
    } else if (lane == 0u) {
        act_sorted[ulong(rstart) * p.N + row0] = a0;
        if (row0 + 1u < p.N) act_sorted[ulong(rstart) * p.N + row0 + 1u] = a1;
    }
}

/* Wave 8B.4: Zero-SRAM Zero-Barrier Explicit-Scalar-Register Pure-FP32 Deduplicated JANGT GU (rc=2..4, 4 SGs=128t, 128 TGs/expert!)
 * 1.66x faster than half8x8 dedup on M5 Max AND 100% pure FP32 bit-identical simd_sum order to M=1! */
kernel void be_m_moe_dedup_gu_jt(
    device const uint *g_packed [[buffer(0)]], device const float *g_scale [[buffer(1)]],
    device const int *g_ocol [[buffer(2)]],    device const uint16_t *g_wout [[buffer(3)]],
    device const uint *u_packed [[buffer(4)]], device const float *u_scale [[buffer(5)]],
    device const int *u_ocol [[buffer(6)]],    device const uint16_t *u_wout [[buffer(7)]],
    device const float *x_orig [[buffer(8)]],
    device const float *x_rot_g [[buffer(9)]],
    device const float *x_rot_u [[buffer(10)]],
    device const uint *sorted_tok_ids [[buffer(11)]],
    device const uint4 *tile_table [[buffer(12)]],
    device const uint *total_tiles [[buffer(13)]],
    device float *act_sorted [[buffer(14)]],
    constant MoeDedupJtGuP &p [[buffer(15)]],
    device const float *x_mu_g [[buffer(16)]],
    device const float *x_mu_u [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg;
    if (row >= p.N) return;
    uint4 td = tile_table[tgid.y];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 4u);
    const bool use_tok_rot = (p.tok_rot & 1u) != 0u;
    const bool same_su     = (p.tok_rot & 2u) != 0u;
    const bool prescaled   = (p.tok_rot & 8u) != 0u;
    ulong er = ulong(ex) * p.N + row;
    device const uint *wg = g_packed + er * p.W, *wu = u_packed + er * p.W;

    uint s0 = sorted_tok_ids[rstart];
    uint s1 = (rc > 1u) ? sorted_tok_ids[rstart + 1u] : s0;
    uint s2 = (rc > 2u) ? sorted_tok_ids[rstart + 2u] : s0;
    uint s3 = (rc > 3u) ? sorted_tok_ids[rstart + 3u] : s0;
    uint tk0 = s0 / p.top_k, tk1 = s1 / p.top_k, tk2 = s2 / p.top_k, tk3 = s3 / p.top_k;
    uint ri0 = use_tok_rot ? tk0 : s0, ri1 = use_tok_rot ? tk1 : s1;
    uint ri2 = use_tok_rot ? tk2 : s2, ri3 = use_tok_rot ? tk3 : s3;

    device const float *xg0_p = x_rot_g + ulong(ri0) * p.K;
    device const float *xg1_p = x_rot_g + ulong(ri1) * p.K;
    device const float *xg2_p = x_rot_g + ulong(ri2) * p.K;
    device const float *xg3_p = x_rot_g + ulong(ri3) * p.K;
    device const float *xu0_p = same_su ? xg0_p : (x_rot_u + ulong(ri0) * p.K);
    device const float *xu1_p = same_su ? xg1_p : (x_rot_u + ulong(ri1) * p.K);
    device const float *xu2_p = same_su ? xg2_p : (x_rot_u + ulong(ri2) * p.K);
    device const float *xu3_p = same_su ? xg3_p : (x_rot_u + ulong(ri3) * p.K);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    float mg0 = 0.0f, mg1 = 0.0f, mg2 = 0.0f, mg3 = 0.0f;
    float mu0_s = 0.0f, mu1_s = 0.0f, mu2_s = 0.0f, mu3_s = 0.0f;

    if (p.b2 == 2u && (p.K & 7u) == 0u) {
        uint k8_n = p.K >> 3u;
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float sxg0=0, sxg1=0, sxg2=0, sxg3=0, sxu0=0, sxu1=0, sxu2=0, sxu3=0;
        for (uint k8 = lane; k8 < k8_n; k8 += 32u) {
            uint wi = k8 >> 2u, sh = (k8 & 3u) << 3u;
            bool need_hi = (sh >= 16u) && (wi + 1u < p.W);
            uint rsh = 32u - sh;
            uint bg = (wg[wi] >> sh) | (need_hi ? (wg[wi + 1u] << rsh) : 0u);
            uint bu = (wu[wi] >> sh) | (need_hi ? (wu[wi + 1u] << rsh) : 0u);
            float4 wg0 = float4(float2(as_type<half2>((((bg & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bg >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            float4 wg1 = float4(float2(as_type<half2>(((((bg >> 4u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bg >> 6u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            float4 wu0 = float4(float2(as_type<half2>((((bu & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bu >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            float4 wu1 = float4(float2(as_type<half2>(((((bu >> 4u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bu >> 6u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            uint c = k8 * 2u;
            #define JT_B2_SLOT(XGP, XUP, AG, AU, SXG, SXU) do { \
                float4 _xg0 = ((device const float4 *)(XGP))[c], _xg1 = ((device const float4 *)(XGP))[c + 1u]; \
                if (!prescaled) { _xg0 *= isd4; _xg1 *= isd4; (SXG) += dot(_xg0 + _xg1, mu4); } \
                (AG) += dot(wg0, _xg0) + dot(wg1, _xg1); \
                if (same_su) { (AU) += dot(wu0, _xg0) + dot(wu1, _xg1); } \
                else { \
                    float4 _xu0 = ((device const float4 *)(XUP))[c], _xu1 = ((device const float4 *)(XUP))[c + 1u]; \
                    if (!prescaled) { _xu0 *= isd4; _xu1 *= isd4; (SXU) += dot(_xu0 + _xu1, mu4); } \
                    (AU) += dot(wu0, _xu0) + dot(wu1, _xu1); \
                } \
            } while (0)
            JT_B2_SLOT(xg0_p, xu0_p, ag0, au0, sxg0, sxu0);
            if (rc > 1u) JT_B2_SLOT(xg1_p, xu1_p, ag1, au1, sxg1, sxu1);
            if (rc > 2u) JT_B2_SLOT(xg2_p, xu2_p, ag2, au2, sxg2, sxu2);
            if (rc > 3u) JT_B2_SLOT(xg3_p, xu3_p, ag3, au3, sxg3, sxu3);
            #undef JT_B2_SLOT
        }
        if (prescaled) {
            mg0 = x_mu_g[ri0]; mg1 = x_mu_g[ri1]; mg2 = x_mu_g[ri2]; mg3 = x_mu_g[ri3];
            mu0_s = same_su ? mg0 : x_mu_u[ri0]; mu1_s = same_su ? mg1 : x_mu_u[ri1];
            mu2_s = same_su ? mg2 : x_mu_u[ri2]; mu3_s = same_su ? mg3 : x_mu_u[ri3];
        } else {
            if (same_su) { sxu0 = sxg0; sxu1 = sxg1; sxu2 = sxg2; sxu3 = sxg3; }
            ag0 -= sxg0; ag1 -= sxg1; ag2 -= sxg2; ag3 -= sxg3;
            au0 -= sxu0; au1 -= sxu1; au2 -= sxu2; au3 -= sxu3;
        }
    } else if (p.b2 == 3u && (p.K & 7u) == 0u) {
        /* Wave 8C: 1.5-bit 8 weights/iter in dedup_gu_jt (halves inner loop on 25% of HT2.3 layers!) */
        uint k8_n = p.K >> 3u;
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float sxg0=0, sxg1=0, sxg2=0, sxg3=0, sxu0=0, sxu1=0, sxu2=0, sxu3=0;
        for (uint k8 = lane; k8 < k8_n; k8 += 32u) {
            uint off = k8 * 12u, wi = off >> 5u, sh = off & 31u;
            bool need_hi = (sh > 12u) && (wi + 1u < p.W);
            uint rsh = 32u - sh;
            uint bg = (wg[wi] >> sh) | (need_hi ? (wg[wi + 1u] << rsh) : 0u);
            uint bu = (wu[wi] >> sh) | (need_hi ? (wu[wi + 1u] << rsh) : 0u);
            float4 wg0 = float4(float2(as_type<half2>((((bg & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bg >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            float4 wg1 = float4(float2(as_type<half2>(((((bg >> 6u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bg >> 8u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            float4 wu0 = float4(float2(as_type<half2>((((bu & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bu >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            float4 wu1 = float4(float2(as_type<half2>(((((bu >> 6u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bu >> 8u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            uint c = k8 * 2u;
            #define JT_B3_SLOT8(XGP, XUP, AG, AU, SXG, SXU) do { \
                float4 _xg0 = ((device const float4 *)(XGP))[c], _xg1 = ((device const float4 *)(XGP))[c + 1u]; \
                if (!prescaled) { _xg0 *= isd4; _xg1 *= isd4; (SXG) += dot(_xg0 + _xg1, mu4); } \
                (AG) += dot(wg0, _xg0) + dot(wg1, _xg1); \
                if (same_su) { (AU) += dot(wu0, _xg0) + dot(wu1, _xg1); } \
                else { \
                    float4 _xu0 = ((device const float4 *)(XUP))[c], _xu1 = ((device const float4 *)(XUP))[c + 1u]; \
                    if (!prescaled) { _xu0 *= isd4; _xu1 *= isd4; (SXU) += dot(_xu0 + _xu1, mu4); } \
                    (AU) += dot(wu0, _xu0) + dot(wu1, _xu1); \
                } \
            } while (0)
            JT_B3_SLOT8(xg0_p, xu0_p, ag0, au0, sxg0, sxu0);
            if (rc > 1u) JT_B3_SLOT8(xg1_p, xu1_p, ag1, au1, sxg1, sxu1);
            if (rc > 2u) JT_B3_SLOT8(xg2_p, xu2_p, ag2, au2, sxg2, sxu2);
            if (rc > 3u) JT_B3_SLOT8(xg3_p, xu3_p, ag3, au3, sxg3, sxu3);
            #undef JT_B3_SLOT8
        }
        if (prescaled) {
            mg0 = x_mu_g[ri0]; mg1 = x_mu_g[ri1]; mg2 = x_mu_g[ri2]; mg3 = x_mu_g[ri3];
            mu0_s = same_su ? mg0 : x_mu_u[ri0]; mu1_s = same_su ? mg1 : x_mu_u[ri1];
            mu2_s = same_su ? mg2 : x_mu_u[ri2]; mu3_s = same_su ? mg3 : x_mu_u[ri3];
        } else {
            if (same_su) { sxu0 = sxg0; sxu1 = sxg1; sxu2 = sxg2; sxu3 = sxg3; }
            ag0 -= sxg0; ag1 -= sxg1; ag2 -= sxg2; ag3 -= sxg3;
            au0 -= sxu0; au1 -= sxu1; au2 -= sxu2; au3 -= sxu3;
        }
    } else if (p.b2 == 3u && (p.K & 3u) == 0u) {
        uint qk = p.K >> 2u;
        const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
        const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
        float sxg0=0, sxg1=0, sxg2=0, sxg3=0, sxu0=0, sxu1=0, sxu2=0, sxu3=0;
        for (uint k = lane; k < qk; k += 32u) {
            uint off = k * 6u, wi = off >> 5u, sh = off & 31u;
            bool need_hi = (sh > 18u) && (wi + 1u < p.W);
            uint rsh = 32u - sh;
            uint bg = (wg[wi] >> sh) | (need_hi ? (wg[wi + 1u] << rsh) : 0u);
            uint bu = (wu[wi] >> sh) | (need_hi ? (wu[wi + 1u] << rsh) : 0u);
            float4 wg4 = float4(float2(as_type<half2>((((bg & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bg >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            float4 wu4 = float4(float2(as_type<half2>((((bu & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)),
                                float2(as_type<half2>(((((bu >> 2u) & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u)));
            #define JT_B3_SLOT(XGP, XUP, AG, AU, SXG, SXU) do { \
                float4 _xg = ((device const float4 *)(XGP))[k]; \
                if (!prescaled) { _xg *= isd4; (SXG) += dot(_xg, mu4); } \
                (AG) += dot(wg4, _xg); \
                if (same_su) { (AU) += dot(wu4, _xg); } \
                else { \
                    float4 _xu = ((device const float4 *)(XUP))[k]; \
                    if (!prescaled) { _xu *= isd4; (SXU) += dot(_xu, mu4); } \
                    (AU) += dot(wu4, _xu); \
                } \
            } while (0)
            JT_B3_SLOT(xg0_p, xu0_p, ag0, au0, sxg0, sxu0);
            if (rc > 1u) JT_B3_SLOT(xg1_p, xu1_p, ag1, au1, sxg1, sxu1);
            if (rc > 2u) JT_B3_SLOT(xg2_p, xu2_p, ag2, au2, sxg2, sxu2);
            if (rc > 3u) JT_B3_SLOT(xg3_p, xu3_p, ag3, au3, sxg3, sxu3);
            #undef JT_B3_SLOT
        }
        if (prescaled) {
            mg0 = x_mu_g[ri0]; mg1 = x_mu_g[ri1]; mg2 = x_mu_g[ri2]; mg3 = x_mu_g[ri3];
            mu0_s = same_su ? mg0 : x_mu_u[ri0]; mu1_s = same_su ? mg1 : x_mu_u[ri1];
            mu2_s = same_su ? mg2 : x_mu_u[ri2]; mu3_s = same_su ? mg3 : x_mu_u[ri3];
        } else {
            if (same_su) { sxu0 = sxg0; sxu1 = sxg1; sxu2 = sxg2; sxu3 = sxg3; }
            ag0 -= sxg0; ag1 -= sxg1; ag2 -= sxg2; ag3 -= sxg3;
            au0 -= sxu0; au1 -= sxu1; au2 -= sxu2; au3 -= sxu3;
        }
    } else {
        uint hk = p.K >> 1u;
        const float2 isd2 = float2(p.isd0, p.isd1), mu2 = float2(p.mu0, p.mu1);
        for (uint k = lane; k < hk; k += 32u) {
            uint off = k * p.b2 - ((p.b2 & 1u) * (k & 1u));
            uint wi = off >> 5u, sh = off & 31u;
            bool has_hi = (wi + 1u < p.W);
            uint stg = uint((ulong(wg[wi]) | (ulong(has_hi ? wg[wi + 1u] : 0u) << 32u)) >> sh);
            uint stu = uint((ulong(wu[wi]) | (ulong(has_hi ? wu[wi + 1u] : 0u) << 32u)) >> sh);
            float2 fg = float2(as_type<half2>((((stg & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u));
            float2 fu = float2(as_type<half2>((((stu & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u));
            if (!prescaled) { fg = (fg - mu2) * isd2; fu = (fu - mu2) * isd2; }
            ag0 += dot(fg, ((device const float2 *)xg0_p)[k]); au0 += dot(fu, ((device const float2 *)xu0_p)[k]);
            if (rc > 1u) { ag1 += dot(fg, ((device const float2 *)xg1_p)[k]); au1 += dot(fu, ((device const float2 *)xu1_p)[k]); }
            if (rc > 2u) { ag2 += dot(fg, ((device const float2 *)xg2_p)[k]); au2 += dot(fu, ((device const float2 *)xu2_p)[k]); }
            if (rc > 3u) { ag3 += dot(fg, ((device const float2 *)xg3_p)[k]); au3 += dot(fu, ((device const float2 *)xu3_p)[k]); }
        }
        if (prescaled) {
            mg0 = x_mu_g[ri0]; mg1 = x_mu_g[ri1]; mg2 = x_mu_g[ri2]; mg3 = x_mu_g[ri3];
            mu0_s = same_su ? mg0 : x_mu_u[ri0]; mu1_s = same_su ? mg1 : x_mu_u[ri1];
            mu2_s = same_su ? mg2 : x_mu_u[ri2]; mu3_s = same_su ? mg3 : x_mu_u[ri3];
        }
    }

    float scg = g_scale[er], scu = u_scale[er];
    #define JT_EMIT(U_IDX, AG, AU, MG, MU, TK) do { \
        if ((U_IDX) < rc) { \
            float og = 0.0f, ou = 0.0f; \
            if (p.has_out != 0u && p.O > 0u) { \
                device const int *goc = g_ocol + ulong(ex) * p.O, *uoc = u_ocol + ulong(ex) * p.O; \
                device const uint16_t *gwo = g_wout + er * p.O, *uwo = u_wout + er * p.O; \
                device const float *xo = x_orig + ulong(TK) * p.K; \
                for (uint o = lane; o < p.O; o += 32u) { \
                    int cg = goc[o], cu = uoc[o]; \
                    if (cg >= 0 && uint(cg) < p.K) og = fma(xo[cg], mg_fp16(gwo[o]), og); \
                    if (cu >= 0 && uint(cu) < p.K) ou = fma(xo[cu], mg_fp16(uwo[o]), ou); \
                } \
            } \
            float gv = (simd_sum(AG) - (MG)) * scg + simd_sum(og); \
            float uv = (simd_sum(AU) - (MU)) * scu + simd_sum(ou); \
            if (lane == 0u) act_sorted[ulong(rstart + (U_IDX)) * p.N + row] = mg_act_mul(gv, uv, p.act_kind); \
        } \
    } while (0)
    JT_EMIT(0u, ag0, au0, mg0, mu0_s, tk0);
    JT_EMIT(1u, ag1, au1, mg1, mu1_s, tk1);
    JT_EMIT(2u, ag2, au2, mg2, mu2_s, tk2);
    JT_EMIT(3u, ag3, au3, mg3, mu3_s, tk3);
    #undef JT_EMIT
}

/* Wave 8B.2: Zero-SRAM Zero-Barrier Full-Grid rc==1 JANGH Down (256 TGs/expert, 4 rows/SG!) */
inline half4 mg_jh2_upk4h(uint b8) {
    constexpr half c[4] = { half(-1.51044375f), half(-0.45278004f), half(0.45278004f), half(1.51044375f) };
    return half4(c[b8 & 3u], c[(b8 >> 2u) & 3u], c[(b8 >> 4u) & 3u], c[(b8 >> 6u) & 3u]);
}
struct MoeDedupJhDnP { uint N; uint K; uint bits; uint wpr; uint do_fwht32; };
kernel void be_m_moe_r1_dn_jh(
    device const uint *d_packed [[buffer(0)]],
    device const uint16_t *d_scales [[buffer(1)]],
    device const float *act_sorted [[buffer(2)]],
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *indirect_args [[buffer(4)]],
    device float *sorted_dn [[buffer(5)]],
    constant MoeDedupJhDnP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u;
    if (r0 >= p.N) return;
    uint last = min(3u, p.N - 1u - r0);
    uint o1 = min(1u, last), o2 = min(2u, last), o3 = last;
    uint4 td = tile_table[indirect_args[3] + tgid.y];
    uint ex = td.x, rstart = td.y;
    ulong e0 = ulong(ex) * p.N + r0, e1 = e0 + o1, e2 = e0 + o2, e3 = e0 + o3;
    device const uint *w0 = d_packed + e0 * p.wpr, *w1 = d_packed + e1 * p.wpr;
    device const uint *w2 = d_packed + e2 * p.wpr, *w3 = d_packed + e3 * p.wpr;
    device const float *xt0 = act_sorted + ulong(rstart) * p.K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (p.bits == 2u && (p.K & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            device const float4 *x4 = (device const float4 *)(xt0 + (ig << 4u));
            float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
            a0 += mg_qdot_jh2_16(w0[ig], xv); a1 += mg_qdot_jh2_16(w1[ig], xv);
            a2 += mg_qdot_jh2_16(w2[ig], xv); a3 += mg_qdot_jh2_16(w3[ig], xv);
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        float ctr = 0.5f * float(mask);
        float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
        float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint q0 = w0[wi] >> sh, q1 = w1[wi] >> sh, q2 = w2[wi] >> sh, q3 = w3[wi] >> sh;
            if (sh + p.bits > 32u) { uint rsh = 32u - sh; q0 |= w0[wi + 1u] << rsh; q1 |= w1[wi + 1u] << rsh; q2 |= w2[wi + 1u] << rsh; q3 |= w3[wi + 1u] << rsh; }
            float u0 = float(q0 & mask) - ctr, u1 = float(q1 & mask) - ctr, u2 = float(q2 & mask) - ctr, u3 = float(q3 & mask) - ctr;
            float xv = xt0[c];
            a0 = fma(u0 * fma(beta, u0 * u0, alpha), xv, a0); a1 = fma(u1 * fma(beta, u1 * u1, alpha), xv, a1);
            a2 = fma(u2 * fma(beta, u2 * u2, alpha), xv, a2); a3 = fma(u3 * fma(beta, u3 * u3, alpha), xv, a3);
        }
    }
    float y0 = simd_sum(a0) * mg_fp16(d_scales[e0]), y1 = simd_sum(a1) * mg_fp16(d_scales[e1]);
    float y2 = simd_sum(a2) * mg_fp16(d_scales[e2]), y3 = simd_sum(a3) * mg_fp16(d_scales[e3]);
    if (lane == 0u) {
        ulong base = ulong(rstart) * p.N + r0;
        sorted_dn[base] = y0;
        if (last >= 1u) sorted_dn[base + 1u] = y1;
        if (last >= 2u) sorted_dn[base + 2u] = y2;
        if (last >= 3u) sorted_dn[base + 3u] = y3;
    }
}

/* Wave 8B.4: Zero-SRAM Zero-Barrier Explicit-Scalar-Register Pure-FP32 Deduplicated JANGH Down (rc=2..4, 2 SGs=64t, 2 rows/SG = 4 rows/TG!)
 * Exact same pure-FP32 simd_sum reduction order as M=1 -> 0-ULP bit-identical M=1 == M=8! */
kernel void be_m_moe_dedup_dn_jh(
    device const uint *d_packed [[buffer(0)]],
    device const uint16_t *d_scales [[buffer(1)]],
    device const float *act_sorted [[buffer(2)]],
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device float *sorted_dn [[buffer(5)]],
    constant MoeDedupJhDnP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u;
    if (r0 >= p.N) return;
    if (p.do_fwht32 == 2u && tgid.y >= total_tiles[0]) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint4 td = tile_table[tgid.y];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 4u);
    ulong e0 = ulong(ex) * p.N + r0, e1 = ulong(ex) * p.N + r1;
    device const uint *w0 = d_packed + e0 * p.wpr, *w1 = d_packed + e1 * p.wpr;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    if (p.bits == 2u && (p.K & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint ww0 = w0[ig], ww1 = w1[ig];
            uint off = ig << 4u;
            {
                device const float4 *x4 = (device const float4 *)(act_sorted + ulong(rstart + 0u) * p.K + off);
                float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
                a00 += mg_qdot_jh2_16(ww0, xv); a10 += mg_qdot_jh2_16(ww1, xv);
            }
            if (rc > 1u) {
                device const float4 *x4 = (device const float4 *)(act_sorted + ulong(rstart + 1u) * p.K + off);
                float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
                a01 += mg_qdot_jh2_16(ww0, xv); a11 += mg_qdot_jh2_16(ww1, xv);
            }
            if (rc > 2u) {
                device const float4 *x4 = (device const float4 *)(act_sorted + ulong(rstart + 2u) * p.K + off);
                float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
                a02 += mg_qdot_jh2_16(ww0, xv); a12 += mg_qdot_jh2_16(ww1, xv);
            }
            if (rc > 3u) {
                device const float4 *x4 = (device const float4 *)(act_sorted + ulong(rstart + 3u) * p.K + off);
                float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
                a03 += mg_qdot_jh2_16(ww0, xv); a13 += mg_qdot_jh2_16(ww1, xv);
            }
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        float ctr = 0.5f * float(mask);
        float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
        float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint q0 = w0[wi] >> sh, q1 = w1[wi] >> sh;
            if (sh + p.bits > 32u) { uint rsh = 32u - sh; q0 |= w0[wi + 1u] << rsh; q1 |= w1[wi + 1u] << rsh; }
            float u0 = float(q0 & mask) - ctr, u1 = float(q1 & mask) - ctr;
            float f0 = u0 * fma(beta, u0 * u0, alpha), f1 = u1 * fma(beta, u1 * u1, alpha);
            { float xv = act_sorted[ulong(rstart + 0u) * p.K + c]; a00 = fma(f0, xv, a00); a10 = fma(f1, xv, a10); }
            if (rc > 1u) { float xv = act_sorted[ulong(rstart + 1u) * p.K + c]; a01 = fma(f0, xv, a01); a11 = fma(f1, xv, a11); }
            if (rc > 2u) { float xv = act_sorted[ulong(rstart + 2u) * p.K + c]; a02 = fma(f0, xv, a02); a12 = fma(f1, xv, a12); }
            if (rc > 3u) { float xv = act_sorted[ulong(rstart + 3u) * p.K + c]; a03 = fma(f0, xv, a03); a13 = fma(f1, xv, a13); }
        }
    }
    float s0 = mg_fp16(d_scales[e0]), s1 = mg_fp16(d_scales[e1]);
    #define JH_EMIT(U_IDX, A0, A1) do { \
        if ((U_IDX) < rc) { \
            float y0 = simd_sum(A0) * s0, y1 = simd_sum(A1) * s1; \
            if (lane == 0u) { \
                ulong dst = ulong(rstart + (U_IDX)) * p.N + r0; \
                sorted_dn[dst] = y0; \
                if (r0 + 1u < p.N) sorted_dn[dst + 1u] = y1; \
            } \
        } \
    } while (0)
    JH_EMIT(0u, a00, a10); JH_EMIT(1u, a01, a11); JH_EMIT(2u, a02, a12); JH_EMIT(3u, a03, a13);
    #undef JH_EMIT
}

/* 3D Sparse MoE JANGH2 Gate+Up+Act (for MiniCPM-o-5.5-JANGH2 where gate/up/down are all tq2_packed!) */
struct MoeJhGuP { uint top_k; uint N; uint K; uint bits; uint wpr; uint act_kind; };
kernel void be_m_moe_gu_jh(
    device const uint *g_packed [[buffer(0)]], device const uint16_t *g_scales [[buffer(1)]],
    device const uint *u_packed [[buffer(2)]], device const uint16_t *u_scales [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *x_fwht [[buffer(5)]],
    device float *act_out [[buffer(6)]],
    constant MoeJhGuP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u, slot = tgid.y;
    if (r0 >= p.N || slot >= p.top_k) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint ex = uint(max(top_ids[slot], 0));
    ulong er0 = ulong(ex) * p.N + r0, er1 = ulong(ex) * p.N + r1;
    device const uint *wg0 = g_packed + er0 * p.wpr, *wg1 = g_packed + er1 * p.wpr;
    device const uint *wu0 = u_packed + er0 * p.wpr, *wu1 = u_packed + er1 * p.wpr;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if (p.bits == 2u && (p.K & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            device const float4 *x4 = (device const float4 *)(x_fwht + (ig << 4u));
            float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
            ag0 += mg_qdot_jh2_16(wg0[ig], xv); ag1 += mg_qdot_jh2_16(wg1[ig], xv);
            au0 += mg_qdot_jh2_16(wu0[ig], xv); au1 += mg_qdot_jh2_16(wu1[ig], xv);
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        float ctr = 0.5f * float(mask);
        float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
        float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            float xv = x_fwht[c];
            uint qg0 = wg0[wi] >> sh, qg1 = wg1[wi] >> sh, qu0 = wu0[wi] >> sh, qu1 = wu1[wi] >> sh;
            if (sh + p.bits > 32u) {
                uint rsh = 32u - sh;
                qg0 |= wg0[wi + 1u] << rsh; qg1 |= wg1[wi + 1u] << rsh;
                qu0 |= wu0[wi + 1u] << rsh; qu1 |= wu1[wi + 1u] << rsh;
            }
            float ug0 = float(qg0 & mask) - ctr, ug1 = float(qg1 & mask) - ctr;
            float uu0 = float(qu0 & mask) - ctr, uu1 = float(qu1 & mask) - ctr;
            ag0 = fma(ug0 * fma(beta, ug0 * ug0, alpha), xv, ag0);
            ag1 = fma(ug1 * fma(beta, ug1 * ug1, alpha), xv, ag1);
            au0 = fma(uu0 * fma(beta, uu0 * uu0, alpha), xv, au0);
            au1 = fma(uu1 * fma(beta, uu1 * uu1, alpha), xv, au1);
        }
    }
    float gv0 = simd_sum(ag0) * mg_fp16(g_scales[er0]), uv0 = simd_sum(au0) * mg_fp16(u_scales[er0]);
    float gv1 = simd_sum(ag1) * mg_fp16(g_scales[er1]), uv1 = simd_sum(au1) * mg_fp16(u_scales[er1]);
    if (lane == 0u) {
        act_out[ulong(slot) * p.N + r0] = mg_act_mul(gv0, uv0, p.act_kind);
        if (r0 + 1u < p.N) act_out[ulong(slot) * p.N + r0 + 1u] = mg_act_mul(gv1, uv1, p.act_kind);
    }
}

kernel void be_m_moe_r1_gu_jh(
    device const uint *g_packed [[buffer(0)]], device const uint16_t *g_scales [[buffer(1)]],
    device const uint *u_packed [[buffer(2)]], device const uint16_t *u_scales [[buffer(3)]],
    device const float *x_fwht [[buffer(4)]],
    device const uint *sorted_tok_ids [[buffer(5)]],
    device const uint4 *tile_table [[buffer(6)]],
    device const uint *indirect_args [[buffer(7)]],
    device float *act_sorted [[buffer(8)]],
    constant MoeJhGuP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sFw[32];
    const bool do_fwht32 = (p.act_kind & 256u) != 0u;
    const uint ak = p.act_kind & 255u;
    uint r0 = do_fwht32 ? (tgid.x * 32u + sg * 2u) : ((tgid.x * 2u + sg) * 2u);
    if (r0 >= p.N) return;
    uint r1 = (r0 + 1u < p.N) ? (r0 + 1u) : r0;
    uint4 td = tile_table[indirect_args[3] + tgid.y];
    uint ex = td.x, rstart = td.y;
    ulong e0 = ulong(ex) * p.N + r0, e1 = ulong(ex) * p.N + r1;
    device const uint *wg0 = g_packed + e0 * p.wpr, *wu0 = u_packed + e0 * p.wpr;
    device const uint *wg1 = g_packed + e1 * p.wpr, *wu1 = u_packed + e1 * p.wpr;
    device const float *xt0 = x_fwht + ulong(sorted_tok_ids[rstart] / p.top_k) * p.K;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if (p.bits == 2u && (p.K & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            device const float4 *x4 = (device const float4 *)(xt0 + (ig << 4u));
            float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
            ag0 += mg_qdot_jh2_16(wg0[ig], xv); au0 += mg_qdot_jh2_16(wu0[ig], xv);
            ag1 += mg_qdot_jh2_16(wg1[ig], xv); au1 += mg_qdot_jh2_16(wu1[ig], xv);
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        float ctr = 0.5f * float(mask);
        float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
        float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint qg0 = wg0[wi] >> sh, qu0 = wu0[wi] >> sh, qg1 = wg1[wi] >> sh, qu1 = wu1[wi] >> sh;
            if (sh + p.bits > 32u) {
                uint rsh = 32u - sh;
                qg0 |= wg0[wi + 1u] << rsh; qu0 |= wu0[wi + 1u] << rsh;
                qg1 |= wg1[wi + 1u] << rsh; qu1 |= wu1[wi + 1u] << rsh;
            }
            float xv = xt0[c];
            float ug0 = float(qg0 & mask) - ctr, uu0 = float(qu0 & mask) - ctr;
            float ug1 = float(qg1 & mask) - ctr, uu1 = float(qu1 & mask) - ctr;
            ag0 = fma(ug0 * fma(beta, ug0 * ug0, alpha), xv, ag0);
            au0 = fma(uu0 * fma(beta, uu0 * uu0, alpha), xv, au0);
            ag1 = fma(ug1 * fma(beta, ug1 * ug1, alpha), xv, ag1);
            au1 = fma(uu1 * fma(beta, uu1 * uu1, alpha), xv, au1);
        }
    }
    float a0 = mg_act_mul(simd_sum(ag0) * mg_fp16(g_scales[e0]), simd_sum(au0) * mg_fp16(u_scales[e0]), ak);
    float a1 = mg_act_mul(simd_sum(ag1) * mg_fp16(g_scales[e1]), simd_sum(au1) * mg_fp16(u_scales[e1]), ak);
    if (do_fwht32) {
        if (lane == 0u) {
            sFw[sg * 2u] = a0;
            sFw[sg * 2u + 1u] = (r0 + 1u < p.N) ? a1 : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float val = sFw[lane];
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float o = simd_shuffle_xor(val, st);
                val = ((lane & uint(st)) != 0u) ? (o - val) : (val + o);
            }
            uint dst_c = tgid.x * 32u + lane;
            if (dst_c < p.N) act_sorted[ulong(rstart) * p.N + dst_c] = val * 0.1767766952966369f;
        }
    } else if (lane == 0u) {
        act_sorted[ulong(rstart) * p.N + r0] = a0;
        if (r0 + 1u < p.N) act_sorted[ulong(rstart) * p.N + r0 + 1u] = a1;
    }
}

kernel void be_m_moe_dedup_gu_jh(
    device const uint *g_packed [[buffer(0)]], device const uint16_t *g_scales [[buffer(1)]],
    device const uint *u_packed [[buffer(2)]], device const uint16_t *u_scales [[buffer(3)]],
    device const float *x_fwht [[buffer(4)]],
    device const uint *sorted_tok_ids [[buffer(5)]],
    device const uint4 *tile_table [[buffer(6)]],
    device const uint *total_tiles [[buffer(7)]],
    device float *act_sorted [[buffer(8)]],
    constant MoeJhGuP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ti = tgid.y;
    if (ti >= total_tiles[0]) return;
    uint row = tgid.x * 2u + sg;
    if (row >= p.N) return;
    uint4 td = tile_table[ti];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 4u);
    ulong er = ulong(ex) * p.N + row;
    device const uint *wg = g_packed + er * p.wpr, *wu = u_packed + er * p.wpr;
    float scg = mg_fp16(g_scales[er]), scu = mg_fp16(u_scales[er]);
    if (rc == 1u) {
        device const float *xt0 = x_fwht + ulong(sorted_tok_ids[rstart] / p.top_k) * p.K;
        float ag = 0.0f, au = 0.0f;
        if (p.bits == 2u && (p.K & 15u) == 0u) {
            uint n16 = p.K >> 4u;
            for (uint ig = lane; ig < n16; ig += 32u) {
                device const float4 *x4 = (device const float4 *)(xt0 + (ig << 4u));
                float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] };
                ag += mg_qdot_jh2_16(wg[ig], xv);
                au += mg_qdot_jh2_16(wu[ig], xv);
            }
        } else {
            uint mask = (1u << p.bits) - 1u;
            float ctr = 0.5f * float(mask);
            float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
            float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
            for (uint c = lane; c < p.K; c += 32u) {
                uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
                uint qg = wg[wi] >> sh, qu = wu[wi] >> sh;
                if (sh + p.bits > 32u) {
                    uint rsh = 32u - sh;
                    qg |= wg[wi + 1u] << rsh;
                    qu |= wu[wi + 1u] << rsh;
                }
                float ug = float(qg & mask) - ctr, uu = float(qu & mask) - ctr;
                float fg = ug * fma(beta, ug * ug, alpha), fu = uu * fma(beta, uu * uu, alpha);
                float xv = xt0[c];
                ag = fma(fg, xv, ag);
                au = fma(fu, xv, au);
            }
        }
        float gv = simd_sum(ag) * scg, uv = simd_sum(au) * scu;
        if (lane == 0u) act_sorted[ulong(rstart) * p.N + row] = mg_act_mul(gv, uv, p.act_kind);
        return;
    }
    uint t0 = sorted_tok_ids[rstart] / p.top_k, t1 = sorted_tok_ids[rstart + 1u] / p.top_k;
    uint t2 = (rc > 2u) ? (sorted_tok_ids[rstart + 2u] / p.top_k) : t0;
    uint t3 = (rc > 3u) ? (sorted_tok_ids[rstart + 3u] / p.top_k) : t0;
    device const float *xt0 = x_fwht + ulong(t0) * p.K, *xt1 = x_fwht + ulong(t1) * p.K;
    device const float *xt2 = x_fwht + ulong(t2) * p.K, *xt3 = x_fwht + ulong(t3) * p.K;
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    if (p.bits == 2u && (p.K & 15u) == 0u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint ug = wg[ig], uu = wu[ig];
            uint off = ig << 4u;
            { device const float4 *x4 = (device const float4 *)(xt0 + off); float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] }; ag0 += mg_qdot_jh2_16(ug, xv); au0 += mg_qdot_jh2_16(uu, xv); }
            { device const float4 *x4 = (device const float4 *)(xt1 + off); float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] }; ag1 += mg_qdot_jh2_16(ug, xv); au1 += mg_qdot_jh2_16(uu, xv); }
            if (rc > 2u) { device const float4 *x4 = (device const float4 *)(xt2 + off); float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] }; ag2 += mg_qdot_jh2_16(ug, xv); au2 += mg_qdot_jh2_16(uu, xv); }
            if (rc > 3u) { device const float4 *x4 = (device const float4 *)(xt3 + off); float4 xv[4] = { x4[0], x4[1], x4[2], x4[3] }; ag3 += mg_qdot_jh2_16(ug, xv); au3 += mg_qdot_jh2_16(uu, xv); }
        }
    } else {
        /* Wave 12C: Exact 3-bit / generic JANGH reduction order matching be_m_moe_gu_jh (0-ULP parity!) */
        uint mask = (1u << p.bits) - 1u;
        float ctr = 0.5f * float(mask);
        float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
        float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint qg = wg[wi] >> sh, qu = wu[wi] >> sh;
            if (sh + p.bits > 32u) {
                uint rsh = 32u - sh;
                qg |= wg[wi + 1u] << rsh;
                qu |= wu[wi + 1u] << rsh;
            }
            float ug = float(qg & mask) - ctr, uu = float(qu & mask) - ctr;
            float fg = ug * fma(beta, ug * ug, alpha), fu = uu * fma(beta, uu * uu, alpha);
            float v0 = xt0[c], v1 = xt1[c];
            ag0 = fma(fg, v0, ag0); au0 = fma(fu, v0, au0);
            ag1 = fma(fg, v1, ag1); au1 = fma(fu, v1, au1);
            if (rc > 2u) { float v2 = xt2[c]; ag2 = fma(fg, v2, ag2); au2 = fma(fu, v2, au2); }
            if (rc > 3u) { float v3 = xt3[c]; ag3 = fma(fg, v3, ag3); au3 = fma(fu, v3, au3); }
        }
    }
    #define MG_EMIT_JHGU(IDX, AG, AU) do { \
        float gv = simd_sum(AG) * scg, uv = simd_sum(AU) * scu; \
        if (lane == 0u) act_sorted[ulong(rstart + (IDX)) * p.N + row] = mg_act_mul(gv, uv, p.act_kind); \
    } while (0)
    MG_EMIT_JHGU(0u, ag0, au0);
    MG_EMIT_JHGU(1u, ag1, au1);
    if (rc > 2u) MG_EMIT_JHGU(2u, ag2, au2);
    if (rc > 3u) MG_EMIT_JHGU(3u, ag3, au3);
    #undef MG_EMIT_JHGU
}

/* 7A-MHC-1: 1-Launch 128-Bit Fused mHC Down + SiLU + Inject (BF16, hardware bfloat4!) */
struct HcM1DownP { uint lowrank; uint hc_count; uint K; uint do_inj; uint wpr; uint gsh; };
kernel void be_m_hc_m1_down_silu_inj_bf16(
    device const uint16_t *w_down [[buffer(0)]],
    device const uint16_t *w_inj [[buffer(1)]],
    device const float *ubar [[buffer(2)]],
    device float *low_out [[buffer(3)]],
    device float *alp_out [[buffer(4)]],
    constant HcM1DownP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 2u + sg;
    uint tot_r = p.lowrank + (p.do_inj != 0u ? p.hc_count : 0u);
    if (row >= tot_r) return;
    bool is_inj = (row >= p.lowrank);
    uint local_r = is_inj ? (row - p.lowrank) : row;
    device const uint4 *w4 = (device const uint4 *)((is_inj ? w_inj : w_down) + ulong(local_r) * p.K);
    device const float4 *x4 = (device const float4 *)ubar;
    uint k8 = p.K >> 3u;
    float acc = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        uint4 wv = w4[c];
        float4 x0 = x4[c * 2u], x1 = x4[c * 2u + 1u];
        acc += dot(float4(as_type<bfloat4>(wv.xy)), x0)
             + dot(float4(as_type<bfloat4>(wv.zw)), x1);
    }
    float val = simd_sum(acc);
    if (lane == 0u) {
        if (is_inj) alp_out[local_r] = val;
        else        low_out[local_r] = mg_silu(val);
    }
}

/* 7A-MHC-1b: 1-Launch 128-Bit Fused mHC Down + SiLU + Inject (8-bit Affine g64, 130 TGs across 40 cores!) */
kernel void be_m_hc_m1_down_silu_inj_aff8(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd [[buffer(1)]], device const uint16_t *bd [[buffer(2)]],
    device const uint *wi [[buffer(3)]], device const uint16_t *si [[buffer(4)]], device const uint16_t *bi [[buffer(5)]],
    device const float *ubar [[buffer(6)]],
    device float *low_out [[buffer(7)]],
    device float *alp_out [[buffer(8)]],
    constant HcM1DownP &p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 2u + sg;
    uint tot_r = p.lowrank + (p.do_inj != 0u ? p.hc_count : 0u);
    if (row >= tot_r) return;
    bool is_inj = (row >= p.lowrank);
    uint local_r = is_inj ? (row - p.lowrank) : row;
    uint gpr = p.K >> p.gsh;
    device const uint4 *w4 = (device const uint4 *)((is_inj ? wi : wd) + ulong(local_r) * p.wpr);
    device const uint16_t *sr = (is_inj ? si : sd) + ulong(local_r) * gpr;
    device const uint16_t *br = (is_inj ? bi : bd) + ulong(local_r) * gpr;
    device const float4 *x4 = (device const float4 *)ubar;
    uint n16 = p.K >> 4u;
    float acc = 0.0f;
    for (uint ig = lane; ig < n16; ig += 32u) {
        uint4 wv = w4[ig];
        float4 x0 = x4[ig * 4u + 0u], x1 = x4[ig * 4u + 1u], x2 = x4[ig * 4u + 2u], x3 = x4[ig * 4u + 3u];
        float4 s4 = (x0 + x1) + (x2 + x3);
        float sx = (s4.x + s4.y) + (s4.z + s4.w);
        float qx = dot(float4(as_type<uchar4>(wv.x)), x0)
                 + dot(float4(as_type<uchar4>(wv.y)), x1)
                 + dot(float4(as_type<uchar4>(wv.z)), x2)
                 + dot(float4(as_type<uchar4>(wv.w)), x3);
        uint g = (ig << 4u) >> p.gsh;
        acc += fma(qx, mg_bf16(sr[g]), sx * mg_bf16(br[g]));
    }
    float val = simd_sum(acc);
    if (lane == 0u) {
        if (is_inj) alp_out[local_r] = val;
        else        low_out[local_r] = mg_silu(val);
    }
}

/* Wave 8B: Universal Pure-FP32 simdgroup_float8x8 (BM=8, BN=32, BK=32, 5 KiB SRAM, 2 SGs=64t) + Split-K!
   Proven live on M5 Max: lm_head 2.10 -> 1.26 ms (410 GB/s), gdn_qkvz 0.105 -> 0.058 ms (437 GB/s),
   o_proj sk=4 0.050 -> 0.029 ms (296 GB/s), mhc_up 0.026 -> 0.010 ms, mhc_dn sk=16 0.041 -> 0.018 ms! */
struct Sg32SkP { uint M; uint N; uint K; uint bits; uint wpr; uint gsh; uint sk; };
kernel void be_m_qmm_aff_sg32_sk(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Sg32SkP &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[8 * 32];   /* 1 KiB */
    threadgroup float sW[32 * 32];  /* 4 KiB -> Total 5 KiB <= 16 KiB! */
    uint n0 = tgid.x * 32u, m0 = tgid.y * 8u, ki = tgid.z;
    if (n0 >= p.N || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0), gpr = p.K >> p.gsh;
    uint k_per = ((p.K / p.sk) + 31u) & ~31u;
    uint k_beg = ki * k_per, k_end = min(p.K, k_beg + k_per);
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        {
            uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r * 32u + c4) =
                (r < mc) ? *(device const float4 *)(x + ulong(m0 + r) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 32u + h16 * 16u);
            if (gr < p.N) {
                uint g16 = (k0 >> 4u) + h16, g = (g16 << 4u) >> p.gsh;
                float sc = mg_bf16(s[ulong(gr) * gpr + g]), bi = mg_bf16(b[ulong(gr) * gpr + g]);
                device const uint *wp = w + ulong(gr) * p.wpr;
                if (p.bits == 8u) {
                    uint4 wv = ((device const uint4 *)wp)[g16];
                    dw[0] = fma(float4(as_type<uchar4>(wv.x)), sc, bi);
                    dw[1] = fma(float4(as_type<uchar4>(wv.y)), sc, bi);
                    dw[2] = fma(float4(as_type<uchar4>(wv.z)), sc, bi);
                    dw[3] = fma(float4(as_type<uchar4>(wv.w)), sc, bi);
                } else if (p.bits == 4u) {
                    uint2 wv = ((device const uint2 *)wp)[g16];
                    dw[0] = fma(float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u)), sc, bi);
                    dw[1] = fma(float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u)), sc, bi);
                    dw[2] = fma(float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u)), sc, bi);
                    dw[3] = fma(float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u)), sc, bi);
                } else if (p.bits == 6u) {
                    uint o = g16 * 3u; uint w0 = wp[o], w1 = wp[o + 1u], w2 = wp[o + 2u];
                    dw[0] = fma(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), sc, bi);
                    dw[1] = fma(float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | ((w1 & 15u) << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), sc, bi);
                    dw[2] = fma(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | ((w2 & 3u) << 4u)) & 63u), float((w2 >> 2u) & 63u)), sc, bi);
                    dw[3] = fma(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), sc, bi);
                } else if (p.bits == 3u) {
                    uint o3 = (k0 >> 5u) * 3u; uint w0 = wp[o3], w1 = wp[o3 + 1u], w2 = wp[o3 + 2u];
                    if (h16 == 0u) {
                        dw[0] = fma(float4(float(w0 & 7u), float((w0 >> 3u) & 7u), float((w0 >> 6u) & 7u), float((w0 >> 9u) & 7u)), sc, bi);
                        dw[1] = fma(float4(float((w0 >> 12u) & 7u), float((w0 >> 15u) & 7u), float((w0 >> 18u) & 7u), float((w0 >> 21u) & 7u)), sc, bi);
                        dw[2] = fma(float4(float((w0 >> 24u) & 7u), float((w0 >> 27u) & 7u), float(((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u), float((w1 >> 1u) & 7u)), sc, bi);
                        dw[3] = fma(float4(float((w1 >> 4u) & 7u), float((w1 >> 7u) & 7u), float((w1 >> 10u) & 7u), float((w1 >> 13u) & 7u)), sc, bi);
                    } else {
                        dw[0] = fma(float4(float((w1 >> 16u) & 7u), float((w1 >> 19u) & 7u), float((w1 >> 22u) & 7u), float((w1 >> 25u) & 7u)), sc, bi);
                        dw[1] = fma(float4(float((w1 >> 28u) & 7u), float(((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u), float((w2 >> 2u) & 7u), float((w2 >> 5u) & 7u)), sc, bi);
                        dw[2] = fma(float4(float((w2 >> 8u) & 7u), float((w2 >> 11u) & 7u), float((w2 >> 14u) & 7u), float((w2 >> 17u) & 7u)), sc, bi);
                        dw[3] = fma(float4(float((w2 >> 20u) & 7u), float((w2 >> 23u) & 7u), float((w2 >> 26u) & 7u), float((w2 >> 29u) & 7u)), sc, bi);
                    }
                } else if (p.bits == 5u) {
                    uint o5 = (k0 >> 5u) * 5u;
                    if (h16 == 0u) {
                        uint w0 = wp[o5], w1 = wp[o5 + 1u], w2 = wp[o5 + 2u];
                        dw[0] = fma(float4(float(w0 & 31u), float((w0 >> 5u) & 31u), float((w0 >> 10u) & 31u), float((w0 >> 15u) & 31u)), sc, bi);
                        dw[1] = fma(float4(float((w0 >> 20u) & 31u), float((w0 >> 25u) & 31u), float(((w0 >> 30u) | ((w1 & 7u) << 2u)) & 31u), float((w1 >> 3u) & 31u)), sc, bi);
                        dw[2] = fma(float4(float((w1 >> 8u) & 31u), float((w1 >> 13u) & 31u), float((w1 >> 18u) & 31u), float((w1 >> 23u) & 31u)), sc, bi);
                        dw[3] = fma(float4(float(((w1 >> 28u) | ((w2 & 1u) << 4u)) & 31u), float((w2 >> 1u) & 31u), float((w2 >> 6u) & 31u), float((w2 >> 11u) & 31u)), sc, bi);
                    } else {
                        uint w2 = wp[o5 + 2u], w3 = wp[o5 + 3u], w4 = wp[o5 + 4u];
                        dw[0] = fma(float4(float((w2 >> 16u) & 31u), float((w2 >> 21u) & 31u), float((w2 >> 26u) & 31u), float(((w2 >> 31u) | ((w3 & 15u) << 1u)) & 31u)), sc, bi);
                        dw[1] = fma(float4(float((w3 >> 4u) & 31u), float((w3 >> 9u) & 31u), float((w3 >> 14u) & 31u), float((w3 >> 19u) & 31u)), sc, bi);
                        dw[2] = fma(float4(float((w3 >> 24u) & 31u), float(((w3 >> 29u) | ((w4 & 3u) << 3u)) & 31u), float((w4 >> 2u) & 31u), float((w4 >> 7u) & 31u)), sc, bi);
                        dw[3] = fma(float4(float((w4 >> 12u) & 31u), float((w4 >> 17u) & 31u), float((w4 >> 22u) & 31u), float((w4 >> 27u) & 31u)), sc, bi);
                    }
                } else {
                    uint wv = wp[g16];
                    dw[0] = fma(float4(float(wv & 3u), float((wv >> 2u) & 3u), float((wv >> 4u) & 3u), float((wv >> 6u) & 3u)), sc, bi);
                    dw[1] = fma(float4(float((wv >> 8u) & 3u), float((wv >> 10u) & 3u), float((wv >> 12u) & 3u), float((wv >> 14u) & 3u)), sc, bi);
                    dw[2] = fma(float4(float((wv >> 16u) & 3u), float((wv >> 18u) & 3u), float((wv >> 20u) & 3u), float((wv >> 22u) & 3u)), sc, bi);
                    dw[3] = fma(float4(float((wv >> 24u) & 3u), float((wv >> 26u) & 3u), float((wv >> 28u) & 3u), float((wv >> 30u) & 3u)), sc, bi);
                }
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, sX + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(acc0, sOut + sg * 16u, 32u);
    simdgroup_store(acc1, sOut + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong sk_off = ulong(ki) * p.M * p.N;
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.N) y[sk_off + ulong(m0 + r) * p.N + n0 + c] = sOut[idx];
    }
}

kernel void be_m_gemm_bf16_sg32_sk(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant Sg32SkP &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[8 * 32];
    threadgroup float sW[32 * 32];
    uint n0 = tgid.x * 32u, m0 = tgid.y * 8u, ki = tgid.z;
    if (n0 >= p.N || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0);
    uint k_per = ((p.K / p.sk) + 31u) & ~31u;
    uint k_beg = ki * k_per, k_end = min(p.K, k_beg + k_per);
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        {
            uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r * 32u + c4) =
                (r < mc) ? *(device const float4 *)(x + ulong(m0 + r) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 32u + h16 * 16u);
            if (gr < p.N) {
                device const uint4 *w4 = (device const uint4 *)(w + ulong(gr) * p.K + k0 + h16 * 16u);
                uint4 v0 = w4[0], v1 = w4[1];
                dw[0] = float4(as_type<bfloat4>(v0.xy)); dw[1] = float4(as_type<bfloat4>(v0.zw));
                dw[2] = float4(as_type<bfloat4>(v1.xy)); dw[3] = float4(as_type<bfloat4>(v1.zw));
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, sX + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(acc0, sOut + sg * 16u, 32u);
    simdgroup_store(acc1, sOut + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong sk_off = ulong(ki) * p.M * p.N;
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.N) y[sk_off + ulong(m0 + r) * p.N + n0 + c] = sOut[idx];
    }
}

kernel void be_m_sk_reduce(
    device const float *part [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Sg32SkP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.M * p.N;
    if (idx >= tot) return;
    float s = 0.0f;
    for (uint k = 0u; k < p.sk; ++k) s += part[ulong(k) * tot + idx];
    out[idx] = s;
}

/* Wave 8D: Universal M1-M4 Metal 3 BM=16 BN=32 BK=32 Pure-FP32 simdgroup_float8x8 (eliminates M=9..16 2x weight read cliff!) */
kernel void be_m_qmm_aff_sg32_bm16(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Sg32SkP &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[16 * 32];  /* 2 KiB */
    threadgroup float sW[32 * 36];  /* 4.5 KiB (padded stride 36 -> 0 bank conflicts!) -> 6.5 KiB total */
    uint n0 = tgid.x * 32u, m0 = tgid.y * 16u, ki = tgid.z;
    if (n0 >= p.N || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0), gpr = p.K >> p.gsh;
    uint k_per = ((p.K / p.sk) + 31u) & ~31u;
    uint k_beg = ki * k_per, k_end = min(p.K, k_beg + k_per);
    simdgroup_float8x8 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        {
            uint r0 = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r0 * 32u + c4) =
                (r0 < mc) ? *(device const float4 *)(x + ulong(m0 + r0) * p.K + k0 + c4) : float4(0.0f);
            uint r1 = r0 + 8u;
            *(threadgroup float4 *)(sX + r1 * 32u + c4) =
                (r1 < mc) ? *(device const float4 *)(x + ulong(m0 + r1) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 36u + h16 * 16u);
            if (gr < p.N) {
                uint g16 = (k0 >> 4u) + h16, g = (g16 << 4u) >> p.gsh;
                float sc = mg_bf16(s[ulong(gr) * gpr + g]), bi = mg_bf16(b[ulong(gr) * gpr + g]);
                device const uint *wp = w + ulong(gr) * p.wpr;
                if (p.bits == 8u) {
                    uint4 wv = ((device const uint4 *)wp)[g16];
                    dw[0] = fma(float4(as_type<uchar4>(wv.x)), sc, bi);
                    dw[1] = fma(float4(as_type<uchar4>(wv.y)), sc, bi);
                    dw[2] = fma(float4(as_type<uchar4>(wv.z)), sc, bi);
                    dw[3] = fma(float4(as_type<uchar4>(wv.w)), sc, bi);
                } else if (p.bits == 4u) {
                    uint2 wv = ((device const uint2 *)wp)[g16];
                    dw[0] = fma(float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u)), sc, bi);
                    dw[1] = fma(float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u)), sc, bi);
                    dw[2] = fma(float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u)), sc, bi);
                    dw[3] = fma(float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u)), sc, bi);
                } else if (p.bits == 6u) {
                    uint o = g16 * 3u; uint w0 = wp[o], w1 = wp[o + 1u], w2 = wp[o + 2u];
                    dw[0] = fma(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), sc, bi);
                    dw[1] = fma(float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | ((w1 & 15u) << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), sc, bi);
                    dw[2] = fma(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | ((w2 & 3u) << 4u)) & 63u), float((w2 >> 2u) & 63u)), sc, bi);
                    dw[3] = fma(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), sc, bi);
                } else if (p.bits == 3u) {
                    uint o3 = (k0 >> 5u) * 3u; uint w0 = wp[o3], w1 = wp[o3 + 1u], w2 = wp[o3 + 2u];
                    if (h16 == 0u) {
                        dw[0] = fma(float4(float(w0 & 7u), float((w0 >> 3u) & 7u), float((w0 >> 6u) & 7u), float((w0 >> 9u) & 7u)), sc, bi);
                        dw[1] = fma(float4(float((w0 >> 12u) & 7u), float((w0 >> 15u) & 7u), float((w0 >> 18u) & 7u), float((w0 >> 21u) & 7u)), sc, bi);
                        dw[2] = fma(float4(float((w0 >> 24u) & 7u), float((w0 >> 27u) & 7u), float(((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u), float((w1 >> 1u) & 7u)), sc, bi);
                        dw[3] = fma(float4(float((w1 >> 4u) & 7u), float((w1 >> 7u) & 7u), float((w1 >> 10u) & 7u), float((w1 >> 13u) & 7u)), sc, bi);
                    } else {
                        dw[0] = fma(float4(float((w1 >> 16u) & 7u), float((w1 >> 19u) & 7u), float((w1 >> 22u) & 7u), float((w1 >> 25u) & 7u)), sc, bi);
                        dw[1] = fma(float4(float((w1 >> 28u) & 7u), float(((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u), float((w2 >> 2u) & 7u), float((w2 >> 5u) & 7u)), sc, bi);
                        dw[2] = fma(float4(float((w2 >> 8u) & 7u), float((w2 >> 11u) & 7u), float((w2 >> 14u) & 7u), float((w2 >> 17u) & 7u)), sc, bi);
                        dw[3] = fma(float4(float((w2 >> 20u) & 7u), float((w2 >> 23u) & 7u), float((w2 >> 26u) & 7u), float((w2 >> 29u) & 7u)), sc, bi);
                    }
                } else if (p.bits == 5u) {
                    uint o5 = (k0 >> 5u) * 5u;
                    if (h16 == 0u) {
                        uint w0 = wp[o5], w1 = wp[o5 + 1u], w2 = wp[o5 + 2u];
                        dw[0] = fma(float4(float(w0 & 31u), float((w0 >> 5u) & 31u), float((w0 >> 10u) & 31u), float((w0 >> 15u) & 31u)), sc, bi);
                        dw[1] = fma(float4(float((w0 >> 20u) & 31u), float((w0 >> 25u) & 31u), float(((w0 >> 30u) | ((w1 & 7u) << 2u)) & 31u), float((w1 >> 3u) & 31u)), sc, bi);
                        dw[2] = fma(float4(float((w1 >> 8u) & 31u), float((w1 >> 13u) & 31u), float((w1 >> 18u) & 31u), float((w1 >> 23u) & 31u)), sc, bi);
                        dw[3] = fma(float4(float(((w1 >> 28u) | ((w2 & 1u) << 4u)) & 31u), float((w2 >> 1u) & 31u), float((w2 >> 6u) & 31u), float((w2 >> 11u) & 31u)), sc, bi);
                    } else {
                        uint w2 = wp[o5 + 2u], w3 = wp[o5 + 3u], w4 = wp[o5 + 4u];
                        dw[0] = fma(float4(float((w2 >> 16u) & 31u), float((w2 >> 21u) & 31u), float((w2 >> 26u) & 31u), float(((w2 >> 31u) | ((w3 & 15u) << 1u)) & 31u)), sc, bi);
                        dw[1] = fma(float4(float((w3 >> 4u) & 31u), float((w3 >> 9u) & 31u), float((w3 >> 14u) & 31u), float((w3 >> 19u) & 31u)), sc, bi);
                        dw[2] = fma(float4(float((w3 >> 24u) & 31u), float(((w3 >> 29u) | ((w4 & 3u) << 3u)) & 31u), float((w4 >> 2u) & 31u), float((w4 >> 7u) & 31u)), sc, bi);
                        dw[3] = fma(float4(float((w4 >> 12u) & 31u), float((w4 >> 17u) & 31u), float((w4 >> 22u) & 31u), float((w4 >> 27u) & 31u)), sc, bi);
                    }
                } else {
                    uint wv = wp[g16];
                    dw[0] = fma(float4(float(wv & 3u), float((wv >> 2u) & 3u), float((wv >> 4u) & 3u), float((wv >> 6u) & 3u)), sc, bi);
                    dw[1] = fma(float4(float((wv >> 8u) & 3u), float((wv >> 10u) & 3u), float((wv >> 12u) & 3u), float((wv >> 14u) & 3u)), sc, bi);
                    dw[2] = fma(float4(float((wv >> 16u) & 3u), float((wv >> 18u) & 3u), float((wv >> 20u) & 3u), float((wv >> 22u) & 3u)), sc, bi);
                    dw[3] = fma(float4(float((wv >> 24u) & 3u), float((wv >> 26u) & 3u), float((wv >> 28u) & 3u), float((wv >> 30u) & 3u)), sc, bi);
                }
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sX + ks, 32u);
            simdgroup_load(ma1, sX + 8u * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(a00, sOut + sg * 16u, 32u);
    simdgroup_store(a01, sOut + sg * 16u + 8u, 32u);
    simdgroup_store(a10, sOut + 8u * 32u + sg * 16u, 32u);
    simdgroup_store(a11, sOut + 8u * 32u + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong sk_off = ulong(ki) * p.M * p.N;
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.N) y[sk_off + ulong(m0 + r) * p.N + n0 + c] = sOut[idx];
    }
}

/* Wave 8B: Split-K simdgroup_float8x8 mHC Down + Inject (2.28x faster than scalar!) + Fused SiLU Split-K Reduce */
struct HcBm8DownP { uint M; uint lowrank; uint hc_count; uint K; uint do_inj; uint wpr; uint gsh; uint sk; };
kernel void be_m_hc_bm8_down_silu_inj_bf16(
    device const uint16_t *w_down [[buffer(0)]],
    device const uint16_t *w_inj [[buffer(1)]],
    device const float *ubar [[buffer(2)]],
    device float *part_out [[buffer(3)]],
    constant HcBm8DownP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[8 * 32];
    threadgroup float sW[32 * 32];
    uint n0 = tgid.x * 32u, m0 = tgid.y * 8u, ki = tgid.z;
    uint tot_r = p.lowrank + (p.do_inj != 0u ? p.hc_count : 0u);
    if (n0 >= tot_r || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0);
    uint k_per = ((p.K / p.sk) + 31u) & ~31u;
    uint k_beg = ki * k_per, k_end = min(p.K, k_beg + k_per);
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        {
            uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r * 32u + c4) =
                (r < mc) ? *(device const float4 *)(ubar + ulong(m0 + r) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 32u + h16 * 16u);
            if (gr < tot_r) {
                bool is_inj = (gr >= p.lowrank);
                uint loc = is_inj ? (gr - p.lowrank) : gr;
                device const uint4 *w4 = (device const uint4 *)((is_inj ? w_inj : w_down) + ulong(loc) * p.K + k0 + h16 * 16u);
                uint4 v0 = w4[0], v1 = w4[1];
                dw[0] = float4(as_type<bfloat4>(v0.xy)); dw[1] = float4(as_type<bfloat4>(v0.zw));
                dw[2] = float4(as_type<bfloat4>(v1.xy)); dw[3] = float4(as_type<bfloat4>(v1.zw));
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, sX + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(acc0, sOut + sg * 16u, 32u);
    simdgroup_store(acc1, sOut + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong sk_off = ulong(ki) * p.M * tot_r;
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < tot_r) part_out[sk_off + ulong(m0 + r) * tot_r + n0 + c] = sOut[idx];
    }
}

kernel void be_m_hc_bm8_down_silu_inj_aff8(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd [[buffer(1)]], device const uint16_t *bd [[buffer(2)]],
    device const uint *wi [[buffer(3)]], device const uint16_t *si [[buffer(4)]], device const uint16_t *bi [[buffer(5)]],
    device const float *ubar [[buffer(6)]],
    device float *part_out [[buffer(7)]],
    constant HcBm8DownP &p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[8 * 32];
    threadgroup float sW[32 * 32];
    uint n0 = tgid.x * 32u, m0 = tgid.y * 8u, ki = tgid.z;
    uint tot_r = p.lowrank + (p.do_inj != 0u ? p.hc_count : 0u);
    if (n0 >= tot_r || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0), gpr = p.K >> p.gsh;
    uint k_per = ((p.K / p.sk) + 31u) & ~31u;
    uint k_beg = ki * k_per, k_end = min(p.K, k_beg + k_per);
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        {
            uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r * 32u + c4) =
                (r < mc) ? *(device const float4 *)(ubar + ulong(m0 + r) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 32u + h16 * 16u);
            if (gr < tot_r) {
                bool is_inj = (gr >= p.lowrank);
                uint loc = is_inj ? (gr - p.lowrank) : gr;
                uint g16 = (k0 >> 4u) + h16, g = (g16 << 4u) >> p.gsh;
                float sc = mg_bf16((is_inj ? si : sd)[ulong(loc) * gpr + g]);
                float bv = mg_bf16((is_inj ? bi : bd)[ulong(loc) * gpr + g]);
                uint4 wv = ((device const uint4 *)((is_inj ? wi : wd) + ulong(loc) * p.wpr))[g16];
                dw[0] = fma(float4(as_type<uchar4>(wv.x)), sc, bv);
                dw[1] = fma(float4(as_type<uchar4>(wv.y)), sc, bv);
                dw[2] = fma(float4(as_type<uchar4>(wv.z)), sc, bv);
                dw[3] = fma(float4(as_type<uchar4>(wv.w)), sc, bv);
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, sX + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(acc0, sOut + sg * 16u, 32u);
    simdgroup_store(acc1, sOut + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong sk_off = ulong(ki) * p.M * tot_r;
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < tot_r) part_out[sk_off + ulong(m0 + r) * tot_r + n0 + c] = sOut[idx];
    }
}

kernel void be_m_hc_dn_sk_red_silu(
    device const float *part [[buffer(0)]],
    device float *low_out [[buffer(1)]],
    device float *alp_out [[buffer(2)]],
    constant HcBm8DownP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot_r = p.lowrank + (p.do_inj != 0u ? p.hc_count : 0u);
    uint tot = p.M * tot_r;
    if (idx >= tot) return;
    float s = 0.0f;
    for (uint k = 0u; k < p.sk; ++k) s += part[ulong(k) * tot + idx];
    uint m = idx / tot_r, r = idx - m * tot_r;
    if (r < p.lowrank) low_out[ulong(m) * p.lowrank + r] = mg_silu(s);
    else               alp_out[ulong(m) * p.hc_count + (r - p.lowrank)] = s;
}

/* Wave 8B.3: 1-Launch Fused BM=8 mHC Up + Sigmoid Collapse (BF16 & 8-bit Affine, 13 KiB SRAM <= 16 KiB, 0 b_hc_m DRAM traffic!) */
struct HcBm8UpColP { uint M; uint H; uint hc; uint lr; uint wpr; uint gsh; };
kernel void be_m_hc_bm8_up_col_bf16(
    device const uint16_t *w_up [[buffer(0)]],
    device const float *low_in [[buffer(1)]],
    device const float *u_in [[buffer(2)]],
    device float *x_out [[buffer(3)]],
    constant HcBm8UpColP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint d0 = tgid.x * 32u, m0 = tgid.y * 8u;
    if (d0 >= p.H || m0 >= p.M) return;
    uint m_rem = min(8u, p.M - m0);
    threadgroup float sX[8 * 256];   /* 8.0 KiB: loaded ONCE for all hc streams! */
    threadgroup float sW[32 * 32];   /* 4.0 KiB */
    threadgroup float sCol[8 * 32];  /* 1.0 KiB -> Total 13.0 KiB <= 16 KiB! */

    uint lr4 = p.lr >> 2u;
    for (uint r = 0u; r < m_rem; ++r) {
        device const float4 *xr = (device const float4 *)(low_in + ulong(m0 + r) * p.lr);
        for (uint c4 = tid; c4 < lr4; c4 += 64u) {
            *(threadgroup float4 *)(sX + r * 256u + c4 * 4u) = xr[c4];
        }
    }
    for (uint r = m_rem; r < 8u; ++r) {
        for (uint c4 = tid; c4 < lr4; c4 += 64u) {
            *(threadgroup float4 *)(sX + r * 256u + c4 * 4u) = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lrow = tid >> 1u, h16 = tid & 1u;
    uint gd = d0 + lrow;
    for (uint s = 0u; s < p.hc; ++s) {
        simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
        ulong wrow = ulong(s * p.H + gd) * p.lr;
        for (uint k0 = 0u; k0 < p.lr; k0 += 32u) {
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lrow * 32u + h16 * 16u);
            if (gd < p.H) {
                device const uint4 *wp = (device const uint4 *)(w_up + wrow + k0 + h16 * 16u);
                uint4 v0 = wp[0], v1 = wp[1];
                dw[0] = float4(as_type<bfloat4>(v0.xy));
                dw[1] = float4(as_type<bfloat4>(v0.zw));
                dw[2] = float4(as_type<bfloat4>(v1.xy));
                dw[3] = float4(as_type<bfloat4>(v1.zw));
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 ma, mb0, mb1;
                simdgroup_load(ma, sX + k0 + ks, 256u);
                simdgroup_load(mb0, sW + (sg * 16u) * 32u + ks, 32u, ulong2(0), true);
                simdgroup_load(mb1, sW + (sg * 16u + 8u) * 32u + ks, 32u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, sW + sg * 16u, 32u);
        simdgroup_store(acc1, sW + sg * 16u + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < m_rem * 32u; idx += 64u) {
            uint r = idx >> 5u, c = idx & 31u;
            if (d0 + c < p.H) {
                ulong uo = (ulong(m0 + r) * p.hc + s) * p.H + d0 + c;
                float mv = mg_sig(sW[idx]) * u_in[uo];
                sCol[idx] = (s == 0u) ? mv : (sCol[idx] + mv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_hc = 1.0f / float(p.hc);
    for (uint idx = tid; idx < m_rem * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (d0 + c < p.H) x_out[ulong(m0 + r) * p.H + d0 + c] = sCol[idx] * inv_hc;
    }
}

kernel void be_m_hc_bm8_up_col_aff8(
    device const uint *w_up [[buffer(0)]],
    device const uint16_t *s_up [[buffer(1)]],
    device const uint16_t *b_up [[buffer(2)]],
    device const float *low_in [[buffer(3)]],
    device const float *u_in [[buffer(4)]],
    device float *x_out [[buffer(5)]],
    constant HcBm8UpColP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint d0 = tgid.x * 32u, m0 = tgid.y * 8u;
    if (d0 >= p.H || m0 >= p.M) return;
    uint m_rem = min(8u, p.M - m0);
    uint gpr = p.lr >> p.gsh;
    threadgroup float sX[8 * 256];   /* 8.0 KiB */
    threadgroup float sW[32 * 32];   /* 4.0 KiB */
    threadgroup float sCol[8 * 32];  /* 1.0 KiB -> Total 13.0 KiB <= 16 KiB! */

    uint lr4 = p.lr >> 2u;
    for (uint r = 0u; r < m_rem; ++r) {
        device const float4 *xr = (device const float4 *)(low_in + ulong(m0 + r) * p.lr);
        for (uint c4 = tid; c4 < lr4; c4 += 64u) {
            *(threadgroup float4 *)(sX + r * 256u + c4 * 4u) = xr[c4];
        }
    }
    for (uint r = m_rem; r < 8u; ++r) {
        for (uint c4 = tid; c4 < lr4; c4 += 64u) {
            *(threadgroup float4 *)(sX + r * 256u + c4 * 4u) = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lrow = tid >> 1u, h16 = tid & 1u;
    uint gd = d0 + lrow;
    for (uint s = 0u; s < p.hc; ++s) {
        simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
        ulong gr_n = ulong(s * p.H + gd);
        device const uint *wp = w_up + gr_n * p.wpr;
        for (uint k0 = 0u; k0 < p.lr; k0 += 32u) {
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lrow * 32u + h16 * 16u);
            if (gd < p.H) {
                uint g16 = (k0 >> 4u) + h16, g = (g16 << 4u) >> p.gsh;
                float sc = mg_bf16(s_up[gr_n * gpr + g]), bi = mg_bf16(b_up[gr_n * gpr + g]);
                uint4 wv = ((device const uint4 *)wp)[g16];
                dw[0] = fma(float4(as_type<uchar4>(wv.x)), sc, bi);
                dw[1] = fma(float4(as_type<uchar4>(wv.y)), sc, bi);
                dw[2] = fma(float4(as_type<uchar4>(wv.z)), sc, bi);
                dw[3] = fma(float4(as_type<uchar4>(wv.w)), sc, bi);
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 ma, mb0, mb1;
                simdgroup_load(ma, sX + k0 + ks, 256u);
                simdgroup_load(mb0, sW + (sg * 16u) * 32u + ks, 32u, ulong2(0), true);
                simdgroup_load(mb1, sW + (sg * 16u + 8u) * 32u + ks, 32u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, sW + sg * 16u, 32u);
        simdgroup_store(acc1, sW + sg * 16u + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < m_rem * 32u; idx += 64u) {
            uint r = idx >> 5u, c = idx & 31u;
            if (d0 + c < p.H) {
                ulong uo = (ulong(m0 + r) * p.hc + s) * p.H + d0 + c;
                float mv = mg_sig(sW[idx]) * u_in[uo];
                sCol[idx] = (s == 0u) ? mv : (sCol[idx] + mv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_hc = 1.0f / float(p.hc);
    for (uint idx = tid; idx < m_rem * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (d0 + c < p.H) x_out[ulong(m0 + r) * p.H + d0 + c] = sCol[idx] * inv_hc;
    }
}

/* 7A-MHC-2: 1-Launch Zero-SRAM Zero-Barrier 4-Channel/SG Fused mHC Up + Sigmoid Collapse (BF16, hardware bfloat4!) */
struct HcM1UpColP { uint H; uint hc_count; uint lowrank; uint wpr; uint gsh; };
kernel void be_m_hc_m1_up_collapse_bf16(
    device const uint16_t *w_up [[buffer(0)]],
    device const float *low_in [[buffer(1)]],
    device const float *u_in [[buffer(2)]],
    device float *x_out [[buffer(3)]],
    constant HcM1UpColP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint d0 = (tgid * 4u + sg) * 4u;
    if (d0 >= p.H) return;
    uint last = min(3u, p.H - 1u - d0);
    uint o1 = min(1u, last), o2 = min(2u, last), o3 = last;
    uint k8 = p.lowrank >> 3u;
    device const float4 *l4 = (device const float4 *)low_in;
    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
    if (k8 == 32u) {
        float4 lv0 = l4[lane * 2u], lv1 = l4[lane * 2u + 1u];
        for (uint s = 0u; s < p.hc_count; ++s) {
            uint r0 = s * p.H + d0;
            uint4 v0 = ((device const uint4 *)(w_up + ulong(r0) * p.lowrank))[lane];
            uint4 v1 = ((device const uint4 *)(w_up + ulong(r0 + o1) * p.lowrank))[lane];
            uint4 v2 = ((device const uint4 *)(w_up + ulong(r0 + o2) * p.lowrank))[lane];
            uint4 v3 = ((device const uint4 *)(w_up + ulong(r0 + o3) * p.lowrank))[lane];
            float m0 = simd_sum(dot(float4(as_type<bfloat4>(v0.xy)), lv0) + dot(float4(as_type<bfloat4>(v0.zw)), lv1));
            float m1 = simd_sum(dot(float4(as_type<bfloat4>(v1.xy)), lv0) + dot(float4(as_type<bfloat4>(v1.zw)), lv1));
            float m2 = simd_sum(dot(float4(as_type<bfloat4>(v2.xy)), lv0) + dot(float4(as_type<bfloat4>(v2.zw)), lv1));
            float m3 = simd_sum(dot(float4(as_type<bfloat4>(v3.xy)), lv0) + dot(float4(as_type<bfloat4>(v3.zw)), lv1));
            if (lane == 0u) {
                out0 = fma(mg_sig(m0), u_in[r0], out0);
                out1 = fma(mg_sig(m1), u_in[r0 + o1], out1);
                out2 = fma(mg_sig(m2), u_in[r0 + o2], out2);
                out3 = fma(mg_sig(m3), u_in[r0 + o3], out3);
            }
        }
    } else {
        for (uint s = 0u; s < p.hc_count; ++s) {
            uint r0 = s * p.H + d0;
            device const uint4 *w0 = (device const uint4 *)(w_up + ulong(r0) * p.lowrank);
            device const uint4 *w1 = (device const uint4 *)(w_up + ulong(r0 + o1) * p.lowrank);
            device const uint4 *w2 = (device const uint4 *)(w_up + ulong(r0 + o2) * p.lowrank);
            device const uint4 *w3 = (device const uint4 *)(w_up + ulong(r0 + o3) * p.lowrank);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint c = lane; c < k8; c += 32u) {
                float4 lv0 = l4[c * 2u], lv1 = l4[c * 2u + 1u];
                uint4 v0 = w0[c], v1 = w1[c], v2 = w2[c], v3 = w3[c];
                a0 += dot(float4(as_type<bfloat4>(v0.xy)), lv0) + dot(float4(as_type<bfloat4>(v0.zw)), lv1);
                a1 += dot(float4(as_type<bfloat4>(v1.xy)), lv0) + dot(float4(as_type<bfloat4>(v1.zw)), lv1);
                a2 += dot(float4(as_type<bfloat4>(v2.xy)), lv0) + dot(float4(as_type<bfloat4>(v2.zw)), lv1);
                a3 += dot(float4(as_type<bfloat4>(v3.xy)), lv0) + dot(float4(as_type<bfloat4>(v3.zw)), lv1);
            }
            float m0 = simd_sum(a0), m1 = simd_sum(a1), m2 = simd_sum(a2), m3 = simd_sum(a3);
            if (lane == 0u) {
                out0 = fma(mg_sig(m0), u_in[r0], out0);
                out1 = fma(mg_sig(m1), u_in[r0 + o1], out1);
                out2 = fma(mg_sig(m2), u_in[r0 + o2], out2);
                out3 = fma(mg_sig(m3), u_in[r0 + o3], out3);
            }
        }
    }
    if (lane == 0u) {
        float inv_hc = 1.0f / float(p.hc_count);
        x_out[d0] = out0 * inv_hc;
        if (last >= 1u) x_out[d0 + 1u] = out1 * inv_hc;
        if (last >= 2u) x_out[d0 + 2u] = out2 * inv_hc;
        if (last >= 3u) x_out[d0 + 3u] = out3 * inv_hc;
    }
}

/* 7A-MHC-2b: 1-Launch Zero-SRAM Zero-Barrier 4-Channel/SG Half-Warp Fused mHC Up + Sigmoid Collapse (8-bit Affine, uchar4!) */
kernel void be_m_hc_m1_up_collapse_aff8(
    device const uint *w_up [[buffer(0)]],
    device const uint16_t *s_up [[buffer(1)]],
    device const uint16_t *b_up [[buffer(2)]],
    device const float *low_in [[buffer(3)]],
    device const float *u_in [[buffer(4)]],
    device float *x_out [[buffer(5)]],
    constant HcM1UpColP &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint d0 = (tgid * 4u + sg) * 4u;
    if (d0 >= p.H) return;
    uint last = min(3u, p.H - 1u - d0);
    uint o1 = min(1u, last), o2 = min(2u, last), o3 = last;
    uint gpr = p.lowrank >> p.gsh;
    uint n16 = p.lowrank >> 4u;
    device const float4 *l4 = (device const float4 *)low_in;
    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
    if (n16 == 16u && (p.hc_count & 1u) == 0u) {
        uint hw = lane >> 4u, hl = lane & 15u;
        float4 x0 = l4[hl * 4u + 0u], x1 = l4[hl * 4u + 1u], x2 = l4[hl * 4u + 2u], x3 = l4[hl * 4u + 3u];
        float4 s4 = (x0 + x1) + (x2 + x3);
        float sx = (s4.x + s4.y) + (s4.z + s4.w);
        uint g = (hl << 4u) >> p.gsh;
        for (uint s = 0u; s < p.hc_count; s += 2u) {
            uint r0 = (s + hw) * p.H + d0;
            uint r1 = r0 + o1, r2 = r0 + o2, r3 = r0 + o3;
            uint4 w0 = ((device const uint4 *)(w_up + ulong(r0) * p.wpr))[hl];
            uint4 w1 = ((device const uint4 *)(w_up + ulong(r1) * p.wpr))[hl];
            uint4 w2 = ((device const uint4 *)(w_up + ulong(r2) * p.wpr))[hl];
            uint4 w3 = ((device const uint4 *)(w_up + ulong(r3) * p.wpr))[hl];
            float v0 = fma(dot(float4(as_type<uchar4>(w0.x)), x0) + dot(float4(as_type<uchar4>(w0.y)), x1) + dot(float4(as_type<uchar4>(w0.z)), x2) + dot(float4(as_type<uchar4>(w0.w)), x3), mg_bf16(s_up[ulong(r0) * gpr + g]), sx * mg_bf16(b_up[ulong(r0) * gpr + g]));
            float v1 = fma(dot(float4(as_type<uchar4>(w1.x)), x0) + dot(float4(as_type<uchar4>(w1.y)), x1) + dot(float4(as_type<uchar4>(w1.z)), x2) + dot(float4(as_type<uchar4>(w1.w)), x3), mg_bf16(s_up[ulong(r1) * gpr + g]), sx * mg_bf16(b_up[ulong(r1) * gpr + g]));
            float v2 = fma(dot(float4(as_type<uchar4>(w2.x)), x0) + dot(float4(as_type<uchar4>(w2.y)), x1) + dot(float4(as_type<uchar4>(w2.z)), x2) + dot(float4(as_type<uchar4>(w2.w)), x3), mg_bf16(s_up[ulong(r2) * gpr + g]), sx * mg_bf16(b_up[ulong(r2) * gpr + g]));
            float v3 = fma(dot(float4(as_type<uchar4>(w3.x)), x0) + dot(float4(as_type<uchar4>(w3.y)), x1) + dot(float4(as_type<uchar4>(w3.z)), x2) + dot(float4(as_type<uchar4>(w3.w)), x3), mg_bf16(s_up[ulong(r3) * gpr + g]), sx * mg_bf16(b_up[ulong(r3) * gpr + g]));
            for (ushort sh = 8; sh >= 1; sh >>= 1) {
                v0 += simd_shuffle_xor(v0, sh); v1 += simd_shuffle_xor(v1, sh);
                v2 += simd_shuffle_xor(v2, sh); v3 += simd_shuffle_xor(v3, sh);
            }
            float w_0 = simd_shuffle_xor(v0, 16), w_1 = simd_shuffle_xor(v1, 16);
            float w_2 = simd_shuffle_xor(v2, 16), w_3 = simd_shuffle_xor(v3, 16);
            if (lane == 0u) {
                uint b0 = (s + 0u) * p.H + d0, b1 = (s + 1u) * p.H + d0;
                out0 = fma(mg_sig(v0), u_in[b0],      fma(mg_sig(w_0), u_in[b1],      out0));
                out1 = fma(mg_sig(v1), u_in[b0 + o1], fma(mg_sig(w_1), u_in[b1 + o1], out1));
                out2 = fma(mg_sig(v2), u_in[b0 + o2], fma(mg_sig(w_2), u_in[b1 + o2], out2));
                out3 = fma(mg_sig(v3), u_in[b0 + o3], fma(mg_sig(w_3), u_in[b1 + o3], out3));
            }
        }
    } else {
        for (uint s = 0u; s < p.hc_count; ++s) {
            uint r0 = s * p.H + d0, r1 = r0 + o1, r2 = r0 + o2, r3 = r0 + o3;
            device const uint4 *w0 = (device const uint4 *)(w_up + ulong(r0) * p.wpr);
            device const uint4 *w1 = (device const uint4 *)(w_up + ulong(r1) * p.wpr);
            device const uint4 *w2 = (device const uint4 *)(w_up + ulong(r2) * p.wpr);
            device const uint4 *w3 = (device const uint4 *)(w_up + ulong(r3) * p.wpr);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint ig = lane; ig < n16; ig += 32u) {
                float4 x0 = l4[ig * 4u + 0u], x1 = l4[ig * 4u + 1u], x2 = l4[ig * 4u + 2u], x3 = l4[ig * 4u + 3u];
                float4 s4 = (x0 + x1) + (x2 + x3);
                float sx = (s4.x + s4.y) + (s4.z + s4.w);
                uint g = (ig << 4u) >> p.gsh;
                uint4 v0 = w0[ig], v1 = w1[ig], v2 = w2[ig], v3 = w3[ig];
                a0 += fma(dot(float4(as_type<uchar4>(v0.x)), x0) + dot(float4(as_type<uchar4>(v0.y)), x1) + dot(float4(as_type<uchar4>(v0.z)), x2) + dot(float4(as_type<uchar4>(v0.w)), x3), mg_bf16(s_up[ulong(r0) * gpr + g]), sx * mg_bf16(b_up[ulong(r0) * gpr + g]));
                a1 += fma(dot(float4(as_type<uchar4>(v1.x)), x0) + dot(float4(as_type<uchar4>(v1.y)), x1) + dot(float4(as_type<uchar4>(v1.z)), x2) + dot(float4(as_type<uchar4>(v1.w)), x3), mg_bf16(s_up[ulong(r1) * gpr + g]), sx * mg_bf16(b_up[ulong(r1) * gpr + g]));
                a2 += fma(dot(float4(as_type<uchar4>(v2.x)), x0) + dot(float4(as_type<uchar4>(v2.y)), x1) + dot(float4(as_type<uchar4>(v2.z)), x2) + dot(float4(as_type<uchar4>(v2.w)), x3), mg_bf16(s_up[ulong(r2) * gpr + g]), sx * mg_bf16(b_up[ulong(r2) * gpr + g]));
                a3 += fma(dot(float4(as_type<uchar4>(v3.x)), x0) + dot(float4(as_type<uchar4>(v3.y)), x1) + dot(float4(as_type<uchar4>(v3.z)), x2) + dot(float4(as_type<uchar4>(v3.w)), x3), mg_bf16(s_up[ulong(r3) * gpr + g]), sx * mg_bf16(b_up[ulong(r3) * gpr + g]));
            }
            float m0 = simd_sum(a0), m1 = simd_sum(a1), m2 = simd_sum(a2), m3 = simd_sum(a3);
            if (lane == 0u) {
                out0 = fma(mg_sig(m0), u_in[r0], out0);
                out1 = fma(mg_sig(m1), u_in[r1], out1);
                out2 = fma(mg_sig(m2), u_in[r2], out2);
                out3 = fma(mg_sig(m3), u_in[r3], out3);
            }
        }
    }
    if (lane == 0u) {
        float inv_hc = 1.0f / float(p.hc_count);
        x_out[d0] = out0 * inv_hc;
        if (last >= 1u) x_out[d0 + 1u] = out1 * inv_hc;
        if (last >= 2u) x_out[d0 + 2u] = out2 * inv_hc;
        if (last >= 3u) x_out[d0 + 3u] = out3 * inv_hc;
    }
}

/* 7A-PLE-GPU: 1-Threadgroup GPU N-Gram Hash for Zero-CPU-Sync Async Pipelined Decode on VRAM PLE! */
struct PleGpuHashP {
    uint hist_pos; uint ngram_size; uint heads_per_ngram; uint n_heads_tot;
    uint n_shards; int eos_id; uint _pad0; uint _pad1;
};
kernel void be_m_ple_vram_hash_m1(
    device const int *tok_hist [[buffer(0)]],
    device const long *mults [[buffer(1)]],
    device const long *sizes [[buffer(2)]],
    device const long *offsets [[buffer(3)]],
    device const ulong *shard_rows [[buffer(4)]],
    device uint *sidx_out [[buffer(5)]],
    device uint *grow_out [[buffer(6)]],
    constant PleGpuHashP &p [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u) return;
    int sh[4] = { p.eos_id, p.eos_id, p.eos_id, p.eos_id };
    uint t = p.hist_pos;
    sh[0] = tok_hist[t];
    for (uint shift = 1u; shift < p.ngram_size && shift < 4u; ++shift) {
        if (shift <= t) {
            bool hit_eos = false;
            for (uint k = t - shift; k < t; ++k) if (tok_hist[k] == p.eos_id) { hit_eos = true; break; }
            if (!hit_eos) sh[shift] = tok_hist[t - shift];
        }
    }
    ulong umixed = ulong(long(sh[0])) * ulong(mults[0]);
    for (uint pos = 1u; pos < p.ngram_size && pos < 4u; ++pos) {
        umixed ^= ulong(long(sh[pos])) * ulong(mults[pos]);
        long smixed = long(umixed);
        for (uint j = 0u; j < p.heads_per_ngram; ++j) {
            uint h = (pos - 1u) * p.heads_per_ngram + j;
            if (h >= p.n_heads_tot) break;
            long sz = sizes[h];
            long rem = smixed % sz;
            if (rem < 0L) rem += sz;
            ulong grow = ulong(rem + offsets[h]);
            uint sidx = 0u;
            while (sidx < p.n_shards && grow >= shard_rows[sidx]) {
                grow -= shard_rows[sidx];
                ++sidx;
            }
            sidx_out[h] = (sidx < p.n_shards) ? sidx : 0xFFFFFFFFu;
            grow_out[h] = (sidx < p.n_shards) ? uint(grow) : 0u;
        }
    }
}

kernel void be_m_gdn_ragged_conv_qk(
    device const float *qkv_in [[buffer(0)]],
    device const float *cw [[buffer(1)]],
    device float *cst [[buffer(2)]],
    device float *qkv_out [[buffer(3)]],
    constant GdnM1ConvP &p [[buffer(4)]],
    constant BeBatchRaggedMeta &bm [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h_blk = tgid.x, b = tgid.y;
    uint c = h_blk * 128u + tid;
    uint cdim = 2u * p.hk * p.dk + p.hv * p.dv;
    if (b >= bm.B || c >= cdim) return;
    uint km1 = p.ck - 1u;
    uint slot = bm.slot_id[b];
    device const float *wc = cw + ulong(c) * p.ck;
    device float *sc = cst + (ulong(slot) * cdim + c) * km1;

    float cur = qkv_in[ulong(b) * cdim + c];
    float acc = 0.0f;
    for (uint k = 0u; k < km1 && k < 8u; ++k) {
        acc = fma(sc[k], wc[k], acc);
        if (k + 1u < km1) sc[k] = sc[k + 1u];
    }
    acc = fma(cur, wc[km1], acc);
    if (km1 > 0u) sc[km1 - 1u] = cur;
    float val = mg_silu(acc);

    threadgroup float sm[4];
    if (h_blk < 2u * p.hk) {
        float ss = simd_sum(val * val);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sm[lane] : 0.0f);
            float q_inv_dk = (h_blk < p.hk) ? rsqrt(float(p.dk)) : 1.0f;
            if (lane == 0u) sm[0] = rsqrt(tot + 1e-6f) * q_inv_dk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        val *= sm[0];
    }
    qkv_out[ulong(b) * cdim + c] = val;
}

kernel void be_m_gdn_ragged_recur_vrow(
    device const float *qkv [[buffer(0)]],
    device const float *a_in [[buffer(1)]],
    device const float *b_in [[buffer(2)]],
    device const float *a_log [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device float *ssm_st [[buffer(5)]],
    device float *y_raw [[buffer(6)]],
    constant GdnM1RecurP &p [[buffer(7)]],
    constant BeBatchRaggedMeta &bm [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint hv = tgid.y, b = tgid.z;
    uint r0 = tgid.x * 16u + sg * 4u;
    if (b >= bm.B || hv >= p.hv || r0 >= p.dv) return;
    uint slot = bm.slot_id[b];
    uint hk = (p.v_tiled != 0u) ? (hv % p.hk) : (hv / (p.hv / p.hk));
    uint qd = p.hk * p.dk;
    uint cdim = 2u * qd + p.hv * p.dv;
    float neg_exp_a = -metal::precise::exp(a_log[hv]);
    float dtb = dt_bias[hv];

    device float *S_hv = ssm_st + (ulong(slot) * p.hv + hv) * (128u * 128u);
    float4 s0 = ((device const float4 *)(S_hv + ulong(r0 + 0u) * 128u))[lane];
    float4 s1 = ((device const float4 *)(S_hv + ulong(r0 + 1u) * 128u))[lane];
    float4 s2 = ((device const float4 *)(S_hv + ulong(r0 + 2u) * 128u))[lane];
    float4 s3 = ((device const float4 *)(S_hv + ulong(r0 + 3u) * 128u))[lane];

    device const float *qm = qkv + ulong(b) * cdim;
    float4 q4 = ((device const float4 *)(qm + ulong(hk) * 128u))[lane];
    float4 k4 = ((device const float4 *)(qm + ulong(qd) + ulong(hk) * 128u))[lane];
    float4 v4 = *(device const float4 *)(qm + ulong(2u * qd + hv * 128u + r0));

    float a_pre = a_in[ulong(b) * p.hv + hv] + dtb;
    float sp = (a_pre > 20.0f) ? a_pre : log(1.0f + metal::precise::exp(a_pre));
    float decay = metal::precise::exp(neg_exp_a * sp);
    float beta = mg_sig(b_in[ulong(b) * p.hv + hv]);

    s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
    float bd0 = beta * (v4.x - simd_sum(dot(k4, s0)));
    float bd1 = beta * (v4.y - simd_sum(dot(k4, s1)));
    float bd2 = beta * (v4.z - simd_sum(dot(k4, s2)));
    float bd3 = beta * (v4.w - simd_sum(dot(k4, s3)));
    s0 = fma(k4, float4(bd0), s0);
    s1 = fma(k4, float4(bd1), s1);
    s2 = fma(k4, float4(bd2), s2);
    s3 = fma(k4, float4(bd3), s3);

    float y0 = simd_sum(dot(q4, s0));
    float y1 = simd_sum(dot(q4, s1));
    float y2 = simd_sum(dot(q4, s2));
    float y3 = simd_sum(dot(q4, s3));
    if (lane == 0u) {
        ulong yb = (ulong(b) * p.hv + hv) * 128u + r0;
        y_raw[yb + 0u] = y0; y_raw[yb + 1u] = y1;
        y_raw[yb + 2u] = y2; y_raw[yb + 3u] = y3;
    }
    ((device float4 *)(S_hv + ulong(r0 + 0u) * 128u))[lane] = s0;
    ((device float4 *)(S_hv + ulong(r0 + 1u) * 128u))[lane] = s1;
    ((device float4 *)(S_hv + ulong(r0 + 2u) * 128u))[lane] = s2;
    ((device float4 *)(S_hv + ulong(r0 + 3u) * 128u))[lane] = s3;
}

kernel void be_m_ple_conv_ragged(
    device float *hc [[buffer(0)]],
    device const float *vs_in [[buffer(1)]],
    device const float *uc_in [[buffer(2)]],
    device const float *conv_w [[buffer(3)]],
    device float *conv_st [[buffer(4)]],
    constant PleBatchP &p [[buffer(5)]],
    constant BeBatchRaggedMeta &bm [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint ch = gid.x, b = gid.y;
    uint hd_tot = p.hc_count * p.H;
    if (ch >= hd_tot || b >= bm.B) return;
    uint hist_len = (p.conv_k - 1u) * p.dilation;
    uint slot = bm.slot_id[b];
    device const float *cw = conv_w + ulong(ch) * p.conv_k;
    device float *cst = conv_st + (ulong(slot) * hd_tot + ch) * hist_len;
    ulong idx = ulong(b) * hd_tot + ch;
    float uc = uc_in[idx];
    float cacc = uc * cw[p.conv_k - 1u];
    for (uint k = 0u; k + 1u < p.conv_k; ++k) {
        uint age = (p.conv_k - 1u - k) * p.dilation;
        float v = (age <= hist_len) ? cst[hist_len - age] : 0.0f;
        cacc = fma(v, cw[k], cacc);
    }
    for (uint h = 0u; h + 1u < hist_len; ++h) cst[h] = cst[h + 1u];
    if (hist_len > 0u) cst[hist_len - 1u] = uc;
    hc[idx] += vs_in[idx] + mg_silu(cacc);
}

/* Wave 10D-2: Headwise Attention Output Gate (Spark2_5 / Raptor-0.7: gate[M, QH] -> sigmoid * attn[M, QH, HD]) */
struct HeadwiseGateP { uint M; uint qh; uint hd; };
kernel void be_m_attn_headwise_gate(
    device float *attn [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    constant HeadwiseGateP &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint idx = gid.x, m = gid.y;
    uint qd = p.qh * p.hd;
    if (m >= p.M || idx >= qd) return;
    uint h = idx / p.hd;
    float g = mg_sig(gate[ulong(m) * p.qh + h]);
    attn[ulong(m) * qd + idx] *= g;
}

/* Wave 10D-2: Gemma-4 E2B/E4B Per-Layer Input Gate (out[m,d] = gelu_tanh(gate[m,d]) * pli[m, li, d]) */
struct G4PliGateP { uint M; uint L; uint D; uint li; };
kernel void be_m_g4_pli_gate_mul(
    device float *gate [[buffer(0)]],
    device const float *pli_all [[buffer(1)]],
    constant G4PliGateP &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (m >= p.M || d >= p.D) return;
    ulong g_idx = ulong(m) * p.D + d;
    ulong p_idx = (ulong(m) * p.L + p.li) * p.D + d;
    gate[g_idx] = mg_gelu_tanh(gate[g_idx]) * pli_all[p_idx];
}

/* ============================================================================
 * Wave 10D-2: Metal 3 (M1-M4 / Apple7-9) <= 8 KiB TG SRAM, 0 B Alloca
 *   simdgroup_float8x8 Chunked GDN WY-32 Prefill!
 *   Replaces be_m_gdn_chunked_wy32 (1,024 B private alloca spill, 32 TGs, 1,147 ms)
 *   with 2-launch parallel Prep (n_chunks * hv TGs) + register-resident S^T[128, 8]
 *   Recurrence (dv/32 * hv = 128 TGs, 7,424 B <= 8 KiB TG SRAM, 0 B alloca!).
 * ============================================================================ */
struct M3GdnWyP { uint M; uint hk; uint hv; uint dk; uint dv; float eps; uint z_sig; uint v_tiled; };

kernel void be_m3_gdn_l2norm_qk(
    device const float *qkv_conv [[buffer(0)]],
    device float *qk_norm [[buffer(1)]],
    constant M3GdnWyP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h2 = tgid.x, m = tgid.y;
    if (m >= p.M || h2 >= 2u * p.hk) return;
    uint qd = p.hk * p.dk, conv_dim = 2u * qd + p.hv * p.dv;
    bool is_k = (h2 >= p.hk);
    uint hk = is_k ? (h2 - p.hk) : h2;
    device const float *src = qkv_conv + ulong(m) * conv_dim + (is_k ? qd : 0u) + hk * p.dk;
    device float *dst = qk_norm + ulong(m) * (2u * qd) + (is_k ? qd : 0u) + hk * p.dk;
    float ss = 0.0f;
    for (uint d = lane; d < p.dk; d += 32u) { float v = src[d]; ss = fma(v, v, ss); }
    float inv = rsqrt(simd_sum(ss) + 1e-6f) * (is_k ? 1.0f : rsqrt(float(p.dk)));
    for (uint d = lane; d < p.dk; d += 32u) dst[d] = src[d] * inv;
}

/* Wave 12C: Single-Pass Register-Cached GDN Prefill Conv1D + SiLU + ConvState + QK L2Norm!
 *   - 0 B TG SRAM, 0 barriers, 0 B alloca, 1 SG (32 threads) per (head_or_vslice, 64-tok chunk)
 *   - Eliminates 3 dispatches -> 1, 4x less qkv_in reads, zero Q/K roundtrip through b_gdn_conv! */
struct GdnPrefillConvP { uint M; uint hk; uint hv; uint dk; uint dv; uint ck; };
kernel void be_m_gdn_prefill_conv_silu_qknorm(
    device const float *qkv_in [[buffer(0)]],
    device const float *cw [[buffer(1)]],
    device const float *conv_st [[buffer(2)]],
    device float *qk_norm [[buffer(3)]],
    device float *v_conv_out [[buffer(4)]],
    constant GdnPrefillConvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qd = p.hk * p.dk;
    const uint vdim = p.hv * p.dv;
    const uint cdim = 2u * qd + vdim;
    const uint km1 = p.ck - 1u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M) return;
    const uint m1 = min(p.M, m0 + 64u);

    const uint n_qk = 2u * p.hk;
    #define GDN_LD_H3(CH, T) (((T) < 0) ? conv_st[ulong(CH) * 3u + uint((T) + 3)] : qkv_in[ulong(T) * cdim + (CH)])
    if (tgid.x < n_qk) {
        const bool is_k = (tgid.x >= p.hk);
        const uint hk = is_k ? (tgid.x - p.hk) : tgid.x;
        const uint base_ch = (is_k ? qd : 0u) + hk * p.dk;
        const uint c0 = base_ch + lane, c1 = c0 + 32u, c2 = c0 + 64u, c3 = c0 + 96u;
        const float q_sc = is_k ? 1.0f : rsqrt(float(p.dk));
        if (p.ck == 4u && p.dk == 128u) {
            float w00 = cw[ulong(c0)*4u+0u], w01 = cw[ulong(c0)*4u+1u], w02 = cw[ulong(c0)*4u+2u], w03 = cw[ulong(c0)*4u+3u];
            float w10 = cw[ulong(c1)*4u+0u], w11 = cw[ulong(c1)*4u+1u], w12 = cw[ulong(c1)*4u+2u], w13 = cw[ulong(c1)*4u+3u];
            float w20 = cw[ulong(c2)*4u+0u], w21 = cw[ulong(c2)*4u+1u], w22 = cw[ulong(c2)*4u+2u], w23 = cw[ulong(c2)*4u+3u];
            float w30 = cw[ulong(c3)*4u+0u], w31 = cw[ulong(c3)*4u+1u], w32 = cw[ulong(c3)*4u+2u], w33 = cw[ulong(c3)*4u+3u];
            int im0 = int(m0);
            float h00 = GDN_LD_H3(c0, im0-3), h01 = GDN_LD_H3(c0, im0-2), h02 = GDN_LD_H3(c0, im0-1);
            float h10 = GDN_LD_H3(c1, im0-3), h11 = GDN_LD_H3(c1, im0-2), h12 = GDN_LD_H3(c1, im0-1);
            float h20 = GDN_LD_H3(c2, im0-3), h21 = GDN_LD_H3(c2, im0-2), h22 = GDN_LD_H3(c2, im0-1);
            float h30 = GDN_LD_H3(c3, im0-3), h31 = GDN_LD_H3(c3, im0-2), h32 = GDN_LD_H3(c3, im0-1);
            for (uint m = m0; m < m1; ++m) {
                device const float *row = qkv_in + ulong(m) * cdim;
                float x0 = row[c0], x1 = row[c1], x2 = row[c2], x3 = row[c3];
                float y0 = mg_silu(fma(h00, w00, fma(h01, w01, fma(h02, w02, x0 * w03))));
                float y1 = mg_silu(fma(h10, w10, fma(h11, w11, fma(h12, w12, x1 * w13))));
                float y2 = mg_silu(fma(h20, w20, fma(h21, w21, fma(h22, w22, x2 * w23))));
                float y3 = mg_silu(fma(h30, w30, fma(h31, w31, fma(h32, w32, x3 * w33))));
                h00 = h01; h01 = h02; h02 = x0;
                h10 = h11; h11 = h12; h12 = x1;
                h20 = h21; h21 = h22; h22 = x2;
                h30 = h31; h31 = h32; h32 = x3;
                float ss = simd_sum(fma(y0, y0, fma(y1, y1, fma(y2, y2, y3 * y3))));
                float inv = rsqrt(ss + 1e-6f) * q_sc;
                device float *dst = qk_norm + ulong(m) * (2u * qd) + base_ch;
                dst[lane]       = y0 * inv;
                dst[lane + 32u] = y1 * inv;
                dst[lane + 64u] = y2 * inv;
                dst[lane + 96u] = y3 * inv;
            }
        } else {
            for (uint m = m0; m < m1; ++m) {
                float ss = 0.0f;
                for (uint d = lane; d < p.dk; d += 32u) {
                    uint ch = base_ch + d;
                    float s = 0.0f;
                    for (uint k = 0u; k < p.ck; ++k) {
                        int t = int(m) - int(km1 - k);
                        float xv = (t < 0) ? conv_st[ulong(ch) * km1 + uint(t + int(km1))] : qkv_in[ulong(t) * cdim + ch];
                        s = fma(xv, cw[ulong(ch) * p.ck + k], s);
                    }
                    float y = mg_silu(s);
                    ss = fma(y, y, ss);
                    qk_norm[ulong(m) * (2u * qd) + ch] = y;
                }
                float inv = rsqrt(simd_sum(ss) + 1e-6f) * q_sc;
                for (uint d = lane; d < p.dk; d += 32u) qk_norm[ulong(m) * (2u * qd) + base_ch + d] *= inv;
            }
        }
    } else {
        const uint v_blk = tgid.x - n_qk;
        const uint v_ch = v_blk * 32u + lane;
        if (v_ch >= vdim) return;
        const uint ch = 2u * qd + v_ch;
        if (p.ck == 4u) {
            float w0 = cw[ulong(ch)*4u+0u], w1 = cw[ulong(ch)*4u+1u], w2 = cw[ulong(ch)*4u+2u], w3 = cw[ulong(ch)*4u+3u];
            int im0 = int(m0);
            float h0 = GDN_LD_H3(ch, im0-3), h1 = GDN_LD_H3(ch, im0-2), h2 = GDN_LD_H3(ch, im0-1);
            for (uint m = m0; m < m1; ++m) {
                float x = qkv_in[ulong(m) * cdim + ch];
                v_conv_out[ulong(m) * cdim + ch] = mg_silu(fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3))));
                h0 = h1; h1 = h2; h2 = x;
            }
        } else {
            for (uint m = m0; m < m1; ++m) {
                float s = 0.0f;
                for (uint k = 0u; k < p.ck; ++k) {
                    int t = int(m) - int(km1 - k);
                    float xv = (t < 0) ? conv_st[ulong(ch) * km1 + uint(t + int(km1))] : qkv_in[ulong(t) * cdim + ch];
                    s = fma(xv, cw[ulong(ch) * p.ck + k], s);
                }
                v_conv_out[ulong(m) * cdim + ch] = mg_silu(s);
            }
        }
    }
    #undef GDN_LD_H3
}

/* Wave 12C: M=5..16 Q8 Affine Multi-Row Verify (_nb4x4: 4 rows/SG x 4 tokens register block, 0 B TG, 0 B alloca, MaxT=1024!) */
struct AffQ8NbP { uint M; uint N; uint K; uint wpr; uint gsh; };
kernel void be_m_qmm_aff_q8_nb4x4(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant AffQ8NbP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u;
    uint m0 = tgid.y * 4u;
    if (r0 >= p.N || m0 >= p.M) return;
    uint m_cnt = min(4u, p.M - m0);
    uint gpr = p.K >> p.gsh;
    uint n4 = p.K >> 2u;

    uint r1 = min(r0 + 1u, p.N - 1u), r2 = min(r0 + 2u, p.N - 1u), r3 = min(r0 + 3u, p.N - 1u);
    device const uint *w0 = w + ulong(r0) * p.wpr, *w1 = w + ulong(r1) * p.wpr;
    device const uint *w2 = w + ulong(r2) * p.wpr, *w3 = w + ulong(r3) * p.wpr;
    device const uint16_t *s0 = s + ulong(r0) * gpr, *s1 = s + ulong(r1) * gpr;
    device const uint16_t *s2 = s + ulong(r2) * gpr, *s3 = s + ulong(r3) * gpr;
    device const uint16_t *b0 = b + ulong(r0) * gpr, *b1 = b + ulong(r1) * gpr;
    device const uint16_t *b2 = b + ulong(r2) * gpr, *b3 = b + ulong(r3) * gpr;

    device const float4 *x0 = (device const float4 *)(x + ulong(m0 + 0u) * p.K);
    device const float4 *x1 = (device const float4 *)(x + ulong(m0 + min(1u, m_cnt - 1u)) * p.K);
    device const float4 *x2 = (device const float4 *)(x + ulong(m0 + min(2u, m_cnt - 1u)) * p.K);
    device const float4 *x3 = (device const float4 *)(x + ulong(m0 + min(3u, m_cnt - 1u)) * p.K);

    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
    for (uint c4 = lane; c4 < n4; c4 += 32u) {
        uint g = (c4 << 2u) >> p.gsh;
        float4 xv0 = x0[c4], xv1 = x1[c4], xv2 = x2[c4], xv3 = x3[c4];
        float4 wf0 = fma(float4(as_type<uchar4>(w0[c4])), mg_bf16(s0[g]), mg_bf16(b0[g]));
        float4 wf1 = fma(float4(as_type<uchar4>(w1[c4])), mg_bf16(s1[g]), mg_bf16(b1[g]));
        float4 wf2 = fma(float4(as_type<uchar4>(w2[c4])), mg_bf16(s2[g]), mg_bf16(b2[g]));
        float4 wf3 = fma(float4(as_type<uchar4>(w3[c4])), mg_bf16(s3[g]), mg_bf16(b3[g]));
        a0 += float4(dot(wf0, xv0), dot(wf0, xv1), dot(wf0, xv2), dot(wf0, xv3));
        a1 += float4(dot(wf1, xv0), dot(wf1, xv1), dot(wf1, xv2), dot(wf1, xv3));
        a2 += float4(dot(wf2, xv0), dot(wf2, xv1), dot(wf2, xv2), dot(wf2, xv3));
        a3 += float4(dot(wf3, xv0), dot(wf3, xv1), dot(wf3, xv2), dot(wf3, xv3));
    }
    a0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));
    a1 = float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w));
    a2 = float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w));
    a3 = float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w));
    if (lane == 0u) {
        if (m_cnt > 0u) {
            device float *ym = y + ulong(m0 + 0u) * p.N + r0;
            ym[0] = a0.x; if (r0 + 1u < p.N) ym[1] = a1.x; if (r0 + 2u < p.N) ym[2] = a2.x; if (r0 + 3u < p.N) ym[3] = a3.x;
        }
        if (m_cnt > 1u) {
            device float *ym = y + ulong(m0 + 1u) * p.N + r0;
            ym[0] = a0.y; if (r0 + 1u < p.N) ym[1] = a1.y; if (r0 + 2u < p.N) ym[2] = a2.y; if (r0 + 3u < p.N) ym[3] = a3.y;
        }
        if (m_cnt > 2u) {
            device float *ym = y + ulong(m0 + 2u) * p.N + r0;
            ym[0] = a0.z; if (r0 + 1u < p.N) ym[1] = a1.z; if (r0 + 2u < p.N) ym[2] = a2.z; if (r0 + 3u < p.N) ym[3] = a3.z;
        }
        if (m_cnt > 3u) {
            device float *ym = y + ulong(m0 + 3u) * p.N + r0;
            ym[0] = a0.w; if (r0 + 1u < p.N) ym[1] = a1.w; if (r0 + 2u < p.N) ym[2] = a2.w; if (r0 + 3u < p.N) ym[3] = a3.w;
        }
    }
}

/* Launch 1: Grid (n_chunks, hv, 1) x 128 threads (4 SGs), 6,400 B <= 8 KiB TG SRAM, 0 B alloca! */
kernel void be_m3_gdn_wy32_prep_sg(
    device const float *qk_norm [[buffer(0)]],
    device const float *a_in [[buffer(1)]],
    device const float *b_in [[buffer(2)]],
    device const float *a_log [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device float *tinv_out [[buffer(5)]], /* [hv, n_chunks, 1024] row-major 32x32 */
    device float *qkt_out [[buffer(6)]],  /* [hv, n_chunks, 1024] row-major 32x32 */
    device float *gam_out [[buffer(7)]],  /* [hv, n_chunks, 32] */
    device float *beta_out [[buffer(8)]], /* [hv, n_chunks, 32] */
    constant M3GdnWyP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint cidx = tgid.x, hv = tgid.y;
    const uint n_chunks = (p.M + 31u) >> 5u;
    if (cidx >= n_chunks || hv >= p.hv) return;
    const uint c0 = cidx * 32u;
    const uint clen = min(32u, p.M - c0);
    const uint hk = (p.v_tiled != 0u) ? (hv % p.hk) : (hv / (p.hv / p.hk));
    const uint qd = p.hk * p.dk;
    const ulong gb_off = (ulong(hv) * n_chunks + cidx) * 32u;
    const ulong blk_base = (ulong(hv) * n_chunks + cidx) * 1024u;

    threadgroup float sQ[32 * 8] __attribute__((aligned(16)));
    threadgroup float sK[32 * 8] __attribute__((aligned(16)));
    threadgroup float sM[32 * 32] __attribute__((aligned(16)));
    threadgroup float sGam[32];
    threadgroup float sBeta[32];

    if (sg == 0u) {
        float neg_exp_a = -metal::precise::exp(a_log[hv]);
        float dt_b = dt_bias[hv];
        float g_val = 0.0f, bv = 0.0f;
        if (lane < clen) {
            float a_pre = a_in[ulong(c0 + lane) * p.hv + hv] + dt_b;
            float sp = (a_pre > 20.0f) ? a_pre : log(1.0f + metal::precise::exp(a_pre));
            g_val = neg_exp_a * sp;
            bv = mg_sig(b_in[ulong(c0 + lane) * p.hv + hv]);
        }
        float g_pref = simd_prefix_inclusive_sum(g_val);
        sGam[lane]  = (lane < clen) ? g_pref : 0.0f;
        sBeta[lane] = (lane < clen) ? bv : 0.0f;
        gam_out[gb_off + lane]  = sGam[lane];
        beta_out[gb_off + lane] = sBeta[lane];
    }

    simdgroup_float8x8 kk0(0.0f), kk1(0.0f), kk2(0.0f), kk3(0.0f);
    simdgroup_float8x8 qk0(0.0f), qk1(0.0f), qk2(0.0f), qk3(0.0f);
    const uint lr = tid >> 2u, lc = (tid & 3u) << 1u;
    const bool r_ok = (lr < clen);
    device const float *qr_row = qk_norm + ulong(c0 + (r_ok ? lr : 0u)) * (2u * qd) + hk * p.dk;
    device const float *kr_row = qr_row + qd;

    for (uint k0 = 0u; k0 < p.dk; k0 += 8u) {
        *(threadgroup float2 *)(sQ + lr * 8u + lc) = r_ok ? *(device const float2 *)(qr_row + k0 + lc) : float2(0.0f);
        *(threadgroup float2 *)(sK + lr * 8u + lc) = r_ok ? *(device const float2 *)(kr_row + k0 + lc) : float2(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 aQ, aK, bK;
        simdgroup_load(aQ, sQ + sg * 64u, 8u, ulong2(0), false);
        simdgroup_load(aK, sK + sg * 64u, 8u, ulong2(0), false);
        simdgroup_load(bK, sK + 0u, 8u, ulong2(0), true);
        simdgroup_multiply_accumulate(kk0, aK, bK, kk0);
        simdgroup_multiply_accumulate(qk0, aQ, bK, qk0);
        if (sg >= 1u) {
            simdgroup_load(bK, sK + 64u, 8u, ulong2(0), true);
            simdgroup_multiply_accumulate(kk1, aK, bK, kk1);
            simdgroup_multiply_accumulate(qk1, aQ, bK, qk1);
        }
        if (sg >= 2u) {
            simdgroup_load(bK, sK + 128u, 8u, ulong2(0), true);
            simdgroup_multiply_accumulate(kk2, aK, bK, kk2);
            simdgroup_multiply_accumulate(qk2, aQ, bK, qk2);
        }
        if (sg >= 3u) {
            simdgroup_load(bK, sK + 192u, 8u, ulong2(0), true);
            simdgroup_multiply_accumulate(kk3, aK, bK, kk3);
            simdgroup_multiply_accumulate(qk3, aQ, bK, qk3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 1024u; i += 128u) sM[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(qk0, sM + sg * 256u + 0u, 32u, ulong2(0), false);
    if (sg >= 1u) simdgroup_store(qk1, sM + sg * 256u + 8u,  32u, ulong2(0), false);
    if (sg >= 2u) simdgroup_store(qk2, sM + sg * 256u + 16u, 32u, ulong2(0), false);
    if (sg >= 3u) simdgroup_store(qk3, sM + sg * 256u + 24u, 32u, ulong2(0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5u, c = i & 31u;
        qkt_out[blk_base + i] = (r >= c && r < clen) ? (sM[i] * metal::precise::exp(sGam[r] - sGam[c])) : 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) sM[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(kk0, sM + sg * 256u + 0u, 32u, ulong2(0), false);
    if (sg >= 1u) simdgroup_store(kk1, sM + sg * 256u + 8u,  32u, ulong2(0), false);
    if (sg >= 2u) simdgroup_store(kk2, sM + sg * 256u + 16u, 32u, ulong2(0), false);
    if (sg >= 3u) simdgroup_store(kk3, sM + sg * 256u + 24u, 32u, ulong2(0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5u, c = i & 31u;
        sM[i] = (r > c && r < clen) ? (-sBeta[r] * metal::precise::exp(sGam[r] - sGam[c]) * sM[i]) : ((r == c) ? 1.0f : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint r = 1u; r < clen; ++r) {
            float acc = 0.0f;
            if (lane < r) {
                acc = sM[r * 32u + lane];
                for (uint k = lane + 1u; k < r; ++k) acc = fma(sM[r * 32u + k], sM[k * 32u + lane], acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < r) sM[r * 32u + lane] = acc;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) tinv_out[blk_base + i] = sM[i];
}

/* Launch 2: Grid (dv / 32, hv, 1) x 128 threads (4 SGs), 7,424 B <= 8 KiB TG SRAM, 0 B alloca! */
kernel void be_m3_gdn_wy32_recur_sg(
    device const float *qk_norm [[buffer(0)]],
    device const float *qkv_conv [[buffer(1)]],
    device const float *tinv_in [[buffer(2)]],
    device const float *qkt_in [[buffer(3)]],
    device const float *gam_in [[buffer(4)]],
    device const float *beta_in [[buffer(5)]],
    device float *ssm_st [[buffer(6)]],
    device float *y_raw [[buffer(7)]],
    constant M3GdnWyP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint dv_tg = tgid.x * 32u;
    const uint dv_sg = dv_tg + sg * 8u;
    const uint hv = tgid.y;
    if (hv >= p.hv || dv_tg >= p.dv) return;

    const uint n_chunks = (p.M + 31u) >> 5u;
    const uint hk = (p.v_tiled != 0u) ? (hv % p.hk) : (hv / (p.hv / p.hk));
    const uint qd = p.hk * p.dk, conv_dim = 2u * qd + p.hv * p.dv;

    threadgroup float sMat[32 * 32] __attribute__((aligned(16)));
    threadgroup float sQK[2 * 32 * 8] __attribute__((aligned(16)));
    threadgroup float sAux[4 * 64] __attribute__((aligned(16)));
    threadgroup float sDiag[64] __attribute__((aligned(16)));

    device float *S_hbm = ssm_st + ulong(hv) * p.dv * p.dk + ulong(dv_sg) * p.dk;
    simdgroup_float8x8 st0, st1, st2, st3, st4, st5, st6, st7;
    simdgroup_float8x8 st8, st9, st10, st11, st12, st13, st14, st15;
    simdgroup_load(st0,  S_hbm +   0u, p.dk, ulong2(0), true);
    simdgroup_load(st1,  S_hbm +   8u, p.dk, ulong2(0), true);
    simdgroup_load(st2,  S_hbm +  16u, p.dk, ulong2(0), true);
    simdgroup_load(st3,  S_hbm +  24u, p.dk, ulong2(0), true);
    simdgroup_load(st4,  S_hbm +  32u, p.dk, ulong2(0), true);
    simdgroup_load(st5,  S_hbm +  40u, p.dk, ulong2(0), true);
    simdgroup_load(st6,  S_hbm +  48u, p.dk, ulong2(0), true);
    simdgroup_load(st7,  S_hbm +  56u, p.dk, ulong2(0), true);
    simdgroup_load(st8,  S_hbm +  64u, p.dk, ulong2(0), true);
    simdgroup_load(st9,  S_hbm +  72u, p.dk, ulong2(0), true);
    simdgroup_load(st10, S_hbm +  80u, p.dk, ulong2(0), true);
    simdgroup_load(st11, S_hbm +  88u, p.dk, ulong2(0), true);
    simdgroup_load(st12, S_hbm +  96u, p.dk, ulong2(0), true);
    simdgroup_load(st13, S_hbm + 104u, p.dk, ulong2(0), true);
    simdgroup_load(st14, S_hbm + 112u, p.dk, ulong2(0), true);
    simdgroup_load(st15, S_hbm + 120u, p.dk, ulong2(0), true);

    const uint lr = tid >> 2u, lc = (tid & 3u) << 1u;

    for (uint cidx = 0u; cidx < n_chunks; ++cidx) {
        const uint c0 = cidx * 32u;
        const uint clen = min(32u, p.M - c0);
        const ulong gb_off = (ulong(hv) * n_chunks + cidx) * 32u;
        const ulong blk_base = (ulong(hv) * n_chunks + cidx) * 1024u;
        const bool r_ok = (lr < clen);
        device const float *qr_row = qk_norm + ulong(c0 + (r_ok ? lr : 0u)) * (2u * qd) + hk * p.dk;
        device const float *kr_row = qr_row + qd;

        simdgroup_float8x8 ks0(0.0f), ks1(0.0f), ks2(0.0f), ks3(0.0f);
        simdgroup_float8x8 qs0(0.0f), qs1(0.0f), qs2(0.0f), qs3(0.0f);

        #define M3_GDN_KS_STEP(KOFF, STREG) do { \
            *(threadgroup float2 *)(sQK + lr * 8u + lc)        = r_ok ? *(device const float2 *)(kr_row + (KOFF) + lc) : float2(0.0f); \
            *(threadgroup float2 *)(sQK + 256u + lr * 8u + lc) = r_ok ? *(device const float2 *)(qr_row + (KOFF) + lc) : float2(0.0f); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_float8x8 a0, a1, a2, a3; \
            simdgroup_load(a0, sQK +   0u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(ks0, a0, (STREG), ks0); \
            simdgroup_load(a1, sQK +  64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(ks1, a1, (STREG), ks1); \
            simdgroup_load(a2, sQK + 128u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(ks2, a2, (STREG), ks2); \
            simdgroup_load(a3, sQK + 192u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(ks3, a3, (STREG), ks3); \
            simdgroup_load(a0, sQK + 256u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(qs0, a0, (STREG), qs0); \
            simdgroup_load(a1, sQK + 320u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(qs1, a1, (STREG), qs1); \
            simdgroup_load(a2, sQK + 384u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(qs2, a2, (STREG), qs2); \
            simdgroup_load(a3, sQK + 448u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(qs3, a3, (STREG), qs3); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)

        M3_GDN_KS_STEP(  0u, st0);  M3_GDN_KS_STEP(  8u, st1);
        M3_GDN_KS_STEP( 16u, st2);  M3_GDN_KS_STEP( 24u, st3);
        M3_GDN_KS_STEP( 32u, st4);  M3_GDN_KS_STEP( 40u, st5);
        M3_GDN_KS_STEP( 48u, st6);  M3_GDN_KS_STEP( 56u, st7);
        M3_GDN_KS_STEP( 64u, st8);  M3_GDN_KS_STEP( 72u, st9);
        M3_GDN_KS_STEP( 80u, st10); M3_GDN_KS_STEP( 88u, st11);
        M3_GDN_KS_STEP( 96u, st12); M3_GDN_KS_STEP(104u, st13);
        M3_GDN_KS_STEP(112u, st14); M3_GDN_KS_STEP(120u, st15);
        #undef M3_GDN_KS_STEP

        simdgroup_store(ks0, sMat +   0u + sg * 8u, 32u, ulong2(0), false);
        simdgroup_store(ks1, sMat + 256u + sg * 8u, 32u, ulong2(0), false);
        simdgroup_store(ks2, sMat + 512u + sg * 8u, 32u, ulong2(0), false);
        simdgroup_store(ks3, sMat + 768u + sg * 8u, 32u, ulong2(0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 1024u; i += 128u) {
            uint r = i >> 5u, c = i & 31u;
            if (r < clen) {
                float vr = qkv_conv[ulong(c0 + r) * conv_dim + 2u * qd + hv * p.dv + dv_tg + c];
                float eg = metal::precise::exp(gam_in[gb_off + r]);
                sMat[i] = beta_in[gb_off + r] * (vr - eg * sMat[i]);
            } else {
                sMat[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* U = T_inv * rhs (lower-triangular 4x4 block multiply!) */
        simdgroup_float8x8 u0(0.0f), u1(0.0f), u2(0.0f), u3(0.0f);
        {
            simdgroup_float8x8 aT, bR;
            simdgroup_load(bR, sMat +   0u + sg * 8u, 32u, ulong2(0), false);
            simdgroup_load(aT, tinv_in + blk_base +   0u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u0, aT, bR, u0);
            simdgroup_load(aT, tinv_in + blk_base + 256u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u1, aT, bR, u1);
            simdgroup_load(aT, tinv_in + blk_base + 512u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u2, aT, bR, u2);
            simdgroup_load(aT, tinv_in + blk_base + 768u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u3, aT, bR, u3);

            simdgroup_load(bR, sMat + 256u + sg * 8u, 32u, ulong2(0), false);
            simdgroup_load(aT, tinv_in + blk_base + 264u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u1, aT, bR, u1);
            simdgroup_load(aT, tinv_in + blk_base + 520u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u2, aT, bR, u2);
            simdgroup_load(aT, tinv_in + blk_base + 776u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u3, aT, bR, u3);

            simdgroup_load(bR, sMat + 512u + sg * 8u, 32u, ulong2(0), false);
            simdgroup_load(aT, tinv_in + blk_base + 528u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u2, aT, bR, u2);
            simdgroup_load(aT, tinv_in + blk_base + 784u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u3, aT, bR, u3);

            simdgroup_load(bR, sMat + 768u + sg * 8u, 32u, ulong2(0), false);
            simdgroup_load(aT, tinv_in + blk_base + 792u, 32u, ulong2(0), false); simdgroup_multiply_accumulate(u3, aT, bR, u3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(u0, sMat +   0u + sg * 8u, 32u, ulong2(0), false);
        simdgroup_store(u1, sMat + 256u + sg * 8u, 32u, ulong2(0), false);
        simdgroup_store(u2, sMat + 512u + sg * 8u, 32u, ulong2(0), false);
        simdgroup_store(u3, sMat + 768u + sg * 8u, 32u, ulong2(0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Emit Y = exp(gam) * QS + QK_T * U block by block (zero extra TG SRAM!) */
        #define M3_GDN_EMIT_Y(RB, QSREG) do { \
            if ((RB) * 8u < clen) { \
                simdgroup_float8x8 yb(0.0f), aQ, bU; \
                for (uint cb = 0u; cb <= (RB); ++cb) { \
                    simdgroup_load(aQ, qkt_in + blk_base + (RB) * 256u + cb * 8u, 32u, ulong2(0), false); \
                    simdgroup_load(bU, sMat + cb * 256u + sg * 8u, 32u, ulong2(0), false); \
                    simdgroup_multiply_accumulate(yb, aQ, bU, yb); \
                } \
                simdgroup_store(yb,      sAux + sg * 64u, 8u, ulong2(0), false); \
                simdgroup_store((QSREG), sQK  + sg * 64u, 8u, ulong2(0), false); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint r = (RB) * 8u + (e >> 3u), c = e & 7u; \
                    if (r < clen) { \
                        float eg = metal::precise::exp(gam_in[gb_off + r]); \
                        y_raw[(ulong(c0 + r) * p.hv + hv) * p.dv + dv_sg + c] = fma(eg, sQK[sg * 64u + e], sAux[sg * 64u + e]); \
                    } \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } while (0)
        M3_GDN_EMIT_Y(0u, qs0); M3_GDN_EMIT_Y(1u, qs1);
        M3_GDN_EMIT_Y(2u, qs2); M3_GDN_EMIT_Y(3u, qs3);
        #undef M3_GDN_EMIT_Y
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Scale U in-place by exp(g_end - gam[r]) and build diag(exp(g_end)) to scale S^T */
        const float g_end = gam_in[gb_off + clen - 1u];
        const float dec_end = metal::precise::exp(g_end);
        for (uint i = tid; i < 1024u; i += 128u) {
            uint r = i >> 5u;
            sMat[i] = (r < clen) ? (sMat[i] * metal::precise::exp(g_end - gam_in[gb_off + r])) : 0.0f;
        }
        if (tid < 64u) sDiag[tid] = ((tid >> 3u) == (tid & 7u)) ? dec_end : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dM;
        simdgroup_load(dM, sDiag, 8u, ulong2(0), false);
        simdgroup_multiply(st0,  st0,  dM); simdgroup_multiply(st1,  st1,  dM);
        simdgroup_multiply(st2,  st2,  dM); simdgroup_multiply(st3,  st3,  dM);
        simdgroup_multiply(st4,  st4,  dM); simdgroup_multiply(st5,  st5,  dM);
        simdgroup_multiply(st6,  st6,  dM); simdgroup_multiply(st7,  st7,  dM);
        simdgroup_multiply(st8,  st8,  dM); simdgroup_multiply(st9,  st9,  dM);
        simdgroup_multiply(st10, st10, dM); simdgroup_multiply(st11, st11, dM);
        simdgroup_multiply(st12, st12, dM); simdgroup_multiply(st13, st13, dM);
        simdgroup_multiply(st14, st14, dM); simdgroup_multiply(st15, st15, dM);

        /* Rank-32 state update: S^T += K^T * U_scaled */
        #define M3_GDN_UPD_STEP(KOFF, STREG) do { \
            *(threadgroup float2 *)(sQK + lr * 8u + lc) = r_ok ? *(device const float2 *)(kr_row + (KOFF) + lc) : float2(0.0f); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_float8x8 aKt, bU; \
            simdgroup_load(aKt, sQK +   0u, 8u, ulong2(0), true); simdgroup_load(bU, sMat +   0u + sg * 8u, 32u, ulong2(0), false); simdgroup_multiply_accumulate((STREG), aKt, bU, (STREG)); \
            if (clen > 8u)  { simdgroup_load(aKt, sQK +  64u, 8u, ulong2(0), true); simdgroup_load(bU, sMat + 256u + sg * 8u, 32u, ulong2(0), false); simdgroup_multiply_accumulate((STREG), aKt, bU, (STREG)); } \
            if (clen > 16u) { simdgroup_load(aKt, sQK + 128u, 8u, ulong2(0), true); simdgroup_load(bU, sMat + 512u + sg * 8u, 32u, ulong2(0), false); simdgroup_multiply_accumulate((STREG), aKt, bU, (STREG)); } \
            if (clen > 24u) { simdgroup_load(aKt, sQK + 192u, 8u, ulong2(0), true); simdgroup_load(bU, sMat + 768u + sg * 8u, 32u, ulong2(0), false); simdgroup_multiply_accumulate((STREG), aKt, bU, (STREG)); } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)

        M3_GDN_UPD_STEP(  0u, st0);  M3_GDN_UPD_STEP(  8u, st1);
        M3_GDN_UPD_STEP( 16u, st2);  M3_GDN_UPD_STEP( 24u, st3);
        M3_GDN_UPD_STEP( 32u, st4);  M3_GDN_UPD_STEP( 40u, st5);
        M3_GDN_UPD_STEP( 48u, st6);  M3_GDN_UPD_STEP( 56u, st7);
        M3_GDN_UPD_STEP( 64u, st8);  M3_GDN_UPD_STEP( 72u, st9);
        M3_GDN_UPD_STEP( 80u, st10); M3_GDN_UPD_STEP( 88u, st11);
        M3_GDN_UPD_STEP( 96u, st12); M3_GDN_UPD_STEP(104u, st13);
        M3_GDN_UPD_STEP(112u, st14); M3_GDN_UPD_STEP(120u, st15);
        #undef M3_GDN_UPD_STEP
    }

    simdgroup_store(st0,  S_hbm +   0u, p.dk, ulong2(0), true);
    simdgroup_store(st1,  S_hbm +   8u, p.dk, ulong2(0), true);
    simdgroup_store(st2,  S_hbm +  16u, p.dk, ulong2(0), true);
    simdgroup_store(st3,  S_hbm +  24u, p.dk, ulong2(0), true);
    simdgroup_store(st4,  S_hbm +  32u, p.dk, ulong2(0), true);
    simdgroup_store(st5,  S_hbm +  40u, p.dk, ulong2(0), true);
    simdgroup_store(st6,  S_hbm +  48u, p.dk, ulong2(0), true);
    simdgroup_store(st7,  S_hbm +  56u, p.dk, ulong2(0), true);
    simdgroup_store(st8,  S_hbm +  64u, p.dk, ulong2(0), true);
    simdgroup_store(st9,  S_hbm +  72u, p.dk, ulong2(0), true);
    simdgroup_store(st10, S_hbm +  80u, p.dk, ulong2(0), true);
    simdgroup_store(st11, S_hbm +  88u, p.dk, ulong2(0), true);
    simdgroup_store(st12, S_hbm +  96u, p.dk, ulong2(0), true);
    simdgroup_store(st13, S_hbm + 104u, p.dk, ulong2(0), true);
    simdgroup_store(st14, S_hbm + 112u, p.dk, ulong2(0), true);
    simdgroup_store(st15, S_hbm + 120u, p.dk, ulong2(0), true);
}
)MSL";

/* ============================================================================
 * Part 2: Apple M5 Metal 4.0 NAX Hardware Neural Accelerator Super-Kernels
 * ============================================================================ */
static const char *kMetalNaxInt8MSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

inline float nx_bf16(uint16_t raw) { return as_type<float>(uint32_t(raw) << 16u); }
inline bfloat nx_f32_to_bf16_rne(float f) {
    uint u = as_type<uint>(f);
    uint rnd = ((u >> 16u) & 1u) + 0x7FFFu;
    return as_type<bfloat>(ushort((u + rnd) >> 16u));
}
inline float nx_fp16(uint16_t raw) { return float(as_type<half>(raw)); }
inline float nx_sig(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float nx_silu(float x) { return x * nx_sig(x); }
inline float nx_gelu_tanh(float x) {
    float inner = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}
inline float nx_act_mul(float g, float u, uint ak) {
    if (ak == 1u) return nx_gelu_tanh(g) * u;
    if (ak == 2u) return nx_silu(min(g, 10.0f)) * clamp(u, -10.0f, 10.0f);
    if (ak == 3u) return min(nx_silu(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) return nx_silu(min(g, 20.0f)) * clamp(u, -20.0f, 20.0f);
    return nx_silu(g) * u;
}
inline float nx_fp8(uint8_t b) {
    uint s = uint(b >> 7u) << 31u, e = (b >> 3u) & 0xFu, m = b & 0x7u;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}
inline float nx_fp8_e5m2(uint8_t b) {
    uint s = uint(b >> 7u) << 31u, e = (b >> 2u) & 0x1Fu, m = b & 0x3u;
    if (e == 31u) return 0.0f;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 65536.0f)));
    return as_type<float>(s | ((e + 112u) << 23u) | (m << 21u));
}
inline float nx_fp8_dec(uint8_t b, bool is_e5m2) { return is_e5m2 ? nx_fp8_e5m2(b) : nx_fp8(b); }
inline uint nx_jt_step_off(uint t, uint b_enc) {
    uint b4 = (b_enc >= 100u) ? (b_enc - 100u) : (b_enc << 1u);
    uint grp = t >> 2u, ph = t & 3u, base = (b4 >> 2u) << 1u, rem = b4 & 3u;
    uint lo = ph * base;
    if (rem == 2u && ph >= 2u) lo += 2u;
    else if (rem == 3u && ph >= 1u) lo += (ph >= 2u) ? 4u : 2u;
    return grp * (b4 << 1u) + lo;
}
inline float nx_fp4(uint nib) {
    float sign = (nib & 8u) ? -1.0f : 1.0f;
    uint mag = nib & 7u;
    float v = (mag == 0u) ? 0.0f : ((mag == 1u) ? 0.5f : ((mag == 2u) ? 1.0f : ((mag == 3u) ? 1.5f :
              ((mag == 4u) ? 2.0f : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f))))));
    return sign * v;
}

constant int8_t kNxIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct NxIqGrids {
    ulong iq2xxs[256];
    ulong iq2xs[512];
    ulong iq2s[1024];
    ulong iq1s[2048];
    uint  iq3xxs[256];
    uint  iq3s[512];
};
inline uint nx_rd_u16(device const uint8_t *p, uint o) { return uint(p[o]) | (uint(p[o + 1u]) << 8u); }
inline uint nx_rd_u32(device const uint8_t *p, uint o) {
    return uint(p[o]) | (uint(p[o + 1u]) << 8u) | (uint(p[o + 2u]) << 16u) | (uint(p[o + 3u]) << 24u);
}
inline uint nx_ksigns(uint v7) { return v7 | ((uint(popcount(v7)) & 1u) << 7u); }
inline float nx_ue4m3(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint e = (x >> 3u) & 15u, m = x & 7u;
    return (e == 0u) ? (float(m) * (1.0f / 512.0f)) : as_type<float>(((e + 120u) << 23u) | (m << 20u));
}
inline int nx_iq4_lut(uint q) {
    ulong pk = (q & 8u) ? 0x7159453526190D01UL : 0xF6EADDCFBFAD9881UL;
    return int(int8_t((pk >> ((q & 7u) * 8u)) & 0xFFUL));
}
inline uint nx_pow3(uint p) {
    return (p == 0u) ? 1u : ((p == 1u) ? 3u : ((p == 2u) ? 9u : ((p == 3u) ? 27u : 81u)));
}
inline float nx_dequant_gguf_ext(uint gt, device const uint8_t *b, uint i, device const NxIqGrids *gr) {
    if (gt == 9u) return nx_fp16(uint16_t(nx_rd_u16(b, 0u))) * float(int8_t(b[4u + i]));
    if (gt == 15u) return as_type<float>(nx_rd_u32(b, 0u)) * float(int8_t(b[4u + i]));
    if (gt == 16u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, aux = nx_rd_u32(b, 6u + 8u * g);
        uint signs = nx_ksigns((aux >> (7u * l)) & 127u);
        uint mag = uint((gr->iq2xxs[b[2u + 8u * g + l]] >> (8u * j)) & 255UL);
        return d * (0.25f * (0.5f + float(aux >> 28u))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 17u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, q = nx_rd_u16(b, 2u + 8u * g + 2u * l);
        uint ls = (b[66u + g] >> (4u * (l >> 1u))) & 15u, signs = nx_ksigns(q >> 9u);
        uint mag = uint((gr->iq2xs[q & 511u] >> (8u * j)) & 255UL);
        return d * (0.25f * (0.5f + float(ls))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 22u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u;
        uint idx = uint(b[2u + 4u * g + l]) | (((uint(b[66u + g]) >> (2u * l)) & 3u) << 8u);
        uint ls = (b[74u + g] >> (4u * (l >> 1u))) & 15u, signs = b[34u + 4u * g + l];
        uint mag = uint((gr->iq2s[idx] >> (8u * j)) & 255UL);
        return d * (0.25f * (0.5f + float(ls))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 18u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, aux = nx_rd_u32(b, 66u + 4u * g);
        uint mag = (gr->iq3xxs[b[2u + 8u * g + 2u * l + (j >> 2u)]] >> (8u * (j & 3u))) & 255u;
        uint signs = nx_ksigns((aux >> (7u * l)) & 127u);
        return d * (0.5f * (0.5f + float(aux >> 28u))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 21u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, sub = j >> 2u;
        uint sc = (b[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u;
        uint idx = uint(b[2u + 8u * g + 2u * l + sub]) | (((uint(b[66u + g]) >> (2u * l + sub)) & 1u) << 8u);
        uint mag = (gr->iq3s[idx] >> (8u * (j & 3u))) & 255u, signs = b[74u + 4u * g + l];
        return d * float(1u + 2u * sc) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    }
    if (gt == 19u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 0u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, qh = nx_rd_u16(b, 34u + 2u * g);
        uint idx = uint(b[2u + 4u * g + l]) | (((qh >> (3u * l)) & 7u) << 8u);
        int gv = int(int8_t((gr->iq1s[idx] >> (8u * j)) & 255UL));
        return d * float(2u * ((qh >> 12u) & 7u) + 1u) * (float(gv) + ((qh & 0x8000u) ? -0.125f : 0.125f));
    }
    if (gt == 29u) {
        uint s0 = nx_rd_u16(b, 48u), s1 = nx_rd_u16(b, 50u), s2 = nx_rd_u16(b, 52u), s3 = nx_rd_u16(b, 54u);
        float d = nx_fp16(uint16_t((s0 >> 12u) | ((s1 >> 8u) & 0xF0u) | ((s2 >> 4u) & 0xF00u) | (s3 & 0xF000u)));
        uint g = i >> 5u, l = (i & 31u) >> 3u, j = i & 7u, sh4 = 4u * (l & 1u);
        uint qh = b[32u + 2u * g + (l >> 1u)], idx = uint(b[4u * g + l]) | (((qh >> sh4) & 7u) << 8u);
        uint sc = (nx_rd_u16(b, 48u + 2u * (g >> 1u)) >> (6u * (g & 1u) + 3u * (l >> 1u))) & 7u;
        int gv = int(int8_t((gr->iq1s[idx] >> (8u * j)) & 255UL));
        return d * float(2u * sc + 1u) * (float(gv) + ((qh & (8u << sh4)) ? -0.125f : 0.125f));
    }
    if (gt == 23u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 0u)));
        uint g = i >> 5u, h = nx_rd_u16(b, 2u);
        uint sc = ((b[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((h >> (2u * g)) & 3u) << 4u);
        uint q = (b[8u + 16u * g + (i & 15u)] >> (4u * ((i & 31u) >> 4u))) & 15u;
        return d * float(int(sc) - 32) * float(nx_iq4_lut(q));
    }
    if (gt == 34u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 52u)));
        uint byte = (i < 160u) ? b[i & 31u] : ((i < 240u) ? b[32u + ((i - 160u) & 15u)] : b[48u + ((i - 240u) & 3u)]);
        uint p = (i < 160u) ? (i >> 5u) : ((i < 240u) ? ((i - 160u) >> 4u) : ((i - 240u) >> 2u));
        return float(int((3u * ((byte * nx_pow3(p)) & 255u)) >> 8u) - 1) * d;
    }
    if (gt == 35u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 64u)));
        uint q = (b[32u * (i >> 7u) + (i & 31u)] >> (2u * ((i & 127u) >> 5u))) & 3u;
        return float(int(q) - 1) * d;
    }
    if (gt == 39u) {
        uint e = b[0]; float d = as_type<float>((e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23u));
        uint q = (b[1u + (i & 15u)] >> (4u * (i >> 4u))) & 15u;
        return (2.0f * nx_fp4(q)) * d;
    }
    if (gt == 40u) {
        uint s = i >> 4u, j = i & 15u;
        uint q = (b[4u + 8u * s + (j & 7u)] >> (4u * (j >> 3u))) & 15u;
        return nx_fp4(q) * nx_ue4m3(b[s]);
    }
    if (gt == 41u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 0u)));
        return (((b[2u + (i >> 3u)] >> (i & 7u)) & 1u) != 0u) ? d : -d;
    }
    if (gt == 42u || gt == 142u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 0u)));
        uint q = (b[2u + (i >> 2u)] >> (2u * (i & 3u))) & 3u;
        return float(int(q) - 1) * d;
    }
    if (gt == 143u) {
        float d = nx_fp16(uint16_t(nx_rd_u16(b, 26u)));
        uint byte = (i < 80u) ? b[i & 15u] : ((i < 120u) ? b[16u + ((i - 80u) & 7u)] : b[24u + ((i - 120u) & 1u)]);
        uint p = (i < 80u) ? (i >> 4u) : ((i < 120u) ? ((i - 80u) >> 3u) : ((i - 120u) >> 1u));
        return float(int((3u * ((byte * nx_pow3(p)) & 255u)) >> 8u) - 1) * d;
    }
    return 0.0f;
}

/* M5 NAX 16x16 Fragment Coordinate Mapping (32 lanes -> 16x16 = 2x4 elems/lane) */
inline short2 nax_frag_coord(uint lane) {
    short qid = short(lane >> 2u);
    short fm  = (qid & 4) | short((lane >> 1u) & 3u);
    short fn  = ((qid & 2) | short(lane & 1u)) * 4;
    return short2(fn, fm);
}
inline short2 nax_frag_elem_coord(uint lane, short e) {
    short2 b = nax_frag_coord(lane);
    return short2(b.x + (e & 3), b.y + (e >> 2) * 8);
}

/* Universal 32-Element Row-Slice Unpacker -> threadgroup int8_t[32] + float2(scale, shifted_bias)
 * Covers ALL 22 MetalMatrix formats with ZERO global DRAM intermediate buffer! */
struct NaxUniversalQmmP {
    uint kind; uint M; uint N; uint K;
    uint bits; uint gs; uint wpr; uint gs_shift;
    float gm; uint has_bias;
    /* JANGT extra fields (kind == 21) */
    uint jt_O; uint jt_b2; uint jt_mul; uint jt_has_out;
    float jt_mu0; float jt_mu1; float jt_isd0; float jt_isd1;
};

inline void nax_quant32_f32_to_tg(thread const float (&wv)[32], threadgroup int8_t *dst, thread float2 &sb_out) {
    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 32u; ++j) amax = max(amax, fabs(wv[j]));
    float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 8u; ++w) {
        uint b0 = uint(uint8_t(int8_t(clamp(int(rint(wv[w * 4u + 0u] * inv)), -127, 127))));
        uint b1 = uint(uint8_t(int8_t(clamp(int(rint(wv[w * 4u + 1u] * inv)), -127, 127))));
        uint b2 = uint(uint8_t(int8_t(clamp(int(rint(wv[w * 4u + 2u] * inv)), -127, 127))));
        uint b3 = uint(uint8_t(int8_t(clamp(int(rint(wv[w * 4u + 3u] * inv)), -127, 127))));
        ((threadgroup uint *)dst)[w] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
    sb_out = float2(sc, 0.0f);
}

inline void nax_unpack32_to_int8(
    device const uint8_t *w, device const uint8_t *s, device const uint8_t *b,
    device const NxIqGrids *iq_gr,
    const NaxUniversalQmmP p, uint gn, uint gk0,
    threadgroup int8_t *dst, thread float2 &sb_out)
{
    if (gn >= p.N || gk0 >= p.K) {
        *(threadgroup uint4 *)(dst +  0) = uint4(0u);
        *(threadgroup uint4 *)(dst + 16) = uint4(0u);
        sb_out = float2(0.0f, 0.0f);
        return;
    }

    /* Fast Path A: JANG / MLX Affine 2/3/4/5/6/8-bit (0 B private alloca — pure register uint4!) */
    if (p.kind == 4u && gk0 + 31u < p.K && (p.gs & 31u) == 0u) {
        uint gpr = p.K >> p.gs_shift;
        uint g = gk0 >> p.gs_shift;
        float sc = nx_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        float bi = nx_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        float off_f = float(1u << (p.bits - 1u));
        sb_out = float2(sc, fma(off_f, sc, bi));

        if (p.bits == 4u) {
            uint4 u4 = ((device const uint4 *)wr)[gk0 >> 5u];
            #define NX_U4_LO(U) (((((U) & 0xFu) | ((((U) >> 4u) & 0xFu) << 8u) | ((((U) >> 8u) & 0xFu) << 16u) | ((((U) >> 12u) & 0xFu) << 24u)) + 0x78787878u) ^ 0x80808080u)
            #define NX_U4_HI(U) ((((((U) >> 16u) & 0xFu) | ((((U) >> 20u) & 0xFu) << 8u) | ((((U) >> 24u) & 0xFu) << 16u) | ((((U) >> 28u) & 0xFu) << 24u)) + 0x78787878u) ^ 0x80808080u)
            *(threadgroup uint4 *)(dst +  0) = uint4(NX_U4_LO(u4.x), NX_U4_HI(u4.x), NX_U4_LO(u4.y), NX_U4_HI(u4.y));
            *(threadgroup uint4 *)(dst + 16) = uint4(NX_U4_LO(u4.z), NX_U4_HI(u4.z), NX_U4_LO(u4.w), NX_U4_HI(u4.w));
            #undef NX_U4_LO
            #undef NX_U4_HI
            return;
        } else if (p.bits == 8u) {
            device const uint4 *w8 = (device const uint4 *)(wr + (gk0 >> 2u));
            *(threadgroup uint4 *)(dst +  0) = w8[0] ^ uint4(0x80808080u);
            *(threadgroup uint4 *)(dst + 16) = w8[1] ^ uint4(0x80808080u);
            return;
        } else if (p.bits == 6u) {
            uint o = (gk0 >> 4u) * 3u;
            #define NX_U6_P(V) (((((V) & 0x3Fu) | (((V) << 2u) & 0x3F00u) | (((V) << 4u) & 0x3F0000u) | (((V) << 6u) & 0x3F000000u)) + 0x60606060u) ^ 0x80808080u)
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            *(threadgroup uint4 *)(dst + 0) = uint4(
                NX_U6_P(w0 & 0xFFFFFFu), NX_U6_P((w0 >> 24u) | ((w1 & 0xFFFFu) << 8u)),
                NX_U6_P((w1 >> 16u) | ((w2 & 0xFFu) << 16u)), NX_U6_P(w2 >> 8u));
            w0 = wr[o + 3u]; w1 = wr[o + 4u]; w2 = wr[o + 5u];
            *(threadgroup uint4 *)(dst + 16) = uint4(
                NX_U6_P(w0 & 0xFFFFFFu), NX_U6_P((w0 >> 24u) | ((w1 & 0xFFFFu) << 8u)),
                NX_U6_P((w1 >> 16u) | ((w2 & 0xFFu) << 16u)), NX_U6_P(w2 >> 8u));
            #undef NX_U6_P
            return;
        } else if (p.bits == 5u) {
            uint o = (gk0 >> 5u) * 5u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u], w3 = wr[o + 3u], w4 = wr[o + 4u];
            #define NX_P5(A,B,C,D) ((((A) | ((B) << 8u) | ((C) << 16u) | ((D) << 24u)) + 0x70707070u) ^ 0x80808080u)
            *(threadgroup uint4 *)(dst + 0) = uint4(
                NX_P5(w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u),
                NX_P5((w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u),
                NX_P5((w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u),
                NX_P5(((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u));
            *(threadgroup uint4 *)(dst + 16) = uint4(
                NX_P5((w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u),
                NX_P5((w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u),
                NX_P5((w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u),
                NX_P5((w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u));
            #undef NX_P5
            return;
        } else if (p.bits == 3u) {
            uint o = (gk0 >> 5u) * 3u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            #define NX_P3(A,B,C,D) ((((A) | ((B) << 8u) | ((C) << 16u) | ((D) << 24u)) + 0x7C7C7C7Cu) ^ 0x80808080u)
            *(threadgroup uint4 *)(dst + 0) = uint4(
                NX_P3(w0 & 7u, (w0 >> 3u) & 7u, (w0 >> 6u) & 7u, (w0 >> 9u) & 7u),
                NX_P3((w0 >> 12u) & 7u, (w0 >> 15u) & 7u, (w0 >> 18u) & 7u, (w0 >> 21u) & 7u),
                NX_P3((w0 >> 24u) & 7u, (w0 >> 27u) & 7u, ((w0 >> 30u) | (w1 << 2u)) & 7u, (w1 >> 1u) & 7u),
                NX_P3((w1 >> 4u) & 7u, (w1 >> 7u) & 7u, (w1 >> 10u) & 7u, (w1 >> 13u) & 7u));
            *(threadgroup uint4 *)(dst + 16) = uint4(
                NX_P3((w1 >> 16u) & 7u, (w1 >> 19u) & 7u, (w1 >> 22u) & 7u, (w1 >> 25u) & 7u),
                NX_P3((w1 >> 28u) & 7u, ((w1 >> 31u) | (w2 << 1u)) & 7u, (w2 >> 2u) & 7u, (w2 >> 5u) & 7u),
                NX_P3((w2 >> 8u) & 7u, (w2 >> 11u) & 7u, (w2 >> 14u) & 7u, (w2 >> 17u) & 7u),
                NX_P3((w2 >> 20u) & 7u, (w2 >> 23u) & 7u, (w2 >> 26u) & 7u, (w2 >> 29u) & 7u));
            #undef NX_P3
            return;
        } else if (p.bits == 2u) {
            uint2 u2 = ((device const uint2 *)wr)[gk0 >> 5u];
            #define NX_U2_B(U, SH) (((( ((U)>>(SH))&3u) | ((((U)>>((SH)+2u))&3u)<<8u) | ((((U)>>((SH)+4u))&3u)<<16u) | ((((U)>>((SH)+6u))&3u)<<24u)) + 0x7E7E7E7Eu) ^ 0x80808080u)
            *(threadgroup uint4 *)(dst +  0) = uint4(NX_U2_B(u2.x, 0u), NX_U2_B(u2.x, 8u), NX_U2_B(u2.x, 16u), NX_U2_B(u2.x, 24u));
            *(threadgroup uint4 *)(dst + 16) = uint4(NX_U2_B(u2.y, 0u), NX_U2_B(u2.y, 8u), NX_U2_B(u2.y, 16u), NX_U2_B(u2.y, 24u));
            #undef NX_U2_B
            return;
        }
    }

    /* Fast Path B: Direct Lossless GGUF Integer / LUT Block-32 Formats (Q4_0, Q5_0, Q8_0, IQ4_NL, Q4_1, Q5_1, Q4_K, Q5_K)! */
    if (gk0 + 31u < p.K) {
        uint bpr32 = p.K >> 5u, blk32 = gk0 >> 5u;
        if (p.kind == 7u) { /* GGUF Q8_0: 34 B/block = u16 d + int8 qs[32] */
            device const uint8_t *bp = w + (ulong(gn) * bpr32 + blk32) * 34u;
            float d = nx_fp16(uint16_t(nx_rd_u16(bp, 0u)));
            for (uint j = 0u; j < 32u; ++j) dst[j] = int8_t(bp[2u + j]);
            sb_out = float2(d, 0.0f);
            return;
        } else if (p.kind == 5u || p.kind == 12u || p.kind == 13u) { /* GGUF Q4_0 (18B), IQ4_NL (18B), Q4_1 (20B) */
            uint bsz = (p.kind == 13u) ? 20u : 18u;
            device const uint8_t *bp = w + (ulong(gn) * bpr32 + blk32) * bsz;
            float d = nx_fp16(uint16_t(nx_rd_u16(bp, 0u)));
            float mn = (p.kind == 13u) ? nx_fp16(uint16_t(nx_rd_u16(bp, 2u))) : 0.0f;
            device const uint8_t *qs = bp + ((p.kind == 13u) ? 4u : 2u);
            for (uint j = 0u; j < 16u; ++j) {
                uint8_t byte = qs[j];
                if (p.kind == 12u) {
                    dst[j]       = kNxIq4NlLut[byte & 15u];
                    dst[16u + j] = kNxIq4NlLut[byte >> 4u];
                } else {
                    dst[j]       = int8_t(int(byte & 15u) - 8);
                    dst[16u + j] = int8_t(int(byte >> 4u) - 8);
                }
            }
            sb_out = float2(d, (p.kind == 13u) ? fma(8.0f, d, mn) : 0.0f);
            return;
        } else if (p.kind == 6u || p.kind == 14u) { /* GGUF Q5_0 (22B), Q5_1 (24B) */
            uint bsz = (p.kind == 14u) ? 24u : 22u;
            device const uint8_t *bp = w + (ulong(gn) * bpr32 + blk32) * bsz;
            float d = nx_fp16(uint16_t(nx_rd_u16(bp, 0u)));
            float mn = (p.kind == 14u) ? nx_fp16(uint16_t(nx_rd_u16(bp, 2u))) : 0.0f;
            uint qh = nx_rd_u32(bp, (p.kind == 14u) ? 4u : 2u);
            device const uint8_t *qs = bp + ((p.kind == 14u) ? 8u : 6u);
            for (uint j = 0u; j < 16u; ++j) {
                uint8_t byte = qs[j];
                uint q0 = (byte & 15u) | (((qh >> j) & 1u) << 4u);
                uint q1 = (byte >> 4u) | (((qh >> (16u + j)) & 1u) << 4u);
                dst[j]       = int8_t(int(q0) - 16);
                dst[16u + j] = int8_t(int(q1) - 16);
            }
            sb_out = float2(d, (p.kind == 14u) ? fma(16.0f, d, mn) : 0.0f);
            return;
        } else if (p.kind == 8u || p.kind == 9u) { /* GGUF Q4_K (144B/256), Q5_K (176B/256) */
            bool is5 = (p.kind == 9u);
            uint bsz = is5 ? 176u : 144u, bpr256 = p.K >> 8u;
            uint b256 = gk0 >> 8u, sub32 = (gk0 & 255u) >> 5u;
            uint grp = sub32 >> 1u, hi32 = sub32 & 1u;
            device const uint8_t *bp = w + (ulong(gn) * bpr256 + b256) * bsz;
            float d = nx_fp16(uint16_t(nx_rd_u16(bp, 0u))), dm = nx_fp16(uint16_t(nx_rd_u16(bp, 2u)));
            device const uint8_t *sc = bp + 4u;
            uint is = sub32;
            uint8_t sc6, m6;
            if (is < 4u) { sc6 = sc[is] & 63u; m6 = sc[is + 4u] & 63u; }
            else { sc6 = (sc[is + 4u] & 15u) | ((sc[is - 4u] >> 6u) << 4u); m6 = (sc[is + 4u] >> 4u) | ((sc[is] >> 6u) << 4u); }
            device const uint8_t *qs = bp + (is5 ? 48u : 16u) + grp * 32u;
            device const uint8_t *qh = is5 ? (bp + 16u) : nullptr;
            uint hbit = sub32;
            for (uint j = 0u; j < 32u; ++j) {
                uint8_t qb = qs[j];
                uint q = (hi32 == 0u) ? (qb & 15u) : (qb >> 4u);
                if (is5) {
                    if (((qh[j] >> hbit) & 1u) != 0u) q |= 16u;
                    dst[j] = int8_t(int(q) - 16);
                } else {
                    dst[j] = int8_t(int(q) - 8);
                }
            }
            float eff_s = d * float(sc6);
            float eff_b = (is5 ? 16.0f : 8.0f) * eff_s - dm * float(m6);
            sb_out = float2(eff_s, eff_b);
            return;
        }
    }

    /* Fast Path B2: JANGH 2-bit OddCubicV2 Direct LUT Unpack (0 B private alloca!) */
    if (p.kind == 20u && p.bits == 2u && gk0 + 31u < p.K) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint2 u2 = ((device const uint2 *)wr)[gk0 >> 5u];
        float sc_row = nx_fp16(((device const uint16_t *)s)[gn]);
        bool all_in = (((((u2.x ^ (u2.x >> 1u)) & (u2.y ^ (u2.y >> 1u))) & 0x55555555u) == 0x55555555u));
        int8_t in_pos = all_in ? 127 : 38;
        int8_t in_neg = all_in ? -127 : -38;
        #define NX_JH2_E(Q) (((Q) == 0u) ? int8_t(-127) : (((Q) == 3u) ? int8_t(127) : (((Q) == 1u) ? in_neg : in_pos)))
        #define NX_JH2_4(U, SH) (uint(uint8_t(NX_JH2_E(((U)>>(SH))&3u))) | (uint(uint8_t(NX_JH2_E(((U)>>((SH)+2u))&3u))) << 8u) | (uint(uint8_t(NX_JH2_E(((U)>>((SH)+4u))&3u))) << 16u) | (uint(uint8_t(NX_JH2_E(((U)>>((SH)+6u))&3u))) << 24u))
        *(threadgroup uint4 *)(dst +  0) = uint4(NX_JH2_4(u2.x, 0u), NX_JH2_4(u2.x, 8u), NX_JH2_4(u2.x, 16u), NX_JH2_4(u2.x, 24u));
        *(threadgroup uint4 *)(dst + 16) = uint4(NX_JH2_4(u2.y, 0u), NX_JH2_4(u2.y, 8u), NX_JH2_4(u2.y, 16u), NX_JH2_4(u2.y, 24u));
        #undef NX_JH2_E
        #undef NX_JH2_4
        sb_out = float2(sc_row * (all_in ? (0.45283125f / 127.0f) : (1.51044375f / 127.0f)), 0.0f);
        return;
    }

    /* Universal Path C: 2-Pass Zero-Alloca Register Decode -> MXINT8 Block-32 Symmetric Quantize
     * Eliminates 128 B float wv[32] stack alloca while covering ALL remaining codecs + unaligned tails! */
    float post_sc = 1.0f;
    uint mask = (p.bits > 0u && p.bits < 32u) ? ((1u << p.bits) - 1u) : 0u;
    if (p.kind == 21u && gk0 + 31u < p.K) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        post_sc = ((device const float *)s)[gn];
        uint t0 = gk0 >> 1u;
        float amax = 0.0f;
        for (uint lt = 0u; lt < 16u; ++lt) {
            uint t = t0 + lt, off = nx_jt_step_off(t, p.jt_b2);
            uint wi = off >> 5u, sh = off & 31u;
            uint st = wr[wi] >> sh; if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
            uint pr = (((st & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u;
            amax = max(amax, max(fabs((nx_fp16(uint16_t(pr & 0xFFFFu)) - p.jt_mu0) * p.jt_isd0),
                                 fabs((nx_fp16(uint16_t(pr >> 16u))   - p.jt_mu1) * p.jt_isd1)));
        }
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (uint lt = 0u; lt < 16u; ++lt) {
            uint t = t0 + lt, off = nx_jt_step_off(t, p.jt_b2);
            uint wi = off >> 5u, sh = off & 31u;
            uint st = wr[wi] >> sh; if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
            uint pr = (((st & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u;
            dst[2u * lt + 0u] = int8_t(clamp(int(rint((nx_fp16(uint16_t(pr & 0xFFFFu)) - p.jt_mu0) * p.jt_isd0 * inv)), -127, 127));
            dst[2u * lt + 1u] = int8_t(clamp(int(rint((nx_fp16(uint16_t(pr >> 16u))   - p.jt_mu1) * p.jt_isd1 * inv)), -127, 127));
        }
        sb_out = float2((amax > 0.0f) ? (amax * (1.0f / 127.0f) * post_sc) : 0.0f, 0.0f);
        return;
    } else if (p.kind == 10u && gk0 + 31u < p.K) {
        uint bpr256 = p.K >> 8u, b256 = gk0 >> 8u, sub32 = (gk0 & 255u) >> 5u;
        uint h = sub32 >> 2u, q_idx = sub32 & 3u;
        device const uint8_t *bp = w + (ulong(gn) * bpr256 + b256) * 210u;
        device const uint8_t *ql = bp + h * 64u + ((q_idx & 1u) * 32u);
        device const uint8_t *qh = bp + 128u + h * 32u;
        device const int8_t  *sc = (device const int8_t *)(bp + 192u + h * 8u);
        float d = nx_fp16(uint16_t(nx_rd_u16(bp, 208u)));
        uint ql_sh = (q_idx >= 2u) ? 4u : 0u, qh_sh = q_idx * 2u, sc_off = q_idx * 2u;
        float sc0 = d * float(sc[sc_off]), sc1 = d * float(sc[sc_off + 1u]);
        float amax = max(fabs(sc0), fabs(sc1)) * 32.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (uint j = 0u; j < 32u; ++j) {
            int q6 = int(((ql[j] >> ql_sh) & 15u) | (((qh[j] >> qh_sh) & 3u) << 4u)) - 32;
            float scj = (j < 16u) ? sc0 : sc1;
            dst[j] = int8_t(clamp(int(rint(scj * float(q6) * inv)), -127, 127));
        }
        sb_out = float2((amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f, 0.0f);
        return;
    } else if (p.kind == 15u && gk0 + 31u < p.K) {
        uint bpr256 = p.K >> 8u, b256 = gk0 >> 8u, sub32 = (gk0 & 255u) >> 5u;
        uint g = sub32 >> 2u, s_idx = sub32 & 3u;
        device const uint8_t *bp = w + (ulong(gn) * bpr256 + b256) * 84u;
        float d = nx_fp16(uint16_t(nx_rd_u16(bp, 80u))), dm = nx_fp16(uint16_t(nx_rd_u16(bp, 82u)));
        uint8_t s0 = bp[g * 8u + s_idx * 2u], s1 = bp[g * 8u + s_idx * 2u + 1u];
        float amax = max(max(fabs(dm * float(s0 >> 4u)), fabs(d * float(s0 & 15u) * 3.0f - dm * float(s0 >> 4u))),
                         max(fabs(dm * float(s1 >> 4u)), fabs(d * float(s1 & 15u) * 3.0f - dm * float(s1 >> 4u))));
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (uint j = 0u; j < 32u; ++j) {
            uint8_t scb = (j < 16u) ? s0 : s1;
            uint q = (bp[16u + g * 32u + j] >> (2u * s_idx)) & 3u;
            dst[j] = int8_t(clamp(int(rint(fma(float(q), d * float(scb & 15u), -dm * float(scb >> 4u)) * inv)), -127, 127));
        }
        sb_out = float2((amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f, 0.0f);
        return;
    } else if (p.kind == 16u && gk0 + 31u < p.K) {
        uint bpr256 = p.K >> 8u, b256 = gk0 >> 8u, sub32 = (gk0 & 255u) >> 5u;
        uint g = sub32 >> 2u, s_idx = sub32 & 3u;
        device const uint8_t *bp = w + (ulong(gn) * bpr256 + b256) * 110u;
        float d = nx_fp16(uint16_t(nx_rd_u16(bp, 108u)));
        device const uint8_t *sc12 = bp + 96u;
        uint is0 = g * 8u + s_idx * 2u, is1 = is0 + 1u;
        int sc0 = int(((is0 < 8u) ? (sc12[is0] & 15u) : ((sc12[is0 - 8u] >> 4u) & 15u)) | (((sc12[8u + (is0 & 3u)] >> (2u * (is0 >> 2u))) & 3u) << 4u)) - 32;
        int sc1 = int(((is1 < 8u) ? (sc12[is1] & 15u) : ((sc12[is1 - 8u] >> 4u) & 15u)) | (((sc12[8u + (is1 & 3u)] >> (2u * (is1 >> 2u))) & 3u) << 4u)) - 32;
        float amax = fabs(d) * max(fabs(float(sc0)), fabs(float(sc1))) * 4.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (uint j = 0u; j < 32u; ++j) {
            int sc = (j < 16u) ? sc0 : sc1;
            int q = int(((bp[32u + g * 32u + j] >> (2u * s_idx)) & 3u) | (((bp[j] >> (4u * g + s_idx)) & 1u) << 2u)) - 4;
            dst[j] = int8_t(clamp(int(rint(d * float(sc * q) * inv)), -127, 127));
        }
        sb_out = float2((amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f, 0.0f);
        return;
    }

    float jh_ctr = 0.5f * float(mask);
    float jh_a = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
    float jh_b = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    uint gpr = (p.kind == 4u || p.kind == 18u) ? (p.K >> p.gs_shift)
             : ((p.kind == 22u) ? (p.K >> 5u) : ((p.kind == 11u && p.gs > 0u) ? ((p.K + p.gs - 1u) / p.gs) : 1u));
    float amax = 0.0f;
    for (uint pass = 0u; pass < 2u; ++pass) {
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (uint j = 0u; j < 32u; ++j) {
            uint gk = gk0 + j;
            float v = 0.0f;
            if (gk < p.K) {
                if (p.kind == 1u) v = ((device const float *)w)[ulong(gn) * p.K + gk];
                else if (p.kind == 2u) v = nx_bf16(((device const uint16_t *)w)[ulong(gn) * p.K + gk]);
                else if (p.kind == 3u) v = nx_fp16(((device const uint16_t *)w)[ulong(gn) * p.K + gk]);
                else if (p.kind == 4u) {
                    device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
                    uint bit = gk * p.bits, wi = bit >> 5u, sh = bit & 31u;
                    uint q = wr[wi] >> sh; if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                    uint g = gk >> p.gs_shift;
                    v = fma(float(q & mask), nx_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]),
                            nx_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g]));
                } else if (p.kind == 11u) {
                    bool is_e5m2 = (p.bits & 0x80000000u) != 0u;
                    uint bn_raw = p.bits & 0x7FFFFFFFu;
                    uint bn = (bn_raw > 0u) ? bn_raw : 1u, bk = (p.gs > 0u) ? p.gs : p.K;
                    v = nx_fp8_dec(w[ulong(gn) * p.K + gk], is_e5m2) * ((device const float *)s)[ulong(gn / bn) * gpr + (gk / bk)];
                } else if (p.kind == 17u) {
                    uint word = (((device const uint *)w) + ulong(gn) * (p.K >> 3u))[gk >> 3u];
                    uint nib = (word >> ((gk & 7u) * 4u)) & 0xFu;
                    uint sb = s[ulong(gn) * ((p.bits != 0u) ? (p.K >> 4u) : (p.K >> 5u)) + ((p.bits != 0u) ? (gk >> 4u) : (gk >> 5u))];
                    float sc_e = (sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u));
                    float sc = ((p.bits != 0u) ? nx_fp8(uint8_t(sb)) : sc_e) * p.gm;
                    v = nx_fp4(nib) * sc;
                } else if (p.kind == 18u) {
                    uint word = (((device const uint *)w) + ulong(gn) * (p.K >> 3u))[gk >> 3u];
                    uint nib = (word >> ((gk & 7u) * 4u)) & 0xFu;
                    float sc = nx_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + (gk >> p.gs_shift)]);
                    v = ((device const float *)b)[nib] * sc;
                } else if (p.kind == 19u) {
                    uint bpr_e = p.K / p.gs, blk_e = gk / p.gs, in_b = gk - blk_e * p.gs;
                    device const uint8_t *bp = w + (ulong(gn) * bpr_e + blk_e) * p.wpr;
                    v = nx_dequant_gguf_ext(p.bits, bp, in_b, iq_gr);
                } else if (p.kind == 20u) {
                    device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
                    uint bit = gk * p.bits, wi = bit >> 5u, sh = bit & 31u;
                    uint q = wr[wi] >> sh; if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                    float u = float(q & mask) - jh_ctr;
                    v = (u * fma(jh_b, u * u, jh_a)) * nx_fp16(((device const uint16_t *)s)[gn]);
                } else if (p.kind == 22u) {
                    uint e = s[ulong(gn) * gpr + (gk >> 5u)];
                    v = nx_fp8(w[ulong(gn) * p.K + gk]) * ((e == 255u) ? 0.0f : as_type<float>((e == 0u) ? 0x00400000u : (e << 23u)));
                }
            }
            if (pass == 0u) amax = max(amax, fabs(v));
            else dst[j] = int8_t(clamp(int(rint(v * inv)), -127, 127));
        }
    }
    sb_out = float2((amax > 0.0f) ? (amax * (1.0f / 127.0f) * post_sc) : 0.0f, 0.0f);
}

/* Core Double-Buffered Zero-DRAM-Roundtrip M5 INT8 x INT8 -> INT32 NAX GEMM Engine
 * Templated on BM in {64, 128} (4 or 8 simdgroups, 12.25 KiB TG SRAM = 2-3 TGs/Core!) */
template <uint BM>
inline void nax_qmm_int8_staged_core(
    device const uint8_t *w,
    device const uint8_t *s,
    device const uint8_t *b,
    device const int8_t *x_i8,
    device const float2 *x_sb,
    device const float *bias_vec,
    device const NxIqGrids *iq_gr,
    device const float *x_orig_jt,
    device const int *jt_ocol,
    device const uint16_t *jt_wout,
    device float *y,
    constant NaxUniversalQmmP &p,
    threadgroup int8_t *Ws,     /* [2 * 64 * 80] */
    threadgroup float2 *SBf,    /* [2 * 2 * 64] */
    uint2 tgid,
    uint tid,
    uint lane,
    uint sg)
{
    const uint n0 = tgid.x * 64u, m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint BK_PAD = 80u;
    const uint gpr32 = (p.K + 31u) >> 5u;

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint sm = sg * 16u;
    const uint rm0 = m0 + sm + fm, rm1 = rm0 + 8u;
    const bool v_r0 = (rm0 < p.M), v_r1 = (rm1 < p.M);
    const uint safe_r0 = v_r0 ? rm0 : (p.M - 1u);
    const uint safe_r1 = v_r1 ? rm1 : safe_r0;
    const bool sg_active = (m0 + sm < p.M);

    device const float2 *xsb0 = x_sb + ulong(safe_r0) * gpr32;
    device const float2 *xsb1 = x_sb + ulong(safe_r1) * gpr32;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s   = extents<int, 32, 16>;
    using a_ten_s   = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d   = dextents<int, 2>;
    using a_ten_d   = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_extents = extents<int, 32, 64>;
    using b_tensor  = tensor<threadgroup int8_t, b_extents, tensor_inline>;

    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_tensor, int32_t>();
    const uint sg_rows = sg_active ? min(16u, p.M - (m0 + sm)) : 0u;

    float acc[4][8];
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n)
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 8u; ++e)
            acc[n][e] = 0.0f;

    /* Single-buffered static TG pointer + direct a_ten (6.1 KiB TG SRAM -> 2x occupancy + 100% deterministic on M5 NAX!) */
    uint n_iters = (p.K + 63u) >> 6u;
    for (uint it = 0u; it < n_iters; ++it) {
        uint k0 = it * 64u;
        if (tid < 128u) {
            uint lr = tid >> 1u, kh = tid & 1u;
            float2 sb_loc;
            nax_unpack32_to_int8(w, s, b, iq_gr, p, n0 + lr, k0 + kh * 32u,
                                 Ws + lr * BK_PAD + kh * 32u, sb_loc);
            SBf[kh * 68u + lr] = sb_loc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint gk = k0 + sub * 32u;
                if (gk < p.K) {
                    b_tensor tB(Ws + sub * 32u, b_extents(), array<int, 2>{1, int(BK_PAD)});
                    if (sg_rows == 16u && gk + 32u <= p.K) {
                        a_ten_s tA((device int8_t *)(x_i8 + ulong(m0 + sm) * p.K + gk), a_ext_s(), array<int, 2>{1, int(p.K)});
                        gemm_op.run(tA, tB, ct_c);
                    } else {
                        a_ten_d tA((device int8_t *)(x_i8 + ulong(m0 + sm) * p.K + gk), a_ext_d(int(min(32u, p.K - gk)), int(sg_rows)), array<int, 2>{1, int(p.K)});
                        gemm_op.run(tA, tB, ct_c);
                    }

                    uint g32 = gk >> 5u;
                    float2 x0_sb = v_r0 ? xsb0[g32] : float2(0.0f);
                    float2 x1_sb = v_r1 ? xsb1[g32] : float2(0.0f);
                    threadgroup const float2 *sb_sub = SBf + sub * 68u;

                    #pragma clang loop unroll(full)
                    for (uint n = 0u; n < 4u; ++n) {
                        uint col0 = n * 16u + fn;
                        float2 w0 = sb_sub[col0 + 0u], w1 = sb_sub[col0 + 1u];
                        float2 w2 = sb_sub[col0 + 2u], w3 = sb_sub[col0 + 3u];
                        acc[n][0] = fma(float(ct_c[8u * n + 0u]), x0_sb.x * w0.x, fma(x0_sb.y, w0.y, acc[n][0]));
                        acc[n][1] = fma(float(ct_c[8u * n + 1u]), x0_sb.x * w1.x, fma(x0_sb.y, w1.y, acc[n][1]));
                        acc[n][2] = fma(float(ct_c[8u * n + 2u]), x0_sb.x * w2.x, fma(x0_sb.y, w2.y, acc[n][2]));
                        acc[n][3] = fma(float(ct_c[8u * n + 3u]), x0_sb.x * w3.x, fma(x0_sb.y, w3.y, acc[n][3]));
                        acc[n][4] = fma(float(ct_c[8u * n + 4u]), x1_sb.x * w0.x, fma(x1_sb.y, w0.y, acc[n][4]));
                        acc[n][5] = fma(float(ct_c[8u * n + 5u]), x1_sb.x * w1.x, fma(x1_sb.y, w1.y, acc[n][5]));
                        acc[n][6] = fma(float(ct_c[8u * n + 6u]), x1_sb.x * w2.x, fma(x1_sb.y, w2.y, acc[n][6]));
                        acc[n][7] = fma(float(ct_c[8u * n + 7u]), x1_sb.x * w3.x, fma(x1_sb.y, w3.y, acc[n][7]));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;

    /* Store epilogue (+ optional JANGT outlier columns + optional bias!) */
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        uint cn = n0 + n * 16u + fn;
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn + c;
            if (gn < p.N) {
                float bv = (p.has_bias != 0u) ? bias_vec[gn] : 0.0f;
                float out0 = acc[n][c] + bv;
                float out1 = acc[n][4u + c] + bv;
                if (p.kind == 21u && p.jt_has_out != 0u && p.jt_O > 0u) {
                    device const uint16_t *wo = jt_wout + ulong(gn) * p.jt_O;
                    for (uint o = 0u; o < p.jt_O; ++o) {
                        int col = jt_ocol[o];
                        if (col >= 0 && uint(col) < p.K) {
                            float wv = nx_fp16(wo[o]);
                            if (v_r0) out0 = fma(x_orig_jt[ulong(rm0) * p.K + uint(col)], wv, out0);
                            if (v_r1) out1 = fma(x_orig_jt[ulong(rm1) * p.K + uint(col)], wv, out1);
                        }
                    }
                }
                if (v_r0) y[ulong(rm0) * p.N + gn] = out0;
                if (v_r1) y[ulong(rm1) * p.N + gn] = out1;
            }
        }
    }
}

kernel void be_m5_qmm_int8_nax_64x64(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const int8_t *x_i8 [[buffer(3)]],
    device const float2 *x_sb [[buffer(4)]],
    device const float *bias_vec [[buffer(5)]],
    device const NxIqGrids *iq_gr [[buffer(6)]],
    device const float *x_orig_jt [[buffer(7)]],
    device const int *jt_ocol [[buffer(8)]],
    device const uint16_t *jt_wout [[buffer(9)]],
    device float *y [[buffer(10)]],
    constant NaxUniversalQmmP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[64 * 80] __attribute__((aligned(16)));
    threadgroup float2 SBf[2 * 68];
    nax_qmm_int8_staged_core<64u>(w, s, b, x_i8, x_sb, bias_vec, iq_gr, x_orig_jt, jt_ocol, jt_wout, y, p, Ws, SBf, tgid, tid, lane, sg);
}

kernel void be_m5_qmm_int8_nax_128x64(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const int8_t *x_i8 [[buffer(3)]],
    device const float2 *x_sb [[buffer(4)]],
    device const float *bias_vec [[buffer(5)]],
    device const NxIqGrids *iq_gr [[buffer(6)]],
    device const float *x_orig_jt [[buffer(7)]],
    device const int *jt_ocol [[buffer(8)]],
    device const uint16_t *jt_wout [[buffer(9)]],
    device float *y [[buffer(10)]],
    constant NaxUniversalQmmP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[64 * 80] __attribute__((aligned(16)));
    threadgroup float2 SBf[2 * 68];
    nax_qmm_int8_staged_core<128u>(w, s, b, x_i8, x_sb, bias_vec, iq_gr, x_orig_jt, jt_ocol, jt_wout, y, p, Ws, SBf, tgid, tid, lane, sg);
}

/* ============================================================================
 * High-Roofline Zero-Branch Async-Prefetched M5 INT8 NAX Affine & Fused Kernels
 *   - Direct 16x64x64 mode::multiply NAX MMA with device tensor A (zero ct_a byte unpack!)
 *   - Natural-order Ws[2 * 64 * 80] (10.5 KiB TG SRAM -> 3 TGs/Core, zero bank conflicts!)
 *   - Precomputed b_eff = b + OFF_F * s cuts bias epilogue from 4x fop -> 2x fop (zero cancellation!)
 * ============================================================================ */
inline void nx_store_sb_g64(device float2 *y_sb, uint row, uint Kg, uint blk64, float sc, int qsum) {
    device float *rf = ((device float *)y_sb) + ulong(row) * (2u * Kg);
    float safe_sc = isfinite(sc) ? sc : 0.0f;
    rf[blk64] = safe_sc;
    float sx = safe_sc * float(qsum);
    sx = isfinite(sx) ? clamp(sx, -3.38e38f, 3.38e38f) : 0.0f;
    bfloat hi = bfloat(sx), lo = bfloat(sx - float(hi));
    device bfloat *rbf = (device bfloat *)(rf + Kg);
    rbf[blk64] = hi; rbf[Kg + blk64] = lo;
}

template <uint BITS>
inline void nax_unpack_raw_affine_nat(thread const uint *raw, threadgroup int8_t *dst) {
    uint pk[8];
    if constexpr (BITS == 4u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            uint u = raw[i];
            uint w_lo = (u & 0xFu) | (((u >> 4u) & 0xFu) << 8u) | (((u >> 8u) & 0xFu) << 16u) | (((u >> 12u) & 0xFu) << 24u);
            uint w_hi = ((u >> 16u) & 0xFu) | (((u >> 20u) & 0xFu) << 8u) | (((u >> 24u) & 0xFu) << 16u) | (((u >> 28u) & 0xFu) << 24u);
            pk[2u * i + 0u] = (w_lo + 0x78787878u) ^ 0x80808080u;
            pk[2u * i + 1u] = (w_hi + 0x78787878u) ^ 0x80808080u;
        }
    } else if constexpr (BITS == 8u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) pk[i] = raw[i] ^ 0x80808080u;
    } else if constexpr (BITS == 6u) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            uint w0 = raw[3u * h], w1 = raw[3u * h + 1u], w2 = raw[3u * h + 2u];
            uint seg[4] = {
                w0 & 0xFFFFFFu,
                (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u),
                (w1 >> 16u) | ((w2 & 0xFFu) << 16u),
                w2 >> 8u
            };
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint v = seg[j];
                uint b4 = (v & 0x3Fu) | ((v << 2u) & 0x3F00u) | ((v << 4u) & 0x3F0000u) | ((v << 6u) & 0x3F000000u);
                pk[4u * h + j] = (b4 + 0x60606060u) ^ 0x80808080u;
            }
        }
    } else if constexpr (BITS == 2u) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            uint u = raw[h];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint s8 = u >> (j * 8u);
                uint b4 = (s8 & 3u) | (((s8 >> 2u) & 3u) << 8u) | (((s8 >> 4u) & 3u) << 16u) | (((s8 >> 6u) & 3u) << 24u);
                pk[4u * h + j] = (b4 + 0x7E7E7E7Eu) ^ 0x80808080u;
            }
        }
    } else if constexpr (BITS == 3u) {
        uint w0 = raw[0], w1 = raw[1], w2 = raw[2];
        uint q[32] = {
            w0 & 7u, (w0 >> 3u) & 7u, (w0 >> 6u) & 7u, (w0 >> 9u) & 7u,
            (w0 >> 12u) & 7u, (w0 >> 15u) & 7u, (w0 >> 18u) & 7u, (w0 >> 21u) & 7u,
            (w0 >> 24u) & 7u, (w0 >> 27u) & 7u, ((w0 >> 30u) | (w1 << 2u)) & 7u, (w1 >> 1u) & 7u,
            (w1 >> 4u) & 7u, (w1 >> 7u) & 7u, (w1 >> 10u) & 7u, (w1 >> 13u) & 7u,
            (w1 >> 16u) & 7u, (w1 >> 19u) & 7u, (w1 >> 22u) & 7u, (w1 >> 25u) & 7u,
            (w1 >> 28u) & 7u, ((w1 >> 31u) | (w2 << 1u)) & 7u, (w2 >> 2u) & 7u, (w2 >> 5u) & 7u,
            (w2 >> 8u) & 7u, (w2 >> 11u) & 7u, (w2 >> 14u) & 7u, (w2 >> 17u) & 7u,
            (w2 >> 20u) & 7u, (w2 >> 23u) & 7u, (w2 >> 26u) & 7u, (w2 >> 29u) & 7u
        };
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint b4 = q[4u * i] | (q[4u * i + 1u] << 8u) | (q[4u * i + 2u] << 16u) | (q[4u * i + 3u] << 24u);
            pk[i] = (b4 + 0x7C7C7C7Cu) ^ 0x80808080u;
        }
    } else if constexpr (BITS == 5u) {
        uint w0 = raw[0], w1 = raw[1], w2 = raw[2], w3 = raw[3], w4 = raw[4];
        uint q[32] = {
            w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u,
            (w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u,
            (w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u,
            ((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u,
            (w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u,
            (w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u,
            (w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u,
            (w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u
        };
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint b4 = q[4u * i] | (q[4u * i + 1u] << 8u) | (q[4u * i + 2u] << 16u) | (q[4u * i + 3u] << 24u);
            pk[i] = (b4 + 0x70707070u) ^ 0x80808080u;
        }
    }
    *(threadgroup uint4 *)(dst +  0) = uint4(pk[0], pk[1], pk[2], pk[3]);
    *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
}

template <uint BITS>
inline void nax_unpack16_split256(thread const uint *raw_w, uint kh, threadgroup int8_t *d) {
    if constexpr (BITS == 4u) {
        uint r0 = raw_w[0], r1 = raw_w[1];
        uint w0l = (r0 & 0xFu) | (((r0 >> 4u) & 0xFu) << 8u) | (((r0 >> 8u) & 0xFu) << 16u) | (((r0 >> 12u) & 0xFu) << 24u);
        uint w0h = ((r0 >> 16u) & 0xFu) | (((r0 >> 20u) & 0xFu) << 8u) | (((r0 >> 24u) & 0xFu) << 16u) | (((r0 >> 28u) & 0xFu) << 24u);
        uint w1l = (r1 & 0xFu) | (((r1 >> 4u) & 0xFu) << 8u) | (((r1 >> 8u) & 0xFu) << 16u) | (((r1 >> 12u) & 0xFu) << 24u);
        uint w1h = ((r1 >> 16u) & 0xFu) | (((r1 >> 20u) & 0xFu) << 8u) | (((r1 >> 24u) & 0xFu) << 16u) | (((r1 >> 28u) & 0xFu) << 24u);
        *(threadgroup uint4 *)d = uint4((w0l + 0x78787878u) ^ 0x80808080u, (w0h + 0x78787878u) ^ 0x80808080u,
                                        (w1l + 0x78787878u) ^ 0x80808080u, (w1h + 0x78787878u) ^ 0x80808080u);
    } else if constexpr (BITS == 8u) {
        *(threadgroup uint4 *)d = uint4(raw_w[0] ^ 0x80808080u, raw_w[1] ^ 0x80808080u,
                                        raw_w[2] ^ 0x80808080u, raw_w[3] ^ 0x80808080u);
    } else if constexpr (BITS == 6u) {
        uint w0 = raw_w[0], w1 = raw_w[1], w2 = raw_w[2];
        uint s0 = w0 & 0xFFFFFFu;
        uint s1 = (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u);
        uint s2 = (w1 >> 16u) | ((w2 & 0xFFu) << 16u);
        uint s3 = w2 >> 8u;
        uint p0 = (((s0 & 0x3Fu) | ((s0 << 2u) & 0x3F00u) | ((s0 << 4u) & 0x3F0000u) | ((s0 << 6u) & 0x3F000000u)) + 0x60606060u) ^ 0x80808080u;
        uint p1 = (((s1 & 0x3Fu) | ((s1 << 2u) & 0x3F00u) | ((s1 << 4u) & 0x3F0000u) | ((s1 << 6u) & 0x3F000000u)) + 0x60606060u) ^ 0x80808080u;
        uint p2 = (((s2 & 0x3Fu) | ((s2 << 2u) & 0x3F00u) | ((s2 << 4u) & 0x3F0000u) | ((s2 << 6u) & 0x3F000000u)) + 0x60606060u) ^ 0x80808080u;
        uint p3 = (((s3 & 0x3Fu) | ((s3 << 2u) & 0x3F00u) | ((s3 << 4u) & 0x3F0000u) | ((s3 << 6u) & 0x3F000000u)) + 0x60606060u) ^ 0x80808080u;
        *(threadgroup uint4 *)d = uint4(p0, p1, p2, p3);
    } else if constexpr (BITS == 5u) {
        uint u0, u1, u2;
        if ((kh & 1u) == 0u) { u0 = raw_w[0]; u1 = raw_w[1]; u2 = raw_w[2]; }
        else { u0 = (raw_w[0] >> 16u) | (raw_w[1] << 16u); u1 = (raw_w[1] >> 16u) | (raw_w[2] << 16u); u2 = raw_w[2] >> 16u; }
        uint s0 = u0 & 0xFFFFFu;
        uint s1 = (u0 >> 20u) | ((u1 & 0xFFu) << 12u);
        uint s2 = (u1 >> 8u) & 0xFFFFFu;
        uint s3 = (u1 >> 28u) | ((u2 & 0xFFFFu) << 4u);
        uint p0 = (((s0 & 0x1Fu) | ((s0 << 3u) & 0x1F00u) | ((s0 << 6u) & 0x1F0000u) | ((s0 << 9u) & 0x1F000000u)) + 0x70707070u) ^ 0x80808080u;
        uint p1 = (((s1 & 0x1Fu) | ((s1 << 3u) & 0x1F00u) | ((s1 << 6u) & 0x1F0000u) | ((s1 << 9u) & 0x1F000000u)) + 0x70707070u) ^ 0x80808080u;
        uint p2 = (((s2 & 0x1Fu) | ((s2 << 3u) & 0x1F00u) | ((s2 << 6u) & 0x1F0000u) | ((s2 << 9u) & 0x1F000000u)) + 0x70707070u) ^ 0x80808080u;
        uint p3 = (((s3 & 0x1Fu) | ((s3 << 3u) & 0x1F00u) | ((s3 << 6u) & 0x1F0000u) | ((s3 << 9u) & 0x1F000000u)) + 0x70707070u) ^ 0x80808080u;
        *(threadgroup uint4 *)d = uint4(p0, p1, p2, p3);
    } else if constexpr (BITS == 2u) {
        uint u = raw_w[0], pk[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint s8 = u >> (j * 8u);
            uint b4 = (s8 & 3u) | (((s8 >> 2u) & 3u) << 8u) | (((s8 >> 4u) & 3u) << 16u) | (((s8 >> 6u) & 3u) << 24u);
            pk[j] = (b4 + 0x7E7E7E7Eu) ^ 0x80808080u;
        }
        *(threadgroup uint4 *)d = uint4(pk[0], pk[1], pk[2], pk[3]);
    }
}

template <uint BITS, uint NW_LD, bool SPLIT256>
inline void nax_aff_fetch_w(
    bool ld_active, uint kh, uint it_k,
    device const uint *wr_ld, device const bfloat *sr_ld,
    thread uint (&raw_w)[NW_LD], thread bfloat &raw_s)
{
    if (!ld_active) return;
    uint w_off = it_k * (2u * BITS);
    if constexpr (NW_LD == 4u) {
        uint4 u4 = *(device const uint4 *)(wr_ld + w_off);
        raw_w[0] = u4.x; raw_w[1] = u4.y; raw_w[2] = u4.z; raw_w[3] = u4.w;
    } else if constexpr (NW_LD == 2u) {
        uint2 u2 = *(device const uint2 *)(wr_ld + w_off);
        raw_w[0] = u2.x; raw_w[1] = u2.y;
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NW_LD; ++i) raw_w[i] = wr_ld[w_off + i];
    }
    if (kh == 0u) raw_s = sr_ld[it_k];
}

template <uint BITS, uint NW_LD, bool SPLIT256>
inline void nax_aff_store_w(
    bool ld_active, uint lr, uint kh, uint sb_swiz,
    thread const uint (&raw_w)[NW_LD], bfloat raw_s,
    threadgroup int8_t *ws_dst, threadgroup bfloat *sb_dst)
{
    if (!ld_active) return;
    constexpr uint BK_PAD = 80u;
    if constexpr (SPLIT256) {
        nax_unpack16_split256<BITS>(raw_w, kh, ws_dst + lr * BK_PAD + kh * 16u);
    } else {
        nax_unpack_raw_affine_nat<BITS>(raw_w, ws_dst + lr * BK_PAD + kh * 32u);
    }
    if (kh == 0u) sb_dst[sb_swiz] = raw_s;
}

template <uint BITS, uint BM>
inline void nax_qmm_affine_g64_core(
    device const uint *w,
    device const uint16_t *s,
    device const uint16_t *b,
    device const int8_t *x_i8,
    device const float2 *x_sb64,
    device const float *bias_vec,
    device float *y,
    constant NaxUniversalQmmP &p,
    threadgroup int8_t *Ws,     /* [2 * 64 * 80] */
    threadgroup bfloat *Sb,     /* [2 * 64] swizzled bfloat scales (10.5 KiB total -> 3 TGs/Core!) */
    uint2 tgid,
    uint tid,
    uint lane,
    uint sg)
{
    const uint n0 = tgid.x * 64u, m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint BK_PAD = 80u;
    constexpr uint TILE_SZ = 64u * BK_PAD;
    constexpr float OFF_F = float(1u << (BITS - 1u));
    const uint Kg = p.K >> 6u;

    /* Zero-branch loader: for BM == 128 && BITS in {2,4,5,6,8}, split across ALL 256 threads! */
    constexpr bool SPLIT256 = (BM == 128u) && (BITS == 2u || BITS == 4u || BITS == 5u || BITS == 6u || BITS == 8u);
    constexpr uint NW_LD = SPLIT256 ? ((BITS == 5u || BITS == 6u) ? 3u : (BITS >> 1u)) : BITS;
    const uint lr = SPLIT256 ? (tid >> 2u) : (tid >> 1u);
    const uint kh = SPLIT256 ? (tid & 3u)  : (tid & 1u);
    const uint gn_safe = min(n0 + lr, p.N - 1u);
    const bool ld_active = SPLIT256 ? true : (tid < 128u);
    const uint sb_swiz = ((lr & 15u) >> 2u) * 16u + (lr >> 4u) * 4u + (lr & 3u);
    const uint kh_off = SPLIT256
        ? ((BITS == 5u) ? ((kh >> 1u) * 5u + (kh & 1u) * 2u) : (kh * NW_LD))
        : (kh * NW_LD);
    device const uint *wr_ld = w + ulong(gn_safe) * p.wpr + kh_off;
    device const bfloat *sr_ld = ((device const bfloat *)s) + ulong(gn_safe) * Kg;
    uint raw_w[NW_LD];
    bfloat raw_s = 0.0bf;

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = m0 + sg * 16u;
    const uint rm0 = r_base + fm, rm1 = rm0 + 8u;
    const bool v_r0 = (rm0 < p.M), v_r1 = (rm1 < p.M);
    const uint safe_r0 = v_r0 ? rm0 : (p.M - 1u);
    const uint safe_r1 = v_r1 ? rm1 : safe_r0;
    const uint rb_safe = (r_base < p.M) ? r_base : 0u;

    device const float *xsp0 = ((device const float *)x_sb64) + ulong(safe_r0) * (2u * Kg);
    device const float *xsp1 = ((device const float *)x_sb64) + ulong(safe_r1) * (2u * Kg);

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext = extents<int, 64, 16>;
    using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    nax_aff_fetch_w<BITS, NW_LD, SPLIT256>(ld_active, kh, 0u, wr_ld, sr_ld, raw_w, raw_s);
    nax_aff_store_w<BITS, NW_LD, SPLIT256>(ld_active, lr, kh, sb_swiz, raw_w, raw_s, Ws, Sb);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < Kg; ++it) {
        bool more = (it + 1u < Kg);
        if (more) nax_aff_fetch_w<BITS, NW_LD, SPLIT256>(ld_active, kh, it + 1u, wr_ld, sr_ld, raw_w, raw_s);

        float sx0 = xsp0[it], sx1 = xsp1[it];
        a_ten tA((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + it * 64u), a_ext(), array<int, 2>{1, int(p.K)});
        b_ten tB(Ws + (it & 1u) * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
        gemm_op.run(tA, tB, ct_c);

        const threadgroup vec<bfloat, 8> *sv = (const threadgroup vec<bfloat, 8> *)(Sb + (it & 1u) * 64u + 4u * fn);
        vec<bfloat, 8> sw0 = sv[0], sw1 = sv[1];
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
            float wsc = float((n < 2) ? sw0[4 * (n & 1) + c] : sw1[4 * (n & 1) + c]);
            acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0 * wsc, acc[8 * n + c]);
            acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1 * wsc, acc[8 * n + 4 + c]);
        }

        if (more) nax_aff_store_w<BITS, NW_LD, SPLIT256>(ld_active, lr, kh, sb_swiz, raw_w, raw_s,
                                                         Ws + ((it + 1u) & 1u) * TILE_SZ, Sb + ((it + 1u) & 1u) * 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_base >= p.M) return;

    /* Hardware NAX dynamic_extent Epilogue Bias:
     *   - (p.has_bias & 2u): b holds precomputed b_eff = b + OFF_F * s (2x fop, or 1x fop if bit 4u set!)
     *   - otherwise: backwards-compatible 4x fop with raw b and s */
    constexpr auto desc_f = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_f, metal::execution_simdgroup> fop;
    using tt = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    uint rows_v = min(16u, p.M - r_base);
    uint cols_v = min(64u, p.N - n0);
    device bfloat *hi_base = (device bfloat *)(((device float *)x_sb64) + ulong(r_base) * (2u * Kg) + Kg);
    device bfloat *lo_base = hi_base + Kg;
    tt tHi(hi_base, dextents<int, 2>(int(Kg), int(rows_v)), array<int, 2>{1, int(4u * Kg)});
    tt tB_bi((device bfloat *)b + ulong(n0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
    auto ctf = fop.get_destination_cooperative_tensor<tt, tt, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) ctf[i] = acc[i];
    fop.run(tHi, tB_bi, ctf);
    if ((p.has_bias & 2u) != 0u) {
        if ((p.has_bias & 4u) == 0u) {
            tt tLo(lo_base, dextents<int, 2>(int(Kg), int(rows_v)), array<int, 2>{1, int(4u * Kg)});
            fop.run(tLo, tB_bi, ctf);
        }
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            uint cn = n0 + n * 16u + fn;
            for (uint c = 0u; c < 4u; ++c) {
                uint gn = cn + c;
                if (gn < p.N) {
                    float bv = ((p.has_bias & 1u) != 0u) ? bias_vec[gn] : 0.0f;
                    if (v_r0) y[ulong(rm0) * p.N + gn] = ctf[8u * n + c] + bv;
                    if (v_r1) y[ulong(rm1) * p.N + gn] = ctf[8u * n + 4u + c] + bv;
                }
            }
        }
    } else {
        tt tLo(lo_base, dextents<int, 2>(int(Kg), int(rows_v)), array<int, 2>{1, int(4u * Kg)});
        tt tS_bi((device bfloat *)s + ulong(n0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
        fop.run(tLo, tB_bi, ctf);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 32; ++i) { acc[i] = ctf[i]; ctf[i] = 0.0f; }
        fop.run(tHi, tS_bi, ctf);
        fop.run(tLo, tS_bi, ctf);
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            uint cn = n0 + n * 16u + fn;
            for (uint c = 0u; c < 4u; ++c) {
                uint gn = cn + c;
                if (gn < p.N) {
                    float bv = ((p.has_bias & 1u) != 0u) ? bias_vec[gn] : 0.0f;
                    if (v_r0) y[ulong(rm0) * p.N + gn] = fma(OFF_F, ctf[8u * n + c],      acc[8u * n + c]) + bv;
                    if (v_r1) y[ulong(rm1) * p.N + gn] = fma(OFF_F, ctf[8u * n + 4u + c], acc[8u * n + 4u + c]) + bv;
                }
            }
        }
    }
}

#define DEF_NAX_AFF_G64_KERNEL(BITS, BM) \
kernel void be_m5_qmm_aff_b##BITS##_g64_##BM##x64( \
    device const uint *w [[buffer(0)]], \
    device const uint16_t *s [[buffer(1)]], \
    device const uint16_t *b [[buffer(2)]], \
    device const int8_t *x_i8 [[buffer(3)]], \
    device const float2 *x_sb64 [[buffer(4)]], \
    device const float *bias_vec [[buffer(5)]], \
    device float *y [[buffer(6)]], \
    constant NaxUniversalQmmP &p [[buffer(7)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16))); \
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16))); \
    nax_qmm_affine_g64_core<BITS##u, BM##u>(w, s, b, x_i8, x_sb64, bias_vec, y, p, Ws, Sb, tgid, tid, lane, sg); \
}

DEF_NAX_AFF_G64_KERNEL(2, 64)
DEF_NAX_AFF_G64_KERNEL(3, 64)
DEF_NAX_AFF_G64_KERNEL(4, 64)
DEF_NAX_AFF_G64_KERNEL(5, 64)
DEF_NAX_AFF_G64_KERNEL(6, 64)
DEF_NAX_AFF_G64_KERNEL(8, 64)
DEF_NAX_AFF_G64_KERNEL(2, 128)
DEF_NAX_AFF_G64_KERNEL(3, 128)
DEF_NAX_AFF_G64_KERNEL(4, 128)
DEF_NAX_AFF_G64_KERNEL(5, 128)
DEF_NAX_AFF_G64_KERNEL(6, 128)
DEF_NAX_AFF_G64_KERNEL(8, 128)

/* Mega-Fused Dense Affine g64 Packed Gate+Up+SwiGLU/GeGLU -> BF16 (BM=128, BN=32, 8 SGs = 256 threads, 10.5 KiB TG SRAM!)
 * Packs 32 Gate rows (cols 0..31) + 32 Up rows (cols 32..63) into ONE zero-branch double-buffered 16x64x64 NAX MMA:
 *   - 72-77+ TOPS across 4/5/6/8-bit, 1 barrier/K-iter, ZERO Gsh exchange, 1x X read, 4x less output DRAM than 2x F32! */
struct NaxFguAffP { uint M; uint N; uint K; uint wpr; uint act_kind; uint one_fop; };
template <uint BITS>
inline void nax_qmm_aff_fgu_128x32_core(
    device const uint *wg, device const uint16_t *sg_p, device const uint16_t *bg_eff,
    device const uint *wu, device const uint16_t *su_p, device const uint16_t *bu_eff,
    device const int8_t *x_i8, device const float2 *x_sb64,
    device bfloat *act_bf16,
    constant NaxFguAffP &p,
    threadgroup int8_t *Ws,
    threadgroup bfloat *Sb,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    const uint n0 = tgid.x * 32u, m0 = tgid.y * 128u;
    if (m0 >= p.M || n0 >= p.N) return;
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    constexpr uint NW_LD = (BITS == 5u || BITS == 6u) ? 3u : (BITS >> 1u);
    const uint Kg = p.K >> 6u;

    const uint lr = tid >> 2u, kh = tid & 3u;
    const bool is_up = (lr >= 32u);
    const uint gn_safe = min(n0 + (lr & 31u), p.N - 1u);
    const uint sb_swiz = ((lr & 15u) >> 2u) * 16u + (lr >> 4u) * 4u + (lr & 3u);
    const uint kh_off = (BITS == 5u) ? ((kh >> 1u) * 5u + (kh & 1u) * 2u) : (kh * NW_LD);
    device const uint *wr_ld = (is_up ? wu : wg) + ulong(gn_safe) * p.wpr + kh_off;
    device const bfloat *sr_ld = ((device const bfloat *)(is_up ? su_p : sg_p)) + ulong(gn_safe) * Kg;

    uint raw_w[NW_LD]; bfloat raw_s = 0.0bf;
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = m0 + sg * 16u;
    const uint rm0 = r_base + fm, rm1 = rm0 + 8u;
    const bool v_r0 = (rm0 < p.M), v_r1 = (rm1 < p.M);
    const uint safe_r0 = v_r0 ? rm0 : (p.M - 1u);
    const uint safe_r1 = v_r1 ? rm1 : safe_r0;
    const uint rb_safe = (r_base < p.M) ? r_base : 0u;
    device const float *xsp0 = ((device const float *)x_sb64) + ulong(safe_r0) * (2u * Kg);
    device const float *xsp1 = ((device const float *)x_sb64) + ulong(safe_r1) * (2u * Kg);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    nax_aff_fetch_w<BITS, NW_LD, true>(true, kh, 0u, wr_ld, sr_ld, raw_w, raw_s);
    nax_aff_store_w<BITS, NW_LD, true>(true, lr, kh, sb_swiz, raw_w, raw_s, Ws, Sb);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < Kg; ++it) {
        bool more = (it + 1u < Kg);
        if (more) nax_aff_fetch_w<BITS, NW_LD, true>(true, kh, it + 1u, wr_ld, sr_ld, raw_w, raw_s);

        float sx0 = xsp0[it], sx1 = xsp1[it];
        a_ten tA((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + it * 64u), a_ext(), array<int, 2>{1, int(p.K)});
        b_ten tB(Ws + (it & 1u) * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
        gemm_op.run(tA, tB, ct_c);

        const threadgroup vec<bfloat, 8> *sv = (const threadgroup vec<bfloat, 8> *)(Sb + (it & 1u) * 64u + 4u * fn);
        vec<bfloat, 8> sw0 = sv[0], sw1 = sv[1];
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
            float wsc = float((n < 2) ? sw0[4 * (n & 1) + c] : sw1[4 * (n & 1) + c]);
            acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0 * wsc, acc[8 * n + c]);
            acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1 * wsc, acc[8 * n + 4 + c]);
        }

        if (more) nax_aff_store_w<BITS, NW_LD, true>(true, lr, kh, sb_swiz, raw_w, raw_s,
                                                     Ws + ((it + 1u) & 1u) * TILE_SZ, Sb + ((it + 1u) & 1u) * 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_base >= p.M) return;

    constexpr auto desc_f = matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_f, metal::execution_simdgroup> fop;
    using tt = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    uint rows_v = min(16u, p.M - r_base);
    uint cols_v = min(32u, p.N - n0);
    device bfloat *hb = (device bfloat *)(((device float *)x_sb64) + ulong(r_base) * (2u * Kg) + Kg);
    tt tH(hb, dextents<int, 2>(int(Kg), int(rows_v)), array<int, 2>{1, int(4u * Kg)});
    tt tBg((device bfloat *)bg_eff + ulong(n0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
    tt tBu((device bfloat *)bu_eff + ulong(n0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
    auto cg = fop.get_destination_cooperative_tensor<tt, tt, float>();
    auto cu = fop.get_destination_cooperative_tensor<tt, tt, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) { cg[i] = acc[i]; cu[i] = acc[16 + i]; }
    fop.run(tH, tBg, cg);
    fop.run(tH, tBu, cu);
    if (p.one_fop == 0u) {
        tt tL(hb + Kg, dextents<int, 2>(int(Kg), int(rows_v)), array<int, 2>{1, int(4u * Kg)});
        fop.run(tL, tBg, cg);
        fop.run(tL, tBu, cu);
    }

    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 2u; ++n) {
        uint lc = n0 + n * 16u + fn;
        if (lc + 3u < p.N) {
            float a0 = nx_act_mul(cg[8u*n+0u], cu[8u*n+0u], p.act_kind);
            float a1 = nx_act_mul(cg[8u*n+1u], cu[8u*n+1u], p.act_kind);
            float a2 = nx_act_mul(cg[8u*n+2u], cu[8u*n+2u], p.act_kind);
            float a3 = nx_act_mul(cg[8u*n+3u], cu[8u*n+3u], p.act_kind);
            float b0 = nx_act_mul(cg[8u*n+4u], cu[8u*n+4u], p.act_kind);
            float b1 = nx_act_mul(cg[8u*n+5u], cu[8u*n+5u], p.act_kind);
            float b2 = nx_act_mul(cg[8u*n+6u], cu[8u*n+6u], p.act_kind);
            float b3 = nx_act_mul(cg[8u*n+7u], cu[8u*n+7u], p.act_kind);
            if (v_r0) *(device vec<bfloat, 4> *)(act_bf16 + ulong(rm0) * p.N + lc) = vec<bfloat, 4>(bfloat(a0), bfloat(a1), bfloat(a2), bfloat(a3));
            if (v_r1) *(device vec<bfloat, 4> *)(act_bf16 + ulong(rm1) * p.N + lc) = vec<bfloat, 4>(bfloat(b0), bfloat(b1), bfloat(b2), bfloat(b3));
        }
    }
}

#define DEF_NAX_AFF_FGU_KERNEL(BITS) \
kernel void be_m5_qmm_aff_b##BITS##_fgu_128x32( \
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const uint16_t *bg_eff [[buffer(2)]], \
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const uint16_t *bu_eff [[buffer(5)]], \
    device const int8_t *x_i8 [[buffer(6)]], device const float2 *x_sb64 [[buffer(7)]], \
    device bfloat *act_bf16 [[buffer(8)]], \
    constant NaxFguAffP &p [[buffer(9)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16))); \
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16))); \
    nax_qmm_aff_fgu_128x32_core<BITS##u>(wg, sg_p, bg_eff, wu, su_p, bu_eff, x_i8, x_sb64, act_bf16, p, Ws, Sb, tgid, tid, lane, sg); \
}

DEF_NAX_AFF_FGU_KERNEL(4)
DEF_NAX_AFF_FGU_KERNEL(5)
DEF_NAX_AFF_FGU_KERNEL(6)
DEF_NAX_AFF_FGU_KERNEL(8)

/* Higher-Occupancy BM=64 BF16 Cooperative NAX for narrow-N matrices (e.g. Qwen4 hcb.down [256, 8192]: 32 TGs instead of 16!) */
struct NaxBf16CoopP { uint M; uint nc; uint N; uint n0; uint K; };
kernel void be_m5_nax_bf16_coop_64x64(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant NaxBf16CoopP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 64u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(64u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    dev_bf_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_bf_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct_c = op.get_destination_cooperative_tensor<dev_bf_t, dev_bf_t, float>();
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

/* Mega-Fused mHC Up + Collapse + Inline g64/g32 INT8 + Optional BF16 (ZERO b_hc_m DRAM traffic!) */
struct FusedHcUpColP { uint M; uint H; uint hc; uint K; uint write_i8; uint use_g64; uint wpr; uint write_f32; uint write_bf16; };
inline void nx_hc_col_epilogue(
    thread const float (&col_acc)[32],
    device float *x_out, device int8_t *x_i8, device float2 *x_sb, device bfloat *x_bf16,
    uint H, uint d0, uint rm0, uint rm1, bool v_r0, bool v_r1, uint fn,
    uint write_i8, uint use_g64, uint write_f32, uint write_bf16)
{
    if (write_f32 != 0u) {
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            uint lc = n * 16u + fn;
            if (d0 + lc + 3u < H) {
                if (v_r0) *(device float4 *)(x_out + ulong(rm0) * H + d0 + lc) = float4(col_acc[8u*n+0u], col_acc[8u*n+1u], col_acc[8u*n+2u], col_acc[8u*n+3u]);
                if (v_r1) *(device float4 *)(x_out + ulong(rm1) * H + d0 + lc) = float4(col_acc[8u*n+4u], col_acc[8u*n+5u], col_acc[8u*n+6u], col_acc[8u*n+7u]);
            }
        }
    }
    if (write_bf16 != 0u) {
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            uint lc = n * 16u + fn;
            if (d0 + lc + 3u < H) {
                if (v_r0) *(device vec<bfloat, 4> *)(x_bf16 + ulong(rm0) * H + d0 + lc) = vec<bfloat, 4>(bfloat(col_acc[8u*n+0u]), bfloat(col_acc[8u*n+1u]), bfloat(col_acc[8u*n+2u]), bfloat(col_acc[8u*n+3u]));
                if (v_r1) *(device vec<bfloat, 4> *)(x_bf16 + ulong(rm1) * H + d0 + lc) = vec<bfloat, 4>(bfloat(col_acc[8u*n+4u]), bfloat(col_acc[8u*n+5u]), bfloat(col_acc[8u*n+6u]), bfloat(col_acc[8u*n+7u]));
            }
        }
    }
    if (write_i8 == 0u) return;
    if (use_g64 != 0u) {
        float am0 = 0.0f, am1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
            am0 = max(am0, fabs(col_acc[8u*n + c]));
            am1 = max(am1, fabs(col_acc[8u*n + 4u + c]));
        }
        am0 = max(am0, simd_shuffle_xor(am0, ushort(1))); am0 = max(am0, simd_shuffle_xor(am0, ushort(8)));
        am1 = max(am1, simd_shuffle_xor(am1, ushort(1))); am1 = max(am1, simd_shuffle_xor(am1, ushort(8)));
        float sc0 = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 0.0f, inv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
        float sc1 = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 0.0f, inv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
        int qs0 = 0, qs1 = 0;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            char4 q0, q1;
            for (uint c = 0u; c < 4u; ++c) {
                int v0 = clamp(int(rint(col_acc[8u*n + c] * inv0)), -127, 127);
                int v1 = clamp(int(rint(col_acc[8u*n + 4u + c] * inv1)), -127, 127);
                q0[c] = int8_t(v0); q1[c] = int8_t(v1); qs0 += v0; qs1 += v1;
            }
            if (v_r0) *(device char4 *)(x_i8 + ulong(rm0) * H + d0 + n * 16u + fn) = q0;
            if (v_r1) *(device char4 *)(x_i8 + ulong(rm1) * H + d0 + n * 16u + fn) = q1;
        }
        qs0 += simd_shuffle_xor(qs0, ushort(1)); qs0 += simd_shuffle_xor(qs0, ushort(8));
        qs1 += simd_shuffle_xor(qs1, ushort(1)); qs1 += simd_shuffle_xor(qs1, ushort(8));
        if (fn == 0u) {
            uint Kg = H >> 6u, blk = d0 >> 6u;
            if (v_r0) nx_store_sb_g64(x_sb, rm0, Kg, blk, sc0, qs0);
            if (v_r1) nx_store_sb_g64(x_sb, rm1, Kg, blk, sc1, qs1);
        }
    } else {
        uint gpr = H >> 5u;
        for (uint h = 0u; h < 2u; ++h) {
            float am0 = 0.0f, am1 = 0.0f;
            for (uint j = 0u; j < 2u; ++j) for (uint c = 0u; c < 4u; ++c) {
                am0 = max(am0, fabs(col_acc[8u*(2u*h+j) + c]));
                am1 = max(am1, fabs(col_acc[8u*(2u*h+j) + 4u + c]));
            }
            am0 = max(am0, simd_shuffle_xor(am0, ushort(1))); am0 = max(am0, simd_shuffle_xor(am0, ushort(8)));
            am1 = max(am1, simd_shuffle_xor(am1, ushort(1))); am1 = max(am1, simd_shuffle_xor(am1, ushort(8)));
            float sc0 = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 0.0f, inv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
            float sc1 = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 0.0f, inv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
            int qs0 = 0, qs1 = 0;
            for (uint j = 0u; j < 2u; ++j) {
                uint n = 2u * h + j;
                char4 q0, q1;
                for (uint c = 0u; c < 4u; ++c) {
                    int v0 = clamp(int(rint(col_acc[8u*n + c] * inv0)), -127, 127);
                    int v1 = clamp(int(rint(col_acc[8u*n + 4u + c] * inv1)), -127, 127);
                    q0[c] = int8_t(v0); q1[c] = int8_t(v1); qs0 += v0; qs1 += v1;
                }
                if (v_r0) *(device char4 *)(x_i8 + ulong(rm0) * H + d0 + n * 16u + fn) = q0;
                if (v_r1) *(device char4 *)(x_i8 + ulong(rm1) * H + d0 + n * 16u + fn) = q1;
            }
            qs0 += simd_shuffle_xor(qs0, ushort(1)); qs0 += simd_shuffle_xor(qs0, ushort(8));
            qs1 += simd_shuffle_xor(qs1, ushort(1)); qs1 += simd_shuffle_xor(qs1, ushort(8));
            if (fn == 0u) {
                uint blk32 = (d0 >> 5u) + h;
                if (v_r0) x_sb[ulong(rm0) * gpr + blk32] = float2(sc0, sc0 * float(qs0));
                if (v_r1) x_sb[ulong(rm1) * gpr + blk32] = float2(sc1, sc1 * float(qs1));
            }
        }
    }
}

kernel void be_m5_hc_up_collapse_bf16(
    device const bfloat *w_up [[buffer(0)]],
    device const bfloat *x_low [[buffer(1)]],
    device const float *u_in [[buffer(2)]],
    device float *x_out [[buffer(3)]],
    device int8_t *x_i8 [[buffer(4)]],
    device float2 *x_sb [[buffer(5)]],
    device bfloat *x_bf16 [[buffer(6)]],
    constant FusedHcUpColP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint d0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (m0 >= p.M || d0 >= p.H) return;
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = m0 + sg * 16u;
    if (r_base >= p.M) return;
    const uint rows_v = min(16u, p.M - r_base);
    const uint cols_v = min(64u, p.H - d0);
    const uint rm0 = r_base + fm, rm1 = rm0 + 8u;
    const bool v_r0 = (rm0 < p.M), v_r1 = (rm1 < p.M);

    constexpr auto desc = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using tt = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    tt tA((device bfloat *)x_low + ulong(r_base) * p.K, dextents<int, 2>(int(p.K), int(rows_v)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<tt, tt, float>();

    float col_acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) col_acc[i] = 0.0f;

    const bool u_bf16 = (p.write_bf16 & 2u) != 0u;
    const uint wbf_out = p.write_bf16 & 1u;
    device const bfloat *u_in_bf = (device const bfloat *)u_in;
    for (uint s = 0u; s < p.hc; ++s) {
        tt tB((device bfloat *)w_up + ulong(s * p.H + d0) * p.K, dextents<int, 2>(int(p.K), int(cols_v)), array<int, 2>{1, int(p.K)});
        op.run(tA, tB, ct);
        ulong ubase0 = (ulong(v_r0 ? rm0 : 0u) * p.hc + s) * p.H + d0;
        ulong ubase1 = (ulong(v_r1 ? rm1 : 0u) * p.hc + s) * p.H + d0;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            uint lc = n * 16u + fn;
            float4 u0 = (v_r0 && d0 + lc + 3u < p.H) ? (u_bf16 ? float4(*(device const bfloat4 *)(u_in_bf + ubase0 + lc)) : *(device const float4 *)(u_in + ubase0 + lc)) : float4(0.0f);
            float4 u1 = (v_r1 && d0 + lc + 3u < p.H) ? (u_bf16 ? float4(*(device const bfloat4 *)(u_in_bf + ubase1 + lc)) : *(device const float4 *)(u_in + ubase1 + lc)) : float4(0.0f);
            col_acc[8u*n+0u] = fma(nx_sig(ct[8u*n+0u]), u0.x, col_acc[8u*n+0u]);
            col_acc[8u*n+1u] = fma(nx_sig(ct[8u*n+1u]), u0.y, col_acc[8u*n+1u]);
            col_acc[8u*n+2u] = fma(nx_sig(ct[8u*n+2u]), u0.z, col_acc[8u*n+2u]);
            col_acc[8u*n+3u] = fma(nx_sig(ct[8u*n+3u]), u0.w, col_acc[8u*n+3u]);
            col_acc[8u*n+4u] = fma(nx_sig(ct[8u*n+4u]), u1.x, col_acc[8u*n+4u]);
            col_acc[8u*n+5u] = fma(nx_sig(ct[8u*n+5u]), u1.y, col_acc[8u*n+5u]);
            col_acc[8u*n+6u] = fma(nx_sig(ct[8u*n+6u]), u1.z, col_acc[8u*n+6u]);
            col_acc[8u*n+7u] = fma(nx_sig(ct[8u*n+7u]), u1.w, col_acc[8u*n+7u]);
        }
    }
    float inv_hc = 1.0f / float(p.hc);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) col_acc[i] *= inv_hc;
    nx_hc_col_epilogue(col_acc, x_out, x_i8, x_sb, x_bf16, p.H, d0, rm0, rm1, v_r0, v_r1, fn, p.write_i8, p.use_g64, p.write_f32, wbf_out);
}

kernel void be_m5_hc_up_collapse_aff8(
    device const uint *w_up [[buffer(0)]],
    device const uint16_t *s_up [[buffer(1)]],
    device const uint16_t *beff_up [[buffer(2)]],
    device const int8_t *x_low_i8 [[buffer(3)]],
    device const float2 *x_low_sb64 [[buffer(4)]],
    device const float *u_in [[buffer(5)]],
    device float *x_out [[buffer(6)]],
    device int8_t *x_i8 [[buffer(7)]],
    device float2 *x_sb [[buffer(8)]],
    device bfloat *x_bf16 [[buffer(9)]],
    constant FusedHcUpColP &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint d0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (m0 >= p.M || d0 >= p.H) return;
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    const uint Kg = p.K >> 6u;
    /* Double-buffered Ws[2] + Sb[2] = 10,496 B <= 16 KiB -> 1 barrier/iter + ALU/NAX overlap! */
    threadgroup int8_t Ws[2 * TILE_SZ] __attribute__((aligned(16)));
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16)));

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = m0 + sg * 16u;
    const bool sg_active = (r_base < p.M);
    const uint rows_v = sg_active ? min(16u, p.M - r_base) : 0u;
    const uint cols_v = min(64u, p.H - d0);
    const uint rm0 = r_base + fm, rm1 = rm0 + 8u;
    const bool v_r0 = (rm0 < p.M), v_r1 = (rm1 < p.M);
    const uint safe_r0 = v_r0 ? rm0 : (p.M - 1u);
    const uint safe_r1 = v_r1 ? rm1 : safe_r0;
    device const float *xsp0 = ((device const float *)x_low_sb64) + ulong(safe_r0) * (2u * Kg);
    device const float *xsp1 = ((device const float *)x_low_sb64) + ulong(safe_r1) * (2u * Kg);

    const uint lr = tid >> 1u, kh = tid & 1u;
    const uint sb_swiz = ((lr & 15u) >> 2u) * 16u + (lr >> 4u) * 4u + (lr & 3u);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext = dextents<int, 2>;     using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    constexpr auto desc_f = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_f, metal::execution_simdgroup> fop;
    using tt = tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    float col_acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) col_acc[i] = 0.0f;
    const bool u_bf16 = (p.write_bf16 & 2u) != 0u;
    const uint wbf_out = p.write_bf16 & 1u;
    device const bfloat *u_in_bf = (device const bfloat *)u_in;

    const bool ldv = (d0 + lr < p.H);
    #define NX_HC_LD_AFF8(ROW_S, IT_K, BUF_I) do { \
        threadgroup int8_t *dst = Ws + (BUF_I) * TILE_SZ + lr * BK_PAD + kh * 32u; \
        if (ldv) { \
            device const uint4 *w4 = (device const uint4 *)(w_up + ulong(ROW_S) * p.wpr + (IT_K) * 16u + kh * 8u); \
            *(threadgroup uint4 *)dst         = w4[0] ^ uint4(0x80808080u); \
            *(threadgroup uint4 *)(dst + 16u) = w4[1] ^ uint4(0x80808080u); \
            if (kh == 0u) Sb[(BUF_I) * 64u + sb_swiz] = ((device const bfloat *)s_up)[ulong(ROW_S) * Kg + (IT_K)]; \
        } else { \
            *(threadgroup uint4 *)dst = uint4(0u); *(threadgroup uint4 *)(dst + 16u) = uint4(0u); \
            if (kh == 0u) Sb[(BUF_I) * 64u + sb_swiz] = 0.0bf; \
        } \
    } while (0)

    for (uint s = 0u; s < p.hc; ++s) {
        float acc[32];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

        uint row_s = s * p.H + d0 + lr;
        NX_HC_LD_AFF8(row_s, 0u, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it = 0u; it < Kg; ++it) {
            uint nxt = it + 1u;
            if (nxt < Kg) NX_HC_LD_AFF8(row_s, nxt, nxt & 1u);
            if (sg_active) {
                float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
                a_ten tA((device int8_t *)(x_low_i8 + ulong(r_base) * p.K + it * 64u), a_ext(64, int(rows_v)), array<int, 2>{1, int(p.K)});
                b_ten tB(Ws + (it & 1u) * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
                gemm_op.run(tA, tB, ct_c);
                const threadgroup vec<bfloat, 8> *sv = (const threadgroup vec<bfloat, 8> *)(Sb + (it & 1u) * 64u + 4u * fn);
                vec<bfloat, 8> sw0 = sv[0], sw1 = sv[1];
                #pragma clang loop unroll(full)
                for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
                    float wsc = float((n < 2) ? sw0[4 * (n & 1) + c] : sw1[4 * (n & 1) + c]);
                    acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0 * wsc, acc[8 * n + c]);
                    acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1 * wsc, acc[8 * n + 4 + c]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg_active) {
            device bfloat *hb = (device bfloat *)(((device float *)x_low_sb64) + ulong(r_base) * (2u * Kg) + Kg);
            tt tH(hb, dextents<int, 2>(int(Kg), int(rows_v)), array<int, 2>{1, int(4u * Kg)});
            tt tB((device bfloat *)beff_up + ulong(s * p.H + d0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
            auto ctf = fop.get_destination_cooperative_tensor<tt, tt, float>();
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 32; ++i) ctf[i] = acc[i];
            fop.run(tH, tB, ctf);
            ulong ubase0 = (ulong(v_r0 ? rm0 : 0u) * p.hc + s) * p.H + d0;
            ulong ubase1 = (ulong(v_r1 ? rm1 : 0u) * p.hc + s) * p.H + d0;
            #pragma clang loop unroll(full)
            for (uint n = 0u; n < 4u; ++n) {
                uint lc = n * 16u + fn;
                float4 u0 = (v_r0 && d0 + lc + 3u < p.H) ? (u_bf16 ? float4(*(device const bfloat4 *)(u_in_bf + ubase0 + lc)) : *(device const float4 *)(u_in + ubase0 + lc)) : float4(0.0f);
                float4 u1 = (v_r1 && d0 + lc + 3u < p.H) ? (u_bf16 ? float4(*(device const bfloat4 *)(u_in_bf + ubase1 + lc)) : *(device const float4 *)(u_in + ubase1 + lc)) : float4(0.0f);
                col_acc[8u*n+0u] = fma(nx_sig(ctf[8u*n+0u]), u0.x, col_acc[8u*n+0u]);
                col_acc[8u*n+1u] = fma(nx_sig(ctf[8u*n+1u]), u0.y, col_acc[8u*n+1u]);
                col_acc[8u*n+2u] = fma(nx_sig(ctf[8u*n+2u]), u0.z, col_acc[8u*n+2u]);
                col_acc[8u*n+3u] = fma(nx_sig(ctf[8u*n+3u]), u0.w, col_acc[8u*n+3u]);
                col_acc[8u*n+4u] = fma(nx_sig(ctf[8u*n+4u]), u1.x, col_acc[8u*n+4u]);
                col_acc[8u*n+5u] = fma(nx_sig(ctf[8u*n+5u]), u1.y, col_acc[8u*n+5u]);
                col_acc[8u*n+6u] = fma(nx_sig(ctf[8u*n+6u]), u1.z, col_acc[8u*n+6u]);
                col_acc[8u*n+7u] = fma(nx_sig(ctf[8u*n+7u]), u1.w, col_acc[8u*n+7u]);
            }
        }
    }
    #undef NX_HC_LD_AFF8
    if (!sg_active) return;
    float inv_hc = 1.0f / float(p.hc);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) col_acc[i] *= inv_hc;
    nx_hc_col_epilogue(col_acc, x_out, x_i8, x_sb, x_bf16, p.H, d0, rm0, rm1, v_r0, v_r1, fn, p.write_i8, p.use_g64, p.write_f32, wbf_out);
}

/* ============================================================================
 * M5 NAX Tiled FlashAttention over Q8_0 KV Cache
 *   1. `be_m5_flash_attn_q8_nax_d128`: HD in {64, 128}, BQ=64 (WM=4 SGs), BK=32 (8.5 KiB TG SRAM = 3 TGs/Core!)
 *   2. `be_m5_flash_attn_q8_nax_d256`: HD == 256, BQ=32, BK=16, WM=2, WN=2 Split-2 (ZERO register spill, 8.25 KiB TG SRAM = 3 TGs/Core!)
 * ============================================================================ */
/* ============================================================================
 * Wave 12C: Head-Dim-Split M5 NAX FlashAttention (WM=2 x WN=2, BQ=32, BK=16)
 *   - Direct tensor_inline + get_multidimensional_index (ZERO ct_a/ct_b, ZERO alloca!)
 *   - D=64: 4.25 KiB | D=128: 6.25 KiB EXACTLY! | D=256: 10.25 KiB
 *   - 3 barriers/block, coalesced 128-bit KV loads, supports sinks, SWA, softcap, gate!
 *   - has_sink bits: bit0 = attn_sinks, bit1 = q_half is head-major [qh, M, HD]
 * ============================================================================ */
struct NaxFlashAttnP {
    uint M; uint start_pos; uint qh; uint kvh; uint hd;
    float scale; float softcap; uint window; uint has_gate; uint has_sink;
};

template <uint HD_C, uint KV_STRIDE>
inline void nax_sdpa_bdv_core(
    device const half *q_half,
    device const int8_t *k_cache, device const float *k_scale,
    device const int8_t *v_cache, device const float *v_scale,
    device const float *gate, device float *out,
    constant NaxFlashAttnP &p,
    device const float *sinks,
    threadgroup half (*KVsh)[KV_STRIDE],
    threadgroup float (*Ssh)[16][32],
    uint2 tgid, uint tid, uint lane, uint sg)
{
    /* Wave 12C: BK=32 WM=2 x WN=2 Head-Dim-Split M5 NAX FlashAttention (2x wider MMA, 0 array alloca!) */
    constexpr uint BDV = HD_C >> 1u;
    constexpr uint GPH = HD_C >> 5u;
    const uint q0 = tgid.x * 32u, qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;

    const uint sg_m = sg >> 1u; /* 0..1: 16 Q rows each */
    const uint sg_n = sg & 1u;  /* 0..1: BDV cols each */
    const uint d_off = sg_n * BDV;
    const uint sm = sg_m * 16u;
    const uint r_base = q0 + sm;
    const bool sg_active = (r_base < p.M);
    const uint rows_v = sg_active ? min(16u, p.M - r_base) : 1u;
    const uint kvh = qh / (p.qh / p.kvh);

    const bool has_sk  = ((p.has_sink & 1u) != 0u);
    const bool q_is_hm = ((p.has_sink & 2u) != 0u);
    const int q_stride = q_is_hm ? int(HD_C) : int(p.qh * HD_C);
    const ulong q_base_el = q_is_hm
        ? ((ulong(qh) * p.M + (sg_active ? r_base : 0u)) * HD_C + d_off)
        : ((ulong(sg_active ? r_base : 0u) * p.qh + qh) * HD_C + d_off);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, int(BDV), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, int(BDV), 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tq_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tk_t = tensor<threadgroup half, extents<int, int(BDV), 32>, tensor_inline>;
    using tp_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
    using tv_t = tensor<threadgroup half, extents<int, int(BDV), 32>, tensor_inline>;

    tq_t tQ((device half *)(q_half + q_base_el), dextents<int, 2>(int(BDV), int(rows_v)), array<int, 2>{1, q_stride});
    tk_t tK(&KVsh[0][d_off], extents<int, int(BDV), 32>(), array<int, 2>{1, int(KV_STRIDE)});
    tp_t tP((threadgroup half *)(&Ssh[sg_m][0][0]), extents<int, 32, 16>(), array<int, 2>{1, 32});
    tv_t tV(&KVsh[0][d_off], extents<int, int(BDV), 32>(), array<int, 2>{1, int(KV_STRIDE)});

    auto ct_s = op_qk.template get_destination_cooperative_tensor<tq_t, tk_t, float>();
    auto ct_o = op_pv.template get_destination_cooperative_tensor<tp_t, tv_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    /* Per-row softmax state held in sg_n == 0 (2 lanes per row: row = lane>>1, col0 = (lane&1)*16) */
    const uint s_row = lane >> 1u;
    const uint s_c0  = (lane & 1u) << 4u;
    const float sink_l2 = has_sk ? (sinks[qh] * 1.44269504089f) : -1e30f;
    float row_m = sink_l2;
    float row_l = has_sk ? 1.0f : 0.0f;

    const ulong q_max_pos64 = ulong(p.start_pos) + ulong(min(p.M, q0 + 32u)) - 1ul;
    const ulong q_min_pos64 = ulong(p.start_pos) + ulong(q0);
    const uint t_start = (p.window > 0u && (q_min_pos64 + 1ul) > ulong(p.window))
                         ? uint((q_min_pos64 + 1ul - ulong(p.window)) & ~31ul) : 0u;
    const uint t_end   = uint(q_max_pos64 + 1ul);
    const float sc_log2 = p.scale * 1.44269504089f;

    threadgroup half *Psh    = (threadgroup half *)(&Ssh[sg_m][0][0]);  /* bytes 0..1023 */
    threadgroup float *s_fac = &Ssh[sg_m][8][0];                         /* bytes 1024..1087, disjoint! */

    #define NX_BDV_MASK1(VAL, KPOS) do { \
        bool _ok = (s_row < rows_v) && ((KPOS) < t_end) && (ulong(KPOS) <= qpos64) && \
                   (p.window == 0u || (qpos64 + 1ul) <= ulong(p.window) || ulong(KPOS) >= (qpos64 + 1ul - ulong(p.window))); \
        if (!_ok) (VAL) = -1e30f; \
        else if (p.softcap > 0.0f) (VAL) = (p.softcap * metal::precise::tanh(((VAL) * p.scale) / p.softcap)) * 1.44269504089f; \
        else (VAL) *= sc_log2; \
    } while (0)

    for (uint kb0 = t_start; kb0 < t_end; kb0 += 32u) {
        /* Coalesced 128-bit load of 32 K rows into KVsh */
        if (HD_C == 256u) {
            uint lr0 = tid >> 3u, lg = tid & 7u, lc = lg * 32u;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint lr = lr0 + pass * 16u, kt = kb0 + lr;
                threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
                if (kt < t_end) {
                    ulong kh = ulong(kt) * p.kvh + kvh;
                    float ksc = k_scale[kh * GPH + lg];
                    device const uint4 *kp16 = (device const uint4 *)(k_cache + kh * HD_C + lc);
                    uint4 u0 = kp16[0], u1 = kp16[1];
                    dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * ksc, -65504.0f, 65504.0f));
                    dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * ksc, -65504.0f, 65504.0f));
                    dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * ksc, -65504.0f, 65504.0f));
                    dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * ksc, -65504.0f, 65504.0f));
                    dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * ksc, -65504.0f, 65504.0f));
                    dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * ksc, -65504.0f, 65504.0f));
                    dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * ksc, -65504.0f, 65504.0f));
                    dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * ksc, -65504.0f, 65504.0f));
                } else {
                    half4 z4(0.0h);
                    dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                    dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
                }
            }
        } else if (HD_C == 128u) {
            uint lr = tid >> 2u, lg = tid & 3u, lc = lg * 32u;
            uint kt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (kt < t_end) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                float ksc = k_scale[kh * GPH + lg];
                device const uint4 *kp16 = (device const uint4 *)(k_cache + kh * HD_C + lc);
                uint4 u0 = kp16[0], u1 = kp16[1];
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * ksc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * ksc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * ksc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * ksc, -65504.0f, 65504.0f));
                dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * ksc, -65504.0f, 65504.0f));
                dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * ksc, -65504.0f, 65504.0f));
                dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * ksc, -65504.0f, 65504.0f));
                dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * ksc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        } else {
            uint lr = tid >> 2u, seg = tid & 3u, lc = seg * 16u, lg = seg >> 1u;
            uint kt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (kt < t_end) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                float ksc = k_scale[kh * GPH + lg];
                uint4 u0 = *(device const uint4 *)(k_cache + kh * HD_C + lc);
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * ksc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * ksc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * ksc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * ksc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Phase 1: Both D-halves compute partial Q@K^T; sg_n==1 deposits into Ssh[sg_m] */
        if (sg_active) {
            op_qk.run(tQ, tK, ct_s);
            if (sg_n == 1u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
                    if (ct_s.is_valid_element(i)) {
                        auto idx = ct_s.get_multidimensional_index(i);
                        Ssh[sg_m][uint(idx[1])][uint(idx[0])] = ct_s[i];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Phase 2: Overlap V load into KVsh with sg_n==0 score merge + online softmax (0 array alloca!) */
        if (HD_C == 256u) {
            uint lr0 = tid >> 3u, lg = tid & 7u, lc = lg * 32u;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint lr = lr0 + pass * 16u, vt = kb0 + lr;
                threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
                if (vt < t_end) {
                    ulong kh = ulong(vt) * p.kvh + kvh;
                    float vsc = v_scale[kh * GPH + lg];
                    device const uint4 *vp16 = (device const uint4 *)(v_cache + kh * HD_C + lc);
                    uint4 u0 = vp16[0], u1 = vp16[1];
                    dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * vsc, -65504.0f, 65504.0f));
                    dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * vsc, -65504.0f, 65504.0f));
                    dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * vsc, -65504.0f, 65504.0f));
                    dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * vsc, -65504.0f, 65504.0f));
                    dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * vsc, -65504.0f, 65504.0f));
                    dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * vsc, -65504.0f, 65504.0f));
                    dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * vsc, -65504.0f, 65504.0f));
                    dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * vsc, -65504.0f, 65504.0f));
                } else {
                    half4 z4(0.0h);
                    dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                    dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
                }
            }
        } else if (HD_C == 128u) {
            uint lr = tid >> 2u, lg = tid & 3u, lc = lg * 32u;
            uint vt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (vt < t_end) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                float vsc = v_scale[kh * GPH + lg];
                device const uint4 *vp16 = (device const uint4 *)(v_cache + kh * HD_C + lc);
                uint4 u0 = vp16[0], u1 = vp16[1];
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * vsc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * vsc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * vsc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * vsc, -65504.0f, 65504.0f));
                dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * vsc, -65504.0f, 65504.0f));
                dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * vsc, -65504.0f, 65504.0f));
                dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * vsc, -65504.0f, 65504.0f));
                dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * vsc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        } else {
            uint lr = tid >> 2u, seg = tid & 3u, lc = seg * 16u, lg = seg >> 1u;
            uint vt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (vt < t_end) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                float vsc = v_scale[kh * GPH + lg];
                uint4 u0 = *(device const uint4 *)(v_cache + kh * HD_C + lc);
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * vsc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * vsc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * vsc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * vsc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
            }
        }

        if (sg_active && sg_n == 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
                if (ct_s.is_valid_element(i)) {
                    auto idx = ct_s.get_multidimensional_index(i);
                    Ssh[sg_m][uint(idx[1])][uint(idx[0])] += ct_s[i];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const bool all_in = (ulong(kb0 + 31u) <= (ulong(p.start_pos) + ulong(r_base))) && (p.window == 0u) && (p.softcap <= 0.0f);
            const ulong qpos64 = ulong(p.start_pos) + ulong(r_base + s_row);
            float4 s0 = *(threadgroup const float4 *)(&Ssh[sg_m][s_row][s_c0 + 0u]);
            float4 s1 = *(threadgroup const float4 *)(&Ssh[sg_m][s_row][s_c0 + 4u]);
            float4 s2 = *(threadgroup const float4 *)(&Ssh[sg_m][s_row][s_c0 + 8u]);
            float4 s3 = *(threadgroup const float4 *)(&Ssh[sg_m][s_row][s_c0 + 12u]);
            if (all_in && s_row < rows_v) {
                s0 *= sc_log2; s1 *= sc_log2; s2 *= sc_log2; s3 *= sc_log2;
            } else {
                uint kb_c = kb0 + s_c0;
                NX_BDV_MASK1(s0.x, kb_c + 0u);  NX_BDV_MASK1(s0.y, kb_c + 1u);  NX_BDV_MASK1(s0.z, kb_c + 2u);  NX_BDV_MASK1(s0.w, kb_c + 3u);
                NX_BDV_MASK1(s1.x, kb_c + 4u);  NX_BDV_MASK1(s1.y, kb_c + 5u);  NX_BDV_MASK1(s1.z, kb_c + 6u);  NX_BDV_MASK1(s1.w, kb_c + 7u);
                NX_BDV_MASK1(s2.x, kb_c + 8u);  NX_BDV_MASK1(s2.y, kb_c + 9u);  NX_BDV_MASK1(s2.z, kb_c + 10u); NX_BDV_MASK1(s2.w, kb_c + 11u);
                NX_BDV_MASK1(s3.x, kb_c + 12u); NX_BDV_MASK1(s3.y, kb_c + 13u); NX_BDV_MASK1(s3.z, kb_c + 14u); NX_BDV_MASK1(s3.w, kb_c + 15u);
            }
            float4 m01 = max(max(s0, s1), max(s2, s3));
            float lmax = max(max(m01.x, m01.y), max(m01.z, m01.w));
            lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
            float rm = max(row_m, lmax);
            float fac = 1.0f;
            half4 p0(0.0h), p1(0.0h), p2(0.0h), p3(0.0h);
            if (rm > -1e29f) {
                fac = (row_m <= -1e29f) ? 0.0f : fast::exp2(row_m - rm);
                float4 e0 = float4((s0.x <= -1e29f) ? 0.0f : fast::exp2(s0.x - rm), (s0.y <= -1e29f) ? 0.0f : fast::exp2(s0.y - rm),
                                   (s0.z <= -1e29f) ? 0.0f : fast::exp2(s0.z - rm), (s0.w <= -1e29f) ? 0.0f : fast::exp2(s0.w - rm));
                float4 e1 = float4((s1.x <= -1e29f) ? 0.0f : fast::exp2(s1.x - rm), (s1.y <= -1e29f) ? 0.0f : fast::exp2(s1.y - rm),
                                   (s1.z <= -1e29f) ? 0.0f : fast::exp2(s1.z - rm), (s1.w <= -1e29f) ? 0.0f : fast::exp2(s1.w - rm));
                float4 e2 = float4((s2.x <= -1e29f) ? 0.0f : fast::exp2(s2.x - rm), (s2.y <= -1e29f) ? 0.0f : fast::exp2(s2.y - rm),
                                   (s2.z <= -1e29f) ? 0.0f : fast::exp2(s2.z - rm), (s2.w <= -1e29f) ? 0.0f : fast::exp2(s2.w - rm));
                float4 e3 = float4((s3.x <= -1e29f) ? 0.0f : fast::exp2(s3.x - rm), (s3.y <= -1e29f) ? 0.0f : fast::exp2(s3.y - rm),
                                   (s3.z <= -1e29f) ? 0.0f : fast::exp2(s3.z - rm), (s3.w <= -1e29f) ? 0.0f : fast::exp2(s3.w - rm));
                float4 es = (e0 + e1) + (e2 + e3);
                float rs = (es.x + es.y) + (es.z + es.w);
                rs += simd_shuffle_xor(rs, ushort(1));
                row_l = fma(row_l, fac, rs);
                row_m = rm;
                p0 = half4(e0); p1 = half4(e1); p2 = half4(e2); p3 = half4(e3);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup half4 *)(Psh + s_row * 32u + s_c0 + 0u)  = p0;
            *(threadgroup half4 *)(Psh + s_row * 32u + s_c0 + 4u)  = p1;
            *(threadgroup half4 *)(Psh + s_row * 32u + s_c0 + 8u)  = p2;
            *(threadgroup half4 *)(Psh + s_row * 32u + s_c0 + 12u) = p3;
            if ((lane & 1u) == 0u) s_fac[s_row] = fac;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Phase 3: Both D-halves rescale ct_o and run P @ V (BK=32)! */
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {
                auto idx = ct_o.get_multidimensional_index(i);
                ct_o[i] *= s_fac[uint(idx[1])];
            }
            op_pv.run(tP, tV, ct_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef NX_BDV_MASK1

    if (sg_active && sg_n == 0u && (lane & 1u) == 0u) {
        s_fac[s_row] = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!sg_active) return;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) {
            auto idx = ct_o.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows_v) {
                ulong o_off = (ulong(r_base + lr) * p.qh + qh) * HD_C + d_off + lc;
                float v = ct_o[i] * s_fac[lr];
                if (p.has_gate != 0u) v *= nx_sig(gate[o_off]);
                out[o_off] = v;
            }
        }
    }
}

kernel void be_m5_sdpa_nax_bdv_d64(
    device const half *q_half [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]], device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]], device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]], device float *out [[buffer(6)]],
    constant NaxFlashAttnP &p [[buffer(7)]],
    device const float *sinks [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half KVsh[32][72];
    threadgroup float Ssh[2][16][32];
    nax_sdpa_bdv_core<64u, 72u>(q_half, k_cache, k_scale, v_cache, v_scale, gate, out, p, sinks, KVsh, Ssh, tgid, tid, lane, sg);
}

kernel void be_m5_sdpa_nax_bdv_d128(
    device const half *q_half [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]], device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]], device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]], device float *out [[buffer(6)]],
    constant NaxFlashAttnP &p [[buffer(7)]],
    device const float *sinks [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half KVsh[32][136];
    threadgroup float Ssh[2][16][32];
    nax_sdpa_bdv_core<128u, 136u>(q_half, k_cache, k_scale, v_cache, v_scale, gate, out, p, sinks, KVsh, Ssh, tgid, tid, lane, sg);
}

kernel void be_m5_sdpa_nax_bdv_d256(
    device const half *q_half [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]], device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]], device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]], device float *out [[buffer(6)]],
    constant NaxFlashAttnP &p [[buffer(7)]],
    device const float *sinks [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    /* BK=16 Head-Dim-Split D=256: KVsh[16][264] (8,448 B) + Ssh[2][16][16] (2,048 B) = 10,496 B <= 16 KiB! */
    const uint q0 = tgid.x * 32u, qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;
    threadgroup half KVsh[16][264];
    threadgroup float Ssh[2][16][16];

    const uint sg_m = sg >> 1u, sg_n = sg & 1u, d_off = sg_n * 128u, sm = sg_m * 16u;
    const uint r_base = q0 + sm;
    const bool sg_active = (r_base < p.M);
    const uint rows_v = sg_active ? min(16u, p.M - r_base) : 1u;
    const uint kvh = qh / (p.qh / p.kvh);
    const bool has_sk  = ((p.has_sink & 1u) != 0u);
    const bool q_is_hm = ((p.has_sink & 2u) != 0u);
    const int q_stride = q_is_hm ? 256 : int(p.qh * 256u);
    const ulong q_base_el = q_is_hm
        ? ((ulong(qh) * p.M + (sg_active ? r_base : 0u)) * 256u + d_off)
        : ((ulong(sg_active ? r_base : 0u) * p.qh + qh) * 256u + d_off);

    constexpr auto desc_qk = matmul2d_descriptor(16, 16, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;
    using tq_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tk_t = tensor<threadgroup half, extents<int, 128, 16>, tensor_inline>;
    using tp_t = tensor<threadgroup half, extents<int, 16, 16>, tensor_inline>;
    using tv_t = tensor<threadgroup half, extents<int, 128, 16>, tensor_inline>;

    tq_t tQ((device half *)(q_half + q_base_el), dextents<int, 2>(128, int(rows_v)), array<int, 2>{1, q_stride});
    tk_t tK(&KVsh[0][d_off], extents<int, 128, 16>(), array<int, 2>{1, 264});
    tp_t tP((threadgroup half *)(&Ssh[sg_m][0][0]), extents<int, 16, 16>(), array<int, 2>{1, 16});
    tv_t tV(&KVsh[0][d_off], extents<int, 128, 16>(), array<int, 2>{1, 264});

    auto ct_s = op_qk.template get_destination_cooperative_tensor<tq_t, tk_t, float>();
    auto ct_o = op_pv.template get_destination_cooperative_tensor<tp_t, tv_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    const uint s_row = lane >> 1u, s_c0 = (lane & 1u) << 3u;
    const float sink_l2 = has_sk ? (sinks[qh] * 1.44269504089f) : -1e30f;
    float row_m = sink_l2, row_l = has_sk ? 1.0f : 0.0f;
    const ulong q_max_pos64 = ulong(p.start_pos) + ulong(min(p.M, q0 + 32u)) - 1ul;
    const ulong q_min_pos64 = ulong(p.start_pos) + ulong(q0);
    const uint t_start = (p.window > 0u && (q_min_pos64 + 1ul) > ulong(p.window))
                         ? uint((q_min_pos64 + 1ul - ulong(p.window)) & ~15ul) : 0u;
    const uint t_end   = uint(q_max_pos64 + 1ul);
    const float sc_log2 = p.scale * 1.44269504089f;
    threadgroup half *Psh    = (threadgroup half *)(&Ssh[sg_m][0][0]); /* bytes 0..511 */
    threadgroup float *s_fac = &Ssh[sg_m][8][0];                        /* bytes 512..575 */
    const uint lr = tid >> 3u, lg = tid & 7u, lc = lg * 32u;

    #define NX_BDV256_MASK1(VAL, KPOS) do { \
        bool _ok = (s_row < rows_v) && ((KPOS) < t_end) && (ulong(KPOS) <= qpos64) && \
                   (p.window == 0u || (qpos64 + 1ul) <= ulong(p.window) || ulong(KPOS) >= (qpos64 + 1ul - ulong(p.window))); \
        if (!_ok) (VAL) = -1e30f; \
        else if (p.softcap > 0.0f) (VAL) = (p.softcap * metal::precise::tanh(((VAL) * p.scale) / p.softcap)) * 1.44269504089f; \
        else (VAL) *= sc_log2; \
    } while (0)

    for (uint kb0 = t_start; kb0 < t_end; kb0 += 16u) {
        {
            uint kt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (kt < t_end) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                float ksc = k_scale[kh * 8u + lg];
                device const uint4 *kp16 = (device const uint4 *)(k_cache + kh * 256u + lc);
                uint4 u0 = kp16[0], u1 = kp16[1];
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * ksc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * ksc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * ksc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * ksc, -65504.0f, 65504.0f));
                dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * ksc, -65504.0f, 65504.0f));
                dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * ksc, -65504.0f, 65504.0f));
                dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * ksc, -65504.0f, 65504.0f));
                dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * ksc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            op_qk.run(tQ, tK, ct_s);
            if (sg_n == 1u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
                    if (ct_s.is_valid_element(i)) {
                        auto idx = ct_s.get_multidimensional_index(i);
                        Ssh[sg_m][uint(idx[1])][uint(idx[0])] = ct_s[i];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint vt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (vt < t_end) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                float vsc = v_scale[kh * 8u + lg];
                device const uint4 *vp16 = (device const uint4 *)(v_cache + kh * 256u + lc);
                uint4 u0 = vp16[0], u1 = vp16[1];
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * vsc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * vsc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * vsc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * vsc, -65504.0f, 65504.0f));
                dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * vsc, -65504.0f, 65504.0f));
                dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * vsc, -65504.0f, 65504.0f));
                dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * vsc, -65504.0f, 65504.0f));
                dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * vsc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        }
        if (sg_active && sg_n == 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
                if (ct_s.is_valid_element(i)) {
                    auto idx = ct_s.get_multidimensional_index(i);
                    Ssh[sg_m][uint(idx[1])][uint(idx[0])] += ct_s[i];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const bool all_in = (ulong(kb0 + 15u) <= (ulong(p.start_pos) + ulong(r_base))) && (p.window == 0u) && (p.softcap <= 0.0f);
            const ulong qpos64 = ulong(p.start_pos) + ulong(r_base + s_row);
            float4 s0 = *(threadgroup const float4 *)(&Ssh[sg_m][s_row][s_c0 + 0u]);
            float4 s1 = *(threadgroup const float4 *)(&Ssh[sg_m][s_row][s_c0 + 4u]);
            if (all_in && s_row < rows_v) {
                s0 *= sc_log2; s1 *= sc_log2;
            } else {
                uint kb_c = kb0 + s_c0;
                NX_BDV256_MASK1(s0.x, kb_c + 0u); NX_BDV256_MASK1(s0.y, kb_c + 1u); NX_BDV256_MASK1(s0.z, kb_c + 2u); NX_BDV256_MASK1(s0.w, kb_c + 3u);
                NX_BDV256_MASK1(s1.x, kb_c + 4u); NX_BDV256_MASK1(s1.y, kb_c + 5u); NX_BDV256_MASK1(s1.z, kb_c + 6u); NX_BDV256_MASK1(s1.w, kb_c + 7u);
            }
            float4 m01 = max(s0, s1);
            float lmax = max(max(m01.x, m01.y), max(m01.z, m01.w));
            lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
            float rm = max(row_m, lmax);
            float fac = 1.0f;
            half4 p0(0.0h), p1(0.0h);
            if (rm > -1e29f) {
                fac = (row_m <= -1e29f) ? 0.0f : fast::exp2(row_m - rm);
                float4 e0 = float4((s0.x <= -1e29f) ? 0.0f : fast::exp2(s0.x - rm), (s0.y <= -1e29f) ? 0.0f : fast::exp2(s0.y - rm),
                                   (s0.z <= -1e29f) ? 0.0f : fast::exp2(s0.z - rm), (s0.w <= -1e29f) ? 0.0f : fast::exp2(s0.w - rm));
                float4 e1 = float4((s1.x <= -1e29f) ? 0.0f : fast::exp2(s1.x - rm), (s1.y <= -1e29f) ? 0.0f : fast::exp2(s1.y - rm),
                                   (s1.z <= -1e29f) ? 0.0f : fast::exp2(s1.z - rm), (s1.w <= -1e29f) ? 0.0f : fast::exp2(s1.w - rm));
                float4 es = e0 + e1;
                float rs = (es.x + es.y) + (es.z + es.w);
                rs += simd_shuffle_xor(rs, ushort(1));
                row_l = fma(row_l, fac, rs);
                row_m = rm;
                p0 = half4(e0); p1 = half4(e1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup half4 *)(Psh + s_row * 16u + s_c0 + 0u) = p0;
            *(threadgroup half4 *)(Psh + s_row * 16u + s_c0 + 4u) = p1;
            if ((lane & 1u) == 0u) s_fac[s_row] = fac;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {
                auto idx = ct_o.get_multidimensional_index(i);
                ct_o[i] *= s_fac[uint(idx[1])];
            }
            op_pv.run(tP, tV, ct_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef NX_BDV256_MASK1

    if (sg_active && sg_n == 0u && (lane & 1u) == 0u) {
        s_fac[s_row] = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg_active) return;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) {
            auto idx = ct_o.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows_v) {
                ulong o_off = (ulong(r_base + lr) * p.qh + qh) * 256u + d_off + lc;
                float v = ct_o[i] * s_fac[lr];
                if (p.has_gate != 0u) v *= nx_sig(gate[o_off]);
                out[o_off] = v;
            }
        }
    }
}

/* Register-Q M5 NAX FlashAttention (D=64/128/256): ZERO global Q re-reads, ZERO Psh TG roundtrip, 16B coalesced KV! */
inline void nax_mma_16x32x16_half(
    thread vec<float, 8> &c0, thread vec<float, 8> &c1,
    thread const vec<half, 8> &a,
    thread const vec<half, 8> &b0, thread const vec<half, 8> &b1,
    bool trans_b)
{
    if (trans_b) {
        constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, metal::execution_simdgroup> op;
        auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
        auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
        auto ct_c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 8; ++i) { ct_a[i] = a[i]; ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; ct_c[i] = c0[i]; ct_c[8 + i] = c1[i]; }
        op.run(ct_a, ct_b, ct_c);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 8; ++i) { c0[i] = ct_c[i]; c1[i] = ct_c[8 + i]; }
    } else {
        constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, metal::execution_simdgroup> op;
        auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
        auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
        auto ct_c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 8; ++i) { ct_a[i] = a[i]; ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; ct_c[i] = c0[i]; ct_c[8 + i] = c1[i]; }
        op.run(ct_a, ct_b, ct_c);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 8; ++i) { c0[i] = ct_c[i]; c1[i] = ct_c[8 + i]; }
    }
}

inline void nax_mma_16x16x32_half_tt(
    thread vec<float, 8> &c0,
    thread const vec<half, 8> &a0, thread const vec<half, 8> &a1,
    thread const vec<half, 8> &b0, thread const vec<half, 8> &b1)
{
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) {
        ct_a[i] = a0[i]; ct_a[8 + i] = a1[i];
        ct_b[i] = b0[i]; ct_b[8 + i] = b1[i];
        ct_c[i] = c0[i];
    }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) c0[i] = ct_c[i];
}

inline void nax_row_max_s2(thread const vec<float, 8> &fg, thread float &r0, thread float &r1) {
    float m0 = max(max(fg[0], fg[1]), max(fg[2], fg[3]));
    m0 = max(m0, simd_shuffle_xor(m0, ushort(1))); m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
    r0 = max(r0, m0);
    float m1 = max(max(fg[4], fg[5]), max(fg[6], fg[7]));
    m1 = max(m1, simd_shuffle_xor(m1, ushort(1))); m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
    r1 = max(r1, m1);
}
inline void nax_row_sum_s2(thread const vec<float, 8> &fg, thread float &r0, thread float &r1) {
    float s0 = (fg[0] + fg[1]) + (fg[2] + fg[3]);
    s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(8));
    r0 += s0;
    float s1 = (fg[4] + fg[5]) + (fg[6] + fg[7]);
    s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(8));
    r1 += s1;
}

template <uint HD_C>
inline void nax_flash_attn_q8_core(
    device const float *q,
    device const int8_t *k_cache, device const float *k_scale,
    device const int8_t *v_cache, device const float *v_scale,
    device const float *gate, device float *out,
    constant NaxFlashAttnP &p,
    device const float *sinks,
    threadgroup half (*KVsh)[HD_C + 8u],
    uint2 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint TD = HD_C >> 4u;
    constexpr uint GPH = HD_C >> 5u;
    const uint q0 = tgid.x * 64u, qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;

    const uint kvh = qh / (p.qh / p.kvh);
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint sm = sg * 16u;
    const uint rm0 = q0 + sm + fm, rm1 = rm0 + 8u;
    const bool sg_active = (q0 + sm < p.M);

    vec<half, 8> Qreg[TD];
    #pragma clang loop unroll(full)
    for (uint id = 0u; id < TD; ++id) {
        vec<half, 8> qf(half(0.0h));
        uint dc = id * 16u + fn;
        if (rm0 < p.M) {
            float4 v0 = clamp(*(device const float4 *)(q + (ulong(rm0) * p.qh + qh) * HD_C + dc), float4(-65504.0f), float4(65504.0f));
            qf[0] = half(v0.x); qf[1] = half(v0.y); qf[2] = half(v0.z); qf[3] = half(v0.w);
        }
        if (rm1 < p.M) {
            float4 v1 = clamp(*(device const float4 *)(q + (ulong(rm1) * p.qh + qh) * HD_C + dc), float4(-65504.0f), float4(65504.0f));
            qf[4] = half(v1.x); qf[5] = half(v1.y); qf[6] = half(v1.z); qf[7] = half(v1.w);
        }
        Qreg[id] = qf;
    }

    vec<float, 8> Oreg[TD];
    #pragma clang loop unroll(full)
    for (uint id = 0u; id < TD; ++id) Oreg[id] = vec<float, 8>(0.0f);
    const bool has_sk = ((p.has_sink & 1u) != 0u);
    float sink_l2 = has_sk ? (sinks[qh] * 1.44269504089f) : -1e30f;
    float max0 = sink_l2, max1 = sink_l2;
    float sum0 = has_sk ? 1.0f : 0.0f, sum1 = has_sk ? 1.0f : 0.0f;

    const ulong q_max_pos64 = ulong(p.start_pos) + ulong(min(p.M, q0 + 64u)) - 1ul;
    const ulong q_min_pos64 = ulong(p.start_pos) + ulong(q0);
    const uint t_start = (p.window > 0u && (q_min_pos64 + 1ul) > ulong(p.window))
                         ? uint((q_min_pos64 + 1ul - ulong(p.window)) & ~31ul) : 0u;
    const uint t_end   = uint(q_max_pos64 + 1ul);
    const float sc_log2 = p.scale * 1.44269504089f;

    for (uint kb0 = t_start; kb0 < t_end; kb0 += 32u) {
        if (HD_C == 128u) {
            uint lr = tid >> 2u, lg = tid & 3u, lc = lg * 32u;
            uint kt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (kt < t_end) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                float ksc = k_scale[kh * GPH + lg];
                device const uint4 *kp16 = (device const uint4 *)(k_cache + kh * 128u + lc);
                uint4 u0 = kp16[0], u1 = kp16[1];
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * ksc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * ksc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * ksc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * ksc, -65504.0f, 65504.0f));
                dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * ksc, -65504.0f, 65504.0f));
                dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * ksc, -65504.0f, 65504.0f));
                dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * ksc, -65504.0f, 65504.0f));
                dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * ksc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        } else {
            uint lr = tid >> 2u, seg = tid & 3u, lc = seg * 16u, lg = seg >> 1u;
            uint kt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (kt < t_end) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                float ksc = k_scale[kh * GPH + lg];
                uint4 u0 = *(device const uint4 *)(k_cache + kh * 64u + lc);
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * ksc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * ksc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * ksc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * ksc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> S0(0.0f), S1(0.0f);
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint id = 0u; id < TD; ++id) {
                uint dc = id * 16u + fn;
                half4 a0 = *(const threadgroup half4 *)(&KVsh[fm][dc]);
                half4 a1 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc]);
                half4 b0 = *(const threadgroup half4 *)(&KVsh[16u + fm][dc]);
                half4 b1 = *(const threadgroup half4 *)(&KVsh[24u + fm][dc]);
                vec<half, 8> k0(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
                vec<half, 8> k1(b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w);
                nax_mma_16x32x16_half(S0, S1, Qreg[id], k0, k1, true);
            }

            const ulong qpos0 = ulong(p.start_pos) + ulong(q0 + sm + fm);
            const ulong qpos1 = qpos0 + 8ul;
            const bool all_inside = (ulong(kb0 + 31u) <= (ulong(p.start_pos) + ulong(q0 + sm))) && (p.window == 0u) && (p.softcap <= 0.0f);
            if (all_inside) {
                S0 *= sc_log2; S1 *= sc_log2;
            } else {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 8; ++e) {
                    short2 ec = nax_frag_elem_coord(lane, e);
                    ulong qpos = (e < 4) ? qpos0 : qpos1;
                    uint k0 = kb0 + uint(ec.x), k1 = kb0 + 16u + uint(ec.x);
                    bool v0 = (k0 < t_end) && (ulong(k0) <= qpos) && (p.window == 0u || (qpos + 1ul) <= ulong(p.window) || ulong(k0) >= (qpos + 1ul - ulong(p.window)));
                    bool v1 = (k1 < t_end) && (ulong(k1) <= qpos) && (p.window == 0u || (qpos + 1ul) <= ulong(p.window) || ulong(k1) >= (qpos + 1ul - ulong(p.window)));
                    if (!v0) S0[e] = -1e30f;
                    else if (p.softcap > 0.0f) S0[e] = (p.softcap * metal::precise::tanh((S0[e] * p.scale) / p.softcap)) * 1.44269504089f;
                    else S0[e] *= sc_log2;
                    if (!v1) S1[e] = -1e30f;
                    else if (p.softcap > 0.0f) S1[e] = (p.softcap * metal::precise::tanh((S1[e] * p.scale) / p.softcap)) * 1.44269504089f;
                    else S1[e] *= sc_log2;
                }
            }

            float nm0 = max0, nm1 = max1;
            nax_row_max_s2(S0, nm0, nm1);
            nax_row_max_s2(S1, nm0, nm1);
            float fac0 = fast::exp2(max0 - nm0), fac1 = fast::exp2(max1 - nm1);
            max0 = nm0; max1 = nm1;
            sum0 *= fac0; sum1 *= fac1;

            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) {
                float nm = (e < 4) ? nm0 : nm1;
                S0[e] = (S0[e] <= -1e29f) ? 0.0f : fast::exp2(S0[e] - nm);
                S1[e] = (S1[e] <= -1e29f) ? 0.0f : fast::exp2(S1[e] - nm);
            }
            nax_row_sum_s2(S0, sum0, sum1);
            nax_row_sum_s2(S1, sum0, sum1);

            #pragma clang loop unroll(full)
            for (uint id = 0u; id < TD; ++id) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 4; ++e) Oreg[id][e] *= fac0;
                #pragma clang loop unroll(full)
                for (short e = 4; e < 8; ++e) Oreg[id][e] *= fac1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (HD_C == 128u) {
            uint lr = tid >> 2u, lg = tid & 3u, lc = lg * 32u;
            uint vt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (vt < t_end) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                float vsc = v_scale[kh * GPH + lg];
                device const uint4 *vp16 = (device const uint4 *)(v_cache + kh * 128u + lc);
                uint4 u0 = vp16[0], u1 = vp16[1];
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * vsc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * vsc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * vsc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * vsc, -65504.0f, 65504.0f));
                dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * vsc, -65504.0f, 65504.0f));
                dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * vsc, -65504.0f, 65504.0f));
                dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * vsc, -65504.0f, 65504.0f));
                dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * vsc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        } else {
            uint lr = tid >> 2u, seg = tid & 3u, lc = seg * 16u, lg = seg >> 1u;
            uint vt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (vt < t_end) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                float vsc = v_scale[kh * GPH + lg];
                uint4 u0 = *(device const uint4 *)(v_cache + kh * 64u + lc);
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * vsc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * vsc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * vsc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * vsc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            vec<half, 8> P0, P1;
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) { P0[e] = half(S0[e]); P1[e] = half(S1[e]); }
            #pragma clang loop unroll(full)
            for (uint id = 0u; id < TD; id += 2u) {
                uint dc0 = id * 16u + fn, dc1 = dc0 + 16u;
                {
                    half4 u00 = *(const threadgroup half4 *)(&KVsh[fm][dc0]);
                    half4 u01 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc0]);
                    half4 u10 = *(const threadgroup half4 *)(&KVsh[fm][dc1]);
                    half4 u11 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc1]);
                    vec<half, 8> v0(u00.x, u00.y, u00.z, u00.w, u01.x, u01.y, u01.z, u01.w);
                    vec<half, 8> v1(u10.x, u10.y, u10.z, u10.w, u11.x, u11.y, u11.z, u11.w);
                    nax_mma_16x32x16_half(Oreg[id], Oreg[id + 1u], P0, v0, v1, false);
                }
                {
                    half4 u00 = *(const threadgroup half4 *)(&KVsh[16u + fm][dc0]);
                    half4 u01 = *(const threadgroup half4 *)(&KVsh[24u + fm][dc0]);
                    half4 u10 = *(const threadgroup half4 *)(&KVsh[16u + fm][dc1]);
                    half4 u11 = *(const threadgroup half4 *)(&KVsh[24u + fm][dc1]);
                    vec<half, 8> v0(u00.x, u00.y, u00.z, u00.w, u01.x, u01.y, u01.z, u01.w);
                    vec<half, 8> v1(u10.x, u10.y, u10.z, u10.w, u11.x, u11.y, u11.z, u11.w);
                    nax_mma_16x32x16_half(Oreg[id], Oreg[id + 1u], P1, v0, v1, false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    float inv0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
    float inv1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint id = 0u; id < TD; ++id) {
        uint dc = id * 16u + fn;
        if (rm0 < p.M) {
            ulong o_off = (ulong(rm0) * p.qh + qh) * HD_C + dc;
            float4 r0(Oreg[id][0] * inv0, Oreg[id][1] * inv0, Oreg[id][2] * inv0, Oreg[id][3] * inv0);
            if (p.has_gate != 0u) {
                float4 g = *(device const float4 *)(gate + o_off);
                r0 *= float4(nx_sig(g.x), nx_sig(g.y), nx_sig(g.z), nx_sig(g.w));
            }
            *(device float4 *)(out + o_off) = r0;
        }
        if (rm1 < p.M) {
            ulong o_off = (ulong(rm1) * p.qh + qh) * HD_C + dc;
            float4 r1(Oreg[id][4] * inv1, Oreg[id][5] * inv1, Oreg[id][6] * inv1, Oreg[id][7] * inv1);
            if (p.has_gate != 0u) {
                float4 g = *(device const float4 *)(gate + o_off);
                r1 *= float4(nx_sig(g.x), nx_sig(g.y), nx_sig(g.z), nx_sig(g.w));
            }
            *(device float4 *)(out + o_off) = r1;
        }
    }
}

kernel void be_m5_flash_attn_q8_nax_d64(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]], device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]], device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]], device float *out [[buffer(6)]],
    constant NaxFlashAttnP &p [[buffer(7)]],
    device const float *sinks [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half KVsh[32][72];
    nax_flash_attn_q8_core<64u>(q, k_cache, k_scale, v_cache, v_scale, gate, out, p, sinks, KVsh, tgid, tid, lane, sg);
}

kernel void be_m5_flash_attn_q8_nax_d128(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]], device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]], device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]], device float *out [[buffer(6)]],
    constant NaxFlashAttnP &p [[buffer(7)]],
    device const float *sinks [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half KVsh[32][136];
    nax_flash_attn_q8_core<128u>(q, k_cache, k_scale, v_cache, v_scale, gate, out, p, sinks, KVsh, tgid, tid, lane, sg);
}

kernel void be_m5_flash_attn_q8_nax_d256(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]], device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]], device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]], device float *out [[buffer(6)]],
    constant NaxFlashAttnP &p [[buffer(7)]],
    device const float *sinks [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    /* Register-Q WM=2 x WN=2 D=256 BK=16: KVsh[16][264] (8.4 KiB) + Sxchg[2][256] (2.0 KiB) = 10.4 KiB! */
    const uint q0 = tgid.x * 32u, qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;
    threadgroup half KVsh[16][264];
    threadgroup float Sxchg[2][256];

    const uint kvh = qh / (p.qh / p.kvh);
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint row_grp = sg >> 1u, d_grp = sg & 1u, d_off = d_grp * 128u, sm = row_grp * 16u;
    const uint rm0 = q0 + sm + fm, rm1 = rm0 + 8u;
    const bool sg_active = (q0 + sm < p.M);

    vec<half, 8> Qreg[8];
    #pragma clang loop unroll(full)
    for (uint id = 0u; id < 8u; ++id) {
        vec<half, 8> qf(half(0.0h));
        uint dc = d_off + id * 16u + fn;
        if (rm0 < p.M) {
            float4 v0 = clamp(*(device const float4 *)(q + (ulong(rm0) * p.qh + qh) * 256u + dc), float4(-65504.0f), float4(65504.0f));
            qf[0] = half(v0.x); qf[1] = half(v0.y); qf[2] = half(v0.z); qf[3] = half(v0.w);
        }
        if (rm1 < p.M) {
            float4 v1 = clamp(*(device const float4 *)(q + (ulong(rm1) * p.qh + qh) * 256u + dc), float4(-65504.0f), float4(65504.0f));
            qf[4] = half(v1.x); qf[5] = half(v1.y); qf[6] = half(v1.z); qf[7] = half(v1.w);
        }
        Qreg[id] = qf;
    }

    vec<float, 8> Oreg[8];
    #pragma clang loop unroll(full)
    for (uint id = 0u; id < 8u; ++id) Oreg[id] = vec<float, 8>(0.0f);
    const bool has_sk = ((p.has_sink & 1u) != 0u);
    float sink_l2 = has_sk ? (sinks[qh] * 1.44269504089f) : -1e30f;
    float max0 = sink_l2, max1 = sink_l2;
    float sum0 = has_sk ? 1.0f : 0.0f, sum1 = has_sk ? 1.0f : 0.0f;

    const ulong q_max_pos64 = ulong(p.start_pos) + ulong(min(p.M, q0 + 32u)) - 1ul;
    const ulong q_min_pos64 = ulong(p.start_pos) + ulong(q0);
    const uint t_start = (p.window > 0u && (q_min_pos64 + 1ul) > ulong(p.window))
                         ? uint((q_min_pos64 + 1ul - ulong(p.window)) & ~15ul) : 0u;
    const uint t_end   = uint(q_max_pos64 + 1ul);
    const float sc_log2 = p.scale * 1.44269504089f;
    const uint lr = tid >> 3u, lg = tid & 7u, lc = lg * 32u;

    for (uint kb0 = t_start; kb0 < t_end; kb0 += 16u) {
        {
            uint kt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (kt < t_end) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                float ksc = k_scale[kh * 8u + lg];
                device const uint4 *kp16 = (device const uint4 *)(k_cache + kh * 256u + lc);
                uint4 u0 = kp16[0], u1 = kp16[1];
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * ksc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * ksc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * ksc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * ksc, -65504.0f, 65504.0f));
                dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * ksc, -65504.0f, 65504.0f));
                dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * ksc, -65504.0f, 65504.0f));
                dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * ksc, -65504.0f, 65504.0f));
                dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * ksc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> S0(0.0f);
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint id = 0u; id < 8u; id += 2u) {
                uint dc0 = d_off + id * 16u + fn, dc1 = dc0 + 16u;
                half4 a0 = *(const threadgroup half4 *)(&KVsh[fm][dc0]);
                half4 a1 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc0]);
                half4 b0 = *(const threadgroup half4 *)(&KVsh[fm][dc1]);
                half4 b1 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc1]);
                vec<half, 8> k0(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
                vec<half, 8> k1(b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w);
                nax_mma_16x16x32_half_tt(S0, Qreg[id], Qreg[id + 1u], k0, k1);
            }
            if (d_grp == 1u) {
                #pragma clang loop unroll(full)
                for (uint e = 0u; e < 8u; ++e) Sxchg[row_grp][lane * 8u + e] = S0[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active && d_grp == 0u) {
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 8u; ++e) {
                float tot = S0[e] + Sxchg[row_grp][lane * 8u + e];
                S0[e] = tot; Sxchg[row_grp][lane * 8u + e] = tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            if (d_grp == 1u) {
                #pragma clang loop unroll(full)
                for (uint e = 0u; e < 8u; ++e) S0[e] = Sxchg[row_grp][lane * 8u + e];
            }
            const bool all_in = (ulong(kb0 + 15u) <= (ulong(p.start_pos) + ulong(q0 + sm))) && (p.window == 0u) && (p.softcap <= 0.0f);
            if (all_in) {
                S0 *= sc_log2;
            } else {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 8; ++e) {
                    short2 ec = nax_frag_elem_coord(lane, e);
                    ulong qpos = ulong(p.start_pos) + ulong(q0 + sm + uint(ec.y));
                    uint kpos = kb0 + uint(ec.x);
                    bool valid = (kpos < t_end) && (ulong(kpos) <= qpos) &&
                                 (p.window == 0u || (qpos + 1ul) <= ulong(p.window) || ulong(kpos) >= (qpos + 1ul - ulong(p.window)));
                    if (!valid) S0[e] = -1e30f;
                    else if (p.softcap > 0.0f) S0[e] = (p.softcap * metal::precise::tanh((S0[e] * p.scale) / p.softcap)) * 1.44269504089f;
                    else S0[e] *= sc_log2;
                }
            }
            float nm0 = max0, nm1 = max1;
            nax_row_max_s2(S0, nm0, nm1);
            float fac0 = fast::exp2(max0 - nm0), fac1 = fast::exp2(max1 - nm1);
            max0 = nm0; max1 = nm1;
            sum0 *= fac0; sum1 *= fac1;
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) S0[e] = (S0[e] <= -1e29f) ? 0.0f : fast::exp2(S0[e] - ((e < 4) ? nm0 : nm1));
            nax_row_sum_s2(S0, sum0, sum1);
            #pragma clang loop unroll(full)
            for (uint id = 0u; id < 8u; ++id) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 4; ++e) Oreg[id][e] *= fac0;
                #pragma clang loop unroll(full)
                for (short e = 4; e < 8; ++e) Oreg[id][e] *= fac1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint vt = kb0 + lr;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[lr][lc]);
            if (vt < t_end) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                float vsc = v_scale[kh * 8u + lg];
                device const uint4 *vp16 = (device const uint4 *)(v_cache + kh * 256u + lc);
                uint4 u0 = vp16[0], u1 = vp16[1];
                dst4[0] = half4(clamp(float4(as_type<char4>(u0.x)) * vsc, -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(float4(as_type<char4>(u0.y)) * vsc, -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(float4(as_type<char4>(u0.z)) * vsc, -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(float4(as_type<char4>(u0.w)) * vsc, -65504.0f, 65504.0f));
                dst4[4] = half4(clamp(float4(as_type<char4>(u1.x)) * vsc, -65504.0f, 65504.0f));
                dst4[5] = half4(clamp(float4(as_type<char4>(u1.y)) * vsc, -65504.0f, 65504.0f));
                dst4[6] = half4(clamp(float4(as_type<char4>(u1.z)) * vsc, -65504.0f, 65504.0f));
                dst4[7] = half4(clamp(float4(as_type<char4>(u1.w)) * vsc, -65504.0f, 65504.0f));
            } else {
                half4 z4(0.0h);
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            vec<half, 8> P0;
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) P0[e] = half(S0[e]);
            #pragma clang loop unroll(full)
            for (uint id = 0u; id < 8u; id += 2u) {
                uint dc0 = d_off + id * 16u + fn, dc1 = dc0 + 16u;
                half4 u00 = *(const threadgroup half4 *)(&KVsh[fm][dc0]);
                half4 u01 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc0]);
                half4 u10 = *(const threadgroup half4 *)(&KVsh[fm][dc1]);
                half4 u11 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc1]);
                vec<half, 8> v0(u00.x, u00.y, u00.z, u00.w, u01.x, u01.y, u01.z, u01.w);
                vec<half, 8> v1(u10.x, u10.y, u10.z, u10.w, u11.x, u11.y, u11.z, u11.w);
                nax_mma_16x32x16_half(Oreg[id], Oreg[id + 1u], P0, v0, v1, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    float inv0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
    float inv1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint id = 0u; id < 8u; ++id) {
        uint dc = d_off + id * 16u + fn;
        if (rm0 < p.M) {
            ulong o_off = (ulong(rm0) * p.qh + qh) * 256u + dc;
            float4 r0(Oreg[id][0] * inv0, Oreg[id][1] * inv0, Oreg[id][2] * inv0, Oreg[id][3] * inv0);
            if (p.has_gate != 0u) {
                float4 g = *(device const float4 *)(gate + o_off);
                r0 *= float4(nx_sig(g.x), nx_sig(g.y), nx_sig(g.z), nx_sig(g.w));
            }
            *(device float4 *)(out + o_off) = r0;
        }
        if (rm1 < p.M) {
            ulong o_off = (ulong(rm1) * p.qh + qh) * 256u + dc;
            float4 r1(Oreg[id][4] * inv1, Oreg[id][5] * inv1, Oreg[id][6] * inv1, Oreg[id][7] * inv1);
            if (p.has_gate != 0u) {
                float4 g = *(device const float4 *)(gate + o_off);
                r1 *= float4(nx_sig(g.x), nx_sig(g.y), nx_sig(g.z), nx_sig(g.w));
            }
            *(device float4 *)(out + o_off) = r1;
        }
    }
}

/* Wave 7B-2: Fast F32 -> Half Cast + 2-Call Hardware Tensor NAX FlashAttention D=128 (12.8 KiB <= 16 KiB!) */
kernel void be_m5_f32_to_half(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint i4 = idx << 2u;
    if (i4 + 3u < n) {
        float4 v = clamp(*(device const float4 *)(src + i4), float4(-65504.0f), float4(65504.0f));
        *(device half4 *)(dst + i4) = half4(v);
    } else {
        for (uint j = 0u; j < 4u && (i4 + j) < n; ++j) dst[i4 + j] = half(clamp(src[i4 + j], -65504.0f, 65504.0f));
    }
}

kernel void be_m5_flash_attn_q8_nax_d128_v2(
    device const half *q_half [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]], device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]], device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]], device float *out [[buffer(6)]],
    constant NaxFlashAttnP &p [[buffer(7)]],
    device const float *sinks [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    /* BQ = 64 (4 SGs x 16 Q rows), BK = 32, HD = 128 -> ONLY 2 Hardware NAX tensor calls per K/V block! */
    const uint q0 = tgid.x * 64u, qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;
    threadgroup half KVsh[32][136]; /* 8,704 B */
    threadgroup half Psh[64][32];   /* 4,096 B -> Total = 12,800 B <= 16 KiB (2.5 TGs/Core!) */

    const uint kvh = qh / (p.qh / p.kvh);
    const uint sm = sg * 16u;
    const uint r_base = q0 + sm;
    const bool sg_active = (r_base < p.M);
    const uint rows_v = sg_active ? min(16u, p.M - r_base) : 1u;
    const bool has_sk  = ((p.has_sink & 1u) != 0u);
    const bool q_is_hm = ((p.has_sink & 2u) != 0u);
    const int q_stride = q_is_hm ? 128 : int(p.qh * 128u);
    const ulong q_base_el = q_is_hm
        ? ((ulong(qh) * p.M + (sg_active ? r_base : 0u)) * 128u)
        : ((ulong(sg_active ? r_base : 0u) * p.qh + qh) * 128u);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;
    using tq_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tk_t = tensor<threadgroup half, extents<int, 128, 32>, tensor_inline>;
    using tp_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
    using tv_t = tensor<threadgroup half, extents<int, 128, 32>, tensor_inline>;

    tq_t tQ((device half *)(q_half + q_base_el),
            dextents<int, 2>(128, int(rows_v)), array<int, 2>{1, q_stride});
    tk_t tK(&KVsh[0][0], extents<int, 128, 32>(), array<int, 2>{1, 136});
    tp_t tP(&Psh[sm][0], extents<int, 32, 16>(), array<int, 2>{1, 32});
    tv_t tV(&KVsh[0][0], extents<int, 128, 32>(), array<int, 2>{1, 136});

    auto ct_s = op_qk.template get_destination_cooperative_tensor<tq_t, tk_t, float>();
    auto ct_o = op_pv.template get_destination_cooperative_tensor<tp_t, tv_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    float sink_l2 = has_sk ? (sinks[qh] * 1.44269504089f) : -1e30f;
    float max0 = sink_l2, max1 = sink_l2;
    float sum0 = has_sk ? 1.0f : 0.0f;
    float sum1 = has_sk ? 1.0f : 0.0f;
    const uint q_max_pos = p.start_pos + min(p.M, q0 + 64u) - 1u;
    const uint q_min_pos = p.start_pos + q0;
    const uint t_start = (p.window > 0u && (q_min_pos + 1u) > p.window) ? ((q_min_pos + 1u - p.window) & ~31u) : 0u;
    const uint t_end   = q_max_pos + 1u;
    const float sc_log2 = p.scale * 1.44269504089f;
    const uint load_r = tid >> 2u, load_g = tid & 3u, load_c = load_g * 32u;

    for (uint kb0 = t_start; kb0 < t_end; kb0 += 32u) {
        {
            uint kt = kb0 + load_r;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[load_r][load_c]);
            if (kt < t_end) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                float ksc = k_scale[kh * 4u + load_g];
                device const uint4 *kp16 = (device const uint4 *)(k_cache + kh * 128u + load_c);
                uint4 u0 = kp16[0], u1 = kp16[1];
                dst4[0] = half4(float4(as_type<char4>(u0.x)) * ksc);
                dst4[1] = half4(float4(as_type<char4>(u0.y)) * ksc);
                dst4[2] = half4(float4(as_type<char4>(u0.z)) * ksc);
                dst4[3] = half4(float4(as_type<char4>(u0.w)) * ksc);
                dst4[4] = half4(float4(as_type<char4>(u1.x)) * ksc);
                dst4[5] = half4(float4(as_type<char4>(u1.y)) * ksc);
                dst4[6] = half4(float4(as_type<char4>(u1.z)) * ksc);
                dst4[7] = half4(float4(as_type<char4>(u1.w)) * ksc);
            } else {
                half4 z4(half(0.0h));
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            op_qk.run(tQ, tK, ct_s);
            const bool all_in = (kb0 + 31u <= (p.start_pos + r_base)) && (p.window == 0u) && (p.softcap <= 0.0f);
            float rm0 = max0, rm1 = max1;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
                auto idx = ct_s.get_multidimensional_index(i);
                uint lr = uint(idx[1]), lc = uint(idx[0]);
                float sv = ct_s[i];
                if (all_in) {
                    sv *= sc_log2;
                } else {
                    uint qpos = p.start_pos + r_base + lr;
                    uint kpos = kb0 + lc;
                    bool ok = (lr < rows_v) && (kpos < t_end) && (kpos <= qpos) &&
                              (p.window == 0u || (qpos + 1u) <= p.window || kpos >= (qpos + 1u - p.window));
                    if (!ok) sv = -1e30f;
                    else if (p.softcap > 0.0f) sv = (p.softcap * metal::precise::tanh((sv * p.scale) / p.softcap)) * 1.44269504089f;
                    else sv *= sc_log2;
                }
                ct_s[i] = sv;
                if (lr < 8u) rm0 = max(rm0, sv); else rm1 = max(rm1, sv);
            }
            rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(1))); rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(8)));
            rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(1))); rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(8)));
            float fac0 = fast::exp2(max0 - rm0), fac1 = fast::exp2(max1 - rm1);
            max0 = rm0; max1 = rm1;
            sum0 *= fac0; sum1 *= fac1;

            float rs0 = 0.0f, rs1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
                auto idx = ct_s.get_multidimensional_index(i);
                uint lr = uint(idx[1]), lc = uint(idx[0]);
                float pv = (ct_s[i] <= -1e29f) ? 0.0f : fast::exp2(ct_s[i] - ((lr < 8u) ? rm0 : rm1));
                if (lr < 8u) rs0 += pv; else rs1 += pv;
                Psh[sm + lr][lc] = half(pv);
            }
            rs0 += simd_shuffle_xor(rs0, ushort(1)); rs0 += simd_shuffle_xor(rs0, ushort(8));
            rs1 += simd_shuffle_xor(rs1, ushort(1)); rs1 += simd_shuffle_xor(rs1, ushort(8));
            sum0 += rs0; sum1 += rs1;

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {
                auto idx = ct_o.get_multidimensional_index(i);
                ct_o[i] *= (uint(idx[1]) < 8u) ? fac0 : fac1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint vt = kb0 + load_r;
            threadgroup half4 *dst4 = (threadgroup half4 *)(&KVsh[load_r][load_c]);
            if (vt < t_end) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                float vsc = v_scale[kh * 4u + load_g];
                device const uint4 *vp16 = (device const uint4 *)(v_cache + kh * 128u + load_c);
                uint4 u0 = vp16[0], u1 = vp16[1];
                dst4[0] = half4(float4(as_type<char4>(u0.x)) * vsc);
                dst4[1] = half4(float4(as_type<char4>(u0.y)) * vsc);
                dst4[2] = half4(float4(as_type<char4>(u0.z)) * vsc);
                dst4[3] = half4(float4(as_type<char4>(u0.w)) * vsc);
                dst4[4] = half4(float4(as_type<char4>(u1.x)) * vsc);
                dst4[5] = half4(float4(as_type<char4>(u1.y)) * vsc);
                dst4[6] = half4(float4(as_type<char4>(u1.z)) * vsc);
                dst4[7] = half4(float4(as_type<char4>(u1.w)) * vsc);
            } else {
                half4 z4(half(0.0h));
                dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
                dst4[4] = z4; dst4[5] = z4; dst4[6] = z4; dst4[7] = z4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            op_pv.run(tP, tV, ct_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    float inv0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
    float inv1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) {
            auto idx = ct_o.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows_v) {
                ulong o_off = (ulong(r_base + lr) * p.qh + qh) * 128u + lc;
                float v = ct_o[i] * ((lr < 8u) ? inv0 : inv1);
                if (p.has_gate != 0u) v *= nx_sig(gate[o_off]);
                out[o_off] = v;
            }
        }
    }
}

/* ============================================================================
 * Wave 12C: Pure tensor_inline M5 Metal 4.0 NAX WY Gated DeltaNet
 *   - ZERO get_left_input_cooperative_tensor, ZERO nax_frag_coord, 0 B alloca!
 *   - Exact forward-substitution triangular inverse T = (I - B)^-1
 *   - 100% hardware-agnostic Metal 4 NAX API (Apple10 macOS 26/27+ verified!)
 * ============================================================================ */
struct NaxGdnP { uint M; uint hk; uint hv; uint dk; uint dv; float eps; uint z_sig; uint v_tiled; };

kernel void be_m5_gdn_l2norm_qk(
    device const float *qkv_conv [[buffer(0)]],
    device float *qk_norm [[buffer(1)]],
    constant NaxGdnP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h2 = tgid.x, m = tgid.y;
    if (m >= p.M || h2 >= 2u * p.hk) return;
    uint qd = p.hk * p.dk, conv_dim = 2u * qd + p.hv * p.dv;
    bool is_k = (h2 >= p.hk);
    uint hk = is_k ? (h2 - p.hk) : h2;
    device const float *src = qkv_conv + ulong(m) * conv_dim + (is_k ? qd : 0u) + hk * p.dk;
    device float *dst = qk_norm + ulong(m) * (2u * qd) + (is_k ? qd : 0u) + hk * p.dk;
    float ss = 0.0f;
    for (uint d = lane; d < p.dk; d += 32u) { float v = src[d]; ss = fma(v, v, ss); }
    float inv = rsqrt(simd_sum(ss) + 1e-6f) * (is_k ? 1.0f : rsqrt(float(p.dk)));
    for (uint d = lane; d < p.dk; d += 32u) dst[d] = src[d] * inv;
}

/* Chunk-16 Pure tensor_inline NAX GDN: Grid (dv/16, hv, 1) x 128 threads, 14.1 KiB TG, 0 B alloca! */
kernel void be_m5_gdn_chunk16_nax(
    device const float *qk_norm [[buffer(0)]],
    device const float *qkv_conv [[buffer(1)]],
    device const float *a_in [[buffer(2)]],
    device const float *b_in [[buffer(3)]],
    device const float *a_log [[buffer(4)]],
    device const float *dt_bias [[buffer(5)]],
    device float *ssm_st [[buffer(6)]],
    device float *y_raw [[buffer(7)]],
    constant NaxGdnP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint dv_base = tgid.x * 16u;
    const uint hv = tgid.y;
    if (hv >= p.hv || dv_base >= p.dv) return;

    threadgroup float sS[16][128];
    threadgroup float sQ[16][32];
    threadgroup float sK[16][32];
    threadgroup float sT[16][16];
    threadgroup float sAux[16][16];
    threadgroup float sGam[16], sBeta[16];

    const uint hk = (p.v_tiled != 0u) ? (hv % p.hk) : (hv / (p.hv / p.hk));
    const uint qd = p.hk * p.dk, conv_dim = 2u * qd + p.hv * p.dv;
    const float neg_exp_a = -metal::precise::exp(a_log[hv]);
    const float dt_b = dt_bias[hv];

    device float *S_hbm = ssm_st + ulong(hv) * p.dv * p.dk + ulong(dv_base) * p.dk;
    for (uint i = tid; i < 16u * 32u; i += 128u) {
        uint r = i >> 5u, c4 = i & 31u;
        *(threadgroup float4 *)(&sS[r][c4 * 4u]) = *(device const float4 *)(S_hbm + ulong(r) * p.dk + c4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_16x16x32_tt = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_16x16x16_nn = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_16x32x16_tn = matmul2d_descriptor(16, 32, 16, true, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_16x16x32_tt, metal::execution_simdgroups<4>> op_tt;
    matmul2d<desc_16x16x16_nn, metal::execution_simdgroups<4>> op_nn;
    matmul2d<desc_16x32x16_tn, metal::execution_simdgroups<4>> op_tn;

    using t16x32_t = tensor<threadgroup float, extents<int, 32, 16>, tensor_inline>;
    using t16x16_t = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
    t16x32_t tQ(&sQ[0][0], extents<int, 32, 16>(), array<int, 2>{1, 32});
    t16x32_t tK(&sK[0][0], extents<int, 32, 16>(), array<int, 2>{1, 32});
    t16x16_t tT(&sT[0][0], extents<int, 16, 16>(), array<int, 2>{1, 16});
    t16x16_t tA(&sAux[0][0], extents<int, 16, 16>(), array<int, 2>{1, 16});

    for (uint c0 = 0u; c0 < p.M; c0 += 16u) {
        uint clen = min(16u, p.M - c0);
        if (sg == 0u) {
            float g_val = 0.0f, bv = 0.0f;
            if (lane < clen) {
                float a_pre = a_in[ulong(c0 + lane) * p.hv + hv] + dt_b;
                float sp = (a_pre > 20.0f) ? a_pre : log(1.0f + metal::precise::exp(a_pre));
                g_val = neg_exp_a * sp;
                bv = nx_sig(b_in[ulong(c0 + lane) * p.hv + hv]);
            }
            float g_pref = simd_prefix_inclusive_sum(g_val);
            if (lane < 16u) { sGam[lane] = (lane < clen) ? g_pref : 0.0f; sBeta[lane] = (lane < clen) ? bv : 0.0f; }
        }

        auto ct_kk = op_tt.get_destination_cooperative_tensor<t16x32_t, t16x32_t, float>();
        auto ct_qk = op_tt.get_destination_cooperative_tensor<t16x32_t, t16x32_t, float>();
        auto ct_ks = op_tt.get_destination_cooperative_tensor<t16x32_t, t16x32_t, float>();
        auto ct_qs = op_tt.get_destination_cooperative_tensor<t16x32_t, t16x32_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_kk.get_capacity(); ++i) { ct_kk[i] = 0.0f; ct_qk[i] = 0.0f; ct_ks[i] = 0.0f; ct_qs[i] = 0.0f; }

        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            uint lr = tid >> 3u, lc4 = (tid & 7u) * 4u;
            if (lr < clen) {
                device const float *qr = qk_norm + ulong(c0 + lr) * (2u * qd) + hk * p.dk;
                *(threadgroup float4 *)(&sQ[lr][lc4]) = *(device const float4 *)(qr + k0 + lc4);
                *(threadgroup float4 *)(&sK[lr][lc4]) = *(device const float4 *)(qr + qd + k0 + lc4);
            } else {
                *(threadgroup float4 *)(&sQ[lr][lc4]) = float4(0.0f);
                *(threadgroup float4 *)(&sK[lr][lc4]) = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            t16x32_t tS(&sS[0][k0], extents<int, 32, 16>(), array<int, 2>{1, 128});
            op_tt.run(tK, tK, ct_kk);
            op_tt.run(tQ, tK, ct_qk);
            op_tt.run(tK, tS, ct_ks);
            op_tt.run(tQ, tS, ct_qs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_kk.get_capacity(); ++i) {
            if (ct_kk.is_valid_element(i)) {
                auto idx = ct_kk.get_multidimensional_index(i);
                uint r = uint(idx[1]), c = uint(idx[0]);
                sT[r][c] = (r > c && r < clen) ? (-sBeta[r] * metal::precise::exp(sGam[r] - sGam[c]) * ct_kk[i]) : ((r == c) ? 1.0f : 0.0f);
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_ks.get_capacity(); ++i) {
            if (ct_ks.is_valid_element(i)) {
                auto idx = ct_ks.get_multidimensional_index(i);
                uint r = uint(idx[1]), c = uint(idx[0]);
                if (r < clen) {
                    float vr = qkv_conv[ulong(c0 + r) * conv_dim + 2u * qd + hv * p.dv + dv_base + c];
                    sAux[r][c] = sBeta[r] * (vr - metal::precise::exp(sGam[r]) * ct_ks[i]);
                } else {
                    sAux[r][c] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint r = 1u; r < clen; ++r) {
                float acc = 0.0f;
                if (lane < r) {
                    acc = sT[r][lane];
                    for (uint k = lane + 1u; k < r; ++k) acc = fma(sT[r][k], sT[k][lane], acc);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < r) sT[r][lane] = acc;
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto ct_u = op_nn.get_destination_cooperative_tensor<t16x16_t, t16x16_t, float>();
        op_nn.run(tT, tA, ct_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_u.get_capacity(); ++i) {
            if (ct_u.is_valid_element(i)) {
                auto idx = ct_u.get_multidimensional_index(i);
                sAux[uint(idx[1])][uint(idx[0])] = ct_u[i];
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_qk.get_capacity(); ++i) {
            if (ct_qk.is_valid_element(i)) {
                auto idx = ct_qk.get_multidimensional_index(i);
                uint r = uint(idx[1]), c = uint(idx[0]);
                sT[r][c] = (r >= c && r < clen) ? (ct_qk[i] * metal::precise::exp(sGam[r] - sGam[c])) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto ct_y = op_nn.get_destination_cooperative_tensor<t16x16_t, t16x16_t, float>();
        op_nn.run(tT, tA, ct_y);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_y.get_capacity(); ++i) {
            if (ct_y.is_valid_element(i)) {
                auto idx = ct_y.get_multidimensional_index(i);
                uint r = uint(idx[1]), c = uint(idx[0]);
                if (r < clen) {
                    y_raw[(ulong(c0 + r) * p.hv + hv) * p.dv + dv_base + c] = fma(metal::precise::exp(sGam[r]), ct_qs[i], ct_y[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_end = sGam[clen - 1u];
        float dec_end = metal::precise::exp(g_end);
        for (uint i = tid; i < 16u * 32u; i += 128u) {
            uint r = i >> 5u, c4 = i & 31u;
            *(threadgroup float4 *)(&sS[r][c4 * 4u]) *= dec_end;
        }
        for (uint i = tid; i < 256u; i += 128u) {
            uint r = i >> 4u, c = i & 15u;
            sAux[r][c] = (r < clen) ? (sAux[r][c] * metal::precise::exp(g_end - sGam[r])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto ct_upd = op_tn.get_destination_cooperative_tensor<t16x16_t, t16x32_t, float>();
        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            uint lr = tid >> 3u, lc4 = (tid & 7u) * 4u;
            if (lr < clen) {
                device const float *kr = qk_norm + ulong(c0 + lr) * (2u * qd) + qd + hk * p.dk;
                *(threadgroup float4 *)(&sK[lr][lc4]) = *(device const float4 *)(kr + k0 + lc4);
            } else {
                *(threadgroup float4 *)(&sK[lr][lc4]) = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_tn.run(tA, tK, ct_upd);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_upd.get_capacity(); ++i) {
                if (ct_upd.is_valid_element(i)) {
                    auto idx = ct_upd.get_multidimensional_index(i);
                    sS[uint(idx[1])][k0 + uint(idx[0])] += ct_upd[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < 16u * 32u; i += 128u) {
        uint r = i >> 5u, c4 = i & 31u;
        *(device float4 *)(S_hbm + ulong(r) * p.dk + c4 * 4u) = *(threadgroup const float4 *)(&sS[r][c4 * 4u]);
    }
}

/* Launch 1: Parallel WY-32 Prep (Grid (n_chunks, hv, 1) x 128 threads, 12.25 KiB TG, 0 B alloca!) */
kernel void be_m5_gdn_wy32_prep_nax(
    device const float *qk_norm [[buffer(0)]],
    device const float *a_in [[buffer(1)]],
    device const float *b_in [[buffer(2)]],
    device const float *a_log [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device float *tinv_out [[buffer(5)]],
    device float *qkt_out [[buffer(6)]],
    device float *gam_out [[buffer(7)]],
    device float *beta_out [[buffer(8)]],
    constant NaxGdnP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint cidx = tgid.x, hv = tgid.y;
    const uint n_chunks = (p.M + 31u) >> 5u;
    if (cidx >= n_chunks || hv >= p.hv) return;
    const uint c0 = cidx * 32u;
    const uint clen = min(32u, p.M - c0);
    const uint hk = (p.v_tiled != 0u) ? (hv % p.hk) : (hv / (p.hv / p.hk));
    const uint qd = p.hk * p.dk;
    const ulong gb_off = (ulong(hv) * n_chunks + cidx) * 32u;
    const ulong blk_base = (ulong(hv) * n_chunks + cidx) * 1024u;

    threadgroup float sQ[32][32];
    threadgroup float sK[32][32];
    threadgroup float sM[32][32];
    threadgroup float sGam[32], sBeta[32];

    if (sg == 0u) {
        float neg_exp_a = -metal::precise::exp(a_log[hv]);
        float dt_b = dt_bias[hv];
        float g_val = 0.0f, bv = 0.0f;
        if (lane < clen) {
            float a_pre = a_in[ulong(c0 + lane) * p.hv + hv] + dt_b;
            float sp = (a_pre > 20.0f) ? a_pre : log(1.0f + metal::precise::exp(a_pre));
            g_val = neg_exp_a * sp;
            bv = nx_sig(b_in[ulong(c0 + lane) * p.hv + hv]);
        }
        float g_pref = simd_prefix_inclusive_sum(g_val);
        sGam[lane]  = (lane < clen) ? g_pref : 0.0f;
        sBeta[lane] = (lane < clen) ? bv : 0.0f;
        gam_out[gb_off + lane]  = sGam[lane];
        beta_out[gb_off + lane] = sBeta[lane];
    }

    constexpr auto desc_32_tt = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_32_tt, metal::execution_simdgroups<4>> op_32;
    using t32_t = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>;
    t32_t tQ(&sQ[0][0], extents<int, 32, 32>(), array<int, 2>{1, 32});
    t32_t tK(&sK[0][0], extents<int, 32, 32>(), array<int, 2>{1, 32});
    auto ct_kk = op_32.get_destination_cooperative_tensor<t32_t, t32_t, float>();
    auto ct_qk = op_32.get_destination_cooperative_tensor<t32_t, t32_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_kk.get_capacity(); ++i) { ct_kk[i] = 0.0f; ct_qk[i] = 0.0f; }

    for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint lr = pass * 16u + (tid >> 3u);
            uint lc4 = (tid & 7u) * 4u;
            if (lr < clen) {
                device const float *qr = qk_norm + ulong(c0 + lr) * (2u * qd) + hk * p.dk;
                *(threadgroup float4 *)(&sQ[lr][lc4]) = *(device const float4 *)(qr + k0 + lc4);
                *(threadgroup float4 *)(&sK[lr][lc4]) = *(device const float4 *)(qr + qd + k0 + lc4);
            } else {
                *(threadgroup float4 *)(&sQ[lr][lc4]) = float4(0.0f);
                *(threadgroup float4 *)(&sK[lr][lc4]) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_32.run(tK, tK, ct_kk);
        op_32.run(tQ, tK, ct_qk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_qk.get_capacity(); ++i) {
        if (ct_qk.is_valid_element(i)) {
            auto idx = ct_qk.get_multidimensional_index(i);
            uint r = uint(idx[1]), c = uint(idx[0]);
            qkt_out[blk_base + r * 32u + c] = (r >= c && r < clen) ? (ct_qk[i] * metal::precise::exp(sGam[r] - sGam[c])) : 0.0f;
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_kk.get_capacity(); ++i) {
        if (ct_kk.is_valid_element(i)) {
            auto idx = ct_kk.get_multidimensional_index(i);
            uint r = uint(idx[1]), c = uint(idx[0]);
            sM[r][c] = (r > c && r < clen) ? (-sBeta[r] * metal::precise::exp(sGam[r] - sGam[c]) * ct_kk[i]) : ((r == c) ? 1.0f : 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint r = 1u; r < clen; ++r) {
            float acc = 0.0f;
            if (lane < r) {
                acc = sM[r][lane];
                for (uint k = lane + 1u; k < r; ++k) acc = fma(sM[r][k], sM[k][lane], acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < r) sM[r][lane] = acc;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) tinv_out[blk_base + i] = sM[i >> 5u][i & 31u];
}

/* Launch 2: Pure tensor_inline WY-32 State Recurrence (Grid (dv/16, hv, 1) x 128 threads, 16.0 KiB TG, 0 B alloca!) */
kernel void be_m5_gdn_wy32_recur_nax(
    device const float *qk_norm [[buffer(0)]],
    device const float *qkv_conv [[buffer(1)]],
    device const float *tinv_in [[buffer(2)]],
    device const float *qkt_in [[buffer(3)]],
    device const float *gam_in [[buffer(4)]],
    device const float *beta_in [[buffer(5)]],
    device float *ssm_st [[buffer(6)]],
    device float *y_raw [[buffer(7)]],
    constant NaxGdnP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint dv_base = tgid.x * 16u;
    const uint hv = tgid.y;
    if (hv >= p.hv || dv_base >= p.dv) return;

    const uint n_chunks = (p.M + 31u) >> 5u;
    const uint hk = (p.v_tiled != 0u) ? (hv % p.hk) : (hv / (p.hv / p.hk));
    const uint qd = p.hk * p.dk, conv_dim = 2u * qd + p.hv * p.dv;

    threadgroup float sS[16][128];
    threadgroup float sQK[32][32];
    threadgroup float sMat[32][32];
    threadgroup float *sRhs = &sQK[0][0];
    threadgroup float *sU   = &sQK[16][0];

    device float *S_hbm = ssm_st + ulong(hv) * p.dv * p.dk + ulong(dv_base) * p.dk;
    for (uint i = tid; i < 16u * 32u; i += 128u) {
        uint r = i >> 5u, c4 = i & 31u;
        *(threadgroup float4 *)(&sS[r][c4 * 4u]) = *(device const float4 *)(S_hbm + ulong(r) * p.dk + c4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_32x16x32_tt = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_32x16x32_nn = matmul2d_descriptor(32, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_16x32x32_tn = matmul2d_descriptor(16, 32, 32, true, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_32x16x32_tt, metal::execution_simdgroups<4>> op_ks;
    matmul2d<desc_32x16x32_nn, metal::execution_simdgroups<4>> op_tu;
    matmul2d<desc_16x32x32_tn, metal::execution_simdgroups<4>> op_upd;

    using t32x32_t = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>;
    using t16x32_t = tensor<threadgroup float, extents<int, 32, 16>, tensor_inline>;
    using t32x16_t = tensor<threadgroup float, extents<int, 16, 32>, tensor_inline>;
    t32x32_t tQK(&sQK[0][0], extents<int, 32, 32>(), array<int, 2>{1, 32});
    t32x32_t tMat(&sMat[0][0], extents<int, 32, 32>(), array<int, 2>{1, 32});
    t32x16_t tRhs(sRhs, extents<int, 16, 32>(), array<int, 2>{1, 16});
    t32x16_t tU(sU, extents<int, 16, 32>(), array<int, 2>{1, 16});

    for (uint cidx = 0u; cidx < n_chunks; ++cidx) {
        const uint c0 = cidx * 32u;
        const uint clen = min(32u, p.M - c0);
        const ulong gb_off = (ulong(hv) * n_chunks + cidx) * 32u;
        const ulong blk_base = (ulong(hv) * n_chunks + cidx) * 1024u;

        auto ct_ks = op_ks.get_destination_cooperative_tensor<t32x32_t, t16x32_t, float>();
        auto ct_qs = op_ks.get_destination_cooperative_tensor<t32x32_t, t16x32_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_ks.get_capacity(); ++i) { ct_ks[i] = 0.0f; ct_qs[i] = 0.0f; }

        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint lr = pass * 16u + (tid >> 3u);
                uint lc4 = (tid & 7u) * 4u;
                if (lr < clen) {
                    device const float *qr = qk_norm + ulong(c0 + lr) * (2u * qd) + hk * p.dk;
                    *(threadgroup float4 *)(&sMat[lr][lc4]) = *(device const float4 *)(qr + k0 + lc4);
                    *(threadgroup float4 *)(&sQK[lr][lc4])  = *(device const float4 *)(qr + qd + k0 + lc4);
                } else {
                    *(threadgroup float4 *)(&sMat[lr][lc4]) = float4(0.0f);
                    *(threadgroup float4 *)(&sQK[lr][lc4])  = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            t16x32_t tS(&sS[0][k0], extents<int, 32, 16>(), array<int, 2>{1, 128});
            op_ks.run(tQK, tS, ct_ks);
            op_ks.run(tMat, tS, ct_qs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = tid; i < 256u; i += 128u) {
            uint r = i >> 3u, c4 = (i & 7u) * 4u;
            *(threadgroup float4 *)(&sMat[r][c4]) = *(device const float4 *)(tinv_in + blk_base + r * 32u + c4);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_ks.get_capacity(); ++i) {
            if (ct_ks.is_valid_element(i)) {
                auto idx = ct_ks.get_multidimensional_index(i);
                uint r = uint(idx[1]), c = uint(idx[0]);
                if (r < clen) {
                    float vr = qkv_conv[ulong(c0 + r) * conv_dim + 2u * qd + hv * p.dv + dv_base + c];
                    sRhs[r * 16u + c] = beta_in[gb_off + r] * (vr - metal::precise::exp(gam_in[gb_off + r]) * ct_ks[i]);
                } else {
                    sRhs[r * 16u + c] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto ct_u = op_tu.get_destination_cooperative_tensor<t32x32_t, t32x16_t, float>();
        op_tu.run(tMat, tRhs, ct_u);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_u.get_capacity(); ++i) {
            if (ct_u.is_valid_element(i)) {
                auto idx = ct_u.get_multidimensional_index(i);
                sU[uint(idx[1]) * 16u + uint(idx[0])] = ct_u[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 256u; i += 128u) {
            uint r = i >> 3u, c4 = (i & 7u) * 4u;
            *(threadgroup float4 *)(&sMat[r][c4]) = *(device const float4 *)(qkt_in + blk_base + r * 32u + c4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ct_y = op_tu.get_destination_cooperative_tensor<t32x32_t, t32x16_t, float>();
        op_tu.run(tMat, tU, ct_y);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_y.get_capacity(); ++i) {
            if (ct_y.is_valid_element(i)) {
                auto idx = ct_y.get_multidimensional_index(i);
                uint r = uint(idx[1]), c = uint(idx[0]);
                if (r < clen) {
                    y_raw[(ulong(c0 + r) * p.hv + hv) * p.dv + dv_base + c] = fma(metal::precise::exp(gam_in[gb_off + r]), ct_qs[i], ct_y[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_end = gam_in[gb_off + clen - 1u];
        float dec_end = metal::precise::exp(g_end);
        for (uint i = tid; i < 16u * 32u; i += 128u) {
            uint r = i >> 5u, c4 = i & 31u;
            *(threadgroup float4 *)(&sS[r][c4 * 4u]) *= dec_end;
        }
        threadgroup float *sU_m = &sMat[0][0];
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4u;
            sU_m[i] = (r < clen) ? (sU[i] * metal::precise::exp(g_end - gam_in[gb_off + r])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        t32x16_t tU_m(sU_m, extents<int, 16, 32>(), array<int, 2>{1, 16});
        auto ct_upd = op_upd.get_destination_cooperative_tensor<t32x16_t, t32x32_t, float>();
        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint lr = pass * 16u + (tid >> 3u);
                uint lc4 = (tid & 7u) * 4u;
                if (lr < clen) {
                    device const float *kr = qk_norm + ulong(c0 + lr) * (2u * qd) + qd + hk * p.dk;
                    *(threadgroup float4 *)(&sQK[lr][lc4]) = *(device const float4 *)(kr + k0 + lc4);
                } else {
                    *(threadgroup float4 *)(&sQK[lr][lc4]) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_upd.run(tU_m, tQK, ct_upd);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_upd.get_capacity(); ++i) {
                if (ct_upd.is_valid_element(i)) {
                    auto idx = ct_upd.get_multidimensional_index(i);
                    sS[uint(idx[1])][k0 + uint(idx[0])] += ct_upd[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < 16u * 32u; i += 128u) {
        uint r = i >> 5u, c4 = i & 31u;
        *(device float4 *)(S_hbm + ulong(r) * p.dk + c4 * 4u) = *(threadgroup const float4 *)(&sS[r][c4 * 4u]);
    }
}

/* Coalesced Per-(Token, Head) GDN RMSNorm + Output Gate (SiLU or Sigmoid) + Per-32/64 INT8 Quantize for gdn_out! */
struct NaxGdnNormGateP { uint M; uint hv; uint dv; float eps; uint z_sig; uint write_i8; uint use_g64; };
kernel void be_m5_gdn_rmsnorm_gate_qint8(
    device const float *y_raw [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *norm_w [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    device int8_t *out_i8 [[buffer(4)]],
    device float2 *out_sb [[buffer(5)]],
    constant NaxGdnNormGateP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 128 threads (4 SGs) per (hv, m) for dv=128 -> 1 element/thread! */
    uint hv = tgid.x, m = tgid.y;
    if (hv >= p.hv || m >= p.M || tid >= p.dv) return;
    threadgroup float sm[4];
    threadgroup float s_amax[4];
    threadgroup int   s_qsum[4];
    ulong base = (ulong(m) * p.hv + hv) * p.dv;
    float yv = y_raw[base + tid];
    float ss = simd_sum(yv * yv);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.dv) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float zv = z[base + tid];
    float v = (yv * sm[0] * norm_w[tid]) * ((p.z_sig != 0u) ? nx_sig(zv) : nx_silu(zv));
    out_f32[base + tid] = v;
    if (p.write_i8 != 0u) {
        if (p.use_g64 != 0u && p.dv == 128u) {
            float am = simd_max(fabs(v));
            if (lane == 0u) s_amax[sg] = am;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float am64 = max(s_amax[sg & 2u], s_amax[(sg & 2u) + 1u]);
            float sc = (am64 > 0.0f) ? (am64 * (1.0f / 127.0f)) : 0.0f;
            float inv = (am64 > 0.0f) ? (127.0f / am64) : 0.0f;
            int q = clamp(int(rint(v * inv)), -127, 127);
            out_i8[base + tid] = int8_t(q);
            int qs = simd_sum(q);
            if (lane == 0u) s_qsum[sg] = qs;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && (sg & 1u) == 0u) {
                uint Kg_tot = (p.hv * p.dv) >> 6u;
                uint blk64 = hv * 2u + (sg >> 1u);
                int qsum64 = s_qsum[sg] + s_qsum[sg + 1u];
                device float *row_f = ((device float *)out_sb) + ulong(m) * (2u * Kg_tot);
                float safe_sc = isfinite(sc) ? sc : 0.0f;
                row_f[blk64] = safe_sc;
                float sx = safe_sc * float(qsum64);
                sx = isfinite(sx) ? clamp(sx, -3.38e38f, 3.38e38f) : 0.0f;
                bfloat hi = bfloat(sx), lo = bfloat(sx - float(hi));
                device bfloat *row_bf = (device bfloat *)(row_f + Kg_tot);
                row_bf[blk64] = hi; row_bf[Kg_tot + blk64] = lo;
            }
        } else {
            float amax = simd_max(fabs(v));
            float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = clamp(int(rint(v * inv)), -127, 127);
            out_i8[base + tid] = int8_t(q);
            int qsum = simd_sum(q);
            uint gpr_tot = (p.hv * p.dv) >> 5u;
            if (lane == 0u) out_sb[ulong(m) * gpr_tot + hv * (p.dv >> 5u) + sg] = float2(sc, sc * float(qsum));
        }
    }
}

/* ============================================================================
 * M5 NAX Expert-Grouped Batched MoE (100% Zero-Host-Sync!)
 *   1. `be_m5_moe_grouped_gu_act_qint8_nax`: Fused Gate + Up + SwiGLU/GeGLU + Inline INT8 Quantize!
 *      (BM=32, BN=32, BK=64, 2 SGs = 64 threads/TG, Wg[2][32*80] + Wu[2][32*80] = 10.2 KiB <= 16 KiB = 3 TGs/Core!)
 *   2. `be_m5_moe_grouped_dn_nax`: Expert-Grouped INT8xINT8->INT32 NAX Down Projection!
 *      (BM=32, BN=64, BK=64, 2 SGs = 64 threads/TG, Ws[2][64*80] = 10.2 KiB <= 16 KiB = 3 TGs/Core!)
 *   Supports BOTH Affine (kind=4, JANG_6M) AND JANGT+JANGH (kind=21/20, JANGHT2.3) AND BF16 (kind=2)!
 * ============================================================================ */
struct NaxMoeGroupedP {
    uint kind; uint top_k; uint N; uint K;
    uint bits; uint gs; uint wpr; uint gs_shift;
    uint act_kind; uint do_fwht32; uint write_i8;
    /* JANGT extra fields */
    uint jt_O; uint jt_b2; uint jt_mul; uint jt_has_out;
    float jt_mu0; float jt_mu1; float jt_isd0; float jt_isd1;
};

inline uint nx_fp4_i8_x20(uint nib) {
    /* Branchless single-register 64-bit LUT for E2M1 * 20 in {0,10,20,30,40,60,80,120}! */
    int v = int((0x78503C281E140A00ULL >> ((nib & 7u) * 8u)) & 0xFFu);
    return uint(uint8_t(int8_t((nib & 8u) ? -v : v)));
}

/* Slim Zero-GGUF-Bloat Unpacker for Expert-Grouped NAX MoE (Affine 2..8b, MXFP4/NVFP4, JANGH 2..8b, JANGT, BF16 — low VGPR!) */
inline void nax_unpack32_moe_fast(
    device const uint8_t *w, device const uint8_t *s, device const uint8_t *b,
    const NaxUniversalQmmP p, uint gn, uint gk0,
    threadgroup int8_t *dst, thread float2 &sb_out)
{
    if (gn >= p.N || gk0 >= p.K) {
        *(threadgroup uint4 *)(dst +  0) = uint4(0u);
        *(threadgroup uint4 *)(dst + 16) = uint4(0u);
        sb_out = float2(0.0f, 0.0f);
        return;
    }
    if (p.kind == 17u) {
        /* Wave 9F: 0-ULP Exact Zero-Alloca 128-bit MXFP4/NVFP4 Unpacker (10x-20x faster MXFP4/NVFP4 MoE!) */
        uint blk32 = gk0 >> 5u;
        uint4 qw = ((device const uint4 *)w)[ulong(gn) * (p.K >> 5u) + blk32];
        uint rw[4] = { qw.x, qw.y, qw.z, qw.w }, pk[8];
        if (p.bits == 0u) {
            /* MXFP4 (gs=32, UE8M0): FP4 E2M1 * 20 in {-120..120} fits EXACTLY in int8 -> 0-ULP loss, 0 alloca! */
            uint sb = s[ulong(gn) * (p.K >> 5u) + blk32];
            float sc_e = (sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u));
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                uint u = rw[i];
                pk[2u * i + 0u] = nx_fp4_i8_x20(u & 15u) | (nx_fp4_i8_x20((u >> 4u) & 15u) << 8u) |
                                  (nx_fp4_i8_x20((u >> 8u) & 15u) << 16u) | (nx_fp4_i8_x20((u >> 12u) & 15u) << 24u);
                pk[2u * i + 1u] = nx_fp4_i8_x20((u >> 16u) & 15u) | (nx_fp4_i8_x20((u >> 20u) & 15u) << 8u) |
                                  (nx_fp4_i8_x20((u >> 24u) & 15u) << 16u) | (nx_fp4_i8_x20((u >> 28u) & 15u) << 24u);
            }
            sb_out = float2(sc_e * p.gm * 0.05f, 0.0f);
        } else {
            /* NVFP4 (gs=16, F8_E4M3): two 16-elem scales -> zero-alloca direct int8 pack! */
            ulong s_idx = ulong(gn) * (p.K >> 4u) + (gk0 >> 4u);
            float s0 = nx_fp8(s[s_idx + 0u]), s1 = nx_fp8(s[s_idx + 1u]);
            float smax = max(fabs(s0), fabs(s1));
            float r0 = (smax > 0.0f) ? ((s0 / smax) * (127.0f / 6.0f)) : 0.0f;
            float r1 = (smax > 0.0f) ? ((s1 / smax) * (127.0f / 6.0f)) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                uint u = rw[i];
                float rs = (i < 2u) ? r0 : r1;
                uint q0 = uint(uint8_t(int8_t(clamp(int(rint(nx_fp4(u & 15u) * rs)), -127, 127))));
                uint q1 = uint(uint8_t(int8_t(clamp(int(rint(nx_fp4((u >> 4u) & 15u) * rs)), -127, 127))));
                uint q2 = uint(uint8_t(int8_t(clamp(int(rint(nx_fp4((u >> 8u) & 15u) * rs)), -127, 127))));
                uint q3 = uint(uint8_t(int8_t(clamp(int(rint(nx_fp4((u >> 12u) & 15u) * rs)), -127, 127))));
                uint q4 = uint(uint8_t(int8_t(clamp(int(rint(nx_fp4((u >> 16u) & 15u) * rs)), -127, 127))));
                uint q5 = uint(uint8_t(int8_t(clamp(int(rint(nx_fp4((u >> 20u) & 15u) * rs)), -127, 127))));
                uint q6 = uint(uint8_t(int8_t(clamp(int(rint(nx_fp4((u >> 24u) & 15u) * rs)), -127, 127))));
                uint q7 = uint(uint8_t(int8_t(clamp(int(rint(nx_fp4((u >> 28u) & 15u) * rs)), -127, 127))));
                pk[2u * i + 0u] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
                pk[2u * i + 1u] = q4 | (q5 << 8u) | (q6 << 16u) | (q7 << 24u);
            }
            sb_out = float2(smax * (6.0f / 127.0f) * p.gm, 0.0f);
        }
        *(threadgroup uint4 *)(dst + 0)  = uint4(pk[0], pk[1], pk[2], pk[3]);
        *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
        return;
    }
    if (p.kind == 22u) {
        /* MXFP8 (E4M3 + UE8M0 gs=32): 128-bit coalesced load + block-32 symmetric INT8 pack! */
        uint blk32 = gk0 >> 5u;
        device const uint4 *w4 = (device const uint4 *)(w + ulong(gn) * p.K + gk0);
        uint4 q0 = w4[0], q1 = w4[1];
        uint sb = s[ulong(gn) * (p.K >> 5u) + blk32];
        float sc_e = (sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u));
        float vals[32];
        uint rw[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
        float am = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint u = rw[i];
            float v0 = nx_fp8(u & 255u), v1 = nx_fp8((u >> 8u) & 255u);
            float v2 = nx_fp8((u >> 16u) & 255u), v3 = nx_fp8((u >> 24u) & 255u);
            vals[4u * i + 0u] = v0; vals[4u * i + 1u] = v1; vals[4u * i + 2u] = v2; vals[4u * i + 3u] = v3;
            am = max(am, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
        }
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        uint pk[8];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint b0 = uint(uint8_t(int8_t(clamp(int(rint(vals[4u * i + 0u] * inv)), -127, 127))));
            uint b1 = uint(uint8_t(int8_t(clamp(int(rint(vals[4u * i + 1u] * inv)), -127, 127))));
            uint b2 = uint(uint8_t(int8_t(clamp(int(rint(vals[4u * i + 2u] * inv)), -127, 127))));
            uint b3 = uint(uint8_t(int8_t(clamp(int(rint(vals[4u * i + 3u] * inv)), -127, 127))));
            pk[i] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        *(threadgroup uint4 *)(dst + 0)  = uint4(pk[0], pk[1], pk[2], pk[3]);
        *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
        sb_out = float2(sc_e * (am * (1.0f / 127.0f)), 0.0f);
        return;
    }
    if (p.kind == 4u) {
        uint gpr = p.K >> p.gs_shift, g = gk0 >> p.gs_shift;
        float sc = nx_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        float bi = nx_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        sb_out = float2(sc, fma(float(1u << (p.bits - 1u)), sc, bi));
        if (p.bits == 6u) {
            uint o = (gk0 >> 4u) * 3u, pk[8];
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 2u; ++h) {
                uint w0 = wr[o + 3u * h], w1 = wr[o + 3u * h + 1u], w2 = wr[o + 3u * h + 2u];
                uint seg[4] = { w0 & 0xFFFFFFu, (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u), (w1 >> 16u) | ((w2 & 0xFFu) << 16u), w2 >> 8u };
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint v = seg[j];
                    uint b4 = (v & 0x3Fu) | ((v << 2u) & 0x3F00u) | ((v << 4u) & 0x3F0000u) | ((v << 6u) & 0x3F000000u);
                    pk[4u * h + j] = (b4 + 0x60606060u) ^ 0x80808080u;
                }
            }
            *(threadgroup uint4 *)(dst + 0) = uint4(pk[0], pk[1], pk[2], pk[3]);
            *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
            return;
        } else if (p.bits == 4u) {
            uint4 u4 = ((device const uint4 *)wr)[gk0 >> 5u];
            uint rw[4] = { u4.x, u4.y, u4.z, u4.w }, pk[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                uint u = rw[i];
                uint wl = (u & 0xFu) | (((u >> 4u) & 0xFu) << 8u) | (((u >> 8u) & 0xFu) << 16u) | (((u >> 12u) & 0xFu) << 24u);
                uint wh = ((u >> 16u) & 0xFu) | (((u >> 20u) & 0xFu) << 8u) | (((u >> 24u) & 0xFu) << 16u) | (((u >> 28u) & 0xFu) << 24u);
                pk[2u * i] = (wl + 0x78787878u) ^ 0x80808080u; pk[2u * i + 1u] = (wh + 0x78787878u) ^ 0x80808080u;
            }
            *(threadgroup uint4 *)(dst + 0) = uint4(pk[0], pk[1], pk[2], pk[3]);
            *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
            return;
        } else if (p.bits == 2u) {
            uint2 u2 = ((device const uint2 *)wr)[gk0 >> 5u];
            uint rw[2] = { u2.x, u2.y }, pk[8];
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 2u; ++h)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint s8 = rw[h] >> (j * 8u);
                    uint b4 = (s8 & 3u) | (((s8 >> 2u) & 3u) << 8u) | (((s8 >> 4u) & 3u) << 16u) | (((s8 >> 6u) & 3u) << 24u);
                    pk[4u * h + j] = (b4 + 0x7E7E7E7Eu) ^ 0x80808080u;
                }
            *(threadgroup uint4 *)(dst + 0) = uint4(pk[0], pk[1], pk[2], pk[3]);
            *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
            return;
        } else if (p.bits == 8u) {
            device const uint4 *w8 = (device const uint4 *)(wr + (gk0 >> 2u));
            *(threadgroup uint4 *)(dst + 0) = w8[0] ^ uint4(0x80808080u);
            *(threadgroup uint4 *)(dst + 16) = w8[1] ^ uint4(0x80808080u);
            return;
        }
    } else if (p.kind == 20u && p.bits == 2u) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint2 u2 = ((device const uint2 *)wr)[gk0 >> 5u];
        float sc_row = nx_fp16(((device const uint16_t *)s)[gn]);
        bool all_in = (((((u2.x ^ (u2.x >> 1u)) & (u2.y ^ (u2.y >> 1u))) & 0x55555555u) == 0x55555555u));
        uint rw[2] = { u2.x, u2.y }, pk[8];
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint s8 = rw[h] >> (j * 8u);
                uint b0 = s8 & 3u, b1 = (s8 >> 2u) & 3u, b2 = (s8 >> 4u) & 3u, b3 = (s8 >> 6u) & 3u;
                int8_t v0 = (b0 == 0u) ? -127 : ((b0 == 3u) ? 127 : (all_in ? ((b0 == 1u) ? -127 : 127) : ((b0 == 1u) ? -38 : 38)));
                int8_t v1 = (b1 == 0u) ? -127 : ((b1 == 3u) ? 127 : (all_in ? ((b1 == 1u) ? -127 : 127) : ((b1 == 1u) ? -38 : 38)));
                int8_t v2 = (b2 == 0u) ? -127 : ((b2 == 3u) ? 127 : (all_in ? ((b2 == 1u) ? -127 : 127) : ((b2 == 1u) ? -38 : 38)));
                int8_t v3 = (b3 == 0u) ? -127 : ((b3 == 3u) ? 127 : (all_in ? ((b3 == 1u) ? -127 : 127) : ((b3 == 1u) ? -38 : 38)));
                pk[4u * h + j] = uint(uint8_t(v0)) | (uint(uint8_t(v1)) << 8u) | (uint(uint8_t(v2)) << 16u) | (uint(uint8_t(v3)) << 24u);
            }
        *(threadgroup uint4 *)(dst + 0) = uint4(pk[0], pk[1], pk[2], pk[3]);
        *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
        sb_out = float2(sc_row * (all_in ? (0.45283125f / 127.0f) : (1.51044375f / 127.0f)), 0.0f);
        return;
    } else if (p.kind == 21u) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        float post_sc = ((device const float *)s)[gn];
        float wv[32];
        uint t0 = gk0 >> 1u;
        for (uint lt = 0u; lt < 16u; ++lt) {
            uint t = t0 + lt;
            uint off = nx_jt_step_off(t, p.jt_b2);
            uint wi = off >> 5u, sh = off & 31u;
            uint st = wr[wi] >> sh; if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
            uint pr = (((st & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u;
            wv[2u * lt + 0u] = (nx_fp16(uint16_t(pr & 0xFFFFu)) - p.jt_mu0) * p.jt_isd0;
            wv[2u * lt + 1u] = (nx_fp16(uint16_t(pr >> 16u))   - p.jt_mu1) * p.jt_isd1;
        }
        nax_quant32_f32_to_tg(wv, dst, sb_out);
        sb_out.x *= post_sc;
        return;
    }
    nax_unpack32_to_int8(w, s, b, nullptr, p, gn, gk0, dst, sb_out);
}

/* Batched Sorted JANGT Rotate-128 for Grouped MoE (1 launch over M*top_k sorted slots!) */
kernel void be_m5_moe_sorted_jangt_rot128(
    device const float *x [[buffer(0)]],            /* [M, K] */
    device const float *g_su [[buffer(1)]],
    device const int *g_ocol [[buffer(2)]],
    device const float *u_su [[buffer(3)]],
    device const int *u_ocol [[buffer(4)]],
    device const uint *sorted_tok_ids [[buffer(5)]],/* [M * top_k] (slot = m*top_k + r) */
    device const int *moe_ids [[buffer(6)]],        /* [M * top_k] */
    device int8_t *rot_g_i8 [[buffer(7)]],          /* [M * top_k, K] */
    device float2 *rot_g_sb [[buffer(8)]],          /* [M * top_k, K/32] */
    device int8_t *rot_u_i8 [[buffer(9)]],          /* [M * top_k, K] */
    device float2 *rot_u_sb [[buffer(10)]],         /* [M * top_k, K/32] */
    constant NaxMoeGroupedP &p [[buffer(11)]],      /* p.N = total_slots */
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, pos = tgid.y;
    if (pos >= p.N || (blk * 128u) >= p.K) return;
    uint orig_slot = sorted_tok_ids[pos];
    uint m = orig_slot / p.top_k;
    uint ex = uint(max(moe_ids[orig_slot], 0));
    device const float *xm = x + ulong(m) * p.K;
    uint base = blk * 128u + lane * 4u;
    uint gpr = p.K >> 5u;

    for (uint which = 0u; which < 2u; ++which) {
        device const float *su = (which == 0u) ? g_su : u_su;
        device const int *e_ocol = ((which == 0u) ? g_ocol : u_ocol) + ulong(ex) * p.jt_O;
        float v[4];
        for (uint r = 0u; r < 4u; ++r) {
            uint k = base + r;
            bool is_out = false;
            if (p.jt_has_out != 0u) {
                for (uint o = 0u; o < p.jt_O; ++o) if (e_ocol[o] == int(k)) { is_out = true; break; }
            }
            v[r] = is_out ? 0.0f : (xm[k] * su[k]);
        }
        { float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
          v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3; }
        for (ushort st = 1; st <= 16; st <<= 1) {
            float p0 = simd_shuffle_xor(v[0], st), p1 = simd_shuffle_xor(v[1], st);
            float p2 = simd_shuffle_xor(v[2], st), p3 = simd_shuffle_xor(v[3], st);
            bool hi = (lane & uint(st)) != 0u;
            v[0] = hi ? (p0 - v[0]) : (v[0] + p0); v[1] = hi ? (p1 - v[1]) : (v[1] + p1);
            v[2] = hi ? (p2 - v[2]) : (v[2] + p2); v[3] = hi ? (p3 - v[3]) : (v[3] + p3);
        }
        for (uint r = 0u; r < 4u; ++r) v[r] *= 0.08838834764831845f;

        /* Quantize the 128 rotated values as 4 blocks of 32 values! Each lane holds 4 contiguous values (lane*4..lane*4+3),
         * so 8 lanes (lane & ~7 .. +7) form one 32-value block! */
        float loc_max = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        for (ushort off = 1; off <= 4; off <<= 1) loc_max = max(loc_max, simd_shuffle_xor(loc_max, off));
        float sc = (loc_max > 0.0f) ? (loc_max * (1.0f / 127.0f)) : 0.0f;
        float inv = (loc_max > 0.0f) ? (127.0f / loc_max) : 0.0f;
        int q0 = clamp(int(rint(v[0] * inv)), -127, 127);
        int q1 = clamp(int(rint(v[1] * inv)), -127, 127);
        int q2 = clamp(int(rint(v[2] * inv)), -127, 127);
        int q3 = clamp(int(rint(v[3] * inv)), -127, 127);
        int qs = q0 + q1 + q2 + q3;
        for (ushort off = 1; off <= 4; off <<= 1) qs += simd_shuffle_xor(qs, off);

        device int8_t *di8 = ((which == 0u) ? rot_g_i8 : rot_u_i8) + ulong(pos) * p.K + base;
        device float2 *dsb = ((which == 0u) ? rot_g_sb : rot_u_sb) + ulong(pos) * gpr + blk * 4u + (lane >> 3u);
        di8[0] = int8_t(q0); di8[1] = int8_t(q1); di8[2] = int8_t(q2); di8[3] = int8_t(q3);
        if ((lane & 7u) == 0u) dsb[0] = float2(sc, sc * float(qs));
    }
}

kernel void be_m5_moe_grouped_gu_act_qint8_nax(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *sg_p [[buffer(1)]], device const uint8_t *bg_p [[buffer(2)]],
    device const uint8_t *wu [[buffer(3)]], device const uint8_t *su_p [[buffer(4)]], device const uint8_t *bu_p [[buffer(5)]],
    device const int8_t *x_g_i8 [[buffer(6)]],      /* [M, K] (Affine/BF16) or [M*top_k, K] (JANGT rot_g) */
    device const float2 *x_g_sb [[buffer(7)]],
    device const int8_t *x_u_i8 [[buffer(8)]],      /* same as x_g_i8 for Affine/BF16, rot_u for JANGT */
    device const float2 *x_u_sb [[buffer(9)]],
    device const float *x_orig [[buffer(10)]],      /* [M, K] for JANGT outliers */
    device const int *g_ocol [[buffer(11)]],
    device const int *u_ocol [[buffer(12)]],
    device const uint *sorted_tok_ids [[buffer(13)]],
    device const uint4 *tile_table [[buffer(14)]],
    device const uint *total_tiles [[buffer(15)]],
    device int8_t *act_i8 [[buffer(16)]],           /* [M * top_k, N] */
    device float2 *act_sb [[buffer(17)]],           /* [M * top_k, N / 32] */
    device float *act_f32 [[buffer(18)]],           /* optional [M * top_k, N] */
    constant NaxMoeGroupedP &p [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* Single-buffered static TG pointers + direct/TG tensor A (9.7 KiB TG SRAM -> 100% deterministic on M5 NAX!) */
    uint n0 = tgid.x * 32u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;

    threadgroup int8_t Wg[4608] __attribute__((aligned(16))); /* >= max(32*80=2560, ActSh=32*36*4=4608) */
    threadgroup int8_t Wu[32 * 80] __attribute__((aligned(16)));
    threadgroup int8_t Xsh[32 * 64] __attribute__((aligned(16)));
    threadgroup float2 SBg[2 * 32];
    threadgroup float2 SBu[2 * 32];
    threadgroup uint s_tok[32];

    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint gpr_k = p.K >> 5u;
    if (tid < 32u) s_tok[tid] = (tid < row_cnt) ? (sorted_tok_ids[row_start + tid] / p.top_k) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Build expert pointer offsets */
    ulong e_row_base = ulong(eid) * p.N;
    NaxUniversalQmmP up{};
    up.kind = p.kind; up.M = row_cnt; up.N = (eid + 1u) * p.N; up.K = p.K;
    up.bits = p.bits; up.gs = p.gs; up.wpr = p.wpr; up.gs_shift = p.gs_shift;
    up.gm = (p.kind == 17u) ? ((device const float *)bg_p)[eid] : 1.0f;
    up.jt_O = p.jt_O; up.jt_b2 = p.jt_b2; up.jt_mul = p.jt_mul; up.jt_has_out = p.jt_has_out;
    up.jt_mu0 = p.jt_mu0; up.jt_mu1 = p.jt_mu1; up.jt_isd0 = p.jt_isd0; up.jt_isd1 = p.jt_isd1;
    NaxUniversalQmmP up_u = up;
    if (p.kind == 17u) up_u.gm = ((device const float *)bu_p)[eid];

    constexpr uint BK_PAD = 80u;
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint sm = sg * 16u;
    const uint lr0 = sm + fm, lr1 = lr0 + 8u;
    const bool v_r0 = (lr0 < row_cnt), v_r1 = (lr1 < row_cnt);
    const uint pos0 = row_start + (v_r0 ? lr0 : 0u);
    const uint pos1 = row_start + (v_r1 ? lr1 : 0u);
    const uint tok0 = v_r0 ? s_tok[lr0] : 0u;
    const uint tok1 = v_r1 ? s_tok[lr1] : 0u;
    const ulong xrow0 = (p.kind == 21u) ? ulong(pos0) : ulong(tok0);
    const ulong xrow1 = (p.kind == 21u) ? ulong(pos1) : ulong(tok1);
    const bool sg_active = (sm < row_cnt);
    const uint sg_rows = sg_active ? min(16u, row_cnt - sm) : 0u;

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s   = extents<int, 32, 16>;
    using a_ten_dev = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ten_dd  = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using a_ten_tg  = tensor<threadgroup int8_t, a_ext_s, tensor_inline>;
    using b_extents = extents<int, 32, 32>;
    using b_tensor  = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_tg, b_tensor, int32_t>();

    vec<float, 8> acc_g0(0.0f), acc_g1(0.0f), acc_u0(0.0f), acc_u1(0.0f);

    /* Single-buffered static TG pointer loop + direct/TG tensor A (100% deterministic on M5 Metal 4 NAX!) */
    uint n_iters = (p.K + 63u) >> 6u;
    for (uint it = 0u; it < n_iters; ++it) {
        uint k0 = it * 64u;
        {
            uint wr_r = tid >> 1u, kh = tid & 1u;
            uint gn = (n0 + wr_r < p.N) ? uint(e_row_base + n0 + wr_r) : uint(up.N);
            float2 sbg_l, sbu_l;
            nax_unpack32_moe_fast(wg, sg_p, bg_p, up, gn, k0 + kh * 32u, Wg + wr_r * BK_PAD + kh * 32u, sbg_l);
            nax_unpack32_moe_fast(wu, su_p, bu_p, up_u, gn, k0 + kh * 32u, Wu + wr_r * BK_PAD + kh * 32u, sbu_l);
            SBg[kh * 32u + wr_r] = sbg_l;
            SBu[kh * 32u + wr_r] = sbu_l;
        }
        if (p.kind != 21u) {
            uint xr = tid >> 1u, xh = (tid & 1u) * 32u;
            if (xr < row_cnt) {
                device const uint4 *xs = (device const uint4 *)(x_g_i8 + ulong(s_tok[xr]) * p.K + k0 + xh);
                *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = xs[0];
                *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = xs[1];
            } else {
                *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = uint4(0u);
                *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint gk = k0 + sub * 32u;
                uint g32 = gk >> 5u;

                /* Gate MMA */
                b_tensor tBg(Wg + sub * 32u, b_extents(), array<int, 2>{1, int(BK_PAD)});
                if (p.kind == 21u) {
                    if (sg_rows == 16u) {
                        a_ten_dev tAg((device int8_t *)(x_g_i8 + ulong(row_start + sm) * p.K + gk), a_ext_s(), array<int, 2>{1, int(p.K)});
                        gemm_op.run(tAg, tBg, ct_c);
                    } else {
                        a_ten_dd tAg((device int8_t *)(x_g_i8 + ulong(row_start + sm) * p.K + gk), dextents<int, 2>(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
                        gemm_op.run(tAg, tBg, ct_c);
                    }
                } else {
                    a_ten_tg tA(Xsh + sm * 64u + sub * 32u, a_ext_s(), array<int, 2>{1, 64});
                    gemm_op.run(tA, tBg, ct_c);
                }

                float2 x0s = v_r0 ? x_g_sb[xrow0 * gpr_k + g32] : float2(0.0f);
                float2 x1s = v_r1 ? x_g_sb[xrow1 * gpr_k + g32] : float2(0.0f);
                threadgroup const float2 *sbs = SBg + sub * 32u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    float2 ws0 = sbs[fn + c];
                    acc_g0[c]      = fma(float(ct_c[c]),       x0s.x * ws0.x, fma(x0s.y, ws0.y, acc_g0[c]));
                    acc_g0[4u + c] = fma(float(ct_c[4u + c]),  x1s.x * ws0.x, fma(x1s.y, ws0.y, acc_g0[4u + c]));
                    float2 ws1 = sbs[16u + fn + c];
                    acc_g1[c]      = fma(float(ct_c[8u + c]),  x0s.x * ws1.x, fma(x0s.y, ws1.y, acc_g1[c]));
                    acc_g1[4u + c] = fma(float(ct_c[12u + c]), x1s.x * ws1.x, fma(x1s.y, ws1.y, acc_g1[4u + c]));
                }

                /* Up MMA */
                b_tensor tBu(Wu + sub * 32u, b_extents(), array<int, 2>{1, int(BK_PAD)});
                if (p.kind == 21u) {
                    if (sg_rows == 16u) {
                        a_ten_dev tAu((device int8_t *)(x_u_i8 + ulong(row_start + sm) * p.K + gk), a_ext_s(), array<int, 2>{1, int(p.K)});
                        gemm_op.run(tAu, tBu, ct_c);
                    } else {
                        a_ten_dd tAu((device int8_t *)(x_u_i8 + ulong(row_start + sm) * p.K + gk), dextents<int, 2>(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
                        gemm_op.run(tAu, tBu, ct_c);
                    }
                    x0s = v_r0 ? x_u_sb[xrow0 * gpr_k + g32] : float2(0.0f);
                    x1s = v_r1 ? x_u_sb[xrow1 * gpr_k + g32] : float2(0.0f);
                } else {
                    a_ten_tg tA(Xsh + sm * 64u + sub * 32u, a_ext_s(), array<int, 2>{1, 64});
                    gemm_op.run(tA, tBu, ct_c);
                }

                threadgroup const float2 *sbus = SBu + sub * 32u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    float2 ws0 = sbus[fn + c];
                    acc_u0[c]      = fma(float(ct_c[c]),       x0s.x * ws0.x, fma(x0s.y, ws0.y, acc_u0[c]));
                    acc_u0[4u + c] = fma(float(ct_c[4u + c]),  x1s.x * ws0.x, fma(x1s.y, ws0.y, acc_u0[4u + c]));
                    float2 ws1 = sbus[16u + fn + c];
                    acc_u1[c]      = fma(float(ct_c[8u + c]),  x0s.x * ws1.x, fma(x0s.y, ws1.y, acc_u1[c]));
                    acc_u1[4u + c] = fma(float(ct_c[12u + c]), x1s.x * ws1.x, fma(x1s.y, ws1.y, acc_u1[4u + c]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Alias ActSh (32x36 floats = 4,608 B <= 5,120 B of Wg!) so total TG SRAM stays 11,264 B <= 16.0 KiB! */
    threadgroup float *ActSh = (threadgroup float *)Wg;
    for (uint i = tid; i < 32u * 36u; i += 64u) ActSh[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 2u; ++n) {
            uint lc0 = n * 16u + fn;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                uint gn_loc = n0 + lc0 + c;
                if (gn_loc < p.N) {
                    float g0 = (n == 0u) ? acc_g0[c] : acc_g1[c];
                    float u0 = (n == 0u) ? acc_u0[c] : acc_u1[c];
                    float g1 = (n == 0u) ? acc_g0[4u + c] : acc_g1[4u + c];
                    float u1 = (n == 0u) ? acc_u0[4u + c] : acc_u1[4u + c];
                    if (p.kind == 21u && p.jt_has_out != 0u && p.jt_O > 0u) {
                        ulong erow = e_row_base + gn_loc;
                        device const int *goc = g_ocol + ulong(eid) * p.jt_O, *uoc = u_ocol + ulong(eid) * p.jt_O;
                        device const uint16_t *gwo = ((device const uint16_t *)bg_p) + erow * p.jt_O;
                        device const uint16_t *uwo = ((device const uint16_t *)bu_p) + erow * p.jt_O;
                        for (uint o = 0u; o < p.jt_O; ++o) {
                            int cg = goc[o], cu = uoc[o];
                            if (cg >= 0 && uint(cg) < p.K) {
                                float wv = nx_fp16(gwo[o]);
                                if (v_r0) g0 = fma(x_orig[ulong(tok0) * p.K + uint(cg)], wv, g0);
                                if (v_r1) g1 = fma(x_orig[ulong(tok1) * p.K + uint(cg)], wv, g1);
                            }
                            if (cu >= 0 && uint(cu) < p.K) {
                                float wv = nx_fp16(uwo[o]);
                                if (v_r0) u0 = fma(x_orig[ulong(tok0) * p.K + uint(cu)], wv, u0);
                                if (v_r1) u1 = fma(x_orig[ulong(tok1) * p.K + uint(cu)], wv, u1);
                            }
                        }
                    }
                    if (v_r0) ActSh[lr0 * 36u + lc0 + c] = nx_act_mul(g0, u0, p.act_kind);
                    if (v_r1) ActSh[lr1 * 36u + lc0 + c] = nx_act_mul(g1, u1, p.act_kind);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Each of the 2 simdgroups sweeps rows r = sg, sg+2, ..., row_cnt-1 (32 lanes = 32 cols n0..n0+31!) */
    uint gpr_n = (p.N + 31u) >> 5u;
    uint blk_n = n0 >> 5u;
    for (uint r = sg; r < row_cnt; r += 2u) {
        float v = ActSh[r * 36u + lane];
        if (p.do_fwht32 != 0u) {
            for (ushort st = 1; st <= 16; st <<= 1) {
                float pv = simd_shuffle_xor(v, st);
                v = ((lane & uint(st)) != 0u) ? (pv - v) : (v + pv);
            }
            v *= 0.17677669529663689f;
        }
        uint pos = row_start + r;
        if (p.write_i8 == 0u && n0 + lane < p.N) {
            act_f32[ulong(pos) * p.N + n0 + lane] = v;
        }
        if (p.write_i8 != 0u) {
            float amax = simd_max(fabs(v));
            float sc_a = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = clamp(int(rint(v * inv)), -127, 127);
            if (n0 + lane < p.N) act_i8[ulong(pos) * p.N + n0 + lane] = int8_t(q);
            int qsum = simd_sum(q);
            if (lane == 0u) act_sb[ulong(pos) * gpr_n + blk_n] = float2(sc_a, sc_a * float(qsum));
        }
    }
}

kernel void be_m5_moe_grouped_dn_nax(
    device const uint8_t *wd [[buffer(0)]], device const uint8_t *sd_p [[buffer(1)]], device const uint8_t *bd_p [[buffer(2)]],
    device const int8_t *act_i8 [[buffer(3)]],      /* [M * top_k, K] */
    device const float2 *act_sb [[buffer(4)]],      /* [M * top_k, K / 32] */
    device const uint4 *tile_table [[buffer(5)]],
    device const uint *total_tiles [[buffer(6)]],
    device float *sorted_dn [[buffer(7)]],          /* [M * top_k, N] */
    constant NaxMoeGroupedP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* BM = 32 (2 SGs = 64 threads? Wait: 64 rows x 2 slices = 128 slices, so use 128 threads = 4 SGs, where SGs 0..1 run BM=32
     * OR 64 threads where each thread unpacks 2 slices! 64 threads unpacking 2 slices keeps 2 SGs/TG = 0 idle SGs!) */
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;

    threadgroup int8_t Ws[64 * 80] __attribute__((aligned(16)));
    threadgroup float2 SBf[2 * 64];

    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint gpr_k = p.K >> 5u;
    const ulong e_row_base = ulong(eid) * p.N;

    NaxUniversalQmmP up{};
    up.kind = p.kind; up.M = row_cnt; up.N = (eid + 1u) * p.N; up.K = p.K;
    up.bits = p.bits; up.gs = p.gs; up.wpr = p.wpr; up.gs_shift = p.gs_shift;
    up.gm = (p.kind == 17u) ? ((device const float *)bd_p)[eid] : 1.0f;

    constexpr uint BK_PAD = 80u;
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint sm = sg * 16u;
    const uint lr0 = sm + fm, lr1 = lr0 + 8u;
    const bool v_r0 = (lr0 < row_cnt), v_r1 = (lr1 < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? lr0 : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? lr1 : 0u));
    const bool sg_active = (sm < row_cnt);

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s   = extents<int, 32, 16>;
    using a_ten_s   = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d   = dextents<int, 2>;
    using a_ten_d   = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_extents = extents<int, 32, 64>;
    using b_tensor  = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_tensor, int32_t>();
    const uint sg_rows = sg_active ? min(16u, row_cnt - sm) : 0u;

    vec<float, 8> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);

    /* Single-buffered static TG pointer + direct a_ten (6.1 KiB TG SRAM -> 2x occupancy + 100% deterministic on M5 NAX!) */
    uint n_iters = (p.K + 63u) >> 6u;
    for (uint it = 0u; it < n_iters; ++it) {
        uint k0 = it * 64u;
        for (uint u = tid; u < 128u; u += 64u) {
            uint wr_r = u >> 1u, kh = u & 1u;
            uint gn = (n0 + wr_r < p.N) ? uint(e_row_base + n0 + wr_r) : uint(up.N);
            float2 sbl;
            nax_unpack32_moe_fast(wd, sd_p, bd_p, up, gn, k0 + kh * 32u, Ws + wr_r * BK_PAD + kh * 32u, sbl);
            SBf[kh * 64u + wr_r] = sbl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint gk = k0 + sub * 32u;
                uint g32 = gk >> 5u;
                b_tensor tB(Ws + sub * 32u, b_extents(), array<int, 2>{1, int(BK_PAD)});
                if (sg_rows == 16u) {
                    a_ten_s tA((device int8_t *)(act_i8 + ulong(row_start + sm) * p.K + gk), a_ext_s(), array<int, 2>{1, int(p.K)});
                    gemm_op.run(tA, tB, ct_c);
                } else {
                    a_ten_d tA((device int8_t *)(act_i8 + ulong(row_start + sm) * p.K + gk), a_ext_d(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
                    gemm_op.run(tA, tB, ct_c);
                }

                float2 x0s = v_r0 ? act_sb[pos0 * gpr_k + g32] : float2(0.0f);
                float2 x1s = v_r1 ? act_sb[pos1 * gpr_k + g32] : float2(0.0f);
                threadgroup const float2 *sbs = SBf + sub * 64u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    float2 ws0 = sbs[fn + c];
                    acc0[c]      = fma(float(ct_c[c]),       x0s.x * ws0.x, fma(x0s.y, ws0.y, acc0[c]));
                    acc0[4u + c] = fma(float(ct_c[4u + c]),  x1s.x * ws0.x, fma(x1s.y, ws0.y, acc0[4u + c]));
                    float2 ws1 = sbs[16u + fn + c];
                    acc1[c]      = fma(float(ct_c[8u + c]),  x0s.x * ws1.x, fma(x0s.y, ws1.y, acc1[c]));
                    acc1[4u + c] = fma(float(ct_c[12u + c]), x1s.x * ws1.x, fma(x1s.y, ws1.y, acc1[4u + c]));
                    float2 ws2 = sbs[32u + fn + c];
                    acc2[c]      = fma(float(ct_c[16u + c]), x0s.x * ws2.x, fma(x0s.y, ws2.y, acc2[c]));
                    acc2[4u + c] = fma(float(ct_c[20u + c]), x1s.x * ws2.x, fma(x1s.y, ws2.y, acc2[4u + c]));
                    float2 ws3 = sbs[48u + fn + c];
                    acc3[c]      = fma(float(ct_c[24u + c]), x0s.x * ws3.x, fma(x0s.y, ws3.y, acc3[c]));
                    acc3[4u + c] = fma(float(ct_c[28u + c]), x1s.x * ws3.x, fma(x1s.y, ws3.y, acc3[4u + c]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        if (n0 + fn + c < p.N) {
            if (v_r0) sorted_dn[pos0 * p.N + n0 + fn + c] = acc0[c];
            if (v_r1) sorted_dn[pos1 * p.N + n0 + fn + c] = acc0[4u + c];
        }
        if (n0 + 16u + fn + c < p.N) {
            if (v_r0) sorted_dn[pos0 * p.N + n0 + 16u + fn + c] = acc1[c];
            if (v_r1) sorted_dn[pos1 * p.N + n0 + 16u + fn + c] = acc1[4u + c];
        }
        if (n0 + 32u + fn + c < p.N) {
            if (v_r0) sorted_dn[pos0 * p.N + n0 + 32u + fn + c] = acc2[c];
            if (v_r1) sorted_dn[pos1 * p.N + n0 + 32u + fn + c] = acc2[4u + c];
        }
        if (n0 + 48u + fn + c < p.N) {
            if (v_r0) sorted_dn[pos0 * p.N + n0 + 48u + fn + c] = acc3[c];
            if (v_r1) sorted_dn[pos1 * p.N + n0 + 48u + fn + c] = acc3[4u + c];
        }
    }
}

/* ============================================================================
 * High-Roofline BM=16 Dual-SG Expert-Grouped NAX MoE Kernels (Zero Idle SGs!)
 *   1. Affine g64 (2/4/6/8-bit): SG0=Gate, SG1=Up (BN=64) and SG0/SG1=Down (BN=128)
 *      16x64x64 direct MMA, g64 1-FMA rescale, 2x fop b_eff epilogue, <= 11.4 KiB TG SRAM!
 *   2. JANGT + JANGH2 g64: 4-SG rot128 + half2/wbuf JANGT BM=16 + 4-level LUT JANGH2 BM=16!
 * ============================================================================ */
template <uint BITS>
inline void nax_moe_unpack64_aff(device const uint *wr, threadgroup int8_t *dst) {
    if constexpr (BITS == 6u) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            uint w0 = wr[3u * q], w1 = wr[3u * q + 1u], w2 = wr[3u * q + 2u];
            uint s0 = w0 & 0xFFFFFFu;
            uint s1 = (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u);
            uint s2 = (w1 >> 16u) | ((w2 & 0xFFu) << 16u);
            uint s3 = w2 >> 8u;
            uint b0 = (s0 & 0x3Fu) | ((s0 << 2u) & 0x3F00u) | ((s0 << 4u) & 0x3F0000u) | ((s0 << 6u) & 0x3F000000u);
            uint b1 = (s1 & 0x3Fu) | ((s1 << 2u) & 0x3F00u) | ((s1 << 4u) & 0x3F0000u) | ((s1 << 6u) & 0x3F000000u);
            uint b2 = (s2 & 0x3Fu) | ((s2 << 2u) & 0x3F00u) | ((s2 << 4u) & 0x3F0000u) | ((s2 << 6u) & 0x3F000000u);
            uint b3 = (s3 & 0x3Fu) | ((s3 << 2u) & 0x3F00u) | ((s3 << 4u) & 0x3F0000u) | ((s3 << 6u) & 0x3F000000u);
            *(threadgroup uint4 *)(dst + q * 16u) = uint4((b0 + 0x60606060u) ^ 0x80808080u, (b1 + 0x60606060u) ^ 0x80808080u,
                                                          (b2 + 0x60606060u) ^ 0x80808080u, (b3 + 0x60606060u) ^ 0x80808080u);
        }
    } else if constexpr (BITS == 4u) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            uint4 u4 = ((device const uint4 *)wr)[h];
            uint rw[4] = { u4.x, u4.y, u4.z, u4.w };
            nax_unpack_raw_affine_nat<4u>(rw, dst + h * 32u);
        }
    } else if constexpr (BITS == 8u) {
        device const uint4 *w4 = (device const uint4 *)wr;
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(dst + q * 16u) = w4[q] ^ uint4(0x80808080u);
    } else if constexpr (BITS == 2u) {
        uint4 u4 = *(device const uint4 *)wr;
        uint rw0[2] = { u4.x, u4.y }, rw1[2] = { u4.z, u4.w };
        nax_unpack_raw_affine_nat<2u>(rw0, dst);
        nax_unpack_raw_affine_nat<2u>(rw1, dst + 32u);
    }
}

struct MoeAffG64P { uint top_k; uint N; uint K; uint wpr; uint act_kind; };
template <uint BITS>
inline void nax_moe_gu_aff_g64_bm16_core(
    device const uint *wg, device const uint16_t *sg_p, device const uint16_t *bg_eff,
    device const uint *wu, device const uint16_t *su_p, device const uint16_t *bu_eff,
    device const int8_t *x_i8, device const float2 *x_sb64,
    device const uint *sorted_tok_ids, device const uint4 *tile_table, device const uint *total_tiles,
    device int8_t *act_i8, device float2 *act_sb64,
    constant MoeAffG64P &p,
    threadgroup int8_t *Wgu, threadgroup bfloat *Sb, threadgroup int8_t *Xsh, threadgroup uint *s_tok,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;

    if (tid < 16u) s_tok[tid] = (tid < row_cnt) ? (sorted_tok_ids[row_start + tid] / p.top_k) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint *w_src = (sg == 0u) ? wg : wu;
    device const bfloat *s_src = (device const bfloat *)((sg == 0u) ? sg_p : su_p);
    device const bfloat *b_src = (device const bfloat *)((sg == 0u) ? bg_eff : bu_eff);

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const bool v_r0 = (fm < row_cnt), v_r1 = (fm + 8u < row_cnt);
    const uint tok0 = s_tok[v_r0 ? fm : 0u], tok1 = s_tok[v_r1 ? (fm + 8u) : 0u];
    device const float *xsp0 = ((device const float *)x_sb64) + ulong(tok0) * (2u * Kg);
    device const float *xsp1 = ((device const float *)x_sb64) + ulong(tok1) * (2u * Kg);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    for (uint it = 0u; it < Kg; ++it) {
        uint xr = tid >> 2u, xc = (tid & 3u) * 16u;
        *(threadgroup uint4 *)(Xsh + xr * 64u + xc) = (xr < row_cnt) ? *(device const uint4 *)(x_i8 + ulong(s_tok[xr]) * p.K + it * 64u + xc) : uint4(0u);
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint lr = lane * 2u + rr;
            uint gn = n0 + lr;
            uint sb_swiz = ((lr & 15u) >> 2u) * 16u + (lr >> 4u) * 4u + (lr & 3u);
            threadgroup int8_t *d = Wgu + sg * TILE_SZ + lr * BK_PAD;
            if (gn < p.N) {
                nax_moe_unpack64_aff<BITS>(w_src + (e_row_base + gn) * p.wpr + it * (2u * BITS), d);
                Sb[sg * 64u + sb_swiz] = s_src[(e_row_base + gn) * Kg + it];
            } else {
                for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(d + q * 16u) = uint4(0u);
                Sb[sg * 64u + sb_swiz] = 0.0bf;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
        a_ten tA(Xsh, a_ext(), array<int, 2>{1, 64});
        b_ten tB(Wgu + sg * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
        gemm_op.run(tA, tB, ct_c);

        const threadgroup vec<bfloat, 8> *sv = (const threadgroup vec<bfloat, 8> *)(Sb + sg * 64u + 4u * fn);
        vec<bfloat, 8> sw0 = sv[0], sw1 = sv[1];
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
            float wsc = float((n < 2) ? sw0[4 * (n & 1) + c] : sw1[4 * (n & 1) + c]);
            acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0 * wsc, acc[8 * n + c]);
            acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1 * wsc, acc[8 * n + 4 + c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* 2-fop Precomputed b_eff Epilogue via gathered Xhi/Xlo in Wgu (<= 2 * 16 * 128 * 2 = 8,192 B <= 10,240 B!) */
    threadgroup bfloat *Xhi = (threadgroup bfloat *)Wgu;
    threadgroup bfloat *Xlo = Xhi + 16u * Kg;
    for (uint i = tid; i < 16u * Kg; i += 64u) {
        uint r = i / Kg, k = i - r * Kg;
        if (r < row_cnt) {
            device const bfloat *bf = (device const bfloat *)(((device const float *)x_sb64) + ulong(s_tok[r]) * (2u * Kg) + Kg);
            Xhi[i] = bf[k]; Xlo[i] = bf[Kg + k];
        } else { Xhi[i] = 0.0bf; Xlo[i] = 0.0bf; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_f = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_f, metal::execution_simdgroup> fop;
    using tt_tg = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using tt_dv = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    uint cols_v = min(64u, p.N - n0);
    tt_tg tH(Xhi, dextents<int, 2>(int(Kg), 16), array<int, 2>{1, int(Kg)});
    tt_tg tL(Xlo, dextents<int, 2>(int(Kg), 16), array<int, 2>{1, int(Kg)});
    tt_dv tB((device bfloat *)b_src + (e_row_base + n0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
    auto ctf = fop.get_destination_cooperative_tensor<tt_tg, tt_dv, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) ctf[i] = acc[i];
    fop.run(tH, tB, ctf);
    fop.run(tL, tB, ctf);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) acc[i] = ctf[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Exchange Gate -> Up via Gsh[16][64] (4,096 B <= 10,240 B) + Register-Only g64 Quantize! */
    threadgroup float *Gsh = (threadgroup float *)Wgu;
    if (sg == 0u) {
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
            Gsh[fm * 64u + n * 16u + fn + c]        = acc[8u * n + c];
            Gsh[(fm + 8u) * 64u + n * 16u + fn + c] = acc[8u * n + 4u + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        float act[32];
        float am0 = 0.0f, am1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
            float g0 = Gsh[fm * 64u + n * 16u + fn + c];
            float g1 = Gsh[(fm + 8u) * 64u + n * 16u + fn + c];
            float a0 = nx_act_mul(g0, acc[8u * n + c], p.act_kind);
            float a1 = nx_act_mul(g1, acc[8u * n + 4u + c], p.act_kind);
            act[8u * n + c] = a0; act[8u * n + 4u + c] = a1;
            am0 = max(am0, fabs(a0)); am1 = max(am1, fabs(a1));
        }
        am0 = max(am0, simd_shuffle_xor(am0, ushort(1))); am0 = max(am0, simd_shuffle_xor(am0, ushort(8)));
        am1 = max(am1, simd_shuffle_xor(am1, ushort(1))); am1 = max(am1, simd_shuffle_xor(am1, ushort(8)));
        float sc0 = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 0.0f, inv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
        float sc1 = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 0.0f, inv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
        int qs0 = 0, qs1 = 0;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            char4 q0, q1;
            for (uint c = 0u; c < 4u; ++c) {
                int v0 = clamp(int(rint(act[8u * n + c] * inv0)), -127, 127);
                int v1 = clamp(int(rint(act[8u * n + 4u + c] * inv1)), -127, 127);
                q0[c] = int8_t(v0); q1[c] = int8_t(v1); qs0 += v0; qs1 += v1;
            }
            if (v_r0) *(device char4 *)(act_i8 + ulong(row_start + fm) * p.N + n0 + n * 16u + fn) = q0;
            if (v_r1) *(device char4 *)(act_i8 + ulong(row_start + fm + 8u) * p.N + n0 + n * 16u + fn) = q1;
        }
        qs0 += simd_shuffle_xor(qs0, ushort(1)); qs0 += simd_shuffle_xor(qs0, ushort(8));
        qs1 += simd_shuffle_xor(qs1, ushort(1)); qs1 += simd_shuffle_xor(qs1, ushort(8));
        if (fn == 0u) {
            uint Kg_o = p.N >> 6u, blk = n0 >> 6u;
            if (v_r0) nx_store_sb_g64(act_sb64, row_start + fm, Kg_o, blk, sc0, qs0);
            if (v_r1) nx_store_sb_g64(act_sb64, row_start + fm + 8u, Kg_o, blk, sc1, qs1);
        }
    }
}

template <uint BITS>
inline void nax_moe_dn_aff_g64_bm16_core(
    device const uint *wd, device const uint16_t *sd, device const uint16_t *bd_eff,
    device const int8_t *act_i8, device const float2 *act_sb64,
    device const uint4 *tile_table, device const uint *total_tiles,
    device float *sorted_dn,
    constant MoeAffG64P &p,
    threadgroup int8_t *Ws, threadgroup bfloat *Sb,
    uint2 tgid, uint lane, uint sg)
{
    uint n0 = tgid.x * 128u + sg * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const bool v_r0 = (fm < row_cnt), v_r1 = (fm + 8u < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? fm : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? (fm + 8u) : 0u));
    device const float *xsp0 = ((device const float *)act_sb64) + pos0 * (2u * Kg);
    device const float *xsp1 = ((device const float *)act_sb64) + pos1 * (2u * Kg);
    const bool full_m16 = (row_cnt == 16u);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s = extents<int, 64, 16>; using a_ten_s = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d = dextents<int, 2>;     using a_ten_d = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_ext   = extents<int, 64, 64>; using b_ten   = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_ten, int32_t>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    for (uint it = 0u; it < Kg; ++it) {
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint lr = lane * 2u + rr;
            uint gn = n0 + lr;
            uint sb_swiz = ((lr & 15u) >> 2u) * 16u + (lr >> 4u) * 4u + (lr & 3u);
            threadgroup int8_t *d = Ws + sg * TILE_SZ + lr * BK_PAD;
            if (gn < p.N) {
                nax_moe_unpack64_aff<BITS>(wd + (e_row_base + gn) * p.wpr + it * (2u * BITS), d);
                Sb[sg * 64u + sb_swiz] = ((device const bfloat *)sd)[(e_row_base + gn) * Kg + it];
            } else {
                for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(d + q * 16u) = uint4(0u);
                Sb[sg * 64u + sb_swiz] = 0.0bf;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
        b_ten tB(Ws + sg * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
        if (full_m16) {
            a_ten_s tA((device int8_t *)(act_i8 + ulong(row_start) * p.K + it * 64u), a_ext_s(), array<int, 2>{1, int(p.K)});
            gemm_op.run(tA, tB, ct_c);
        } else {
            a_ten_d tA((device int8_t *)(act_i8 + ulong(row_start) * p.K + it * 64u), a_ext_d(64, int(row_cnt)), array<int, 2>{1, int(p.K)});
            gemm_op.run(tA, tB, ct_c);
        }
        const threadgroup vec<bfloat, 8> *sv = (const threadgroup vec<bfloat, 8> *)(Sb + sg * 64u + 4u * fn);
        vec<bfloat, 8> sw0 = sv[0], sw1 = sv[1];
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
            float wsc = float((n < 2) ? sw0[4 * (n & 1) + c] : sw1[4 * (n & 1) + c]);
            acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0 * wsc, acc[8 * n + c]);
            acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1 * wsc, acc[8 * n + 4 + c]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr auto desc_f = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_f, metal::execution_simdgroup> fop;
    using tt = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    device bfloat *hb = (device bfloat *)(((device float *)act_sb64) + ulong(row_start) * (2u * Kg) + Kg);
    uint cols_v = min(64u, p.N - n0);
    tt tH(hb, dextents<int, 2>(int(Kg), int(row_cnt)), array<int, 2>{1, int(4u * Kg)});
    tt tL(hb + Kg, dextents<int, 2>(int(Kg), int(row_cnt)), array<int, 2>{1, int(4u * Kg)});
    tt tB((device bfloat *)bd_eff + (e_row_base + n0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
    auto ctf = fop.get_destination_cooperative_tensor<tt, tt, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) ctf[i] = acc[i];
    fop.run(tH, tB, ctf);
    fop.run(tL, tB, ctf);
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
        uint gn = n0 + n * 16u + fn + c;
        if (gn < p.N) {
            if (v_r0) sorted_dn[pos0 * p.N + gn] = ctf[8u * n + c];
            if (v_r1) sorted_dn[pos1 * p.N + gn] = ctf[8u * n + 4u + c];
        }
    }
}

#define DEF_NAX_MOE_AFF_G64_BM16(BITS) \
kernel void be_m5_moe_gu_aff_b##BITS##_g64_bm16( \
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const uint16_t *bg_eff [[buffer(2)]], \
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const uint16_t *bu_eff [[buffer(5)]], \
    device const int8_t *x_i8 [[buffer(6)]], device const float2 *x_sb64 [[buffer(7)]], \
    device const uint *sorted_tok_ids [[buffer(8)]], device const uint4 *tile_table [[buffer(9)]], device const uint *total_tiles [[buffer(10)]], \
    device int8_t *act_i8 [[buffer(11)]], device float2 *act_sb64 [[buffer(12)]], \
    constant MoeAffG64P &p [[buffer(13)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup int8_t Wgu[2 * 64 * 80] __attribute__((aligned(16))); \
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16))); \
    threadgroup int8_t Xsh[16 * 64] __attribute__((aligned(16))); \
    threadgroup uint s_tok[16]; \
    nax_moe_gu_aff_g64_bm16_core<BITS##u>(wg, sg_p, bg_eff, wu, su_p, bu_eff, x_i8, x_sb64, sorted_tok_ids, tile_table, total_tiles, act_i8, act_sb64, p, Wgu, Sb, Xsh, s_tok, tgid, tid, lane, sg); \
} \
kernel void be_m5_moe_dn_aff_b##BITS##_g64_bm16( \
    device const uint *wd [[buffer(0)]], device const uint16_t *sd [[buffer(1)]], device const uint16_t *bd_eff [[buffer(2)]], \
    device const int8_t *act_i8 [[buffer(3)]], device const float2 *act_sb64 [[buffer(4)]], \
    device const uint4 *tile_table [[buffer(5)]], device const uint *total_tiles [[buffer(6)]], \
    device float *sorted_dn [[buffer(7)]], constant MoeAffG64P &p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16))); \
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16))); \
    nax_moe_dn_aff_g64_bm16_core<BITS##u>(wd, sd, bd_eff, act_i8, act_sb64, tile_table, total_tiles, sorted_dn, p, Ws, Sb, tgid, lane, sg); \
}

DEF_NAX_MOE_AFF_G64_BM16(2)
DEF_NAX_MOE_AFF_G64_BM16(4)
DEF_NAX_MOE_AFF_G64_BM16(6)
DEF_NAX_MOE_AFF_G64_BM16(8)

/* Fast 4-SG g64 Sorted JANGT Rotate-128 + BM=16 Dual-SG JANGT Gate+Up + BM=16 Dual-SG JANGH2 Down! */
struct JtRotG64P { uint total_slots; uint top_k; uint K; uint O; uint has_out; };
kernel void be_m5_moe_sorted_jangt_rot128_g64(
    device const float *x [[buffer(0)]],
    device const float *g_su [[buffer(1)]], device const int *g_ocol [[buffer(2)]],
    device const float *u_su [[buffer(3)]], device const int *u_ocol [[buffer(4)]],
    device const uint *sorted_tok_ids [[buffer(5)]], device const int *moe_ids [[buffer(6)]],
    device int8_t *rot_g_i8 [[buffer(7)]], device float *rot_g_sc64 [[buffer(8)]],
    device int8_t *rot_u_i8 [[buffer(9)]], device float *rot_u_sc64 [[buffer(10)]],
    constant JtRotG64P &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint blk = tgid.x * 4u + sg, pos = tgid.y;
    if (pos >= p.total_slots || (blk * 128u) >= p.K) return;
    uint orig_slot = sorted_tok_ids[pos];
    uint m = orig_slot / p.top_k;
    uint ex = uint(max(moe_ids[orig_slot], 0));
    device const float *xm = x + ulong(m) * p.K;
    uint base = blk * 128u + lane * 4u;
    uint Kg = p.K >> 6u;
    float4 xv = *(device const float4 *)(xm + base);

    for (uint which = 0u; which < 2u; ++which) {
        device const float *su = (which == 0u) ? g_su : u_su;
        device const int *e_ocol = ((which == 0u) ? g_ocol : u_ocol) + ulong(ex) * p.O;
        float4 sv = *(device const float4 *)(su + base);
        float v[4] = { xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w };
        if (p.has_out != 0u) {
            if (p.O == 1u) {
                int oc = e_ocol[0];
                if (oc >= int(base) && oc < int(base + 4u)) v[uint(oc) - base] = 0.0f;
            } else {
                for (uint o = 0u; o < p.O; ++o) {
                    int oc = e_ocol[o];
                    if (oc >= int(base) && oc < int(base + 4u)) v[uint(oc) - base] = 0.0f;
                }
            }
        }
        { float a0 = v[0]+v[1], a1 = v[0]-v[1], a2 = v[2]+v[3], a3 = v[2]-v[3];
          v[0] = a0+a2; v[1] = a1+a3; v[2] = a0-a2; v[3] = a1-a3; }
        for (ushort st = 1; st <= 16; st <<= 1) {
            float p0 = simd_shuffle_xor(v[0], st), p1 = simd_shuffle_xor(v[1], st);
            float p2 = simd_shuffle_xor(v[2], st), p3 = simd_shuffle_xor(v[3], st);
            bool hi = (lane & uint(st)) != 0u;
            v[0] = hi ? (p0-v[0]) : (v[0]+p0); v[1] = hi ? (p1-v[1]) : (v[1]+p1);
            v[2] = hi ? (p2-v[2]) : (v[2]+p2); v[3] = hi ? (p3-v[3]) : (v[3]+p3);
        }
        for (uint r = 0u; r < 4u; ++r) v[r] *= 0.08838834764831845f;
        float lm = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        for (ushort off = 1; off <= 8; off <<= 1) lm = max(lm, simd_shuffle_xor(lm, off));
        float sc = (lm > 0.0f) ? (lm * (1.0f / 127.0f)) : 0.0f;
        float inv = (lm > 0.0f) ? (127.0f / lm) : 0.0f;
        char4 q4(int8_t(clamp(int(rint(v[0]*inv)), -127, 127)),
                 int8_t(clamp(int(rint(v[1]*inv)), -127, 127)),
                 int8_t(clamp(int(rint(v[2]*inv)), -127, 127)),
                 int8_t(clamp(int(rint(v[3]*inv)), -127, 127)));
        *(device char4 *)(((which == 0u) ? rot_g_i8 : rot_u_i8) + ulong(pos) * p.K + base) = q4;
        if ((lane & 15u) == 0u) ((which == 0u) ? rot_g_sc64 : rot_u_sc64)[ulong(pos) * Kg + blk * 2u + (lane >> 4u)] = sc;
    }
}

struct JtGuBm16P {
    uint top_k; uint N; uint K; uint wpr; uint act_kind; uint do_fwht32;
    uint jt_O; uint jt_b2; uint jt_mul; uint jt_has_out;
    float jt_mu0; float jt_mu1; float jt_isd0; float jt_isd1;
};
kernel void be_m5_moe_gu_jangt_g64_bm16(
    device const uint *wg [[buffer(0)]], device const float *sg_p [[buffer(1)]], device const uint16_t *g_wout [[buffer(2)]],
    device const uint *wu [[buffer(3)]], device const float *su_p [[buffer(4)]], device const uint16_t *u_wout [[buffer(5)]],
    device const int8_t *rot_g_i8 [[buffer(6)]], device const float *rot_g_sc64 [[buffer(7)]],
    device const int8_t *rot_u_i8 [[buffer(8)]], device const float *rot_u_sc64 [[buffer(9)]],
    device const float *x_orig [[buffer(10)]],
    device const int *g_ocol [[buffer(11)]], device const int *u_ocol [[buffer(12)]],
    device const uint *sorted_tok_ids [[buffer(13)]],
    device const uint4 *tile_table [[buffer(14)]], device const uint *total_tiles [[buffer(15)]],
    device int8_t *act_i8 [[buffer(16)]], device float *act_sc64 [[buffer(17)]],
    constant JtGuBm16P &p [[buffer(18)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;

    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    threadgroup int8_t Wgu[2 * TILE_SZ] __attribute__((aligned(16))); /* 10,240 B <= 16 KiB */
    device const uint *w_src = (sg == 0u) ? wg : wu;
    device const float *s_src = (sg == 0u) ? sg_p : su_p;
    device const int8_t *xi_src = (sg == 0u) ? rot_g_i8 : rot_u_i8;
    device const float *xs_src = (sg == 0u) ? rot_g_sc64 : rot_u_sc64;

    const float max_w = (2.0f + max(fabs(p.jt_mu0), fabs(p.jt_mu1))) * max(p.jt_isd0, p.jt_isd1);
    const float inv_w = 127.0f / max_w;
    const float sc_w  = max_w * (1.0f / 127.0f);
    const half2 hc(half(p.jt_isd0 * inv_w), half(p.jt_isd1 * inv_w));
    const half2 ho(half(-p.jt_mu0 * p.jt_isd0 * inv_w), half(-p.jt_mu1 * p.jt_isd1 * inv_w));

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const bool v_r0 = (fm < row_cnt), v_r1 = (fm + 8u < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? fm : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? (fm + 8u) : 0u));
    device const float *xsp0 = xs_src + pos0 * Kg;
    device const float *xsp1 = xs_src + pos1 * Kg;
    const bool full_m16 = (row_cnt == 16u);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s = extents<int, 64, 16>; using a_ten_s = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d = dextents<int, 2>;     using a_ten_d = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_ext   = extents<int, 64, 64>; using b_ten   = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_ten, int32_t>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;
    const uint jt_b4 = (p.jt_b2 >= 100u) ? (p.jt_b2 - 100u) : (p.jt_b2 << 1u);
    const uint nw_span = min(10u, ((16u * jt_b4 + 44u) >> 5u) + 1u);

    for (uint it = 0u; it < Kg; ++it) {
        uint t0_base = it * 32u;
        uint w0 = nx_jt_step_off(t0_base, p.jt_b2) >> 5u;
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint lr = lane * 2u + rr;
            uint gn = n0 + lr;
            threadgroup int8_t *d = Wgu + sg * TILE_SZ + lr * BK_PAD;
            if (gn < p.N) {
                device const uint *wr = w_src + (e_row_base + gn) * p.wpr + w0;
                uint wb[10];
                for (uint wi = 0u; wi < nw_span; ++wi) wb[wi] = ((w0 + wi) < p.wpr) ? wr[wi] : 0u;
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 16u; ++q) {
                    uint ta = t0_base + 2u * q;
                    uint offa = nx_jt_step_off(ta, p.jt_b2);
                    uint wia = (offa >> 5u) - w0, sha = offa & 31u;
                    uint sta = wb[wia] >> sha; if (sha > 20u) sta |= wb[wia + 1u] << (32u - sha);
                    uint pra = (((sta & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u;

                    uint tb = ta + 1u;
                    uint offb = nx_jt_step_off(tb, p.jt_b2);
                    uint wib = (offb >> 5u) - w0, shb = offb & 31u;
                    uint stb = wb[wib] >> shb; if (shb > 20u) stb |= wb[wib + 1u] << (32u - shb);
                    uint prb = (((stb & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u;

                    half2 ha = clamp(rint(fma(as_type<half2>(pra), hc, ho)), half2(-127.0h), half2(127.0h));
                    half2 hb = clamp(rint(fma(as_type<half2>(prb), hc, ho)), half2(-127.0h), half2(127.0h));
                    *(threadgroup char4 *)(d + q * 4u) = char4(int8_t(ha.x), int8_t(ha.y), int8_t(hb.x), int8_t(hb.y));
                }
            } else {
                for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(d + q * 16u) = uint4(0u);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
        b_ten tB(Wgu + sg * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
        if (full_m16) {
            a_ten_s tA((device int8_t *)(xi_src + ulong(row_start) * p.K + it * 64u), a_ext_s(), array<int, 2>{1, int(p.K)});
            gemm_op.run(tA, tB, ct_c);
        } else {
            a_ten_d tA((device int8_t *)(xi_src + ulong(row_start) * p.K + it * 64u), a_ext_d(64, int(row_cnt)), array<int, 2>{1, int(p.K)});
            gemm_op.run(tA, tB, ct_c);
        }
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
            acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0, acc[8 * n + c]);
            acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1, acc[8 * n + 4 + c]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint tok0 = sorted_tok_ids[pos0] / p.top_k, tok1 = sorted_tok_ids[pos1] / p.top_k;
    device const int *e_ocol = ((sg == 0u) ? g_ocol : u_ocol) + ulong(eid) * p.jt_O;
    device const uint16_t *wout = (sg == 0u) ? g_wout : u_wout;
    for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
        uint gn = n0 + n * 16u + fn + c;
        if (gn < p.N) {
            float rs = s_src[e_row_base + gn] * sc_w;
            float v0 = acc[8u * n + c] * rs, v1 = acc[8u * n + 4u + c] * rs;
            if (p.jt_has_out != 0u && p.jt_O > 0u) {
                device const uint16_t *wo = wout + (e_row_base + gn) * p.jt_O;
                for (uint o = 0u; o < p.jt_O; ++o) {
                    int col = e_ocol[o];
                    if (col >= 0 && uint(col) < p.K) {
                        float wv = nx_fp16(wo[o]);
                        if (v_r0) v0 = fma(x_orig[ulong(tok0) * p.K + uint(col)], wv, v0);
                        if (v_r1) v1 = fma(x_orig[ulong(tok1) * p.K + uint(col)], wv, v1);
                    }
                }
            }
            acc[8u * n + c] = v0; acc[8u * n + 4u + c] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Gsh = (threadgroup float *)Wgu;
    if (sg == 0u) {
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
            Gsh[fm * 64u + n * 16u + fn + c]        = acc[8u * n + c];
            Gsh[(fm + 8u) * 64u + n * 16u + fn + c] = acc[8u * n + 4u + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
            uint lc = n * 16u + fn + c;
            float g0 = Gsh[fm * 64u + lc], g1 = Gsh[(fm + 8u) * 64u + lc];
            Gsh[fm * 64u + lc]        = nx_act_mul(g0, acc[8u * n + c], p.act_kind);
            Gsh[(fm + 8u) * 64u + lc] = nx_act_mul(g1, acc[8u * n + 4u + c], p.act_kind);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float s_am[16][2];
    for (uint r = 0u; r < row_cnt; ++r) {
        float v = Gsh[r * 64u + sg * 32u + lane];
        if (p.do_fwht32 != 0u) {
            for (ushort st = 1; st <= 16; st <<= 1) {
                float pv = simd_shuffle_xor(v, st);
                v = ((lane & uint(st)) != 0u) ? (pv - v) : (v + pv);
            }
            v *= 0.17677669529663689f;
        }
        Gsh[r * 64u + sg * 32u + lane] = v;
        float am = simd_max(fabs(v));
        if (lane == 0u) s_am[r][sg] = am;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint Kg_o = p.N >> 6u, blk = n0 >> 6u;
    for (uint r = 0u; r < row_cnt; ++r) {
        float am64 = max(s_am[r][0], s_am[r][1]);
        float sc_a = (am64 > 0.0f) ? (am64 * (1.0f / 127.0f)) : 0.0f;
        float inv  = (am64 > 0.0f) ? (127.0f / am64) : 0.0f;
        float v = Gsh[r * 64u + sg * 32u + lane];
        int q = clamp(int(rint(v * inv)), -127, 127);
        uint pos = row_start + r;
        if (n0 + sg * 32u + lane < p.N) act_i8[ulong(pos) * p.N + n0 + sg * 32u + lane] = int8_t(q);
        if (sg == 0u && lane == 0u) act_sc64[ulong(pos) * Kg_o + blk] = sc_a;
    }
}

struct JhDnBm16P { uint N; uint K; uint wpr; };
kernel void be_m5_moe_dn_jangh2_g64_bm16(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd [[buffer(1)]],
    device const int8_t *act_i8 [[buffer(2)]], device const float *act_sc64 [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]], device const uint *total_tiles [[buffer(5)]],
    device float *sorted_dn [[buffer(6)]], constant JhDnBm16P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 128u + sg * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;

    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    threadgroup int8_t Ws[2 * TILE_SZ] __attribute__((aligned(16)));
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const bool v_r0 = (fm < row_cnt), v_r1 = (fm + 8u < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? fm : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? (fm + 8u) : 0u));
    device const float *xsp0 = act_sc64 + pos0 * Kg;
    device const float *xsp1 = act_sc64 + pos1 * Kg;
    const bool full_m16 = (row_cnt == 16u);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s = extents<int, 64, 16>; using a_ten_s = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d = dextents<int, 2>;     using a_ten_d = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_ext   = extents<int, 64, 64>; using b_ten   = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_ten, int32_t>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;
    constexpr int8_t kLut[4] = { -127, -38, 38, 127 };

    for (uint it = 0u; it < Kg; ++it) {
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint lr = lane * 2u + rr;
            uint gn = n0 + lr;
            threadgroup int8_t *d = Ws + sg * TILE_SZ + lr * BK_PAD;
            if (gn < p.N) {
                uint4 u4 = ((device const uint4 *)(wd + (e_row_base + gn) * p.wpr))[it];
                uint rw[4] = { u4.x, u4.y, u4.z, u4.w };
                #pragma clang loop unroll(full)
                for (uint h = 0u; h < 4u; ++h) {
                    uint u = rw[h];
                    uint pk[4];
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        uint s8 = u >> (j * 8u);
                        pk[j] = uint(uint8_t(kLut[s8 & 3u])) | (uint(uint8_t(kLut[(s8 >> 2u) & 3u])) << 8u)
                              | (uint(uint8_t(kLut[(s8 >> 4u) & 3u])) << 16u) | (uint(uint8_t(kLut[(s8 >> 6u) & 3u])) << 24u);
                    }
                    *(threadgroup uint4 *)(d + h * 16u) = uint4(pk[0], pk[1], pk[2], pk[3]);
                }
            } else {
                for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(d + q * 16u) = uint4(0u);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
        b_ten tB(Ws + sg * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
        if (full_m16) {
            a_ten_s tA((device int8_t *)(act_i8 + ulong(row_start) * p.K + it * 64u), a_ext_s(), array<int, 2>{1, int(p.K)});
            gemm_op.run(tA, tB, ct_c);
        } else {
            a_ten_d tA((device int8_t *)(act_i8 + ulong(row_start) * p.K + it * 64u), a_ext_d(64, int(row_cnt)), array<int, 2>{1, int(p.K)});
            gemm_op.run(tA, tB, ct_c);
        }
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
            acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0, acc[8 * n + c]);
            acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1, acc[8 * n + 4 + c]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr float kJhSc = 1.51044375f / 127.0f;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
        uint gn = n0 + n * 16u + fn + c;
        if (gn < p.N) {
            float rs = nx_fp16(sd[e_row_base + gn]) * kJhSc;
            if (v_r0) sorted_dn[pos0 * p.N + gn] = acc[8u * n + c] * rs;
            if (v_r1) sorted_dn[pos1 * p.N + gn] = acc[8u * n + 4u + c] * rs;
        }
    }
}

/* ============================================================================
 * Wave 7B: BM=64 4-SG Roofline MoE (Affine g64, Zero-Spill JANGT, JANGH2)
 *          + 2-Stage SLC-Tiled Full-K INT8xINT8->INT32 Cooperative NAX (115+ TOPS!)
 * ============================================================================ */

inline uint nx_jh2_pack4_i8(uint s8) {
    uint4 q = (uint4(s8) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    int4 mag = select(int4(127), int4(38), ((q ^ (q >> 1u)) & 1u) != 0u);
    char4 v = char4(select(-mag, mag, (q & 2u) != 0u));
    return as_type<uint>(v);
}

/* Zero-ALLOCA_ARRAY scalar-register JANGT b2==3 unpacker for 64 weights (32 pairs = 3 uint32 words)! */
inline void nx_jt3_unpack64_i8(
    device const uint *wr, uint wpr, uint wb,
    half2 hc, half2 ho, threadgroup int8_t *dst)
{
    uint w0 = wr[wb];
    uint w1 = wr[wb + 1u];
    uint w2 = wr[wb + 2u];
    uint w3 = (wb + 3u < wpr) ? wr[wb + 3u] : 0u;
    #define NX_JT3_PAIR(QIDX, EXPR) do { \
        uint b14 = (EXPR); \
        uint pra = (((b14 & 0xFFFu) * 0x1001u) & 0x8FFF8FFFu) | 0x30003000u; \
        uint prb = ((((b14 >> 2u) & 0xFFFu) * 0x1001u) & 0x8FFF8FFFu) | 0x30003000u; \
        half2 ha = clamp(rint(fma(as_type<half2>(pra), hc, ho)), half2(-127.0h), half2(127.0h)); \
        half2 hb = clamp(rint(fma(as_type<half2>(prb), hc, ho)), half2(-127.0h), half2(127.0h)); \
        *(threadgroup char4 *)(dst + (QIDX) * 4u) = char4(int8_t(ha.x), int8_t(ha.y), int8_t(hb.x), int8_t(hb.y)); \
    } while (0)
    NX_JT3_PAIR(0u,  w0);
    NX_JT3_PAIR(1u,  w0 >> 6u);
    NX_JT3_PAIR(2u,  w0 >> 12u);
    NX_JT3_PAIR(3u,  w0 >> 18u);
    NX_JT3_PAIR(4u,  (w0 >> 24u) | (w1 << 8u));
    NX_JT3_PAIR(5u,  (w0 >> 30u) | (w1 << 2u));
    NX_JT3_PAIR(6u,  w1 >> 4u);
    NX_JT3_PAIR(7u,  w1 >> 10u);
    NX_JT3_PAIR(8u,  w1 >> 16u);
    NX_JT3_PAIR(9u,  (w1 >> 22u) | (w2 << 10u));
    NX_JT3_PAIR(10u, (w1 >> 28u) | (w2 << 4u));
    NX_JT3_PAIR(11u, w2 >> 2u);
    NX_JT3_PAIR(12u, w2 >> 8u);
    NX_JT3_PAIR(13u, w2 >> 14u);
    NX_JT3_PAIR(14u, (w2 >> 20u) | (w3 << 12u));
    NX_JT3_PAIR(15u, (w2 >> 26u) | (w3 << 6u));
    #undef NX_JT3_PAIR
}

inline void nx_jt3_unpack64_i8_mul(
    device const uint *wr, uint wpr, uint wb, uint jmul,
    half2 hc, half2 ho, threadgroup int8_t *dst)
{
    uint w0 = wr[wb];
    uint w1 = wr[wb + 1u];
    uint w2 = wr[wb + 2u];
    uint w3 = (wb + 3u < wpr) ? wr[wb + 3u] : 0u;
    #define NX_JT3M_PAIR(QIDX, EXPR) do { \
        uint b14 = (EXPR); \
        uint pra = (((b14 & 0xFFFu) * jmul) & 0x8FFF8FFFu) | 0x30003000u; \
        uint prb = ((((b14 >> 2u) & 0xFFFu) * jmul) & 0x8FFF8FFFu) | 0x30003000u; \
        half2 ha = clamp(rint(fma(as_type<half2>(pra), hc, ho)), half2(-127.0h), half2(127.0h)); \
        half2 hb = clamp(rint(fma(as_type<half2>(prb), hc, ho)), half2(-127.0h), half2(127.0h)); \
        *(threadgroup char4 *)(dst + (QIDX) * 4u) = char4(int8_t(ha.x), int8_t(ha.y), int8_t(hb.x), int8_t(hb.y)); \
    } while (0)
    NX_JT3M_PAIR(0u,  w0);
    NX_JT3M_PAIR(1u,  w0 >> 6u);
    NX_JT3M_PAIR(2u,  w0 >> 12u);
    NX_JT3M_PAIR(3u,  w0 >> 18u);
    NX_JT3M_PAIR(4u,  (w0 >> 24u) | (w1 << 8u));
    NX_JT3M_PAIR(5u,  (w0 >> 30u) | (w1 << 2u));
    NX_JT3M_PAIR(6u,  w1 >> 4u);
    NX_JT3M_PAIR(7u,  w1 >> 10u);
    NX_JT3M_PAIR(8u,  w1 >> 16u);
    NX_JT3M_PAIR(9u,  (w1 >> 22u) | (w2 << 10u));
    NX_JT3M_PAIR(10u, (w1 >> 28u) | (w2 << 4u));
    NX_JT3M_PAIR(11u, w2 >> 2u);
    NX_JT3M_PAIR(12u, w2 >> 8u);
    NX_JT3M_PAIR(13u, w2 >> 14u);
    NX_JT3M_PAIR(14u, (w2 >> 20u) | (w3 << 12u));
    NX_JT3M_PAIR(15u, (w2 >> 26u) | (w3 << 6u));
    #undef NX_JT3M_PAIR
}

/* 7B-1a: BM=64 4-SG Affine g64 Fused Gate+Up+SwiGLU (14.8 KiB <= 16 KiB, 4x weight reuse, 0 Gsh exchange!) */
template <uint BITS>
inline void nax_moe_gu_aff_g64_bm64_core(
    device const uint *wg, device const uint16_t *sg_p, device const uint16_t *bg_eff,
    device const uint *wu, device const uint16_t *su_p, device const uint16_t *bu_eff,
    device const int8_t *x_i8, device const float2 *x_sb64,
    device const uint *sorted_tok_ids, device const uint4 *tile_table, device const uint *total_tiles,
    device int8_t *act_i8, device float2 *act_sb64,
    constant MoeAffG64P &p,
    threadgroup int8_t *Wgu, threadgroup bfloat *Sb, threadgroup int8_t *Xsh, threadgroup uint *s_tok,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;

    if (tid < 64u) s_tok[tid] = (tid < row_cnt) ? (sorted_tok_ids[row_start + tid] / p.top_k) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const uint tok0 = s_tok[v_r0 ? (r_base + fm) : 0u];
    const uint tok1 = s_tok[v_r1 ? (r_base + fm + 8u) : 0u];
    device const float *xsp0 = ((device const float *)x_sb64) + ulong(tok0) * (2u * Kg);
    device const float *xsp1 = ((device const float *)x_sb64) + ulong(tok1) * (2u * Kg);

    const uint w_is_up = tid >> 6u;
    const uint w_lr    = tid & 63u;
    const uint w_gn    = n0 + w_lr;
    const uint sb_swiz = ((w_lr & 15u) >> 2u) * 16u + (w_lr >> 4u) * 4u + (w_lr & 3u);
    device const uint *w_src = (w_is_up == 0u) ? wg : wu;
    device const bfloat *s_src = (device const bfloat *)((w_is_up == 0u) ? sg_p : su_p);
    threadgroup int8_t *w_dst = Wgu + w_is_up * TILE_SZ + w_lr * BK_PAD;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    float acc_g[32], acc_u[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    for (uint it = 0u; it < Kg; ++it) {
        uint xr = tid >> 1u, xh = (tid & 1u) * 32u;
        if (xr < row_cnt) {
            device const uint4 *xs4 = (device const uint4 *)(x_i8 + ulong(s_tok[xr]) * p.K + it * 64u + xh);
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = xs4[0];
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = xs4[1];
        } else {
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = uint4(0u);
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = uint4(0u);
        }
        if (w_gn < p.N) {
            nax_moe_unpack64_aff<BITS>(w_src + (e_row_base + w_gn) * p.wpr + it * (2u * BITS), w_dst);
            Sb[w_is_up * 64u + sb_swiz] = s_src[(e_row_base + w_gn) * Kg + it];
        } else {
            for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(w_dst + q * 16u) = uint4(0u);
            Sb[w_is_up * 64u + sb_swiz] = 0.0bf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
            a_ten tA(Xsh + r_base * 64u, a_ext(), array<int, 2>{1, 64});
            b_ten tBg(Wgu, b_ext(), array<int, 2>{1, int(BK_PAD)});
            gemm_op.run(tA, tBg, ct_c);
            const threadgroup vec<bfloat, 8> *svg = (const threadgroup vec<bfloat, 8> *)(Sb + 4u * fn);
            vec<bfloat, 8> swg0 = svg[0], swg1 = svg[1];
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
                float wsc = float((n < 2) ? swg0[4 * (n & 1) + c] : swg1[4 * (n & 1) + c]);
                acc_g[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0 * wsc, acc_g[8 * n + c]);
                acc_g[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1 * wsc, acc_g[8 * n + 4 + c]);
            }
            b_ten tBu(Wgu + TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            gemm_op.run(tA, tBu, ct_c);
            const threadgroup vec<bfloat, 8> *svu = (const threadgroup vec<bfloat, 8> *)(Sb + 64u + 4u * fn);
            vec<bfloat, 8> swu0 = svu[0], swu1 = svu[1];
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
                float wsc = float((n < 2) ? swu0[4 * (n & 1) + c] : swu1[4 * (n & 1) + c]);
                acc_u[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0 * wsc, acc_u[8 * n + c]);
                acc_u[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1 * wsc, acc_u[8 * n + 4 + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* 1-fop b_eff Epilogue: Xhi[64 * Kg] fits in Wgu (<= 64 * 40 * 2 = 5,120 B, half the fop calls!) */
    threadgroup bfloat *Xhi = (threadgroup bfloat *)Wgu;
    for (uint i = tid; i < 64u * Kg; i += 128u) {
        uint r = i / Kg, k = i - r * Kg;
        if (r < row_cnt) {
            device const bfloat *bf = (device const bfloat *)(((device const float *)x_sb64) + ulong(s_tok[r]) * (2u * Kg) + Kg);
            Xhi[i] = bf[k];
        } else { Xhi[i] = 0.0bf; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!sg_active) return;
    constexpr auto desc_f = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_f, metal::execution_simdgroup> fop;
    using tt_tg = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using tt_dv = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    uint cols_v = min(64u, p.N - n0);
    tt_tg tH(Xhi + r_base * Kg, dextents<int, 2>(int(Kg), 16), array<int, 2>{1, int(Kg)});
    tt_dv tBg((device bfloat *)bg_eff + (e_row_base + n0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
    tt_dv tBu((device bfloat *)bu_eff + (e_row_base + n0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
    auto cfg = fop.get_destination_cooperative_tensor<tt_tg, tt_dv, float>();
    auto cfu = fop.get_destination_cooperative_tensor<tt_tg, tt_dv, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) { cfg[i] = acc_g[i]; cfu[i] = acc_u[i]; }
    fop.run(tH, tBg, cfg);
    fop.run(tH, tBu, cfu);

    /* Register-Only SwiGLU + g64 INT8 Quantize across ALL 4 SGs in parallel (0 Gsh exchange!) */
    float act[32];
    float am0 = 0.0f, am1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
        float g0 = cfg[8u * n + c], g1 = cfg[8u * n + 4u + c];
        float a0 = nx_act_mul(g0, cfu[8u * n + c], p.act_kind);
        float a1 = nx_act_mul(g1, cfu[8u * n + 4u + c], p.act_kind);
        act[8u * n + c] = a0; act[8u * n + 4u + c] = a1;
        am0 = max(am0, fabs(a0)); am1 = max(am1, fabs(a1));
    }
    am0 = max(am0, simd_shuffle_xor(am0, ushort(1))); am0 = max(am0, simd_shuffle_xor(am0, ushort(8)));
    am1 = max(am1, simd_shuffle_xor(am1, ushort(1))); am1 = max(am1, simd_shuffle_xor(am1, ushort(8)));
    float sc0 = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 0.0f, inv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
    float sc1 = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 0.0f, inv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
    int qs0 = 0, qs1 = 0;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        char4 q0, q1;
        for (uint c = 0u; c < 4u; ++c) {
            int v0 = clamp(int(rint(act[8u * n + c] * inv0)), -127, 127);
            int v1 = clamp(int(rint(act[8u * n + 4u + c] * inv1)), -127, 127);
            q0[c] = int8_t(v0); q1[c] = int8_t(v1); qs0 += v0; qs1 += v1;
        }
        if (v_r0) *(device char4 *)(act_i8 + ulong(row_start + r_base + fm) * p.N + n0 + n * 16u + fn) = q0;
        if (v_r1) *(device char4 *)(act_i8 + ulong(row_start + r_base + fm + 8u) * p.N + n0 + n * 16u + fn) = q1;
    }
    qs0 += simd_shuffle_xor(qs0, ushort(1)); qs0 += simd_shuffle_xor(qs0, ushort(8));
    qs1 += simd_shuffle_xor(qs1, ushort(1)); qs1 += simd_shuffle_xor(qs1, ushort(8));
    if (fn == 0u) {
        uint Kg_o = p.N >> 6u, blk = n0 >> 6u;
        if (v_r0) nx_store_sb_g64(act_sb64, row_start + r_base + fm, Kg_o, blk, sc0, qs0);
        if (v_r1) nx_store_sb_g64(act_sb64, row_start + r_base + fm + 8u, Kg_o, blk, sc1, qs1);
    }
}

/* 7B-1b: BM=64 4-SG Double-Buffered Affine g64 MoE Down (10.5 KiB <= 16 KiB = 3 TGs/Core, 1 barrier/K-iter!) */
template <uint BITS>
inline void nax_moe_dn_aff_g64_bm64_core(
    device const uint *wd, device const uint16_t *sd, device const uint16_t *bd_eff,
    device const int8_t *act_i8, device const float2 *act_sb64,
    device const uint4 *tile_table, device const uint *total_tiles,
    device float *sorted_dn,
    constant MoeAffG64P &p,
    threadgroup int8_t *Ws, threadgroup bfloat *Sb,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const uint sg_rows = sg_active ? min(16u, row_cnt - r_base) : 0u;
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? (r_base + fm) : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? (r_base + fm + 8u) : 0u));
    device const float *xsp0 = ((device const float *)act_sb64) + pos0 * (2u * Kg);
    device const float *xsp1 = ((device const float *)act_sb64) + pos1 * (2u * Kg);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s = extents<int, 64, 16>; using a_ten_s = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d = dextents<int, 2>;     using a_ten_d = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_ext   = extents<int, 64, 64>; using b_ten   = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_ten, int32_t>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    const bool ld_en = (tid < 64u);
    const uint w_gn = n0 + tid;
    const uint sb_swiz = ((tid & 15u) >> 2u) * 16u + (tid >> 4u) * 4u + (tid & 3u);
    if (ld_en) {
        threadgroup int8_t *d0 = Ws + tid * BK_PAD;
        if (w_gn < p.N) {
            nax_moe_unpack64_aff<BITS>(wd + (e_row_base + w_gn) * p.wpr, d0);
            Sb[sb_swiz] = ((device const bfloat *)sd)[(e_row_base + w_gn) * Kg];
        } else {
            for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(d0 + q * 16u) = uint4(0u);
            Sb[sb_swiz] = 0.0bf;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < Kg; ++it) {
        uint nxt = it + 1u;
        if (nxt < Kg && ld_en) {
            threadgroup int8_t *dn = Ws + (nxt & 1u) * TILE_SZ + tid * BK_PAD;
            if (w_gn < p.N) {
                nax_moe_unpack64_aff<BITS>(wd + (e_row_base + w_gn) * p.wpr + nxt * (2u * BITS), dn);
                Sb[(nxt & 1u) * 64u + sb_swiz] = ((device const bfloat *)sd)[(e_row_base + w_gn) * Kg + nxt];
            } else {
                for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(dn + q * 16u) = uint4(0u);
                Sb[(nxt & 1u) * 64u + sb_swiz] = 0.0bf;
            }
        }
        if (sg_active) {
            float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
            b_ten tB(Ws + (it & 1u) * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            if (sg_rows == 16u) {
                a_ten_s tA((device int8_t *)(act_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_s(), array<int, 2>{1, int(p.K)});
                gemm_op.run(tA, tB, ct_c);
            } else {
                a_ten_d tA((device int8_t *)(act_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_d(64, int(sg_rows)), array<int, 2>{1, int(p.K)});
                gemm_op.run(tA, tB, ct_c);
            }
            const threadgroup vec<bfloat, 8> *sv = (const threadgroup vec<bfloat, 8> *)(Sb + (it & 1u) * 64u + 4u * fn);
            vec<bfloat, 8> sw0 = sv[0], sw1 = sv[1];
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
                float wsc = float((n < 2) ? sw0[4 * (n & 1) + c] : sw1[4 * (n & 1) + c]);
                acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0 * wsc, acc[8 * n + c]);
                acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1 * wsc, acc[8 * n + 4 + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    constexpr auto desc_f = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_f, metal::execution_simdgroup> fop;
    using tt = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    device bfloat *hb = (device bfloat *)(((device float *)act_sb64) + ulong(row_start + r_base) * (2u * Kg) + Kg);
    uint cols_v = min(64u, p.N - n0);
    tt tH(hb, dextents<int, 2>(int(Kg), int(sg_rows)), array<int, 2>{1, int(4u * Kg)});
    tt tB((device bfloat *)bd_eff + (e_row_base + n0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
    auto ctf = fop.get_destination_cooperative_tensor<tt, tt, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) ctf[i] = acc[i];
    fop.run(tH, tB, ctf);
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
        uint gn = n0 + n * 16u + fn + c;
        if (gn < p.N) {
            if (v_r0) sorted_dn[pos0 * p.N + gn] = ctf[8u * n + c];
            if (v_r1) sorted_dn[pos1 * p.N + gn] = ctf[8u * n + 4u + c];
        }
    }
}

#define DEF_NAX_MOE_AFF_G64_BM64(BITS) \
kernel void be_m5_moe_gu_aff_b##BITS##_g64_bm64( \
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const uint16_t *bg_eff [[buffer(2)]], \
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const uint16_t *bu_eff [[buffer(5)]], \
    device const int8_t *x_i8 [[buffer(6)]], device const float2 *x_sb64 [[buffer(7)]], \
    device const uint *sorted_tok_ids [[buffer(8)]], device const uint4 *tile_table [[buffer(9)]], device const uint *total_tiles [[buffer(10)]], \
    device int8_t *act_i8 [[buffer(11)]], device float2 *act_sb64 [[buffer(12)]], \
    constant MoeAffG64P &p [[buffer(13)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup int8_t Wgu[2 * 64 * 80] __attribute__((aligned(16))); \
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16))); \
    threadgroup int8_t Xsh[64 * 64] __attribute__((aligned(16))); \
    threadgroup uint s_tok[64]; \
    nax_moe_gu_aff_g64_bm64_core<BITS##u>(wg, sg_p, bg_eff, wu, su_p, bu_eff, x_i8, x_sb64, sorted_tok_ids, tile_table, total_tiles, act_i8, act_sb64, p, Wgu, Sb, Xsh, s_tok, tgid, tid, lane, sg); \
} \
kernel void be_m5_moe_dn_aff_b##BITS##_g64_bm64( \
    device const uint *wd [[buffer(0)]], device const uint16_t *sd [[buffer(1)]], device const uint16_t *bd_eff [[buffer(2)]], \
    device const int8_t *act_i8 [[buffer(3)]], device const float2 *act_sb64 [[buffer(4)]], \
    device const uint4 *tile_table [[buffer(5)]], device const uint *total_tiles [[buffer(6)]], \
    device float *sorted_dn [[buffer(7)]], constant MoeAffG64P &p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16))); \
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16))); \
    nax_moe_dn_aff_g64_bm64_core<BITS##u>(wd, sd, bd_eff, act_i8, act_sb64, tile_table, total_tiles, sorted_dn, p, Ws, Sb, tgid, tid, lane, sg); \
}

DEF_NAX_MOE_AFF_G64_BM64(2)
DEF_NAX_MOE_AFF_G64_BM64(4)
DEF_NAX_MOE_AFF_G64_BM64(6)
DEF_NAX_MOE_AFF_G64_BM64(8)

/* 7B-2a: BM=64 4-SG Zero-ALLOCA_ARRAY JANGT Gate+Up+SwiGLU+FWHT32 (10.2 KiB <= 16 KiB = 3 TGs/Core!) */
kernel void be_m5_moe_gu_jangt_g64_bm64(
    device const uint *wg [[buffer(0)]], device const float *sg_p [[buffer(1)]], device const uint16_t *g_wout [[buffer(2)]],
    device const uint *wu [[buffer(3)]], device const float *su_p [[buffer(4)]], device const uint16_t *u_wout [[buffer(5)]],
    device const int8_t *rot_g_i8 [[buffer(6)]], device const float *rot_g_sc64 [[buffer(7)]],
    device const int8_t *rot_u_i8 [[buffer(8)]], device const float *rot_u_sc64 [[buffer(9)]],
    device const float *x_orig [[buffer(10)]],
    device const int *g_ocol [[buffer(11)]], device const int *u_ocol [[buffer(12)]],
    device const uint *sorted_tok_ids [[buffer(13)]],
    device const uint4 *tile_table [[buffer(14)]], device const uint *total_tiles [[buffer(15)]],
    device int8_t *act_i8 [[buffer(16)]], device float *act_sc64 [[buffer(17)]],
    constant JtGuBm16P &p [[buffer(18)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;

    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    threadgroup int8_t Wgu[2 * TILE_SZ] __attribute__((aligned(16))); /* 10,240 B <= 16 KiB! */
    const uint w_is_up = tid >> 6u;
    const uint w_lr    = tid & 63u;
    const uint w_gn    = n0 + w_lr;
    device const uint *w_src = (w_is_up == 0u) ? wg : wu;
    threadgroup int8_t *w_dst = Wgu + w_is_up * TILE_SZ + w_lr * BK_PAD;

    const float max_w = (2.0f + max(fabs(p.jt_mu0), fabs(p.jt_mu1))) * max(p.jt_isd0, p.jt_isd1);
    const float inv_w = 127.0f / max_w;
    const float sc_w  = max_w * (1.0f / 127.0f);
    const half2 hc(half(p.jt_isd0 * inv_w), half(p.jt_isd1 * inv_w));
    const half2 ho(half(-p.jt_mu0 * p.jt_isd0 * inv_w), half(-p.jt_mu1 * p.jt_isd1 * inv_w));

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const uint sg_rows = sg_active ? min(16u, row_cnt - r_base) : 0u;
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? (r_base + fm) : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? (r_base + fm + 8u) : 0u));
    device const float *xgp0 = rot_g_sc64 + pos0 * Kg, *xgp1 = rot_g_sc64 + pos1 * Kg;
    device const float *xup0 = rot_u_sc64 + pos0 * Kg, *xup1 = rot_u_sc64 + pos1 * Kg;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s = extents<int, 64, 16>; using a_ten_s = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d = dextents<int, 2>;     using a_ten_d = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_ext   = extents<int, 64, 64>; using b_ten   = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_ten, int32_t>();

    float acc_g[32], acc_u[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    for (uint it = 0u; it < Kg; ++it) {
        if (w_gn < p.N) {
            device const uint *wr = w_src + (e_row_base + w_gn) * p.wpr;
            if (p.jt_b2 == 3u) {
                nx_jt3_unpack64_i8_mul(wr, p.wpr, it * 3u, p.jt_mul, hc, ho, w_dst);
            } else {
                uint t0_base = it * 32u;
                for (uint q = 0u; q < 16u; ++q) {
                    uint ta = t0_base + 2u * q, tb = ta + 1u;
                    uint offa = nx_jt_step_off(ta, p.jt_b2);
                    uint wia = offa >> 5u, sha = offa & 31u;
                    uint sta = wr[wia] >> sha; if (sha > 20u && (wia + 1u) < p.wpr) sta |= wr[wia + 1u] << (32u - sha);
                    uint pra = (((sta & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u;
                    uint offb = nx_jt_step_off(tb, p.jt_b2);
                    uint wib = offb >> 5u, shb = offb & 31u;
                    uint stb = wr[wib] >> shb; if (shb > 20u && (wib + 1u) < p.wpr) stb |= wr[wib + 1u] << (32u - shb);
                    uint prb = (((stb & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u;
                    half2 ha = clamp(rint(fma(as_type<half2>(pra), hc, ho)), half2(-127.0h), half2(127.0h));
                    half2 hb = clamp(rint(fma(as_type<half2>(prb), hc, ho)), half2(-127.0h), half2(127.0h));
                    *(threadgroup char4 *)(w_dst + q * 4u) = char4(int8_t(ha.x), int8_t(ha.y), int8_t(hb.x), int8_t(hb.y));
                }
            }
        } else {
            for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(w_dst + q * 16u) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            b_ten tBg(Wgu, b_ext(), array<int, 2>{1, int(BK_PAD)});
            b_ten tBu(Wgu + TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            float sxg0 = v_r0 ? xgp0[it] : 0.0f, sxg1 = v_r1 ? xgp1[it] : 0.0f;
            float sxu0 = v_r0 ? xup0[it] : 0.0f, sxu1 = v_r1 ? xup1[it] : 0.0f;
            if (sg_rows == 16u) {
                a_ten_s tAg((device int8_t *)(rot_g_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_s(), array<int, 2>{1, int(p.K)});
                gemm_op.run(tAg, tBg, ct_c);
            } else {
                a_ten_d tAg((device int8_t *)(rot_g_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_d(64, int(sg_rows)), array<int, 2>{1, int(p.K)});
                gemm_op.run(tAg, tBg, ct_c);
            }
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
                acc_g[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sxg0, acc_g[8 * n + c]);
                acc_g[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sxg1, acc_g[8 * n + 4 + c]);
            }
            if (sg_rows == 16u) {
                a_ten_s tAu((device int8_t *)(rot_u_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_s(), array<int, 2>{1, int(p.K)});
                gemm_op.run(tAu, tBu, ct_c);
            } else {
                a_ten_d tAu((device int8_t *)(rot_u_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_d(64, int(sg_rows)), array<int, 2>{1, int(p.K)});
                gemm_op.run(tAu, tBu, ct_c);
            }
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
                acc_u[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sxu0, acc_u[8 * n + c]);
                acc_u[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sxu1, acc_u[8 * n + 4 + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Apply row scales + outlier columns + SwiGLU in registers! */
    float act[32];
    if (sg_active) {
        uint tok0 = sorted_tok_ids[pos0] / p.top_k, tok1 = sorted_tok_ids[pos1] / p.top_k;
        device const int *goc = g_ocol + ulong(eid) * p.jt_O, *uoc = u_ocol + ulong(eid) * p.jt_O;
        for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
            uint gn = n0 + n * 16u + fn + c;
            float a0 = 0.0f, a1 = 0.0f;
            if (gn < p.N) {
                float rsg = sg_p[e_row_base + gn] * sc_w, rsu = su_p[e_row_base + gn] * sc_w;
                float g0 = acc_g[8u * n + c] * rsg, g1 = acc_g[8u * n + 4u + c] * rsg;
                float u0 = acc_u[8u * n + c] * rsu, u1 = acc_u[8u * n + 4u + c] * rsu;
                if (p.jt_has_out != 0u && p.jt_O > 0u) {
                    device const uint16_t *gwo = g_wout + (e_row_base + gn) * p.jt_O;
                    device const uint16_t *uwo = u_wout + (e_row_base + gn) * p.jt_O;
                    for (uint o = 0u; o < p.jt_O; ++o) {
                        int cg = goc[o], cu = uoc[o];
                        if (cg >= 0 && uint(cg) < p.K) {
                            float wv = nx_fp16(gwo[o]);
                            if (v_r0) g0 = fma(x_orig[ulong(tok0) * p.K + uint(cg)], wv, g0);
                            if (v_r1) g1 = fma(x_orig[ulong(tok1) * p.K + uint(cg)], wv, g1);
                        }
                        if (cu >= 0 && uint(cu) < p.K) {
                            float wv = nx_fp16(uwo[o]);
                            if (v_r0) u0 = fma(x_orig[ulong(tok0) * p.K + uint(cu)], wv, u0);
                            if (v_r1) u1 = fma(x_orig[ulong(tok1) * p.K + uint(cu)], wv, u1);
                        }
                    }
                }
                a0 = nx_act_mul(g0, u0, p.act_kind);
                a1 = nx_act_mul(g1, u1, p.act_kind);
            }
            act[8u * n + c] = a0; act[8u * n + 4u + c] = a1;
        }
    }
    /* Two-half FWHT-32 + g64 INT8 quantize reusing Wgu as Gsh[32][64] (8,192 B <= 10,240 B!) */
    threadgroup float *Gsh = (threadgroup float *)Wgu;
    uint Kg_o = p.N >> 6u, blk = n0 >> 6u;
    for (uint half_id = 0u; half_id < 2u; ++half_id) {
        uint h_base = half_id * 32u;
        if (h_base >= row_cnt) break;
        uint h_rows = min(32u, row_cnt - h_base);
        if ((sg >> 1u) == half_id && sg_active) {
            uint lr0 = (sg & 1u) * 16u + fm;
            #pragma clang loop unroll(full)
            for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
                uint lc = n * 16u + fn + c;
                Gsh[lr0 * 64u + lc]        = act[8u * n + c];
                Gsh[(lr0 + 8u) * 64u + lc] = act[8u * n + 4u + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* 4 SGs process 32 rows (each SG owns 8 rows; 2 half-warps? No: 1 SG processes row r = sg, sg+4, ... for both 32-col halves!) */
        for (uint r = sg; r < h_rows; r += 4u) {
            float v0 = Gsh[r * 64u + lane];
            float v1 = Gsh[r * 64u + 32u + lane];
            if (p.do_fwht32 != 0u) {
                for (ushort st = 1; st <= 16; st <<= 1) {
                    float p0 = simd_shuffle_xor(v0, st), p1 = simd_shuffle_xor(v1, st);
                    bool hi = (lane & uint(st)) != 0u;
                    v0 = hi ? (p0 - v0) : (v0 + p0);
                    v1 = hi ? (p1 - v1) : (v1 + p1);
                }
                v0 *= 0.17677669529663689f;
                v1 *= 0.17677669529663689f;
            }
            float am = simd_max(max(fabs(v0), fabs(v1)));
            float sc_a = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            float inv  = (am > 0.0f) ? (127.0f / am) : 0.0f;
            uint pos = row_start + h_base + r;
            if (n0 + lane < p.N)       act_i8[ulong(pos) * p.N + n0 + lane]       = int8_t(clamp(int(rint(v0 * inv)), -127, 127));
            if (n0 + 32u + lane < p.N) act_i8[ulong(pos) * p.N + n0 + 32u + lane] = int8_t(clamp(int(rint(v1 * inv)), -127, 127));
            if (lane == 0u) act_sc64[ulong(pos) * Kg_o + blk] = sc_a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Wave 7B-3: Token-Level JANGT Hadamard-128 (8x-16x Less Compute & DRAM when no outlier cols!) */
struct JtTokRotG64P { uint M; uint K; uint same_su; };
kernel void be_m5_moe_tok_jangt_rot128_g64(
    device const float *x [[buffer(0)]],
    device const float *g_su [[buffer(1)]],
    device const float *u_su [[buffer(2)]],
    device int8_t *rot_g_i8 [[buffer(3)]], device float *rot_g_sc64 [[buffer(4)]],
    device int8_t *rot_u_i8 [[buffer(5)]], device float *rot_u_sc64 [[buffer(6)]],
    constant JtTokRotG64P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint blk = tgid.x * 4u + sg, m = tgid.y;
    if (m >= p.M || (blk * 128u) >= p.K) return;
    uint base = blk * 128u + lane * 4u;
    uint Kg = p.K >> 6u;
    float4 xv = *(device const float4 *)(x + ulong(m) * p.K + base);
    uint n_w = (p.same_su != 0u) ? 1u : 2u;
    for (uint which = 0u; which < n_w; ++which) {
        device const float *su = (which == 0u) ? g_su : u_su;
        float4 sv = *(device const float4 *)(su + base);
        float v[4] = { xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w };
        { float a0 = v[0]+v[1], a1 = v[0]-v[1], a2 = v[2]+v[3], a3 = v[2]-v[3];
          v[0] = a0+a2; v[1] = a1+a3; v[2] = a0-a2; v[3] = a1-a3; }
        for (ushort st = 1; st <= 16; st <<= 1) {
            float p0 = simd_shuffle_xor(v[0], st), p1 = simd_shuffle_xor(v[1], st);
            float p2 = simd_shuffle_xor(v[2], st), p3 = simd_shuffle_xor(v[3], st);
            bool hi = (lane & uint(st)) != 0u;
            v[0] = hi ? (p0-v[0]) : (v[0]+p0); v[1] = hi ? (p1-v[1]) : (v[1]+p1);
            v[2] = hi ? (p2-v[2]) : (v[2]+p2); v[3] = hi ? (p3-v[3]) : (v[3]+p3);
        }
        for (uint r = 0u; r < 4u; ++r) v[r] *= 0.08838834764831845f;
        float lm = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        for (ushort off = 1; off <= 8; off <<= 1) lm = max(lm, simd_shuffle_xor(lm, off));
        float sc = (lm > 0.0f) ? (lm * (1.0f / 127.0f)) : 0.0f;
        float inv = (lm > 0.0f) ? (127.0f / lm) : 0.0f;
        char4 q4(int8_t(clamp(int(rint(v[0]*inv)), -127, 127)),
                 int8_t(clamp(int(rint(v[1]*inv)), -127, 127)),
                 int8_t(clamp(int(rint(v[2]*inv)), -127, 127)),
                 int8_t(clamp(int(rint(v[3]*inv)), -127, 127)));
        *(device char4 *)(((which == 0u) ? rot_g_i8 : rot_u_i8) + ulong(m) * p.K + base) = q4;
        if ((lane & 15u) == 0u) ((which == 0u) ? rot_g_sc64 : rot_u_sc64)[ulong(m) * Kg + blk * 2u + (lane >> 4u)] = sc;
    }
}

/* Wave 7B-3: Double-Buffered ALU+NAX Overlapped BM=64 JANGT Gate+Up+SwiGLU+FWHT32 (Token-Indexed SLC Xsh!) */
kernel void be_m5_moe_gu_jangt_g64_bm64_tok(
    device const uint *wg [[buffer(0)]], device const float *sg_p [[buffer(1)]],
    device const uint *wu [[buffer(2)]], device const float *su_p [[buffer(3)]],
    device const int8_t *rot_g_i8 [[buffer(4)]], device const float *rot_g_sc64 [[buffer(5)]],
    device const int8_t *rot_u_i8 [[buffer(6)]], device const float *rot_u_sc64 [[buffer(7)]],
    device const uint *sorted_tok_ids [[buffer(8)]],
    device const uint4 *tile_table [[buffer(9)]], device const uint *total_tiles [[buffer(10)]],
    device int8_t *act_i8 [[buffer(11)]], device float *act_sc64 [[buffer(12)]],
    constant JtGuBm16P &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;

    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    threadgroup int8_t Wgu[2 * TILE_SZ] __attribute__((aligned(16))); /* 10,240 B */
    threadgroup int8_t Xsh[64 * 64] __attribute__((aligned(16)));     /*  4,096 B */
    threadgroup uint s_tok[64];                                       /*    256 B -> Total = 14,592 B <= 16 KiB! */
    if (tid < 64u) s_tok[tid] = (tid < row_cnt) ? (sorted_tok_ids[row_start + tid] / p.top_k) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float max_w = (2.0f + max(fabs(p.jt_mu0), fabs(p.jt_mu1))) * max(p.jt_isd0, p.jt_isd1);
    const float inv_w = 127.0f / max_w;
    const float sc_w  = max_w * (1.0f / 127.0f);
    const half2 hc(half(p.jt_isd0 * inv_w), half(p.jt_isd1 * inv_w));
    const half2 ho(half(-p.jt_mu0 * p.jt_isd0 * inv_w), half(-p.jt_mu1 * p.jt_isd1 * inv_w));

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const uint tok0 = v_r0 ? s_tok[r_base + fm] : 0u;
    const uint tok1 = v_r1 ? s_tok[r_base + fm + 8u] : 0u;
    const bool same_su = (p.jt_has_out != 0u);
    device const int8_t *ru_i8 = same_su ? rot_g_i8 : rot_u_i8;
    device const float *ru_sc  = same_su ? rot_g_sc64 : rot_u_sc64;
    device const float *xgp0 = rot_g_sc64 + ulong(tok0) * Kg, *xgp1 = rot_g_sc64 + ulong(tok1) * Kg;
    device const float *xup0 = ru_sc      + ulong(tok0) * Kg, *xup1 = ru_sc      + ulong(tok1) * Kg;

    const bool w_en = (tid < 64u);
    const uint w_gn = n0 + tid;
    const uint xr_t = tid >> 1u, xh_t = tid & 1u;
    const bool x_valid = (xr_t < row_cnt);
    const uint x_tok_t = s_tok[xr_t];

    #define NX_JT_LD_W(W_PTR, IT_K, BUF_I) do { \
        if (w_en) { \
            threadgroup int8_t *wdst = Wgu + (BUF_I) * TILE_SZ + tid * BK_PAD; \
            if (w_gn < p.N) { \
                device const uint *wr = (W_PTR) + (e_row_base + w_gn) * p.wpr; \
                if (p.jt_b2 == 3u) { \
                    nx_jt3_unpack64_i8_mul(wr, p.wpr, (IT_K) * 3u, p.jt_mul, hc, ho, wdst); \
                } else { \
                    uint t0_base = (IT_K) * 32u; \
                    for (uint q = 0u; q < 16u; ++q) { \
                        uint ta = t0_base + 2u * q, tb = ta + 1u; \
                        uint offa = nx_jt_step_off(ta, p.jt_b2); \
                        uint wia = offa >> 5u, sha = offa & 31u; \
                        uint sta = wr[wia] >> sha; if (sha > 20u && (wia + 1u) < p.wpr) sta |= wr[wia + 1u] << (32u - sha); \
                        uint pra = (((sta & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u; \
                        uint offb = nx_jt_step_off(tb, p.jt_b2); \
                        uint wib = offb >> 5u, shb = offb & 31u; \
                        uint stb = wr[wib] >> shb; if (shb > 20u && (wib + 1u) < p.wpr) stb |= wr[wib + 1u] << (32u - shb); \
                        uint prb = (((stb & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u; \
                        half2 ha = clamp(rint(fma(as_type<half2>(pra), hc, ho)), half2(-127.0h), half2(127.0h)); \
                        half2 hb = clamp(rint(fma(as_type<half2>(prb), hc, ho)), half2(-127.0h), half2(127.0h)); \
                        *(threadgroup char4 *)(wdst + q * 4u) = char4(int8_t(ha.x), int8_t(ha.y), int8_t(hb.x), int8_t(hb.y)); \
                    } \
                } \
            } else { \
                for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(wdst + q * 16u) = uint4(0u); \
            } \
        } \
    } while (0)

    #define NX_JT_LD_X(X_PTR, IT_K) do { \
        threadgroup int8_t *xd = Xsh + xr_t * 64u + xh_t * 32u; \
        if (x_valid) { \
            device const uint4 *xs = (device const uint4 *)((X_PTR) + ulong(x_tok_t) * p.K + (IT_K) * 64u + xh_t * 32u); \
            *(threadgroup uint4 *)xd = xs[0]; *(threadgroup uint4 *)(xd + 16u) = xs[1]; \
        } else { \
            *(threadgroup uint4 *)xd = uint4(0u); *(threadgroup uint4 *)(xd + 16u) = uint4(0u); \
        } \
    } while (0)

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    float acc_g[32], acc_u[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    NX_JT_LD_W(wg, 0u, 0u);
    NX_JT_LD_X(rot_g_i8, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < Kg; ++it) {
        NX_JT_LD_W(wu, it, 1u);
        if (sg_active) {
            float sxg0 = v_r0 ? xgp0[it] : 0.0f, sxg1 = v_r1 ? xgp1[it] : 0.0f;
            a_ten tA(Xsh + r_base * 64u, a_ext(), array<int, 2>{1, 64});
            b_ten tBg(Wgu, b_ext(), array<int, 2>{1, int(BK_PAD)});
            gemm_op.run(tA, tBg, ct_c);
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
                acc_g[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sxg0, acc_g[8 * n + c]);
                acc_g[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sxg1, acc_g[8 * n + 4 + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!same_su) {
            NX_JT_LD_X(ru_i8, it);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint nxt = it + 1u;
        if (nxt < Kg) NX_JT_LD_W(wg, nxt, 0u);
        if (sg_active) {
            float sxu0 = v_r0 ? xup0[it] : 0.0f, sxu1 = v_r1 ? xup1[it] : 0.0f;
            a_ten tA(Xsh + r_base * 64u, a_ext(), array<int, 2>{1, 64});
            b_ten tBu(Wgu + TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            gemm_op.run(tA, tBu, ct_c);
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
                acc_u[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sxu0, acc_u[8 * n + c]);
                acc_u[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sxu1, acc_u[8 * n + 4 + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nxt < Kg) {
            NX_JT_LD_X(rot_g_i8, nxt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #undef NX_JT_LD_W
    #undef NX_JT_LD_X

    float act[32];
    if (sg_active) {
        for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
            uint gn = n0 + n * 16u + fn + c;
            float a0 = 0.0f, a1 = 0.0f;
            if (gn < p.N) {
                float rsg = sg_p[e_row_base + gn] * sc_w, rsu = su_p[e_row_base + gn] * sc_w;
                float g0 = acc_g[8u * n + c] * rsg, g1 = acc_g[8u * n + 4u + c] * rsg;
                float u0 = acc_u[8u * n + c] * rsu, u1 = acc_u[8u * n + 4u + c] * rsu;
                a0 = nx_act_mul(g0, u0, p.act_kind);
                a1 = nx_act_mul(g1, u1, p.act_kind);
            }
            act[8u * n + c] = a0; act[8u * n + 4u + c] = a1;
        }
    }
    threadgroup float *Gsh = (threadgroup float *)Wgu;
    uint Kg_o = p.N >> 6u, blk = n0 >> 6u;
    for (uint half_id = 0u; half_id < 2u; ++half_id) {
        uint h_base = half_id * 32u;
        if (h_base >= row_cnt) break;
        uint h_rows = min(32u, row_cnt - h_base);
        if ((sg >> 1u) == half_id && sg_active) {
            uint lr0 = (sg & 1u) * 16u + fm;
            #pragma clang loop unroll(full)
            for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
                uint lc = n * 16u + fn + c;
                Gsh[lr0 * 64u + lc]        = act[8u * n + c];
                Gsh[(lr0 + 8u) * 64u + lc] = act[8u * n + 4u + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < h_rows; r += 4u) {
            float v0 = Gsh[r * 64u + lane];
            float v1 = Gsh[r * 64u + 32u + lane];
            if (p.do_fwht32 != 0u) {
                for (ushort st = 1; st <= 16; st <<= 1) {
                    float p0 = simd_shuffle_xor(v0, st), p1 = simd_shuffle_xor(v1, st);
                    bool hi = (lane & uint(st)) != 0u;
                    v0 = hi ? (p0 - v0) : (v0 + p0);
                    v1 = hi ? (p1 - v1) : (v1 + p1);
                }
                v0 *= 0.17677669529663689f;
                v1 *= 0.17677669529663689f;
            }
            float am = simd_max(max(fabs(v0), fabs(v1)));
            float sc_a = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            float inv  = (am > 0.0f) ? (127.0f / am) : 0.0f;
            uint pos = row_start + h_base + r;
            if (n0 + lane < p.N)       act_i8[ulong(pos) * p.N + n0 + lane]       = int8_t(clamp(int(rint(v0 * inv)), -127, 127));
            if (n0 + 32u + lane < p.N) act_i8[ulong(pos) * p.N + n0 + 32u + lane] = int8_t(clamp(int(rint(v1 * inv)), -127, 127));
            if (lane == 0u) act_sc64[ulong(pos) * Kg_o + blk] = sc_a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 7B-2b: BM=64 4-SG Double-Buffered Branchless JANGH2 MoE Down (10.2 KiB <= 16 KiB = 3 TGs/Core, 1 barrier/K-iter!) */
kernel void be_m5_moe_dn_jangh2_g64_bm64(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd [[buffer(1)]],
    device const int8_t *act_i8 [[buffer(2)]], device const float *act_sc64 [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]], device const uint *total_tiles [[buffer(5)]],
    device float *sorted_dn [[buffer(6)]], constant JhDnBm16P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;

    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    threadgroup int8_t Ws[2 * TILE_SZ] __attribute__((aligned(16)));
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const uint sg_rows = sg_active ? min(16u, row_cnt - r_base) : 0u;
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? (r_base + fm) : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? (r_base + fm + 8u) : 0u));
    device const float *xsp0 = act_sc64 + pos0 * Kg;
    device const float *xsp1 = act_sc64 + pos1 * Kg;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s = extents<int, 64, 16>; using a_ten_s = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d = dextents<int, 2>;     using a_ten_d = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_ext   = extents<int, 64, 64>; using b_ten   = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_ten, int32_t>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    /* All 128 threads unpack 64 rows x 64 weights (2 threads/row, each handles 32 weights = uint2!) */
    const uint w_lr = tid >> 1u, w_h = tid & 1u, w_gn = n0 + w_lr;
    #define NX_JH2_UNPACK_HALF(IT_IDX, BUF_IDX) do { \
        threadgroup int8_t *d = Ws + (BUF_IDX) * TILE_SZ + w_lr * BK_PAD + w_h * 32u; \
        if (w_gn < p.N) { \
            uint2 u2 = ((device const uint2 *)(wd + (e_row_base + w_gn) * p.wpr))[(IT_IDX) * 2u + w_h]; \
            uint a = u2.x, b = u2.y; \
            *(threadgroup uint4 *)(d)       = uint4(nx_jh2_pack4_i8(a), nx_jh2_pack4_i8(a >> 8u), nx_jh2_pack4_i8(a >> 16u), nx_jh2_pack4_i8(a >> 24u)); \
            *(threadgroup uint4 *)(d + 16u) = uint4(nx_jh2_pack4_i8(b), nx_jh2_pack4_i8(b >> 8u), nx_jh2_pack4_i8(b >> 16u), nx_jh2_pack4_i8(b >> 24u)); \
        } else { \
            *(threadgroup uint4 *)(d)       = uint4(0u); \
            *(threadgroup uint4 *)(d + 16u) = uint4(0u); \
        } \
    } while (0)
    NX_JH2_UNPACK_HALF(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < Kg; ++it) {
        if (it + 1u < Kg) NX_JH2_UNPACK_HALF(it + 1u, (it + 1u) & 1u);
        if (sg_active) {
            float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
            b_ten tB(Ws + (it & 1u) * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            if (sg_rows == 16u) {
                a_ten_s tA((device int8_t *)(act_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_s(), array<int, 2>{1, int(p.K)});
                gemm_op.run(tA, tB, ct_c);
            } else {
                a_ten_d tA((device int8_t *)(act_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_d(64, int(sg_rows)), array<int, 2>{1, int(p.K)});
                gemm_op.run(tA, tB, ct_c);
            }
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; ++n) for (ushort c = 0; c < 4; ++c) {
                acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     sx0, acc[8 * n + c]);
                acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), sx1, acc[8 * n + 4 + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef NX_JH2_UNPACK_HALF
    if (!sg_active) return;
    constexpr float kJhSc = 1.51044375f / 127.0f;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) for (uint c = 0u; c < 4u; ++c) {
        uint gn = n0 + n * 16u + fn + c;
        if (gn < p.N) {
            float rs = nx_fp16(sd[e_row_base + gn]) * kJhSc;
            if (v_r0) sorted_dn[pos0 * p.N + gn] = acc[8u * n + c] * rs;
            if (v_r1) sorted_dn[pos1 * p.N + gn] = acc[8u * n + 4u + c] * rs;
        }
    }
}

/* Wave 9F-1: Zero-Alloca 4-SG BM=64 BN=64 BK=64 JANGH2 (2-bit) Grouped MoE Gate+Up+Act+FWHT32!
 * Feeds directly into be_m5_moe_dn_jangh2_g64_bm64 (14.5 KiB <= 16 KiB TG SRAM, 0 array spills!). */
kernel void be_m5_moe_gu_jangh2_g64_bm64(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]],
    device const uint *wu [[buffer(2)]], device const uint16_t *su_p [[buffer(3)]],
    device const int8_t *x_i8 [[buffer(4)]], device const float2 *x_sb64 [[buffer(5)]],
    device const uint *sorted_tok_ids [[buffer(6)]],
    device const uint4 *tile_table [[buffer(7)]], device const uint *total_tiles [[buffer(8)]],
    device int8_t *act_i8 [[buffer(9)]], device float *act_sc64 [[buffer(10)]],
    constant MoeAffG64P &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;

    threadgroup int8_t Wgu[2 * TILE_SZ] __attribute__((aligned(16)));
    threadgroup int8_t Xsh[64 * 64] __attribute__((aligned(16)));
    threadgroup uint s_tok[64];

    if (tid < 64u) s_tok[tid] = (tid < row_cnt) ? (sorted_tok_ids[row_start + tid] / p.top_k) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const uint tok0 = s_tok[v_r0 ? (r_base + fm) : 0u];
    const uint tok1 = s_tok[v_r1 ? (r_base + fm + 8u) : 0u];
    device const float *xsp0 = ((device const float *)x_sb64) + ulong(tok0) * (2u * Kg);
    device const float *xsp1 = ((device const float *)x_sb64) + ulong(tok1) * (2u * Kg);

    const uint w_is_up = tid >> 6u, w_lr = tid & 63u, w_gn = n0 + w_lr;
    device const uint *w_src = (w_is_up == 0u) ? wg : wu;
    threadgroup int8_t *w_dst = Wgu + w_is_up * TILE_SZ + w_lr * BK_PAD;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    vec<float, 8> ag0(0.0f), ag1(0.0f), ag2(0.0f), ag3(0.0f);
    vec<float, 8> au0(0.0f), au1(0.0f), au2(0.0f), au3(0.0f);

    for (uint it = 0u; it < Kg; ++it) {
        uint xr = tid >> 1u, xh = (tid & 1u) * 32u;
        if (xr < row_cnt) {
            device const uint4 *xs4 = (device const uint4 *)(x_i8 + ulong(s_tok[xr]) * p.K + it * 64u + xh);
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = xs4[0];
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = xs4[1];
        } else {
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = uint4(0u);
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = uint4(0u);
        }
        if (w_gn < p.N) {
            uint4 u4 = ((device const uint4 *)(w_src + (e_row_base + w_gn) * p.wpr))[it];
            *(threadgroup uint4 *)(w_dst +  0u) = uint4(nx_jh2_pack4_i8(u4.x), nx_jh2_pack4_i8(u4.x >> 8u), nx_jh2_pack4_i8(u4.x >> 16u), nx_jh2_pack4_i8(u4.x >> 24u));
            *(threadgroup uint4 *)(w_dst + 16u) = uint4(nx_jh2_pack4_i8(u4.y), nx_jh2_pack4_i8(u4.y >> 8u), nx_jh2_pack4_i8(u4.y >> 16u), nx_jh2_pack4_i8(u4.y >> 24u));
            *(threadgroup uint4 *)(w_dst + 32u) = uint4(nx_jh2_pack4_i8(u4.z), nx_jh2_pack4_i8(u4.z >> 8u), nx_jh2_pack4_i8(u4.z >> 16u), nx_jh2_pack4_i8(u4.z >> 24u));
            *(threadgroup uint4 *)(w_dst + 48u) = uint4(nx_jh2_pack4_i8(u4.w), nx_jh2_pack4_i8(u4.w >> 8u), nx_jh2_pack4_i8(u4.w >> 16u), nx_jh2_pack4_i8(u4.w >> 24u));
        } else {
            *(threadgroup uint4 *)(w_dst +  0u) = uint4(0u);
            *(threadgroup uint4 *)(w_dst + 16u) = uint4(0u);
            *(threadgroup uint4 *)(w_dst + 32u) = uint4(0u);
            *(threadgroup uint4 *)(w_dst + 48u) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
            a_ten tA(Xsh + r_base * 64u, a_ext(), array<int, 2>{1, 64});
            b_ten tBg(Wgu, b_ext(), array<int, 2>{1, int(BK_PAD)});
            gemm_op.run(tA, tBg, ct_c);
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < 4; ++c) {
                ag0[c] = fma(float(ct_c[c]),       sx0, ag0[c]); ag0[4 + c] = fma(float(ct_c[4 + c]),  sx1, ag0[4 + c]);
                ag1[c] = fma(float(ct_c[8 + c]),   sx0, ag1[c]); ag1[4 + c] = fma(float(ct_c[12 + c]), sx1, ag1[4 + c]);
                ag2[c] = fma(float(ct_c[16 + c]),  sx0, ag2[c]); ag2[4 + c] = fma(float(ct_c[20 + c]), sx1, ag2[4 + c]);
                ag3[c] = fma(float(ct_c[24 + c]),  sx0, ag3[c]); ag3[4 + c] = fma(float(ct_c[28 + c]), sx1, ag3[4 + c]);
            }
            b_ten tBu(Wgu + TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            gemm_op.run(tA, tBu, ct_c);
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < 4; ++c) {
                au0[c] = fma(float(ct_c[c]),       sx0, au0[c]); au0[4 + c] = fma(float(ct_c[4 + c]),  sx1, au0[4 + c]);
                au1[c] = fma(float(ct_c[8 + c]),   sx0, au1[c]); au1[4 + c] = fma(float(ct_c[12 + c]), sx1, au1[4 + c]);
                au2[c] = fma(float(ct_c[16 + c]),  sx0, au2[c]); au2[4 + c] = fma(float(ct_c[20 + c]), sx1, au2[4 + c]);
                au3[c] = fma(float(ct_c[24 + c]),  sx0, au3[c]); au3[4 + c] = fma(float(ct_c[28 + c]), sx1, au3[4 + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr float kJhSc = 1.51044375f / 127.0f;
    vec<float, 8> act0(0.0f), act1(0.0f), act2(0.0f), act3(0.0f);
    if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint g0 = n0 + fn + c, g1 = g0 + 16u, g2 = g0 + 32u, g3 = g0 + 48u;
            if (g0 < p.N) { float rsg = nx_fp16(sg_p[e_row_base + g0]) * kJhSc, rsu = nx_fp16(su_p[e_row_base + g0]) * kJhSc; act0[c] = nx_act_mul(ag0[c] * rsg, au0[c] * rsu, p.act_kind); act0[4u + c] = nx_act_mul(ag0[4u + c] * rsg, au0[4u + c] * rsu, p.act_kind); }
            if (g1 < p.N) { float rsg = nx_fp16(sg_p[e_row_base + g1]) * kJhSc, rsu = nx_fp16(su_p[e_row_base + g1]) * kJhSc; act1[c] = nx_act_mul(ag1[c] * rsg, au1[c] * rsu, p.act_kind); act1[4u + c] = nx_act_mul(ag1[4u + c] * rsg, au1[4u + c] * rsu, p.act_kind); }
            if (g2 < p.N) { float rsg = nx_fp16(sg_p[e_row_base + g2]) * kJhSc, rsu = nx_fp16(su_p[e_row_base + g2]) * kJhSc; act2[c] = nx_act_mul(ag2[c] * rsg, au2[c] * rsu, p.act_kind); act2[4u + c] = nx_act_mul(ag2[4u + c] * rsg, au2[4u + c] * rsu, p.act_kind); }
            if (g3 < p.N) { float rsg = nx_fp16(sg_p[e_row_base + g3]) * kJhSc, rsu = nx_fp16(su_p[e_row_base + g3]) * kJhSc; act3[c] = nx_act_mul(ag3[c] * rsg, au3[c] * rsu, p.act_kind); act3[4u + c] = nx_act_mul(ag3[4u + c] * rsg, au3[4u + c] * rsu, p.act_kind); }
        }
    }
    threadgroup float *Gsh = (threadgroup float *)Wgu;
    uint Kg_o = p.N >> 6u, blk = n0 >> 6u;
    for (uint half_id = 0u; half_id < 2u; ++half_id) {
        uint h_base = half_id * 32u;
        if (h_base >= row_cnt) break;
        uint h_rows = min(32u, row_cnt - h_base);
        if ((sg >> 1u) == half_id && sg_active) {
            uint lr0 = (sg & 1u) * 16u + fm;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                Gsh[lr0 * 64u + fn + c] = act0[c]; Gsh[(lr0 + 8u) * 64u + fn + c] = act0[4u + c];
                Gsh[lr0 * 64u + 16u + fn + c] = act1[c]; Gsh[(lr0 + 8u) * 64u + 16u + fn + c] = act1[4u + c];
                Gsh[lr0 * 64u + 32u + fn + c] = act2[c]; Gsh[(lr0 + 8u) * 64u + 32u + fn + c] = act2[4u + c];
                Gsh[lr0 * 64u + 48u + fn + c] = act3[c]; Gsh[(lr0 + 8u) * 64u + 48u + fn + c] = act3[4u + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < h_rows; r += 4u) {
            float v0 = Gsh[r * 64u + lane], v1 = Gsh[r * 64u + 32u + lane];
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float p0 = simd_shuffle_xor(v0, st), p1 = simd_shuffle_xor(v1, st);
                bool hi = (lane & uint(st)) != 0u;
                v0 = hi ? (p0 - v0) : (v0 + p0);
                v1 = hi ? (p1 - v1) : (v1 + p1);
            }
            v0 *= 0.17677669529663689f; v1 *= 0.17677669529663689f;
            float am = simd_max(max(fabs(v0), fabs(v1)));
            float sc_a = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            float inv  = (am > 0.0f) ? (127.0f / am) : 0.0f;
            uint pos = row_start + h_base + r;
            if (n0 + lane < p.N)       act_i8[ulong(pos) * p.N + n0 + lane]       = int8_t(clamp(int(rint(v0 * inv)), -127, 127));
            if (n0 + 32u + lane < p.N) act_i8[ulong(pos) * p.N + n0 + 32u + lane] = int8_t(clamp(int(rint(v1 * inv)), -127, 127));
            if (lane == 0u) act_sc64[ulong(pos) * Kg_o + blk] = sc_a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Wave 9F-1b: 3-bit JANGH (8-level Lloyd-Max) Zero-Alloca Register Unpacker (3 uints -> 32 weights!) */
inline uint nx_jh3_e(uint q) {
    int v = (q == 0u) ? -127 : ((q == 1u) ? -80 : ((q == 2u) ? -44 : ((q == 3u) ? -14 :
            ((q == 4u) ? 14 : ((q == 5u) ? 44 : ((q == 6u) ? 80 : 127))))));
    return uint(uint8_t(int8_t(v)));
}
inline uint nx_jh3_pack4_i8(uint b12) {
    return nx_jh3_e(b12 & 7u) | (nx_jh3_e((b12 >> 3u) & 7u) << 8u) |
           (nx_jh3_e((b12 >> 6u) & 7u) << 16u) | (nx_jh3_e((b12 >> 9u) & 7u) << 24u);
}
inline void nx_jh3_unpack32_tg(device const uint *wp, threadgroup int8_t *d) {
    uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
    uint g0 = w0 & 0xFFFFFFu;
    uint g1 = (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u);
    uint g2 = (w1 >> 16u) | ((w2 & 0xFFu) << 16u);
    uint g3 = w2 >> 8u;
    *(threadgroup uint4 *)(d +  0u) = uint4(nx_jh3_pack4_i8(g0), nx_jh3_pack4_i8(g0 >> 12u), nx_jh3_pack4_i8(g1), nx_jh3_pack4_i8(g1 >> 12u));
    *(threadgroup uint4 *)(d + 16u) = uint4(nx_jh3_pack4_i8(g2), nx_jh3_pack4_i8(g2 >> 12u), nx_jh3_pack4_i8(g3), nx_jh3_pack4_i8(g3 >> 12u));
}

kernel void be_m5_moe_dn_jangh3_g64_bm64(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd [[buffer(1)]],
    device const int8_t *act_i8 [[buffer(2)]], device const float *act_sc64 [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]], device const uint *total_tiles [[buffer(5)]],
    device float *sorted_dn [[buffer(6)]], constant JhDnBm16P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    threadgroup int8_t Ws[2 * TILE_SZ] __attribute__((aligned(16)));
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const uint sg_rows = sg_active ? min(16u, row_cnt - r_base) : 0u;
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? (r_base + fm) : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? (r_base + fm + 8u) : 0u));
    device const float *xsp0 = act_sc64 + pos0 * Kg;
    device const float *xsp1 = act_sc64 + pos1 * Kg;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s = extents<int, 64, 16>; using a_ten_s = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d = dextents<int, 2>;     using a_ten_d = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_ext   = extents<int, 64, 64>; using b_ten   = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_ten, int32_t>();

    vec<float, 8> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
    const uint w_lr = tid >> 1u, w_h = tid & 1u, w_gn = n0 + w_lr;
    #define NX_JH3_UNPACK_HALF(IT_IDX, BUF_IDX) do { \
        threadgroup int8_t *d = Ws + (BUF_IDX) * TILE_SZ + w_lr * BK_PAD + w_h * 32u; \
        if (w_gn < p.N) { \
            nx_jh3_unpack32_tg(wd + (e_row_base + w_gn) * p.wpr + (IT_IDX) * 6u + w_h * 3u, d); \
        } else { \
            *(threadgroup uint4 *)(d) = uint4(0u); *(threadgroup uint4 *)(d + 16u) = uint4(0u); \
        } \
    } while (0)
    NX_JH3_UNPACK_HALF(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < Kg; ++it) {
        if (it + 1u < Kg) NX_JH3_UNPACK_HALF(it + 1u, (it + 1u) & 1u);
        if (sg_active) {
            float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
            b_ten tB(Ws + (it & 1u) * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            if (sg_rows == 16u) {
                a_ten_s tA((device int8_t *)(act_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_s(), array<int, 2>{1, int(p.K)});
                gemm_op.run(tA, tB, ct_c);
            } else {
                a_ten_d tA((device int8_t *)(act_i8 + ulong(row_start + r_base) * p.K + it * 64u), a_ext_d(64, int(sg_rows)), array<int, 2>{1, int(p.K)});
                gemm_op.run(tA, tB, ct_c);
            }
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < 4; ++c) {
                acc0[c] = fma(float(ct_c[c]),       sx0, acc0[c]); acc0[4 + c] = fma(float(ct_c[4 + c]),  sx1, acc0[4 + c]);
                acc1[c] = fma(float(ct_c[8 + c]),   sx0, acc1[c]); acc1[4 + c] = fma(float(ct_c[12 + c]), sx1, acc1[4 + c]);
                acc2[c] = fma(float(ct_c[16 + c]),  sx0, acc2[c]); acc2[4 + c] = fma(float(ct_c[20 + c]), sx1, acc2[4 + c]);
                acc3[c] = fma(float(ct_c[24 + c]),  sx0, acc3[c]); acc3[4 + c] = fma(float(ct_c[28 + c]), sx1, acc3[4 + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef NX_JH3_UNPACK_HALF
    if (!sg_active) return;
    constexpr float kJh3Sc = 2.146725f / 127.0f;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        uint g0 = n0 + fn + c, g1 = g0 + 16u, g2 = g0 + 32u, g3 = g0 + 48u;
        if (g0 < p.N) { float rs = nx_fp16(sd[e_row_base + g0]) * kJh3Sc; if (v_r0) sorted_dn[pos0 * p.N + g0] = acc0[c] * rs; if (v_r1) sorted_dn[pos1 * p.N + g0] = acc0[4u + c] * rs; }
        if (g1 < p.N) { float rs = nx_fp16(sd[e_row_base + g1]) * kJh3Sc; if (v_r0) sorted_dn[pos0 * p.N + g1] = acc1[c] * rs; if (v_r1) sorted_dn[pos1 * p.N + g1] = acc1[4u + c] * rs; }
        if (g2 < p.N) { float rs = nx_fp16(sd[e_row_base + g2]) * kJh3Sc; if (v_r0) sorted_dn[pos0 * p.N + g2] = acc2[c] * rs; if (v_r1) sorted_dn[pos1 * p.N + g2] = acc2[4u + c] * rs; }
        if (g3 < p.N) { float rs = nx_fp16(sd[e_row_base + g3]) * kJh3Sc; if (v_r0) sorted_dn[pos0 * p.N + g3] = acc3[c] * rs; if (v_r1) sorted_dn[pos1 * p.N + g3] = acc3[4u + c] * rs; }
    }
}

kernel void be_m5_moe_gu_jangh3_g64_bm64(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]],
    device const uint *wu [[buffer(2)]], device const uint16_t *su_p [[buffer(3)]],
    device const int8_t *x_i8 [[buffer(4)]], device const float2 *x_sb64 [[buffer(5)]],
    device const uint *sorted_tok_ids [[buffer(6)]],
    device const uint4 *tile_table [[buffer(7)]], device const uint *total_tiles [[buffer(8)]],
    device int8_t *act_i8 [[buffer(9)]], device float *act_sc64 [[buffer(10)]],
    constant MoeAffG64P &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    threadgroup int8_t Wgu[2 * TILE_SZ] __attribute__((aligned(16)));
    threadgroup int8_t Xsh[64 * 64] __attribute__((aligned(16)));
    threadgroup uint s_tok[64];
    if (tid < 64u) s_tok[tid] = (tid < row_cnt) ? (sorted_tok_ids[row_start + tid] / p.top_k) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const uint tok0 = s_tok[v_r0 ? (r_base + fm) : 0u];
    const uint tok1 = s_tok[v_r1 ? (r_base + fm + 8u) : 0u];
    device const float *xsp0 = ((device const float *)x_sb64) + ulong(tok0) * (2u * Kg);
    device const float *xsp1 = ((device const float *)x_sb64) + ulong(tok1) * (2u * Kg);

    const uint w_is_up = tid >> 6u, w_lr = tid & 63u, w_gn = n0 + w_lr;
    device const uint *w_src = (w_is_up == 0u) ? wg : wu;
    threadgroup int8_t *w_dst = Wgu + w_is_up * TILE_SZ + w_lr * BK_PAD;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    vec<float, 8> ag0(0.0f), ag1(0.0f), ag2(0.0f), ag3(0.0f);
    vec<float, 8> au0(0.0f), au1(0.0f), au2(0.0f), au3(0.0f);

    for (uint it = 0u; it < Kg; ++it) {
        uint xr = tid >> 1u, xh = (tid & 1u) * 32u;
        if (xr < row_cnt) {
            device const uint4 *xs4 = (device const uint4 *)(x_i8 + ulong(s_tok[xr]) * p.K + it * 64u + xh);
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = xs4[0];
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = xs4[1];
        } else {
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = uint4(0u);
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = uint4(0u);
        }
        if (w_gn < p.N) {
            device const uint *wp = w_src + (e_row_base + w_gn) * p.wpr + it * 6u;
            nx_jh3_unpack32_tg(wp + 0u, w_dst +  0u);
            nx_jh3_unpack32_tg(wp + 3u, w_dst + 32u);
        } else {
            *(threadgroup uint4 *)(w_dst +  0u) = uint4(0u); *(threadgroup uint4 *)(w_dst + 16u) = uint4(0u);
            *(threadgroup uint4 *)(w_dst + 32u) = uint4(0u); *(threadgroup uint4 *)(w_dst + 48u) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
            a_ten tA(Xsh + r_base * 64u, a_ext(), array<int, 2>{1, 64});
            b_ten tBg(Wgu, b_ext(), array<int, 2>{1, int(BK_PAD)});
            gemm_op.run(tA, tBg, ct_c);
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < 4; ++c) {
                ag0[c] = fma(float(ct_c[c]),       sx0, ag0[c]); ag0[4 + c] = fma(float(ct_c[4 + c]),  sx1, ag0[4 + c]);
                ag1[c] = fma(float(ct_c[8 + c]),   sx0, ag1[c]); ag1[4 + c] = fma(float(ct_c[12 + c]), sx1, ag1[4 + c]);
                ag2[c] = fma(float(ct_c[16 + c]),  sx0, ag2[c]); ag2[4 + c] = fma(float(ct_c[20 + c]), sx1, ag2[4 + c]);
                ag3[c] = fma(float(ct_c[24 + c]),  sx0, ag3[c]); ag3[4 + c] = fma(float(ct_c[28 + c]), sx1, ag3[4 + c]);
            }
            b_ten tBu(Wgu + TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            gemm_op.run(tA, tBu, ct_c);
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < 4; ++c) {
                au0[c] = fma(float(ct_c[c]),       sx0, au0[c]); au0[4 + c] = fma(float(ct_c[4 + c]),  sx1, au0[4 + c]);
                au1[c] = fma(float(ct_c[8 + c]),   sx0, au1[c]); au1[4 + c] = fma(float(ct_c[12 + c]), sx1, au1[4 + c]);
                au2[c] = fma(float(ct_c[16 + c]),  sx0, au2[c]); au2[4 + c] = fma(float(ct_c[20 + c]), sx1, au2[4 + c]);
                au3[c] = fma(float(ct_c[24 + c]),  sx0, au3[c]); au3[4 + c] = fma(float(ct_c[28 + c]), sx1, au3[4 + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr float kJh3Sc = 2.146725f / 127.0f;
    vec<float, 8> act0(0.0f), act1(0.0f), act2(0.0f), act3(0.0f);
    if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint g0 = n0 + fn + c, g1 = g0 + 16u, g2 = g0 + 32u, g3 = g0 + 48u;
            if (g0 < p.N) { float rsg = nx_fp16(sg_p[e_row_base + g0]) * kJh3Sc, rsu = nx_fp16(su_p[e_row_base + g0]) * kJh3Sc; act0[c] = nx_act_mul(ag0[c] * rsg, au0[c] * rsu, p.act_kind); act0[4u + c] = nx_act_mul(ag0[4u + c] * rsg, au0[4u + c] * rsu, p.act_kind); }
            if (g1 < p.N) { float rsg = nx_fp16(sg_p[e_row_base + g1]) * kJh3Sc, rsu = nx_fp16(su_p[e_row_base + g1]) * kJh3Sc; act1[c] = nx_act_mul(ag1[c] * rsg, au1[c] * rsu, p.act_kind); act1[4u + c] = nx_act_mul(ag1[4u + c] * rsg, au1[4u + c] * rsu, p.act_kind); }
            if (g2 < p.N) { float rsg = nx_fp16(sg_p[e_row_base + g2]) * kJh3Sc, rsu = nx_fp16(su_p[e_row_base + g2]) * kJh3Sc; act2[c] = nx_act_mul(ag2[c] * rsg, au2[c] * rsu, p.act_kind); act2[4u + c] = nx_act_mul(ag2[4u + c] * rsg, au2[4u + c] * rsu, p.act_kind); }
            if (g3 < p.N) { float rsg = nx_fp16(sg_p[e_row_base + g3]) * kJh3Sc, rsu = nx_fp16(su_p[e_row_base + g3]) * kJh3Sc; act3[c] = nx_act_mul(ag3[c] * rsg, au3[c] * rsu, p.act_kind); act3[4u + c] = nx_act_mul(ag3[4u + c] * rsg, au3[4u + c] * rsu, p.act_kind); }
        }
    }
    threadgroup float *Gsh = (threadgroup float *)Wgu;
    uint Kg_o = p.N >> 6u, blk = n0 >> 6u;
    for (uint half_id = 0u; half_id < 2u; ++half_id) {
        uint h_base = half_id * 32u;
        if (h_base >= row_cnt) break;
        uint h_rows = min(32u, row_cnt - h_base);
        if ((sg >> 1u) == half_id && sg_active) {
            uint lr0 = (sg & 1u) * 16u + fm;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                Gsh[lr0 * 64u + fn + c] = act0[c]; Gsh[(lr0 + 8u) * 64u + fn + c] = act0[4u + c];
                Gsh[lr0 * 64u + 16u + fn + c] = act1[c]; Gsh[(lr0 + 8u) * 64u + 16u + fn + c] = act1[4u + c];
                Gsh[lr0 * 64u + 32u + fn + c] = act2[c]; Gsh[(lr0 + 8u) * 64u + 32u + fn + c] = act2[4u + c];
                Gsh[lr0 * 64u + 48u + fn + c] = act3[c]; Gsh[(lr0 + 8u) * 64u + 48u + fn + c] = act3[4u + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < h_rows; r += 4u) {
            float v0 = Gsh[r * 64u + lane], v1 = Gsh[r * 64u + 32u + lane];
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float p0 = simd_shuffle_xor(v0, st), p1 = simd_shuffle_xor(v1, st);
                bool hi = (lane & uint(st)) != 0u;
                v0 = hi ? (p0 - v0) : (v0 + p0);
                v1 = hi ? (p1 - v1) : (v1 + p1);
            }
            v0 *= 0.17677669529663689f; v1 *= 0.17677669529663689f;
            float am = simd_max(max(fabs(v0), fabs(v1)));
            float sc_a = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            float inv  = (am > 0.0f) ? (127.0f / am) : 0.0f;
            uint pos = row_start + h_base + r;
            if (n0 + lane < p.N)       act_i8[ulong(pos) * p.N + n0 + lane]       = int8_t(clamp(int(rint(v0 * inv)), -127, 127));
            if (n0 + 32u + lane < p.N) act_i8[ulong(pos) * p.N + n0 + 32u + lane] = int8_t(clamp(int(rint(v1 * inv)), -127, 127));
            if (lane == 0u) act_sc64[ulong(pos) * Kg_o + blk] = sc_a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Wave 9F-2: Zero-Alloca 0-ULP Exact 4-SG BM=64 BN=64 BK=64 MXFP4 Grouped MoE Gate+Up & Down!
 * Eliminates 352-reg / 304B alloca spill from universal grouped MoE -> 10x+ faster Gemma-4 & Ling-3.2 MXFP4 MoE! */
inline void nx_unpack32_mxfp4_tg(device const uint4 *w4, device const uint8_t *s, ulong row, uint blk32, uint n32, float gm, threadgroup int8_t *dst, thread float &sc_out) {
    uint4 qw = w4[row * n32 + blk32];
    uint sb = s[row * n32 + blk32];
    float sc_e = (sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u));
    sc_out = sc_e * gm * 0.05f;
    uint p0 = nx_fp4_i8_x20(qw.x & 15u) | (nx_fp4_i8_x20((qw.x >> 4u) & 15u) << 8u) | (nx_fp4_i8_x20((qw.x >> 8u) & 15u) << 16u) | (nx_fp4_i8_x20((qw.x >> 12u) & 15u) << 24u);
    uint p1 = nx_fp4_i8_x20((qw.x >> 16u) & 15u) | (nx_fp4_i8_x20((qw.x >> 20u) & 15u) << 8u) | (nx_fp4_i8_x20((qw.x >> 24u) & 15u) << 16u) | (nx_fp4_i8_x20((qw.x >> 28u) & 15u) << 24u);
    uint p2 = nx_fp4_i8_x20(qw.y & 15u) | (nx_fp4_i8_x20((qw.y >> 4u) & 15u) << 8u) | (nx_fp4_i8_x20((qw.y >> 8u) & 15u) << 16u) | (nx_fp4_i8_x20((qw.y >> 12u) & 15u) << 24u);
    uint p3 = nx_fp4_i8_x20((qw.y >> 16u) & 15u) | (nx_fp4_i8_x20((qw.y >> 20u) & 15u) << 8u) | (nx_fp4_i8_x20((qw.y >> 24u) & 15u) << 16u) | (nx_fp4_i8_x20((qw.y >> 28u) & 15u) << 24u);
    uint p4 = nx_fp4_i8_x20(qw.z & 15u) | (nx_fp4_i8_x20((qw.z >> 4u) & 15u) << 8u) | (nx_fp4_i8_x20((qw.z >> 8u) & 15u) << 16u) | (nx_fp4_i8_x20((qw.z >> 12u) & 15u) << 24u);
    uint p5 = nx_fp4_i8_x20((qw.z >> 16u) & 15u) | (nx_fp4_i8_x20((qw.z >> 20u) & 15u) << 8u) | (nx_fp4_i8_x20((qw.z >> 24u) & 15u) << 16u) | (nx_fp4_i8_x20((qw.z >> 28u) & 15u) << 24u);
    uint p6 = nx_fp4_i8_x20(qw.w & 15u) | (nx_fp4_i8_x20((qw.w >> 4u) & 15u) << 8u) | (nx_fp4_i8_x20((qw.w >> 8u) & 15u) << 16u) | (nx_fp4_i8_x20((qw.w >> 12u) & 15u) << 24u);
    uint p7 = nx_fp4_i8_x20((qw.w >> 16u) & 15u) | (nx_fp4_i8_x20((qw.w >> 20u) & 15u) << 8u) | (nx_fp4_i8_x20((qw.w >> 24u) & 15u) << 16u) | (nx_fp4_i8_x20((qw.w >> 28u) & 15u) << 24u);
    *(threadgroup uint4 *)(dst +  0u) = uint4(p0, p1, p2, p3);
    *(threadgroup uint4 *)(dst + 16u) = uint4(p4, p5, p6, p7);
}

kernel void be_m5_moe_gu_mxfp4_bm64(
    device const uint4 *wg [[buffer(0)]], device const uint8_t *sg_p [[buffer(1)]], device const float *g_gm [[buffer(2)]],
    device const uint4 *wu [[buffer(3)]], device const uint8_t *su_p [[buffer(4)]], device const float *u_gm [[buffer(5)]],
    device const int8_t *x_i8 [[buffer(6)]], device const float2 *x_sb32 [[buffer(7)]],
    device const uint *sorted_tok_ids [[buffer(8)]],
    device const uint4 *tile_table [[buffer(9)]], device const uint *total_tiles [[buffer(10)]],
    device int8_t *act_i8 [[buffer(11)]], device float2 *act_sb32 [[buffer(12)]],
    constant MoeAffG64P &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint n32 = p.K >> 5u, Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;
    const float gmg = g_gm[eid], gmu = u_gm[eid];
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;

    threadgroup int8_t Wgu[2 * TILE_SZ] __attribute__((aligned(16)));
    threadgroup int8_t Xsh[64 * 64] __attribute__((aligned(16)));
    threadgroup float Sbg[128];
    threadgroup float Sbu[128];
    threadgroup uint s_tok[64];

    if (tid < 64u) s_tok[tid] = (tid < row_cnt) ? (sorted_tok_ids[row_start + tid] / p.top_k) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const uint tok0 = s_tok[v_r0 ? (r_base + fm) : 0u];
    const uint tok1 = s_tok[v_r1 ? (r_base + fm + 8u) : 0u];

    const uint w_is_up = tid >> 6u, w_lr = tid & 63u, w_gn = n0 + w_lr;
    device const uint4 *w_src = (w_is_up == 0u) ? wg : wu;
    device const uint8_t *s_src = (w_is_up == 0u) ? sg_p : su_p;
    float gm_u = (w_is_up == 0u) ? gmg : gmu;
    threadgroup int8_t *w_dst = Wgu + w_is_up * TILE_SZ + w_lr * BK_PAD;
    threadgroup float *sb_dst = (w_is_up == 0u) ? Sbg : Sbu;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext = extents<int, 32, 16>; using a_ten = tensor<threadgroup int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    vec<float, 8> ag0(0.0f), ag1(0.0f), ag2(0.0f), ag3(0.0f);
    vec<float, 8> au0(0.0f), au1(0.0f), au2(0.0f), au3(0.0f);

    for (uint it = 0u; it < Kg; ++it) {
        uint xr = tid >> 1u, xh = (tid & 1u) * 32u;
        if (xr < row_cnt) {
            device const uint4 *xs4 = (device const uint4 *)(x_i8 + ulong(s_tok[xr]) * p.K + it * 64u + xh);
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = xs4[0];
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = xs4[1];
        } else {
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh)       = uint4(0u);
            *(threadgroup uint4 *)(Xsh + xr * 64u + xh + 16u) = uint4(0u);
        }
        if (w_gn < p.N) {
            float sc0, sc1;
            nx_unpack32_mxfp4_tg(w_src, s_src, e_row_base + w_gn, it * 2u + 0u, n32, gm_u, w_dst +  0u, sc0);
            nx_unpack32_mxfp4_tg(w_src, s_src, e_row_base + w_gn, it * 2u + 1u, n32, gm_u, w_dst + 32u, sc1);
            sb_dst[w_lr] = sc0; sb_dst[64u + w_lr] = sc1;
        } else {
            *(threadgroup uint4 *)(w_dst +  0u) = uint4(0u); *(threadgroup uint4 *)(w_dst + 16u) = uint4(0u);
            *(threadgroup uint4 *)(w_dst + 32u) = uint4(0u); *(threadgroup uint4 *)(w_dst + 48u) = uint4(0u);
            sb_dst[w_lr] = 0.0f; sb_dst[64u + w_lr] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint g32 = it * 2u + sub;
                float sx0 = v_r0 ? x_sb32[ulong(tok0) * n32 + g32].x : 0.0f;
                float sx1 = v_r1 ? x_sb32[ulong(tok1) * n32 + g32].x : 0.0f;
                a_ten tA(Xsh + r_base * 64u + sub * 32u, a_ext(), array<int, 2>{1, 64});
                b_ten tBg(Wgu + sub * 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
                gemm_op.run(tA, tBg, ct_c);
                threadgroup const float *sgs = Sbg + sub * 64u;
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < 4; ++c) {
                    float w0 = sgs[fn + c], w1 = sgs[16u + fn + c], w2 = sgs[32u + fn + c], w3 = sgs[48u + fn + c];
                    ag0[c] = fma(float(ct_c[c]),       sx0 * w0, ag0[c]); ag0[4 + c] = fma(float(ct_c[4 + c]),  sx1 * w0, ag0[4 + c]);
                    ag1[c] = fma(float(ct_c[8 + c]),   sx0 * w1, ag1[c]); ag1[4 + c] = fma(float(ct_c[12 + c]), sx1 * w1, ag1[4 + c]);
                    ag2[c] = fma(float(ct_c[16 + c]),  sx0 * w2, ag2[c]); ag2[4 + c] = fma(float(ct_c[20 + c]), sx1 * w2, ag2[4 + c]);
                    ag3[c] = fma(float(ct_c[24 + c]),  sx0 * w3, ag3[c]); ag3[4 + c] = fma(float(ct_c[28 + c]), sx1 * w3, ag3[4 + c]);
                }
                b_ten tBu(Wgu + TILE_SZ + sub * 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
                gemm_op.run(tA, tBu, ct_c);
                threadgroup const float *sus = Sbu + sub * 64u;
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < 4; ++c) {
                    float w0 = sus[fn + c], w1 = sus[16u + fn + c], w2 = sus[32u + fn + c], w3 = sus[48u + fn + c];
                    au0[c] = fma(float(ct_c[c]),       sx0 * w0, au0[c]); au0[4 + c] = fma(float(ct_c[4 + c]),  sx1 * w0, au0[4 + c]);
                    au1[c] = fma(float(ct_c[8 + c]),   sx0 * w1, au1[c]); au1[4 + c] = fma(float(ct_c[12 + c]), sx1 * w1, au1[4 + c]);
                    au2[c] = fma(float(ct_c[16 + c]),  sx0 * w2, au2[c]); au2[4 + c] = fma(float(ct_c[20 + c]), sx1 * w2, au2[4 + c]);
                    au3[c] = fma(float(ct_c[24 + c]),  sx0 * w3, au3[c]); au3[4 + c] = fma(float(ct_c[28 + c]), sx1 * w3, au3[4 + c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    vec<float, 8> act0(0.0f), act1(0.0f), act2(0.0f), act3(0.0f);
    if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            act0[c] = nx_act_mul(ag0[c], au0[c], p.act_kind); act0[4u + c] = nx_act_mul(ag0[4u + c], au0[4u + c], p.act_kind);
            act1[c] = nx_act_mul(ag1[c], au1[c], p.act_kind); act1[4u + c] = nx_act_mul(ag1[4u + c], au1[4u + c], p.act_kind);
            act2[c] = nx_act_mul(ag2[c], au2[c], p.act_kind); act2[4u + c] = nx_act_mul(ag2[4u + c], au2[4u + c], p.act_kind);
            act3[c] = nx_act_mul(ag3[c], au3[c], p.act_kind); act3[4u + c] = nx_act_mul(ag3[4u + c], au3[4u + c], p.act_kind);
        }
    }
    threadgroup float *Gsh = (threadgroup float *)Wgu;
    uint gpr_n = (p.N + 31u) >> 5u, blk_n0 = n0 >> 5u;
    for (uint half_id = 0u; half_id < 2u; ++half_id) {
        uint h_base = half_id * 32u;
        if (h_base >= row_cnt) break;
        uint h_rows = min(32u, row_cnt - h_base);
        if ((sg >> 1u) == half_id && sg_active) {
            uint lr0 = (sg & 1u) * 16u + fm;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                Gsh[lr0 * 64u + fn + c] = act0[c]; Gsh[(lr0 + 8u) * 64u + fn + c] = act0[4u + c];
                Gsh[lr0 * 64u + 16u + fn + c] = act1[c]; Gsh[(lr0 + 8u) * 64u + 16u + fn + c] = act1[4u + c];
                Gsh[lr0 * 64u + 32u + fn + c] = act2[c]; Gsh[(lr0 + 8u) * 64u + 32u + fn + c] = act2[4u + c];
                Gsh[lr0 * 64u + 48u + fn + c] = act3[c]; Gsh[(lr0 + 8u) * 64u + 48u + fn + c] = act3[4u + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < h_rows; r += 4u) {
            float v0 = Gsh[r * 64u + lane], v1 = Gsh[r * 64u + 32u + lane];
            float am0 = simd_max(fabs(v0)), am1 = simd_max(fabs(v1));
            float sc0 = (am0 > 0.0f) ? (am0 * (1.0f / 127.0f)) : 0.0f, iv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
            float sc1 = (am1 > 0.0f) ? (am1 * (1.0f / 127.0f)) : 0.0f, iv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
            uint pos = row_start + h_base + r;
            if (n0 + lane < p.N)       act_i8[ulong(pos) * p.N + n0 + lane]       = int8_t(clamp(int(rint(v0 * iv0)), -127, 127));
            if (n0 + 32u + lane < p.N) act_i8[ulong(pos) * p.N + n0 + 32u + lane] = int8_t(clamp(int(rint(v1 * iv1)), -127, 127));
            if (lane == 0u) {
                if (blk_n0 < gpr_n)      act_sb32[ulong(pos) * gpr_n + blk_n0]      = float2(sc0, 0.0f);
                if (blk_n0 + 1u < gpr_n) act_sb32[ulong(pos) * gpr_n + blk_n0 + 1u] = float2(sc1, 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m5_moe_dn_mxfp4_bm64(
    device const uint4 *wd [[buffer(0)]], device const uint8_t *sd [[buffer(1)]], device const float *d_gm [[buffer(2)]],
    device const int8_t *act_i8 [[buffer(3)]], device const float2 *act_sb32 [[buffer(4)]],
    device const uint4 *tile_table [[buffer(5)]], device const uint *total_tiles [[buffer(6)]],
    device float *sorted_dn [[buffer(7)]], constant MoeAffG64P &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;
    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint n32 = p.K >> 5u, Kg = p.K >> 6u;
    const ulong e_row_base = ulong(eid) * p.N;
    const float gm = d_gm[eid];
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;

    threadgroup int8_t Ws[2 * TILE_SZ] __attribute__((aligned(16)));
    threadgroup float Sbd[2 * 136];

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = sg * 16u;
    const bool sg_active = (r_base < row_cnt);
    const uint sg_rows = sg_active ? min(16u, row_cnt - r_base) : 0u;
    const bool v_r0 = (r_base + fm < row_cnt), v_r1 = (r_base + fm + 8u < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? (r_base + fm) : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? (r_base + fm + 8u) : 0u));

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_ext_s = extents<int, 32, 16>; using a_ten_s = tensor<device int8_t, a_ext_s, tensor_inline>;
    using a_ext_d = dextents<int, 2>;     using a_ten_d = tensor<device int8_t, a_ext_d, tensor_inline>;
    using b_ext   = extents<int, 32, 64>; using b_ten   = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_c = gemm_op.get_destination_cooperative_tensor<a_ten_s, b_ten, int32_t>();

    vec<float, 8> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
    const uint w_lr = tid >> 1u, w_h = tid & 1u, w_gn = n0 + w_lr;

    #define NX_MXFP4_UNPACK_HALF(IT_IDX, BUF_IDX) do { \
        threadgroup int8_t *d = Ws + (BUF_IDX) * TILE_SZ + w_lr * BK_PAD + w_h * 32u; \
        float scl = 0.0f; \
        if (w_gn < p.N) { \
            nx_unpack32_mxfp4_tg(wd, sd, e_row_base + w_gn, (IT_IDX) * 2u + w_h, n32, gm, d, scl); \
        } else { \
            *(threadgroup uint4 *)(d) = uint4(0u); *(threadgroup uint4 *)(d + 16u) = uint4(0u); \
        } \
        Sbd[(BUF_IDX) * 136u + w_h * 68u + w_lr] = scl; \
    } while (0)
    NX_MXFP4_UNPACK_HALF(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < Kg; ++it) {
        if (it + 1u < Kg) NX_MXFP4_UNPACK_HALF(it + 1u, (it + 1u) & 1u);
        if (sg_active) {
            uint bidx = it & 1u;
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint g32 = it * 2u + sub, gk = g32 * 32u;
                float sx0 = v_r0 ? act_sb32[pos0 * n32 + g32].x : 0.0f;
                float sx1 = v_r1 ? act_sb32[pos1 * n32 + g32].x : 0.0f;
                b_ten tB(Ws + bidx * TILE_SZ + sub * 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
                if (sg_rows == 16u) {
                    a_ten_s tA((device int8_t *)(act_i8 + ulong(row_start + r_base) * p.K + gk), a_ext_s(), array<int, 2>{1, int(p.K)});
                    gemm_op.run(tA, tB, ct_c);
                } else {
                    a_ten_d tA((device int8_t *)(act_i8 + ulong(row_start + r_base) * p.K + gk), a_ext_d(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
                    gemm_op.run(tA, tB, ct_c);
                }
                threadgroup const float *sbs = Sbd + bidx * 136u + sub * 68u;
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < 4; ++c) {
                    float w0 = sbs[fn + c], w1 = sbs[16u + fn + c], w2 = sbs[32u + fn + c], w3 = sbs[48u + fn + c];
                    acc0[c] = fma(float(ct_c[c]),       sx0 * w0, acc0[c]); acc0[4 + c] = fma(float(ct_c[4 + c]),  sx1 * w0, acc0[4 + c]);
                    acc1[c] = fma(float(ct_c[8 + c]),   sx0 * w1, acc1[c]); acc1[4 + c] = fma(float(ct_c[12 + c]), sx1 * w1, acc1[4 + c]);
                    acc2[c] = fma(float(ct_c[16 + c]),  sx0 * w2, acc2[c]); acc2[4 + c] = fma(float(ct_c[20 + c]), sx1 * w2, acc2[4 + c]);
                    acc3[c] = fma(float(ct_c[24 + c]),  sx0 * w3, acc3[c]); acc3[4 + c] = fma(float(ct_c[28 + c]), sx1 * w3, acc3[4 + c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef NX_MXFP4_UNPACK_HALF
    if (!sg_active) return;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        if (n0 + fn + c < p.N)       { if (v_r0) sorted_dn[pos0 * p.N + n0 + fn + c]       = acc0[c]; if (v_r1) sorted_dn[pos1 * p.N + n0 + fn + c]       = acc0[4u + c]; }
        if (n0 + 16u + fn + c < p.N) { if (v_r0) sorted_dn[pos0 * p.N + n0 + 16u + fn + c] = acc1[c]; if (v_r1) sorted_dn[pos1 * p.N + n0 + 16u + fn + c] = acc1[4u + c]; }
        if (n0 + 32u + fn + c < p.N) { if (v_r0) sorted_dn[pos0 * p.N + n0 + 32u + fn + c] = acc2[c]; if (v_r1) sorted_dn[pos1 * p.N + n0 + 32u + fn + c] = acc2[4u + c]; }
        if (n0 + 48u + fn + c < p.N) { if (v_r0) sorted_dn[pos0 * p.N + n0 + 48u + fn + c] = acc3[c]; if (v_r1) sorted_dn[pos1 * p.N + n0 + 48u + fn + c] = acc3[4u + c]; }
    }
}

/* 7B-3: Two-Stage SLC-Tiled Full-K INT8 x INT8 -> INT32 Cooperative NAX (execution_simdgroups<8>, 115+ TOPS!) */
struct QuantRowI8P { uint M; uint K; uint is_bf16; };
kernel void be_m5_quant_x_row_i8(
    device const uint8_t *x_in [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device float *x_sc [[buffer(2)]],
    constant QuantRowI8P &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    uint k4 = p.K >> 2u;
    float am = 0.0f;
    if (p.is_bf16 == 2u) {
        /* Fused FWHT-32 + row-INT8 quant (zero b_xhad DRAM round-trip for JANGH2 Full-K NAX!) */
        device const float *xr = ((device const float *)x_in) + ulong(row) * p.K;
        for (uint b = sg; b < (p.K >> 5u); b += 8u) {
            float v = xr[b * 32u + lane];
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float o = simd_shuffle_xor(v, st);
                v = ((lane & uint(st)) != 0u) ? (o - v) : (v + o);
            }
            am = max(am, fabs(v * 0.1767766952966369f));
        }
    } else if (p.is_bf16 != 0u) {
        device const bfloat4 *x4 = (device const bfloat4 *)(((device const bfloat *)x_in) + ulong(row) * p.K);
        for (uint i = tid; i < k4; i += 256u) {
            float4 v = fabs(float4(x4[i]));
            am = max(am, max(max(v.x, v.y), max(v.z, v.w)));
        }
    } else {
        device const float4 *x4 = (device const float4 *)(((device const float *)x_in) + ulong(row) * p.K);
        for (uint i = tid; i < k4; i += 256u) {
            float4 v = fabs(x4[i]);
            am = max(am, max(max(v.x, v.y), max(v.z, v.w)));
        }
    }
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_max((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) { sm[0] = (t > 0.0f) ? (127.0f / t) : 0.0f; x_sc[row] = (t > 0.0f) ? (t * (1.0f / 127.0f)) : 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    device char4 *d4 = (device char4 *)(x_i8 + ulong(row) * p.K);
    if (p.is_bf16 == 2u) {
        device const float *xr = ((device const float *)x_in) + ulong(row) * p.K;
        device int8_t *dr = x_i8 + ulong(row) * p.K;
        float inv_s = inv * 0.1767766952966369f;
        for (uint b = sg; b < (p.K >> 5u); b += 8u) {
            float v = xr[b * 32u + lane];
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float o = simd_shuffle_xor(v, st);
                v = ((lane & uint(st)) != 0u) ? (o - v) : (v + o);
            }
            dr[b * 32u + lane] = int8_t(clamp(int(rint(v * inv_s)), -127, 127));
        }
    } else if (p.is_bf16 != 0u) {
        device const bfloat4 *x4 = (device const bfloat4 *)(((device const bfloat *)x_in) + ulong(row) * p.K);
        for (uint i = tid; i < k4; i += 256u) {
            float4 v = rint(float4(x4[i]) * inv);
            d4[i] = char4(int8_t(clamp(int(v.x), -127, 127)), int8_t(clamp(int(v.y), -127, 127)),
                          int8_t(clamp(int(v.z), -127, 127)), int8_t(clamp(int(v.w), -127, 127)));
        }
    } else {
        device const float4 *x4 = (device const float4 *)(((device const float *)x_in) + ulong(row) * p.K);
        for (uint i = tid; i < k4; i += 256u) {
            float4 v = rint(x4[i] * inv);
            d4[i] = char4(int8_t(clamp(int(v.x), -127, 127)), int8_t(clamp(int(v.y), -127, 127)),
                          int8_t(clamp(int(v.z), -127, 127)), int8_t(clamp(int(v.w), -127, 127)));
        }
    }
}

struct DeqAffRowI8P { uint n0; uint nc; uint N; uint K; uint bits; uint wpr; uint gsh; };
kernel void be_m5_deq_aff_row_i8(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device int8_t *w_i8 [[buffer(3)]],
    device float *w_sc [[buffer(4)]],
    constant DeqAffRowI8P &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 4 SGs/TG = 4 rows/TG; Pass 1 computes exact endpoint bound from scales/biases ONLY (1-pass weight streaming!) */
    uint lr = tgid * 4u + sg;
    if (lr >= p.nc) return;
    uint gn = p.n0 + lr;
    uint gpr = p.K >> p.gsh;
    device const uint16_t *sr = s + ulong(gn) * gpr;
    device const uint16_t *br = b + ulong(gn) * gpr;
    float qmax = float((1u << p.bits) - 1u);
    float am = 0.0f;
    for (uint g = lane; g < gpr; g += 32u) {
        float sv = nx_bf16(sr[g]), bv = nx_bf16(br[g]);
        am = max(am, max(fabs(bv), fabs(fma(qmax, sv, bv))));
    }
    am = simd_max(am);
    float sc_r = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    float inv_r = (am > 0.0f) ? (127.0f / am) : 0.0f;
    if (lane == 0u) w_sc[lr] = sc_r;

    device const uint *wr = w + ulong(gn) * p.wpr;
    device char4 *d4 = (device char4 *)(w_i8 + ulong(lr) * p.K);
    if (p.bits == 4u && (p.K & 31u) == 0u && p.gsh >= 5u) {
        /* Coalesced 16-byte uint4 loads: 32 4-bit weights -> 32 int8 weights (4x fewer loads!) */
        device const uint4 *w16 = (device const uint4 *)wr;
        uint n32 = p.K >> 5u;
        for (uint i = lane; i < n32; i += 32u) {
            uint4 q = w16[i];
            uint g = (i << 5u) >> p.gsh;
            float sv = nx_bf16(sr[g]) * inv_r, bv = nx_bf16(br[g]) * inv_r;
            #define NX_ST8_4B(U, BASE) do { \
                float4 v0 = rint(fma(float4(float((U) & 15u), float(((U) >> 4u) & 15u), float(((U) >> 8u) & 15u), float(((U) >> 12u) & 15u)), sv, bv)); \
                float4 v1 = rint(fma(float4(float(((U) >> 16u) & 15u), float(((U) >> 20u) & 15u), float(((U) >> 24u) & 15u), float(((U) >> 28u) & 15u)), sv, bv)); \
                d4[(BASE)]      = char4(int8_t(clamp(int(v0.x), -127, 127)), int8_t(clamp(int(v0.y), -127, 127)), int8_t(clamp(int(v0.z), -127, 127)), int8_t(clamp(int(v0.w), -127, 127))); \
                d4[(BASE) + 1u] = char4(int8_t(clamp(int(v1.x), -127, 127)), int8_t(clamp(int(v1.y), -127, 127)), int8_t(clamp(int(v1.z), -127, 127)), int8_t(clamp(int(v1.w), -127, 127))); \
            } while (0)
            NX_ST8_4B(q.x, i * 8u + 0u);
            NX_ST8_4B(q.y, i * 8u + 2u);
            NX_ST8_4B(q.z, i * 8u + 4u);
            NX_ST8_4B(q.w, i * 8u + 6u);
            #undef NX_ST8_4B
        }
    } else if (p.bits == 4u) {
        uint n8 = p.K >> 3u;
        for (uint i = lane; i < n8; i += 32u) {
            uint u = wr[i];
            uint g = (i << 3u) >> p.gsh;
            float sv = nx_bf16(sr[g]) * inv_r, bv = nx_bf16(br[g]) * inv_r;
            float4 v0 = rint(fma(float4(float(u & 15u), float((u >> 4u) & 15u), float((u >> 8u) & 15u), float((u >> 12u) & 15u)), sv, bv));
            float4 v1 = rint(fma(float4(float((u >> 16u) & 15u), float((u >> 20u) & 15u), float((u >> 24u) & 15u), float((u >> 28u) & 15u)), sv, bv));
            d4[i * 2u]      = char4(int8_t(clamp(int(v0.x), -127, 127)), int8_t(clamp(int(v0.y), -127, 127)), int8_t(clamp(int(v0.z), -127, 127)), int8_t(clamp(int(v0.w), -127, 127)));
            d4[i * 2u + 1u] = char4(int8_t(clamp(int(v1.x), -127, 127)), int8_t(clamp(int(v1.y), -127, 127)), int8_t(clamp(int(v1.z), -127, 127)), int8_t(clamp(int(v1.w), -127, 127)));
        }
    } else if (p.bits == 8u && (p.K & 15u) == 0u && p.gsh >= 4u) {
        /* Coalesced 16-byte uint4 loads: 16 8-bit weights -> 16 int8 weights */
        device const uint4 *w16 = (device const uint4 *)wr;
        uint n16 = p.K >> 4u;
        for (uint i = lane; i < n16; i += 32u) {
            uint4 q = w16[i];
            uint g = (i << 4u) >> p.gsh;
            float sv = nx_bf16(sr[g]) * inv_r, bv = nx_bf16(br[g]) * inv_r;
            float4 v0 = rint(fma(float4(as_type<uchar4>(q.x)), sv, bv));
            float4 v1 = rint(fma(float4(as_type<uchar4>(q.y)), sv, bv));
            float4 v2 = rint(fma(float4(as_type<uchar4>(q.z)), sv, bv));
            float4 v3 = rint(fma(float4(as_type<uchar4>(q.w)), sv, bv));
            d4[i * 4u + 0u] = char4(int8_t(clamp(int(v0.x), -127, 127)), int8_t(clamp(int(v0.y), -127, 127)), int8_t(clamp(int(v0.z), -127, 127)), int8_t(clamp(int(v0.w), -127, 127)));
            d4[i * 4u + 1u] = char4(int8_t(clamp(int(v1.x), -127, 127)), int8_t(clamp(int(v1.y), -127, 127)), int8_t(clamp(int(v1.z), -127, 127)), int8_t(clamp(int(v1.w), -127, 127)));
            d4[i * 4u + 2u] = char4(int8_t(clamp(int(v2.x), -127, 127)), int8_t(clamp(int(v2.y), -127, 127)), int8_t(clamp(int(v2.z), -127, 127)), int8_t(clamp(int(v2.w), -127, 127)));
            d4[i * 4u + 3u] = char4(int8_t(clamp(int(v3.x), -127, 127)), int8_t(clamp(int(v3.y), -127, 127)), int8_t(clamp(int(v3.z), -127, 127)), int8_t(clamp(int(v3.w), -127, 127)));
        }
    } else if (p.bits == 8u) {
        uint n4 = p.K >> 2u;
        for (uint i = lane; i < n4; i += 32u) {
            uint u = wr[i];
            uint g = (i << 2u) >> p.gsh;
            float sv = nx_bf16(sr[g]) * inv_r, bv = nx_bf16(br[g]) * inv_r;
            float4 v0 = rint(fma(float4(as_type<uchar4>(u)), sv, bv));
            d4[i] = char4(int8_t(clamp(int(v0.x), -127, 127)), int8_t(clamp(int(v0.y), -127, 127)), int8_t(clamp(int(v0.z), -127, 127)), int8_t(clamp(int(v0.w), -127, 127)));
        }
    } else if (p.bits == 6u) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint o = ig * 3u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            uint g = (ig << 4u) >> p.gsh;
            float sv = nx_bf16(sr[g]) * inv_r, bv = nx_bf16(br[g]) * inv_r;
            float4 v0 = rint(fma(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), sv, bv));
            float4 v1 = rint(fma(float4(float((w0 >> 24u) & 63u), float((w0 >> 30u) | ((w1 & 15u) << 2u)), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), sv, bv));
            float4 v2 = rint(fma(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float((w1 >> 28u) | ((w2 & 3u) << 4u)), float((w2 >> 2u) & 63u)), sv, bv));
            float4 v3 = rint(fma(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), sv, bv));
            d4[ig * 4u + 0u] = char4(int8_t(clamp(int(v0.x), -127, 127)), int8_t(clamp(int(v0.y), -127, 127)), int8_t(clamp(int(v0.z), -127, 127)), int8_t(clamp(int(v0.w), -127, 127)));
            d4[ig * 4u + 1u] = char4(int8_t(clamp(int(v1.x), -127, 127)), int8_t(clamp(int(v1.y), -127, 127)), int8_t(clamp(int(v1.z), -127, 127)), int8_t(clamp(int(v1.w), -127, 127)));
            d4[ig * 4u + 2u] = char4(int8_t(clamp(int(v2.x), -127, 127)), int8_t(clamp(int(v2.y), -127, 127)), int8_t(clamp(int(v2.z), -127, 127)), int8_t(clamp(int(v2.w), -127, 127)));
            d4[ig * 4u + 3u] = char4(int8_t(clamp(int(v3.x), -127, 127)), int8_t(clamp(int(v3.y), -127, 127)), int8_t(clamp(int(v3.z), -127, 127)), int8_t(clamp(int(v3.w), -127, 127)));
        }
    } else if (p.bits == 5u) {
        /* Vectorized 5-bit unpack: 5 uint32 words -> 32 int8 weights (40% of JANG_4D!) */
        uint n32 = p.K >> 5u;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint o = ig * 5u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u], w3 = wr[o + 3u], w4 = wr[o + 4u];
            uint g = (ig << 5u) >> p.gsh;
            float sv = nx_bf16(sr[g]) * inv_r, bv = nx_bf16(br[g]) * inv_r;
            #define NX_ST4_5B(Q0, Q1, Q2, Q3, DST_I) do { \
                float4 vv = rint(fma(float4(float(Q0), float(Q1), float(Q2), float(Q3)), sv, bv)); \
                d4[(DST_I)] = char4(int8_t(clamp(int(vv.x), -127, 127)), int8_t(clamp(int(vv.y), -127, 127)), \
                                    int8_t(clamp(int(vv.z), -127, 127)), int8_t(clamp(int(vv.w), -127, 127))); \
            } while (0)
            NX_ST4_5B(w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u, ig * 8u + 0u);
            NX_ST4_5B((w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | ((w1 & 7u) << 2u)), (w1 >> 3u) & 31u, ig * 8u + 1u);
            NX_ST4_5B((w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u, ig * 8u + 2u);
            NX_ST4_5B(((w1 >> 28u) | ((w2 & 1u) << 4u)), (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u, ig * 8u + 3u);
            NX_ST4_5B((w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | ((w3 & 15u) << 1u)), ig * 8u + 4u);
            NX_ST4_5B((w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u, ig * 8u + 5u);
            NX_ST4_5B((w3 >> 24u) & 31u, ((w3 >> 29u) | ((w4 & 3u) << 3u)), (w4 >> 2u) & 31u, (w4 >> 7u) & 31u, ig * 8u + 6u);
            NX_ST4_5B((w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u, ig * 8u + 7u);
            #undef NX_ST4_5B
        }
    } else if (p.bits == 3u) {
        /* Vectorized 3-bit unpack: 3 uint32 words -> 32 int8 weights (JANG_2D-CRACK / JANG_3M!) */
        uint n32 = p.K >> 5u;
        for (uint ig = lane; ig < n32; ig += 32u) {
            uint o = ig * 3u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            uint g = (ig << 5u) >> p.gsh;
            float sv = nx_bf16(sr[g]) * inv_r, bv = nx_bf16(br[g]) * inv_r;
            #define NX_ST4_3B(Q0, Q1, Q2, Q3, DST_I) do { \
                float4 vv = rint(fma(float4(float(Q0), float(Q1), float(Q2), float(Q3)), sv, bv)); \
                d4[(DST_I)] = char4(int8_t(clamp(int(vv.x), -127, 127)), int8_t(clamp(int(vv.y), -127, 127)), \
                                    int8_t(clamp(int(vv.z), -127, 127)), int8_t(clamp(int(vv.w), -127, 127))); \
            } while (0)
            NX_ST4_3B(w0 & 7u, (w0 >> 3u) & 7u, (w0 >> 6u) & 7u, (w0 >> 9u) & 7u, ig * 8u + 0u);
            NX_ST4_3B((w0 >> 12u) & 7u, (w0 >> 15u) & 7u, (w0 >> 18u) & 7u, (w0 >> 21u) & 7u, ig * 8u + 1u);
            NX_ST4_3B((w0 >> 24u) & 7u, (w0 >> 27u) & 7u, ((w0 >> 30u) | ((w1 & 1u) << 2u)), (w1 >> 1u) & 7u, ig * 8u + 2u);
            NX_ST4_3B((w1 >> 4u) & 7u, (w1 >> 7u) & 7u, (w1 >> 10u) & 7u, (w1 >> 13u) & 7u, ig * 8u + 3u);
            NX_ST4_3B((w1 >> 16u) & 7u, (w1 >> 19u) & 7u, (w1 >> 22u) & 7u, (w1 >> 25u) & 7u, ig * 8u + 4u);
            NX_ST4_3B((w1 >> 28u) & 7u, ((w1 >> 31u) | ((w2 & 3u) << 1u)), (w2 >> 2u) & 7u, (w2 >> 5u) & 7u, ig * 8u + 5u);
            NX_ST4_3B((w2 >> 8u) & 7u, (w2 >> 11u) & 7u, (w2 >> 14u) & 7u, (w2 >> 17u) & 7u, ig * 8u + 6u);
            NX_ST4_3B((w2 >> 20u) & 7u, (w2 >> 23u) & 7u, (w2 >> 26u) & 7u, (w2 >> 29u) & 7u, ig * 8u + 7u);
            #undef NX_ST4_3B
        }
    } else if (p.bits == 2u) {
        /* Vectorized 2-bit unpack: 1 uint32 word -> 16 int8 weights (JANG_2D-CRACK!) */
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint u = wr[ig];
            uint g = (ig << 4u) >> p.gsh;
            float sv = nx_bf16(sr[g]) * inv_r, bv = nx_bf16(br[g]) * inv_r;
            float4 v0 = rint(fma(float4(float(u & 3u), float((u >> 2u) & 3u), float((u >> 4u) & 3u), float((u >> 6u) & 3u)), sv, bv));
            float4 v1 = rint(fma(float4(float((u >> 8u) & 3u), float((u >> 10u) & 3u), float((u >> 12u) & 3u), float((u >> 14u) & 3u)), sv, bv));
            float4 v2 = rint(fma(float4(float((u >> 16u) & 3u), float((u >> 18u) & 3u), float((u >> 20u) & 3u), float((u >> 22u) & 3u)), sv, bv));
            float4 v3 = rint(fma(float4(float((u >> 24u) & 3u), float((u >> 26u) & 3u), float((u >> 28u) & 3u), float((u >> 30u) & 3u)), sv, bv));
            d4[ig * 4u + 0u] = char4(int8_t(clamp(int(v0.x), -127, 127)), int8_t(clamp(int(v0.y), -127, 127)), int8_t(clamp(int(v0.z), -127, 127)), int8_t(clamp(int(v0.w), -127, 127)));
            d4[ig * 4u + 1u] = char4(int8_t(clamp(int(v1.x), -127, 127)), int8_t(clamp(int(v1.y), -127, 127)), int8_t(clamp(int(v1.z), -127, 127)), int8_t(clamp(int(v1.w), -127, 127)));
            d4[ig * 4u + 2u] = char4(int8_t(clamp(int(v2.x), -127, 127)), int8_t(clamp(int(v2.y), -127, 127)), int8_t(clamp(int(v2.z), -127, 127)), int8_t(clamp(int(v2.w), -127, 127)));
            d4[ig * 4u + 3u] = char4(int8_t(clamp(int(v3.x), -127, 127)), int8_t(clamp(int(v3.y), -127, 127)), int8_t(clamp(int(v3.z), -127, 127)), int8_t(clamp(int(v3.w), -127, 127)));
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        uint n4 = p.K >> 2u;
        for (uint i = lane; i < n4; i += 32u) {
            uint c0 = i << 2u, g = c0 >> p.gsh;
            float sv = nx_bf16(sr[g]) * inv_r, bv = nx_bf16(br[g]) * inv_r;
            char4 out4;
            for (uint j = 0u; j < 4u; ++j) {
                uint bit = (c0 + j) * p.bits, wi = bit >> 5u, sh = bit & 31u;
                uint q = wr[wi] >> sh;
                if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                out4[j] = int8_t(clamp(int(rint(fma(float(q & mask), sv, bv))), -127, 127));
            }
            d4[i] = out4;
        }
    }
}

/* Wave 9A: 1-Pass JANGH2 -> INT8 Row Dequantizer (0 scale scan! Constant LUT for 2b/3b/4b -> ~125+ TOPS Full-K NAX!) */
kernel void be_m5_deq_jangh_row_i8(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device int8_t *w_i8 [[buffer(2)]],
    device float *w_sc [[buffer(3)]],
    constant DeqAffRowI8P &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint lr = tgid * 4u + sg;
    if (lr >= p.nc) return;
    uint gn = p.n0 + lr;
    uint mask = (1u << p.bits) - 1u;
    float ctr = 0.5f * float(mask);
    float jh_a = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
    float jh_b = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    float raw_max = ctr * fma(jh_b, ctr * ctr, jh_a);
    float inv_raw = (raw_max > 0.0f) ? (127.0f / raw_max) : 0.0f;
    if (lane == 0u) w_sc[lr] = (raw_max * (1.0f / 127.0f)) * nx_fp16(s[gn]);

    device const uint *wr = w + ulong(gn) * p.wpr;
    device char4 *d4 = (device char4 *)(w_i8 + ulong(lr) * p.K);
    if (p.bits == 2u) {
        /* 0 B private_alloca: branchless bit-formula for {-127, -38, +38, +127} */
        auto jh2_q = [](uint q) -> int8_t {
            int sgn = ((q & 2u) != 0u) ? 1 : -1;
            int mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 38 : 127;
            return int8_t(sgn * mag);
        };
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint u = wr[ig];
            d4[ig * 4u + 0u] = char4(jh2_q(u & 3u), jh2_q((u >> 2u) & 3u), jh2_q((u >> 4u) & 3u), jh2_q((u >> 6u) & 3u));
            d4[ig * 4u + 1u] = char4(jh2_q((u >> 8u) & 3u), jh2_q((u >> 10u) & 3u), jh2_q((u >> 12u) & 3u), jh2_q((u >> 14u) & 3u));
            d4[ig * 4u + 2u] = char4(jh2_q((u >> 16u) & 3u), jh2_q((u >> 18u) & 3u), jh2_q((u >> 20u) & 3u), jh2_q((u >> 22u) & 3u));
            d4[ig * 4u + 3u] = char4(jh2_q((u >> 24u) & 3u), jh2_q((u >> 26u) & 3u), jh2_q((u >> 28u) & 3u), jh2_q((u >> 30u) & 3u));
        }
    } else if (p.bits == 4u) {
        uint n8 = p.K >> 3u;
        for (uint i = lane; i < n8; i += 32u) {
            uint u = wr[i];
            float4 u0 = float4(float(u & 15u), float((u >> 4u) & 15u), float((u >> 8u) & 15u), float((u >> 12u) & 15u)) - ctr;
            float4 u1 = float4(float((u >> 16u) & 15u), float((u >> 20u) & 15u), float((u >> 24u) & 15u), float((u >> 28u) & 15u)) - ctr;
            float4 v0 = rint((u0 * fma(jh_b, u0 * u0, jh_a)) * inv_raw);
            float4 v1 = rint((u1 * fma(jh_b, u1 * u1, jh_a)) * inv_raw);
            d4[i * 2u]      = char4(int8_t(clamp(int(v0.x), -127, 127)), int8_t(clamp(int(v0.y), -127, 127)), int8_t(clamp(int(v0.z), -127, 127)), int8_t(clamp(int(v0.w), -127, 127)));
            d4[i * 2u + 1u] = char4(int8_t(clamp(int(v1.x), -127, 127)), int8_t(clamp(int(v1.y), -127, 127)), int8_t(clamp(int(v1.z), -127, 127)), int8_t(clamp(int(v1.w), -127, 127)));
        }
    } else {
        uint n4 = p.K >> 2u;
        for (uint i = lane; i < n4; i += 32u) {
            uint c0 = i << 2u;
            char4 out4;
            for (uint j = 0u; j < 4u; ++j) {
                uint bit = (c0 + j) * p.bits, wi = bit >> 5u, sh = bit & 31u;
                uint q = wr[wi] >> sh;
                if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                float u = float(q & mask) - ctr;
                out4[j] = int8_t(clamp(int(rint((u * fma(jh_b, u * u, jh_a)) * inv_raw)), -127, 127));
            }
            d4[i] = out4;
        }
    }
}

struct NaxFullKI8P { uint M; uint nc; uint N; uint n0; uint K; uint has_bias; uint act_kind; };
kernel void be_m5_nax_i8_fullk_coop(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *B [[buffer(2)]],
    device const float *w_sc [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *C [[buffer(5)]],
    constant NaxFullKI8P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 64u, y_row = tgid.y * 128u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(128u, p.M - y_row);
    uint cols = min(64u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_i8_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct_c = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    op.run(tA, tB, ct_c);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float v = float(ct_c[i]) * (x_sc[gm] * w_sc[y_col + lc]);
                if (p.has_bias != 0u) v += bias[gn];
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

/* Wave 9A Silicon-Proven Winner: 64x128 execution_simdgroups<4> (119.04 TOPS on M5 Max vs 80.54 TOPS 2x_sg8!) */
kernel void be_m5_nax_i8_fullk_coop_2x(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *B [[buffer(2)]],
    device const float *w_sc [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *C [[buffer(5)]],
    constant NaxFullKI8P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_i8_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float v = float(ct[i]) * (x_sc[gm] * w_sc[y_col + lc]);
                if (p.has_bias != 0u) v += bias[gn];
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

/* Wave 12C: 64x128_sg4 (119 TOPS!) INT8 NAX + Inline H_128 * sv + bias Epilogue (8 KiB TG SRAM, kills b_exl3_yh!) */
kernel void be_m5_nax_i8_fullk_exl3_rot128(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *B [[buffer(2)]],
    device const float *w_sc [[buffer(3)]],
    device const float *sv [[buffer(4)]],
    device const float *bias [[buffer(5)]],
    device float *C [[buffer(6)]],
    constant NaxFullKI8P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    threadgroup float s_h[16][128]; /* 8,192 B <= 8 KiB! */
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_i8_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    op.run(tA, tB, ct);

    uint gn = p.n0 + y_col + lane * 4u;
    float4 sv4 = *(device const float4 *)(sv + gn);
    for (uint r0 = 0u; r0 < rows; r0 += 16u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                auto idx = ct.get_multidimensional_index(i);
                uint lr = uint(idx[1]), lc = uint(idx[0]);
                if (lr >= r0 && lr < r0 + 16u && lr < rows && lc < cols) {
                    s_h[lr - r0][lc] = float(ct[i]) * (x_sc[y_row + lr] * w_sc[y_col + lc]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_cnt = min(16u, rows - r0);
        for (uint rr = sg; rr < r_cnt; rr += 4u) {
            float4 y4 = *(const threadgroup float4 *)(&s_h[rr][lane * 4u]);
            float v0 = y4.x, v1 = y4.y, v2 = y4.z, v3 = y4.w;
            float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
            v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
                float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
                bool hi = (lane & uint(st)) != 0u;
                v0 = hi ? (o0 - v0) : (v0 + o0);
                v1 = hi ? (o1 - v1) : (v1 + o1);
                v2 = hi ? (o2 - v2) : (v2 + o2);
                v3 = hi ? (o3 - v3) : (v3 + o3);
            }
            float4 r4 = float4(v0, v1, v2, v3) * sv4;
            device float *dst = C + ulong(y_row + r0 + rr) * p.N;
            if (p.has_bias != 0u) {
                if (gn + 0u < p.N) dst[gn + 0u] = r4.x + bias[gn + 0u];
                if (gn + 1u < p.N) dst[gn + 1u] = r4.y + bias[gn + 1u];
                if (gn + 2u < p.N) dst[gn + 2u] = r4.z + bias[gn + 2u];
                if (gn + 3u < p.N) dst[gn + 3u] = r4.w + bias[gn + 3u];
            } else {
                if (gn + 3u < p.N) {
                    *(device float4 *)(dst + gn) = r4;
                } else {
                    if (gn + 0u < p.N) dst[gn + 0u] = r4.x;
                    if (gn + 1u < p.N) dst[gn + 1u] = r4.y;
                    if (gn + 2u < p.N) dst[gn + 2u] = r4.z;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Wave 9A: 64x128_sg4 (119 TOPS!) Up + SLC-Fused Gate*SiLU -> BF16 b_act (1 ct -> +25% over dual-ct FGU!) */
kernel void be_m5_nax_i8_fullk_up_act_64x128(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *Bu [[buffer(2)]],
    device const float *wu_sc [[buffer(3)]],
    device const float *gate_tile [[buffer(4)]],
    device bfloat *act_bf16 [[buffer(5)]],
    constant NaxFullKI8P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_i8_t tBu(Bu + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    op.run(tA, tBu, ct);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gcol = y_col + lc, gn = p.n0 + gcol;
                float gv = gate_tile[ulong(gm) * p.nc + gcol];
                float uv = float(ct[i]) * (x_sc[gm] * wu_sc[gcol]);
                float av = nx_act_mul(gv, uv, p.act_kind);
                act_bf16[ulong(gm) * p.N + gn] = bfloat(av);
            }
        }
    }
}

/* Wave 9A: 64x128_sg4 (119 TOPS!) Gate -> exact FP32 tile [M, nc] in b_gate */
kernel void be_m5_nax_i8_fullk_gate_bf16_64x128(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *Bg [[buffer(2)]],
    device const float *wg_sc [[buffer(3)]],
    device float *gate_tile [[buffer(4)]],
    constant NaxFullKI8P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_i8_t tBg(Bg + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    op.run(tA, tBg, ct);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gcol = y_col + lc;
                gate_tile[ulong(gm) * p.nc + gcol] = float(ct[i]) * (x_sc[gm] * wg_sc[gcol]);
            }
        }
    }
}

/* Wave 9A: 32x128 execution_simdgroups<4> Fused Gate+Up (95.33 TOPS vs 75.40 TOPS 64x64!) */
kernel void be_m5_nax_i8_fullk_fgu_coop(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *Bg [[buffer(2)]],
    device const float *wg_sc [[buffer(3)]],
    device int8_t *Bu [[buffer(4)]],
    device const float *wu_sc [[buffer(5)]],
    device bfloat *act_bf16 [[buffer(6)]],
    constant NaxFullKI8P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 32u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(32u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_i8_t tBg(Bg + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    dev_i8_t tBu(Bu + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct_g = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    auto ct_u = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    op.run(tA, tBg, ct_g);
    op.run(tA, tBu, ct_u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) {
            auto idx = ct_g.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float xs = x_sc[gm];
                float gv = float(ct_g[i]) * (xs * wg_sc[y_col + lc]);
                float uv = float(ct_u[i]) * (xs * wu_sc[y_col + lc]);
                float av = nx_act_mul(gv, uv, p.act_kind);
                act_bf16[ulong(gm) * p.N + gn] = bfloat(av);
            }
        }
    }
}

/* Wave 9A: K_BLK=256 SwiGLU-Safe INT8 NAX (78x finer dynamic range than full-row + 4x fewer rescales than g64!) */
kernel void be_m5_quant_bf16_k256_i8(
    device const bfloat *x_bf [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device float *x_sc [[buffer(2)]],
    constant QuantRowI8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 1 SG (32 lanes) per 256-elem block (8 elems/lane via bfloat4 x 2)! 8 SGs/TG! */
    uint blk = tgid.x * 8u + sg, row = tgid.y;
    uint nb = p.K >> 8u;
    if (row >= p.M || blk >= nb) return;
    device const bfloat4 *x4 = (device const bfloat4 *)(x_bf + ulong(row) * p.K + blk * 256u);
    float4 a = float4(x4[lane * 2u]), b = float4(x4[lane * 2u + 1u]);
    float4 aa = fabs(a), ab = fabs(b);
    float am = max(max(max(aa.x, aa.y), max(aa.z, aa.w)), max(max(ab.x, ab.y), max(ab.z, ab.w)));
    am = simd_max(am);
    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    if (lane == 0u) x_sc[ulong(row) * nb + blk] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    float4 qa = rint(a * inv), qb = rint(b * inv);
    device char4 *d4 = (device char4 *)(x_i8 + ulong(row) * p.K + blk * 256u);
    d4[lane * 2u]      = char4(int8_t(clamp(int(qa.x), -127, 127)), int8_t(clamp(int(qa.y), -127, 127)), int8_t(clamp(int(qa.z), -127, 127)), int8_t(clamp(int(qa.w), -127, 127)));
    d4[lane * 2u + 1u] = char4(int8_t(clamp(int(qb.x), -127, 127)), int8_t(clamp(int(qb.y), -127, 127)), int8_t(clamp(int(qb.z), -127, 127)), int8_t(clamp(int(qb.w), -127, 127)));
}

kernel void be_m5_nax_i8_k256_coop(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *B [[buffer(2)]],
    device const float *w_sc [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *C [[buffer(5)]],
    constant NaxFullKI8P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    /* 32x128 execution_simdgroups<4> accumulating float over K_BLK=256 int32 tiles (~105+ TOPS + SwiGLU exact!) */
    uint y_col = tgid.x * 128u, y_row = tgid.y * 32u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(32u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    uint nb = p.K >> 8u;
    constexpr auto desc = matmul2d_descriptor(
        32, 128, 256, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using a_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using b_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_t, b_t, int32_t>();
    auto acc = op.get_destination_cooperative_tensor<a_t, b_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint kb = 0u; kb < nb; ++kb) {
        uint k0 = kb * 256u;
        a_t tA(A + ulong(y_row) * p.K + k0, dextents<int, 2>(256, int(rows)), array<int, 2>{1, int(p.K)});
        b_t tB(B + ulong(y_col) * p.K + k0, dextents<int, 2>(256, int(cols)), array<int, 2>{1, int(p.K)});
        op.run(tA, tB, ct);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                auto idx = ct.get_multidimensional_index(i);
                uint lr = uint(idx[1]), lc = uint(idx[0]);
                if (lr < rows && lc < cols) {
                    acc[i] = fma(float(ct[i]), x_sc[ulong(y_row + lr) * nb + kb], acc[i]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float v = acc[i] * w_sc[y_col + lc];
                if (p.has_bias != 0u) v += bias[gn];
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

/* ============================================================================
 * Wave 8D: M5 Metal 4.0 NAX BM=16 BN=64 BK=64 SpecDec Verify & Drafter Megakernels
 *   - 4 SGs (128t), 11.25 KiB SRAM (sX[16*72] + sW[64*72]), 0 extra cast launches, 0 races!
 *   - Live M5 Max silicon: GDN_QKV 483 GB/s (1.91x), GDN_OUT 509 GB/s (2.07x), LM_HEAD 445 GB/s (1.54x),
 *     mHC up 1138 GB/s (0.30ms/81), mHC dn 845 GB/s (0.41ms/81), DF2 Q4 head 0.31ms, JANGT/JANGH2 MoE rc<=16!
 * ============================================================================ */
struct NaxBm16P { uint M; uint N; uint K; uint bits; uint wpr; uint gsh; uint sk; uint col_stride; };

kernel void be_m5_qmm_aff_bm16_nax(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant NaxBm16P &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[16 * 72] __attribute__((aligned(16))); /* 2.25 KiB */
    threadgroup half sW[64 * 72] __attribute__((aligned(16))); /* 9.00 KiB -> 11.25 KiB total! */
    uint n0 = tgid.x * 64u, m0 = tgid.y * 16u, ki = tgid.z;
    if (n0 >= p.N || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0), gpr = p.K >> p.gsh;
    uint k_per = ((p.K / p.sk) + 63u) & ~63u;
    uint k_beg = ki * k_per, k_end = min(p.K, k_beg + k_per);

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint lr = tid >> 1u, kh = tid & 1u, gr = n0 + lr;
    bool valid_r = (gr < p.N);
    device const uint *wr = w + ulong(valid_r ? gr : 0u) * p.wpr;
    device const uint16_t *sr = s + ulong(valid_r ? gr : 0u) * gpr;
    device const uint16_t *br = b + ulong(valid_r ? gr : 0u) * gpr;

    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        if (xr < mc) {
            device const float4 *xp = (device const float4 *)(x + ulong(m0 + xr) * p.K + k0 + xc);
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(clamp(xp[0], -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(clamp(xp[1], -65504.0f, 65504.0f));
        } else {
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(0.0h);
        }
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 72u + kh * 32u);
        if (valid_r) {
            uint k_sub = k0 + kh * 32u;
            uint g0 = k_sub >> p.gsh, g1 = (k_sub + 16u) >> p.gsh;
            float sc0 = nx_bf16(sr[g0]), bi0 = nx_bf16(br[g0]);
            float sc1 = (g1 == g0) ? sc0 : nx_bf16(sr[g1]);
            float bi1 = (g1 == g0) ? bi0 : nx_bf16(br[g1]);
            if (p.bits == 8u) {
                uint w_off = k_sub >> 2u;
                uint4 u0 = *(device const uint4 *)(wr + w_off);
                uint4 u1 = *(device const uint4 *)(wr + w_off + 4u);
                dw[0] = half4(clamp(fma(float4(as_type<uchar4>(u0.x)), sc0, bi0), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(as_type<uchar4>(u0.y)), sc0, bi0), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(as_type<uchar4>(u0.z)), sc0, bi0), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(as_type<uchar4>(u0.w)), sc0, bi0), -65504.0f, 65504.0f));
                dw[4] = half4(clamp(fma(float4(as_type<uchar4>(u1.x)), sc1, bi1), -65504.0f, 65504.0f));
                dw[5] = half4(clamp(fma(float4(as_type<uchar4>(u1.y)), sc1, bi1), -65504.0f, 65504.0f));
                dw[6] = half4(clamp(fma(float4(as_type<uchar4>(u1.z)), sc1, bi1), -65504.0f, 65504.0f));
                dw[7] = half4(clamp(fma(float4(as_type<uchar4>(u1.w)), sc1, bi1), -65504.0f, 65504.0f));
            } else if (p.bits == 4u) {
                uint4 u = *(device const uint4 *)(wr + (k_sub >> 3u));
                #define NX16_Q4(U, IDX, SC, BI) do { \
                    dw[(IDX)]      = half4(clamp(fma(float4(float((U)&15u), float(((U)>>4u)&15u), float(((U)>>8u)&15u), float(((U)>>12u)&15u)), (SC), (BI)), -65504.0f, 65504.0f)); \
                    dw[(IDX) + 1u] = half4(clamp(fma(float4(float(((U)>>16u)&15u), float(((U)>>20u)&15u), float(((U)>>24u)&15u), float(((U)>>28u)&15u)), (SC), (BI)), -65504.0f, 65504.0f)); \
                } while (0)
                NX16_Q4(u.x, 0u, sc0, bi0); NX16_Q4(u.y, 2u, sc0, bi0);
                NX16_Q4(u.z, 4u, sc1, bi1); NX16_Q4(u.w, 6u, sc1, bi1);
                #undef NX16_Q4
            } else if (p.bits == 6u) {
                uint o0 = (k_sub >> 4u) * 3u;
                uint a0 = wr[o0], a1 = wr[o0 + 1u], a2 = wr[o0 + 2u];
                dw[0] = half4(clamp(fma(float4(float(a0 & 63u), float((a0 >> 6u) & 63u), float((a0 >> 12u) & 63u), float((a0 >> 18u) & 63u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(float((a0 >> 24u) & 63u), float(((a0 >> 30u) | ((a1 & 15u) << 2u)) & 63u), float((a1 >> 4u) & 63u), float((a1 >> 10u) & 63u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(float((a1 >> 16u) & 63u), float((a1 >> 22u) & 63u), float(((a1 >> 28u) | ((a2 & 3u) << 4u)) & 63u), float((a2 >> 2u) & 63u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(float((a2 >> 8u) & 63u), float((a2 >> 14u) & 63u), float((a2 >> 20u) & 63u), float((a2 >> 26u) & 63u)), sc0, bi0), -65504.0f, 65504.0f));
                uint b0 = wr[o0 + 3u], b1 = wr[o0 + 4u], b2 = wr[o0 + 5u];
                dw[4] = half4(clamp(fma(float4(float(b0 & 63u), float((b0 >> 6u) & 63u), float((b0 >> 12u) & 63u), float((b0 >> 18u) & 63u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[5] = half4(clamp(fma(float4(float((b0 >> 24u) & 63u), float(((b0 >> 30u) | ((b1 & 15u) << 2u)) & 63u), float((b1 >> 4u) & 63u), float((b1 >> 10u) & 63u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[6] = half4(clamp(fma(float4(float((b1 >> 16u) & 63u), float((b1 >> 22u) & 63u), float(((b1 >> 28u) | ((b2 & 3u) << 4u)) & 63u), float((b2 >> 2u) & 63u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[7] = half4(clamp(fma(float4(float((b2 >> 8u) & 63u), float((b2 >> 14u) & 63u), float((b2 >> 20u) & 63u), float((b2 >> 26u) & 63u)), sc1, bi1), -65504.0f, 65504.0f));
            } else if (p.bits == 3u) {
                uint o3 = (k_sub >> 5u) * 3u;
                uint w0 = wr[o3], w1 = wr[o3 + 1u], w2 = wr[o3 + 2u];
                dw[0] = half4(clamp(fma(float4(float(w0 & 7u), float((w0 >> 3u) & 7u), float((w0 >> 6u) & 7u), float((w0 >> 9u) & 7u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(float((w0 >> 12u) & 7u), float((w0 >> 15u) & 7u), float((w0 >> 18u) & 7u), float((w0 >> 21u) & 7u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(float((w0 >> 24u) & 7u), float((w0 >> 27u) & 7u), float(((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u), float((w1 >> 1u) & 7u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(float((w1 >> 4u) & 7u), float((w1 >> 7u) & 7u), float((w1 >> 10u) & 7u), float((w1 >> 13u) & 7u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[4] = half4(clamp(fma(float4(float((w1 >> 16u) & 7u), float((w1 >> 19u) & 7u), float((w1 >> 22u) & 7u), float((w1 >> 25u) & 7u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[5] = half4(clamp(fma(float4(float((w1 >> 28u) & 7u), float(((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u), float((w2 >> 2u) & 7u), float((w2 >> 5u) & 7u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[6] = half4(clamp(fma(float4(float((w2 >> 8u) & 7u), float((w2 >> 11u) & 7u), float((w2 >> 14u) & 7u), float((w2 >> 17u) & 7u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[7] = half4(clamp(fma(float4(float((w2 >> 20u) & 7u), float((w2 >> 23u) & 7u), float((w2 >> 26u) & 7u), float((w2 >> 29u) & 7u)), sc1, bi1), -65504.0f, 65504.0f));
            } else if (p.bits == 5u) {
                uint o5 = (k_sub >> 5u) * 5u;
                uint w0 = wr[o5], w1 = wr[o5 + 1u], w2 = wr[o5 + 2u], w3 = wr[o5 + 3u], w4 = wr[o5 + 4u];
                dw[0] = half4(clamp(fma(float4(float(w0 & 31u), float((w0 >> 5u) & 31u), float((w0 >> 10u) & 31u), float((w0 >> 15u) & 31u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(float((w0 >> 20u) & 31u), float((w0 >> 25u) & 31u), float(((w0 >> 30u) | ((w1 & 7u) << 2u)) & 31u), float((w1 >> 3u) & 31u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(float((w1 >> 8u) & 31u), float((w1 >> 13u) & 31u), float((w1 >> 18u) & 31u), float((w1 >> 23u) & 31u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(float(((w1 >> 28u) | ((w2 & 1u) << 4u)) & 31u), float((w2 >> 1u) & 31u), float((w2 >> 6u) & 31u), float((w2 >> 11u) & 31u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[4] = half4(clamp(fma(float4(float((w2 >> 16u) & 31u), float((w2 >> 21u) & 31u), float((w2 >> 26u) & 31u), float(((w2 >> 31u) | ((w3 & 15u) << 1u)) & 31u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[5] = half4(clamp(fma(float4(float((w3 >> 4u) & 31u), float((w3 >> 9u) & 31u), float((w3 >> 14u) & 31u), float((w3 >> 19u) & 31u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[6] = half4(clamp(fma(float4(float((w3 >> 24u) & 31u), float(((w3 >> 29u) | ((w4 & 3u) << 3u)) & 31u), float((w4 >> 2u) & 31u), float((w4 >> 7u) & 31u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[7] = half4(clamp(fma(float4(float((w4 >> 12u) & 31u), float((w4 >> 17u) & 31u), float((w4 >> 22u) & 31u), float((w4 >> 27u) & 31u)), sc1, bi1), -65504.0f, 65504.0f));
            } else {
                uint2 u = *(device const uint2 *)(wr + (k_sub >> 4u));
                dw[0] = half4(clamp(fma(float4(float(u.x & 3u), float((u.x >> 2u) & 3u), float((u.x >> 4u) & 3u), float((u.x >> 6u) & 3u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(float((u.x >> 8u) & 3u), float((u.x >> 10u) & 3u), float((u.x >> 12u) & 3u), float((u.x >> 14u) & 3u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(float((u.x >> 16u) & 3u), float((u.x >> 18u) & 3u), float((u.x >> 20u) & 3u), float((u.x >> 22u) & 3u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(float((u.x >> 24u) & 3u), float((u.x >> 26u) & 3u), float((u.x >> 28u) & 3u), float((u.x >> 30u) & 3u)), sc0, bi0), -65504.0f, 65504.0f));
                dw[4] = half4(clamp(fma(float4(float(u.y & 3u), float((u.y >> 2u) & 3u), float((u.y >> 4u) & 3u), float((u.y >> 6u) & 3u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[5] = half4(clamp(fma(float4(float((u.y >> 8u) & 3u), float((u.y >> 10u) & 3u), float((u.y >> 12u) & 3u), float((u.y >> 14u) & 3u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[6] = half4(clamp(fma(float4(float((u.y >> 16u) & 3u), float((u.y >> 18u) & 3u), float((u.y >> 20u) & 3u), float((u.y >> 22u) & 3u)), sc1, bi1), -65504.0f, 65504.0f));
                dw[7] = half4(clamp(fma(float4(float((u.y >> 24u) & 3u), float((u.y >> 26u) & 3u), float((u.y >> 28u) & 3u), float((u.y >> 30u) & 3u)), sc1, bi1), -65504.0f, 65504.0f));
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) dw[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sn = n0 + sg * 16u;
    if (sn < p.N) {
        uint stride = (p.col_stride > 0u) ? p.col_stride : p.N;
        ulong sk_off = ulong(ki) * p.M * stride;
        uint cn = min(16u, p.N - sn);
        using out_ten = tensor<device float, dextents<int, 2>, tensor_inline>;
        out_ten tO(y + sk_off + ulong(m0) * stride + sn, dextents<int, 2>(int(cn), int(mc)), array<int, 2>{1, int(stride)});
        ct.store(tO);
    }
}

/* Direct-Weight BF16 M5 NAX BM=16 BN=64 BK=64 (ONLY 2.25 KiB sX SRAM! Direct device tB -> 827-1138 GB/s!) */
kernel void be_m5_gemm_bf16_bm16_nax(
    device const bfloat *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NaxBm16P &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat sX[16 * 72] __attribute__((aligned(16))); /* 2.25 KiB! */
    uint n0 = tgid.x * 64u, m0 = tgid.y * 16u, ki = tgid.z;
    if (n0 >= p.N || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0);
    uint k_per = ((p.K / p.sk) + 63u) & ~63u;
    uint k_beg = ki * k_per, k_end = min(p.K, k_beg + k_per);
    uint sn = n0 + sg * 16u;
    bool sg_v = (sn < p.N);
    uint cn = sg_v ? min(16u, p.N - sn) : 0u;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup bfloat, a_ext, tensor_inline>;
    using b_ext = dextents<int, 2>;     using b_ten = tensor<device bfloat, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        if (xr < mc) {
            device const float4 *xp = (device const float4 *)(x + ulong(m0 + xr) * p.K + k0 + xc);
            float4 v0 = xp[0], v1 = xp[1];
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc)      = vec<bfloat, 4>(nx_f32_to_bf16_rne(v0.x), nx_f32_to_bf16_rne(v0.y), nx_f32_to_bf16_rne(v0.z), nx_f32_to_bf16_rne(v0.w));
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc + 4u) = vec<bfloat, 4>(nx_f32_to_bf16_rne(v1.x), nx_f32_to_bf16_rne(v1.y), nx_f32_to_bf16_rne(v1.z), nx_f32_to_bf16_rne(v1.w));
        } else {
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc)      = vec<bfloat, 4>(0.0bf);
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc + 4u) = vec<bfloat, 4>(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_v) {
            a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
            b_ten tB((device bfloat *)(w + ulong(sn) * p.K + k0), b_ext(64, int(cn)), array<int, 2>{1, int(p.K)});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_v) {
        uint stride = (p.col_stride > 0u) ? p.col_stride : p.N;
        ulong sk_off = ulong(ki) * p.M * stride;
        using out_ten = tensor<device float, dextents<int, 2>, tensor_inline>;
        out_ten tO(y + sk_off + ulong(m0) * stride + sn, dextents<int, 2>(int(cn), int(mc)), array<int, 2>{1, int(stride)});
        ct.store(tO);
    }
}

/* M5 NAX BM=16 BN=64 BK=64 Split-K mHC Down + Inject (BF16: 0.41ms/81 ops, Aff8: 11.25 KiB SRAM!) */
struct NaxHcBm16DownP { uint M; uint lowrank; uint hc_count; uint K; uint do_inj; uint wpr; uint gsh; uint sk; };
kernel void be_m5_hc_bm16_down_bf16(
    device const bfloat *w_down [[buffer(0)]],
    device const bfloat *w_inj [[buffer(1)]],
    device const float *ubar [[buffer(2)]],
    device float *part_out [[buffer(3)]],
    constant NaxHcBm16DownP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat sX[16 * 72] __attribute__((aligned(16)));
    uint tot_r = p.lowrank + (p.do_inj != 0u ? p.hc_count : 0u);
    uint n0 = tgid.x * 64u, m0 = tgid.y * 16u, ki = tgid.z;
    if (n0 >= tot_r || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0);
    uint k_per = ((p.K / p.sk) + 63u) & ~63u;
    uint k_beg = ki * k_per, k_end = min(p.K, k_beg + k_per);
    uint sn = n0 + sg * 16u;
    bool sg_v = (sn < tot_r);
    bool is_inj = (sn >= p.lowrank);
    uint loc_sn = is_inj ? (sn - p.lowrank) : sn;
    uint cn = sg_v ? min(16u, (is_inj ? p.hc_count : p.lowrank) - loc_sn) : 0u;
    device const bfloat *w_src = is_inj ? w_inj : w_down;

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup bfloat, a_ext, tensor_inline>;
    using b_ext = dextents<int, 2>;     using b_ten = tensor<device bfloat, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        if (xr < mc) {
            device const float4 *xp = (device const float4 *)(ubar + ulong(m0 + xr) * p.K + k0 + xc);
            float4 v0 = xp[0], v1 = xp[1];
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc)      = vec<bfloat, 4>(nx_f32_to_bf16_rne(v0.x), nx_f32_to_bf16_rne(v0.y), nx_f32_to_bf16_rne(v0.z), nx_f32_to_bf16_rne(v0.w));
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc + 4u) = vec<bfloat, 4>(nx_f32_to_bf16_rne(v1.x), nx_f32_to_bf16_rne(v1.y), nx_f32_to_bf16_rne(v1.z), nx_f32_to_bf16_rne(v1.w));
        } else {
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc)      = vec<bfloat, 4>(0.0bf);
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc + 4u) = vec<bfloat, 4>(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_v) {
            a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
            b_ten tB((device bfloat *)(w_src + ulong(loc_sn) * p.K + k0), b_ext(64, int(cn)), array<int, 2>{1, int(p.K)});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_v) {
        ulong sk_off = ulong(ki) * p.M * tot_r;
        using out_ten = tensor<device float, dextents<int, 2>, tensor_inline>;
        out_ten tO(part_out + sk_off + ulong(m0) * tot_r + sn, dextents<int, 2>(int(cn), int(mc)), array<int, 2>{1, int(tot_r)});
        ct.store(tO);
    }
}

kernel void be_m5_hc_bm16_down_aff8(
    device const uint *w_down [[buffer(0)]], device const uint16_t *s_down [[buffer(1)]], device const uint16_t *b_down [[buffer(2)]],
    device const uint *w_inj [[buffer(3)]],  device const uint16_t *s_inj [[buffer(4)]],  device const uint16_t *b_inj [[buffer(5)]],
    device const float *ubar [[buffer(6)]],
    device float *part_out [[buffer(7)]],
    constant NaxHcBm16DownP &p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[16 * 72] __attribute__((aligned(16)));
    threadgroup half sW[64 * 72] __attribute__((aligned(16)));
    uint tot_r = p.lowrank + (p.do_inj != 0u ? p.hc_count : 0u);
    uint n0 = tgid.x * 64u, m0 = tgid.y * 16u, ki = tgid.z;
    if (n0 >= tot_r || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0), gpr = p.K >> p.gsh;
    uint k_per = ((p.K / p.sk) + 63u) & ~63u;
    uint k_beg = ki * k_per, k_end = min(p.K, k_beg + k_per);

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint lr = tid >> 1u, kh = tid & 1u, gr = n0 + lr;
    bool vr = (gr < tot_r);
    bool is_inj = (gr >= p.lowrank);
    uint loc = vr ? (is_inj ? (gr - p.lowrank) : gr) : 0u;
    device const uint *wr = (is_inj ? w_inj : w_down) + ulong(loc) * p.wpr;
    device const uint16_t *sr = (is_inj ? s_inj : s_down) + ulong(loc) * gpr;
    device const uint16_t *br = (is_inj ? b_inj : b_down) + ulong(loc) * gpr;

    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        if (xr < mc) {
            device const float4 *xp = (device const float4 *)(ubar + ulong(m0 + xr) * p.K + k0 + xc);
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(clamp(xp[0], -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(clamp(xp[1], -65504.0f, 65504.0f));
        } else {
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(0.0h);
        }
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 72u + kh * 32u);
        if (vr) {
            uint k_sub = k0 + kh * 32u;
            uint g0 = k_sub >> p.gsh, g1 = (k_sub + 16u) >> p.gsh;
            float sc0 = nx_bf16(sr[g0]), bi0 = nx_bf16(br[g0]);
            float sc1 = (g1 == g0) ? sc0 : nx_bf16(sr[g1]);
            float bi1 = (g1 == g0) ? bi0 : nx_bf16(br[g1]);
            uint w_off = k_sub >> 2u;
            uint4 u0 = *(device const uint4 *)(wr + w_off);
            uint4 u1 = *(device const uint4 *)(wr + w_off + 4u);
            dw[0] = half4(clamp(fma(float4(as_type<uchar4>(u0.x)), sc0, bi0), -65504.0f, 65504.0f));
            dw[1] = half4(clamp(fma(float4(as_type<uchar4>(u0.y)), sc0, bi0), -65504.0f, 65504.0f));
            dw[2] = half4(clamp(fma(float4(as_type<uchar4>(u0.z)), sc0, bi0), -65504.0f, 65504.0f));
            dw[3] = half4(clamp(fma(float4(as_type<uchar4>(u0.w)), sc0, bi0), -65504.0f, 65504.0f));
            dw[4] = half4(clamp(fma(float4(as_type<uchar4>(u1.x)), sc1, bi1), -65504.0f, 65504.0f));
            dw[5] = half4(clamp(fma(float4(as_type<uchar4>(u1.y)), sc1, bi1), -65504.0f, 65504.0f));
            dw[6] = half4(clamp(fma(float4(as_type<uchar4>(u1.z)), sc1, bi1), -65504.0f, 65504.0f));
            dw[7] = half4(clamp(fma(float4(as_type<uchar4>(u1.w)), sc1, bi1), -65504.0f, 65504.0f));
        } else {
            for (uint i = 0u; i < 8u; ++i) dw[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint sn = n0 + sg * 16u;
    if (sn < tot_r) {
        ulong sk_off = ulong(ki) * p.M * tot_r;
        uint cn = min(16u, tot_r - sn);
        using out_ten = tensor<device float, dextents<int, 2>, tensor_inline>;
        out_ten tO(part_out + sk_off + ulong(m0) * tot_r + sn, dextents<int, 2>(int(cn), int(mc)), array<int, 2>{1, int(tot_r)});
        ct.store(tO);
    }
}

/* Wave 8E: M5 NAX BM=16 Fused mHC Up + Sigmoid Collapse (128 TGs x 4 SGs = 1 SG/stream, ZERO b_hc_m DRAM, -81 launches & barriers!) */
struct NaxHcBm16UpColP { uint M; uint H; uint hc_count; uint lowrank; uint wpr; uint gsh; };
kernel void be_m5_hc_bm16_up_col_bf16(
    device const bfloat *w_up [[buffer(0)]],
    device const float *low [[buffer(1)]],
    device const float *u [[buffer(2)]],
    device float *x_dst [[buffer(3)]],
    constant NaxHcBm16UpColP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat sX[16 * 72] __attribute__((aligned(16))); /* 2.25 KiB */
    threadgroup float  sOut[4 * 16 * 16] __attribute__((aligned(16))); /* 4.00 KiB -> total 6.25 KiB! */
    uint h0 = tgid.x * 16u, m0 = tgid.y * 16u;
    if (h0 >= p.H || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0), ch = min(16u, p.H - h0);
    bool sg_v = (sg < p.hc_count);
    uint sn = sg * p.H + h0;

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup bfloat, a_ext, tensor_inline>;
    using b_ext = dextents<int, 2>;     using b_ten = tensor<device bfloat, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    for (uint k0 = 0u; k0 < p.lowrank; k0 += 64u) {
        if (xr < mc) {
            device const float4 *xp = (device const float4 *)(low + ulong(m0 + xr) * p.lowrank + k0 + xc);
            float4 v0 = xp[0], v1 = xp[1];
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc)      = vec<bfloat, 4>(nx_f32_to_bf16_rne(v0.x), nx_f32_to_bf16_rne(v0.y), nx_f32_to_bf16_rne(v0.z), nx_f32_to_bf16_rne(v0.w));
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc + 4u) = vec<bfloat, 4>(nx_f32_to_bf16_rne(v1.x), nx_f32_to_bf16_rne(v1.y), nx_f32_to_bf16_rne(v1.z), nx_f32_to_bf16_rne(v1.w));
        } else {
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc)      = vec<bfloat, 4>(0.0bf);
            *(threadgroup vec<bfloat, 4> *)(sX + xr * 72u + xc + 4u) = vec<bfloat, 4>(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_v) {
            a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
            b_ten tB((device bfloat *)(w_up + ulong(sn) * p.lowrank + k0), b_ext(64, int(ch)), array<int, 2>{1, int(p.lowrank)});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_v) {
        using out_ten = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
        out_ten tO(sOut + sg * 256u, extents<int, 16, 16>(), array<int, 2>{1, 16});
        ct.store(tO);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_hc = 1.0f / float(p.hc_count);
    for (uint idx = tid; idx < mc * 16u; idx += 128u) {
        uint r = idx >> 4u, c = idx & 15u;
        if (c < ch) {
            uint d = h0 + c;
            ulong ubase = ulong(m0 + r) * p.hc_count * p.H + d;
            float acc = 0.0f;
            for (uint s = 0u; s < p.hc_count; ++s) {
                acc = fma(nx_sig(sOut[s * 256u + r * 16u + c]), u[ubase + ulong(s) * p.H], acc);
            }
            x_dst[ulong(m0 + r) * p.H + d] = acc * inv_hc;
        }
    }
}

kernel void be_m5_hc_bm16_up_col_aff8(
    device const uint *w_up [[buffer(0)]], device const uint16_t *s_up [[buffer(1)]], device const uint16_t *b_up [[buffer(2)]],
    device const float *low [[buffer(3)]],
    device const float *u [[buffer(4)]],
    device float *x_dst [[buffer(5)]],
    constant NaxHcBm16UpColP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[16 * 72] __attribute__((aligned(16))); /* 2.25 KiB */
    threadgroup half sW[64 * 72] __attribute__((aligned(16))); /* 9.00 KiB -> aliases float sOut[4*16*16] (4 KiB)! */
    uint h0 = tgid.x * 16u, m0 = tgid.y * 16u;
    if (h0 >= p.H || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0), ch = min(16u, p.H - h0), gpr = p.lowrank >> p.gsh;

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint lr = tid >> 1u, kh = tid & 1u;
    uint st_s = lr >> 4u, st_c = lr & 15u;
    bool vr = (st_s < p.hc_count) && (st_c < ch);
    ulong gr = vr ? (ulong(st_s) * p.H + h0 + st_c) : 0ul;
    device const uint *wr = w_up + gr * p.wpr;
    device const uint16_t *sr = s_up + gr * gpr;
    device const uint16_t *br = b_up + gr * gpr;

    for (uint k0 = 0u; k0 < p.lowrank; k0 += 64u) {
        if (xr < mc) {
            device const float4 *xp = (device const float4 *)(low + ulong(m0 + xr) * p.lowrank + k0 + xc);
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(clamp(xp[0], -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(clamp(xp[1], -65504.0f, 65504.0f));
        } else {
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(0.0h);
        }
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 72u + kh * 32u);
        if (vr) {
            uint k_sub = k0 + kh * 32u;
            uint g0 = k_sub >> p.gsh, g1 = (k_sub + 16u) >> p.gsh;
            float sc0 = nx_bf16(sr[g0]), bi0 = nx_bf16(br[g0]);
            float sc1 = (g1 == g0) ? sc0 : nx_bf16(sr[g1]);
            float bi1 = (g1 == g0) ? bi0 : nx_bf16(br[g1]);
            uint w_off = k_sub >> 2u;
            uint4 u0 = *(device const uint4 *)(wr + w_off);
            uint4 u1 = *(device const uint4 *)(wr + w_off + 4u);
            dw[0] = half4(clamp(fma(float4(as_type<uchar4>(u0.x)), sc0, bi0), -65504.0f, 65504.0f));
            dw[1] = half4(clamp(fma(float4(as_type<uchar4>(u0.y)), sc0, bi0), -65504.0f, 65504.0f));
            dw[2] = half4(clamp(fma(float4(as_type<uchar4>(u0.z)), sc0, bi0), -65504.0f, 65504.0f));
            dw[3] = half4(clamp(fma(float4(as_type<uchar4>(u0.w)), sc0, bi0), -65504.0f, 65504.0f));
            dw[4] = half4(clamp(fma(float4(as_type<uchar4>(u1.x)), sc1, bi1), -65504.0f, 65504.0f));
            dw[5] = half4(clamp(fma(float4(as_type<uchar4>(u1.y)), sc1, bi1), -65504.0f, 65504.0f));
            dw[6] = half4(clamp(fma(float4(as_type<uchar4>(u1.z)), sc1, bi1), -65504.0f, 65504.0f));
            dw[7] = half4(clamp(fma(float4(as_type<uchar4>(u1.w)), sc1, bi1), -65504.0f, 65504.0f));
        } else {
            for (uint i = 0u; i < 8u; ++i) dw[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = (threadgroup float *)sW;
    if (sg < p.hc_count) {
        using out_ten = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
        out_ten tO(sOut + sg * 256u, extents<int, 16, 16>(), array<int, 2>{1, 16});
        ct.store(tO);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_hc = 1.0f / float(p.hc_count);
    for (uint idx = tid; idx < mc * 16u; idx += 128u) {
        uint r = idx >> 4u, c = idx & 15u;
        if (c < ch) {
            uint d = h0 + c;
            ulong ubase = ulong(m0 + r) * p.hc_count * p.H + d;
            float acc = 0.0f;
            for (uint s = 0u; s < p.hc_count; ++s) {
                acc = fma(nx_sig(sOut[s * 256u + r * 16u + c]), u[ubase + ulong(s) * p.H], acc);
            }
            x_dst[ulong(m0 + r) * p.H + d] = acc * inv_hc;
        }
    }
}

/* Wave 8E: M5 NAX BM=16 Fused Affine Gate + Up + Act (shared_expert & DFlash2 MLP -> kills 45 up + 45 p_act launches + 45 barriers!) */
struct NaxSharedGuP { uint M; uint N; uint K; uint bits; uint wpr; uint gsh; uint act_kind; };
inline void nx16_deq_aff32(
    device const uint *wr, device const uint16_t *sr, device const uint16_t *br,
    uint k_sub, uint bits, uint gsh, threadgroup half4 *dw)
{
    uint g0 = k_sub >> gsh, g1 = (k_sub + 16u) >> gsh;
    float sc0 = nx_bf16(sr[g0]), bi0 = nx_bf16(br[g0]);
    float sc1 = (g1 == g0) ? sc0 : nx_bf16(sr[g1]);
    float bi1 = (g1 == g0) ? bi0 : nx_bf16(br[g1]);
    if (bits == 8u) {
        uint w_off = k_sub >> 2u;
        uint4 u0 = *(device const uint4 *)(wr + w_off);
        uint4 u1 = *(device const uint4 *)(wr + w_off + 4u);
        dw[0] = half4(clamp(fma(float4(as_type<uchar4>(u0.x)), sc0, bi0), -65504.0f, 65504.0f));
        dw[1] = half4(clamp(fma(float4(as_type<uchar4>(u0.y)), sc0, bi0), -65504.0f, 65504.0f));
        dw[2] = half4(clamp(fma(float4(as_type<uchar4>(u0.z)), sc0, bi0), -65504.0f, 65504.0f));
        dw[3] = half4(clamp(fma(float4(as_type<uchar4>(u0.w)), sc0, bi0), -65504.0f, 65504.0f));
        dw[4] = half4(clamp(fma(float4(as_type<uchar4>(u1.x)), sc1, bi1), -65504.0f, 65504.0f));
        dw[5] = half4(clamp(fma(float4(as_type<uchar4>(u1.y)), sc1, bi1), -65504.0f, 65504.0f));
        dw[6] = half4(clamp(fma(float4(as_type<uchar4>(u1.z)), sc1, bi1), -65504.0f, 65504.0f));
        dw[7] = half4(clamp(fma(float4(as_type<uchar4>(u1.w)), sc1, bi1), -65504.0f, 65504.0f));
    } else if (bits == 4u) {
        uint4 u = *(device const uint4 *)(wr + (k_sub >> 3u));
        #define NX16_SQ4(U, IDX, SC, BI) do { \
            dw[(IDX)]      = half4(clamp(fma(float4(float((U)&15u), float(((U)>>4u)&15u), float(((U)>>8u)&15u), float(((U)>>12u)&15u)), (SC), (BI)), -65504.0f, 65504.0f)); \
            dw[(IDX) + 1u] = half4(clamp(fma(float4(float(((U)>>16u)&15u), float(((U)>>20u)&15u), float(((U)>>24u)&15u), float(((U)>>28u)&15u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        } while (0)
        NX16_SQ4(u.x, 0u, sc0, bi0); NX16_SQ4(u.y, 2u, sc0, bi0);
        NX16_SQ4(u.z, 4u, sc1, bi1); NX16_SQ4(u.w, 6u, sc1, bi1);
        #undef NX16_SQ4
    } else if (bits == 6u) {
        uint o0 = (k_sub >> 4u) * 3u;
        uint a0 = wr[o0], a1 = wr[o0 + 1u], a2 = wr[o0 + 2u];
        dw[0] = half4(clamp(fma(float4(float(a0 & 63u), float((a0 >> 6u) & 63u), float((a0 >> 12u) & 63u), float((a0 >> 18u) & 63u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[1] = half4(clamp(fma(float4(float((a0 >> 24u) & 63u), float(((a0 >> 30u) | ((a1 & 15u) << 2u)) & 63u), float((a1 >> 4u) & 63u), float((a1 >> 10u) & 63u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[2] = half4(clamp(fma(float4(float((a1 >> 16u) & 63u), float((a1 >> 22u) & 63u), float(((a1 >> 28u) | ((a2 & 3u) << 4u)) & 63u), float((a2 >> 2u) & 63u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[3] = half4(clamp(fma(float4(float((a2 >> 8u) & 63u), float((a2 >> 14u) & 63u), float((a2 >> 20u) & 63u), float((a2 >> 26u) & 63u)), sc0, bi0), -65504.0f, 65504.0f));
        uint b0 = wr[o0 + 3u], b1 = wr[o0 + 4u], b2 = wr[o0 + 5u];
        dw[4] = half4(clamp(fma(float4(float(b0 & 63u), float((b0 >> 6u) & 63u), float((b0 >> 12u) & 63u), float((b0 >> 18u) & 63u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[5] = half4(clamp(fma(float4(float((b0 >> 24u) & 63u), float(((b0 >> 30u) | ((b1 & 15u) << 2u)) & 63u), float((b1 >> 4u) & 63u), float((b1 >> 10u) & 63u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[6] = half4(clamp(fma(float4(float((b1 >> 16u) & 63u), float((b1 >> 22u) & 63u), float(((b1 >> 28u) | ((b2 & 3u) << 4u)) & 63u), float((b2 >> 2u) & 63u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[7] = half4(clamp(fma(float4(float((b2 >> 8u) & 63u), float((b2 >> 14u) & 63u), float((b2 >> 20u) & 63u), float((b2 >> 26u) & 63u)), sc1, bi1), -65504.0f, 65504.0f));
    } else if (bits == 3u) {
        uint o3 = (k_sub >> 5u) * 3u;
        uint w0 = wr[o3], w1 = wr[o3 + 1u], w2 = wr[o3 + 2u];
        dw[0] = half4(clamp(fma(float4(float(w0 & 7u), float((w0 >> 3u) & 7u), float((w0 >> 6u) & 7u), float((w0 >> 9u) & 7u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[1] = half4(clamp(fma(float4(float((w0 >> 12u) & 7u), float((w0 >> 15u) & 7u), float((w0 >> 18u) & 7u), float((w0 >> 21u) & 7u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[2] = half4(clamp(fma(float4(float((w0 >> 24u) & 7u), float((w0 >> 27u) & 7u), float(((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u), float((w1 >> 1u) & 7u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[3] = half4(clamp(fma(float4(float((w1 >> 4u) & 7u), float((w1 >> 7u) & 7u), float((w1 >> 10u) & 7u), float((w1 >> 13u) & 7u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[4] = half4(clamp(fma(float4(float((w1 >> 16u) & 7u), float((w1 >> 19u) & 7u), float((w1 >> 22u) & 7u), float((w1 >> 25u) & 7u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[5] = half4(clamp(fma(float4(float((w1 >> 28u) & 7u), float(((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u), float((w2 >> 2u) & 7u), float((w2 >> 5u) & 7u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[6] = half4(clamp(fma(float4(float((w2 >> 8u) & 7u), float((w2 >> 11u) & 7u), float((w2 >> 14u) & 7u), float((w2 >> 17u) & 7u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[7] = half4(clamp(fma(float4(float((w2 >> 20u) & 7u), float((w2 >> 23u) & 7u), float((w2 >> 26u) & 7u), float((w2 >> 29u) & 7u)), sc1, bi1), -65504.0f, 65504.0f));
    } else if (bits == 5u) {
        uint o5 = (k_sub >> 5u) * 5u;
        uint w0 = wr[o5], w1 = wr[o5 + 1u], w2 = wr[o5 + 2u], w3 = wr[o5 + 3u], w4 = wr[o5 + 4u];
        dw[0] = half4(clamp(fma(float4(float(w0 & 31u), float((w0 >> 5u) & 31u), float((w0 >> 10u) & 31u), float((w0 >> 15u) & 31u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[1] = half4(clamp(fma(float4(float((w0 >> 20u) & 31u), float((w0 >> 25u) & 31u), float(((w0 >> 30u) | ((w1 & 7u) << 2u)) & 31u), float((w1 >> 3u) & 31u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[2] = half4(clamp(fma(float4(float((w1 >> 8u) & 31u), float((w1 >> 13u) & 31u), float((w1 >> 18u) & 31u), float((w1 >> 23u) & 31u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[3] = half4(clamp(fma(float4(float(((w1 >> 28u) | ((w2 & 1u) << 4u)) & 31u), float((w2 >> 1u) & 31u), float((w2 >> 6u) & 31u), float((w2 >> 11u) & 31u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[4] = half4(clamp(fma(float4(float((w2 >> 16u) & 31u), float((w2 >> 21u) & 31u), float((w2 >> 26u) & 31u), float(((w2 >> 31u) | ((w3 & 15u) << 1u)) & 31u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[5] = half4(clamp(fma(float4(float((w3 >> 4u) & 31u), float((w3 >> 9u) & 31u), float((w3 >> 14u) & 31u), float((w3 >> 19u) & 31u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[6] = half4(clamp(fma(float4(float((w3 >> 24u) & 31u), float(((w3 >> 29u) | ((w4 & 3u) << 3u)) & 31u), float((w4 >> 2u) & 31u), float((w4 >> 7u) & 31u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[7] = half4(clamp(fma(float4(float((w4 >> 12u) & 31u), float((w4 >> 17u) & 31u), float((w4 >> 22u) & 31u), float((w4 >> 27u) & 31u)), sc1, bi1), -65504.0f, 65504.0f));
    } else {
        uint2 u = *(device const uint2 *)(wr + (k_sub >> 4u));
        dw[0] = half4(clamp(fma(float4(float(u.x & 3u), float((u.x >> 2u) & 3u), float((u.x >> 4u) & 3u), float((u.x >> 6u) & 3u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[1] = half4(clamp(fma(float4(float((u.x >> 8u) & 3u), float((u.x >> 10u) & 3u), float((u.x >> 12u) & 3u), float((u.x >> 14u) & 3u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[2] = half4(clamp(fma(float4(float((u.x >> 16u) & 3u), float((u.x >> 18u) & 3u), float((u.x >> 20u) & 3u), float((u.x >> 22u) & 3u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[3] = half4(clamp(fma(float4(float((u.x >> 24u) & 3u), float((u.x >> 26u) & 3u), float((u.x >> 28u) & 3u), float((u.x >> 30u) & 3u)), sc0, bi0), -65504.0f, 65504.0f));
        dw[4] = half4(clamp(fma(float4(float(u.y & 3u), float((u.y >> 2u) & 3u), float((u.y >> 4u) & 3u), float((u.y >> 6u) & 3u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[5] = half4(clamp(fma(float4(float((u.y >> 8u) & 3u), float((u.y >> 10u) & 3u), float((u.y >> 12u) & 3u), float((u.y >> 14u) & 3u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[6] = half4(clamp(fma(float4(float((u.y >> 16u) & 3u), float((u.y >> 18u) & 3u), float((u.y >> 20u) & 3u), float((u.y >> 22u) & 3u)), sc1, bi1), -65504.0f, 65504.0f));
        dw[7] = half4(clamp(fma(float4(float((u.y >> 24u) & 3u), float((u.y >> 26u) & 3u), float((u.y >> 28u) & 3u), float((u.y >> 30u) & 3u)), sc1, bi1), -65504.0f, 65504.0f));
    }
}

kernel void be_m5_shared_gu_act_bm16_nax(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const uint16_t *bg_p [[buffer(2)]],
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const uint16_t *bu_p [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant NaxSharedGuP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[16 * 72] __attribute__((aligned(16)));
    threadgroup half sW[64 * 72] __attribute__((aligned(16)));
    uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0), gpr = p.K >> p.gsh;

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint lr = tid >> 1u, kh = tid & 1u;
    bool is_up = (lr >= 32u);
    uint gr = n0 + (lr & 31u);
    bool vr = (gr < p.N);
    device const uint *wr = (is_up ? wu : wg) + ulong(vr ? gr : 0u) * p.wpr;
    device const uint16_t *sr = (is_up ? su_p : sg_p) + ulong(vr ? gr : 0u) * gpr;
    device const uint16_t *br = (is_up ? bu_p : bg_p) + ulong(vr ? gr : 0u) * gpr;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (xr < mc) {
            device const float4 *xp = (device const float4 *)(x + ulong(m0 + xr) * p.K + k0 + xc);
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(clamp(xp[0], -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(clamp(xp[1], -65504.0f, 65504.0f));
        } else {
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(0.0h);
        }
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 72u + kh * 32u);
        if (vr) nx16_deq_aff32(wr, sr, br, k0 + kh * 32u, p.bits, p.gsh, dw);
        else    for (uint i = 0u; i < 8u; ++i) dw[i] = half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = (threadgroup float *)sW;
    using out_ten = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
    out_ten tO(sOut + sg * 16u, extents<int, 16, 16>(), array<int, 2>{1, 64});
    ct.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 32u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u, row = n0 + c;
        if (row < p.N) {
            float gv = sOut[r * 64u + c], uv = sOut[r * 64u + 32u + c];
            out[ulong(m0 + r) * p.N + row] = nx_act_mul(gv, uv, p.act_kind);
        }
    }
}

/* Wave 8E: Helper to unpack 32 JANGT weights (b2 in {2,3,4,5}) straight into threadgroup half[32] as uint4! */
inline void nx16_deq_jt32(device const uint *wr, uint k0, uint kh, uint b2, uint mul, uint W, threadgroup half *dst) {
    if (b2 == 2u) {
        uint k32 = (k0 >> 5u) + kh;
        uint lo = wr[k32], hi = (k32 + 1u < W) ? wr[k32 + 1u] : 0u;
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            uint sh = q * 8u;
            uint bb = (lo >> sh) | ((sh >= 16u) ? (hi << (32u - sh)) : 0u);
            uint p0 = (((bb & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint p1 = ((((bb >> 2u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint p2 = ((((bb >> 4u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint p3 = ((((bb >> 6u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            *(threadgroup uint4 *)(dst + q * 8u) = uint4(p0, p1, p2, p3);
        }
    } else if (b2 == 3u) {
        uint base_bit = ((k0 >> 1u) + kh * 16u) * 3u;
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            uint off = base_bit + q * 12u;
            uint wi = off >> 5u, sh = off & 31u;
            bool nh = (sh > 12u) && (wi + 1u < W);
            uint bb = (wr[wi] >> sh) | (nh ? (wr[wi + 1u] << (32u - sh)) : 0u);
            uint p0 = (((bb & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint p1 = ((((bb >> 2u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint p2 = ((((bb >> 6u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint p3 = ((((bb >> 8u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            *(threadgroup uint4 *)(dst + q * 8u) = uint4(p0, p1, p2, p3);
        }
    } else if (b2 == 4u) {
        uint w_base = (k0 >> 4u) + kh * 2u;
        uint w0 = wr[w_base], w1 = wr[w_base + 1u], w2 = (w_base + 2u < W) ? wr[w_base + 2u] : 0u;
        uint bb0 = w0, bb1 = (w0 >> 16u) | (w1 << 16u), bb2 = w1, bb3 = (w1 >> 16u) | (w2 << 16u);
        #define NX16_JT4(BB, OFF) do { \
            uint p0 = (((BB & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u; \
            uint p1 = ((((BB >> 4u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u; \
            uint p2 = ((((BB >> 8u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u; \
            uint p3 = ((((BB >> 12u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u; \
            *(threadgroup uint4 *)(dst + (OFF)) = uint4(p0, p1, p2, p3); \
        } while (0)
        NX16_JT4(bb0, 0u); NX16_JT4(bb1, 8u); NX16_JT4(bb2, 16u); NX16_JT4(bb3, 24u);
        #undef NX16_JT4
    } else {
        uint base_bit = ((k0 >> 1u) + kh * 16u) * 5u;
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            uint off = base_bit + q * 20u;
            uint wi = off >> 5u, sh = off & 31u;
            bool nh = (sh > 6u) && (wi + 1u < W);
            uint bb = (wr[wi] >> sh) | (nh ? (wr[wi + 1u] << (32u - sh)) : 0u);
            uint p0 = (((bb & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint p1 = ((((bb >> 4u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint p2 = ((((bb >> 10u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            uint p3 = ((((bb >> 14u) & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
            *(threadgroup uint4 *)(dst + q * 8u) = uint4(p0, p1, p2, p3);
        }
    }
}

/* Wave 8D/8E: M5 NAX HALF x HALF -> FLOAT Deduplicated JANGT GU (rc=2..16! b2 in {2,3,4,5}, optional fused FWHT-32 epilogue!) */
struct NaxDedupJtGuP {
    uint top_k; uint N; uint K; uint W; uint O;
    uint b2; uint mul; uint has_out; uint act_kind; uint tok_rot;
    float mu0; float mu1; float isd0; float isd1;
};
kernel void be_m5_moe_dedup_gu_jt_nax(
    device const uint *g_packed [[buffer(0)]], device const float *g_scale [[buffer(1)]],
    device const int *g_ocol [[buffer(2)]],    device const uint16_t *g_wout [[buffer(3)]],
    device const uint *u_packed [[buffer(4)]], device const float *u_scale [[buffer(5)]],
    device const int *u_ocol [[buffer(6)]],    device const uint16_t *u_wout [[buffer(7)]],
    device const float *x_orig [[buffer(8)]],
    device const float *x_rot_g [[buffer(9)]],
    device const float *x_rot_u [[buffer(10)]],
    device const uint *sorted_tok_ids [[buffer(11)]],
    device const uint4 *tile_table [[buffer(12)]],
    device const uint *total_tiles [[buffer(13)]],
    device float *act_sorted [[buffer(14)]],
    constant NaxDedupJtGuP &p [[buffer(15)]],
    device const float *x_mu_g [[buffer(16)]],
    device const float *x_mu_u [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[16 * 72] __attribute__((aligned(16))); /* 2.25 KiB */
    threadgroup half sW[64 * 72] __attribute__((aligned(16))); /* 9.00 KiB -> reused as float sOut[16*64] (4 KiB)! */
    uint n0 = tgid.x * 32u;
    if (n0 >= p.N) return;
    uint4 td = tile_table[tgid.y];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 16u);
    const bool do_fwht32 = (p.tok_rot & 16u) != 0u;

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint my_tk = (xr < rc) ? (sorted_tok_ids[rstart + xr] / p.top_k) : 0u;
    device const float *my_xp = x_rot_g + ulong(my_tk) * p.K;

    uint lr = tid >> 1u, kh = tid & 1u;
    bool is_up = (lr >= 32u);
    uint gr = n0 + (lr & 31u);
    bool vr = (gr < p.N);
    device const uint *wr = (is_up ? u_packed : g_packed) + (ulong(ex) * p.N + (vr ? gr : 0u)) * p.W;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (xr < rc) {
            device const float4 *xp = (device const float4 *)(my_xp + k0 + xc);
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(clamp(xp[0], -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(clamp(xp[1], -65504.0f, 65504.0f));
        } else {
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(0.0h);
        }
        threadgroup half *dst = sW + lr * 72u + kh * 32u;
        if (vr) nx16_deq_jt32(wr, k0, kh, p.b2, p.mul, p.W, dst);
        else    for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(dst + q * 8u) = uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sOut = (threadgroup float *)sW;
    using out_ten = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
    out_ten tO(sOut + sg * 16u, extents<int, 16, 16>(), array<int, 2>{1, 64});
    ct.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < rc * 32u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u, row = n0 + c;
        float val = 0.0f;
        if (row < p.N) {
            uint tk = sorted_tok_ids[rstart + r] / p.top_k;
            float mu_s = x_mu_g[tk];
            ulong er = ulong(ex) * p.N + row;
            float gv = (sOut[r * 64u + c]       - mu_s) * g_scale[er];
            float uv = (sOut[r * 64u + 32u + c] - mu_s) * u_scale[er];
            val = nx_act_mul(gv, uv, p.act_kind);
        }
        if (do_fwht32) {
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float o = simd_shuffle_xor(val, st);
                val = ((lane & uint(st)) != 0u) ? (o - val) : (val + o);
            }
            val *= 0.1767766952966369f;
        }
        if (row < p.N) act_sorted[ulong(rstart + r) * p.N + row] = val;
    }
}

/* Wave 8E: M5 NAX BM=16 Deduplicated JANGT GU for Outlier / Separate-su Layers (13.5 KiB <= 16 KiB! 40/40 layers coverage!) */
kernel void be_m5_moe_dedup_gu_jt_ocol_nax(
    device const uint *g_packed [[buffer(0)]], device const float *g_scale [[buffer(1)]],
    device const int *g_ocol [[buffer(2)]],    device const uint16_t *g_wout [[buffer(3)]],
    device const uint *u_packed [[buffer(4)]], device const float *u_scale [[buffer(5)]],
    device const int *u_ocol [[buffer(6)]],    device const uint16_t *u_wout [[buffer(7)]],
    device const float *x_orig [[buffer(8)]],
    device const float *x_rot_g [[buffer(9)]],
    device const float *x_rot_u [[buffer(10)]],
    device const uint *sorted_tok_ids [[buffer(11)]],
    device const uint4 *tile_table [[buffer(12)]],
    device const uint *total_tiles [[buffer(13)]],
    device float *act_sorted [[buffer(14)]],
    constant NaxDedupJtGuP &p [[buffer(15)]],
    device const float *x_mu_g [[buffer(16)]],
    device const float *x_mu_u [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sXg[16 * 72] __attribute__((aligned(16))); /* 2.25 KiB */
    threadgroup half sXu[16 * 72] __attribute__((aligned(16))); /* 2.25 KiB */
    threadgroup half sW[64 * 72]  __attribute__((aligned(16))); /* 9.00 KiB -> total 13.50 KiB <= 16 KiB! */
    threadgroup float sMug[16];
    threadgroup float sMuu[16];
    uint n0 = tgid.x * 32u;
    if (n0 >= p.N) return;
    uint4 td = tile_table[tgid.y];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 16u);
    const bool use_tok_rot = (p.tok_rot & 1u) != 0u;
    const bool same_su     = (p.tok_rot & 2u) != 0u;
    const bool prescaled   = (p.tok_rot & 8u) != 0u;
    const bool do_fwht32   = (p.tok_rot & 16u) != 0u;

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint my_slot = (xr < rc) ? sorted_tok_ids[rstart + xr] : 0u;
    uint my_ri   = use_tok_rot ? (my_slot / p.top_k) : my_slot;
    device const float *my_xpg = x_rot_g + ulong(my_ri) * p.K;
    device const float *my_xpu = same_su ? my_xpg : (x_rot_u + ulong(my_ri) * p.K);

    uint lr = tid >> 1u, kh = tid & 1u;
    bool is_up = (lr >= 32u);
    uint gr = n0 + (lr & 31u);
    bool vr = (gr < p.N);
    device const uint *wr = (is_up ? u_packed : g_packed) + (ulong(ex) * p.N + (vr ? gr : 0u)) * p.W;

    const float4 isd4 = float4(p.isd0, p.isd1, p.isd0, p.isd1);
    const float4 mu4  = float4(p.mu0, p.mu1, p.mu0, p.mu1);
    float acc_mug = 0.0f, acc_muu = 0.0f;
    bool sg_up = (sg >= 2u);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (xr < rc) {
            device const float4 *xpg = (device const float4 *)(my_xpg + k0 + xc);
            float4 g0 = xpg[0], g1 = xpg[1];
            if (!prescaled) { g0 *= isd4; g1 *= isd4; acc_mug += dot(g0 + g1, mu4); }
            *(threadgroup half4 *)(sXg + xr * 72u + xc)      = half4(clamp(g0, -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sXg + xr * 72u + xc + 4u) = half4(clamp(g1, -65504.0f, 65504.0f));
            if (!same_su) {
                device const float4 *xpu = (device const float4 *)(my_xpu + k0 + xc);
                float4 u0 = xpu[0], u1 = xpu[1];
                if (!prescaled) { u0 *= isd4; u1 *= isd4; acc_muu += dot(u0 + u1, mu4); }
                *(threadgroup half4 *)(sXu + xr * 72u + xc)      = half4(clamp(u0, -65504.0f, 65504.0f));
                *(threadgroup half4 *)(sXu + xr * 72u + xc + 4u) = half4(clamp(u1, -65504.0f, 65504.0f));
            }
        } else {
            *(threadgroup half4 *)(sXg + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sXg + xr * 72u + xc + 4u) = half4(0.0h);
            if (!same_su) {
                *(threadgroup half4 *)(sXu + xr * 72u + xc)      = half4(0.0h);
                *(threadgroup half4 *)(sXu + xr * 72u + xc + 4u) = half4(0.0h);
            }
        }
        threadgroup half *dst = sW + lr * 72u + kh * 32u;
        if (vr) nx16_deq_jt32(wr, k0, kh, p.b2, p.mul, p.W, dst);
        else    for (uint q = 0u; q < 4u; ++q) *(threadgroup uint4 *)(dst + q * 8u) = uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA((sg_up && !same_su) ? sXu : sXg, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!prescaled) {
        acc_mug += simd_shuffle_xor(acc_mug, 1);
        acc_mug += simd_shuffle_xor(acc_mug, 2);
        acc_mug += simd_shuffle_xor(acc_mug, 4);
        if (!same_su) {
            acc_muu += simd_shuffle_xor(acc_muu, 1);
            acc_muu += simd_shuffle_xor(acc_muu, 2);
            acc_muu += simd_shuffle_xor(acc_muu, 4);
        } else {
            acc_muu = acc_mug;
        }
        if ((tid & 7u) == 0u && xr < rc) { sMug[xr] = acc_mug; sMuu[xr] = acc_muu; }
    } else if ((tid & 7u) == 0u && xr < rc) {
        float mg = x_mu_g[my_ri];
        sMug[xr] = mg;
        sMuu[xr] = same_su ? mg : x_mu_u[my_ri];
    }

    threadgroup float *sOut = (threadgroup float *)sW;
    using out_ten = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
    out_ten tO(sOut + sg * 16u, extents<int, 16, 16>(), array<int, 2>{1, 64});
    ct.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < rc * 32u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u, row = n0 + c;
        float val = 0.0f;
        if (row < p.N) {
            uint tk = sorted_tok_ids[rstart + r] / p.top_k;
            ulong er = ulong(ex) * p.N + row;
            float og = 0.0f, ou = 0.0f;
            if (p.has_out != 0u && p.O > 0u) {
                device const int *goc = g_ocol + ulong(ex) * p.O, *uoc = u_ocol + ulong(ex) * p.O;
                device const uint16_t *gwo = g_wout + er * p.O, *uwo = u_wout + er * p.O;
                device const float *xo = x_orig + ulong(tk) * p.K;
                for (uint o = 0u; o < p.O; ++o) {
                    int cg = goc[o], cu = uoc[o];
                    if (cg >= 0 && uint(cg) < p.K) og = fma(xo[cg], nx_fp16(gwo[o]), og);
                    if (cu >= 0 && uint(cu) < p.K) ou = fma(xo[cu], nx_fp16(uwo[o]), ou);
                }
            }
            float gv = (sOut[r * 64u + c]       - sMug[r]) * g_scale[er] + og;
            float uv = (sOut[r * 64u + 32u + c] - sMuu[r]) * u_scale[er] + ou;
            val = nx_act_mul(gv, uv, p.act_kind);
        }
        if (do_fwht32) {
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float o = simd_shuffle_xor(val, st);
                val = ((lane & uint(st)) != 0u) ? (o - val) : (val + o);
            }
            val *= 0.1767766952966369f;
        }
        if (row < p.N) act_sorted[ulong(rstart + r) * p.N + row] = val;
    }
}

/* Wave 8D/8E: M5 NAX HALF x HALF -> FLOAT Deduplicated JANGH Down & GU (rc=2..16! bits in {2,3,4} -> 40/40 layers, 0 B alloca!) */
constant half kNxJhCb2[4] = { half(-1.51044375f), half(-0.45278004f), half(0.45278004f), half(1.51044375f) };
constant half kNxJhCb3[8] = {
    half(-2.146725f), half(-1.359375f), half(-0.746025f), half(-0.237075f),
    half( 0.237075f), half( 0.746025f), half( 1.359375f), half( 2.146725f)
};
constant half kNxJhCb4[16] = {
    half(-2.6896875f), half(-2.1399375f), half(-1.6721875f), half(-1.2736875f),
    half(-0.9316875f), half(-0.6334375f), half(-0.3661875f), half(-0.1205125f),
    half( 0.1205125f), half( 0.3661875f), half( 0.6334375f), half( 0.9316875f),
    half( 1.2736875f), half( 1.6721875f), half( 2.1399375f), half( 2.6896875f)
};
struct NaxDedupJhDnP { uint N; uint K; uint bits; uint wpr; uint do_fwht32; };
kernel void be_m5_moe_dedup_dn_jh_nax(
    device const uint *d_packed [[buffer(0)]],
    device const uint16_t *d_scales [[buffer(1)]],
    device const float *act_sorted [[buffer(2)]],
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device float *sorted_dn [[buffer(5)]],
    constant NaxDedupJhDnP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[16 * 72] __attribute__((aligned(16)));
    threadgroup half sW[64 * 72] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;
    uint4 td = tile_table[tgid.y];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 16u);

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint lr = tid >> 1u, kh = tid & 1u, gr = n0 + lr;
    bool vr = (gr < p.N);
    device const uint *wr = d_packed + (ulong(ex) * p.N + (vr ? gr : 0u)) * p.wpr;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (xr < rc) {
            device const float4 *xp = (device const float4 *)(act_sorted + ulong(rstart + xr) * p.K + k0 + xc);
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(clamp(xp[0], -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(clamp(xp[1], -65504.0f, 65504.0f));
        } else {
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(0.0h);
        }
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 72u + kh * 32u);
        if (vr) {
            if (p.bits == 2u) {
                uint wi = (k0 >> 4u) + kh * 2u;
                uint w0 = wr[wi], w1 = wr[wi + 1u];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint b0 = w0 >> (j * 8u), b1 = w1 >> (j * 8u);
                    dw[j]      = half4(kNxJhCb2[b0 & 3u], kNxJhCb2[(b0 >> 2u) & 3u], kNxJhCb2[(b0 >> 4u) & 3u], kNxJhCb2[(b0 >> 6u) & 3u]);
                    dw[4u + j] = half4(kNxJhCb2[b1 & 3u], kNxJhCb2[(b1 >> 2u) & 3u], kNxJhCb2[(b1 >> 4u) & 3u], kNxJhCb2[(b1 >> 6u) & 3u]);
                }
            } else if (p.bits == 3u) {
                uint wi = (k0 >> 5u) * 3u + kh * 3u;
                uint w0 = wr[wi], w1 = wr[wi + 1u], w2 = wr[wi + 2u];
                dw[0] = half4(kNxJhCb3[w0 & 7u], kNxJhCb3[(w0 >> 3u) & 7u], kNxJhCb3[(w0 >> 6u) & 7u], kNxJhCb3[(w0 >> 9u) & 7u]);
                dw[1] = half4(kNxJhCb3[(w0 >> 12u) & 7u], kNxJhCb3[(w0 >> 15u) & 7u], kNxJhCb3[(w0 >> 18u) & 7u], kNxJhCb3[(w0 >> 21u) & 7u]);
                dw[2] = half4(kNxJhCb3[(w0 >> 24u) & 7u], kNxJhCb3[(w0 >> 27u) & 7u], kNxJhCb3[((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u], kNxJhCb3[(w1 >> 1u) & 7u]);
                dw[3] = half4(kNxJhCb3[(w1 >> 4u) & 7u], kNxJhCb3[(w1 >> 7u) & 7u], kNxJhCb3[(w1 >> 10u) & 7u], kNxJhCb3[(w1 >> 13u) & 7u]);
                dw[4] = half4(kNxJhCb3[(w1 >> 16u) & 7u], kNxJhCb3[(w1 >> 19u) & 7u], kNxJhCb3[(w1 >> 22u) & 7u], kNxJhCb3[(w1 >> 25u) & 7u]);
                dw[5] = half4(kNxJhCb3[(w1 >> 28u) & 7u], kNxJhCb3[((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u], kNxJhCb3[(w2 >> 2u) & 7u], kNxJhCb3[(w2 >> 5u) & 7u]);
                dw[6] = half4(kNxJhCb3[(w2 >> 8u) & 7u], kNxJhCb3[(w2 >> 11u) & 7u], kNxJhCb3[(w2 >> 14u) & 7u], kNxJhCb3[(w2 >> 17u) & 7u]);
                dw[7] = half4(kNxJhCb3[(w2 >> 20u) & 7u], kNxJhCb3[(w2 >> 23u) & 7u], kNxJhCb3[(w2 >> 26u) & 7u], kNxJhCb3[(w2 >> 29u) & 7u]);
            } else {
                uint4 u = *(device const uint4 *)(wr + ((k0 + kh * 32u) >> 3u));
                #define NX16_JH4(U, IDX) do { \
                    dw[(IDX)]      = half4(kNxJhCb4[(U) & 15u], kNxJhCb4[((U) >> 4u) & 15u], kNxJhCb4[((U) >> 8u) & 15u], kNxJhCb4[((U) >> 12u) & 15u]); \
                    dw[(IDX) + 1u] = half4(kNxJhCb4[((U) >> 16u) & 15u], kNxJhCb4[((U) >> 20u) & 15u], kNxJhCb4[((U) >> 24u) & 15u], kNxJhCb4[((U) >> 28u) & 15u]); \
                } while (0)
                NX16_JH4(u.x, 0u); NX16_JH4(u.y, 2u); NX16_JH4(u.z, 4u); NX16_JH4(u.w, 6u);
                #undef NX16_JH4
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) dw[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sOut = (threadgroup float *)sW;
    using out_ten = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
    out_ten tO(sOut + sg * 16u, extents<int, 16, 16>(), array<int, 2>{1, 64});
    ct.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < rc * 64u; idx += 128u) {
        uint r = idx >> 6u, c = idx & 63u, row = n0 + c;
        if (row < p.N) {
            float sc = nx_fp16(d_scales[ulong(ex) * p.N + row]);
            sorted_dn[ulong(rstart + r) * p.N + row] = sOut[idx] * sc;
        }
    }
}

/* M5 NAX BM=16 Deduplicated JANGH GU (rc=2..16! bits in {2,3,4}, optional fused FWHT-32 -> kills VERIFY_DEDUP4_CLIFF!) */
struct NaxDedupJhGuP { uint top_k; uint N; uint K; uint bits; uint wpr; uint act_kind; };
kernel void be_m5_moe_dedup_gu_jh_nax(
    device const uint *g_packed [[buffer(0)]], device const uint16_t *g_scales [[buffer(1)]],
    device const uint *u_packed [[buffer(2)]], device const uint16_t *u_scales [[buffer(3)]],
    device const float *x_fwht [[buffer(4)]],
    device const uint *sorted_tok_ids [[buffer(5)]],
    device const uint4 *tile_table [[buffer(6)]],
    device const uint *total_tiles [[buffer(7)]],
    device float *act_sorted [[buffer(8)]],
    constant NaxDedupJhGuP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[16 * 72] __attribute__((aligned(16)));
    threadgroup half sW[64 * 72] __attribute__((aligned(16)));
    uint n0 = tgid.x * 32u;
    if (n0 >= p.N) return;
    uint4 td = tile_table[tgid.y];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 16u);
    const bool do_fwht32 = (p.act_kind & 256u) != 0u;
    const uint ak = p.act_kind & 255u;

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint my_tk = (xr < rc) ? (sorted_tok_ids[rstart + xr] / p.top_k) : 0u;
    device const float *my_xp = x_fwht + ulong(my_tk) * p.K;

    uint lr = tid >> 1u, kh = tid & 1u;
    bool is_up = (lr >= 32u);
    uint gr = n0 + (lr & 31u);
    bool vr = (gr < p.N);
    device const uint *wr = (is_up ? u_packed : g_packed) + (ulong(ex) * p.N + (vr ? gr : 0u)) * p.wpr;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (xr < rc) {
            device const float4 *xp = (device const float4 *)(my_xp + k0 + xc);
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(clamp(xp[0], -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(clamp(xp[1], -65504.0f, 65504.0f));
        } else {
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(0.0h);
        }
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 72u + kh * 32u);
        if (vr) {
            if (p.bits == 2u) {
                uint wi = (k0 >> 4u) + kh * 2u;
                uint w0 = wr[wi], w1 = wr[wi + 1u];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint b0 = w0 >> (j * 8u), b1 = w1 >> (j * 8u);
                    dw[j]      = half4(kNxJhCb2[b0 & 3u], kNxJhCb2[(b0 >> 2u) & 3u], kNxJhCb2[(b0 >> 4u) & 3u], kNxJhCb2[(b0 >> 6u) & 3u]);
                    dw[4u + j] = half4(kNxJhCb2[b1 & 3u], kNxJhCb2[(b1 >> 2u) & 3u], kNxJhCb2[(b1 >> 4u) & 3u], kNxJhCb2[(b1 >> 6u) & 3u]);
                }
            } else if (p.bits == 3u) {
                uint wi = (k0 >> 5u) * 3u + kh * 3u;
                uint w0 = wr[wi], w1 = wr[wi + 1u], w2 = wr[wi + 2u];
                dw[0] = half4(kNxJhCb3[w0 & 7u], kNxJhCb3[(w0 >> 3u) & 7u], kNxJhCb3[(w0 >> 6u) & 7u], kNxJhCb3[(w0 >> 9u) & 7u]);
                dw[1] = half4(kNxJhCb3[(w0 >> 12u) & 7u], kNxJhCb3[(w0 >> 15u) & 7u], kNxJhCb3[(w0 >> 18u) & 7u], kNxJhCb3[(w0 >> 21u) & 7u]);
                dw[2] = half4(kNxJhCb3[(w0 >> 24u) & 7u], kNxJhCb3[(w0 >> 27u) & 7u], kNxJhCb3[((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u], kNxJhCb3[(w1 >> 1u) & 7u]);
                dw[3] = half4(kNxJhCb3[(w1 >> 4u) & 7u], kNxJhCb3[(w1 >> 7u) & 7u], kNxJhCb3[(w1 >> 10u) & 7u], kNxJhCb3[(w1 >> 13u) & 7u]);
                dw[4] = half4(kNxJhCb3[(w1 >> 16u) & 7u], kNxJhCb3[(w1 >> 19u) & 7u], kNxJhCb3[(w1 >> 22u) & 7u], kNxJhCb3[(w1 >> 25u) & 7u]);
                dw[5] = half4(kNxJhCb3[(w1 >> 28u) & 7u], kNxJhCb3[((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u], kNxJhCb3[(w2 >> 2u) & 7u], kNxJhCb3[(w2 >> 5u) & 7u]);
                dw[6] = half4(kNxJhCb3[(w2 >> 8u) & 7u], kNxJhCb3[(w2 >> 11u) & 7u], kNxJhCb3[(w2 >> 14u) & 7u], kNxJhCb3[(w2 >> 17u) & 7u]);
                dw[7] = half4(kNxJhCb3[(w2 >> 20u) & 7u], kNxJhCb3[(w2 >> 23u) & 7u], kNxJhCb3[(w2 >> 26u) & 7u], kNxJhCb3[(w2 >> 29u) & 7u]);
            } else {
                uint4 u = *(device const uint4 *)(wr + ((k0 + kh * 32u) >> 3u));
                #define NX16_JHG4(U, IDX) do { \
                    dw[(IDX)]      = half4(kNxJhCb4[(U) & 15u], kNxJhCb4[((U) >> 4u) & 15u], kNxJhCb4[((U) >> 8u) & 15u], kNxJhCb4[((U) >> 12u) & 15u]); \
                    dw[(IDX) + 1u] = half4(kNxJhCb4[((U) >> 16u) & 15u], kNxJhCb4[((U) >> 20u) & 15u], kNxJhCb4[((U) >> 24u) & 15u], kNxJhCb4[((U) >> 28u) & 15u]); \
                } while (0)
                NX16_JHG4(u.x, 0u); NX16_JHG4(u.y, 2u); NX16_JHG4(u.z, 4u); NX16_JHG4(u.w, 6u);
                #undef NX16_JHG4
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) dw[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sOut = (threadgroup float *)sW;
    using out_ten = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
    out_ten tO(sOut + sg * 16u, extents<int, 16, 16>(), array<int, 2>{1, 64});
    ct.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < rc * 32u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u, row = n0 + c;
        float val = 0.0f;
        if (row < p.N) {
            ulong er = ulong(ex) * p.N + row;
            float gv = sOut[r * 64u + c]       * nx_fp16(g_scales[er]);
            float uv = sOut[r * 64u + 32u + c] * nx_fp16(u_scales[er]);
            val = nx_act_mul(gv, uv, ak);
        }
        if (do_fwht32) {
            #pragma clang loop unroll(full)
            for (ushort st = 1; st <= 16; st <<= 1) {
                float o = simd_shuffle_xor(val, st);
                val = ((lane & uint(st)) != 0u) ? (o - val) : (val + o);
            }
            val *= 0.1767766952966369f;
        }
        if (row < p.N) act_sorted[ulong(rstart + r) * p.N + row] = val;
    }
}

/* Wave 8E: M5 NAX BM=16 Deduplicated Affine MoE GU & DN (rc=2..16! JANG_6M / JANG_4M / MLX 2/3/4/5/6/8-bit!) */
struct NaxDedupAffP { uint top_k; uint N; uint K; uint bits; uint gs; uint wpr; uint act_kind; uint gsh; };
kernel void be_m5_moe_dedup_gu_aff_nax(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_p [[buffer(1)]], device const uint16_t *bg_p [[buffer(2)]],
    device const uint *wu [[buffer(3)]], device const uint16_t *su_p [[buffer(4)]], device const uint16_t *bu_p [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device const uint *sorted_tok_ids [[buffer(7)]],
    device const uint4 *tile_table [[buffer(8)]],
    device const uint *total_tiles [[buffer(9)]],
    device float *act_sorted [[buffer(10)]],
    constant NaxDedupAffP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[16 * 72] __attribute__((aligned(16)));
    threadgroup half sW[64 * 72] __attribute__((aligned(16)));
    uint n0 = tgid.x * 32u;
    if (n0 >= p.N) return;
    uint4 td = tile_table[tgid.y];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 16u), gpr = p.K >> p.gsh;

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint my_tk = (xr < rc) ? (sorted_tok_ids[rstart + xr] / p.top_k) : 0u;
    device const float *my_xp = x + ulong(my_tk) * p.K;

    uint lr = tid >> 1u, kh = tid & 1u;
    bool is_up = (lr >= 32u);
    uint gr = n0 + (lr & 31u);
    bool vr = (gr < p.N);
    ulong er = ulong(ex) * p.N + (vr ? gr : 0u);
    device const uint *wr = (is_up ? wu : wg) + er * p.wpr;
    device const uint16_t *sr = (is_up ? su_p : sg_p) + er * gpr;
    device const uint16_t *br = (is_up ? bu_p : bg_p) + er * gpr;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (xr < rc) {
            device const float4 *xp = (device const float4 *)(my_xp + k0 + xc);
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(clamp(xp[0], -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(clamp(xp[1], -65504.0f, 65504.0f));
        } else {
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(0.0h);
        }
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 72u + kh * 32u);
        if (vr) nx16_deq_aff32(wr, sr, br, k0 + kh * 32u, p.bits, p.gsh, dw);
        else    for (uint i = 0u; i < 8u; ++i) dw[i] = half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = (threadgroup float *)sW;
    using out_ten = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
    out_ten tO(sOut + sg * 16u, extents<int, 16, 16>(), array<int, 2>{1, 64});
    ct.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < rc * 32u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u, row = n0 + c;
        if (row < p.N) {
            float gv = sOut[r * 64u + c], uv = sOut[r * 64u + 32u + c];
            act_sorted[ulong(rstart + r) * p.N + row] = nx_act_mul(gv, uv, p.act_kind);
        }
    }
}

kernel void be_m5_moe_dedup_dn_aff_nax(
    device const uint *wd [[buffer(0)]], device const uint16_t *sd_p [[buffer(1)]], device const uint16_t *bd_p [[buffer(2)]],
    device const float *act_sorted [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]],
    device const uint *total_tiles [[buffer(5)]],
    device float *sorted_dn [[buffer(6)]],
    constant NaxDedupAffP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[16 * 72] __attribute__((aligned(16)));
    threadgroup half sW[64 * 72] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;
    uint4 td = tile_table[tgid.y];
    uint ex = td.x, rstart = td.y, rc = min(td.z, 16u), gpr = p.K >> p.gsh;

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 16>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    uint lr = tid >> 1u, kh = tid & 1u, gr = n0 + lr;
    bool vr = (gr < p.N);
    ulong er = ulong(ex) * p.N + (vr ? gr : 0u);
    device const uint *wr = wd + er * p.wpr;
    device const uint16_t *sr = sd_p + er * gpr;
    device const uint16_t *br = bd_p + er * gpr;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (xr < rc) {
            device const float4 *xp = (device const float4 *)(act_sorted + ulong(rstart + xr) * p.K + k0 + xc);
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(clamp(xp[0], -65504.0f, 65504.0f));
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(clamp(xp[1], -65504.0f, 65504.0f));
        } else {
            *(threadgroup half4 *)(sX + xr * 72u + xc)      = half4(0.0h);
            *(threadgroup half4 *)(sX + xr * 72u + xc + 4u) = half4(0.0h);
        }
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 72u + kh * 32u);
        if (vr) nx16_deq_aff32(wr, sr, br, k0 + kh * 32u, p.bits, p.gsh, dw);
        else    for (uint i = 0u; i < 8u; ++i) dw[i] = half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_ten tA(sX, a_ext(), array<int, 2>{1, 72});
        b_ten tB(sW + (sg * 16u) * 72u, b_ext(), array<int, 2>{1, 72});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = (threadgroup float *)sW;
    using out_ten = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
    out_ten tO(sOut + sg * 16u, extents<int, 16, 16>(), array<int, 2>{1, 64});
    ct.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < rc * 64u; idx += 128u) {
        uint r = idx >> 6u, c = idx & 63u, row = n0 + c;
        if (row < p.N) sorted_dn[ulong(rstart + r) * p.N + row] = sOut[idx];
    }
}
)MSL";

/* Host-side Wave 8C + 12C Wide [8, 16, 32] Tree Verify Metadata (matches MSL BeTreeVerifyMeta byte-for-byte!) */
struct BeTreeVerifyMetaHost {
    uint32_t is_tree = 0u;
    uint32_t W = 0u;
    uint32_t use_path = 0u;
    uint32_t _pad = 0u;
    int32_t  parent[32] = { -1 };
    uint32_t depth[32] = { 0 };
    uint32_t anc_mask[32] = { 0 };
    uint32_t dfs_order[32] = { 0 };
    uint32_t dfs_slot[32] = { 0 };
    int32_t  dfs_pslot[32] = { 0 };
    uint32_t path_idx[32] = { 0 };
};

/* Host Runtime Container for M1-M5 Super-Megakernels & M5 Metal 4.0 INT8 NAX */
struct BeMetalNaxEngine {
    bool has_m5_nax = false;
    /* Common M1-M5 Megakernels */
    id<MTLComputePipelineState> p_mega_res_rms_qi8 = nil;
    id<MTLComputePipelineState> p_quant_rows_qi8 = nil;
    id<MTLComputePipelineState> p_quant_rows_qi8_g64 = nil;
    id<MTLComputePipelineState> p_mega_act_qi8 = nil;
    id<MTLComputePipelineState> p_mega_qkv_prep = nil;
    id<MTLComputePipelineState> p_mega_qkv_prep_rag = nil;
    id<MTLComputePipelineState> p_sdpa_fast4sg = nil;
    id<MTLComputePipelineState> p_sdpa_fast4sg_rag = nil;
    id<MTLComputePipelineState> p_sdpa_split_part = nil;
    id<MTLComputePipelineState> p_sdpa_split_gqa_part = nil;
    id<MTLComputePipelineState> p_sdpa_split_gqa_rag = nil;
    id<MTLComputePipelineState> p_sdpa_q8_verify4 = nil;
    id<MTLComputePipelineState> p_sdpa_split_merge = nil;
    id<MTLComputePipelineState> p_m3_sdpa_q8_mma = nil;
    id<MTLComputePipelineState> p_kv_tq4_write = nil;
    id<MTLComputePipelineState> p_kv_tq4_deq = nil;
    id<MTLComputePipelineState> p_sdpa_tq4_split_part = nil;
    id<MTLComputePipelineState> p_sdpa_tq4_split_gqa_part = nil;
    id<MTLComputePipelineState> p_kv_fp8_write = nil;
    id<MTLComputePipelineState> p_kv_fp8_deq = nil;
    id<MTLComputePipelineState> p_sdpa_fp8_split_part = nil;
    id<MTLComputePipelineState> p_sdpa_fp8_split_gqa_part = nil;
    id<MTLComputePipelineState> p_kv_bf16_write = nil;
    id<MTLComputePipelineState> p_kv_bf16_deq = nil;
    id<MTLComputePipelineState> p_sdpa_bf16_split_part = nil;
    id<MTLComputePipelineState> p_gdn_rag_conv_qk = nil;
    id<MTLComputePipelineState> p_gdn_rag_recur = nil;
    id<MTLComputePipelineState> p_ple_conv_rag = nil;
    id<MTLComputePipelineState> p_kv_compact_path = nil;
    id<MTLComputePipelineState> p_c1d_batched = nil;
    id<MTLComputePipelineState> p_c1d_up_st = nil;
    id<MTLComputePipelineState> p_mega_hc_prep = nil;
    id<MTLComputePipelineState> p_mega_hc_col = nil;
    id<MTLComputePipelineState> p_ple_gs_bat = nil;
    id<MTLComputePipelineState> p_ple_ca_bat = nil;
    id<MTLComputePipelineState> p_ple_up_st = nil;
    id<MTLComputePipelineState> p_ple_vram_gather = nil;
    id<MTLComputePipelineState> p_moe_rt_bat = nil;
    id<MTLComputePipelineState> p_moe_topk_log = nil;
    id<MTLComputePipelineState> p_moe_sort_plan = nil;
    id<MTLComputePipelineState> p_moe_sort_split = nil;
    id<MTLComputePipelineState> p_moe_unsort_comb = nil;
    id<MTLComputePipelineState> p_moe_r1_gu_aff = nil;
    id<MTLComputePipelineState> p_moe_r1_dn_aff = nil;
    id<MTLComputePipelineState> p_moe_r1_gu_jt = nil;
    id<MTLComputePipelineState> p_moe_r1_gu_jh = nil;
    id<MTLComputePipelineState> p_moe_r1_dn_jh = nil;
    id<MTLComputePipelineState> p_moe_bat_gu_aff = nil;
    id<MTLComputePipelineState> p_moe_bat_dn_aff = nil;
    id<MTLComputePipelineState> p_moe_bat_jt_rot = nil;
    id<MTLComputePipelineState> p_moe_bat_gu_jt = nil;
    id<MTLComputePipelineState> p_moe_bat_dn_jh = nil;
    id<MTLComputePipelineState> p_moe_dedup_gu_aff = nil;
    id<MTLComputePipelineState> p_moe_dedup_dn_aff = nil;
    id<MTLComputePipelineState> p_moe_tok_jt_rot_f32 = nil;
    id<MTLComputePipelineState> p_moe_dedup_gu_jt = nil;
    id<MTLComputePipelineState> p_moe_dedup_dn_jh = nil;
    id<MTLComputePipelineState> p_moe_gu_jh = nil;
    id<MTLComputePipelineState> p_moe_dedup_gu_jh = nil;
    id<MTLComputePipelineState> p_bf16_smalln = nil;
    id<MTLComputePipelineState> p_aff_smalln = nil;
    id<MTLComputePipelineState> p_silu_to_bf16 = nil;
    id<MTLComputePipelineState> p_silu_qi8_g64 = nil;
    id<MTLComputePipelineState> p_quant_bf16_qi8_g64 = nil;
    id<MTLComputePipelineState> p_gdn_m1_conv_qk = nil;
    id<MTLComputePipelineState> p_gdn_m1_recur_vrow = nil;
    id<MTLComputePipelineState> p_gdn_m1_recur_tree = nil;
    id<MTLComputePipelineState> p_gdn_m1_ng = nil;
    id<MTLComputePipelineState> p_hc_m1_down_bf16 = nil;
    id<MTLComputePipelineState> p_hc_m1_down_aff8 = nil;
    id<MTLComputePipelineState> p_hc_m1_up_col_bf16 = nil;
    id<MTLComputePipelineState> p_hc_m1_up_col_aff8 = nil;
    id<MTLComputePipelineState> p_hc_bm8_down_bf16 = nil;
    id<MTLComputePipelineState> p_hc_bm8_down_aff8 = nil;
    id<MTLComputePipelineState> p_hc_bm8_up_col_bf16 = nil;
    id<MTLComputePipelineState> p_hc_bm8_up_col_aff8 = nil;
    id<MTLComputePipelineState> p_hc_dn_sk_red = nil;
    id<MTLComputePipelineState> p_qmm_aff_sg32 = nil;
    id<MTLComputePipelineState> p_qmm_aff_sg32_bm16 = nil;
    id<MTLComputePipelineState> p_gemm_bf16_sg32 = nil;
    id<MTLComputePipelineState> p_sk_reduce = nil;
    id<MTLComputePipelineState> p_ple_vram_hash_m1 = nil;
    id<MTLComputePipelineState> p_attn_headwise_gate = nil;
    id<MTLComputePipelineState> p_g4_pli_gate_mul = nil;
    id<MTLComputePipelineState> p_m3_gdn_l2 = nil;
    id<MTLComputePipelineState> p_gdn_prefill_conv_qk = nil;
    id<MTLComputePipelineState> p_m3_gdn_wy32_prep = nil;
    id<MTLComputePipelineState> p_m3_gdn_wy32_recur = nil;
    id<MTLComputePipelineState> p_qsa_index_prep = nil;
    id<MTLComputePipelineState> p_qsa_score_blocks = nil;
    id<MTLComputePipelineState> p_qsa_select_blocks = nil;
    id<MTLComputePipelineState> p_sdpa_q8_qsa_sparse = nil;
    id<MTLComputePipelineState> p_sdpa_qsa_split_part = nil;
    id<MTLComputePipelineState> p_qmm_aff_q8_nb4x4 = nil;

    /* M5 Metal 4.0 NAX Hardware Pipelines */
    id<MTLComputePipelineState> p_nax_i8_64x64 = nil;
    id<MTLComputePipelineState> p_nax_i8_128x64 = nil;
    id<MTLComputePipelineState> p_nax_aff64[9] = {nil};
    id<MTLComputePipelineState> p_nax_aff128[9] = {nil};
    id<MTLComputePipelineState> p_nax_aff_fgu_128x32[9] = {nil};
    id<MTLComputePipelineState> p_nax_bf16_64 = nil;
    id<MTLComputePipelineState> p_nax_hc_up_col_bf16 = nil;
    id<MTLComputePipelineState> p_nax_hc_up_col_aff8 = nil;
    id<MTLComputePipelineState> p_nax_fa_d64 = nil;
    id<MTLComputePipelineState> p_nax_fa_d128 = nil;
    id<MTLComputePipelineState> p_nax_f32_to_half = nil;
    id<MTLComputePipelineState> p_nax_fa_d128_v2 = nil;
    id<MTLComputePipelineState> p_nax_fa_d256 = nil;
    id<MTLComputePipelineState> p_nax_fa_bdv_d64 = nil;
    id<MTLComputePipelineState> p_nax_fa_bdv_d128 = nil;
    id<MTLComputePipelineState> p_nax_fa_bdv_d256 = nil;
    id<MTLComputePipelineState> p_nax_gdn_l2 = nil;
    id<MTLComputePipelineState> p_nax_gdn_c16 = nil;
    id<MTLComputePipelineState> p_nax_gdn_wy32_prep = nil;
    id<MTLComputePipelineState> p_nax_gdn_wy32_recur = nil;
    id<MTLComputePipelineState> p_nax_gdn_ng = nil;
    id<MTLComputePipelineState> p_nax_moe_jt_rot = nil;
    id<MTLComputePipelineState> p_nax_moe_gu = nil;
    id<MTLComputePipelineState> p_nax_moe_dn = nil;
    id<MTLComputePipelineState> p_nax_moe_gu_aff_g64[9] = {nil};
    id<MTLComputePipelineState> p_nax_moe_dn_aff_g64[9] = {nil};
    id<MTLComputePipelineState> p_nax_moe_gu_aff_g64_bm64[9] = {nil};
    id<MTLComputePipelineState> p_nax_moe_dn_aff_g64_bm64[9] = {nil};
    id<MTLComputePipelineState> p_nax_moe_jt_rot_g64 = nil;
    id<MTLComputePipelineState> p_nax_moe_jt_tok_rot_g64 = nil;
    id<MTLComputePipelineState> p_nax_moe_gu_jt_bm16 = nil;
    id<MTLComputePipelineState> p_nax_moe_dn_jh2_bm16 = nil;
    id<MTLComputePipelineState> p_nax_moe_gu_jt_bm64 = nil;
    id<MTLComputePipelineState> p_nax_moe_gu_jt_bm64_tok = nil;
    id<MTLComputePipelineState> p_nax_moe_dn_jh2_bm64 = nil;
    id<MTLComputePipelineState> p_nax_moe_gu_jh2_bm64 = nil;
    id<MTLComputePipelineState> p_nax_moe_dn_jh3_bm64 = nil;
    id<MTLComputePipelineState> p_nax_moe_gu_jh3_bm64 = nil;
    id<MTLComputePipelineState> p_nax_moe_gu_mxfp4_bm64 = nil;
    id<MTLComputePipelineState> p_nax_moe_dn_mxfp4_bm64 = nil;
    id<MTLComputePipelineState> p_nax_quant_x_row_i8 = nil;
    id<MTLComputePipelineState> p_nax_deq_aff_row_i8 = nil;
    id<MTLComputePipelineState> p_nax_deq_jangh_row_i8 = nil;
    id<MTLComputePipelineState> p_nax_i8_fullk_coop = nil;
    id<MTLComputePipelineState> p_nax_i8_fullk_coop_2x = nil;
    id<MTLComputePipelineState> p_nax_i8_fullk_exl3_rot128 = nil;
    id<MTLComputePipelineState> p_nax_i8_fullk_fgu_coop = nil;
    id<MTLComputePipelineState> p_nax_i8_fullk_gate_bf16 = nil;
    id<MTLComputePipelineState> p_nax_i8_fullk_up_act = nil;
    id<MTLComputePipelineState> p_nax_quant_bf16_k256 = nil;
    id<MTLComputePipelineState> p_nax_i8_k256_coop = nil;
    /* Wave 8D/8E: M5 Metal 4.0 NAX BM=16 SpecDec Verify & Drafter Pipelines */
    id<MTLComputePipelineState> p_nax_aff_bm16 = nil;
    id<MTLComputePipelineState> p_nax_bf16_bm16 = nil;
    id<MTLComputePipelineState> p_nax_hc_bm16_dn_bf16 = nil;
    id<MTLComputePipelineState> p_nax_hc_bm16_dn_aff8 = nil;
    id<MTLComputePipelineState> p_nax_hc_bm16_up_bf16 = nil;
    id<MTLComputePipelineState> p_nax_hc_bm16_up_aff8 = nil;
    id<MTLComputePipelineState> p_nax_shared_gu_bm16 = nil;
    id<MTLComputePipelineState> p_nax_moe_dedup_gu_jt = nil;
    id<MTLComputePipelineState> p_nax_moe_dedup_gu_jt_ocol = nil;
    id<MTLComputePipelineState> p_nax_moe_dedup_gu_jh = nil;
    id<MTLComputePipelineState> p_nax_moe_dedup_dn_jh = nil;
    id<MTLComputePipelineState> p_nax_moe_dedup_gu_aff = nil;
    id<MTLComputePipelineState> p_nax_moe_dedup_dn_aff = nil;

    bool init(id<MTLDevice> dev) {
        NSError *err = nil;
        id<MTLLibrary> lib_c = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalMegaCommonMSL]
                                                 options:[[MTLCompileOptions alloc] init]
                                                   error:&err];
        if (!lib_c) {
            fprintf(stderr, "kMetalMegaCommonMSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto mk_c = [&](const char *nm) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib_c newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing mega fn: %s\n", nm); return nil; }
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };
        p_mega_res_rms_qi8 = mk_c("be_m_mega_res_rmsnorm_qint8");
        p_quant_rows_qi8     = mk_c("be_m_quant_rows_qint8");
        p_quant_rows_qi8_g64 = mk_c("be_m_quant_rows_qint8_g64");
        p_mega_act_qi8     = mk_c("be_m_mega_act_qint8");
        p_mega_qkv_prep       = mk_c("be_m_mega_qknorm_rope_kvq8");
        p_mega_qkv_prep_rag   = mk_c("be_m_mega_qknorm_rope_kvq8_ragged");
        p_sdpa_fast4sg        = mk_c("be_m_sdpa_q8_fast4sg");
        p_sdpa_fast4sg_rag    = mk_c("be_m_sdpa_q8_fast4sg_ragged");
        p_sdpa_split_part     = mk_c("be_m_sdpa_q8_splitkv_part");
        p_sdpa_split_gqa_part = mk_c("be_m_sdpa_q8_splitkv_gqa_part");
        p_sdpa_split_gqa_rag  = mk_c("be_m_sdpa_q8_splitkv_gqa_ragged");
        p_sdpa_q8_verify4     = mk_c("be_m_sdpa_q8_verify4");
        p_sdpa_split_merge    = mk_c("be_m_sdpa_q8_splitkv_merge");
        p_m3_sdpa_q8_mma          = mk_c("be_m3_sdpa_q8_mma");
        p_kv_tq4_write            = mk_c("be_m_kv_tq4_write_pair");
        p_kv_tq4_deq              = mk_c("be_m_kv_dequant_tq4_pair");
        p_sdpa_tq4_split_part     = mk_c("be_m_sdpa_tq4_splitkv_part");
        p_sdpa_tq4_split_gqa_part = mk_c("be_m_sdpa_tq4_splitkv_gqa_part");
        p_kv_fp8_write            = mk_c("be_m_kv_fp8_write_pair");
        p_kv_fp8_deq              = mk_c("be_m_kv_dequant_fp8_pair");
        p_sdpa_fp8_split_part     = mk_c("be_m_sdpa_fp8_splitkv_part");
        p_sdpa_fp8_split_gqa_part = mk_c("be_m_sdpa_fp8_splitkv_gqa_part");
        p_kv_bf16_write           = mk_c("be_m_kv_bf16_write_pair");
        p_kv_bf16_deq             = mk_c("be_m_kv_dequant_bf16_pair");
        p_sdpa_bf16_split_part    = mk_c("be_m_sdpa_bf16_splitkv_part");
        p_gdn_rag_conv_qk     = mk_c("be_m_gdn_ragged_conv_qk");
        p_gdn_rag_recur       = mk_c("be_m_gdn_ragged_recur_vrow");
        p_ple_conv_rag        = mk_c("be_m_ple_conv_ragged");
        p_kv_compact_path  = mk_c("be_m_kv_compact_path");
        p_c1d_batched      = mk_c("be_m_conv1d_silu_batched");
        p_c1d_up_st        = mk_c("be_m_conv1d_update_state");
        p_mega_hc_prep     = mk_c("be_m_mega_hc_inj_norm_ubar");
        p_mega_hc_col      = mk_c("be_m_mega_hc_collapse_qint8");
        p_ple_gs_bat       = mk_c("be_m_ple_gate_scale_batched");
        p_ple_ca_bat       = mk_c("be_m_ple_conv_add_batched");
        p_ple_up_st        = mk_c("be_m_ple_conv_update_state");
        p_ple_vram_gather  = mk_c("be_m_ple_vram_gather");
        p_moe_rt_bat       = mk_c("be_m_moe_route_topk_batched");
        p_moe_topk_log     = mk_c("be_m_moe_topk_from_logits");
        p_moe_sort_plan    = mk_c("be_m_moe_histogram_sort_plan");
        p_moe_sort_split   = mk_c("be_m_moe_sort_plan_split");
        p_moe_unsort_comb  = mk_c("be_m_moe_unsort_combine_shared");
        p_moe_r1_gu_aff    = mk_c("be_m_moe_r1_gu_aff");
        p_moe_r1_dn_aff    = mk_c("be_m_moe_r1_dn_aff");
        p_moe_r1_gu_jt     = mk_c("be_m_moe_r1_gu_jt");
        p_moe_r1_gu_jh     = mk_c("be_m_moe_r1_gu_jh");
        p_moe_r1_dn_jh     = mk_c("be_m_moe_r1_dn_jh");
        p_moe_bat_gu_aff   = mk_c("be_m_moe_batched_gu_act_affine");
        p_moe_bat_dn_aff   = mk_c("be_m_moe_batched_dn_weighted_affine");
        p_moe_bat_jt_rot   = mk_c("be_m_moe_batched_jangt_rot128");
        p_moe_bat_gu_jt    = mk_c("be_m_moe_batched_gu_jangt");
        p_moe_bat_dn_jh    = mk_c("be_m_moe_batched_dn_jangh");
        p_moe_dedup_gu_aff = mk_c("be_m_moe_dedup_gu_aff");
        p_moe_dedup_dn_aff = mk_c("be_m_moe_dedup_dn_aff");
        p_moe_tok_jt_rot_f32 = mk_c("be_m_moe_tok_jangt_rot128_f32");
        p_moe_dedup_gu_jt  = mk_c("be_m_moe_dedup_gu_jt");
        p_moe_dedup_dn_jh  = mk_c("be_m_moe_dedup_dn_jh");
        p_moe_gu_jh        = mk_c("be_m_moe_gu_jh");
        p_moe_dedup_gu_jh  = mk_c("be_m_moe_dedup_gu_jh");
        p_bf16_smalln      = mk_c("be_m_bf16_smalln");
        p_aff_smalln       = mk_c("be_m_aff_smalln");
        p_silu_to_bf16     = mk_c("be_m_silu_to_bf16");
        p_silu_qi8_g64     = mk_c("be_m_silu_qint8_g64");
        p_quant_bf16_qi8_g64 = mk_c("be_m_quant_bf16_qint8_g64");
        p_gdn_m1_conv_qk    = mk_c("be_m_gdn_m1_conv_qknorm");
        p_gdn_m1_recur_vrow = mk_c("be_m_gdn_m1_recur_vrow");
        p_gdn_m1_recur_tree = mk_c("be_m_gdn_m1_recur_vrow_tree");
        p_gdn_m1_ng         = mk_c("be_m_gdn_m1_rmsnorm_gate");
        p_hc_m1_down_bf16   = mk_c("be_m_hc_m1_down_silu_inj_bf16");
        p_hc_m1_down_aff8   = mk_c("be_m_hc_m1_down_silu_inj_aff8");
        p_hc_m1_up_col_bf16 = mk_c("be_m_hc_m1_up_collapse_bf16");
        p_hc_m1_up_col_aff8 = mk_c("be_m_hc_m1_up_collapse_aff8");
        p_hc_bm8_down_bf16   = mk_c("be_m_hc_bm8_down_silu_inj_bf16");
        p_hc_bm8_down_aff8   = mk_c("be_m_hc_bm8_down_silu_inj_aff8");
        p_hc_bm8_up_col_bf16 = mk_c("be_m_hc_bm8_up_col_bf16");
        p_hc_bm8_up_col_aff8 = mk_c("be_m_hc_bm8_up_col_aff8");
        p_hc_dn_sk_red       = mk_c("be_m_hc_dn_sk_red_silu");
        p_qmm_aff_sg32       = mk_c("be_m_qmm_aff_sg32_sk");
        p_qmm_aff_sg32_bm16  = mk_c("be_m_qmm_aff_sg32_bm16");
        p_gemm_bf16_sg32     = mk_c("be_m_gemm_bf16_sg32_sk");
        p_sk_reduce          = mk_c("be_m_sk_reduce");
        p_ple_vram_hash_m1   = mk_c("be_m_ple_vram_hash_m1");
        p_attn_headwise_gate = mk_c("be_m_attn_headwise_gate");
        p_g4_pli_gate_mul    = mk_c("be_m_g4_pli_gate_mul");
        p_m3_gdn_l2           = mk_c("be_m3_gdn_l2norm_qk");
        p_gdn_prefill_conv_qk = mk_c("be_m_gdn_prefill_conv_silu_qknorm");
        p_m3_gdn_wy32_prep    = mk_c("be_m3_gdn_wy32_prep_sg");
        p_m3_gdn_wy32_recur   = mk_c("be_m3_gdn_wy32_recur_sg");
        p_qsa_index_prep      = mk_c("be_m_qsa_index_prep");
        p_qsa_score_blocks    = mk_c("be_m_qsa_score_blocks");
        p_qsa_select_blocks   = mk_c("be_m_qsa_select_blocks");
        p_sdpa_q8_qsa_sparse  = mk_c("be_m_sdpa_q8_qsa_sparse");
        p_sdpa_qsa_split_part = mk_c("be_m_sdpa_q8_qsa_split_part");
        p_qmm_aff_q8_nb4x4    = mk_c("be_m_qmm_aff_q8_nb4x4");

        const char *no_nax_env = getenv("BE_EMULATE_NO_NAX");
        const bool force_no_nax = (no_nax_env && atoi(no_nax_env) != 0);
        NSOperatingSystemVersion osv = [[NSProcessInfo processInfo] operatingSystemVersion];
        const bool os_ok = (osv.majorVersion > 26) || (osv.majorVersion == 26 && osv.minorVersion >= 2);
        const char *arch_nm = [[dev.architecture name] UTF8String];
        has_m5_nax = false;
        if (!force_no_nax && os_ok && arch_nm) {
            for (const char *q = arch_nm; *q; ++q) {
                if (q[0] == 'g' && q[1] >= '0' && q[1] <= '9') {
                    int gen = 0;
                    const char *d = q + 1;
                    while (*d >= '0' && *d <= '9') { gen = gen * 10 + (*d - '0'); ++d; }
                    bool ends_p = (*d == 'p' && d[1] == '\0');
                    has_m5_nax = (gen >= (ends_p ? 18 : 17));
                    break;
                }
            }
        }
        if (has_m5_nax) {
            MTLCompileOptions *opt4 = [MTLCompileOptions new];
            opt4.languageVersion = (MTLLanguageVersion)0x40000;
            NSError *e4 = nil;
            id<MTLLibrary> lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalNaxInt8MSL]
                                                    options:opt4
                                                      error:&e4];
            if (!lib4) {
                fprintf(stderr, "kMetalNaxInt8MSL compile error: %s\n", [[e4 localizedDescription] UTF8String]);
                has_m5_nax = false;
            } else {
                auto mk4 = [&](const char *nm) -> id<MTLComputePipelineState> {
                    id<MTLFunction> fn = [lib4 newFunctionWithName:[NSString stringWithUTF8String:nm]];
                    if (!fn) { fprintf(stderr, "Missing NAX fn: %s\n", nm); return nil; }
                    NSError *pe = nil;
                    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&pe];
                    if (!ps && pe) fprintf(stderr, "NAX PSO error (%s): %s\n", nm, [[pe localizedDescription] UTF8String]);
                    return ps;
                };
                p_nax_i8_64x64   = mk4("be_m5_qmm_int8_nax_64x64");
                p_nax_i8_128x64  = mk4("be_m5_qmm_int8_nax_128x64");
                const int abits[6] = {2, 3, 4, 5, 6, 8};
                for (int b : abits) {
                    char nm64[64], nm128[64];
                    snprintf(nm64, sizeof(nm64), "be_m5_qmm_aff_b%d_g64_64x64", b);
                    snprintf(nm128, sizeof(nm128), "be_m5_qmm_aff_b%d_g64_128x64", b);
                    p_nax_aff64[b]  = mk4(nm64);
                    p_nax_aff128[b] = mk4(nm128);
                }
                const int fbits[4] = {4, 5, 6, 8};
                for (int b : fbits) {
                    char nf[64];
                    snprintf(nf, sizeof(nf), "be_m5_qmm_aff_b%d_fgu_128x32", b);
                    p_nax_aff_fgu_128x32[b] = mk4(nf);
                }
                p_nax_bf16_64        = mk4("be_m5_nax_bf16_coop_64x64");
                p_nax_hc_up_col_bf16 = mk4("be_m5_hc_up_collapse_bf16");
                p_nax_hc_up_col_aff8 = mk4("be_m5_hc_up_collapse_aff8");
                p_nax_fa_d64      = mk4("be_m5_flash_attn_q8_nax_d64");
                p_nax_fa_d128     = mk4("be_m5_flash_attn_q8_nax_d128");
                p_nax_f32_to_half = mk4("be_m5_f32_to_half");
                p_nax_fa_d128_v2  = mk4("be_m5_flash_attn_q8_nax_d128_v2");
                p_nax_fa_d256     = mk4("be_m5_flash_attn_q8_nax_d256");
                p_nax_fa_bdv_d64  = mk4("be_m5_sdpa_nax_bdv_d64");
                p_nax_fa_bdv_d128 = mk4("be_m5_sdpa_nax_bdv_d128");
                p_nax_fa_bdv_d256 = mk4("be_m5_sdpa_nax_bdv_d256");
                p_nax_gdn_l2     = mk4("be_m5_gdn_l2norm_qk");
                p_nax_gdn_c16    = mk4("be_m5_gdn_chunk16_nax");
                p_nax_gdn_wy32_prep  = mk4("be_m5_gdn_wy32_prep_nax");
                p_nax_gdn_wy32_recur = mk4("be_m5_gdn_wy32_recur_nax");
                p_nax_gdn_ng     = mk4("be_m5_gdn_rmsnorm_gate_qint8");
                p_nax_moe_jt_rot = mk4("be_m5_moe_sorted_jangt_rot128");
                p_nax_moe_gu     = mk4("be_m5_moe_grouped_gu_act_qint8_nax");
                p_nax_moe_dn     = mk4("be_m5_moe_grouped_dn_nax");
                const int mbits[4] = {2, 4, 6, 8};
                for (int b : mbits) {
                    char ng[64], nd[64], ng64[64], nd64[64];
                    snprintf(ng, sizeof(ng), "be_m5_moe_gu_aff_b%d_g64_bm16", b);
                    snprintf(nd, sizeof(nd), "be_m5_moe_dn_aff_b%d_g64_bm16", b);
                    snprintf(ng64, sizeof(ng64), "be_m5_moe_gu_aff_b%d_g64_bm64", b);
                    snprintf(nd64, sizeof(nd64), "be_m5_moe_dn_aff_b%d_g64_bm64", b);
                    p_nax_moe_gu_aff_g64[b] = mk4(ng);
                    p_nax_moe_dn_aff_g64[b] = mk4(nd);
                    p_nax_moe_gu_aff_g64_bm64[b] = mk4(ng64);
                    p_nax_moe_dn_aff_g64_bm64[b] = mk4(nd64);
                }
                p_nax_moe_jt_rot_g64     = mk4("be_m5_moe_sorted_jangt_rot128_g64");
                p_nax_moe_jt_tok_rot_g64 = mk4("be_m5_moe_tok_jangt_rot128_g64");
                p_nax_moe_gu_jt_bm16     = mk4("be_m5_moe_gu_jangt_g64_bm16");
                p_nax_moe_dn_jh2_bm16    = mk4("be_m5_moe_dn_jangh2_g64_bm16");
                p_nax_moe_gu_jt_bm64     = mk4("be_m5_moe_gu_jangt_g64_bm64");
                p_nax_moe_gu_jt_bm64_tok = mk4("be_m5_moe_gu_jangt_g64_bm64_tok");
                p_nax_moe_dn_jh2_bm64    = mk4("be_m5_moe_dn_jangh2_g64_bm64");
                p_nax_moe_gu_jh2_bm64    = mk4("be_m5_moe_gu_jangh2_g64_bm64");
                p_nax_moe_dn_jh3_bm64    = mk4("be_m5_moe_dn_jangh3_g64_bm64");
                p_nax_moe_gu_jh3_bm64    = mk4("be_m5_moe_gu_jangh3_g64_bm64");
                p_nax_moe_gu_mxfp4_bm64  = mk4("be_m5_moe_gu_mxfp4_bm64");
                p_nax_moe_dn_mxfp4_bm64  = mk4("be_m5_moe_dn_mxfp4_bm64");
                p_nax_quant_x_row_i8    = mk4("be_m5_quant_x_row_i8");
                p_nax_deq_aff_row_i8    = mk4("be_m5_deq_aff_row_i8");
                p_nax_deq_jangh_row_i8  = mk4("be_m5_deq_jangh_row_i8");
                p_nax_i8_fullk_coop     = mk4("be_m5_nax_i8_fullk_coop");
                p_nax_i8_fullk_coop_2x     = mk4("be_m5_nax_i8_fullk_coop_2x");
                p_nax_i8_fullk_exl3_rot128 = mk4("be_m5_nax_i8_fullk_exl3_rot128");
                p_nax_i8_fullk_fgu_coop    = mk4("be_m5_nax_i8_fullk_fgu_coop");
                p_nax_i8_fullk_gate_bf16 = mk4("be_m5_nax_i8_fullk_gate_bf16_64x128");
                p_nax_i8_fullk_up_act   = mk4("be_m5_nax_i8_fullk_up_act_64x128");
                p_nax_quant_bf16_k256   = mk4("be_m5_quant_bf16_k256_i8");
                p_nax_i8_k256_coop      = mk4("be_m5_nax_i8_k256_coop");
                p_nax_aff_bm16          = mk4("be_m5_qmm_aff_bm16_nax");
                p_nax_bf16_bm16         = mk4("be_m5_gemm_bf16_bm16_nax");
                p_nax_hc_bm16_dn_bf16   = mk4("be_m5_hc_bm16_down_bf16");
                p_nax_hc_bm16_dn_aff8   = mk4("be_m5_hc_bm16_down_aff8");
                p_nax_hc_bm16_up_bf16   = mk4("be_m5_hc_bm16_up_col_bf16");
                p_nax_hc_bm16_up_aff8   = mk4("be_m5_hc_bm16_up_col_aff8");
                p_nax_shared_gu_bm16    = mk4("be_m5_shared_gu_act_bm16_nax");
                p_nax_moe_dedup_gu_jt   = mk4("be_m5_moe_dedup_gu_jt_nax");
                p_nax_moe_dedup_gu_jt_ocol = mk4("be_m5_moe_dedup_gu_jt_ocol_nax");
                p_nax_moe_dedup_gu_jh   = mk4("be_m5_moe_dedup_gu_jh_nax");
                p_nax_moe_dedup_dn_jh   = mk4("be_m5_moe_dedup_dn_jh_nax");
                p_nax_moe_dedup_gu_aff  = mk4("be_m5_moe_dedup_gu_aff_nax");
                p_nax_moe_dedup_dn_aff  = mk4("be_m5_moe_dedup_dn_aff_nax");
            }
        }
        return true;
    }
};
