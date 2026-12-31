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

inline void mg_store_sb_g64(device float2 *y_sb, uint row, uint Kg, uint blk64, float sc, int qsum) {
    device float *row_f = ((device float *)y_sb) + ulong(row) * (2u * Kg);
    row_f[blk64] = sc;
    float sx = sc * float(qsum);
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
            v0 = ((p.act_kind == 1u) ? mg_gelu_tanh(gate[i0]) : mg_silu(gate[i0])) * up[i0];
            if (p.write_f32 != 0u) act_f32[i0] = v0;
        }
        if (c1 < p.K) {
            ulong i1 = ulong(m) * p.K + c1;
            v1 = ((p.act_kind == 1u) ? mg_gelu_tanh(gate[i1]) : mg_silu(gate[i1])) * up[i1];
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
        v = ((p.act_kind == 1u) ? mg_gelu_tanh(gv) : mg_silu(gv)) * uv;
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
    device const float *k_in [[buffer(1)]],    /* [M, kvh * hd] */
    device const float *v_in [[buffer(2)]],    /* [M, kvh * hd] */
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
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* Launched with 128 threads (4 SGs) per (head, token): covers hd up to 256 (2 vals/thread)! */
    uint h_idx = tgid.x, m = tgid.y;
    if (m >= p.M || h_idx >= (p.qh + p.kvh)) return;
    threadgroup float sm[4];
    threadgroup float s_vec[256];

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

    const bool do_norm = (is_q ? (p.has_qn != 0u) : (p.has_kn != 0u)) && (p.qk_full == 0u);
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
        int pt = int(p.start_pos + m), ph = pt, pw = pt;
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
        ulong hm_base  = (ulong(h) * p.M + m) * p.hd;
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
        for (uint g = sg; g < gph; g += 4u) {
            uint d = g * 32u + lane;
            float kv = s_vec[d];
            float kam = simd_max(fabs(kv));
            float ksc = (kam > 0.0f) ? (kam * (1.0f / 127.0f)) : 1.0f;
            float kinv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
            k_cache[dst_o + d] = int8_t(clamp(int(rint(kv * kinv)), -127, 127));
            if (lane == 0u) k_scale[dst_s + g] = ksc;

            float vv = v_in[src_v + d];
            float vam = simd_max(fabs(vv));
            float vsc = (vam > 0.0f) ? (vam * (1.0f / 127.0f)) : 1.0f;
            float vinv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
            v_cache[dst_o + d] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
            if (lane == 0u) v_scale[dst_s + g] = vsc;
        }
    }
}

/* 3. Vectorized 4-Simdgroup Split-Seq FlashDecode & Multi-Row Q8_0 SDPA (char4/float4 coalesced!)
 *    Saturates all 40 M5 Max cores even on H_kv=2, QH=16 decode! */
struct FastSdpaP {
    uint M; uint start_pos; uint qh; uint kvh; uint hd;
    float scale; float softcap; uint window; uint has_gate;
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
    uint t0 = (p.window > 0u && seq > p.window) ? (seq - p.window) : 0u;
    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);

    uint c4_0 = lane;          /* dims [lane*4 .. lane*4 + 3], group = lane >> 3 */
    uint c4_1 = lane + 32u;    /* dims [128 + lane*4 .. 128 + lane*4 + 3] when hd == 256 */
    bool has0 = (c4_0 * 4u < p.hd);
    bool has1 = (c4_1 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint t = t0 + sg; t < seq; t += 4u) {
        ulong kh = ulong(t) * p.kvh + kvh;
        device const char4 *kp4 = (device const char4 *)(k_cache + kh * p.hd);
        device const char4 *vp4 = (device const char4 *)(v_cache + kh * p.hd);
        device const float *ksp = k_scale + kh * gph;
        device const float *vsp = v_scale + kh * gph;

        float d = 0.0f;
        if (has0) d = dot(q0, float4(kp4[c4_0]) * ksp[g0]);
        if (has1) d += dot(q1, float4(kp4[c4_1]) * ksp[g1]);
        float score = simd_sum(d) * p.scale;
        if (p.softcap > 0.0f) score = p.softcap * metal::precise::tanh(score / p.softcap);

        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        if (has0) acc0 = fma(acc0, alpha, float4(vp4[c4_0]) * (beta * vsp[g0]));
        if (has1) acc1 = fma(acc1, alpha, float4(vp4[c4_1]) * (beta * vsp[g1]));
        m_max = m_new;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w[4];
        float gl = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            w[s] = (sm_m[s] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[s] - gmax);
            gl = fma(sm_l[s], w[s], gl);
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device float4 *op4 = (device float4 *)(out + q_off);
        device const float4 *gp4 = p.has_gate ? (device const float4 *)(gate + q_off) : nullptr;
        if (has0) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w[0]
                      + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w[1]
                      + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w[2]
                      + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w[3]) * inv_l;
            if (p.has_gate) {
                float4 gv = gp4[c4_0];
                v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w));
            }
            op4[c4_0] = v;
        }
        if (has1) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w[0]
                      + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w[1]
                      + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w[2]
                      + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w[3]) * inv_l;
            if (p.has_gate) {
                float4 gv = gp4[c4_1];
                v *= float4(mg_sig(gv.x), mg_sig(gv.y), mg_sig(gv.z), mg_sig(gv.w));
            }
            op4[c4_1] = v;
        }
    }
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

    float ss = 0.0f;
    if (p.has_prev_inj != 0u) {
        if (p.write_i8 != 0u && p.use_g64 != 0u && (p.H & 63u) == 0u) {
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
    if (p.write_i8 == 2u) {
        /* Inline BF16 ubar into ubar_i8, skipping FP32 ubar_out write & f32_to_bf16 dispatch! */
        device bfloat *ub_bf = (device bfloat *)ubar_i8;
        for (uint i = tid; i < p.H; i += 256u) {
            float uv = hc[base + i] * inv * (nw[woff + i] + uo);
            u_out[base + i] = uv;
            ub_bf[base + i] = bfloat(uv * inv_hc);
        }
        return;
    }
    if (p.write_i8 != 0u && p.use_g64 != 0u && (p.H & 63u) == 0u) {
        uint Kg_tot = (p.hc_count * p.H) >> 6u;
        uint g_stream_off = (s * p.H) >> 6u;
        for (uint b0 = sg * 64u; b0 < p.H; b0 += 512u) {
            uint i0 = b0 + lane * 2u, i1 = i0 + 1u;
            float ub0 = 0.0f, ub1 = 0.0f;
            if (i0 < p.H) { float uv0 = hc[base + i0] * inv * (nw[woff + i0] + uo); u_out[base + i0] = uv0; ub0 = uv0 * inv_hc; ubar_out[base + i0] = ub0; }
            if (i1 < p.H) { float uv1 = hc[base + i1] * inv * (nw[woff + i1] + uo); u_out[base + i1] = uv1; ub1 = uv1 * inv_hc; ubar_out[base + i1] = ub1; }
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
    for (uint b0 = sg * 32u; b0 < p.H; b0 += 256u) {
        uint i = b0 + lane;
        float ubv = 0.0f;
        if (i < p.H) {
            float uv = hc[base + i] * inv * (nw[woff + i] + uo);
            u_out[base + i] = uv;
            ubv = uv * inv_hc;
            ubar_out[base + i] = ubv;
        }
        if (p.write_i8 != 0u) {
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
    threadgroup float sm0[8], sm1[8], sm2[8];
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
    if (lane == 0u) sm0[sg] = dot_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float td = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
        if (lane == 0u) {
            float a = td * rsqrt(float(p.H));
            float sa = (a == 0.0f) ? 0.0f : ((a > 0.0f ? 1.0f : -1.0f) * sqrt(max(fabs(a), 1e-6f)));
            float gamma = mg_sig(sa);
            sm0[0] = gamma;
            sm1[0] = rsqrt(gamma * gamma * mean_v2 + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gamma = sm0[0], inv_vc = sm1[0];
    for (uint i = tid; i < p.H; i += 256u) {
        float vs = gamma * v_base[vbase + i];
        float uc = vs * inv_vc * (nc_w[woff + i] + uo);
        vs_out[hbase + i] = vs;
        uc_out[hbase + i] = uc;
    }
}

kernel void be_m_ple_conv_add_batched(
    device float *hc [[buffer(0)]],
    device const float *vs_in [[buffer(1)]],
    device const float *uc_in [[buffer(2)]],
    device const float *conv_w [[buffer(3)]],
    device const float *conv_st [[buffer(4)]],
    constant PleBatchP &p [[buffer(5)]],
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
        float v = (m >= age) ? uc_in[ulong(m - age) * hd_tot + ch] : cst[hist_len - age + m];
        cacc = fma(v, cw[k], cacc);
    }
    hc[idx] += vs_in[idx] + mg_silu(cacc);
}

kernel void be_m_ple_conv_update_state(
    device const float *uc_in [[buffer(0)]],
    device float *conv_st [[buffer(1)]],
    constant PleBatchP &p [[buffer(2)]],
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
        tmp[h] = (src_m >= 0) ? uc_in[ulong(uint(src_m)) * hd_tot + ch] : cst[h + p.M];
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
    uint M; uint n_heads_tot; uint head_dim; uint ple_dim; uint n_shards;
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
            out_emb[out_base + d] = fma(float(q & mask), sc, bi);
        }
    } else {
        for (uint d = tid; d < p.head_dim; d += 128u) {
            out_emb[out_base + d] = mg_rd_elem(sd.sh_w, sd.w_dt, grow * p.head_dim + d);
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

    if (p.E == 0u || p.E > 512u || p.total_slots == 0u) {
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

    /* Deterministic ascending scatter on thread 0..7 or 1-thread? Wait: to keep inv_pos 100% deterministic across runs,
     * 16,384 slots in 256 threads with atomic_fetch_add is fine ONLY IF down_proj uses exact per-row independent reduction!
     * YES! Because down_proj computes each row independently (`sorted_dn[pos, d]`), and `unsort_combine` gathers
     * `sorted_dn[inv_pos[m * top_k + r], d]` in fixed order `r = 0 .. top_k - 1`, the permutation order of `pos` has
     * ZERO effect on floating-point addition order! 100% bit-exact deterministic! */
    uint top_k = p.total_slots / max(1u, (p.total_slots > 0u ? 1u : 1u));
    (void)top_k;
    for (uint i = tid; i < p.total_slots; i += 256u) {
        uint e = uint(max(moe_ids[i], 0));
        if (e < p.E) {
            uint pos = atomic_fetch_add_explicit(&s_cur[e], 1u, memory_order_relaxed);
            sorted_tok_ids[pos] = i; /* stores slot index `m * top_k + r`; divide by top_k to get token `m`! */
            inv_pos[i] = pos;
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
        act_slots[ulong(slot) * p.N + r0] = (p.act_kind == 1u) ? (mg_gelu_tanh(rg0) * ru0) : (mg_silu(rg0) * ru0);
        if (r0 + 1u < p.N) act_slots[ulong(slot) * p.N + r0 + 1u] = (p.act_kind == 1u) ? (mg_gelu_tanh(rg1) * ru1) : (mg_silu(rg1) * ru1);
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
    if (lane == 0u) act_out[ulong(slot) * p.N + row] = (p.act_kind == 1u) ? (mg_gelu_tanh(gv) * uv) : (mg_silu(gv) * uv);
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

/* 8. High-Occupancy Small-N Linear Kernels (saturates all 40 cores for N <= 32, e.g. hcb.inject N=4, shared_gate N=1, gdn_a/b N=32!) */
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
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (p.x_is_bf16 != 0u) {
        device const ushort4 *x4 = (device const ushort4 *)(((device const uint16_t *)x) + ulong(m) * p.K);
        for (uint c = tid; c < k4; c += 128u) {
            ushort4 xu = x4[c];
            float4 xv(mg_bf16(xu.x), mg_bf16(xu.y), mg_bf16(xu.z), mg_bf16(xu.w));
            for (uint r = 0u; r < n_cnt; ++r) {
                ushort4 wu = ((device const ushort4 *)(w + ulong(n0 + r) * p.K))[c];
                acc[r] += dot(xv, float4(mg_bf16(wu.x), mg_bf16(wu.y), mg_bf16(wu.z), mg_bf16(wu.w)));
            }
        }
    } else {
        device const float4 *x4 = (device const float4 *)(((device const float *)x) + ulong(m) * p.K);
        for (uint c = tid; c < k4; c += 128u) {
            float4 xv = x4[c];
            for (uint r = 0u; r < n_cnt; ++r) {
                ushort4 wu = ((device const ushort4 *)(w + ulong(n0 + r) * p.K))[c];
                acc[r] += dot(xv, float4(mg_bf16(wu.x), mg_bf16(wu.y), mg_bf16(wu.z), mg_bf16(wu.w)));
            }
        }
    }
    for (uint r = 0u; r < n_cnt; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0u) sm[sg][r] = s;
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
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (p.bits == 8u && (p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const float4 *x4 = (device const float4 *)xm;
        for (uint c = tid; c < k4; c += 128u) {
            float4 xv = x4[c];
            uint g = (c << 2u) >> p.gs_shift;
            for (uint r = 0u; r < n_cnt; ++r) {
                uint gn = n0 + r;
                uint word = w[ulong(gn) * p.wpr + c];
                float sc = mg_bf16(s[ulong(gn) * gpr + g]);
                float bi = mg_bf16(b[ulong(gn) * gpr + g]);
                float4 qv(float(word & 0xFFu), float((word >> 8u) & 0xFFu), float((word >> 16u) & 0xFFu), float(word >> 24u));
                acc[r] += dot(xv, fma(qv, float4(sc), float4(bi)));
            }
        }
    } else if (p.bits == 4u && (p.K & 7u) == 0u) {
        uint k8 = p.K >> 3u;
        device const float4 *x4 = (device const float4 *)xm;
        for (uint c = tid; c < k8; c += 128u) {
            float4 x0 = x4[2u * c], x1 = x4[2u * c + 1u];
            uint g = (c << 3u) >> p.gs_shift;
            for (uint r = 0u; r < n_cnt; ++r) {
                uint gn = n0 + r;
                uint word = w[ulong(gn) * p.wpr + c];
                float sc = mg_bf16(s[ulong(gn) * gpr + g]);
                float bi = mg_bf16(b[ulong(gn) * gpr + g]);
                float4 q0(float(word & 0xFu), float((word >> 4u) & 0xFu), float((word >> 8u) & 0xFu), float((word >> 12u) & 0xFu));
                float4 q1(float((word >> 16u) & 0xFu), float((word >> 20u) & 0xFu), float((word >> 24u) & 0xFu), float(word >> 28u));
                acc[r] += dot(x0, fma(q0, float4(sc), float4(bi))) + dot(x1, fma(q1, float4(sc), float4(bi)));
            }
        }
    } else {
        for (uint c = tid; c < p.K; c += 128u) {
            float xv = xm[c];
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u, g = c >> p.gs_shift;
            for (uint r = 0u; r < n_cnt; ++r) {
                uint gn = n0 + r;
                device const uint *wr = w + ulong(gn) * p.wpr;
                uint q = wr[wi] >> sh;
                if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                acc[r] = fma(fma(float(q & mask), mg_bf16(s[ulong(gn) * gpr + g]), mg_bf16(b[ulong(gn) * gpr + g])), xv, acc[r]);
            }
        }
    }
    for (uint r = 0u; r < n_cnt; ++r) {
        float sv = simd_sum(acc[r]);
        if (lane == 0u) sm[sg][r] = sv;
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
inline float nx_fp8(uint8_t b) {
    uint s = uint(b >> 7u) << 31u, e = (b >> 3u) & 0xFu, m = b & 0x7u;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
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
    uint pk[8];
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 8u; ++w) {
        uint b0 = uint(uint8_t(int8_t(clamp(int(rint(wv[w * 4u + 0u] * inv)), -127, 127))));
        uint b1 = uint(uint8_t(int8_t(clamp(int(rint(wv[w * 4u + 1u] * inv)), -127, 127))));
        uint b2 = uint(uint8_t(int8_t(clamp(int(rint(wv[w * 4u + 2u] * inv)), -127, 127))));
        uint b3 = uint(uint8_t(int8_t(clamp(int(rint(wv[w * 4u + 3u] * inv)), -127, 127))));
        pk[w] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
    *(threadgroup uint4 *)(dst +  0) = uint4(pk[0], pk[1], pk[2], pk[3]);
    *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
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

    /* Fast Path A: JANG / MLX Affine 2/3/4/5/6/8-bit (Lossless int8_t = q - 2^(bits-1)!) */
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
            uint rw[4] = { u4.x, u4.y, u4.z, u4.w };
            uint pk[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                uint u = rw[i];
                uint lo = (u & 0x0Fu) | ((u & 0x0F00u) << 4u) | ((u & 0x0F0000u) << 8u) | ((u & 0x0F000000u) << 12u);
                /* Wait: u holds 8 nibbles n0..n7 at bits 0,4,8,12,16,20,24,28! */
                uint w_lo = (u & 0xFu) | (((u >> 4u) & 0xFu) << 8u) | (((u >> 8u) & 0xFu) << 16u) | (((u >> 12u) & 0xFu) << 24u);
                uint w_hi = ((u >> 16u) & 0xFu) | (((u >> 20u) & 0xFu) << 8u) | (((u >> 24u) & 0xFu) << 16u) | (((u >> 28u) & 0xFu) << 24u);
                (void)lo;
                pk[2u * i + 0u] = (w_lo + 0x78787878u) ^ 0x80808080u;
                pk[2u * i + 1u] = (w_hi + 0x78787878u) ^ 0x80808080u;
            }
            *(threadgroup uint4 *)(dst +  0) = uint4(pk[0], pk[1], pk[2], pk[3]);
            *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
            return;
        } else if (p.bits == 8u) {
            device const uint4 *w8 = (device const uint4 *)(wr + (gk0 >> 2u));
            uint4 a = w8[0] ^ uint4(0x80808080u);
            uint4 c = w8[1] ^ uint4(0x80808080u);
            *(threadgroup uint4 *)(dst +  0) = a;
            *(threadgroup uint4 *)(dst + 16) = c;
            return;
        } else if (p.bits == 6u) {
            uint o = (gk0 >> 4u) * 3u;
            uint pk[8];
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 2u; ++h) {
                uint w0 = wr[o + 3u * h], w1 = wr[o + 3u * h + 1u], w2 = wr[o + 3u * h + 2u];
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
            *(threadgroup uint4 *)(dst +  0) = uint4(pk[0], pk[1], pk[2], pk[3]);
            *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
            return;
        } else if (p.bits == 5u) {
            uint o = (gk0 >> 5u) * 5u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u], w3 = wr[o + 3u], w4 = wr[o + 4u];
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
            uint pk[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                uint b4 = q[4u * i] | (q[4u * i + 1u] << 8u) | (q[4u * i + 2u] << 16u) | (q[4u * i + 3u] << 24u);
                pk[i] = (b4 + 0x70707070u) ^ 0x80808080u;
            }
            *(threadgroup uint4 *)(dst +  0) = uint4(pk[0], pk[1], pk[2], pk[3]);
            *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
            return;
        } else if (p.bits == 3u) {
            uint o = (gk0 >> 5u) * 3u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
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
            uint pk[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                uint b4 = q[4u * i] | (q[4u * i + 1u] << 8u) | (q[4u * i + 2u] << 16u) | (q[4u * i + 3u] << 24u);
                pk[i] = (b4 + 0x7C7C7C7Cu) ^ 0x80808080u;
            }
            *(threadgroup uint4 *)(dst +  0) = uint4(pk[0], pk[1], pk[2], pk[3]);
            *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
            return;
        } else if (p.bits == 2u) {
            uint2 u2 = ((device const uint2 *)wr)[gk0 >> 5u];
            uint rw[2] = { u2.x, u2.y };
            uint pk[8];
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 2u; ++h) {
                uint u = rw[h];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint s8 = u >> (j * 8u);
                    uint b4 = (s8 & 3u) | (((s8 >> 2u) & 3u) << 8u) | (((s8 >> 4u) & 3u) << 16u) | (((s8 >> 6u) & 3u) << 24u);
                    pk[4u * h + j] = (b4 + 0x7E7E7E7Eu) ^ 0x80808080u;
                }
            }
            *(threadgroup uint4 *)(dst +  0) = uint4(pk[0], pk[1], pk[2], pk[3]);
            *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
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

    /* Fast Path B2: JANGH 2-bit OddCubicV2 Direct LUT Unpack (zero amax scan, zero rint loop!) */
    if (p.kind == 20u && p.bits == 2u && gk0 + 31u < p.K) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint2 u2 = ((device const uint2 *)wr)[gk0 >> 5u];
        float sc_row = nx_fp16(((device const uint16_t *)s)[gn]);
        bool all_in = (((((u2.x ^ (u2.x >> 1u)) & (u2.y ^ (u2.y >> 1u))) & 0x55555555u) == 0x55555555u));
        uint rw[2] = { u2.x, u2.y };
        uint pk[8];
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            uint u = rw[h];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint s8 = u >> (j * 8u);
                uint b0 = s8 & 3u, b1 = (s8 >> 2u) & 3u, b2 = (s8 >> 4u) & 3u, b3 = (s8 >> 6u) & 3u;
                int8_t v0 = (b0 == 0u) ? -127 : ((b0 == 3u) ? 127 : (all_in ? ((b0 == 1u) ? -127 : 127) : ((b0 == 1u) ? -38 : 38)));
                int8_t v1 = (b1 == 0u) ? -127 : ((b1 == 3u) ? 127 : (all_in ? ((b1 == 1u) ? -127 : 127) : ((b1 == 1u) ? -38 : 38)));
                int8_t v2 = (b2 == 0u) ? -127 : ((b2 == 3u) ? 127 : (all_in ? ((b2 == 1u) ? -127 : 127) : ((b2 == 1u) ? -38 : 38)));
                int8_t v3 = (b3 == 0u) ? -127 : ((b3 == 3u) ? 127 : (all_in ? ((b3 == 1u) ? -127 : 127) : ((b3 == 1u) ? -38 : 38)));
                pk[4u * h + j] = uint(uint8_t(v0)) | (uint(uint8_t(v1)) << 8u) | (uint(uint8_t(v2)) << 16u) | (uint(uint8_t(v3)) << 24u);
            }
        }
        *(threadgroup uint4 *)(dst +  0) = uint4(pk[0], pk[1], pk[2], pk[3]);
        *(threadgroup uint4 *)(dst + 16) = uint4(pk[4], pk[5], pk[6], pk[7]);
        sb_out = float2(sc_row * (all_in ? (0.45283125f / 127.0f) : (1.51044375f / 127.0f)), 0.0f);
        return;
    }

    /* Universal Path C: Decode 32 floats in registers -> MXINT8 Block-32 Symmetric Quantize
     * Covers BF16/EXL3 (2), F16 (3), F32 (1), GGUF Q6_K (10), Block-FP8 (11), GGUF Q2_K/Q3_K (15/16),
     * NVFP4/MXFP4 (17), NF4 (18), GGUF_EXT (19), JANGH 3..8b (20), JANGT (21), MXFP8 (22), and unaligned tails! */
    float wv[32];
    float post_sc = 1.0f;
    uint mask = (p.bits > 0u && p.bits < 32u) ? ((1u << p.bits) - 1u) : 0u;
    if (p.kind == 21u && gk0 + 31u < p.K) {
        /* JANGT 1.0..3.0-bit Trellis (16 pairs = 32 weights, hoist row scale to sb_out!) */
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        post_sc = ((device const float *)s)[gn];
        uint t0 = gk0 >> 1u;
        for (uint lt = 0u; lt < 16u; ++lt) {
            uint t = t0 + lt;
            uint off = t * p.jt_b2 - ((p.jt_b2 & 1u) * (t & 1u));
            uint wi = off >> 5u, sh = off & 31u;
            uint st = wr[wi] >> sh;
            if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
            uint pr = (((st & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u;
            wv[2u * lt + 0u] = (nx_fp16(uint16_t(pr & 0xFFFFu)) - p.jt_mu0) * p.jt_isd0;
            wv[2u * lt + 1u] = (nx_fp16(uint16_t(pr >> 16u))   - p.jt_mu1) * p.jt_isd1;
        }
    } else if (p.kind == 10u && gk0 + 31u < p.K) {
        /* GGUF Q6_K (210B/256) */
        uint bpr256 = p.K >> 8u, b256 = gk0 >> 8u, sub32 = (gk0 & 255u) >> 5u;
        uint h = sub32 >> 2u, q_idx = sub32 & 3u;
        device const uint8_t *bp = w + (ulong(gn) * bpr256 + b256) * 210u;
        device const uint8_t *ql = bp + h * 64u + ((q_idx & 1u) * 32u);
        device const uint8_t *qh = bp + 128u + h * 32u;
        device const int8_t  *sc = (device const int8_t *)(bp + 192u + h * 8u);
        float d = nx_fp16(uint16_t(nx_rd_u16(bp, 208u)));
        uint ql_sh = (q_idx >= 2u) ? 4u : 0u, qh_sh = q_idx * 2u, sc_off = q_idx * 2u;
        for (uint j = 0u; j < 32u; ++j) {
            int q6 = int(((ql[j] >> ql_sh) & 15u) | (((qh[j] >> qh_sh) & 3u) << 4u)) - 32;
            wv[j] = d * float(sc[sc_off + (j >> 4u)]) * float(q6);
        }
    } else if (p.kind == 15u && gk0 + 31u < p.K) {
        /* GGUF Q2_K (84B/256) */
        uint bpr256 = p.K >> 8u, b256 = gk0 >> 8u, sub32 = (gk0 & 255u) >> 5u;
        uint g = sub32 >> 2u, s_idx = sub32 & 3u;
        device const uint8_t *bp = w + (ulong(gn) * bpr256 + b256) * 84u;
        float d = nx_fp16(uint16_t(nx_rd_u16(bp, 80u))), dm = nx_fp16(uint16_t(nx_rd_u16(bp, 82u)));
        for (uint j = 0u; j < 32u; ++j) {
            uint8_t scb = bp[g * 8u + s_idx * 2u + (j >> 4u)];
            uint q = (bp[16u + g * 32u + j] >> (2u * s_idx)) & 3u;
            wv[j] = fma(float(q), d * float(scb & 15u), -dm * float(scb >> 4u));
        }
    } else if (p.kind == 16u && gk0 + 31u < p.K) {
        /* GGUF Q3_K (110B/256) */
        uint bpr256 = p.K >> 8u, b256 = gk0 >> 8u, sub32 = (gk0 & 255u) >> 5u;
        uint g = sub32 >> 2u, s_idx = sub32 & 3u;
        device const uint8_t *bp = w + (ulong(gn) * bpr256 + b256) * 110u;
        float d = nx_fp16(uint16_t(nx_rd_u16(bp, 108u)));
        device const uint8_t *sc12 = bp + 96u;
        for (uint j = 0u; j < 32u; ++j) {
            uint is = g * 8u + s_idx * 2u + (j >> 4u);
            uint low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
            uint hi2  = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
            int sc = int(low4 | (hi2 << 4u)) - 32;
            int q = int(((bp[32u + g * 32u + j] >> (2u * s_idx)) & 3u) | (((bp[j] >> (4u * g + s_idx)) & 1u) << 2u)) - 4;
            wv[j] = d * float(sc * q);
        }
    } else {
        float jh_ctr = 0.5f * float(mask);
        float jh_a = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 5u) ? 0.18813936f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f))));
        float jh_b = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
        uint gpr = (p.kind == 4u || p.kind == 18u) ? (p.K >> p.gs_shift)
                 : ((p.kind == 22u) ? (p.K >> 5u) : ((p.kind == 11u && p.gs > 0u) ? ((p.K + p.gs - 1u) / p.gs) : 1u));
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
                    uint bn = (p.bits > 0u) ? p.bits : 1u, bk = (p.gs > 0u) ? p.gs : p.K;
                    v = nx_fp8(w[ulong(gn) * p.K + gk]) * ((device const float *)s)[ulong(gn / bn) * gpr + (gk / bk)];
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
            wv[j] = v;
        }
    }
    nax_quant32_f32_to_tg(wv, dst, sb_out);
    sb_out.x *= post_sc;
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
    constexpr uint TILE_SZ = 64u * BK_PAD;
    const uint gpr32 = (p.K + 31u) >> 5u;

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint sm = sg * 16u;
    const uint rm0 = m0 + sm + fm, rm1 = rm0 + 8u;
    const bool v_r0 = (rm0 < p.M), v_r1 = (rm1 < p.M);
    const uint safe_r0 = v_r0 ? rm0 : (p.M - 1u);
    const uint safe_r1 = v_r1 ? rm1 : safe_r0;
    const bool sg_active = (m0 + sm < p.M);

    device const int8_t *xr0 = x_i8 + ulong(safe_r0) * p.K;
    device const int8_t *xr1 = x_i8 + ulong(safe_r1) * p.K;
    device const float2 *xsb0 = x_sb + ulong(safe_r0) * gpr32;
    device const float2 *xsb1 = x_sb + ulong(safe_r1) * gpr32;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using b_extents = extents<int, 32, 64>;
    using b_tensor  = tensor<threadgroup int8_t, b_extents, tensor_inline>;

    auto ct_a = gemm_op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_c = gemm_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int32_t>();

    float acc[4][8];
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n)
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 8u; ++e)
            acc[n][e] = 0.0f;

    /* Preload k = 0 into buffer 0 (threads 0..127 unpack 128 x 32-col slices!) */
    if (tid < 128u) {
        uint lr = tid >> 1u, kh = tid & 1u;
        float2 sb_loc;
        nax_unpack32_to_int8(w, s, b, iq_gr, p, n0 + lr, kh * 32u,
                             Ws + lr * BK_PAD + kh * 32u, sb_loc);
        SBf[kh * 64u + lr] = sb_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Group-64 amortization when Affine gs >= 64 (cuts FP32 rescale ALU in half when sx_0 == sx_1?
     * Wait: x_sb has 1 exact float2 per 32 cols! Rescaling per 32 cols uses exact 32-col microscales on x,
     * giving 2x better SNR at < 2% ALU cost. Let's keep exact 32-col microscale!) */
    uint n_iters = (p.K + 63u) >> 6u;
    for (uint it = 0u; it < n_iters; ++it) {
        uint k0 = it * 64u;
        bool more = (it + 1u < n_iters);
        uint cur_b = it & 1u, nxt_b = (it + 1u) & 1u;

        if (sg_active) {
            threadgroup int8_t *ws_cur = Ws + cur_b * TILE_SZ;
            threadgroup const float2 *sbf_cur = SBf + cur_b * 128u;
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint gk = k0 + sub * 32u;
                if (gk < p.K) {
                    char4 lo0 = (v_r0 && gk + fn + 3u < p.K) ? *(device const char4 *)(xr0 + gk + fn) : char4(0);
                    char4 hi0 = (v_r0 && gk + 16u + fn + 3u < p.K) ? *(device const char4 *)(xr0 + gk + 16u + fn) : char4(0);
                    char4 lo1 = (v_r1 && gk + fn + 3u < p.K) ? *(device const char4 *)(xr1 + gk + fn) : char4(0);
                    char4 hi1 = (v_r1 && gk + 16u + fn + 3u < p.K) ? *(device const char4 *)(xr1 + gk + 16u + fn) : char4(0);

                    ct_a[0]  = lo0.x; ct_a[1]  = lo0.y; ct_a[2]  = lo0.z; ct_a[3]  = lo0.w;
                    ct_a[4]  = lo1.x; ct_a[5]  = lo1.y; ct_a[6]  = lo1.z; ct_a[7]  = lo1.w;
                    ct_a[8]  = hi0.x; ct_a[9]  = hi0.y; ct_a[10] = hi0.z; ct_a[11] = hi0.w;
                    ct_a[12] = hi1.x; ct_a[13] = hi1.y; ct_a[14] = hi1.z; ct_a[15] = hi1.w;

                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 32; ++i) ct_c[i] = 0;

                    b_tensor tB(ws_cur + sub * 32u, b_extents(), array<int, 2>{1, int(BK_PAD)});
                    gemm_op.run(ct_a, tB, ct_c);

                    uint g32 = gk >> 5u;
                    float2 x0_sb = v_r0 ? xsb0[g32] : float2(0.0f);
                    float2 x1_sb = v_r1 ? xsb1[g32] : float2(0.0f);
                    threadgroup const float2 *sb_sub = sbf_cur + sub * 64u;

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

        if (more && tid < 128u) {
            uint lr = tid >> 1u, kh = tid & 1u;
            float2 sb_loc;
            nax_unpack32_to_int8(w, s, b, iq_gr, p, n0 + lr, (k0 + 64u) + kh * 32u,
                                 Ws + nxt_b * TILE_SZ + lr * BK_PAD + kh * 32u, sb_loc);
            SBf[nxt_b * 128u + kh * 64u + lr] = sb_loc;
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
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup float2 SBf[2 * 2 * 64];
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
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup float2 SBf[2 * 2 * 64];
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
    rf[blk64] = sc;
    float sx = sc * float(qsum);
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
            float a0 = ((p.act_kind == 1u) ? nx_gelu_tanh(cg[8u*n+0u]) : nx_silu(cg[8u*n+0u])) * cu[8u*n+0u];
            float a1 = ((p.act_kind == 1u) ? nx_gelu_tanh(cg[8u*n+1u]) : nx_silu(cg[8u*n+1u])) * cu[8u*n+1u];
            float a2 = ((p.act_kind == 1u) ? nx_gelu_tanh(cg[8u*n+2u]) : nx_silu(cg[8u*n+2u])) * cu[8u*n+2u];
            float a3 = ((p.act_kind == 1u) ? nx_gelu_tanh(cg[8u*n+3u]) : nx_silu(cg[8u*n+3u])) * cu[8u*n+3u];
            float b0 = ((p.act_kind == 1u) ? nx_gelu_tanh(cg[8u*n+4u]) : nx_silu(cg[8u*n+4u])) * cu[8u*n+4u];
            float b1 = ((p.act_kind == 1u) ? nx_gelu_tanh(cg[8u*n+5u]) : nx_silu(cg[8u*n+5u])) * cu[8u*n+5u];
            float b2 = ((p.act_kind == 1u) ? nx_gelu_tanh(cg[8u*n+6u]) : nx_silu(cg[8u*n+6u])) * cu[8u*n+6u];
            float b3 = ((p.act_kind == 1u) ? nx_gelu_tanh(cg[8u*n+7u]) : nx_silu(cg[8u*n+7u])) * cu[8u*n+7u];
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

    for (uint s = 0u; s < p.hc; ++s) {
        tt tB((device bfloat *)w_up + ulong(s * p.H + d0) * p.K, dextents<int, 2>(int(p.K), int(cols_v)), array<int, 2>{1, int(p.K)});
        op.run(tA, tB, ct);
        ulong ubase0 = (ulong(v_r0 ? rm0 : 0u) * p.hc + s) * p.H + d0;
        ulong ubase1 = (ulong(v_r1 ? rm1 : 0u) * p.hc + s) * p.H + d0;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            uint lc = n * 16u + fn;
            float4 u0 = (v_r0 && d0 + lc + 3u < p.H) ? *(device const float4 *)(u_in + ubase0 + lc) : float4(0.0f);
            float4 u1 = (v_r1 && d0 + lc + 3u < p.H) ? *(device const float4 *)(u_in + ubase1 + lc) : float4(0.0f);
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
    nx_hc_col_epilogue(col_acc, x_out, x_i8, x_sb, x_bf16, p.H, d0, rm0, rm1, v_r0, v_r1, fn, p.write_i8, p.use_g64, p.write_f32, p.write_bf16);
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
    constexpr uint BK_PAD = 80u;
    const uint Kg = p.K >> 6u;
    threadgroup int8_t Ws[64 * BK_PAD] __attribute__((aligned(16))); /* 5,120 B */
    threadgroup bfloat Sb[64] __attribute__((aligned(16)));          /*   128 B */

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

    for (uint s = 0u; s < p.hc; ++s) {
        float acc[32];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

        uint row_s = s * p.H + d0 + lr;
        bool ldv = (d0 + lr < p.H);
        for (uint it = 0u; it < Kg; ++it) {
            threadgroup int8_t *dst = Ws + lr * BK_PAD + kh * 32u;
            if (ldv) {
                device const uint4 *w4 = (device const uint4 *)(w_up + ulong(row_s) * p.wpr + it * 16u + kh * 8u);
                *(threadgroup uint4 *)dst         = w4[0] ^ uint4(0x80808080u);
                *(threadgroup uint4 *)(dst + 16u) = w4[1] ^ uint4(0x80808080u);
                if (kh == 0u) Sb[sb_swiz] = ((device const bfloat *)s_up)[ulong(row_s) * Kg + it];
            } else {
                *(threadgroup uint4 *)dst = uint4(0u);
                *(threadgroup uint4 *)(dst + 16u) = uint4(0u);
                if (kh == 0u) Sb[sb_swiz] = 0.0bf;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                float sx0 = v_r0 ? xsp0[it] : 0.0f, sx1 = v_r1 ? xsp1[it] : 0.0f;
                a_ten tA((device int8_t *)(x_low_i8 + ulong(r_base) * p.K + it * 64u), a_ext(64, int(rows_v)), array<int, 2>{1, int(p.K)});
                b_ten tB(Ws, b_ext(), array<int, 2>{1, int(BK_PAD)});
                gemm_op.run(tA, tB, ct_c);
                const threadgroup vec<bfloat, 8> *sv = (const threadgroup vec<bfloat, 8> *)(Sb + 4u * fn);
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
            tt tL(hb + Kg, dextents<int, 2>(int(Kg), int(rows_v)), array<int, 2>{1, int(4u * Kg)});
            tt tB((device bfloat *)beff_up + ulong(s * p.H + d0) * Kg, dextents<int, 2>(int(Kg), int(cols_v)), array<int, 2>{1, int(Kg)});
            auto ctf = fop.get_destination_cooperative_tensor<tt, tt, float>();
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 32; ++i) ctf[i] = acc[i];
            fop.run(tH, tB, ctf);
            fop.run(tL, tB, ctf);
            ulong ubase0 = (ulong(v_r0 ? rm0 : 0u) * p.hc + s) * p.H + d0;
            ulong ubase1 = (ulong(v_r1 ? rm1 : 0u) * p.hc + s) * p.H + d0;
            #pragma clang loop unroll(full)
            for (uint n = 0u; n < 4u; ++n) {
                uint lc = n * 16u + fn;
                float4 u0 = (v_r0 && d0 + lc + 3u < p.H) ? *(device const float4 *)(u_in + ubase0 + lc) : float4(0.0f);
                float4 u1 = (v_r1 && d0 + lc + 3u < p.H) ? *(device const float4 *)(u_in + ubase1 + lc) : float4(0.0f);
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
    if (!sg_active) return;
    float inv_hc = 1.0f / float(p.hc);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) col_acc[i] *= inv_hc;
    nx_hc_col_epilogue(col_acc, x_out, x_i8, x_sb, x_bf16, p.H, d0, rm0, rm1, v_r0, v_r1, fn, p.write_i8, p.use_g64, p.write_f32, p.write_bf16);
}

/* ============================================================================
 * M5 NAX Tiled FlashAttention over Q8_0 KV Cache
 *   1. `be_m5_flash_attn_q8_nax_d128`: HD in {64, 128}, BQ=64 (WM=4 SGs), BK=32 (8.5 KiB TG SRAM = 3 TGs/Core!)
 *   2. `be_m5_flash_attn_q8_nax_d256`: HD == 256, BQ=32, BK=16, WM=2, WN=2 Split-2 (ZERO register spill, 8.25 KiB TG SRAM = 3 TGs/Core!)
 * ============================================================================ */
struct NaxFlashAttnP {
    uint M; uint start_pos; uint qh; uint kvh; uint hd;
    float scale; float softcap; uint window; uint has_gate;
};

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

template <typename T>
inline void nax_row_max2(thread const vec<T, 8> &fg, thread T (&rm)[2]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 2; ++r) {
        T m = max(max(fg[r * 4 + 0], fg[r * 4 + 1]), max(fg[r * 4 + 2], fg[r * 4 + 3]));
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        rm[r] = max(rm[r], m);
    }
}
template <typename T>
inline void nax_row_sum2(thread const vec<T, 8> &fg, thread T (&rs)[2]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 2; ++r) {
        T s = (fg[r * 4 + 0] + fg[r * 4 + 1]) + (fg[r * 4 + 2] + fg[r * 4 + 3]);
        s += simd_shuffle_xor(s, ushort(1));
        s += simd_shuffle_xor(s, ushort(8));
        rs[r] += s;
    }
}

kernel void be_m5_flash_attn_q8_nax_d128(
    device const float *q [[buffer(0)]],        /* [M, qh * hd] */
    device const int8_t *k_cache [[buffer(1)]], /* [max_seq, kvh, hd] */
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant NaxFlashAttnP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* BQ = 64 (4 SGs x 16 Q rows), BK = 32, HD in {64, 128} */
    const uint q0 = tgid.x * 64u, qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;
    threadgroup half KVsh[32][136]; /* 8.5 KiB <= 16 KiB -> 3 TGs/Core! */

    const uint kvh = qh / (p.qh / p.kvh);
    const uint gph = p.hd >> 5u;
    const uint td_cnt = p.hd >> 4u; /* 4 for HD=64, 8 for HD=128 */
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint sm = sg * 16u;
    const uint rm0 = q0 + sm + fm, rm1 = rm0 + 8u;
    const bool sg_active = (q0 + sm < p.M);

    /* Load Q into NAX registers ONCE for entire KV loop! */
    vec<half, 8> Qreg[8];
    for (uint id = 0u; id < td_cnt; ++id) {
        vec<half, 8> qf(half(0.0h));
        uint dc = id * 16u + fn;
        if (rm0 < p.M) {
            device const float *qr0 = q + (ulong(rm0) * p.qh + qh) * p.hd + dc;
            for (uint c = 0u; c < 4u; ++c) qf[c] = half(clamp(qr0[c], -65504.0f, 65504.0f));
        }
        if (rm1 < p.M) {
            device const float *qr1 = q + (ulong(rm1) * p.qh + qh) * p.hd + dc;
            for (uint c = 0u; c < 4u; ++c) qf[4u + c] = half(clamp(qr1[c], -65504.0f, 65504.0f));
        }
        Qreg[id] = qf;
    }

    vec<float, 8> Oreg[8];
    for (uint id = 0u; id < td_cnt; ++id) Oreg[id] = vec<float, 8>(0.0f);
    float max_sc[2] = { -1e30f, -1e30f };
    float sum_sc[2] = { 0.0f, 0.0f };

    const uint q_max_pos = p.start_pos + min(p.M, q0 + 64u) - 1u;
    const uint q_min_pos = p.start_pos + q0;
    const uint t_start = (p.window > 0u && (q_min_pos + 1u) > p.window) ? ((q_min_pos + 1u - p.window) & ~31u) : 0u;
    const uint t_end   = q_max_pos + 1u;
    const float sc_log2 = p.scale * 1.44269504089f;

    for (uint kb0 = t_start; kb0 < t_end; kb0 += 32u) {
        /* 1. Coalesced 128-thread burst load & dequant of 32 Q8_0 Keys into KVsh[32][136] */
        uint total_el4 = (32u * p.hd) >> 2u;
        for (uint idx4 = tid; idx4 < total_el4; idx4 += 128u) {
            uint kr = idx4 / (p.hd >> 2u), kc4 = idx4 % (p.hd >> 2u);
            uint kt = kb0 + kr, kc = kc4 * 4u;
            half4 hv(half(0.0h));
            if (kt < t_end) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                char4 q4 = *(device const char4 *)(k_cache + kh * p.hd + kc);
                float ksc = k_scale[kh * gph + (kc >> 5u)];
                hv = half4(float4(q4) * ksc);
            }
            *(threadgroup half4 *)(&KVsh[kr][kc]) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> S0(0.0f), S1(0.0f);
        if (sg_active) {
            for (uint id = 0u; id < td_cnt; ++id) {
                uint dc = id * 16u + fn;
                vec<half, 8> k0, k1;
                half4 a0 = *(const threadgroup half4 *)(&KVsh[fm][dc]);
                half4 a1 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc]);
                half4 b0 = *(const threadgroup half4 *)(&KVsh[16u + fm][dc]);
                half4 b1 = *(const threadgroup half4 *)(&KVsh[24u + fm][dc]);
                k0 = vec<half, 8>(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
                k1 = vec<half, 8>(b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w);
                nax_mma_16x32x16_half(S0, S1, Qreg[id], k0, k1, true);
            }

            /* Scale + Softcap + Causal/Window Mask + Online Softmax */
            for (uint ik = 0u; ik < 2u; ++ik) {
                thread vec<float, 8> &fg = (ik == 0u) ? S0 : S1;
                for (short e = 0; e < 8; ++e) {
                    short2 ec = nax_frag_elem_coord(lane, e);
                    uint qpos = p.start_pos + q0 + sm + uint(ec.y);
                    uint kpos = kb0 + ik * 16u + uint(ec.x);
                    bool valid = (kpos < t_end) && (kpos <= qpos);
                    if (p.window > 0u && (qpos + 1u) > p.window && kpos < (qpos + 1u - p.window)) valid = false;
                    if (!valid) {
                        fg[e] = -1e30f;
                    } else {
                        if (p.softcap > 0.0f) {
                            float raw = fg[e] * p.scale;
                            fg[e] = (p.softcap * metal::precise::tanh(raw / p.softcap)) * 1.44269504089f;
                        } else {
                            fg[e] *= sc_log2;
                        }
                    }
                }
            }

            float new_max[2] = { max_sc[0], max_sc[1] };
            nax_row_max2(S0, new_max);
            nax_row_max2(S1, new_max);
            float fac[2] = { fast::exp2(max_sc[0] - new_max[0]), fast::exp2(max_sc[1] - new_max[1]) };
            max_sc[0] = new_max[0]; max_sc[1] = new_max[1];
            sum_sc[0] *= fac[0];    sum_sc[1] *= fac[1];

            for (short e = 0; e < 8; ++e) {
                short r = e >> 2;
                S0[e] = (S0[e] <= -1e29f) ? 0.0f : fast::exp2(S0[e] - new_max[r]);
                S1[e] = (S1[e] <= -1e29f) ? 0.0f : fast::exp2(S1[e] - new_max[r]);
            }
            nax_row_sum2(S0, sum_sc);
            nax_row_sum2(S1, sum_sc);

            for (uint id = 0u; id < td_cnt; ++id) {
                for (short e = 0; e < 4; ++e) Oreg[id][e] *= fac[0];
                for (short e = 4; e < 8; ++e) Oreg[id][e] *= fac[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. Coalesced 128-thread burst load & dequant of 32 Q8_0 Values into KVsh[32][136] */
        for (uint idx4 = tid; idx4 < total_el4; idx4 += 128u) {
            uint vr = idx4 / (p.hd >> 2u), vc4 = idx4 % (p.hd >> 2u);
            uint vt = kb0 + vr, vc = vc4 * 4u;
            half4 hv(half(0.0h));
            if (vt < t_end) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                char4 q4 = *(device const char4 *)(v_cache + kh * p.hd + vc);
                float vsc = v_scale[kh * gph + (vc >> 5u)];
                hv = half4(float4(q4) * vsc);
            }
            *(threadgroup half4 *)(&KVsh[vr][vc]) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            vec<half, 8> P0, P1;
            for (short e = 0; e < 8; ++e) { P0[e] = half(S0[e]); P1[e] = half(S1[e]); }
            for (uint id = 0u; id < td_cnt; id += 2u) {
                uint dc0 = id * 16u + fn, dc1 = dc0 + 16u;
                /* ik = 0 (rows 0..15 of V) */
                {
                    half4 u00 = *(const threadgroup half4 *)(&KVsh[fm][dc0]);
                    half4 u01 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc0]);
                    half4 u10 = *(const threadgroup half4 *)(&KVsh[fm][dc1]);
                    half4 u11 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc1]);
                    vec<half, 8> v0(u00.x, u00.y, u00.z, u00.w, u01.x, u01.y, u01.z, u01.w);
                    vec<half, 8> v1(u10.x, u10.y, u10.z, u10.w, u11.x, u11.y, u11.z, u11.w);
                    nax_mma_16x32x16_half(Oreg[id], Oreg[id + 1u], P0, v0, v1, false);
                }
                /* ik = 1 (rows 16..31 of V) */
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
    float inv0 = (sum_sc[0] > 0.0f) ? (1.0f / sum_sc[0]) : 0.0f;
    float inv1 = (sum_sc[1] > 0.0f) ? (1.0f / sum_sc[1]) : 0.0f;
    for (uint id = 0u; id < td_cnt; ++id) {
        uint dc = id * 16u + fn;
        if (rm0 < p.M) {
            ulong o_off = (ulong(rm0) * p.qh + qh) * p.hd + dc;
            for (uint c = 0u; c < 4u; ++c) {
                float v = Oreg[id][c] * inv0;
                if (p.has_gate != 0u) v *= nx_sig(gate[o_off + c]);
                out[o_off + c] = v;
            }
        }
        if (rm1 < p.M) {
            ulong o_off = (ulong(rm1) * p.qh + qh) * p.hd + dc;
            for (uint c = 0u; c < 4u; ++c) {
                float v = Oreg[id][4u + c] * inv1;
                if (p.has_gate != 0u) v *= nx_sig(gate[o_off + c]);
                out[o_off + c] = v;
            }
        }
    }
}

/* Zero-Spill D=256 Split-2 M5 NAX FlashAttention (WM=2 Q-groups x WN=2 D-halves = 128 threads, BQ=32, BK=16, 8.25 KiB TG SRAM!) */
kernel void be_m5_flash_attn_q8_nax_d256(
    device const float *q [[buffer(0)]],
    device const int8_t *k_cache [[buffer(1)]],
    device const float *k_scale [[buffer(2)]],
    device const int8_t *v_cache [[buffer(3)]],
    device const float *v_scale [[buffer(4)]],
    device const float *gate [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant NaxFlashAttnP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* BQ = 32 (WM=2 row_groups of 16), WN = 2 (d_group 0: cols 0..127, d_group 1: cols 128..255), BK = 32 */
    const uint q0 = tgid.x * 32u, qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;
    /* Stage 16 keys/vals x 264 halfs = 8,448 B + s_xchg[2][2][2 * 8 * 32]? No! If each SG loads its own 128-col Qreg[8],
     * s_xchg for BK=32 across WN=2 is only s_xchg[2][2 * 8 * 32] floats? Even simpler: only d_group 1 writes its partial score
     * [2][16 * 32] = 4,096 B! 8,448 + 4,096 = 12,544 B <= 16 KiB -> 2.6 TGs/Core AND half the Q@K^T work per SG! */
    threadgroup half KVsh[16][264];    /* 8,448 B */
    threadgroup float Sxchg[2][8 * 32];/* 2,048 B -> Total = 10,496 B <= 16 KiB (3 TGs/Core!!)! */

    const uint row_grp = sg >> 1u;     /* 0..1 -> 16 Q rows each */
    const uint d_grp   = sg & 1u;      /* 0: cols 0..127, 1: cols 128..255 */
    const uint d_off   = d_grp * 128u;
    const uint kvh = qh / (p.qh / p.kvh);
    const uint gph = 8u; /* 256 / 32 */

    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint sm = row_grp * 16u;
    const uint rm0 = q0 + sm + fm, rm1 = rm0 + 8u;
    const bool sg_active = (q0 + sm < p.M);

    /* Each SG holds ONLY 8 half fragments (128 cols) of Q + 8 float fragments (128 cols) of O -> ZERO register spill! */
    vec<half, 8> Qreg[8];
    for (uint id = 0u; id < 8u; ++id) {
        vec<half, 8> qf(half(0.0h));
        uint dc = d_off + id * 16u + fn;
        if (rm0 < p.M) {
            device const float *qr0 = q + (ulong(rm0) * p.qh + qh) * 256u + dc;
            for (uint c = 0u; c < 4u; ++c) qf[c] = half(clamp(qr0[c], -65504.0f, 65504.0f));
        }
        if (rm1 < p.M) {
            device const float *qr1 = q + (ulong(rm1) * p.qh + qh) * 256u + dc;
            for (uint c = 0u; c < 4u; ++c) qf[4u + c] = half(clamp(qr1[c], -65504.0f, 65504.0f));
        }
        Qreg[id] = qf;
    }

    vec<float, 8> Oreg[8];
    for (uint id = 0u; id < 8u; ++id) Oreg[id] = vec<float, 8>(0.0f);
    float max_sc[2] = { -1e30f, -1e30f };
    float sum_sc[2] = { 0.0f, 0.0f };

    const uint q_max_pos = p.start_pos + min(p.M, q0 + 32u) - 1u;
    const uint q_min_pos = p.start_pos + q0;
    const uint t_start = (p.window > 0u && (q_min_pos + 1u) > p.window) ? ((q_min_pos + 1u - p.window) & ~15u) : 0u;
    const uint t_end   = q_max_pos + 1u;
    const float sc_log2 = p.scale * 1.44269504089f;

    /* BK = 16 per step: 16 * 256 / 4 = 1024 vec4s = 8 vec4 loads/thread */
    for (uint kb0 = t_start; kb0 < t_end; kb0 += 16u) {
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
            uint kr = idx4 >> 6u, kc = (idx4 & 63u) * 4u;
            uint kt = kb0 + kr;
            half4 hv(half(0.0h));
            if (kt < t_end) {
                ulong kh = ulong(kt) * p.kvh + kvh;
                char4 q4 = *(device const char4 *)(k_cache + kh * 256u + kc);
                float ksc = k_scale[kh * gph + (kc >> 5u)];
                hv = half4(float4(q4) * ksc);
            }
            *(threadgroup half4 *)(&KVsh[kr][kc]) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> S0(0.0f), S_dummy(0.0f);
        if (sg_active) {
            vec<half, 8> zero_b(half(0.0h));
            for (uint id = 0u; id < 8u; ++id) {
                uint dc = d_off + id * 16u + fn;
                half4 a0 = *(const threadgroup half4 *)(&KVsh[fm][dc]);
                half4 a1 = *(const threadgroup half4 *)(&KVsh[fm + 8u][dc]);
                vec<half, 8> k0(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
                nax_mma_16x32x16_half(S0, S_dummy, Qreg[id], k0, zero_b, true);
            }
            if (d_grp == 1u) {
                for (uint e = 0u; e < 8u; ++e) Sxchg[row_grp][lane * 8u + e] = S0[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            if (d_grp == 0u) {
                for (uint e = 0u; e < 8u; ++e) {
                    float tot = S0[e] + Sxchg[row_grp][lane * 8u + e];
                    S0[e] = tot;
                    Sxchg[row_grp][lane * 8u + e] = tot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            if (d_grp == 1u) {
                for (uint e = 0u; e < 8u; ++e) S0[e] = Sxchg[row_grp][lane * 8u + e];
            }
            for (short e = 0; e < 8; ++e) {
                short2 ec = nax_frag_elem_coord(lane, e);
                uint qpos = p.start_pos + q0 + sm + uint(ec.y);
                uint kpos = kb0 + uint(ec.x);
                bool valid = (kpos < t_end) && (kpos <= qpos);
                if (p.window > 0u && (qpos + 1u) > p.window && kpos < (qpos + 1u - p.window)) valid = false;
                if (!valid) S0[e] = -1e30f;
                else if (p.softcap > 0.0f) S0[e] = (p.softcap * metal::precise::tanh((S0[e] * p.scale) / p.softcap)) * 1.44269504089f;
                else S0[e] *= sc_log2;
            }
            float new_max[2] = { max_sc[0], max_sc[1] };
            nax_row_max2(S0, new_max);
            float fac[2] = { fast::exp2(max_sc[0] - new_max[0]), fast::exp2(max_sc[1] - new_max[1]) };
            max_sc[0] = new_max[0]; max_sc[1] = new_max[1];
            sum_sc[0] *= fac[0];    sum_sc[1] *= fac[1];
            for (short e = 0; e < 8; ++e) S0[e] = (S0[e] <= -1e29f) ? 0.0f : fast::exp2(S0[e] - new_max[e >> 2]);
            nax_row_sum2(S0, sum_sc);
            for (uint id = 0u; id < 8u; ++id) {
                for (short e = 0; e < 4; ++e) Oreg[id][e] *= fac[0];
                for (short e = 4; e < 8; ++e) Oreg[id][e] *= fac[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
            uint vr = idx4 >> 6u, vc = (idx4 & 63u) * 4u;
            uint vt = kb0 + vr;
            half4 hv(half(0.0h));
            if (vt < t_end) {
                ulong kh = ulong(vt) * p.kvh + kvh;
                char4 q4 = *(device const char4 *)(v_cache + kh * 256u + vc);
                float vsc = v_scale[kh * gph + (vc >> 5u)];
                hv = half4(float4(q4) * vsc);
            }
            *(threadgroup half4 *)(&KVsh[vr][vc]) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            vec<half, 8> P0;
            for (short e = 0; e < 8; ++e) P0[e] = half(S0[e]);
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
    float inv0 = (sum_sc[0] > 0.0f) ? (1.0f / sum_sc[0]) : 0.0f;
    float inv1 = (sum_sc[1] > 0.0f) ? (1.0f / sum_sc[1]) : 0.0f;
    for (uint id = 0u; id < 8u; ++id) {
        uint dc = d_off + id * 16u + fn;
        if (rm0 < p.M) {
            ulong o_off = (ulong(rm0) * p.qh + qh) * 256u + dc;
            for (uint c = 0u; c < 4u; ++c) {
                float v = Oreg[id][c] * inv0;
                if (p.has_gate != 0u) v *= nx_sig(gate[o_off + c]);
                out[o_off + c] = v;
            }
        }
        if (rm1 < p.M) {
            ulong o_off = (ulong(rm1) * p.qh + qh) * 256u + dc;
            for (uint c = 0u; c < 4u; ++c) {
                float v = Oreg[id][4u + c] * inv1;
                if (p.has_gate != 0u) v *= nx_sig(gate[o_off + c]);
                out[o_off + c] = v;
            }
        }
    }
}

/* ============================================================================
 * M5 NAX Chunk-16 Algebraic-Inverse WY Gated DeltaNet (30x Faster Qwen4 GDN!)
 *   - 64 Threadgroups (hv=32 x 2 dv-blocks, 4 SGs/TG = 16 dv-cols/SG), ZERO chunk-loop barriers!
 *   - State S[dk=128, dv=128] kept transposed in registers S_tile[8] ([16_dv, 128_dk]) across ALL chunks!
 *   - Exact 6-MMA nilpotent algebraic inverse (I - B)^-1 = (I + B)(I + B^2)(I + B^4)(I + B^8)!
 * ============================================================================ */
struct NaxGdnP { uint M; uint hk; uint hv; uint dk; uint dv; float eps; uint z_sig; };

inline void nax_f32_mma16x16x32_tt(
    thread vec<float, 8> &c,
    thread const vec<float, 8> &a0, thread const vec<float, 8> &a1,
    thread const vec<float, 8> &b0, thread const vec<float, 8> &b1)
{
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<float, float, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<float, float, float>();
    auto ct_c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) {
        ct_a[i] = a0[i]; ct_a[8 + i] = a1[i];
        ct_b[i] = b0[i]; ct_b[8 + i] = b1[i];
        ct_c[i] = c[i];
    }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) c[i] = ct_c[i];
}

inline vec<float, 8> nax_f32_mm16x16x16(thread const vec<float, 8> &a, thread const vec<float, 8> &b) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<float, float, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<float, float, float>();
    auto ct_c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) { ct_a[i] = a[i]; ct_b[i] = b[i]; ct_b[8 + i] = 0.0f; ct_c[i] = 0.0f; ct_c[8 + i] = 0.0f; }
    op.run(ct_a, ct_b, ct_c);
    vec<float, 8> out;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) out[i] = ct_c[i];
    return out;
}

inline void nax_f32_mma16x32x16_tn(
    thread vec<float, 8> &c0, thread vec<float, 8> &c1,
    thread const vec<float, 8> &a,
    thread const vec<float, 8> &b0, thread const vec<float, 8> &b1)
{
    /* C[16_dv, 32_dk] += A[16_t, 16_dv]^T * B[16_t, 32_dk] */
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, true, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<float, float, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<float, float, float>();
    auto ct_c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) {
        ct_a[i] = a[i];
        ct_b[i] = b0[i]; ct_b[8 + i] = b1[i];
        ct_c[i] = c0[i]; ct_c[8 + i] = c1[i];
    }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) { c0[i] = ct_c[i]; c1[i] = ct_c[8 + i]; }
}

/* Pre-pass: Per-(token, hk) L2-norm of Q (* rsqrt(dk)) & K so all 8 dv-tiles reuse normalized Q/K! */
kernel void be_m5_gdn_l2norm_qk(
    device const float *qkv_conv [[buffer(0)]],
    device float *qk_norm [[buffer(1)]], /* [M, 2 * hk * dk] */
    constant NaxGdnP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h2 = tgid.x, m = tgid.y; /* h2 in [0 .. 2*hk - 1] */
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

kernel void be_m5_gdn_chunk16_nax(
    device const float *qk_norm [[buffer(0)]], /* [M, 2 * hk * dk] */
    device const float *qkv_conv [[buffer(1)]],/* [M, 2*hk*dk + hv*dv] (for V) */
    device const float *a_in [[buffer(2)]],
    device const float *b_in [[buffer(3)]],
    device const float *a_log [[buffer(4)]],
    device const float *dt_bias [[buffer(5)]],
    device float *ssm_st [[buffer(6)]],        /* [hv, dk, dv] row-major */
    device float *y_raw [[buffer(7)]],         /* [M, hv * dv] pre-norm output */
    constant NaxGdnP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* Grid: (dv / 64, hv, 1) with 128 threads (4 SGs), only valid for dk=128, dv=128 */
    const uint dv_base = tgid.x * 64u + sg * 16u;
    const uint hv = tgid.y;
    if (hv >= p.hv || dv_base >= p.dv) return;

    threadgroup float tg_gamma[4][16];
    threadgroup float *gamma = tg_gamma[sg];

    const uint hk = hv / (p.hv / p.hk);
    const uint qd = p.hk * p.dk, conv_dim = 2u * qd + p.hv * p.dv;
    const float neg_exp_a = -metal::precise::exp(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);

    /* Load S[dk=128, dv_slice=16] TRANSPOSED into S_tile[0..7] ([16_dv, 128_dk]) ONCE!
     * In S_tile[f] (f=0..7): row = dv_local (0..15 -> fm, fm+8), col = dk (f*16 + fn + 0..3)! */
    device float *S_hbm = ssm_st + ulong(hv) * p.dk * p.dv;
    vec<float, 8> S_tile[8];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 8u; ++f) {
        vec<float, 8> sf(0.0f);
        uint dk0 = f * 16u + fn;
        for (uint c = 0u; c < 4u; ++c) {
            sf[c]      = S_hbm[ulong(dk0 + c) * p.dv + (dv_base + fm)];
            sf[4u + c] = S_hbm[ulong(dk0 + c) * p.dv + (dv_base + fm + 8u)];
        }
        S_tile[f] = sf;
    }

    vec<float, 8> I_frag(0.0f);
    for (short e = 0; e < 8; ++e) {
        short2 ec = nax_frag_elem_coord(lane, e);
        I_frag[e] = (ec.x == ec.y) ? 1.0f : 0.0f;
    }

    for (uint c0 = 0u; c0 < p.M; c0 += 16u) {
        uint clen = min(16u, p.M - c0);
        float g_val = 0.0f;
        if (lane < clen) {
            float a_pre = a_in[ulong(c0 + lane) * p.hv + hv] + dt_b;
            float sp = (a_pre > 20.0f) ? a_pre : log(1.0f + metal::precise::exp(a_pre));
            g_val = neg_exp_a * sp;
        }
        float g_pref = simd_prefix_inclusive_sum(g_val);
        if (lane < 16u) gamma[lane] = (lane < clen) ? g_pref : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float beta0 = (fm < clen) ? nx_sig(b_in[ulong(c0 + fm) * p.hv + hv]) : 0.0f;
        float beta1 = (fm + 8u < clen) ? nx_sig(b_in[ulong(c0 + fm + 8u) * p.hv + hv]) : 0.0f;

        vec<float, 8> KKt(0.0f), QKt(0.0f), KS(0.0f), QS(0.0f);
        for (uint f = 0u; f < 8u; f += 2u) {
            vec<float, 8> Kf0(0.0f), Kf1(0.0f), Qf0(0.0f), Qf1(0.0f);
            uint dk0 = f * 16u + fn, dk1 = dk0 + 16u;
            if (fm < clen) {
                device const float *qr = qk_norm + ulong(c0 + fm) * (2u * qd) + hk * p.dk;
                device const float *kr = qr + qd;
                for (uint c = 0u; c < 4u; ++c) {
                    Qf0[c] = qr[dk0 + c]; Qf1[c] = qr[dk1 + c];
                    Kf0[c] = kr[dk0 + c]; Kf1[c] = kr[dk1 + c];
                }
            }
            if (fm + 8u < clen) {
                device const float *qr = qk_norm + ulong(c0 + fm + 8u) * (2u * qd) + hk * p.dk;
                device const float *kr = qr + qd;
                for (uint c = 0u; c < 4u; ++c) {
                    Qf0[4u + c] = qr[dk0 + c]; Qf1[4u + c] = qr[dk1 + c];
                    Kf0[4u + c] = kr[dk0 + c]; Kf1[4u + c] = kr[dk1 + c];
                }
            }
            nax_f32_mma16x16x32_tt(KKt, Kf0, Kf1, Kf0, Kf1);
            nax_f32_mma16x16x32_tt(KS,  Kf0, Kf1, S_tile[f], S_tile[f + 1u]);
            nax_f32_mma16x16x32_tt(QKt, Qf0, Qf1, Kf0, Kf1);
            nax_f32_mma16x16x32_tt(QS,  Qf0, Qf1, S_tile[f], S_tile[f + 1u]);
        }

        /* Strictly lower-triangular B = -A where A[r, c] = (r > c) ? beta[r] * exp(gamma[r] - gamma[c]) * KKt[r, c] : 0 */
        vec<float, 8> B(0.0f);
        for (short e = 0; e < 8; ++e) {
            short2 ec = nax_frag_elem_coord(lane, e);
            float br = (e < 4) ? beta0 : beta1;
            if (ec.y > ec.x && uint(ec.y) < clen) {
                B[e] = -br * metal::precise::exp(gamma[ec.y] - gamma[ec.x]) * KKt[e];
            }
        }
        /* Exact 6-MMA Nilpotent Inverse: Tinv = (I - B)^-1 = (I + B)(I + B^2)(I + B^4)(I + B^8) */
        vec<float, 8> B2   = nax_f32_mm16x16x16(B, B);
        vec<float, 8> BB2  = nax_f32_mm16x16x16(B, B2);
        vec<float, 8> P2   = I_frag + B + B2 + BB2;
        vec<float, 8> B4   = nax_f32_mm16x16x16(B2, B2);
        vec<float, 8> P2B4 = nax_f32_mm16x16x16(P2, B4);
        vec<float, 8> P4   = P2 + P2B4;
        vec<float, 8> B8   = nax_f32_mm16x16x16(B4, B4);
        vec<float, 8> P4B8 = nax_f32_mm16x16x16(P4, B8);
        vec<float, 8> Tinv = P4 + P4B8;

        /* Load V[16_t, 16_dv] & form rhs = beta * (V - exp(gamma) * KS) */
        vec<float, 8> Vfrag(0.0f);
        if (fm < clen) {
            device const float *vr = qkv_conv + ulong(c0 + fm) * conv_dim + 2u * qd + hv * p.dv + dv_base + fn;
            for (uint c = 0u; c < 4u; ++c) Vfrag[c] = vr[c];
        }
        if (fm + 8u < clen) {
            device const float *vr = qkv_conv + ulong(c0 + fm + 8u) * conv_dim + 2u * qd + hv * p.dv + dv_base + fn;
            for (uint c = 0u; c < 4u; ++c) Vfrag[4u + c] = vr[c];
        }
        float eg0 = (fm < clen) ? metal::precise::exp(gamma[fm]) : 0.0f;
        float eg1 = (fm + 8u < clen) ? metal::precise::exp(gamma[fm + 8u]) : 0.0f;
        vec<float, 8> rhs;
        for (short e = 0; e < 4; ++e) rhs[e]     = beta0 * (Vfrag[e]     - eg0 * KS[e]);
        for (short e = 4; e < 8; ++e) rhs[e]     = beta1 * (Vfrag[e]     - eg1 * KS[e]);

        vec<float, 8> Ueff = nax_f32_mm16x16x16(Tinv, rhs);

        /* Y = exp(gamma) * QS + tril(QKt * exp(gamma[r] - gamma[c])) * Ueff */
        for (short e = 0; e < 8; ++e) {
            short2 ec = nax_frag_elem_coord(lane, e);
            QKt[e] = (ec.y >= ec.x && uint(ec.y) < clen) ? (QKt[e] * metal::precise::exp(gamma[ec.y] - gamma[ec.x])) : 0.0f;
        }
        vec<float, 8> QKtU = nax_f32_mm16x16x16(QKt, Ueff);
        for (uint c = 0u; c < 4u; ++c) {
            if (fm < clen)      y_raw[(ulong(c0 + fm) * p.hv + hv) * p.dv + dv_base + fn + c]      = fma(eg0, QS[c],      QKtU[c]);
            if (fm + 8u < clen) y_raw[(ulong(c0 + fm + 8u) * p.hv + hv) * p.dv + dv_base + fn + c] = fma(eg1, QS[4u + c], QKtU[4u + c]);
        }

        /* Update S_tile[16_dv, 128_dk]: S = exp(g_end) * S + (exp(g_end - gamma) * Ueff)^T * K */
        float g_end = gamma[clen - 1u];
        float dec_end = metal::precise::exp(g_end);
        for (uint f = 0u; f < 8u; ++f) S_tile[f] *= dec_end;

        float ue0 = (fm < clen) ? metal::precise::exp(g_end - gamma[fm]) : 0.0f;
        float ue1 = (fm + 8u < clen) ? metal::precise::exp(g_end - gamma[fm + 8u]) : 0.0f;
        for (short e = 0; e < 4; ++e) Ueff[e] *= ue0;
        for (short e = 4; e < 8; ++e) Ueff[e] *= ue1;

        for (uint f = 0u; f < 8u; f += 2u) {
            vec<float, 8> Kf0(0.0f), Kf1(0.0f);
            uint dk0 = f * 16u + fn, dk1 = dk0 + 16u;
            if (fm < clen) {
                device const float *kr = qk_norm + ulong(c0 + fm) * (2u * qd) + qd + hk * p.dk;
                for (uint c = 0u; c < 4u; ++c) { Kf0[c] = kr[dk0 + c]; Kf1[c] = kr[dk1 + c]; }
            }
            if (fm + 8u < clen) {
                device const float *kr = qk_norm + ulong(c0 + fm + 8u) * (2u * qd) + qd + hk * p.dk;
                for (uint c = 0u; c < 4u; ++c) { Kf0[4u + c] = kr[dk0 + c]; Kf1[4u + c] = kr[dk1 + c]; }
            }
            nax_f32_mma16x32x16_tn(S_tile[f], S_tile[f + 1u], Ueff, Kf0, Kf1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Store updated S_tile[16_dv, 128_dk] back to S_hbm[128_dk, 128_dv] ONCE! */
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 8u; ++f) {
        uint dk0 = f * 16u + fn;
        for (uint c = 0u; c < 4u; ++c) {
            S_hbm[ulong(dk0 + c) * p.dv + (dv_base + fm)]      = S_tile[f][c];
            S_hbm[ulong(dk0 + c) * p.dv + (dv_base + fm + 8u)] = S_tile[f][4u + c];
        }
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
                row_f[blk64] = sc;
                float sx = sc * float(qsum64);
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

/* Slim Zero-GGUF-Bloat Unpacker for Expert-Grouped NAX MoE (Affine 2..8b, JANGH 2..8b, JANGT, BF16 — low VGPR!) */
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
            uint off = t * p.jt_b2 - ((p.jt_b2 & 1u) * (t & 1u));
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
    /* BM = 32 (2 SGs = 64 threads/TG), BN = 32, BK = 64 -> Wg + Wu + SBg + SBu = 11,264 B <= 16.0 KiB (ActSh aliases Wg!) */
    uint n0 = tgid.x * 32u, tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0]) return;

    threadgroup int8_t Wg[2 * 32 * 80] __attribute__((aligned(16)));
    threadgroup int8_t Wu[2 * 32 * 80] __attribute__((aligned(16)));
    threadgroup float2 SBg[2 * 2 * 32];
    threadgroup float2 SBu[2 * 2 * 32];

    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint gpr_k = p.K >> 5u;

    /* Build expert pointer offsets */
    ulong e_row_base = ulong(eid) * p.N;
    NaxUniversalQmmP up{};
    up.kind = p.kind; up.M = row_cnt; up.N = (eid + 1u) * p.N; up.K = p.K;
    up.bits = p.bits; up.gs = p.gs; up.wpr = p.wpr; up.gs_shift = p.gs_shift; up.gm = 1.0f;
    up.jt_O = p.jt_O; up.jt_b2 = p.jt_b2; up.jt_mul = p.jt_mul; up.jt_has_out = p.jt_has_out;
    up.jt_mu0 = p.jt_mu0; up.jt_mu1 = p.jt_mu1; up.jt_isd0 = p.jt_isd0; up.jt_isd1 = p.jt_isd1;

    constexpr uint BK_PAD = 80u, TILE_SZ = 32u * BK_PAD;
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint sm = sg * 16u;
    const uint lr0 = sm + fm, lr1 = lr0 + 8u;
    const bool v_r0 = (lr0 < row_cnt), v_r1 = (lr1 < row_cnt);
    const uint pos0 = row_start + (v_r0 ? lr0 : 0u);
    const uint pos1 = row_start + (v_r1 ? lr1 : 0u);
    const uint tok0 = sorted_tok_ids[pos0] / p.top_k;
    const uint tok1 = sorted_tok_ids[pos1] / p.top_k;
    const ulong xrow0 = (p.kind == 21u) ? ulong(pos0) : ulong(tok0);
    const ulong xrow1 = (p.kind == 21u) ? ulong(pos1) : ulong(tok1);
    const bool sg_active = (sm < row_cnt);

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using b_extents = extents<int, 32, 32>;
    using b_tensor  = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto ct_a = gemm_op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_c = gemm_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int32_t>();

    float acc_g[2][8], acc_u[2][8];
    for (uint n = 0u; n < 2u; ++n)
        for (uint e = 0u; e < 8u; ++e) { acc_g[n][e] = 0.0f; acc_u[n][e] = 0.0f; }

    /* 64 threads unpack 32 rows x 2 (32-col) slices = 64 slices! (1 slice/thread!) */
    {
        uint wr_r = tid >> 1u, kh = tid & 1u;
        uint gn = (n0 + wr_r < p.N) ? uint(e_row_base + n0 + wr_r) : uint(up.N);
        float2 sbg_l, sbu_l;
        nax_unpack32_moe_fast(wg, sg_p, bg_p, up, gn, kh * 32u, Wg + wr_r * BK_PAD + kh * 32u, sbg_l);
        nax_unpack32_moe_fast(wu, su_p, bu_p, up, gn, kh * 32u, Wu + wr_r * BK_PAD + kh * 32u, sbu_l);
        SBg[kh * 32u + wr_r] = sbg_l;
        SBu[kh * 32u + wr_r] = sbu_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_iters = (p.K + 63u) >> 6u;
    for (uint it = 0u; it < n_iters; ++it) {
        uint k0 = it * 64u;
        bool more = (it + 1u < n_iters);
        uint cur_b = it & 1u, nxt_b = (it + 1u) & 1u;

        if (sg_active) {
            threadgroup int8_t *wg_c = Wg + cur_b * TILE_SZ, *wu_c = Wu + cur_b * TILE_SZ;
            threadgroup const float2 *sbg_c = SBg + cur_b * 64u, *sbu_c = SBu + cur_b * 64u;
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint gk = k0 + sub * 32u;
                uint g32 = gk >> 5u;

                /* Gate MMA */
                {
                    char4 lo0 = v_r0 ? *(device const char4 *)(x_g_i8 + xrow0 * p.K + gk + fn) : char4(0);
                    char4 hi0 = v_r0 ? *(device const char4 *)(x_g_i8 + xrow0 * p.K + gk + 16u + fn) : char4(0);
                    char4 lo1 = v_r1 ? *(device const char4 *)(x_g_i8 + xrow1 * p.K + gk + fn) : char4(0);
                    char4 hi1 = v_r1 ? *(device const char4 *)(x_g_i8 + xrow1 * p.K + gk + 16u + fn) : char4(0);
                    ct_a[0] = lo0.x; ct_a[1] = lo0.y; ct_a[2] = lo0.z; ct_a[3] = lo0.w;
                    ct_a[4] = lo1.x; ct_a[5] = lo1.y; ct_a[6] = lo1.z; ct_a[7] = lo1.w;
                    ct_a[8] = hi0.x; ct_a[9] = hi0.y; ct_a[10]= hi0.z; ct_a[11]= hi0.w;
                    ct_a[12]= hi1.x; ct_a[13]= hi1.y; ct_a[14]= hi1.z; ct_a[15]= hi1.w;
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 16; ++i) ct_c[i] = 0;
                    b_tensor tBg(wg_c + sub * 32u, b_extents(), array<int, 2>{1, int(BK_PAD)});
                    gemm_op.run(ct_a, tBg, ct_c);

                    float2 x0s = v_r0 ? x_g_sb[xrow0 * gpr_k + g32] : float2(0.0f);
                    float2 x1s = v_r1 ? x_g_sb[xrow1 * gpr_k + g32] : float2(0.0f);
                    threadgroup const float2 *sbs = sbg_c + sub * 32u;
                    for (uint n = 0u; n < 2u; ++n) {
                        uint col0 = n * 16u + fn;
                        for (uint c = 0u; c < 4u; ++c) {
                            float2 ws = sbs[col0 + c];
                            acc_g[n][c]      = fma(float(ct_c[8u * n + c]),      x0s.x * ws.x, fma(x0s.y, ws.y, acc_g[n][c]));
                            acc_g[n][4u + c] = fma(float(ct_c[8u * n + 4u + c]), x1s.x * ws.x, fma(x1s.y, ws.y, acc_g[n][4u + c]));
                        }
                    }

                    /* Up MMA: reuses ct_a directly for Affine/BF16! Reloads only for JANGT where rot_u != rot_g! */
                    if (p.kind == 21u) {
                        char4 ulo0 = v_r0 ? *(device const char4 *)(x_u_i8 + xrow0 * p.K + gk + fn) : char4(0);
                        char4 uhi0 = v_r0 ? *(device const char4 *)(x_u_i8 + xrow0 * p.K + gk + 16u + fn) : char4(0);
                        char4 ulo1 = v_r1 ? *(device const char4 *)(x_u_i8 + xrow1 * p.K + gk + fn) : char4(0);
                        char4 uhi1 = v_r1 ? *(device const char4 *)(x_u_i8 + xrow1 * p.K + gk + 16u + fn) : char4(0);
                        ct_a[0] = ulo0.x; ct_a[1] = ulo0.y; ct_a[2] = ulo0.z; ct_a[3] = ulo0.w;
                        ct_a[4] = ulo1.x; ct_a[5] = ulo1.y; ct_a[6] = ulo1.z; ct_a[7] = ulo1.w;
                        ct_a[8] = uhi0.x; ct_a[9] = uhi0.y; ct_a[10]= uhi0.z; ct_a[11]= uhi0.w;
                        ct_a[12]= uhi1.x; ct_a[13]= uhi1.y; ct_a[14]= uhi1.z; ct_a[15]= uhi1.w;
                        x0s = v_r0 ? x_u_sb[xrow0 * gpr_k + g32] : float2(0.0f);
                        x1s = v_r1 ? x_u_sb[xrow1 * gpr_k + g32] : float2(0.0f);
                    }
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 16; ++i) ct_c[i] = 0;
                    b_tensor tBu(wu_c + sub * 32u, b_extents(), array<int, 2>{1, int(BK_PAD)});
                    gemm_op.run(ct_a, tBu, ct_c);

                    threadgroup const float2 *sbus = sbu_c + sub * 32u;
                    for (uint n = 0u; n < 2u; ++n) {
                        uint col0 = n * 16u + fn;
                        for (uint c = 0u; c < 4u; ++c) {
                            float2 ws = sbus[col0 + c];
                            acc_u[n][c]      = fma(float(ct_c[8u * n + c]),      x0s.x * ws.x, fma(x0s.y, ws.y, acc_u[n][c]));
                            acc_u[n][4u + c] = fma(float(ct_c[8u * n + 4u + c]), x1s.x * ws.x, fma(x1s.y, ws.y, acc_u[n][4u + c]));
                        }
                    }
                }
            }
        }

        if (more) {
            uint wr_r = tid >> 1u, kh = tid & 1u;
            uint gn = (n0 + wr_r < p.N) ? uint(e_row_base + n0 + wr_r) : uint(up.N);
            float2 sbg_l, sbu_l;
            nax_unpack32_moe_fast(wg, sg_p, bg_p, up, gn, (k0 + 64u) + kh * 32u, Wg + nxt_b * TILE_SZ + wr_r * BK_PAD + kh * 32u, sbg_l);
            nax_unpack32_moe_fast(wu, su_p, bu_p, up, gn, (k0 + 64u) + kh * 32u, Wu + nxt_b * TILE_SZ + wr_r * BK_PAD + kh * 32u, sbu_l);
            SBg[nxt_b * 64u + kh * 32u + wr_r] = sbg_l;
            SBu[nxt_b * 64u + kh * 32u + wr_r] = sbu_l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Alias ActSh (32x36 floats = 4,608 B <= 5,120 B of Wg!) so total TG SRAM stays 11,264 B <= 16.0 KiB! */
    threadgroup float *ActSh = (threadgroup float *)Wg;
    for (uint i = tid; i < 32u * 36u; i += 64u) ActSh[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
        for (uint n = 0u; n < 2u; ++n) {
            uint lc0 = n * 16u + fn;
            for (uint c = 0u; c < 4u; ++c) {
                uint gn_loc = n0 + lc0 + c;
                if (gn_loc < p.N) {
                    float g0 = acc_g[n][c], u0 = acc_u[n][c];
                    float g1 = acc_g[n][4u + c], u1 = acc_u[n][4u + c];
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
                    if (v_r0) ActSh[lr0 * 36u + lc0 + c] = ((p.act_kind == 1u) ? nx_gelu_tanh(g0) : nx_silu(g0)) * u0;
                    if (v_r1) ActSh[lr1 * 36u + lc0 + c] = ((p.act_kind == 1u) ? nx_gelu_tanh(g1) : nx_silu(g1)) * u1;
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

    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup float2 SBf[2 * 2 * 64];

    const uint4 tinfo = tile_table[tile_idx];
    const uint eid = tinfo.x, row_start = tinfo.y, row_cnt = tinfo.z;
    const uint gpr_k = p.K >> 5u;
    const ulong e_row_base = ulong(eid) * p.N;

    NaxUniversalQmmP up{};
    up.kind = p.kind; up.M = row_cnt; up.N = (eid + 1u) * p.N; up.K = p.K;
    up.bits = p.bits; up.gs = p.gs; up.wpr = p.wpr; up.gs_shift = p.gs_shift; up.gm = 1.0f;

    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    const short2 sc = nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint sm = sg * 16u;
    const uint lr0 = sm + fm, lr1 = lr0 + 8u;
    const bool v_r0 = (lr0 < row_cnt), v_r1 = (lr1 < row_cnt);
    const ulong pos0 = ulong(row_start + (v_r0 ? lr0 : 0u));
    const ulong pos1 = ulong(row_start + (v_r1 ? lr1 : 0u));
    const bool sg_active = (sm < row_cnt);

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using b_extents = extents<int, 32, 64>;
    using b_tensor  = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto ct_a = gemm_op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_c = gemm_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int32_t>();

    float acc[4][8];
    for (uint n = 0u; n < 4u; ++n)
        for (uint e = 0u; e < 8u; ++e) acc[n][e] = 0.0f;

    for (uint u = tid; u < 128u; u += 64u) {
        uint wr_r = u >> 1u, kh = u & 1u;
        uint gn = (n0 + wr_r < p.N) ? uint(e_row_base + n0 + wr_r) : uint(up.N);
        float2 sbl;
        nax_unpack32_moe_fast(wd, sd_p, bd_p, up, gn, kh * 32u, Ws + wr_r * BK_PAD + kh * 32u, sbl);
        SBf[kh * 64u + wr_r] = sbl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_iters = (p.K + 63u) >> 6u;
    for (uint it = 0u; it < n_iters; ++it) {
        uint k0 = it * 64u;
        bool more = (it + 1u < n_iters);
        uint cur_b = it & 1u, nxt_b = (it + 1u) & 1u;

        if (sg_active) {
            threadgroup int8_t *ws_c = Ws + cur_b * TILE_SZ;
            threadgroup const float2 *sbf_c = SBf + cur_b * 128u;
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint gk = k0 + sub * 32u;
                uint g32 = gk >> 5u;
                char4 lo0 = v_r0 ? *(device const char4 *)(act_i8 + pos0 * p.K + gk + fn) : char4(0);
                char4 hi0 = v_r0 ? *(device const char4 *)(act_i8 + pos0 * p.K + gk + 16u + fn) : char4(0);
                char4 lo1 = v_r1 ? *(device const char4 *)(act_i8 + pos1 * p.K + gk + fn) : char4(0);
                char4 hi1 = v_r1 ? *(device const char4 *)(act_i8 + pos1 * p.K + gk + 16u + fn) : char4(0);
                ct_a[0] = lo0.x; ct_a[1] = lo0.y; ct_a[2] = lo0.z; ct_a[3] = lo0.w;
                ct_a[4] = lo1.x; ct_a[5] = lo1.y; ct_a[6] = lo1.z; ct_a[7] = lo1.w;
                ct_a[8] = hi0.x; ct_a[9] = hi0.y; ct_a[10]= hi0.z; ct_a[11]= hi0.w;
                ct_a[12]= hi1.x; ct_a[13]= hi1.y; ct_a[14]= hi1.z; ct_a[15]= hi1.w;
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 32; ++i) ct_c[i] = 0;
                b_tensor tB(ws_c + sub * 32u, b_extents(), array<int, 2>{1, int(BK_PAD)});
                gemm_op.run(ct_a, tB, ct_c);

                float2 x0s = v_r0 ? act_sb[pos0 * gpr_k + g32] : float2(0.0f);
                float2 x1s = v_r1 ? act_sb[pos1 * gpr_k + g32] : float2(0.0f);
                threadgroup const float2 *sbs = sbf_c + sub * 64u;
                for (uint n = 0u; n < 4u; ++n) {
                    uint col0 = n * 16u + fn;
                    for (uint c = 0u; c < 4u; ++c) {
                        float2 ws = sbs[col0 + c];
                        acc[n][c]      = fma(float(ct_c[8u * n + c]),      x0s.x * ws.x, fma(x0s.y, ws.y, acc[n][c]));
                        acc[n][4u + c] = fma(float(ct_c[8u * n + 4u + c]), x1s.x * ws.x, fma(x1s.y, ws.y, acc[n][4u + c]));
                    }
                }
            }
        }

        if (more) {
            for (uint u = tid; u < 128u; u += 64u) {
                uint wr_r = u >> 1u, kh = u & 1u;
                uint gn = (n0 + wr_r < p.N) ? uint(e_row_base + n0 + wr_r) : uint(up.N);
                float2 sbl;
                nax_unpack32_moe_fast(wd, sd_p, bd_p, up, gn, (k0 + 64u) + kh * 32u, Ws + nxt_b * TILE_SZ + wr_r * BK_PAD + kh * 32u, sbl);
                SBf[nxt_b * 128u + kh * 64u + wr_r] = sbl;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    for (uint n = 0u; n < 4u; ++n) {
        uint cn = n0 + n * 16u + fn;
        for (uint c = 0u; c < 4u; ++c) {
            if (cn + c < p.N) {
                if (v_r0) sorted_dn[pos0 * p.N + cn + c] = acc[n][c];
                if (v_r1) sorted_dn[pos1 * p.N + cn + c] = acc[n][4u + c];
            }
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
            float a0 = ((p.act_kind == 1u) ? nx_gelu_tanh(g0) : nx_silu(g0)) * acc[8u * n + c];
            float a1 = ((p.act_kind == 1u) ? nx_gelu_tanh(g1) : nx_silu(g1)) * acc[8u * n + 4u + c];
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
    const uint nw_span = min(8u, ((32u * p.jt_b2 + 44u) >> 5u) + 1u);

    for (uint it = 0u; it < Kg; ++it) {
        uint t0_base = it * 32u;
        uint w0 = (t0_base * p.jt_b2) >> 5u;
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint lr = lane * 2u + rr;
            uint gn = n0 + lr;
            threadgroup int8_t *d = Wgu + sg * TILE_SZ + lr * BK_PAD;
            if (gn < p.N) {
                device const uint *wr = w_src + (e_row_base + gn) * p.wpr + w0;
                uint wb[8];
                for (uint wi = 0u; wi < nw_span; ++wi) wb[wi] = ((w0 + wi) < p.wpr) ? wr[wi] : 0u;
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 16u; ++q) {
                    uint ta = t0_base + 2u * q;
                    uint offa = ta * p.jt_b2 - ((p.jt_b2 & 1u) * (ta & 1u));
                    uint wia = (offa >> 5u) - w0, sha = offa & 31u;
                    uint sta = wb[wia] >> sha; if (sha > 20u) sta |= wb[wia + 1u] << (32u - sha);
                    uint pra = (((sta & 0xFFFu) * p.jt_mul) & 0x8FFF8FFFu) | 0x30003000u;

                    uint tb = ta + 1u;
                    uint offb = tb * p.jt_b2 - ((p.jt_b2 & 1u) * (tb & 1u));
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
            Gsh[fm * 64u + lc]        = ((p.act_kind == 1u) ? nx_gelu_tanh(g0) : nx_silu(g0)) * acc[8u * n + c];
            Gsh[(fm + 8u) * 64u + lc] = ((p.act_kind == 1u) ? nx_gelu_tanh(g1) : nx_silu(g1)) * acc[8u * n + 4u + c];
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
)MSL";

/* Host Runtime Container for M1-M5 Super-Megakernels & M5 Metal 4.0 INT8 NAX */
struct BeMetalNaxEngine {
    bool has_m5_nax = false;
    /* Common M1-M5 Megakernels */
    id<MTLComputePipelineState> p_mega_res_rms_qi8 = nil;
    id<MTLComputePipelineState> p_quant_rows_qi8 = nil;
    id<MTLComputePipelineState> p_quant_rows_qi8_g64 = nil;
    id<MTLComputePipelineState> p_mega_act_qi8 = nil;
    id<MTLComputePipelineState> p_mega_qkv_prep = nil;
    id<MTLComputePipelineState> p_sdpa_fast4sg = nil;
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
    id<MTLComputePipelineState> p_moe_unsort_comb = nil;
    id<MTLComputePipelineState> p_moe_bat_gu_aff = nil;
    id<MTLComputePipelineState> p_moe_bat_dn_aff = nil;
    id<MTLComputePipelineState> p_moe_bat_jt_rot = nil;
    id<MTLComputePipelineState> p_moe_bat_gu_jt = nil;
    id<MTLComputePipelineState> p_moe_bat_dn_jh = nil;
    id<MTLComputePipelineState> p_bf16_smalln = nil;
    id<MTLComputePipelineState> p_aff_smalln = nil;
    id<MTLComputePipelineState> p_silu_to_bf16 = nil;
    id<MTLComputePipelineState> p_silu_qi8_g64 = nil;
    id<MTLComputePipelineState> p_quant_bf16_qi8_g64 = nil;

    /* M5 Metal 4.0 NAX Hardware Pipelines */
    id<MTLComputePipelineState> p_nax_i8_64x64 = nil;
    id<MTLComputePipelineState> p_nax_i8_128x64 = nil;
    id<MTLComputePipelineState> p_nax_aff64[9] = {nil};
    id<MTLComputePipelineState> p_nax_aff128[9] = {nil};
    id<MTLComputePipelineState> p_nax_aff_fgu_128x32[9] = {nil};
    id<MTLComputePipelineState> p_nax_bf16_64 = nil;
    id<MTLComputePipelineState> p_nax_hc_up_col_bf16 = nil;
    id<MTLComputePipelineState> p_nax_hc_up_col_aff8 = nil;
    id<MTLComputePipelineState> p_nax_fa_d128 = nil;
    id<MTLComputePipelineState> p_nax_fa_d256 = nil;
    id<MTLComputePipelineState> p_nax_gdn_l2 = nil;
    id<MTLComputePipelineState> p_nax_gdn_c16 = nil;
    id<MTLComputePipelineState> p_nax_gdn_ng = nil;
    id<MTLComputePipelineState> p_nax_moe_jt_rot = nil;
    id<MTLComputePipelineState> p_nax_moe_gu = nil;
    id<MTLComputePipelineState> p_nax_moe_dn = nil;
    id<MTLComputePipelineState> p_nax_moe_gu_aff_g64[9] = {nil};
    id<MTLComputePipelineState> p_nax_moe_dn_aff_g64[9] = {nil};
    id<MTLComputePipelineState> p_nax_moe_jt_rot_g64 = nil;
    id<MTLComputePipelineState> p_nax_moe_gu_jt_bm16 = nil;
    id<MTLComputePipelineState> p_nax_moe_dn_jh2_bm16 = nil;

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
        p_mega_qkv_prep    = mk_c("be_m_mega_qknorm_rope_kvq8");
        p_sdpa_fast4sg     = mk_c("be_m_sdpa_q8_fast4sg");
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
        p_moe_unsort_comb  = mk_c("be_m_moe_unsort_combine_shared");
        p_moe_bat_gu_aff   = mk_c("be_m_moe_batched_gu_act_affine");
        p_moe_bat_dn_aff   = mk_c("be_m_moe_batched_dn_weighted_affine");
        p_moe_bat_jt_rot   = mk_c("be_m_moe_batched_jangt_rot128");
        p_moe_bat_gu_jt    = mk_c("be_m_moe_batched_gu_jangt");
        p_moe_bat_dn_jh    = mk_c("be_m_moe_batched_dn_jangh");
        p_bf16_smalln      = mk_c("be_m_bf16_smalln");
        p_aff_smalln       = mk_c("be_m_aff_smalln");
        p_silu_to_bf16     = mk_c("be_m_silu_to_bf16");
        p_silu_qi8_g64     = mk_c("be_m_silu_qint8_g64");
        p_quant_bf16_qi8_g64 = mk_c("be_m_quant_bf16_qint8_g64");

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
                p_nax_fa_d128    = mk4("be_m5_flash_attn_q8_nax_d128");
                p_nax_fa_d256    = mk4("be_m5_flash_attn_q8_nax_d256");
                p_nax_gdn_l2     = mk4("be_m5_gdn_l2norm_qk");
                p_nax_gdn_c16    = mk4("be_m5_gdn_chunk16_nax");
                p_nax_gdn_ng     = mk4("be_m5_gdn_rmsnorm_gate_qint8");
                p_nax_moe_jt_rot = mk4("be_m5_moe_sorted_jangt_rot128");
                p_nax_moe_gu     = mk4("be_m5_moe_grouped_gu_act_qint8_nax");
                p_nax_moe_dn     = mk4("be_m5_moe_grouped_dn_nax");
                const int mbits[4] = {2, 4, 6, 8};
                for (int b : mbits) {
                    char ng[64], nd[64];
                    snprintf(ng, sizeof(ng), "be_m5_moe_gu_aff_b%d_g64_bm16", b);
                    snprintf(nd, sizeof(nd), "be_m5_moe_dn_aff_b%d_g64_bm16", b);
                    p_nax_moe_gu_aff_g64[b] = mk4(ng);
                    p_nax_moe_dn_aff_g64[b] = mk4(nd);
                }
                p_nax_moe_jt_rot_g64  = mk4("be_m5_moe_sorted_jangt_rot128_g64");
                p_nax_moe_gu_jt_bm16  = mk4("be_m5_moe_gu_jangt_g64_bm16");
                p_nax_moe_dn_jh2_bm16 = mk4("be_m5_moe_dn_jangh2_g64_bm16");
            }
        }
        return true;
    }
};
