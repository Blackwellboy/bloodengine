#pragma once
/*
 * metal_omnimodal_towers.h — Native Apple Silicon Metal Omnimodal Vision & Audio Towers Header
 *                            (SafeGELU FP32 + MiniCPM-o 5.5 Audio + MiniCPM-V 4.7/5.5 Raster NaViT
 *                             + Canvas 3D M-RoPE YaRN + Gemma-4 Vision RGB8 White Matte & LN 1e-5
 *                             + Per-Cache M-RoPE State & Delimiter-Bounded Media Scatter).
 *
 * Self-contained Metal 3.2 (Apple7–Apple10, 0 B private alloca, 100% PSO MaxT=1024) and
 * Metal 4.0 M5 NAX (58 TFLOPS FP16) shader + host helper header using clean `be_omni_*` prefix,
 * ready for direct `#include` into `metal_engine.mm`.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "../include/be_metal_aot.h"

static constexpr float BE_OMNI_GEMMA4_VIS_LN_EPS = 1e-5f; /* Distinct from RMSNorm 1e-6 */

/* ============================================================================
 * 1. Metal 3.2 Omnimodal Tower Kernels (0 B Private Alloca, PSO MaxT=1024)
 * ============================================================================ */
static const char* kMetalOmniTowersMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float omni_erf(float x) {
    float a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    float p = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    return (x < 0.0f ? -1.0f : 1.0f) * (1.0f - p * metal::precise::exp(-a * a));
}

/* Overflow- & cancellation-safe FP32 gelu_pytorch_tanh (0-ULP BF16 / <=1-ULP F16 across all 65536 values).
 * Uses exact identity 0.5*x*(1+tanh(u)) = x/(1+exp(-2u)) [x>=0], (x*exp(2u))/(1+exp(2u)) [-8<=x<0],
 * and -exp(2u + log(-x)) [x<-8] so GPU FP32 FTZ never prematurely zeros x*exp(2u) near -10.1. */
inline float omni_safe_gelu_tanh_f32(float x) {
    if (x >= 10.0f) return x;
    if (x <= -10.6f) return 0.0f;
    float u = 0.7978845608028654f * fma(0.044715f, x * x * x, x);
    if (x < -8.0f) {
        return -metal::precise::exp(fma(2.0f, u, metal::precise::log(-x)));
    }
    float e = metal::precise::exp(-2.0f * fabs(u));
    return (x >= 0.0f) ? (x / (1.0f + e)) : ((x * e) / (1.0f + e));
}

inline float omni_act(float x, uint act) {
    if (act == 1u) return 0.5f * x * (1.0f + omni_erf(x * 0.7071067811865475f)); /* exact GELU */
    if (act == 2u) return omni_safe_gelu_tanh_f32(x);                             /* safe GELU tanh */
    if (act == 3u) return x / (1.0f + metal::precise::exp(-x));                   /* SiLU */
    if (act == 4u) return (x > 0.0f) ? x : 0.0f;                                  /* ReLU */
    return x;
}

inline float omni_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline ushort omni_f32_to_bf16_rne(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return ushort((u >> 16u) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16u);
}

/* ---------- 1. SafeGELU Fused FP32 Kernels (Single BF16/F16 Read+Write, 0 B alloca) ---------- */
kernel void be_omni_safe_gelu_tanh_f16(
    device const half *x [[buffer(0)]],
    device half *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= n) return;
    float v = float(x[idx]);
    y[idx] = half(clamp(omni_safe_gelu_tanh_f32(v), -65504.0f, 65504.0f));
}

kernel void be_omni_safe_gelu_tanh_bf16(
    device const ushort *x [[buffer(0)]],
    device ushort *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= n) return;
    float v = omni_bf16_to_f32(x[idx]);
    y[idx] = omni_f32_to_bf16_rne(omni_safe_gelu_tanh_f32(v));
}

/* ---------- 2. MiniCPM-o 5.5 Audio Conv1d Stem Im2Col (k=3, s=1 / s=2, pad=1) ---------- */
struct OmniConv1dP { uint T_in; uint C_in; uint T_out; uint K; uint stride; uint pad; };
kernel void be_omni_minicpmo_audio_conv1d_im2col(
    device const float *inp [[buffer(0)]],
    device float *col [[buffer(1)]],
    constant OmniConv1dP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint ck = p.C_in * p.K;
    uint tot = p.T_out * ck;
    if (idx >= tot) return;
    uint to = idx / ck;
    uint rem = idx - to * ck;
    uint ci = rem / p.K;
    uint kk = rem - ci * p.K;
    int ti = int(to * p.stride + kk) - int(p.pad);
    col[idx] = (ti >= 0 && uint(ti) < p.T_in) ? inp[ulong(ti) * p.C_in + ci] : 0.0f;
}

/* ---------- 3. MiniCPM-o 5.5 Audio subsequent_chunk_mask SDPA (Hd <= 128, 0 B TG, 0 B alloca) ----------
 * chunk_size == 0 -> full bidirectional [0..T);
 * chunk_size > 0  -> query in chunk c = tq/chunk_size attends to [k_beg..min(T, (c+1)*chunk_size)),
 *                    where k_beg = (num_left_chunks >= 0 && c > num_left_chunks) ? (c - num_left_chunks)*chunk_size : 0. */
struct OmniChunkSdpaP {
    uint T; uint H; uint Hd; float scale;
    uint chunk_size; int num_left_chunks;
};
kernel void be_omni_minicpmo_audio_chunk_sdpa(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant OmniChunkSdpaP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y;
    if (h >= p.H || tq >= p.T) return;
    uint D = p.H * p.Hd;
    device const float *qh = q + ulong(tq) * D + h * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]       : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u] : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u] : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u] : 0.0f;

    uint k_beg = 0u, k_end = p.T;
    if (p.chunk_size > 0u) {
        uint c = tq / p.chunk_size;
        k_end = min(p.T, (c + 1u) * p.chunk_size);
        if (p.num_left_chunks >= 0) {
            uint lc = uint(p.num_left_chunks);
            k_beg = (c > lc) ? ((c - lc) * p.chunk_size) : 0u;
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = 0.0f, l_sum = 0.0f;
    bool has_any = false;
    for (uint tk = k_beg; tk < k_end; ++tk) {
        device const float *kh = k + ulong(tk) * D + h * p.Hd;
        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, kh[lane],       dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, kh[lane + 32u], dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, kh[lane + 64u], dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, kh[lane + 96u], dot);
        float sc = simd_sum(dot) * p.scale;
        float alpha, beta;
        if (!has_any) {
            m_max = sc; alpha = 0.0f; beta = 1.0f; has_any = true;
        } else if (sc > m_max) {
            alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
        } else {
            alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
        }
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + ulong(tk) * D + h * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *oh = out + ulong(tq) * D + h * p.Hd;
    if (lane        < p.Hd) oh[lane]       = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u] = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u] = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u] = a3 * inv;
}

/* ---------- 4. MiniCPM-o 5.5 Post-Projector AvgPool1d(step=5) over Feature Dim D ---------- */
struct OmniAvgPoolP { uint T_in; uint T_out; uint D; uint step; };
kernel void be_omni_avg_pool1d_dim(
    device const float *x [[buffer(0)]], /* [T_in, D] */
    device float *y [[buffer(1)]],       /* [T_out, D] */
    constant OmniAvgPoolP &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, to = gid.y;
    if (d >= p.D || to >= p.T_out) return;
    uint tb = to * p.step;
    uint te = min(p.T_in, tb + p.step);
    float acc = 0.0f;
    for (uint t = tb; t < te; ++t) acc += x[ulong(t) * p.D + d];
    uint cnt = (te > tb) ? (te - tb) : 1u;
    y[ulong(to) * p.D + d] = acc / float(cnt);
}

/* ---------- 5. MiniCPM-V 4.7 / MiniCPM-o 5.5 Raster Spatial Window Gather (vit_merger & merger) ----------
 * Gathers [gh * gw, D] raster grid into [(gh/win) * (gw/win), win * win * D] in raster window order. */
struct OmniWinGatherP { uint gh; uint gw; uint D; uint win; };
kernel void be_omni_minicpmv_window_gather(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant OmniWinGatherP &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint out_w = p.gw / p.win;
    uint out_h = p.gh / p.win;
    uint win2 = p.win * p.win;
    uint out_cols = win2 * p.D;
    uint col = gid.x, wrow = gid.y;
    if (col >= out_cols || wrow >= out_h * out_w) return;
    uint wr = wrow / out_w, wc = wrow - wr * out_w;
    uint sub = col / p.D, d = col - sub * p.D;
    uint dr = sub / p.win, dc = sub - dr * p.win;
    uint r = wr * p.win + dr;
    uint c = wc * p.win + dc;
    y[ulong(wrow) * out_cols + col] = x[ulong(r * p.gw + c) * p.D + d];
}

/* ---------- 6. Canvas 3D M-RoPE with YaRN rotary_magnitude Applied ONCE (10M YaRN Safe) ----------
 * Supports interleaved mrope_section [s0, s1, s2] (e.g. [11, 11, 10]) or contiguous sections,
 * partial_rotary_factor (rot_dim <= Hd), optional Q/K RMSNorm (w_offset for +1 convention),
 * and multiplies (cos, sin) by rotary_magnitude ONCE per rotated pair (never magnitude^3!). */
struct OmniMRoPEP {
    uint tokens; uint heads; uint head_dim; uint rot_dim;
    uint sec0; uint sec1; uint sec2; uint interleaved;
    float magnitude; float norm_eps; float norm_w_off; uint has_norm;
};
kernel void be_omni_mrope_canvas_with_magnitude(
    device const float *x [[buffer(0)]],      /* [tokens, heads * head_dim] */
    device float *out [[buffer(1)]],          /* [tokens, heads * head_dim] */
    device const int *pos_t [[buffer(2)]],    /* [tokens] axis 0 */
    device const int *pos_h [[buffer(3)]],    /* [tokens] axis 1 */
    device const int *pos_w [[buffer(4)]],    /* [tokens] axis 2 */
    device const float *inv_f [[buffer(5)]],  /* [rot_dim / 2] YaRN/base inv_freq */
    device const float *nw [[buffer(6)]],     /* [head_dim] optional RMSNorm weight */
    constant OmniMRoPEP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, t = tgid.y;
    if (h >= p.heads || t >= p.tokens) return;
    ulong base = (ulong(t) * p.heads + h) * p.head_dim;
    device const float *xr = x + base;
    device float *yr = out + base;

    float inv_rms = 1.0f;
    if (p.has_norm != 0u) {
        float ss = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) { float v = xr[d]; ss = fma(v, v, ss); }
        inv_rms = rsqrt(simd_sum(ss) / float(p.head_dim) + p.norm_eps);
    }

    uint pairs = p.rot_dim >> 1u;
    int pt = pos_t[t], ph = pos_h[t], pw = pos_w[t];
    for (uint j = lane; j < pairs; j += 32u) {
        uint axis = 0u;
        if (p.interleaved != 0u) {
            /* Qwen3.5 / MiniCPM-o interleaved layout: j%3==1 && j<3*sec1 -> h(1); j%3==2 && j<3*sec2 -> w(2); else t(0) */
            uint rem = j % 3u;
            if (rem == 1u && j < p.sec1 * 3u) axis = 1u;
            else if (rem == 2u && j < p.sec2 * 3u) axis = 2u;
            else axis = 0u;
        } else {
            if (j < p.sec0) axis = 0u;
            else if (j < p.sec0 + p.sec1) axis = 1u;
            else axis = 2u;
        }
        int pos = (axis == 0u) ? pt : ((axis == 1u) ? ph : pw);
        float phase = float(pos) * inv_f[j];
        float c = metal::precise::cos(phase) * p.magnitude;
        float s = metal::precise::sin(phase) * p.magnitude;
        float x0 = xr[j];
        float x1 = xr[j + pairs];
        if (p.has_norm != 0u) {
            x0 *= inv_rms * (nw[j] + p.norm_w_off);
            x1 *= inv_rms * (nw[j + pairs] + p.norm_w_off);
        }
        yr[j]         = x0 * c - x1 * s;
        yr[j + pairs] = x1 * c + x0 * s;
    }
    /* Copy unrotated tail [rot_dim .. head_dim) unchanged (only optional norm) */
    for (uint d = p.rot_dim + lane; d < p.head_dim; d += 32u) {
        float v = xr[d];
        if (p.has_norm != 0u) v *= inv_rms * (nw[d] + p.norm_w_off);
        yr[d] = v;
    }
}

/* ---------- 7. Gemma-4 Vision Exact LayerNorm (eps = 1e-5, distinct from RMSNorm 1e-6) ---------- */
struct OmniLnP { uint M; uint D; float eps; uint has_weight; uint has_bias; };
kernel void be_omni_gemma4_vis_layernorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant OmniLnP &p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    alignas(16) threadgroup float sm0[8], sm1[8];
    device const float *xm = x + ulong(m) * p.D;
    device float *ym = y + ulong(m) * p.D;
    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) s1 += xm[i];
    s1 = simd_sum(s1);
    if (lane == 0u) sm0[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
        if (lane == 0u) sm0[0] = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm0[0], s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float d = xm[i] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sm1[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0u) sm1[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm1[0];
    for (uint i = tid; i < p.D; i += 256u) {
        float v = (xm[i] - mean) * inv;
        if (p.has_weight != 0u) v *= w[i];
        if (p.has_bias   != 0u) v += b[i];
        ym[i] = v;
    }
}

/* ---------- 8. Zero-Copy GPU Media Scatter (Audio/Vision Embeddings -> LLM Token Slots) ---------- */
struct OmniScatterP { uint N_src; uint S_dst; uint D; };
kernel void be_omni_scatter_rows(
    device const float *src [[buffer(0)]],       /* [N_src, D] */
    device const uint *dst_pos [[buffer(1)]],    /* [N_src] target row indices */
    device float *dst [[buffer(2)]],             /* [S_dst, D] */
    constant OmniScatterP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, r = gid.y;
    if (d >= p.D || r >= p.N_src) return;
    uint dp = dst_pos[r];
    if (dp < p.S_dst) dst[ulong(dp) * p.D + d] = src[ulong(r) * p.D + d];
}

/* ---------- 9. Metal 3.2 32x32 simdgroup_half8x8 GEMM (4.0 KiB Aliased 0-BC TG SRAM, 0 B alloca) ---------- */
struct OmniLinP { uint M; uint N; uint K; uint has_bias; uint act; float res_scale; };
kernel void be_omni_linear_f16_sg(
    device const half *w [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant OmniLinP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u, n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;
    alignas(16) threadgroup float sBuf[1024]; /* 4,096 B: aliases sA[32*32]+sB[32*32] and sC[32*32] */
    threadgroup half *sA = (threadgroup half *)sBuf;
    threadgroup half *sB = sA + 1024u;
    uint sg_r = (sg >> 1u) * 16u, sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid * 2u; idx < 1024u; idx += 256u) {
            uint r = idx >> 5u, c = idx & 31u;
            uint gm = m0 + r, gn = n0 + r, gk = k0 + c;
            half2 av;
            if (gm < p.M && gk + 1u < p.K) {
                float2 xv = *(device const float2 *)(x + ulong(gm) * p.K + gk);
                av = half2(half(clamp(xv.x, -65504.0f, 65504.0f)), half(clamp(xv.y, -65504.0f, 65504.0f)));
            } else {
                av = half2((gm < p.M && gk < p.K) ? half(clamp(x[ulong(gm) * p.K + gk], -65504.0f, 65504.0f)) : half(0),
                           (gm < p.M && gk + 1u < p.K) ? half(clamp(x[ulong(gm) * p.K + gk + 1u], -65504.0f, 65504.0f)) : half(0));
            }
            *(threadgroup half2 *)(sA + idx) = av;

            half2 bv;
            if (gn < p.N && gk + 1u < p.K) {
                bv = *(device const half2 *)(w + ulong(gn) * p.K + gk);
            } else {
                bv = half2((gn < p.N && gk < p.K) ? w[ulong(gn) * p.K + gk] : half(0),
                           (gn < p.N && gk + 1u < p.K) ? w[ulong(gn) * p.K + gk + 1u] : half(0));
            }
            *(threadgroup half2 *)(sB + idx) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + sg_r * 32u + kk, 32u);
            simdgroup_load(a1, sA + (sg_r + 8u) * 32u + kk, 32u);
            simdgroup_load(b0, sB + sg_c * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_c + 8u) * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sC = sBuf;
    simdgroup_store(c00, sC + sg_r * 32u + sg_c, 32u);
    simdgroup_store(c01, sC + sg_r * 32u + sg_c + 8u, 32u);
    simdgroup_store(c10, sC + (sg_r + 8u) * 32u + sg_c, 32u);
    simdgroup_store(c11, sC + (sg_r + 8u) * 32u + sg_c + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u;
        uint gm = m0 + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float s = sC[idx] + ((p.has_bias != 0u) ? b[gn] : 0.0f);
            s = omni_act(s, p.act);
            if (p.res_scale > 0.0f) y[ulong(gm) * p.N + gn] += p.res_scale * s;
            else y[ulong(gm) * p.N + gn] = s;
        }
    }
}
)MSL";

/* ============================================================================
 * 2. Metal 4.0 M5 NAX Kernels (58 TFLOPS FP16, Fused Epilogue)
 * ============================================================================ */
static const char* kMetalOmniTowersNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float onax_erf(float x) {
    float a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    float p = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    return (x < 0.0f ? -1.0f : 1.0f) * (1.0f - p * metal::precise::exp(-a * a));
}
inline float onax_act(float x, uint act) {
    if (act == 1u) return 0.5f * x * (1.0f + onax_erf(x * 0.7071067811865475f));
    if (act == 2u) {
        if (x >= 10.0f) return x;
        if (x <= -10.6f) return 0.0f;
        float u = 0.7978845608028654f * fma(0.044715f, x * x * x, x);
        if (x < -8.0f) {
            return -metal::precise::exp(fma(2.0f, u, metal::precise::log(-x)));
        }
        float e = metal::precise::exp(-2.0f * fabs(u));
        return (x >= 0.0f) ? (x / (1.0f + e)) : ((x * e) / (1.0f + e));
    }
    if (act == 3u) return x / (1.0f + metal::precise::exp(-x));
    if (act == 4u) return (x > 0.0f) ? x : 0.0f;
    return x;
}

kernel void be_omni_nax_f32_to_f16(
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

struct OmniNaxLinP { uint M; uint N; uint K; uint has_bias; uint act; float res_scale; };
kernel void be_omni_nax_f16_64x128(
    device half *A [[buffer(0)]],
    device half *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant OmniNaxLinP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.N) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.N - y_col);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_h_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    dev_h_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_h_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_h_t, dev_h_t, float>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = y_col + lc;
                float v = onax_act(ct[i] + ((p.has_bias != 0u) ? bias[gn] : 0.0f), p.act);
                if (p.res_scale > 0.0f) C[ulong(gm) * p.N + gn] += p.res_scale * v;
                else C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}
)MSL";

/* ============================================================================
 * 3. Host Preprocessing, Geometry, Fingerprinting & Per-Cache M-RoPE Helpers
 * ============================================================================ */

/* ---------- 3.1 MiniCPM-o 5.5 80-Mel Slaney Frontend (16 kHz PCM -> [T_mel, 80]) ---------- */
static inline uint32_t be_omni_minicpmo_audio_token_count(uint32_t mel_frames, uint32_t pool_step = 5u, bool ceil_mode = false) {
    if (mel_frames == 0u) return 0u;
    uint32_t t_conv2 = (mel_frames - 1u) / 2u + 1u; /* conv1(k=3,s=1,p=1) + conv2(k=3,s=2,p=1) */
    if (pool_step <= 1u) return t_conv2;
    if (ceil_mode) return (t_conv2 + pool_step - 1u) / pool_step;
    return std::max<uint32_t>(1u, t_conv2 / pool_step); /* 50 Hz / 5 = 10 tok/s */
}

static inline void be_omni_minicpmo_audio_mel80(
    const std::vector<float>& pcm_16k,
    uint32_t& out_frames,
    std::vector<float>& out_mel80)
{
    constexpr uint32_t N_FFT = 400u, HOP = 160u, N_BINS = 201u, N_MELS = 80u;
    if (pcm_16k.empty()) { out_frames = 0u; out_mel80.clear(); return; }
    uint32_t frames = (uint32_t)(pcm_16k.size() / HOP);
    if (frames == 0u) frames = 1u;
    out_frames = frames;

    struct Mel80Cache {
        double win[N_FFT];
        double fb[N_MELS * N_BINS];
        double cos_t[N_BINS * N_FFT];
        double sin_t[N_BINS * N_FFT];
        Mel80Cache() {
            for (uint32_t i = 0; i < N_FFT; ++i) win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)N_FFT);
            auto hz2mel = [](double hz) { return (hz < 1000.0) ? (3.0 * hz / 200.0) : (15.0 + 27.0 * log(hz / 1000.0) / log(6.4)); };
            auto mel2hz = [](double m)  { return (m < 15.0) ? (200.0 * m / 3.0) : (1000.0 * pow(6.4, (m - 15.0) / 27.0)); };
            double mmax = hz2mel(8000.0);
            double edges[N_MELS + 2u];
            for (uint32_t i = 0; i < N_MELS + 2u; ++i) edges[i] = mel2hz(mmax * (double)i / (double)(N_MELS + 1u));
            memset(fb, 0, sizeof(fb));
            for (uint32_t b = 0; b < N_MELS; ++b) {
                double lo = edges[b], mid = edges[b + 1u], hi = edges[b + 2u], norm = 2.0 / (hi - lo);
                for (uint32_t k = 0; k < N_BINS; ++k) {
                    double f = 16000.0 * (double)k / (double)N_FFT;
                    double tri = std::max(0.0, std::min((f - lo) / (mid - lo), (hi - f) / (hi - mid)));
                    fb[b * N_BINS + k] = tri * norm;
                }
            }
            for (uint32_t k = 0; k < N_BINS; ++k) {
                for (uint32_t n = 0; n < N_FFT; ++n) {
                    double ang = -2.0 * M_PI * (double)(k * n) / (double)N_FFT;
                    cos_t[k * N_FFT + n] = cos(ang);
                    sin_t[k * N_FFT + n] = sin(ang);
                }
            }
        }
    };
    static const Mel80Cache kC;

    out_mel80.assign((size_t)frames * N_MELS, 0.0f);
    double frame_x[N_FFT], pow_b[N_BINS];
    const int n_pcm = (int)pcm_16k.size();
    float mx = -1e30f;
    for (uint32_t f = 0; f < frames; ++f) {
        int center = (int)(f * HOP);
        for (int j = 0; j < (int)N_FFT; ++j) {
            int at = center + j - 200;
            int idx = (at < 0) ? -at : ((at >= n_pcm) ? (2 * n_pcm - 2 - at) : at);
            idx = std::max(0, std::min(n_pcm - 1, idx));
            frame_x[j] = (double)pcm_16k[(size_t)idx] * kC.win[j];
        }
        for (uint32_t k = 0; k < N_BINS; ++k) {
            double re = 0.0, im = 0.0;
            const double* ct = &kC.cos_t[k * N_FFT];
            const double* st = &kC.sin_t[k * N_FFT];
            for (uint32_t n = 0; n < N_FFT; ++n) { re += frame_x[n] * ct[n]; im += frame_x[n] * st[n]; }
            pow_b[k] = re * re + im * im;
        }
        float* dst = &out_mel80[(size_t)f * N_MELS];
        for (uint32_t m = 0; m < N_MELS; ++m) {
            double acc = 0.0;
            const double* fr = &kC.fb[m * N_BINS];
            for (uint32_t k = 0; k < N_BINS; ++k) acc += fr[k] * pow_b[k];
            float lv = log10f(std::max((float)acc, 1e-10f));
            dst[m] = lv;
            if (lv > mx) mx = lv;
        }
    }
    float fl = mx - 8.0f;
    for (float& v : out_mel80) v = (std::max(v, fl) + 4.0f) * 0.25f;
}

/* ---------- 3.2 MiniCPM-V 4.7 / MiniCPM-o 5.5 Smart Resize (up to 980x980) & Raster Patches ---------- */
struct BeOmniResizeDims {
    uint32_t height = 0, width = 0;
    uint32_t gh = 0, gw = 0;           /* raw patch grid (divisible by merge_size) */
    uint32_t out_gh = 0, out_gw = 0;   /* post-merger grid (gh / merge_size, gw / merge_size) */
};

static inline BeOmniResizeDims be_omni_minicpmv_smart_resize(
    uint32_t orig_h, uint32_t orig_w,
    uint32_t patch_size = 14u, uint32_t merge_size = 4u,
    uint32_t min_pixels = 3136u, uint32_t max_pixels = 960400u /* 980 * 980 */)
{
    uint32_t factor = patch_size * merge_size; /* 56 for merge_size=4, 28 for merge_size=2 */
    double h = (double)std::max(orig_h, 1u);
    double w = (double)std::max(orig_w, 1u);
    /* Clamp extreme aspect ratio <= 200 */
    if (std::max(h, w) / std::min(h, w) > 200.0) {
        if (h > w) h = w * 200.0;
        else w = h * 200.0;
    }
    uint32_t h_bar = std::max(factor, (uint32_t)llround(h / (double)factor) * factor);
    uint32_t w_bar = std::max(factor, (uint32_t)llround(w / (double)factor) * factor);
    if ((uint64_t)h_bar * w_bar > (uint64_t)max_pixels) {
        double beta = sqrt((h * w) / (double)max_pixels);
        h_bar = std::max(factor, (uint32_t)floor(h / beta / (double)factor) * factor);
        w_bar = std::max(factor, (uint32_t)floor(w / beta / (double)factor) * factor);
    } else if ((uint64_t)h_bar * w_bar < (uint64_t)min_pixels) {
        double beta = sqrt((double)min_pixels / (h * w));
        h_bar = std::max(factor, (uint32_t)ceil(h * beta / (double)factor) * factor);
        w_bar = std::max(factor, (uint32_t)ceil(w * beta / (double)factor) * factor);
    }
    BeOmniResizeDims d;
    d.height = h_bar; d.width = w_bar;
    d.gh = h_bar / patch_size; d.gw = w_bar / patch_size;
    d.out_gh = d.gh / merge_size; d.out_gw = d.gw / merge_size;
    return d;
}

/* Strict raster (gh, gw) row-major patch extraction in CHW [3, patch, patch] layout (NEVER block-interleaved!) */
static inline std::vector<float> be_omni_minicpmv_extract_raster_patches(
    const uint8_t* rgb8, uint32_t height, uint32_t width,
    uint32_t patch_size = 14u,
    float mean_r = 0.5f, float mean_g = 0.5f, float mean_b = 0.5f,
    float std_r  = 0.5f, float std_g  = 0.5f, float std_b  = 0.5f)
{
    uint32_t gh = height / patch_size, gw = width / patch_size;
    size_t p_area = (size_t)patch_size * patch_size;
    size_t p_dim = 3u * p_area;
    std::vector<float> patches((size_t)gh * gw * p_dim, 0.0f);
    const float means[3] = {mean_r, mean_g, mean_b};
    const float inv_stds[3] = {1.0f / std_r, 1.0f / std_g, 1.0f / std_b};
    for (uint32_t pr = 0; pr < gh; ++pr) {
        for (uint32_t pc = 0; pc < gw; ++pc) {
            float* dst = &patches[(size_t)(pr * gw + pc) * p_dim];
            for (uint32_t y = 0; y < patch_size; ++y) {
                uint32_t sy = pr * patch_size + y;
                for (uint32_t x = 0; x < patch_size; ++x) {
                    uint32_t sx = pc * patch_size + x;
                    const uint8_t* px = rgb8 + ((size_t)sy * width + sx) * 3u;
                    for (uint32_t ch = 0; ch < 3u; ++ch) {
                        float v = ((float)px[ch] * (1.0f / 255.0f) - means[ch]) * inv_stds[ch];
                        dst[ch * p_area + y * patch_size + x] = v;
                    }
                }
            }
        }
    }
    return patches;
}

/* ---------- 3.3 Gemma-4 Vision Unmanaged Stored RGB8 Bilinear Resize + White Alpha Matte + SHA-256/FNV-1a ---------- */
static inline std::vector<uint8_t> be_omni_gemma4_vis_preprocess_rgba8(
    const uint8_t* src, uint32_t src_w, uint32_t src_h, uint32_t src_channels,
    uint32_t dst_w, uint32_t dst_h)
{
    if (!src || src_w == 0u || src_h == 0u || dst_w == 0u || dst_h == 0u ||
        (src_channels != 3u && src_channels != 4u)) return {};

    /* Step 1: Exact white alpha matte in integer/exact arithmetic: out = rgb * a + 255 * (1 - a) */
    std::vector<uint8_t> matted((size_t)src_h * src_w * 3u);
    if (src_channels == 4u) {
        for (size_t i = 0; i < (size_t)src_h * src_w; ++i) {
            uint32_t a = src[i * 4u + 3u];
            uint32_t inv_a = 255u - a;
            for (uint32_t c = 0; c < 3u; ++c) {
                uint32_t num = (uint32_t)src[i * 4u + c] * a + 255u * inv_a;
                matted[i * 3u + c] = (uint8_t)((num + 127u) / 255u);
            }
        }
    } else {
        memcpy(matted.data(), src, matted.size());
    }
    if (src_w == dst_w && src_h == dst_h) return matted;

    /* Step 2: Deterministic pure-C++ stored RGB8 bilinear resize (zero CoreImage float32 drift) */
    std::vector<uint8_t> out((size_t)dst_h * dst_w * 3u);
    double scale_y = (double)src_h / (double)dst_h;
    double scale_x = (double)src_w / (double)dst_w;
    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        double sy = std::max(0.0, std::min((double)(src_h - 1u), ((double)dy + 0.5) * scale_y - 0.5));
        uint32_t y0 = (uint32_t)floor(sy), y1 = std::min(y0 + 1u, src_h - 1u);
        double wy = sy - (double)y0;
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            double sx = std::max(0.0, std::min((double)(src_w - 1u), ((double)dx + 0.5) * scale_x - 0.5));
            uint32_t x0 = (uint32_t)floor(sx), x1 = std::min(x0 + 1u, src_w - 1u);
            double wx = sx - (double)x0;
            const uint8_t* p00 = &matted[((size_t)y0 * src_w + x0) * 3u];
            const uint8_t* p01 = &matted[((size_t)y0 * src_w + x1) * 3u];
            const uint8_t* p10 = &matted[((size_t)y1 * src_w + x0) * 3u];
            const uint8_t* p11 = &matted[((size_t)y1 * src_w + x1) * 3u];
            uint8_t* dp = &out[((size_t)dy * dst_w + dx) * 3u];
            for (uint32_t c = 0; c < 3u; ++c) {
                double top = (double)p00[c] * (1.0 - wx) + (double)p01[c] * wx;
                double bot = (double)p10[c] * (1.0 - wx) + (double)p11[c] * wx;
                double val = top * (1.0 - wy) + bot * wy;
                dp[c] = (uint8_t)std::max(0, std::min(255, (int)llround(val)));
            }
        }
    }
    return out;
}

static inline uint64_t be_omni_gemma4_vis_fingerprint_fnv1a64(const uint8_t* rgb8, uint32_t w, uint32_t h) {
    uint64_t hval = 14695981039346656037ULL;
    auto mix = [&](uint8_t b) { hval ^= (uint64_t)b; hval *= 1099511628211ULL; };
    for (int i = 0; i < 4; ++i) mix((uint8_t)((w >> (i * 8)) & 0xFFu));
    for (int i = 0; i < 4; ++i) mix((uint8_t)((h >> (i * 8)) & 0xFFu));
    size_t n = (size_t)w * h * 3u;
    for (size_t i = 0; i < n; ++i) mix(rgb8[i]);
    return hval;
}

/* Self-contained FIPS 180-4 SHA-256 fingerprint over stored (w, h, RGB8) bytes */
static inline std::array<uint8_t, 32> be_omni_gemma4_vis_fingerprint_sha256(const uint8_t* rgb8, uint32_t w, uint32_t h) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    uint32_t H[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    uint8_t blk[64];
    uint32_t blen = 0u;
    uint64_t total_bits = 0u;
    auto compress = [&]() {
        uint32_t W[64];
        for (int i = 0; i < 16; ++i) {
            W[i] = ((uint32_t)blk[i * 4] << 24u) | ((uint32_t)blk[i * 4 + 1] << 16u) |
                   ((uint32_t)blk[i * 4 + 2] << 8u) | (uint32_t)blk[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(W[i - 15], 7u) ^ rotr(W[i - 15], 18u) ^ (W[i - 15] >> 3u);
            uint32_t s1 = rotr(W[i - 2], 17u) ^ rotr(W[i - 2], 19u) ^ (W[i - 2] >> 10u);
            W[i] = W[i - 16] + s0 + W[i - 7] + s1;
        }
        uint32_t a=H[0], b=H[1], c=H[2], d=H[3], e=H[4], f=H[5], g=H[6], h0=H[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h0 + S1 + ch + K[i] + W[i];
            uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h0 = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        H[0]+=a; H[1]+=b; H[2]+=c; H[3]+=d; H[4]+=e; H[5]+=f; H[6]+=g; H[7]+=h0;
    };
    auto update = [&](const uint8_t* data, size_t n) {
        total_bits += (uint64_t)n * 8u;
        for (size_t i = 0; i < n; ++i) {
            blk[blen++] = data[i];
            if (blen == 64u) { compress(); blen = 0u; }
        }
    };
    uint8_t hdr[8];
    for (int i = 0; i < 4; ++i) { hdr[i] = (uint8_t)((w >> (i * 8)) & 0xFFu); hdr[4 + i] = (uint8_t)((h >> (i * 8)) & 0xFFu); }
    update(hdr, 8u);
    if (rgb8) update(rgb8, (size_t)w * h * 3u);
    blk[blen++] = 0x80u;
    if (blen > 56u) { while (blen < 64u) blk[blen++] = 0u; compress(); blen = 0u; }
    while (blen < 56u) blk[blen++] = 0u;
    for (int i = 0; i < 8; ++i) blk[56 + i] = (uint8_t)((total_bits >> ((7 - i) * 8)) & 0xFFu);
    compress();
    std::array<uint8_t, 32> dig{};
    for (int i = 0; i < 8; ++i) {
        dig[(size_t)i * 4 + 0] = (uint8_t)((H[i] >> 24u) & 0xFFu);
        dig[(size_t)i * 4 + 1] = (uint8_t)((H[i] >> 16u) & 0xFFu);
        dig[(size_t)i * 4 + 2] = (uint8_t)((H[i] >> 8u)  & 0xFFu);
        dig[(size_t)i * 4 + 3] = (uint8_t)(H[i] & 0xFFu);
    }
    return dig;
}

/* ---------- 3.4 Per-Cache M-RoPE State (BePerCacheMRoPE) & Delimiter-Bounded Media Scatter Planner ---------- */
enum BeOmniModality : uint32_t { BE_OMNI_MOD_NONE = 0u, BE_OMNI_MOD_VISION = 1u, BE_OMNI_MOD_AUDIO = 2u };

struct BeOmniDelimiters {
    uint32_t image_start = 248078u; /* <image> */
    uint32_t image_end   = 248079u; /* </image> */
    uint32_t slice_start = 248080u; /* <slice> */
    uint32_t slice_end   = 248081u; /* </slice> */
    uint32_t audio_start = 248070u; /* <|audio_start|> */
    uint32_t audio_end   = 248071u; /* <|audio_end|> */
    uint32_t image_pad   = 248056u; /* <|image_pad|> */
    uint32_t audio_pad   = 248076u; /* <|audio_pad|> */
    uint32_t unk_pad     = 0u;      /* shared <unk> placeholder when used inside delimiters */
    bool use_unk_pad     = true;
};

struct BeOmniScatterSpan {
    BeOmniModality modality = BE_OMNI_MOD_NONE;
    uint32_t token_start = 0u;
    uint32_t count = 0u;
    uint32_t item_index = 0u; /* index within vision or audio item list */
};

struct BeOmniScatterPlan {
    std::vector<BeOmniScatterSpan> spans;
    std::vector<uint32_t> vision_dst_positions;
    std::vector<uint32_t> audio_dst_positions;
    uint32_t vision_items = 0u;
    uint32_t audio_items = 0u;
};

/* Plans chronological audio vs vision scatter positions across both distinct pads and shared <unk> delimiters */
static inline BeOmniScatterPlan be_omni_plan_media_scatter(
    const std::vector<uint32_t>& token_ids,
    const BeOmniDelimiters& d)
{
    BeOmniScatterPlan plan;
    BeOmniModality scope = BE_OMNI_MOD_NONE;
    size_t i = 0;
    while (i < token_ids.size()) {
        uint32_t tid = token_ids[i];
        if (tid == d.image_start || tid == d.slice_start) { scope = BE_OMNI_MOD_VISION; ++i; continue; }
        if (tid == d.image_end   || tid == d.slice_end)   { scope = BE_OMNI_MOD_NONE;   ++i; continue; }
        if (tid == d.audio_start)                         { scope = BE_OMNI_MOD_AUDIO;  ++i; continue; }
        if (tid == d.audio_end)                           { scope = BE_OMNI_MOD_NONE;   ++i; continue; }

        BeOmniModality tok_mod = BE_OMNI_MOD_NONE;
        if (tid == d.image_pad) tok_mod = BE_OMNI_MOD_VISION;
        else if (tid == d.audio_pad) tok_mod = BE_OMNI_MOD_AUDIO;
        else if (d.use_unk_pad && tid == d.unk_pad && scope != BE_OMNI_MOD_NONE) tok_mod = scope;

        if (tok_mod != BE_OMNI_MOD_NONE) {
            uint32_t start = (uint32_t)i;
            uint32_t item_idx = (tok_mod == BE_OMNI_MOD_VISION) ? plan.vision_items++ : plan.audio_items++;
            while (i < token_ids.size()) {
                uint32_t t2 = token_ids[i];
                bool match = (tok_mod == BE_OMNI_MOD_VISION)
                    ? (t2 == d.image_pad || (d.use_unk_pad && t2 == d.unk_pad && scope == BE_OMNI_MOD_VISION))
                    : (t2 == d.audio_pad || (d.use_unk_pad && t2 == d.unk_pad && scope == BE_OMNI_MOD_AUDIO));
                if (!match) break;
                if (tok_mod == BE_OMNI_MOD_VISION) plan.vision_dst_positions.push_back((uint32_t)i);
                else plan.audio_dst_positions.push_back((uint32_t)i);
                ++i;
            }
            plan.spans.push_back({tok_mod, start, (uint32_t)i - start, item_idx});
            continue;
        }
        ++i;
    }
    return plan;
}

/* Canvas 3D M-RoPE Position Builder:
 * Text & audio tokens get (p, p, p); each vision span with grid (out_gh, out_gw) gets
 * canvas 2D coordinates (t=base, h=base+r, w=base+c) and advances base by max(out_gh, out_gw). */
struct BeOmniCanvasMRoPEPositions {
    std::vector<int32_t> pos_t, pos_h, pos_w;
    int32_t rope_delta = 0; /* decode_pos = seq_pos + rope_delta */
};

static inline BeOmniCanvasMRoPEPositions be_omni_build_canvas_mrope_positions(
    uint32_t total_tokens,
    const std::vector<BeOmniScatterSpan>& spans,
    const std::vector<std::pair<uint32_t, uint32_t>>& vision_grids) /* (out_gh, out_gw) per vision item */
{
    BeOmniCanvasMRoPEPositions out;
    out.pos_t.resize(total_tokens, 0);
    out.pos_h.resize(total_tokens, 0);
    out.pos_w.resize(total_tokens, 0);

    std::unordered_map<uint32_t, const BeOmniScatterSpan*> vspan_by_start;
    for (const auto& sp : spans) {
        if (sp.modality == BE_OMNI_MOD_VISION) vspan_by_start[sp.token_start] = &sp;
    }

    int32_t cur_pos = 0;
    uint32_t i = 0;
    while (i < total_tokens) {
        auto it = vspan_by_start.find(i);
        if (it != vspan_by_start.end() && it->second->item_index < vision_grids.size()) {
            const auto& sp = *it->second;
            uint32_t gh = vision_grids[sp.item_index].first;
            uint32_t gw = vision_grids[sp.item_index].second;
            uint32_t n = std::min(sp.count, total_tokens - i);
            for (uint32_t k = 0; k < n; ++k) {
                uint32_t r = (gw > 0u) ? (k / gw) : 0u;
                uint32_t c = (gw > 0u) ? (k % gw) : 0u;
                out.pos_t[i + k] = cur_pos;
                out.pos_h[i + k] = cur_pos + (int32_t)r;
                out.pos_w[i + k] = cur_pos + (int32_t)c;
            }
            cur_pos += (int32_t)std::max(gh, gw);
            i += n;
        } else {
            out.pos_t[i] = cur_pos;
            out.pos_h[i] = cur_pos;
            out.pos_w[i] = cur_pos;
            ++cur_pos;
            ++i;
        }
    }
    out.rope_delta = cur_pos - (int32_t)total_tokens;
    return out;
}

/* Per-Cache M-RoPE State (isolates rope_deltas across concurrent/cached conversation slots) */
struct BePerCacheMRoPE {
    struct SlotState {
        int32_t rope_delta = 0;
        uint32_t prompt_tokens = 0u;
        uint64_t media_digest = 0u;
    };
    std::unordered_map<uint64_t, SlotState> slots;

    void set_slot(uint64_t slot_id, int32_t rope_delta, uint32_t prompt_tokens, uint64_t media_digest = 0u) {
        slots[slot_id] = {rope_delta, prompt_tokens, media_digest};
    }
    int32_t get_delta(uint64_t slot_id) const {
        auto it = slots.find(slot_id);
        return (it != slots.end()) ? it->second.rope_delta : 0;
    }
    int32_t decode_position(uint64_t slot_id, uint32_t seq_pos) const {
        return (int32_t)seq_pos + get_delta(slot_id);
    }
    void reset_slot(uint64_t slot_id) { slots[slot_id] = SlotState{}; }
    void evict_slot(uint64_t slot_id) { slots.erase(slot_id); }
};

/* YaRN rotary attention scaling magnitude helper: mscale = 0.1 * ln(factor) + 1.0 (1.0 when factor <= 1.0) */
static inline float be_omni_yarn_rotary_magnitude(float factor, float mscale = 1.0f, float mscale_all_dim = 0.0f) {
    if (factor <= 1.0f) return 1.0f;
    auto ms = [&](float m) -> float { return (m <= 0.0f) ? 1.0f : (0.1f * m * logf(factor) + 1.0f); };
    if (mscale_all_dim > 0.0f) return ms(mscale) / ms(mscale_all_dim);
    return ms(mscale);
}

/* ============================================================================
 * 4. Unified Omnimodal GPU Context (M5 Metal 4.0 NAX + M1–M4 Metal 3.2)
 * ============================================================================ */
struct BeOmniLin {
    id<MTLBuffer> w_f16 = nil, bias = nil;
    uint32_t N = 0, K = 0;
};

struct BeOmniTowerCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil, lib4 = nil;
    bool has_nax = false;
    id<MTLComputePipelineState> p_gelu_f16, p_gelu_bf16, p_im2c, p_chunk_sdpa, p_avgpool;
    id<MTLComputePipelineState> p_wingath, p_mrope, p_g4ln, p_scatter, p_lin;
    id<MTLComputePipelineState> p_nax_f2h = nil, p_nax_f16 = nil;
    id<MTLBuffer> dummy = nil, b_xh = nil;
    size_t x_cap = 0;

    bool init(id<MTLDevice> existing_dev = nil, id<MTLCommandQueue> existing_q = nil, BeMetalAotLibraryCache *aot_cache = nullptr) {
        dev = existing_dev ? existing_dev : MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = existing_q ? existing_q : [dev newCommandQueue];
        if (!queue) return false;

        const bool force_jit = be_metal_force_jit();
        const char* alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        std::unique_ptr<BeMetalAotLibraryCache> local_aot;
        if (!aot_cache && !force_jit) {
            local_aot = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        BeMetalAotLibraryCache* eff_aot = aot_cache ? aot_cache : local_aot.get();

        NSError* err = nil;
        lib = nil;
        if (eff_aot) {
            BeMetalLoadOptions lo;
            lo.want_nax = false;
            lo.fast_math = true;
            lo.force_jit = force_jit;
            lo.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo.aot_dir = alt_aot;
            lib = eff_aot->load_library("omnimodal", kMetalOmniTowersMSL, std::strlen(kMetalOmniTowersMSL), lo, nullptr, &err);
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalOmniTowersMSL]
                                    options:[[MTLCompileOptions alloc] init] error:&err];
        }
        if (!lib) {
            fprintf(stderr, "[OMNI] Metal 3 MSL error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char* n) -> id<MTLComputePipelineState> {
            if (eff_aot) return eff_aot->get_pso("omnimodal", lib, n, false);
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:n]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_gelu_f16   = mk("be_omni_safe_gelu_tanh_f16");
        p_gelu_bf16  = mk("be_omni_safe_gelu_tanh_bf16");
        p_im2c       = mk("be_omni_minicpmo_audio_conv1d_im2col");
        p_chunk_sdpa = mk("be_omni_minicpmo_audio_chunk_sdpa");
        p_avgpool    = mk("be_omni_avg_pool1d_dim");
        p_wingath    = mk("be_omni_minicpmv_window_gather");
        p_mrope      = mk("be_omni_mrope_canvas_with_magnitude");
        p_g4ln       = mk("be_omni_gemma4_vis_layernorm");
        p_scatter    = mk("be_omni_scatter_rows");
        p_lin        = mk("be_omni_linear_f16_sg");
        dummy        = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (!dummy) return false;
        memset([dummy contents], 0, 64);

        has_nax = be_metal_device_supports_nax(dev);
        if (has_nax) {
            NSError* e4 = nil;
            lib4 = nil;
            if (eff_aot) {
                BeMetalLoadOptions lo4;
                lo4.want_nax = true;
                lo4.fast_math = true;
                lo4.force_jit = force_jit;
                lo4.background_aot_compile = !force_jit;
                if (alt_aot && alt_aot[0]) lo4.aot_dir = alt_aot;
                lib4 = eff_aot->load_library("omnimodal", kMetalOmniTowersNaxMSL, std::strlen(kMetalOmniTowersNaxMSL), lo4, nullptr, &e4);
            }
            if (!lib4) {
                MTLCompileOptions* o4 = [[MTLCompileOptions alloc] init];
                o4.languageVersion = (MTLLanguageVersion)0x40000;
                lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalOmniTowersNaxMSL] options:o4 error:&e4];
            }
            if (lib4) {
                if (eff_aot) {
                    p_nax_f2h = eff_aot->get_pso("omnimodal", lib4, "be_omni_nax_f32_to_f16", true);
                    p_nax_f16 = eff_aot->get_pso("omnimodal", lib4, "be_omni_nax_f16_64x128", true);
                } else {
                    id<MTLFunction> fn_f2h = [lib4 newFunctionWithName:@"be_omni_nax_f32_to_f16"];
                    id<MTLFunction> fn_f16 = [lib4 newFunctionWithName:@"be_omni_nax_f16_64x128"];
                    p_nax_f2h = fn_f2h ? [dev newComputePipelineStateWithFunction:fn_f2h error:nil] : nil;
                    p_nax_f16 = fn_f16 ? [dev newComputePipelineStateWithFunction:fn_f16 error:nil] : nil;
                }
                if (!p_nax_f2h || !p_nax_f16) has_nax = false;
            } else {
                has_nax = false;
            }
        }
        if (local_aot && !force_jit) (void)local_aot->save_archives();
        return (p_gelu_f16 != nil && p_gelu_bf16 != nil && p_im2c != nil && p_chunk_sdpa != nil &&
                p_avgpool != nil && p_wingath != nil && p_mrope != nil && p_g4ln != nil &&
                p_scatter != nil && p_lin != nil && dummy != nil);
    }

    bool ensure_x(size_t elems) {
        if (elems > x_cap) {
            id<MTLBuffer> nb = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            if (!nb) return false;
            b_xh = nb;
            x_cap = elems;
        }
        return (b_xh != nil);
    }

    BeOmniLin make_lin(const std::vector<float>& w, const std::vector<float>* bias, uint32_t N, uint32_t K) {
        BeOmniLin L; L.N = N; L.K = K;
        if (N == 0u || K == 0u || w.size() < (size_t)N * K) return L;
        L.w_f16 = [dev newBufferWithLength:(size_t)N * K * 2 options:MTLResourceStorageModeShared];
        if (!L.w_f16) return L;
        __fp16* d = (__fp16*)[L.w_f16 contents];
        for (size_t i = 0; i < (size_t)N * K; ++i) d[i] = (__fp16)std::max(-65504.0f, std::min(65504.0f, w[i]));
        if (bias && !bias->empty()) {
            L.bias = [dev newBufferWithBytes:bias->data() length:bias->size() * 4 options:MTLResourceStorageModeShared];
        }
        return L;
    }

    void enc_lin(id<MTLComputeCommandEncoder> enc, const BeOmniLin& L, id<MTLBuffer> xb, id<MTLBuffer> yb,
                 uint32_t M, uint32_t act = 0u, float rsc = 0.0f)
    {
        if (M == 0u || L.N == 0u || L.K == 0u || !L.w_f16) return;
        struct { uint32_t M, N, K, hb, act; float rsc; } lp = { M, L.N, L.K, L.bias ? 1u : 0u, act, rsc };
        if (has_nax && L.N >= 32u && L.K >= 64u && (L.K & 15u) == 0u && ensure_x((size_t)M * L.K)) {
            uint32_t nx = M * L.K;
            [enc setComputePipelineState:p_nax_f2h];
            [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:b_xh offset:0 atIndex:1]; [enc setBytes:&nx length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nx + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:p_nax_f16];
            [enc setBuffer:b_xh offset:0 atIndex:0]; [enc setBuffer:L.w_f16 offset:0 atIndex:1];
            [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:2]; [enc setBuffer:yb offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((L.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:p_lin];
        [enc setBuffer:L.w_f16 offset:0 atIndex:0]; [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:1];
        [enc setBuffer:xb offset:0 atIndex:2]; [enc setBuffer:yb offset:0 atIndex:3]; [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((L.N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_safe_gelu_f16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t n) {
        if (n == 0u) return;
        [enc setComputePipelineState:p_gelu_f16];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:y offset:0 atIndex:1]; [enc setBytes:&n length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_safe_gelu_bf16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t n) {
        if (n == 0u) return;
        [enc setComputePipelineState:p_gelu_bf16];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:y offset:0 atIndex:1]; [enc setBytes:&n length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    uint32_t enc_audio_conv1d(id<MTLComputeCommandEncoder> enc, const BeOmniLin& cv, id<MTLBuffer> x, id<MTLBuffer> col,
                              id<MTLBuffer> y, uint32_t T_in, uint32_t C_in, uint32_t K, uint32_t stride, uint32_t pad, uint32_t act = 1u)
    {
        uint32_t T_out = (T_in + 2u * pad - K) / stride + 1u;
        struct { uint32_t ti, ci, to, K, st, pad; } cp = { T_in, C_in, T_out, K, stride, pad };
        [enc setComputePipelineState:p_im2c];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:col offset:0 atIndex:1]; [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(T_out * C_in * K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_lin(enc, cv, col, y, T_out, act, 0.0f);
        return T_out;
    }

    void enc_audio_chunk_sdpa(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v,
                              id<MTLBuffer> out, uint32_t T, uint32_t H, uint32_t Hd, uint32_t chunk_size, int32_t num_left_chunks)
    {
        if (T == 0u) return;
        struct { uint32_t T, H, Hd; float sc; uint32_t cs; int32_t nlc; } sp = {
            T, H, Hd, 1.0f / sqrtf((float)Hd), chunk_size, num_left_chunks
        };
        [enc setComputePipelineState:p_chunk_sdpa];
        [enc setBuffer:q offset:0 atIndex:0]; [enc setBuffer:k offset:0 atIndex:1];
        [enc setBuffer:v offset:0 atIndex:2]; [enc setBuffer:out offset:0 atIndex:3]; [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    /* Post-projector AvgPool1d(step=5): applies audio_projection_layer (ReLU MLP) BEFORE AvgPool1d! */
    uint32_t enc_minicpmo_audio_proj_then_pool(
        id<MTLComputeCommandEncoder> enc,
        const BeOmniLin& proj1, const BeOmniLin& proj2,
        id<MTLBuffer> enc_out, id<MTLBuffer> proj_mid, id<MTLBuffer> proj_out, id<MTLBuffer> pooled_out,
        uint32_t T_enc, uint32_t pool_step = 5u, bool ceil_mode = false)
    {
        enc_lin(enc, proj1, enc_out, proj_mid, T_enc, 4u /* ReLU */, 0.0f);
        enc_lin(enc, proj2, proj_mid, proj_out, T_enc, 0u, 0.0f);
        uint32_t T_out = ceil_mode ? ((T_enc + pool_step - 1u) / pool_step) : std::max<uint32_t>(1u, T_enc / pool_step);
        struct { uint32_t ti, to, D, st; } pp = { T_enc, T_out, proj2.N, pool_step };
        [enc setComputePipelineState:p_avgpool];
        [enc setBuffer:proj_out offset:0 atIndex:0]; [enc setBuffer:pooled_out offset:0 atIndex:1]; [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(proj2.N, T_out, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        return T_out;
    }

    void enc_window_gather(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> y,
                           uint32_t gh, uint32_t gw, uint32_t D, uint32_t win = 2u)
    {
        uint32_t out_rows = (gh / win) * (gw / win);
        uint32_t out_cols = win * win * D;
        struct { uint32_t gh, gw, D, win; } wp = { gh, gw, D, win };
        [enc setComputePipelineState:p_wingath];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:y offset:0 atIndex:1]; [enc setBytes:&wp length:sizeof(wp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(out_cols, out_rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }

    void be_omni_encode_mrope_with_magnitude(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, id<MTLBuffer> out,
        id<MTLBuffer> pos_t, id<MTLBuffer> pos_h, id<MTLBuffer> pos_w,
        id<MTLBuffer> inv_f, id<MTLBuffer> nw,
        uint32_t tokens, uint32_t heads, uint32_t head_dim, uint32_t rot_dim,
        uint32_t sec0, uint32_t sec1, uint32_t sec2, bool interleaved,
        float rotary_magnitude, float norm_eps = 1e-6f, float norm_w_off = 0.0f)
    {
        if (tokens == 0u || heads == 0u) return;
        struct {
            uint32_t tokens, heads, hd, rd, s0, s1, s2, il;
            float mag, eps, woff; uint32_t hn;
        } mp = {
            tokens, heads, head_dim, rot_dim, sec0, sec1, sec2, interleaved ? 1u : 0u,
            rotary_magnitude, norm_eps, norm_w_off, nw ? 1u : 0u
        };
        [enc setComputePipelineState:p_mrope];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:out offset:0 atIndex:1];
        [enc setBuffer:pos_t offset:0 atIndex:2]; [enc setBuffer:pos_h offset:0 atIndex:3];
        [enc setBuffer:pos_w offset:0 atIndex:4]; [enc setBuffer:inv_f offset:0 atIndex:5];
        [enc setBuffer:(nw ? nw : dummy) offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(heads, tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_gemma4_vis_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b,
                                  id<MTLBuffer> y, uint32_t M, uint32_t D, float eps = BE_OMNI_GEMMA4_VIS_LN_EPS)
    {
        if (M == 0u || D == 0u) return;
        struct { uint32_t M, D; float eps; uint32_t hw, hb; } lp = { M, D, eps, w ? 1u : 0u, b ? 1u : 0u };
        [enc setComputePipelineState:p_g4ln];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:(w ? w : dummy) offset:0 atIndex:1];
        [enc setBuffer:(b ? b : dummy) offset:0 atIndex:2]; [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_scatter_rows(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst_pos,
                          id<MTLBuffer> dst, uint32_t N_src, uint32_t S_dst, uint32_t D)
    {
        if (N_src == 0u || D == 0u) return;
        struct { uint32_t ns, sd, D; } sp = { N_src, S_dst, D };
        [enc setComputePipelineState:p_scatter];
        [enc setBuffer:src offset:0 atIndex:0]; [enc setBuffer:dst_pos offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2]; [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, N_src, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
};
