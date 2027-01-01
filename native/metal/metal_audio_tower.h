#pragma once
/*
 * metal_audio_tower.h — Native Apple Silicon Metal Gemma-4 E-Series Omnimodal Audio Conformer
 * (`gemma4_audio`, E2B / E4B) for M1–M4 Metal 3 & M5 Metal 4.0 NAX.
 *
 * Implements exact HF / Gemma-4 USM Conformer parity in a single GPU CommandBuffer:
 *   1. Zero-dependency 16 kHz mono WAV reader (PCM16 / IEEE F32 + stereo downmix + resample)
 *      & exact 128-bin HTK log-mel extractor (frame=320, hop=160, fft=512, semicausal pad=160,
 *      periodic Hann window, magnitude spectrum, mel_floor=1e-3).
 *   2. Fused GPU Conv2D(k=3, s=2, p=1) + biasless LayerNorm + ReLU (1 -> 128 -> 32)
 *      + `input_proj_linear` (1024 -> hidden=1024), subsampling T -> ceil(T/4).
 *   3. 12 Clipped Conformer Layers (hidden=1024, 8 heads, D=128):
 *        - Macaron FFN1 (0.5x residual) w/ scalar input/output clipping
 *        - Zero-DRAM-Score-Matrix Fused Local SWA RelPos Attention (chunk=12, left=13, right=0,
 *          softcap=50 tanh, per_dim_scale softplus qScale, kScale, exact FP32 online softmax, 0 B TG SRAM!)
 *        - Fused Causal Depthwise Conv1d (k=5, left_pad=4) + GradClip + RMSNorm + SiLU (LConv1d)
 *        - Macaron FFN2 (0.5x residual) + GradClip + RMSNorm
 *   4. `output_proj` (1024 -> 1536, bias) + `embed_audio` (rmsNormNoScale -> Linear(1536 -> H_text)).
 *   5. Zero-copy GPU scatter (`be_g4a_scatter_emb`) into LLM `b_x` at `audio_token_id` + 64-bit
 *      `cur_media_hash` for strict prefix-cache isolation across distinct audio clips.
 *
 * Dual-Path GPU GEMM:
 *   - Apple M5 Metal 4.0 NAX: `be_g4a_nax_gemm_f16` (`64x128`, `execution_simdgroups<4>`, 0 B TG SRAM, 58 TF!)
 *   - Apple M1–M4 Metal 3:    `be_g4a_m3_gemm_f16`  (`32x64` `simdgroup_half8x8`, 6,912 B <= 8 KiB GOLD TG SRAM, 0 BC, 0 B alloca!)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const char* kMetalAudioTowerMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float g4a_silu(float x) { return x / (1.0f + metal::precise::exp(-x)); }
inline float g4a_sigmoid(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
inline float g4a_softplus(float x) {
    return (x > 20.0f) ? x : metal::precise::log(1.0f + metal::precise::exp(x));
}

/* 1. Fused Conv2D(k=3, s=2, p=1, no bias) + biasless Channel LayerNorm + ReLU
 *    Input:  [T_in, F_in, C_in] float32
 *    Weight: [C_out, 3, 3, C_in] float32
 *    NormW:  [C_out] float32
 *    Output: [T_out, F_out, C_out] float32
 *    1 TG per (t_out, f_out), 128 threads (C_out <= 128), 64 B TG SRAM, 0 B alloca! */
struct G4aConv2dP { uint T_in; uint F_in; uint C_in; uint T_out; uint F_out; uint C_out; float eps; };
kernel void be_g4a_conv2d_ln_relu(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *nw [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant G4aConv2dP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint f_out = tgid.x, t_out = tgid.y;
    if (f_out >= p.F_out || t_out >= p.T_out) return;
    threadgroup float sm_m[4], sm_v[4];
    float acc = 0.0f;
    if (tid < p.C_out) {
        device const float *wo = w + ulong(tid) * 9u * p.C_in;
        int t_base = int(t_out) * 2 - 1;
        int f_base = int(f_out) * 2 - 1;
        for (uint kh = 0u; kh < 3u; ++kh) {
            int ti = t_base + int(kh);
            if (ti < 0 || ti >= int(p.T_in)) continue;
            for (uint kw = 0u; kw < 3u; ++kw) {
                int fi = f_base + int(kw);
                if (fi < 0 || fi >= int(p.F_in)) continue;
                device const float *xp = x + (ulong(ti) * p.F_in + ulong(fi)) * p.C_in;
                device const float *wp = wo + (kh * 3u + kw) * p.C_in;
                uint c = 0u;
                for (; c + 3u < p.C_in; c += 4u) {
                    acc = fma(xp[c + 0u], wp[c + 0u], acc);
                    acc = fma(xp[c + 1u], wp[c + 1u], acc);
                    acc = fma(xp[c + 2u], wp[c + 2u], acc);
                    acc = fma(xp[c + 3u], wp[c + 3u], acc);
                }
                for (; c < p.C_in; ++c) acc = fma(xp[c], wp[c], acc);
            }
        }
    }
    float v_in = (tid < p.C_out) ? acc : 0.0f;
    float s1 = simd_sum(v_in);
    if (lane == 0u) sm_m[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tm = simd_sum((lane < 4u) ? sm_m[lane] : 0.0f) / float(p.C_out);
        if (lane == 0u) sm_m[0] = tm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm_m[0];
    float diff = (tid < p.C_out) ? (v_in - mean) : 0.0f;
    float s2 = simd_sum(diff * diff);
    if (lane == 0u) sm_v[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = simd_sum((lane < 4u) ? sm_v[lane] : 0.0f) / float(p.C_out);
        if (lane == 0u) sm_v[0] = rsqrt(max(tv, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.C_out) {
        float out_v = diff * sm_v[0] * nw[tid];
        y[(ulong(t_out) * p.F_out + f_out) * p.C_out + tid] = max(out_v, 0.0f);
    }
}

/* 2. Fused GradClip + RMSNorm (has_w=1: AudioRMSNorm; has_w=0: rmsNormNoScale) */
struct G4aRmsP { uint M; uint D; float eps; float gclip; uint has_w; };
kernel void be_g4a_clip_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant G4aRmsP &p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm[8];
    device const float *xr = x + ulong(m) * p.D;
    device float *yr = y + ulong(m) * p.D;
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float v = clamp(xr[d], -p.gclip, p.gclip);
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
    float inv = sm[0];
    for (uint d = tid; d < p.D; d += 256u) {
        float v = clamp(xr[d], -p.gclip, p.gclip) * inv;
        yr[d] = (p.has_w != 0u) ? (v * w[d]) : v;
    }
}

/* 3. Scaled Residual Add: dst[i] = res[i] + alpha * x[i] */
struct G4aScaleAddP { uint n; float alpha; };
kernel void be_g4a_scale_add(
    device const float *res [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant G4aScaleAddP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    dst[gid] = fma(p.alpha, x[gid], res[gid]);
}

/* 4. GLU Activation: out[t, d] = in[t, d] * sigmoid(in[t, d + H]) */
struct G4aGluP { uint T; uint H; };
kernel void be_g4a_glu(
    device const float *in_x [[buffer(0)]],
    device float *out_y [[buffer(1)]],
    constant G4aGluP &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, t = gid.y;
    if (d >= p.H || t >= p.T) return;
    ulong base = ulong(t) * (p.H * 2u);
    out_y[ulong(t) * p.H + d] = in_x[base + d] * g4a_sigmoid(in_x[base + p.H + d]);
}

/* 5. Fused Causal Depthwise Conv1d (left_pad = K-1) + GradClip + RMSNorm + SiLU!
 *    1 TG per time frame t (256 threads), 32 B TG SRAM, 0 B alloca, ZERO intermediate DRAM! */
struct G4aDwConvP { uint T; uint H; uint K; float eps; float gclip; };
kernel void be_g4a_causal_dwconv_norm_silu(
    device const float *x [[buffer(0)]],   /* [T, H] */
    device const float *w [[buffer(1)]],   /* [H, K] */
    device const float *nw [[buffer(2)]],  /* [H] */
    device float *y [[buffer(3)]],         /* [T, H] */
    constant G4aDwConvP &p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float sm[8];
    uint left_pad = p.K - 1u;
    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float acc = 0.0f;
        device const float *wd = w + ulong(d) * p.K;
        for (uint k = 0u; k < p.K; ++k) {
            int ti = int(t) + int(k) - int(left_pad);
            if (ti >= 0 && ti < int(p.T)) {
                acc = fma(x[ulong(ti) * p.H + d], wd[k], acc);
            }
        }
        float vc = clamp(acc, -p.gclip, p.gclip);
        y[ulong(t) * p.H + d] = vc;
        ss = fma(vc, vc, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint d = tid; d < p.H; d += 256u) {
        float v = y[ulong(t) * p.H + d] * inv * nw[d];
        y[ulong(t) * p.H + d] = g4a_silu(v);
    }
}

/* 6. Zero-DRAM-Score-Matrix Fused Local SWA RelPos Attention (exact FP32 parity w/ Gemma4AudioAttention!)
 *    1 simdgroup (32 threads) per (t, h), D <= 128 (4 elems/lane in registers!), 0 B TG SRAM, 0 B alloca! */
struct G4aAttnP {
    uint T; uint num_heads; uint head_dim;
    uint max_past; uint max_future; uint pos_len;
    float q_scale; float k_scale; float softcap;
};
kernel void be_g4a_swa_relpos_attn(
    device const float *Q [[buffer(0)]],       /* [T, H] */
    device const float *K [[buffer(1)]],       /* [T, H] */
    device const float *V [[buffer(2)]],       /* [T, H] */
    device const float *relK [[buffer(3)]],    /* [pos_len, H] */
    device const float *pds [[buffer(4)]],     /* [head_dim] per_dim_scale */
    device float *O [[buffer(5)]],             /* [T, H] */
    constant G4aAttnP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, t = tgid.y;
    if (h >= p.num_heads || t >= p.T) return;
    uint H = p.num_heads * p.head_dim;
    uint D = p.head_dim;
    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    ulong qbase = ulong(t) * H + ulong(h) * D;
    float q0 = (d0 < D) ? (Q[qbase + d0] * g4a_softplus(pds[d0]) * p.q_scale) : 0.0f;
    float q1 = (d1 < D) ? (Q[qbase + d1] * g4a_softplus(pds[d1]) * p.q_scale) : 0.0f;
    float q2 = (d2 < D) ? (Q[qbase + d2] * g4a_softplus(pds[d2]) * p.q_scale) : 0.0f;
    float q3 = (d3 < D) ? (Q[qbase + d3] * g4a_softplus(pds[d3]) * p.q_scale) : 0.0f;

    int k_lo = max(0, int(t) - int(p.max_past) + 1);
    int k_hi = min(int(p.T) - 1, int(t) + max(0, int(p.max_future) - 1));
    float m_max = -1e30f, l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float inv_cap = 1.0f / p.softcap;

    for (int kp = k_lo; kp <= k_hi; ++kp) {
        ulong kbase = ulong(kp) * H + ulong(h) * D;
        float k0 = (d0 < D) ? (K[kbase + d0] * p.k_scale) : 0.0f;
        float k1 = (d1 < D) ? (K[kbase + d1] * p.k_scale) : 0.0f;
        float k2 = (d2 < D) ? (K[kbase + d2] * p.k_scale) : 0.0f;
        float k3 = (d3 < D) ? (K[kbase + d3] * p.k_scale) : 0.0f;
        float dot_ac = fma(q0, k0, fma(q1, k1, fma(q2, k2, q3 * k3)));

        int p_idx = int(p.max_past) - (int(t) - kp);
        float dot_bd = 0.0f;
        if (p_idx >= 0 && uint(p_idx) < p.pos_len) {
            ulong rbase = ulong(p_idx) * H + ulong(h) * D;
            float r0 = (d0 < D) ? relK[rbase + d0] : 0.0f;
            float r1 = (d1 < D) ? relK[rbase + d1] : 0.0f;
            float r2 = (d2 < D) ? relK[rbase + d2] : 0.0f;
            float r3 = (d3 < D) ? relK[rbase + d3] : 0.0f;
            dot_bd = fma(q0, r0, fma(q1, r1, fma(q2, r2, q3 * r3)));
        }
        float score = simd_sum(dot_ac + dot_bd);
        score = metal::precise::tanh(score * inv_cap) * p.softcap;

        float m_new = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? metal::precise::exp(m_max - m_new) : 0.0f;
        float w_e   = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, w_e);
        m_max = m_new;

        float v0 = (d0 < D) ? V[kbase + d0] : 0.0f;
        float v1 = (d1 < D) ? V[kbase + d1] : 0.0f;
        float v2 = (d2 < D) ? V[kbase + d2] : 0.0f;
        float v3 = (d3 < D) ? V[kbase + d3] : 0.0f;
        o0 = fma(o0, alpha, w_e * v0);
        o1 = fma(o1, alpha, w_e * v1);
        o2 = fma(o2, alpha, w_e * v2);
        o3 = fma(o3, alpha, w_e * v3);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (d0 < D) O[qbase + d0] = o0 * inv_l;
    if (d1 < D) O[qbase + d1] = o1 * inv_l;
    if (d2 < D) O[qbase + d2] = o2 * inv_l;
    if (d3 < D) O[qbase + d3] = o3 * inv_l;
}

/* 7. Clipped Float32 -> Half16 Activation Prep for M5 NAX GEMM */
struct G4aClipF2HP { uint n; float in_min; float in_max; };
kernel void be_g4a_clip_f2h(
    device const float *x [[buffer(0)]],
    device half *xh [[buffer(1)]],
    constant G4aClipF2HP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float v = clamp(x[gid], p.in_min, p.in_max);
    xh[gid] = half(clamp(v, -65504.0f, 65504.0f));
}

/* 8. Metal 3 Universal FP16 Tiled GEMM (BM=32, BN=64, BK=32, 6,912 B <= 8 KiB GOLD TG SRAM, 0 BC, 0 B alloca!)
 *    Supports fused input clamp, bias, output clamp, and optional SiLU! */
struct G4aGemmP {
    uint M; uint N; uint K; uint has_bias; uint act_silu;
    float in_min; float in_max; float out_min; float out_max;
};
kernel void be_g4a_m3_gemm_f16(
    device const float *x [[buffer(0)]],
    device const half *w [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant G4aGemmP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 6,912 B (6.75 KiB <= 8 KiB GOLD 4 TG/c, 0 bank conflicts):
     * sX[32*36] (2,304 B) + sW[64*36] (4,608 B) half during K-loop, aliased with sOut[4*64] float (1,024 B) epilogue! */
    threadgroup float sh_mem[48][36];
    threadgroup half *sX = (threadgroup half *)&sh_mem[0][0];
    threadgroup half *sW = sX + 32u * 36u;
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    uint sg_m = sg >> 1u, sg_n = sg & 1u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float lo_x = max(p.in_min, -65504.0f), hi_x = min(p.in_max, 65504.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 32 lanes cover 1 full row (k=0..31) -> 100% coalesced DRAM reads & 0 SMEM bank conflicts! */
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5u, k = idx & 31u;
            uint gm = m0 + r, gk = k0 + k;
            float xv = (gm < p.M && gk < p.K) ? clamp(x[ulong(gm) * p.K + gk], lo_x, hi_x) : 0.0f;
            sX[r * 36u + k] = half(xv);
        }
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 5u, k = idx & 31u;
            uint gn = n0 + r, gk = k0 + k;
            sW[r * 36u + k] = (gn < p.N && gk < p.K) ? w[ulong(gn) * p.K + gk] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 36u + ks, 36u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 36u + ks, 36u);
            simdgroup_load(mb0, sW + (sg_n * 32u + 0u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg_n * 32u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
            simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
            simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
            simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
            simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
            simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
            simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
            simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *my_out = (&sh_mem[0][0]) + sg * 64u;
    #define G4A_STORE_8X8(ACC, RM, CN) do { \
        simdgroup_store((ACC), my_out, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint e = lane; e < 64u; e += 32u) { \
            uint r = m0 + sg_m * 16u + (RM) + (e >> 3u); \
            uint c = n0 + sg_n * 32u + (CN) + (e & 7u); \
            if (r < p.M && c < p.N) { \
                float v = my_out[e]; \
                if (p.has_bias != 0u) v += bias[c]; \
                v = clamp(v, p.out_min, p.out_max); \
                if (p.act_silu != 0u) v = g4a_silu(v); \
                y[ulong(r) * p.N + c] = v; \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    G4A_STORE_8X8(c00, 0u, 0u);  G4A_STORE_8X8(c01, 0u, 8u);
    G4A_STORE_8X8(c02, 0u, 16u); G4A_STORE_8X8(c03, 0u, 24u);
    G4A_STORE_8X8(c10, 8u, 0u);  G4A_STORE_8X8(c11, 8u, 8u);
    G4A_STORE_8X8(c12, 8u, 16u); G4A_STORE_8X8(c13, 8u, 24u);
    #undef G4A_STORE_8X8
}

/* 9. Zero-Copy GPU Audio Token Scatter into LLM b_x [M, H_llm] at matching audio_token_id positions! */
struct G4aScatterP { uint M; uint H; uint aud_start; uint aud_count; int32_t aud_tok_id; };
kernel void be_g4a_scatter_emb(
    device const int32_t *toks [[buffer(0)]],    /* [M] */
    device const float *aud_emb [[buffer(1)]],   /* [aud_tot, H] */
    device float *b_x [[buffer(2)]],             /* [M, H] */
    constant G4aScatterP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.H || m >= p.M) return;
    if (toks[m] != p.aud_tok_id) return;
    uint ai = p.aud_start;
    for (uint j = 0u; j < m; ++j) if (toks[j] == p.aud_tok_id) ++ai;
    if (ai < p.aud_count) {
        b_x[ulong(m) * p.H + d] = aud_emb[ulong(ai) * p.H + d];
    }
}
)MSL";

static const char* kMetalAudioTowerNaxMSL = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float g4a_nax_silu(float x) { return x / (1.0f + metal::precise::exp(-x)); }

struct G4aGemmP {
    uint M; uint N; uint K; uint has_bias; uint act_silu;
    float in_min; float in_max; float out_min; float out_max;
};

/* Apple M5 Metal 4.0 NAX FP16 64x128 GEMM (execution_simdgroups<4>, 0 B TG SRAM, 58 TF!) */
kernel void be_g4a_nax_gemm_f16(
    device half *A [[buffer(0)]],
    device half *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant G4aGemmP &p [[buffer(4)]],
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
                float v = ct[i];
                if (p.has_bias != 0u) v += bias[gn];
                v = clamp(v, p.out_min, p.out_max);
                if (p.act_silu != 0u) v = g4a_nax_silu(v);
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}
)MSL";

struct G4aClipLinear {
    id<MTLBuffer> w = nil;    /* [N, K] FP16 */
    id<MTLBuffer> bias = nil; /* [N] FP32 or nil */
    uint32_t N = 0, K = 0;
    float in_min = -1e30f, in_max = 1e30f;
    float out_min = -1e30f, out_max = 1e30f;
};

struct G4aConformerLayer {
    id<MTLBuffer> ff1_pre_norm = nil, ff1_post_norm = nil;
    G4aClipLinear ff1_l1, ff1_l2;
    id<MTLBuffer> norm_pre_attn = nil, norm_post_attn = nil, norm_out = nil;
    G4aClipLinear q_proj, k_proj, v_proj, post_proj, rel_k_proj;
    id<MTLBuffer> per_dim_scale = nil;
    id<MTLBuffer> lc_pre_norm = nil, lc_conv_norm = nil, lc_dw_w = nil;
    G4aClipLinear lc_start, lc_end;
    id<MTLBuffer> ff2_pre_norm = nil, ff2_post_norm = nil;
    G4aClipLinear ff2_l1, ff2_l2;
};

struct BeMetalAudioTower {
    bool loaded = false;
    bool use_nax = false;
    uint32_t num_layers = 12, hidden = 1024, num_heads = 8, head_dim = 128;
    uint32_t sub_c0 = 128, sub_c1 = 32, conv_k = 5, output_proj_dims = 1536, out_hidden = 0;
    uint32_t chunk_size = 12, ctx_left = 13, ctx_right = 0;
    float residual_weight = 0.5f, logit_cap = 50.0f, rms_eps = 1e-6f, grad_clip = 1e10f;
    bool use_clipped = true;
    int32_t audio_token_id = 258881;

    uint32_t cur_aud_tokens = 0;
    uint32_t cur_aud_cursor = 0;
    uint64_t cur_media_hash = 0;

    id<MTLBuffer> sub0_w = nil, sub0_norm = nil;
    id<MTLBuffer> sub1_w = nil, sub1_norm = nil;
    G4aClipLinear input_proj;
    std::vector<G4aConformerLayer> layers;
    G4aClipLinear output_proj;
    G4aClipLinear embed_audio_proj;
    id<MTLBuffer> b_pos_emb = nil;
    uint32_t pos_len = 0;

    id<MTLBuffer> b_aud_emb = nil; /* [cur_aud_tokens, out_hidden] GPU VRAM embeddings */
    id<MTLBuffer> b_dummy = nil;

    id<MTLComputePipelineState> p_conv2d = nil;
    id<MTLComputePipelineState> p_rms = nil;
    id<MTLComputePipelineState> p_sadd = nil;
    id<MTLComputePipelineState> p_glu = nil;
    id<MTLComputePipelineState> p_dwconv = nil;
    id<MTLComputePipelineState> p_attn = nil;
    id<MTLComputePipelineState> p_f2h = nil;
    id<MTLComputePipelineState> p_m3_gemm = nil;
    id<MTLComputePipelineState> p_nax_gemm = nil;
    id<MTLComputePipelineState> p_scatter = nil;

    static uint64_t fnv1a_mix(uint64_t h, const void* data, size_t len) {
        const uint8_t* p = (const uint8_t*)data;
        for (size_t i = 0; i < len; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
        return h;
    }

    static uint16_t f32_to_f16(float f) {
        __fp16 h = (__fp16)std::max(-65504.0f, std::min(65504.0f, f));
        uint16_t u = 0;
        memcpy(&u, &h, 2);
        return u;
    }

    static bool read_wav_16k(const char* path, std::vector<float>& out_pcm) {
        out_pcm.clear();
        FILE* fp = fopen(path, "rb");
        if (!fp) return false;
        uint8_t hdr[12];
        if (fread(hdr, 1, 12, fp) != 12 || memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) {
            fclose(fp); return false;
        }
        uint16_t audio_fmt = 0, num_ch = 0, bits_ps = 0;
        uint32_t sample_rate = 0;
        std::vector<uint8_t> data_bytes;
        uint8_t ch_hdr[8];
        while (fread(ch_hdr, 1, 8, fp) == 8) {
            uint32_t csz = (uint32_t)ch_hdr[4] | ((uint32_t)ch_hdr[5] << 8) | ((uint32_t)ch_hdr[6] << 16) | ((uint32_t)ch_hdr[7] << 24);
            if (memcmp(ch_hdr, "fmt ", 4) == 0 && csz >= 16) {
                std::vector<uint8_t> fb(csz);
                if (fread(fb.data(), 1, csz, fp) != csz) break;
                audio_fmt   = (uint16_t)(fb[0] | (fb[1] << 8));
                num_ch      = (uint16_t)(fb[2] | (fb[3] << 8));
                sample_rate = (uint32_t)fb[4] | ((uint32_t)fb[5] << 8) | ((uint32_t)fb[6] << 16) | ((uint32_t)fb[7] << 24);
                bits_ps     = (uint16_t)(fb[14] | (fb[15] << 8));
                if (audio_fmt == 0xFFFEu) {
                    if (csz >= 40u) audio_fmt = (uint16_t)(fb[24] | (fb[25] << 8));
                    else audio_fmt = 0u;
                }
            } else if (memcmp(ch_hdr, "data", 4) == 0) {
                data_bytes.resize(csz);
                if (fread(data_bytes.data(), 1, csz, fp) != csz) { fclose(fp); return false; }
            } else {
                fseek(fp, (long)csz, SEEK_CUR);
            }
            if (csz & 1u) fseek(fp, 1, SEEK_CUR);
        }
        fclose(fp);
        if (num_ch == 0 || num_ch > 16u || sample_rate == 0 || data_bytes.empty()) return false;

        const size_t bps = (size_t)(bits_ps / 8u);
        if (bps == 0u || (bits_ps & 7u) != 0u) return false;
        const size_t frame_bytes = bps * (size_t)num_ch;
        const size_t nf = data_bytes.size() / frame_bytes;
        if (nf == 0u) return false;

        std::vector<float> mono(nf);
        const double inv_ch = 1.0 / (double)num_ch;
        const uint8_t* raw = data_bytes.data();
        if (audio_fmt == 1u && bits_ps == 8u) {
            for (size_t i = 0; i < nf; ++i) {
                double s = 0.0;
                for (uint16_t c = 0; c < num_ch; ++c) {
                    s += ((double)(int)raw[i * num_ch + c] - 128.0) / 128.0;
                }
                mono[i] = (float)(s * inv_ch);
            }
        } else if (audio_fmt == 1u && bits_ps == 16u) {
            for (size_t i = 0; i < nf; ++i) {
                double s = 0.0;
                for (uint16_t c = 0; c < num_ch; ++c) {
                    int16_t v = 0;
                    memcpy(&v, raw + (i * num_ch + c) * 2u, 2u);
                    s += (double)v / 32768.0;
                }
                mono[i] = (float)(s * inv_ch);
            }
        } else if (audio_fmt == 1u && bits_ps == 24u) {
            for (size_t i = 0; i < nf; ++i) {
                double s = 0.0;
                for (uint16_t c = 0; c < num_ch; ++c) {
                    const uint8_t* p = raw + (i * num_ch + c) * 3u;
                    int32_t v = (int32_t)p[0] | ((int32_t)p[1] << 8) | ((int32_t)p[2] << 16);
                    if (v & 0x00800000) v |= ~0x00FFFFFF;
                    s += (double)v / 8388608.0;
                }
                mono[i] = (float)(s * inv_ch);
            }
        } else if (audio_fmt == 1u && bits_ps == 32u) {
            for (size_t i = 0; i < nf; ++i) {
                double s = 0.0;
                for (uint16_t c = 0; c < num_ch; ++c) {
                    int32_t v = 0;
                    memcpy(&v, raw + (i * num_ch + c) * 4u, 4u);
                    s += (double)v / 2147483648.0;
                }
                mono[i] = (float)(s * inv_ch);
            }
        } else if (audio_fmt == 3u && bits_ps == 32u) {
            for (size_t i = 0; i < nf; ++i) {
                double s = 0.0;
                for (uint16_t c = 0; c < num_ch; ++c) {
                    float v = 0.0f;
                    memcpy(&v, raw + (i * num_ch + c) * 4u, 4u);
                    if (std::isfinite(v)) s += (double)v;
                }
                mono[i] = (float)(s * inv_ch);
            }
        } else if (audio_fmt == 3u && bits_ps == 64u) {
            for (size_t i = 0; i < nf; ++i) {
                double s = 0.0;
                for (uint16_t c = 0; c < num_ch; ++c) {
                    double v = 0.0;
                    memcpy(&v, raw + (i * num_ch + c) * 8u, 8u);
                    if (std::isfinite(v)) s += v;
                }
                mono[i] = (float)(s * inv_ch);
            }
        } else {
            return false;
        }
        if (sample_rate == 16000u) {
            out_pcm.swap(mono);
        } else {
            size_t out_n = (size_t)((double)mono.size() * 16000.0 / (double)sample_rate);
            if (out_n == 0u) return false;
            out_pcm.resize(out_n);
            double ratio = (double)sample_rate / 16000.0;
            for (size_t i = 0; i < out_n; ++i) {
                double pos = (double)i * ratio;
                size_t i0 = (size_t)pos;
                size_t i1 = std::min(i0 + 1u, mono.size() - 1u);
                double frac = pos - (double)i0;
                out_pcm[i] = (float)((double)mono[i0] * (1.0 - frac) + (double)mono[i1] * frac);
            }
        }
        if (out_pcm.size() > 480000u) {
            fprintf(stderr, "Warning: WAV audio duration %.2fs (%zu samples at 16 kHz) exceeds 30s (480000 samples); audio tower will clamp to 30s.\n",
                    (double)out_pcm.size() / 16000.0, out_pcm.size());
        }
        return !out_pcm.empty();
    }

    /* Exact HF Gemma4AudioFeatureExtractor: 128-bin HTK log-mel (frame=320, hop=160, fft=512, semicausal pad=160) */
    static void extract_mel_128(const std::vector<float>& pcm_in, std::vector<float>& out_mel, uint32_t& out_T) {
        constexpr uint32_t frame_len = 320u, hop = 160u, n_fft = 512u, n_bins = 257u, n_mels = 128u;
        constexpr size_t max_samples = 480000u;
        constexpr float mel_floor = 1e-3f;
        const size_t n_copy = std::min(pcm_in.size(), max_samples);
        const size_t min_samples = frame_len + 1u - frame_len / 2u; /* 161 */
        const size_t eff_n = std::max(n_copy, min_samples);
        std::vector<float> padded(frame_len / 2u + eff_n, 0.0f);
        if (n_copy > 0u) memcpy(padded.data() + frame_len / 2u, pcm_in.data(), n_copy * sizeof(float));

        const uint32_t n_frames = (uint32_t)((padded.size() - (frame_len + 1u)) / hop + 1u);
        out_T = n_frames;
        out_mel.assign((size_t)n_frames * n_mels, 0.0f);

        /* Periodic Hann window */
        float hann[frame_len];
        for (uint32_t n = 0u; n < frame_len; ++n) {
            hann[n] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)n / (float)frame_len);
        }

        /* HTK Mel filterbank [n_bins][n_mels], 0..8000 Hz, norm=None */
        auto hz_to_mel = [](double f) { return 2595.0 * log10(1.0 + f / 700.0); };
        auto mel_to_hz = [](double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); };
        double mel_min = hz_to_mel(0.0), mel_max = hz_to_mel(8000.0);
        double f_pts[n_mels + 2];
        for (uint32_t i = 0u; i < n_mels + 2u; ++i) {
            f_pts[i] = mel_to_hz(mel_min + (mel_max - mel_min) * (double)i / (double)(n_mels + 1u));
        }
        /* Sparse triangular filters (each mel bin touches only a handful of FFT bins -> 20x faster!) */
        struct MelSpan { uint32_t k0, k1; };
        std::vector<MelSpan> spans(n_mels);
        std::vector<float> fb((size_t)n_mels * n_bins, 0.0f);
        for (uint32_t m = 0u; m < n_mels; ++m) {
            uint32_t k0 = n_bins, k1 = 0u;
            for (uint32_t k = 0u; k < n_bins; ++k) {
                double ff = 8000.0 * (double)k / (double)(n_bins - 1u);
                double down = -(f_pts[m] - ff) / (f_pts[m + 1] - f_pts[m]);
                double up   = (f_pts[m + 2] - ff) / (f_pts[m + 2] - f_pts[m + 1]);
                float w = (float)std::max(0.0, std::min(down, up));
                if (w > 0.0f) {
                    fb[(size_t)m * n_bins + k] = w;
                    if (k < k0) k0 = k;
                    if (k + 1u > k1) k1 = k + 1u;
                }
            }
            spans[m] = { k0, k1 };
        }

        /* Precompute bit-reversal + radix-2 twiddles for 512-pt FFT */
        uint32_t bitrev[n_fft];
        for (uint32_t i = 0u; i < n_fft; ++i) {
            uint32_t r = 0u, x = i;
            for (int b = 0; b < 9; ++b) { r = (r << 1u) | (x & 1u); x >>= 1u; }
            bitrev[i] = r;
        }
        float tw_r[n_fft / 2], tw_i[n_fft / 2];
        for (uint32_t k = 0u; k < n_fft / 2u; ++k) {
            double ang = -2.0 * M_PI * (double)k / (double)n_fft;
            tw_r[k] = (float)cos(ang);
            tw_i[k] = (float)sin(ang);
        }

        float re[n_fft], im[n_fft], mag[n_bins];
        for (uint32_t f = 0u; f < n_frames; ++f) {
            const float* src = padded.data() + (size_t)f * hop;
            for (uint32_t i = 0u; i < n_fft; ++i) {
                uint32_t j = bitrev[i];
                re[i] = (j < frame_len) ? (src[j] * hann[j]) : 0.0f;
                im[i] = 0.0f;
            }
            for (uint32_t len = 2u; len <= n_fft; len <<= 1u) {
                uint32_t half = len >> 1u, step = n_fft / len;
                for (uint32_t i = 0u; i < n_fft; i += len) {
                    for (uint32_t j = 0u; j < half; ++j) {
                        float wr = tw_r[j * step], wi = tw_i[j * step];
                        float tr = re[i + j + half] * wr - im[i + j + half] * wi;
                        float ti = re[i + j + half] * wi + im[i + j + half] * wr;
                        re[i + j + half] = re[i + j] - tr;
                        im[i + j + half] = im[i + j] - ti;
                        re[i + j] += tr;
                        im[i + j] += ti;
                    }
                }
            }
            for (uint32_t k = 0u; k < n_bins; ++k) mag[k] = sqrtf(re[k] * re[k] + im[k] * im[k]);
            float* dst = out_mel.data() + (size_t)f * n_mels;
            for (uint32_t m = 0u; m < n_mels; ++m) {
                float s = 0.0f;
                const float* frow = fb.data() + (size_t)m * n_bins;
                for (uint32_t k = spans[m].k0; k < spans[m].k1; ++k) s += mag[k] * frow[k];
                dst[m] = logf(s + mel_floor);
            }
        }
    }

    bool init_pipelines(id<MTLDevice> dev, bool has_m5_nax) {
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalAudioTowerMSL]
                                               options:[[MTLCompileOptions alloc] init]
                                                 error:&err];
        if (!lib) {
            fprintf(stderr, "kMetalAudioTowerMSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_conv2d  = mk("be_g4a_conv2d_ln_relu");
        p_rms     = mk("be_g4a_clip_rmsnorm");
        p_sadd    = mk("be_g4a_scale_add");
        p_glu     = mk("be_g4a_glu");
        p_dwconv  = mk("be_g4a_causal_dwconv_norm_silu");
        p_attn    = mk("be_g4a_swa_relpos_attn");
        p_f2h     = mk("be_g4a_clip_f2h");
        p_m3_gemm = mk("be_g4a_m3_gemm_f16");
        p_scatter = mk("be_g4a_scatter_emb");
        if (has_m5_nax) {
            MTLCompileOptions* opt4 = [MTLCompileOptions new];
            opt4.languageVersion = (MTLLanguageVersion)0x40000;
            NSError* nerr = nil;
            id<MTLLibrary> nlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalAudioTowerNaxMSL]
                                                    options:opt4
                                                      error:&nerr];
            if (nlib) {
                id<MTLFunction> fn = [nlib newFunctionWithName:@"be_g4a_nax_gemm_f16"];
                if (fn) p_nax_gemm = [dev newComputePipelineStateWithFunction:fn error:nil];
            } else if (nerr) {
                fprintf(stderr, "kMetalAudioTowerNaxMSL compile warning: %s\n", [[nerr localizedDescription] UTF8String]);
            }
        }
        use_nax = (has_m5_nax && p_nax_gemm != nil && p_f2h != nil);
        b_dummy = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        memset([b_dummy contents], 0, 256);
        return (p_conv2d && p_rms && p_sadd && p_glu && p_dwconv && p_attn && p_m3_gemm && p_scatter);
    }

    template <typename TensorMap, typename ReadF32Fn, typename LoadHalfMatFn>
    bool load_gemma4_audio(
        id<MTLDevice> dev, bool has_m5_nax, const TensorMap& ts,
        uint32_t a_layers, uint32_t a_hidden, uint32_t a_heads,
        uint32_t a_c0, uint32_t a_c1, uint32_t a_ck,
        uint32_t a_chunk, uint32_t a_left, uint32_t a_right,
        float a_res_w, float a_lcap, float a_eps, float a_gclip, bool a_clipped,
        uint32_t a_out_proj, uint32_t text_hidden, int32_t a_tok_id,
        ReadF32Fn&& read_f32, LoadHalfMatFn&& load_half_mat, uint64_t& tot_bytes)
    {
        std::string ap = ts.count("audio_tower.output_proj.weight") ? "audio_tower."
                       : (ts.count("model.audio_tower.output_proj.weight") ? "model.audio_tower." : "");
        std::string ep = ts.count("embed_audio.embedding_projection.weight") ? "embed_audio."
                       : (ts.count("model.embed_audio.embedding_projection.weight") ? "model.embed_audio." : "");
        if (ap.empty() || ep.empty() || a_layers == 0u || a_hidden == 0u || a_heads == 0u) return false;
        if (!init_pipelines(dev, has_m5_nax)) return false;

        num_layers = a_layers; hidden = a_hidden; num_heads = a_heads; head_dim = hidden / num_heads;
        sub_c0 = a_c0; sub_c1 = a_c1; conv_k = a_ck;
        chunk_size = a_chunk; ctx_left = a_left; ctx_right = a_right;
        residual_weight = a_res_w; logit_cap = a_lcap; rms_eps = a_eps; grad_clip = a_gclip;
        use_clipped = a_clipped; output_proj_dims = a_out_proj; out_hidden = text_hidden;
        audio_token_id = a_tok_id;

        auto load_vec = [&](const std::string& nm) -> id<MTLBuffer> {
            std::vector<float> v;
            read_f32(nm, v);
            if (v.empty()) return nil;
            tot_bytes += v.size() * 4u;
            return [dev newBufferWithBytes:v.data() length:v.size() * 4u options:MTLResourceStorageModeShared];
        };
        auto load_scalar = [&](const std::string& nm, float def_v) -> float {
            std::vector<float> v;
            read_f32(nm, v);
            return v.empty() ? def_v : v[0];
        };
        auto load_clip_lin = [&](const std::string& base, uint32_t N, uint32_t K, G4aClipLinear& dst, bool try_clip) -> bool {
            dst.N = N; dst.K = K;
            std::string wbase = (ts.count(base + ".linear.weight")) ? (base + ".linear") : base;
            dst.w = load_half_mat(wbase, N, K, tot_bytes);
            if (!dst.w) return false;
            dst.bias = load_vec(wbase + ".bias");
            if (try_clip && use_clipped) {
                dst.in_min  = load_scalar(base + ".input_min",  -1e30f);
                dst.in_max  = load_scalar(base + ".input_max",   1e30f);
                dst.out_min = load_scalar(base + ".output_min", -1e30f);
                dst.out_max = load_scalar(base + ".output_max",  1e30f);
            } else {
                dst.in_min = -1e30f; dst.in_max = 1e30f; dst.out_min = -1e30f; dst.out_max = 1e30f;
            }
            return true;
        };
        auto load_conv2d = [&](const std::string& nm, uint32_t OC, uint32_t IC) -> id<MTLBuffer> {
            auto it = ts.find(nm);
            if (it == ts.end()) return nil;
            std::vector<float> raw;
            read_f32(nm, raw);
            if (raw.size() != (size_t)OC * 9u * IC) return nil;
            const auto& sh = it->second.shape;
            /* Normalize PyTorch NCHW [OC, IC, 3, 3] -> NHWC [OC, 3, 3, IC] */
            std::vector<float> nhwc(raw.size());
            if (sh.size() == 4 && sh[2] == 3 && sh[3] == 3) {
                for (uint32_t o = 0; o < OC; ++o)
                    for (uint32_t i = 0; i < IC; ++i)
                        for (uint32_t kh = 0; kh < 3; ++kh)
                            for (uint32_t kw = 0; kw < 3; ++kw)
                                nhwc[(((size_t)o * 3u + kh) * 3u + kw) * IC + i] =
                                    raw[(((size_t)o * IC + i) * 3u + kh) * 3u + kw];
            } else {
                nhwc.swap(raw);
            }
            tot_bytes += nhwc.size() * 4u;
            return [dev newBufferWithBytes:nhwc.data() length:nhwc.size() * 4u options:MTLResourceStorageModeShared];
        };

        sub0_w    = load_conv2d(ap + "subsample_conv_projection.layer0.conv.weight", sub_c0, 1u);
        sub0_norm = load_vec(ap + "subsample_conv_projection.layer0.norm.weight");
        sub1_w    = load_conv2d(ap + "subsample_conv_projection.layer1.conv.weight", sub_c1, sub_c0);
        sub1_norm = load_vec(ap + "subsample_conv_projection.layer1.norm.weight");
        if (!sub0_w || !sub0_norm || !sub1_w || !sub1_norm) return false;
        if (!load_clip_lin(ap + "subsample_conv_projection.input_proj_linear", hidden, 32u * sub_c1, input_proj, false)) return false;

        layers.resize(num_layers);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            auto& ly = layers[li];
            std::string lp = ap + "layers." + std::to_string(li) + ".";
            ly.ff1_pre_norm  = load_vec(lp + "feed_forward1.pre_layer_norm.weight");
            ly.ff1_post_norm = load_vec(lp + "feed_forward1.post_layer_norm.weight");
            if (!load_clip_lin(lp + "feed_forward1.ffw_layer_1", hidden * 4u, hidden, ly.ff1_l1, true)) return false;
            if (!load_clip_lin(lp + "feed_forward1.ffw_layer_2", hidden, hidden * 4u, ly.ff1_l2, true)) return false;
            ly.norm_pre_attn  = load_vec(lp + "norm_pre_attn.weight");
            ly.norm_post_attn = load_vec(lp + "norm_post_attn.weight");
            ly.norm_out       = load_vec(lp + "norm_out.weight");
            if (!load_clip_lin(lp + "self_attn.q_proj", hidden, hidden, ly.q_proj, true)) return false;
            if (!load_clip_lin(lp + "self_attn.k_proj", hidden, hidden, ly.k_proj, true)) return false;
            if (!load_clip_lin(lp + "self_attn.v_proj", hidden, hidden, ly.v_proj, true)) return false;
            if (!load_clip_lin(lp + "self_attn.post",   hidden, hidden, ly.post_proj, true)) return false;
            if (!load_clip_lin(lp + "self_attn.relative_k_proj", hidden, hidden, ly.rel_k_proj, false)) return false;
            ly.per_dim_scale = load_vec(lp + "self_attn.per_dim_scale");
            ly.lc_pre_norm   = load_vec(lp + "lconv1d.pre_layer_norm.weight");
            ly.lc_conv_norm  = load_vec(lp + "lconv1d.conv_norm.weight");
            if (!load_clip_lin(lp + "lconv1d.linear_start", hidden * 2u, hidden, ly.lc_start, true)) return false;
            if (!load_clip_lin(lp + "lconv1d.linear_end",   hidden, hidden, ly.lc_end, true)) return false;
            {
                std::vector<float> dw;
                read_f32(lp + "lconv1d.depthwise_conv1d.weight", dw);
                if (dw.size() != (size_t)hidden * conv_k) return false;
                /* Both [H, 1, K] and [H, K, 1] are contiguous [H, K] in row-major memory! */
                tot_bytes += dw.size() * 4u;
                ly.lc_dw_w = [dev newBufferWithBytes:dw.data() length:dw.size() * 4u options:MTLResourceStorageModeShared];
            }
            ly.ff2_pre_norm  = load_vec(lp + "feed_forward2.pre_layer_norm.weight");
            ly.ff2_post_norm = load_vec(lp + "feed_forward2.post_layer_norm.weight");
            if (!load_clip_lin(lp + "feed_forward2.ffw_layer_1", hidden * 4u, hidden, ly.ff2_l1, true)) return false;
            if (!load_clip_lin(lp + "feed_forward2.ffw_layer_2", hidden, hidden * 4u, ly.ff2_l2, true)) return false;
            if (!ly.ff1_pre_norm || !ly.ff1_post_norm || !ly.norm_pre_attn || !ly.norm_post_attn || !ly.norm_out ||
                !ly.per_dim_scale || !ly.lc_pre_norm || !ly.lc_conv_norm || !ly.ff2_pre_norm || !ly.ff2_post_norm) {
                return false;
            }
        }
        if (!load_clip_lin(ap + "output_proj", output_proj_dims, hidden, output_proj, false)) return false;
        if (!load_clip_lin(ep + "embedding_projection", out_hidden, output_proj_dims, embed_audio_proj, false)) return false;

        /* Precompute sinusoidal relative position embedding table [context_size/2 + 1, hidden] */
        uint32_t context_size = chunk_size + (ctx_left - 1u) + ctx_right;
        pos_len = context_size / 2u + 1u;
        uint32_t half_h = hidden / 2u;
        double log_inc = log(10000.0) / (double)std::max<uint32_t>(half_h - 1u, 1u);
        std::vector<float> pos_tbl((size_t)pos_len * hidden, 0.0f);
        for (uint32_t row = 0u; row < pos_len; ++row) {
            int pos_val = (int)(context_size / 2u) - (int)row;
            for (uint32_t i = 0u; i < half_h; ++i) {
                double inv_t = exp((double)i * -log_inc);
                double ang = (double)pos_val * inv_t;
                pos_tbl[(size_t)row * hidden + i] = (float)sin(ang);
                pos_tbl[(size_t)row * hidden + half_h + i] = (float)cos(ang);
            }
        }
        b_pos_emb = [dev newBufferWithBytes:pos_tbl.data() length:pos_tbl.size() * 4u options:MTLResourceStorageModeShared];
        loaded = true;
        return true;
    }

    /* Encode 16 kHz mono PCM -> b_aud_emb [ceil(T_mel/4), out_hidden] in 1 single Metal CB! */
    bool encode_pcm_16k(
        id<MTLDevice> dev, id<MTLCommandQueue> queue,
        const std::vector<float>& pcm,
        double& out_ms, uint32_t& out_mel_frames, float& out_mean, float& out_std)
    {
        if (!loaded || pcm.empty()) return false;
        auto t0 = std::chrono::steady_clock::now();

        /* 64-bit audio content hash for prefix-cache isolation */
        uint64_t h = 14695981039346656037ULL;
        uint64_t n_u64 = (uint64_t)pcm.size();
        h = fnv1a_mix(h, &n_u64, sizeof(n_u64));
        h = fnv1a_mix(h, pcm.data(), std::min<size_t>(pcm.size(), 480000u) * sizeof(float));
        cur_media_hash = h;

        std::vector<float> mel;
        uint32_t T_mel = 0u;
        extract_mel_128(pcm, mel, T_mel);
        out_mel_frames = T_mel;
        uint32_t T1 = (T_mel + 1u) / 2u, F1 = 64u;
        uint32_t T2 = (T1 + 1u) / 2u,    F2 = 32u;
        cur_aud_tokens = T2;
        cur_aud_cursor = 0u;

        /* Workspace buffers (all tiny: for 5s speech, T2=125 -> ~2 MB!) */
        id<MTLBuffer> b_mel  = [dev newBufferWithBytes:mel.data() length:mel.size() * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sub1 = [dev newBufferWithLength:(size_t)T1 * F1 * sub_c0 * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_sub2 = [dev newBufferWithLength:(size_t)T2 * F2 * sub_c1 * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_x    = [dev newBufferWithLength:(size_t)T2 * hidden * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_res  = [dev newBufferWithLength:(size_t)T2 * hidden * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_nrm  = [dev newBufferWithLength:(size_t)T2 * hidden * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_ff   = [dev newBufferWithLength:(size_t)T2 * hidden * 4u * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_q    = [dev newBufferWithLength:(size_t)T2 * hidden * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_k    = [dev newBufferWithLength:(size_t)T2 * hidden * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_v    = [dev newBufferWithLength:(size_t)T2 * hidden * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_relk = [dev newBufferWithLength:(size_t)pos_len * hidden * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_att  = [dev newBufferWithLength:(size_t)T2 * hidden * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_outp = [dev newBufferWithLength:(size_t)T2 * output_proj_dims * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_outn = [dev newBufferWithLength:(size_t)T2 * output_proj_dims * 4u options:MTLResourceStorageModePrivate];
        const size_t max_xh_elems = std::max<size_t>((size_t)T2 * hidden * 4u, (size_t)T2 * output_proj_dims);
        id<MTLBuffer> b_xh   = use_nax ? [dev newBufferWithLength:max_xh_elems * 2u options:MTLResourceStorageModePrivate] : nil;
        b_aud_emb            = [dev newBufferWithLength:(size_t)T2 * out_hidden * 4u options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        auto enc_rms = [&](id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y, uint32_t M, uint32_t D, float gc) {
            struct { uint32_t M, D; float eps, gclip; uint32_t hw; } rp = { M, D, rms_eps, gc, w ? 1u : 0u };
            [enc setComputePipelineState:p_rms];
            [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:(w ? w : b_dummy) offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto enc_lin = [&](const G4aClipLinear& lin, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t M, uint32_t act_silu) {
            struct { uint32_t M, N, K, hb, silu; float imin, imax, omin, omax; } gp = {
                M, lin.N, lin.K, lin.bias ? 1u : 0u, act_silu, lin.in_min, lin.in_max, lin.out_min, lin.out_max
            };
            if (use_nax && M >= 32u) {
                struct { uint32_t n; float imin, imax; } cp = { M * lin.K, lin.in_min, lin.in_max };
                [enc setComputePipelineState:p_f2h];
                [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:b_xh offset:0 atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(cp.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_nax_gemm];
                [enc setBuffer:b_xh offset:0 atIndex:0]; [enc setBuffer:lin.w offset:0 atIndex:1];
                [enc setBuffer:(lin.bias ? lin.bias : b_dummy) offset:0 atIndex:2];
                [enc setBuffer:y offset:0 atIndex:3]; [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((lin.N + 127u) / 128u, (M + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_m3_gemm];
                [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:lin.w offset:0 atIndex:1];
                [enc setBuffer:(lin.bias ? lin.bias : b_dummy) offset:0 atIndex:2];
                [enc setBuffer:y offset:0 atIndex:3]; [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((lin.N + 63u) / 64u, (M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        };
        auto enc_sadd = [&](id<MTLBuffer> res, id<MTLBuffer> x, id<MTLBuffer> dst, uint32_t n, float alpha) {
            struct { uint32_t n; float alpha; } sp = { n, alpha };
            [enc setComputePipelineState:p_sadd];
            [enc setBuffer:res offset:0 atIndex:0]; [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:dst offset:0 atIndex:2]; [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        /* 1. Subsampling Conv2D Layer 0 (1 -> 128) & Layer 1 (128 -> 32) + input_proj_linear */
        {
            struct { uint32_t ti, fi, ci, to, fo, co; float eps; } c0 = { T_mel, 128u, 1u, T1, F1, sub_c0, rms_eps };
            [enc setComputePipelineState:p_conv2d];
            [enc setBuffer:b_mel offset:0 atIndex:0]; [enc setBuffer:sub0_w offset:0 atIndex:1];
            [enc setBuffer:sub0_norm offset:0 atIndex:2]; [enc setBuffer:b_sub1 offset:0 atIndex:3];
            [enc setBytes:&c0 length:sizeof(c0) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(F1, T1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            struct { uint32_t ti, fi, ci, to, fo, co; float eps; } c1 = { T1, F1, sub_c0, T2, F2, sub_c1, rms_eps };
            [enc setComputePipelineState:p_conv2d];
            [enc setBuffer:b_sub1 offset:0 atIndex:0]; [enc setBuffer:sub1_w offset:0 atIndex:1];
            [enc setBuffer:sub1_norm offset:0 atIndex:2]; [enc setBuffer:b_sub2 offset:0 atIndex:3];
            [enc setBytes:&c1 length:sizeof(c1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(F2, T2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            enc_lin(input_proj, b_sub2, b_x, T2, 0u);
        }

        /* 2. 12 Clipped Conformer Layers */
        const float q_scale = powf((float)head_dim, -0.5f) / logf(2.0f);
        const float k_scale = logf(1.0f + expf(1.0f)) / logf(2.0f);
        const uint32_t max_past = ctx_left > 0u ? (ctx_left - 1u) : 0u;
        const uint32_t tot_h = T2 * hidden;

        for (uint32_t li = 0u; li < num_layers; ++li) {
            const auto& ly = layers[li];
            /* FeedForward 1 (Macaron 0.5x residual) */
            enc_rms(b_x, ly.ff1_pre_norm, b_nrm, T2, hidden, grad_clip);
            enc_lin(ly.ff1_l1, b_nrm, b_ff, T2, 1u);
            enc_lin(ly.ff1_l2, b_ff, b_att, T2, 0u);
            enc_rms(b_att, ly.ff1_post_norm, b_nrm, T2, hidden, grad_clip);
            enc_sadd(b_x, b_nrm, b_res, tot_h, residual_weight);

            /* Chunked Local SWA RelPos Self-Attention */
            enc_rms(b_res, ly.norm_pre_attn, b_nrm, T2, hidden, grad_clip);
            enc_lin(ly.q_proj, b_nrm, b_q, T2, 0u);
            enc_lin(ly.k_proj, b_nrm, b_k, T2, 0u);
            enc_lin(ly.v_proj, b_nrm, b_v, T2, 0u);
            enc_lin(ly.rel_k_proj, b_pos_emb, b_relk, pos_len, 0u);
            {
                struct { uint32_t T, nh, hd, mp, mf, pl; float qs, ks, cap; } ap = {
                    T2, num_heads, head_dim, max_past, ctx_right, pos_len, q_scale, k_scale, logit_cap
                };
                [enc setComputePipelineState:p_attn];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_relk offset:0 atIndex:3];
                [enc setBuffer:ly.per_dim_scale offset:0 atIndex:4]; [enc setBuffer:b_att offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(num_heads, T2, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            enc_lin(ly.post_proj, b_att, b_nrm, T2, 0u);
            enc_rms(b_nrm, ly.norm_post_attn, b_att, T2, hidden, grad_clip);
            enc_sadd(b_res, b_att, b_x, tot_h, 1.0f);

            /* Causal LightConv1d (pre_norm -> linear_start -> GLU -> dwconv5+clip+conv_norm+SiLU -> linear_end + res) */
            enc_rms(b_x, ly.lc_pre_norm, b_nrm, T2, hidden, 1e30f);
            enc_lin(ly.lc_start, b_nrm, b_ff, T2, 0u);
            {
                struct { uint32_t T, H; } glp = { T2, hidden };
                [enc setComputePipelineState:p_glu];
                [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBuffer:b_att offset:0 atIndex:1];
                [enc setBytes:&glp length:sizeof(glp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(hidden, T2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            {
                struct { uint32_t T, H, K; float eps, gc; } dwp = { T2, hidden, conv_k, rms_eps, grad_clip };
                [enc setComputePipelineState:p_dwconv];
                [enc setBuffer:b_att offset:0 atIndex:0]; [enc setBuffer:ly.lc_dw_w offset:0 atIndex:1];
                [enc setBuffer:ly.lc_conv_norm offset:0 atIndex:2]; [enc setBuffer:b_nrm offset:0 atIndex:3];
                [enc setBytes:&dwp length:sizeof(dwp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            enc_lin(ly.lc_end, b_nrm, b_att, T2, 0u);
            enc_sadd(b_x, b_att, b_res, tot_h, 1.0f);

            /* FeedForward 2 (Macaron 0.5x residual) + clip + norm_out */
            enc_rms(b_res, ly.ff2_pre_norm, b_nrm, T2, hidden, grad_clip);
            enc_lin(ly.ff2_l1, b_nrm, b_ff, T2, 1u);
            enc_lin(ly.ff2_l2, b_ff, b_att, T2, 0u);
            enc_rms(b_att, ly.ff2_post_norm, b_nrm, T2, hidden, grad_clip);
            enc_sadd(b_res, b_nrm, b_att, tot_h, residual_weight);
            enc_rms(b_att, ly.norm_out, b_x, T2, hidden, grad_clip);
        }

        /* 3. output_proj (1024 -> 1536, bias) + embed_audio (rmsNormNoScale -> Linear(1536 -> H_text)) */
        enc_lin(output_proj, b_x, b_outp, T2, 0u);
        enc_rms(b_outp, nil, b_outn, T2, output_proj_dims, 1e30f);
        enc_lin(embed_audio_proj, b_outn, b_aud_emb, T2, 0u);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        const float* ep = (const float*)[b_aud_emb contents];
        const size_t ne = (size_t)T2 * out_hidden;
        double sum = 0.0, sum2 = 0.0;
        for (size_t i = 0; i < ne; ++i) {
            if (!std::isfinite(ep[i])) return false;
            sum += ep[i]; sum2 += (double)ep[i] * ep[i];
        }
        out_mean = (float)(sum / (double)ne);
        out_std  = (float)sqrt(std::max(0.0, sum2 / (double)ne - (double)out_mean * out_mean));
        return true;
    }

    bool encode_wav_file(
        id<MTLDevice> dev, id<MTLCommandQueue> queue, const char* wav_path,
        double& out_ms, uint32_t& out_samples, uint32_t& out_mel_frames, float& out_mean, float& out_std)
    {
        std::vector<float> pcm;
        if (!read_wav_16k(wav_path, pcm)) return false;
        out_samples = (uint32_t)pcm.size();
        return encode_pcm_16k(dev, queue, pcm, out_ms, out_mel_frames, out_mean, out_std);
    }
};
