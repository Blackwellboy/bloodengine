/*
 * metal_dflash2.h — Native Apple Silicon Metal 5-Layer DFlash2 Block-Diffusion Speculative Drafter
 *                   (Multi-Layer Target Hidden-State Tap Capture, Grouped Dynamic Conv,
 *                    Non-Causal SWA-2048 Circular Ring GQA Attention, Row-Indexed Active-Vocab
 *                    Draft LM-Head, 256-Rank Markov Candidate Selector, & Rule-0 Adaptive Controller).
 *
 * Strictly preserves 0-ULP greedy parity (`AR == SpecDec`, `diff == -1`) via full-vocab target verify.
 * Works across BOTH Apple M5 (Metal 4 NAX) and Apple M1-M4 (Metal 3).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <string>
#include <unordered_map>
#include <vector>

static const char* kMetalDFlash2MSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float df2_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline uint16_t df2_f32_to_bf16_rn(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16u) | 0x0040u);
    uint rb = 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t((u + rb) >> 16u);
}
inline float df2_round_bf16(float f) { return df2_bf16(df2_f32_to_bf16_rn(f)); }
inline float df2_fp16(uint16_t u) { return float(as_type<half>(u)); }

struct Df2TapP { uint M; uint H; uint tap_idx; uint n_taps; };
kernel void be_m_df2_capture_tap(
    device const float *src [[buffer(0)]],
    device float *taps [[buffer(1)]],
    constant Df2TapP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    ulong tot = ulong(p.M) * p.H;
    if (ulong(idx) >= tot) return;
    uint row = idx / p.H;
    uint col = idx - row * p.H;
    taps[ulong(row) * (p.n_taps * p.H) + ulong(p.tap_idx) * p.H + col] = src[idx];
}

struct Df2ConvP { uint rows; uint H; uint taps; uint group_size; float eps; uint skip_row0; uint has_conv; };

/* Grouped Dynamic Conv side 0 (pre-sublayer) */
kernel void be_m_df2_conv0(
    device const float *x [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const uint16_t *base [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Df2ConvP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint ch = gid.x, row = gid.y;
    if (ch >= p.H || row >= p.rows) return;
    uint groups = p.H / p.group_size;
    uint grp = ch / p.group_size;
    float acc = 0.0f;
    for (uint t = 0u; t < p.taps && t <= row; ++t) {
        float xv = x[ulong(row - t) * p.H + ch];
        float bv = df2_bf16(base[ulong(t) * p.H + ch]);
        float dv = delta[(ulong(row * 2u) * p.taps + t) * groups + grp];
        acc = fma(bv + dv, xv, acc);
    }
    out[ulong(row) * p.H + ch] = acc;
}

/* Fused Grouped Dynamic Conv side 1 (post-sublayer, BF16 training rounding) + Residual Add + Next RMSNorm */
kernel void be_m_df2_conv1_add_rms(
    device float *h [[buffer(0)]],
    device const float *y [[buffer(1)]],
    device const float *delta [[buffer(2)]],
    device const uint16_t *base [[buffer(3)]],
    device const float *next_w [[buffer(4)]],
    device float *next_x [[buffer(5)]],
    constant Df2ConvP &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float sm[8];
    device float *hr = h + ulong(row) * p.H;
    float sq_h = 0.0f;

    if (p.has_conv != 0u) {
        uint groups = p.H / p.group_size;
        for (uint ch = tid; ch < p.H; ch += 256u) {
            uint grp = ch / p.group_size;
            float acc = 0.0f;
            for (uint t = 0u; t < p.taps && t <= row; ++t) {
                float yv = y[ulong(row - t) * p.H + ch];
                float bv = df2_bf16(base[ulong(p.taps + t) * p.H + ch]);
                float dv = delta[(ulong(row * 2u + 1u) * p.taps + t) * groups + grp];
                acc = fma(bv + dv, yv, acc);
            }
            float ybf  = df2_round_bf16(acc);
            float hnew = df2_round_bf16(hr[ch] + ybf);
            hr[ch] = hnew;
            sq_h = fma(hnew, hnew, sq_h);
        }
    } else {
        device const float *yr = y + ulong(row) * p.H;
        for (uint ch = tid; ch < p.H; ch += 256u) {
            float hnew = df2_round_bf16(hr[ch] + yr[ch]);
            hr[ch] = hnew;
            sq_h = fma(hnew, hnew, sq_h);
        }
    }
    if (p.skip_row0 != 0u && row == 0u) return;

    float s = simd_sum(sq_h);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_h = sm[0];
    uint out_row = (p.skip_row0 != 0u) ? (row - 1u) : row;
    device float *nr = next_x + ulong(out_row) * p.H;
    for (uint ch = tid; ch < p.H; ch += 256u) {
        nr[ch] = df2_round_bf16(hr[ch] * inv_h * next_w[ch]);
    }
}

struct Df2QkRopeP { uint M; uint qh; uint kvh; uint hd; uint kv_cap; uint start_pos; float eps; uint has_qn; uint has_kn; };
/* Fused Q/K RMSNorm + NeoX Half-Split RoPE + Circular Ring BF16 KV Write (qh==0 during commit_taps) */
kernel void be_m_df2_qknorm_rope_kv_ring(
    device float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *qn [[buffer(3)]],
    device const float *kn [[buffer(4)]],
    device const float *inv_freq [[buffer(5)]],
    device bfloat *k_cache [[buffer(6)]],
    device bfloat *v_cache [[buffer(7)]],
    constant Df2QkRopeP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h_idx = tgid.x, m = tgid.y;
    if (m >= p.M || h_idx >= p.qh + p.kvh) return;
    const uint hd = p.hd, half_d = hd >> 1u;
    const float pos_f = float(p.start_pos + m);
    threadgroup float s_vec[256];

    if (h_idx < p.qh) {
        ulong base = (ulong(m) * p.qh + h_idx) * hd;
        float sq = 0.0f;
        for (uint d = lane; d < hd; d += 32u) { float xv = q[base + d]; sq = fma(xv, xv, sq); }
        float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);
        for (uint d = lane; d < hd; d += 32u) {
            float xv = q[base + d];
            if (p.has_qn != 0u) xv *= inv * qn[d];
            s_vec[d] = xv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < half_d; i += 32u) {
            float ang = pos_f * inv_freq[i];
            float sv = sin(ang), cv = cos(ang);
            float x0 = s_vec[i], x1 = s_vec[i + half_d];
            q[base + i]          = x0 * cv - x1 * sv;
            q[base + i + half_d] = x1 * cv + x0 * sv;
        }
        return;
    }

    uint kh = h_idx - p.qh;
    ulong kbase = (ulong(m) * p.kvh + kh) * hd;
    float sq = 0.0f;
    for (uint d = lane; d < hd; d += 32u) { float kv = k[kbase + d]; sq = fma(kv, kv, sq); }
    float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);
    for (uint d = lane; d < hd; d += 32u) {
        float kv = k[kbase + d];
        if (p.has_kn != 0u) kv *= inv * kn[d];
        s_vec[d] = kv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint ring_slot = (p.start_pos + m) % p.kv_cap;
    ulong dst = (ulong(kh) * p.kv_cap + ring_slot) * hd;
    for (uint i = lane; i < half_d; i += 32u) {
        float ang = pos_f * inv_freq[i];
        float sv = sin(ang), cv = cos(ang);
        float x0 = s_vec[i], x1 = s_vec[i + half_d];
        k_cache[dst + i]          = bfloat(x0 * cv - x1 * sv);
        k_cache[dst + i + half_d] = bfloat(x1 * cv + x0 * sv);
        v_cache[dst + i]          = bfloat(v[kbase + i]);
        v_cache[dst + i + half_d] = bfloat(v[kbase + i + half_d]);
    }
}

/* 4-SG Causal/Non-Causal SWA-2048 Circular Ring GQA Attention for DFlash2 (Grid (qh, M) x 128 threads, HD <= 256!) */
struct Df2AttnP { uint M; uint qh; uint kvh; uint hd; uint kv_cap; uint block_ctx_len; uint window; float scale; uint is_causal; };
kernel void be_m_df2_noncausal_attn(
    device const float *q [[buffer(0)]],
    device const bfloat *k_cache [[buffer(1)]],
    device const bfloat *v_cache [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Df2AttnP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x, row = tgid.y;
    if (qh >= p.qh || row >= p.M) return;
    const uint hd = p.hd;
    const uint kh = qh / (p.qh / p.kvh);
    const long bcl = long(p.block_ctx_len);
    const long k_hi = (p.is_causal != 0u) ? (bcl + long(row) + 1L) : (bcl + long(p.M));
    const long k_lo = (p.window > 0u)
        ? min((p.is_causal != 0u) ? (bcl + long(row)) : bcl, max(0L, bcl + long(row) + 1L - long(p.window)))
        : 0L;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];

    ulong qbase = (ulong(row) * p.qh + qh) * hd;
    float qv0 = (lane +   0u < hd) ? (q[qbase + lane +   0u] * p.scale) : 0.0f;
    float qv1 = (lane +  32u < hd) ? (q[qbase + lane +  32u] * p.scale) : 0.0f;
    float qv2 = (lane +  64u < hd) ? (q[qbase + lane +  64u] * p.scale) : 0.0f;
    float qv3 = (lane +  96u < hd) ? (q[qbase + lane +  96u] * p.scale) : 0.0f;
    float qv4 = (lane + 128u < hd) ? (q[qbase + lane + 128u] * p.scale) : 0.0f;
    float qv5 = (lane + 160u < hd) ? (q[qbase + lane + 160u] * p.scale) : 0.0f;
    float qv6 = (lane + 192u < hd) ? (q[qbase + lane + 192u] * p.scale) : 0.0f;
    float qv7 = (lane + 224u < hd) ? (q[qbase + lane + 224u] * p.scale) : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;
    ulong kh_base = ulong(kh) * p.kv_cap * hd;

    for (long kp = k_lo + long(sg); kp < k_hi; kp += 4L) {
        uint slot = uint(ulong(kp) % ulong(p.kv_cap));
        ulong kbase = kh_base + ulong(slot) * hd;
        float dot = 0.0f;
        if (lane +   0u < hd) dot = fma(qv0, float(k_cache[kbase + lane +   0u]), dot);
        if (lane +  32u < hd) dot = fma(qv1, float(k_cache[kbase + lane +  32u]), dot);
        if (lane +  64u < hd) dot = fma(qv2, float(k_cache[kbase + lane +  64u]), dot);
        if (lane +  96u < hd) dot = fma(qv3, float(k_cache[kbase + lane +  96u]), dot);
        if (lane + 128u < hd) dot = fma(qv4, float(k_cache[kbase + lane + 128u]), dot);
        if (lane + 160u < hd) dot = fma(qv5, float(k_cache[kbase + lane + 160u]), dot);
        if (lane + 192u < hd) dot = fma(qv6, float(k_cache[kbase + lane + 192u]), dot);
        if (lane + 224u < hd) dot = fma(qv7, float(k_cache[kbase + lane + 224u]), dot);
        float sc = simd_sum(dot);
        float nm = max(m_max, sc);
        float al = (m_max <= -1e29f) ? 0.0f : metal::precise::exp(m_max - nm);
        float be = metal::precise::exp(sc - nm);
        l_sum = l_sum * al + be;
        if (lane +   0u < hd) a0 = fma(be, float(v_cache[kbase + lane +   0u]), a0 * al);
        if (lane +  32u < hd) a1 = fma(be, float(v_cache[kbase + lane +  32u]), a1 * al);
        if (lane +  64u < hd) a2 = fma(be, float(v_cache[kbase + lane +  64u]), a2 * al);
        if (lane +  96u < hd) a3 = fma(be, float(v_cache[kbase + lane +  96u]), a3 * al);
        if (lane + 128u < hd) a4 = fma(be, float(v_cache[kbase + lane + 128u]), a4 * al);
        if (lane + 160u < hd) a5 = fma(be, float(v_cache[kbase + lane + 160u]), a5 * al);
        if (lane + 192u < hd) a6 = fma(be, float(v_cache[kbase + lane + 192u]), a6 * al);
        if (lane + 224u < hd) a7 = fma(be, float(v_cache[kbase + lane + 224u]), a7 * al);
        m_max = nm;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (lane +   0u < hd) sm_o[sg][lane +   0u] = a0;
    if (lane +  32u < hd) sm_o[sg][lane +  32u] = a1;
    if (lane +  64u < hd) sm_o[sg][lane +  64u] = a2;
    if (lane +  96u < hd) sm_o[sg][lane +  96u] = a3;
    if (lane + 128u < hd) sm_o[sg][lane + 128u] = a4;
    if (lane + 160u < hd) sm_o[sg][lane + 160u] = a5;
    if (lane + 192u < hd) sm_o[sg][lane + 192u] = a6;
    if (lane + 224u < hd) sm_o[sg][lane + 224u] = a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[0] - gm);
        float w1 = (sm_m[1] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[1] - gm);
        float w2 = (sm_m[2] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[2] - gm);
        float w3 = (sm_m[3] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[3] - gm);
        float gl = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ulong obase = (ulong(row) * p.qh + qh) * hd;
        for (uint d = lane; d < hd; d += 32u) {
            float v_out = w0 * sm_o[0][d] + w1 * sm_o[1][d] + w2 * sm_o[2][d] + w3 * sm_o[3][d];
            out[obase + d] = v_out * inv_l;
        }
    }
}

/* Zero-Barrier 0-B TG SRAM Unpack-Once 128-Bit Row-Indexed Active-Vocab Draft LM-Head (4 SGs/TG, M <= 16!) */
struct Df2IdxLmP { uint M; uint num_active; uint K; uint bits; uint gs; uint wpr; float out_mult; float softcap; uint col_off; uint col_stride; };

/* Wave 8B: Contiguous Q4/g64 Proposal-Only Active-Vocab Head via Pure-FP32 simdgroup_float8x8 (BM=8, BN=32, BK=32, ~0.24 ms!) */
kernel void be_m_df2_q4_sg32_lm(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *logits [[buffer(4)]],
    constant Df2IdxLmP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[8 * 32];
    threadgroup float sW[32 * 32];
    uint n0 = tgid.x * 32u, m0 = tgid.y * 8u;
    if (n0 >= p.num_active || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0), gpr = p.K / p.gs;
    uint stride = (p.col_stride > 0u) ? p.col_stride : p.num_active;
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        {
            uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r * 32u + c4) =
                (r < mc) ? *(device const float4 *)(x + ulong(m0 + r) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 32u + h16 * 16u);
            if (gr < p.num_active) {
                uint g16 = (k0 >> 4u) + h16, g = (g16 << 4u) / p.gs;
                float sc = df2_bf16(s[ulong(gr) * gpr + g]), bi = df2_bf16(b[ulong(gr) * gpr + g]);
                uint2 wv = ((device const uint2 *)(w + ulong(gr) * p.wpr))[g16];
                dw[0] = fma(float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u)), sc, bi);
                dw[1] = fma(float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u)), sc, bi);
                dw[2] = fma(float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u)), sc, bi);
                dw[3] = fma(float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u)), sc, bi);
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
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.num_active) {
            float v = sOut[idx] * p.out_mult;
            if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
            logits[ulong(m0 + r) * stride + p.col_off + n0 + c] = v;
        }
    }
}

kernel void be_m_df2_idx_lm_affine(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const int *active_rows [[buffer(3)]],
    device const float *x [[buffer(4)]],
    device float *logits [[buffer(5)]],
    constant Df2IdxLmP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint a_idx = tgid.x * 4u + sg;
    uint m0 = tgid.y * 8u;
    if (a_idx >= p.num_active || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0);
    uint stride = (p.col_stride > 0u) ? p.col_stride : p.num_active;
    uint v_row = uint(active_rows[p.col_off + a_idx]);
    uint gpr = p.K / p.gs;
    device const uint *wr = w + ulong(v_row) * p.wpr;
    device const uint16_t *sr = s + ulong(v_row) * gpr;
    device const uint16_t *br = b + ulong(v_row) * gpr;
    device const float *xb = x + ulong(m0) * p.K;
    uint k4 = p.K >> 2u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #define DF2_DOT16_ONE(M_OFF, ACC) do { \
        device const float4 *p4 = ((device const float4 *)xb) + ulong(M_OFF) * k4 + (ig << 2u); \
        float4 x0 = p4[0], x1 = p4[1], x2 = p4[2], x3 = p4[3]; \
        float4 s4 = (x0 + x1) + (x2 + x3); \
        float sx = (s4.x + s4.y) + (s4.z + s4.w); \
        float qx = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3); \
        (ACC) += fma(qx, sc, sx * bi); \
    } while (0)

    #define DF2_DOT16_M() do { \
        DF2_DOT16_ONE(0u, a0); \
        if (mc > 1u) DF2_DOT16_ONE(1u, a1); \
        if (mc > 2u) DF2_DOT16_ONE(2u, a2); \
        if (mc > 3u) DF2_DOT16_ONE(3u, a3); \
        if (mc > 4u) DF2_DOT16_ONE(4u, a4); \
        if (mc > 5u) DF2_DOT16_ONE(5u, a5); \
        if (mc > 6u) DF2_DOT16_ONE(6u, a6); \
        if (mc > 7u) DF2_DOT16_ONE(7u, a7); \
    } while (0)

    const bool fast16 = ((p.K & 15u) == 0u) && ((p.gs & 15u) == 0u);
    if (p.bits == 8u && fast16) {
        uint n16 = p.K >> 4u;
        device const uint4 *w4 = (device const uint4 *)wr;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) / p.gs;
            float sc = df2_bf16(sr[g]), bi = df2_bf16(br[g]);
            uint4 wv = w4[ig];
            float4 q0 = float4(as_type<uchar4>(wv.x)), q1 = float4(as_type<uchar4>(wv.y));
            float4 q2 = float4(as_type<uchar4>(wv.z)), q3 = float4(as_type<uchar4>(wv.w));
            DF2_DOT16_M();
        }
    } else if (p.bits == 6u && fast16) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) / p.gs, o = ig * 3u;
            float sc = df2_bf16(sr[g]), bi = df2_bf16(br[g]);
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            float4 q0 = float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u));
            float4 q1 = float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | ((w1 & 15u) << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u));
            float4 q2 = float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | ((w2 & 3u) << 4u)) & 63u), float((w2 >> 2u) & 63u));
            float4 q3 = float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u));
            DF2_DOT16_M();
        }
    } else if (p.bits == 4u && fast16) {
        uint n16 = p.K >> 4u;
        device const uint2 *w2 = (device const uint2 *)wr;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) / p.gs;
            float sc = df2_bf16(sr[g]), bi = df2_bf16(br[g]);
            uint2 wv = w2[ig];
            float4 q0 = float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u));
            float4 q1 = float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u));
            float4 q2 = float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u));
            float4 q3 = float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u));
            DF2_DOT16_M();
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        for (uint col = lane; col < p.K; col += 32u) {
            uint bit = col * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint q = wr[wi] >> sh;
            if (sh + p.bits > 32u && wi + 1u < p.wpr) q |= wr[wi + 1u] << (32u - sh);
            uint g = col / p.gs;
            float wv = fma(float(q & mask), df2_bf16(sr[g]), df2_bf16(br[g]));
            a0 = fma(wv, xb[col], a0);
            if (mc > 1u) a1 = fma(wv, xb[ulong(1u) * p.K + col], a1);
            if (mc > 2u) a2 = fma(wv, xb[ulong(2u) * p.K + col], a2);
            if (mc > 3u) a3 = fma(wv, xb[ulong(3u) * p.K + col], a3);
            if (mc > 4u) a4 = fma(wv, xb[ulong(4u) * p.K + col], a4);
            if (mc > 5u) a5 = fma(wv, xb[ulong(5u) * p.K + col], a5);
            if (mc > 6u) a6 = fma(wv, xb[ulong(6u) * p.K + col], a6);
            if (mc > 7u) a7 = fma(wv, xb[ulong(7u) * p.K + col], a7);
        }
    }
    #undef DF2_DOT16_ONE
    #undef DF2_DOT16_M

    #define DF2_STORE(M_IDX, ACC) do { \
        if ((M_IDX) < mc) { \
            float v = simd_sum(ACC) * p.out_mult; \
            if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap); \
            if (lane == 0u) logits[ulong(m0 + (M_IDX)) * stride + p.col_off + a_idx] = v; \
        } \
    } while (0)
    DF2_STORE(0u, a0); DF2_STORE(1u, a1); DF2_STORE(2u, a2); DF2_STORE(3u, a3);
    DF2_STORE(4u, a4); DF2_STORE(5u, a5); DF2_STORE(6u, a6); DF2_STORE(7u, a7);
    #undef DF2_STORE
}

kernel void be_m_df2_idx_lm_bf16(
    device const uint16_t *w [[buffer(0)]],
    device const int *active_rows [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *logits [[buffer(3)]],
    constant Df2IdxLmP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint a_idx = tgid.x * 4u + sg;
    uint m0 = tgid.y * 8u;
    if (a_idx >= p.num_active || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0);
    uint stride = (p.col_stride > 0u) ? p.col_stride : p.num_active;
    uint v_row = uint(active_rows[p.col_off + a_idx]);
    device const uint4 *w4 = (device const uint4 *)(w + ulong(v_row) * p.K);
    device const float4 *xb = (device const float4 *)(x + ulong(m0) * p.K);
    uint k4 = p.K >> 2u, k8 = p.K >> 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        uint4 wv = w4[c];
        float4 wf0 = float4(as_type<bfloat4>(wv.xy)), wf1 = float4(as_type<bfloat4>(wv.zw));
        uint c2 = c * 2u;
        a0 += dot(wf0, xb[c2]) + dot(wf1, xb[c2 + 1u]);
        if (mc > 1u) a1 += dot(wf0, xb[k4 + c2]) + dot(wf1, xb[k4 + c2 + 1u]);
        if (mc > 2u) a2 += dot(wf0, xb[2u * k4 + c2]) + dot(wf1, xb[2u * k4 + c2 + 1u]);
        if (mc > 3u) a3 += dot(wf0, xb[3u * k4 + c2]) + dot(wf1, xb[3u * k4 + c2 + 1u]);
        if (mc > 4u) a4 += dot(wf0, xb[4u * k4 + c2]) + dot(wf1, xb[4u * k4 + c2 + 1u]);
        if (mc > 5u) a5 += dot(wf0, xb[5u * k4 + c2]) + dot(wf1, xb[5u * k4 + c2 + 1u]);
        if (mc > 6u) a6 += dot(wf0, xb[6u * k4 + c2]) + dot(wf1, xb[6u * k4 + c2 + 1u]);
        if (mc > 7u) a7 += dot(wf0, xb[7u * k4 + c2]) + dot(wf1, xb[7u * k4 + c2 + 1u]);
    }
    #define DF2_STORE_BF(M_IDX, ACC) do { \
        if ((M_IDX) < mc) { \
            float v = simd_sum(ACC) * p.out_mult; \
            if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap); \
            if (lane == 0u) logits[ulong(m0 + (M_IDX)) * stride + p.col_off + a_idx] = v; \
        } \
    } while (0)
    DF2_STORE_BF(0u, a0); DF2_STORE_BF(1u, a1); DF2_STORE_BF(2u, a2); DF2_STORE_BF(3u, a3);
    DF2_STORE_BF(4u, a4); DF2_STORE_BF(5u, a5); DF2_STORE_BF(6u, a6); DF2_STORE_BF(7u, a7);
    #undef DF2_STORE_BF
}

struct Df2TopKCandM { float val; int id; };
struct Df2TopKP { uint depth; uint num_cols; uint has_ids; };
/* Wave 8B.4: 2-Stage 32-Chunk Parallel Top-16 (224 TGs saturating all 40 M5 Max cores vs 7 TGs!) */
kernel void be_m_df2_top16_part(
    device const float *logits [[buffer(0)]],
    device const int *row_ids [[buffer(1)]],
    device Df2TopKCandM *part_out [[buffer(2)]],
    constant Df2TopKP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint chunk = tgid.x, row = tgid.y;
    if (chunk >= 32u || row >= p.depth) return;
    uint csz = (p.num_cols + 31u) >> 5u;
    uint lo = chunk * csz, hi = min(p.num_cols, lo + csz);
    device const float *lr = logits + ulong(row) * p.num_cols;
    float t0 = -1e30f, t1 = -1e30f;
    int i0 = -1, i1 = -1;
    for (uint i = lo + tid; i < hi; i += 256u) {
        float lv = lr[i];
        int gid = (p.has_ids != 0u) ? row_ids[i] : int(i);
        if (lv > t0 || (lv == t0 && gid < i0)) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1 || (lv == t1 && gid < i1)) { t1 = lv; i1 = gid; }
    }
    threadgroup float c_val[512];
    threadgroup int   c_id[512];
    threadgroup float s_val[256];
    threadgroup int   s_pos[256];
    c_val[tid] = t0; c_id[tid] = i0;
    c_val[tid + 256u] = t1; c_id[tid + 256u] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong out_base = (ulong(row) * 32u + chunk) * 16u;
    for (uint k = 0u; k < 16u; ++k) {
        float bv = c_val[tid]; int bi = int(tid);
        float bv2 = c_val[tid + 256u];
        if (bv2 > bv || (bv2 == bv && c_id[tid + 256u] < c_id[tid])) { bv = bv2; bi = int(tid + 256u); }
        s_val[tid] = bv; s_pos[tid] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (tid < st) {
                float va = s_val[tid], vb = s_val[tid + st];
                int pa = s_pos[tid], pb = s_pos[tid + st];
                if (vb > va || (vb == va && c_id[pb] < c_id[pa])) { s_val[tid] = vb; s_pos[tid] = pb; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            int pos = s_pos[0];
            part_out[out_base + k] = Df2TopKCandM{ c_val[pos], c_id[pos] };
            c_val[pos] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_df2_top16_merge(
    device const Df2TopKCandM *part_in [[buffer(0)]],
    device Df2TopKCandM *top16_out [[buffer(1)]],
    constant Df2TopKP &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.depth) return;
    device const Df2TopKCandM *pr = part_in + ulong(row) * 512u;
    threadgroup float c_val[512];
    threadgroup int   c_id[512];
    threadgroup float s_val[256];
    threadgroup int   s_pos[256];
    c_val[tid] = pr[tid].val; c_id[tid] = pr[tid].id;
    c_val[tid + 256u] = pr[tid + 256u].val; c_id[tid + 256u] = pr[tid + 256u].id;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 16u; ++k) {
        float bv = c_val[tid]; int bi = int(tid);
        float bv2 = c_val[tid + 256u];
        if (bv2 > bv || (bv2 == bv && c_id[tid + 256u] < c_id[tid])) { bv = bv2; bi = int(tid + 256u); }
        s_val[tid] = bv; s_pos[tid] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (tid < st) {
                float va = s_val[tid], vb = s_val[tid + st];
                int pa = s_pos[tid], pb = s_pos[tid + st];
                if (vb > va || (vb == va && c_id[pb] < c_id[pa])) { s_val[tid] = vb; s_pos[tid] = pb; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            int pos = s_pos[0];
            top16_out[row * 16u + k] = Df2TopKCandM{ c_val[pos], c_id[pos] };
            c_val[pos] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_df2_extract_top16(
    device const float *logits [[buffer(0)]],
    device const int *row_ids [[buffer(1)]],
    device Df2TopKCandM *top16_out [[buffer(2)]],
    constant Df2TopKP &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.depth) return;
    device const float *lr = logits + ulong(row) * p.num_cols;
    float t0 = -1e30f, t1 = -1e30f;
    int i0 = -1, i1 = -1;
    for (uint i = tid; i < p.num_cols; i += 256u) {
        float lv = lr[i];
        int gid = (p.has_ids != 0u) ? row_ids[i] : int(i);
        if (lv > t0) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1) { t1 = lv; i1 = gid; }
    }
    threadgroup float c_val[512];
    threadgroup int   c_id[512];
    threadgroup float s_val[256];
    threadgroup int   s_pos[256];
    c_val[tid] = t0; c_id[tid] = i0;
    c_val[tid + 256u] = t1; c_id[tid + 256u] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 16u; ++k) {
        float bv = c_val[tid]; int bi = int(tid);
        if (c_val[tid + 256u] > bv) { bv = c_val[tid + 256u]; bi = int(tid + 256u); }
        s_val[tid] = bv; s_pos[tid] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (tid < st) {
                float va = s_val[tid], vb = s_val[tid + st];
                int pa = s_pos[tid], pb = s_pos[tid + st];
                if (vb > va || (vb == va && c_id[pb] < c_id[pa])) { s_val[tid] = vb; s_pos[tid] = pb; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            int pos = s_pos[0];
            top16_out[row * 16u + k] = Df2TopKCandM{ c_val[pos], c_id[pos] };
            c_val[pos] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct Df2MarkovP { int anchor_id; uint depth; uint rank; uint top_k; float softcap; uint softcap_after; uint has_sel; };
kernel void be_m_df2_markov_select(
    device const Df2TopKCandM *top16 [[buffer(0)]],
    device const float *sel_h [[buffer(1)]],
    device const uint16_t *pred_cb [[buffer(2)]],
    device const uint16_t *succ_cb [[buffer(3)]],
    device int *out_ids [[buffer(4)]],
    constant Df2MarkovP &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_scores[16];
    threadgroup int   s_cids[16];
    threadgroup float s_ph[256];
    threadgroup int   s_prev;
    if (tid == 0u) s_prev = p.anchor_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = 0u; row < p.depth; ++row) {
        int prev = s_prev;
        if (p.has_sel != 0u && p.rank > 0u && tid < p.rank) {
            float pv = (prev >= 0) ? df2_bf16(pred_cb[ulong(prev) * p.rank + tid]) : 0.0f;
            s_ph[tid] = pv * sel_h[ulong(row) * p.rank + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint k = sg + pass * 8u;
            if (k < p.top_k) {
                Df2TopKCandM cand = top16[row * 16u + k];
                float edge = 0.0f;
                if (p.has_sel != 0u && p.rank > 0u && cand.id >= 0) {
                    device const uint16_t *sc = succ_cb + ulong(cand.id) * p.rank;
                    float sum = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) sum = fma(s_ph[r], df2_bf16(sc[r]), sum);
                    edge = simd_sum(sum);
                }
                if (lane == 0u) {
                    float score = cand.val + edge;
                    if (p.softcap > 0.0f && p.softcap_after != 0u) score = p.softcap * metal::precise::tanh(score / p.softcap);
                    s_scores[k] = score;
                    s_cids[k]   = cand.id;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float b0 = -1e30f; int id0 = 0;
            for (uint k = 0u; k < p.top_k; ++k) {
                float sc = s_scores[k]; int cid = s_cids[k];
                if (cid < 0) continue;
                if (sc > b0 || (sc == b0 && cid < id0)) { b0 = sc; id0 = cid; }
            }
            out_ids[row] = id0;
            s_prev = id0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Wave 12C: Single-Dispatch Parallel Markov Lattice Edges (Grid (16, depth, 1) x 128 threads, 1.0 KiB TG, 0 B alloca!)
 * Computes all pairwise 16x16 predecessor->successor edge scores for every depth row in ONE parallel GPU wave! */
struct Df2LatticeEdgeP { int anchor_id; uint depth; uint rank; uint top_k; float softcap; uint softcap_after; uint has_sel; };
kernel void be_m_dflash2_lattice_edges(
    device const Df2TopKCandM *top16 [[buffer(0)]],
    device const float *sel_h [[buffer(1)]],
    device const uint16_t *pred_cb [[buffer(2)]],
    device const uint16_t *succ_cb [[buffer(3)]],
    device float *edges_out [[buffer(4)]], /* [depth, 16, 16] */
    constant Df2LatticeEdgeP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint pk = tgid.x, row = tgid.y;
    if (pk >= 16u || row >= p.depth) return;
    if (row == 0u && pk > 0u) return;
    int prev = (row == 0u) ? p.anchor_id : top16[(row - 1u) * 16u + pk].id;
    threadgroup float s_ph[256];
    if (p.has_sel != 0u && p.rank > 0u) {
        for (uint r = tid; r < p.rank; r += 128u) {
            float pv = (prev >= 0) ? df2_bf16(pred_cb[ulong(prev) * p.rank + r]) : 0.0f;
            s_ph[r] = pv * sel_h[ulong(row) * p.rank + r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong obase = (ulong(row) * 16u + pk) * 16u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint sk = sg + pass * 4u;
        if (sk < p.top_k) {
            Df2TopKCandM cand = top16[row * 16u + sk];
            float edge = 0.0f;
            if (p.has_sel != 0u && p.rank > 0u && cand.id >= 0 && prev >= 0) {
                device const uint16_t *sc = succ_cb + ulong(cand.id) * p.rank;
                float sum = 0.0f;
                for (uint r = lane; r < p.rank; r += 32u) sum = fma(s_ph[r], df2_bf16(sc[r]), sum);
                edge = simd_sum(sum);
            }
            if (lane == 0u) {
                float score = cand.val + edge;
                if (p.softcap > 0.0f && p.softcap_after != 0u) score = p.softcap * metal::precise::tanh(score / p.softcap);
                edges_out[obase + sk] = score;
            }
        }
    }
}

/* Wave 8C + 12C: 1-TG Wide [8, 16, 32] Best-First Markov Lattice Tree Selector (< 15 us, W <= 32, 0 B alloca!)
 * Every prefix [0 .. w-1] is an optimal rooted subtree with exact expected accepts prefix_exp[w]! */
struct Df2TreeOut {
    uint count;
    int  toks[32];
    int  parent[32];
    uint depth[32];
    uint anc_mask[32];
    float node_prob[32];
    float prefix_exp[33];
};
struct Df2TreeP {
    int   anchor_id;
    uint  depth;
    uint  max_nodes;
    uint  rank;
    uint  top_k;
    float softcap;
    uint  softcap_after;
    uint  has_sel;
    uint  max_branch_root;
    uint  max_branch_inner;
    float branch_min_ratio;
    float temp;
    uint  use_edges;
};
kernel void be_m_df2_markov_tree_select(
    device const Df2TopKCandM *top16 [[buffer(0)]],
    device const float *sel_h [[buffer(1)]],
    device const uint16_t *pred_cb [[buffer(2)]],
    device const uint16_t *succ_cb [[buffer(3)]],
    device Df2TreeOut *out [[buffer(4)]],
    constant Df2TreeP &p [[buffer(5)]],
    device const float *edges_in [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_scores[16];
    threadgroup float s_exps[16];
    threadgroup int   s_cids[16];
    threadgroup float s_ph[256];

    threadgroup uint  t_cnt;
    threadgroup int   t_toks[32];
    threadgroup int   t_par[32];
    threadgroup uint  t_dep[32];
    threadgroup uint  t_anc[32];
    threadgroup uint  t_topk[32];
    threadgroup float t_prob[32];

    threadgroup int   f_tok[96];
    threadgroup int   f_par[96];
    threadgroup uint  f_dep[96];
    threadgroup uint  f_topk[96];
    threadgroup float f_prob[96];
    threadgroup uint  f_cnt;

    threadgroup int   s_exp_node;
    threadgroup uint  s_done;

    uint max_n = min(p.max_nodes, 32u);
    if (tid == 0u) {
        t_cnt = 1u;
        t_toks[0] = p.anchor_id;
        t_par[0]  = -1;
        t_dep[0]  = 0u;
        t_anc[0]  = 1u;
        t_topk[0] = 0u;
        t_prob[0] = 1.0f;
        f_cnt = 0u;
        s_exp_node = 0;
        s_done = (max_n <= 1u || p.depth == 0u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint iter = 0u; iter < 32u; ++iter) {
        if (s_done != 0u) break;
        int u = s_exp_node;
        if (u >= 0 && t_dep[uint(u)] < p.depth) {
            uint row = t_dep[uint(u)];
            if (p.use_edges != 0u) {
                if (tid < p.top_k) {
                    uint pk = (row == 0u) ? 0u : t_topk[uint(u)];
                    s_scores[tid] = edges_in[(ulong(row) * 16u + pk) * 16u + tid];
                    s_cids[tid]   = top16[row * 16u + tid].id;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                int prev = t_toks[uint(u)];
                if (p.has_sel != 0u && p.rank > 0u && tid < p.rank) {
                    float pv = (prev >= 0) ? df2_bf16(pred_cb[ulong(prev) * p.rank + tid]) : 0.0f;
                    s_ph[tid] = pv * sel_h[ulong(row) * p.rank + tid];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint pass = 0u; pass < 2u; ++pass) {
                    uint k = sg + pass * 8u;
                    if (k < p.top_k) {
                        Df2TopKCandM cand = top16[row * 16u + k];
                        float edge = 0.0f;
                        if (p.has_sel != 0u && p.rank > 0u && cand.id >= 0) {
                            device const uint16_t *sc = succ_cb + ulong(cand.id) * p.rank;
                            float sum = 0.0f;
                            for (uint r = lane; r < p.rank; r += 32u) sum = fma(s_ph[r], df2_bf16(sc[r]), sum);
                            edge = simd_sum(sum);
                        }
                        if (lane == 0u) {
                            float score = cand.val + edge;
                            if (p.softcap > 0.0f && p.softcap_after != 0u) score = p.softcap * metal::precise::tanh(score / p.softcap);
                            s_scores[k] = score;
                            s_cids[k]   = cand.id;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tid == 0u) {
                float inv_t = (p.temp > 1e-4f) ? (1.0f / p.temp) : 1.0f;
                float smax = -1e30f;
                for (uint k = 0u; k < p.top_k; ++k) {
                    if (s_cids[k] >= 0 && s_scores[k] > smax) smax = s_scores[k];
                }
                float esum = 0.0f;
                for (uint k = 0u; k < p.top_k; ++k) {
                    float e = (s_cids[k] >= 0) ? metal::precise::exp((s_scores[k] - smax) * inv_t) : 0.0f;
                    s_exps[k] = e;
                    esum += e;
                }
                float inv_esum = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
                uint B = (u == 0) ? p.max_branch_root : p.max_branch_inner;
                if (B < 1u) B = 1u;
                if (B > p.top_k) B = p.top_k;
                uint used_mask = 0u;
                float p_prob = t_prob[uint(u)];
                uint c_dep = row + 1u;
                for (uint b = 0u; b < B; ++b) {
                    float bsc = -1e30f; int bk = -1;
                    for (uint k = 0u; k < p.top_k; ++k) {
                        if ((used_mask & (1u << k)) != 0u || s_cids[k] < 0) continue;
                        if (s_scores[k] > bsc || (s_scores[k] == bsc && (bk < 0 || s_cids[k] < s_cids[uint(bk)]))) {
                            bsc = s_scores[k]; bk = int(k);
                        }
                    }
                    if (bk < 0) break;
                    used_mask |= (1u << uint(bk));
                    float cond_p = s_exps[uint(bk)] * inv_esum;
                    if (b > 0u && cond_p < p.branch_min_ratio) break;
                    if (f_cnt < 96u) {
                        uint fi = f_cnt++;
                        f_tok[fi]  = s_cids[uint(bk)];
                        f_par[fi]  = u;
                        f_dep[fi]  = c_dep;
                        f_topk[fi] = uint(bk);
                        f_prob[fi] = p_prob * cond_p;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            if (t_cnt >= max_n || f_cnt == 0u) {
                s_done = 1u;
            } else {
                float bp = -1.0f; int bi = -1;
                for (uint i = 0u; i < f_cnt; ++i) {
                    if (f_prob[i] > bp || (f_prob[i] == bp && (bi < 0 || f_dep[i] < f_dep[uint(bi)]))) {
                        bp = f_prob[i]; bi = int(i);
                    }
                }
                if (bi < 0) {
                    s_done = 1u;
                } else {
                    uint idx = t_cnt++;
                    int par = f_par[uint(bi)];
                    t_toks[idx] = f_tok[uint(bi)];
                    t_par[idx]  = par;
                    t_dep[idx]  = f_dep[uint(bi)];
                    t_anc[idx]  = t_anc[uint(par)] | (1u << idx);
                    t_topk[idx] = f_topk[uint(bi)];
                    t_prob[idx] = f_prob[uint(bi)];
                    uint last = --f_cnt;
                    if (uint(bi) != last) {
                        f_tok[uint(bi)]  = f_tok[last];
                        f_par[uint(bi)]  = f_par[last];
                        f_dep[uint(bi)]  = f_dep[last];
                        f_topk[uint(bi)] = f_topk[last];
                        f_prob[uint(bi)] = f_prob[last];
                    }
                    s_exp_node = int(idx);
                    if (t_cnt >= max_n) s_done = 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out->count = t_cnt;
        float cum = 0.0f;
        out->prefix_exp[0] = 0.0f;
        out->prefix_exp[1] = 0.0f;
        for (uint i = 0u; i < t_cnt; ++i) {
            out->toks[i]      = t_toks[i];
            out->parent[i]    = t_par[i];
            out->depth[i]     = t_dep[i];
            out->anc_mask[i]  = t_anc[i];
            out->node_prob[i] = t_prob[i];
            if (i > 0u) {
                cum += t_prob[i];
                out->prefix_exp[i + 1u] = cum;
            }
        }
        for (uint w = t_cnt + 1u; w <= 32u; ++w) out->prefix_exp[w] = cum;
    }
}

/* Wave 8C + 12C: 1-Launch Race-Free In-Place Tap Compaction along Strictly Increasing Winning Tree Path (W <= 32!) */
struct Df2GatherTapsP { uint n_commit; uint tap_w4; uint path_idx[32]; };
kernel void be_m_df2_gather_taps(
    device float4 *taps [[buffer(0)]],
    constant Df2GatherTapsP &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.tap_w4) return;
    for (uint i = 1u; i < p.n_commit; ++i) {
        uint src = p.path_idx[i];
        if (src != i) taps[ulong(i) * p.tap_w4 + gid] = taps[ulong(src) * p.tap_w4 + gid];
    }
}

/* ============================================================================
 * Wave 12C: 2-Stage Top-128 Certified GPU Gumbel-Max / Lossless SpecDec Sampler
 *   - Stage 1 (be_m_spec_sample_s1): Grid (32, M, 1) x 256 threads (4.2 KiB TG, 0 B alloca!)
 *     Computes exact full-vocab (max, sum_exp) AND extracts 32 x 8 = 256 global top candidates.
 *   - Stage 2 (be_m_spec_sample_s2): Grid (M, 1, 1) x 256 threads (3.6 KiB TG, 0 B alloca!)
 *     256-element parallel Bitonic Sort -> Top-128 exact full-vocab softmax -> min_p -> top_p ->
 *     deterministic SplitMix64 sampling:
 *       mode == 0: direct AR / common-random-numbers SpecDec draw (exact marginal p(x) + 0-ULP seed parity!)
 *       mode == 1: lossless Leviathan/Chen coupled rejection (accept w.p. min(1, p(d)/q(d)),
 *                  residual draw from norm(max(0, p(x) - q(x))))!
 * ============================================================================ */
struct SpecSampleP {
    uint  M;
    uint  V;
    float temp;
    float top_p;
    float min_p;
    uint  seed_lo;
    uint  seed_hi;
    uint  step_base;
    uint  mode;      /* 0=direct/CRN sample, 1=coupled rejection+residual */
    uint  has_qdist; /* 1 if draft_q_ids/probs provided for mode==1 */
    uint  use_depth; /* 1 to add depth_map[row] instead of row to step_base */
    uint  _pad;
};
inline float spec_sm64_u01(ulong seed, ulong stream) {
    ulong z = seed + (stream * 0x9E3779B97F4A7C15ul) + 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31u);
    /* Map top 24 bits strictly into (0, 1) */
    return (float((z >> 40u) & 0xFFFFFFul) + 0.5f) * (1.0f / 16777216.0f);
}
kernel void be_m_spec_sample_s1(
    device const float *logits [[buffer(0)]],
    device Df2TopKCandM *part_cands [[buffer(1)]], /* [M, 32, 8] */
    device float2 *part_stats [[buffer(2)]],       /* [M, 32] = (c_max, c_sum_exp) */
    constant SpecSampleP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint chunk = tgid.x, row = tgid.y;
    if (chunk >= 32u || row >= p.M) return;
    uint csz = (p.V + 31u) >> 5u;
    uint lo = chunk * csz, hi = min(p.V, lo + csz);
    device const float *lr = logits + ulong(row) * p.V;
    float inv_t = (p.temp > 1e-6f) ? (1.0f / p.temp) : 1.0f;

    float t0 = -1e30f, t1 = -1e30f;
    int i0 = -1, i1 = -1;
    for (uint i = lo + tid; i < hi; i += 256u) {
        float lv = lr[i];
        if (!isfinite(lv)) lv = -1e30f;
        int gid = int(i);
        if (lv > t0 || (lv == t0 && (i0 < 0 || gid < i0))) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1 || (lv == t1 && (i1 < 0 || gid < i1))) { t1 = lv; i1 = gid; }
    }

    threadgroup float c_val[512];
    threadgroup int   c_id[512];
    threadgroup float sm_v[8];
    threadgroup int   sm_p[8];
    threadgroup float sm_l[8];

    /* Chunk exact max for numerically stable full-vocab softmax */
    float smx = simd_max(t0);
    if (lane == 0u) sm_v[sg] = smx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max((lane < 8u) ? sm_v[lane] : -1e30f);
        if (lane == 0u) sm_v[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cmax = sm_v[0];
    float sexp = 0.0f;
    if (p.temp > 1e-6f && cmax > -1e29f) {
        for (uint i = lo + tid; i < hi; i += 256u) {
            float lv = lr[i];
            if (isfinite(lv)) sexp += metal::precise::exp((lv - cmax) * inv_t);
        }
    }
    float sg_se = simd_sum(sexp);
    if (lane == 0u) sm_l[sg] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm_l[lane] : 0.0f);
        if (lane == 0u) part_stats[ulong(row) * 32u + chunk] = float2(cmax, tot);
    }

    c_val[tid] = t0; c_id[tid] = i0;
    c_val[tid + 256u] = t1; c_id[tid + 256u] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(row) * 32u + chunk) * 8u;
    for (uint k = 0u; k < 8u; ++k) {
        float bv = c_val[tid]; int bp = int(tid); int bid = c_id[tid];
        float bv2 = c_val[tid + 256u]; int bid2 = c_id[tid + 256u];
        if (bv2 > bv || (bv2 == bv && bid2 >= 0 && (bid < 0 || bid2 < bid))) { bv = bv2; bp = int(tid + 256u); bid = bid2; }
        for (ushort st = 16; st >= 1; st >>= 1) {
            float ov = simd_shuffle_down(bv, st);
            int op = simd_shuffle_down(bp, st);
            int oid = simd_shuffle_down(bid, st);
            if (ov > bv || (ov == bv && oid >= 0 && (bid < 0 || oid < bid))) { bv = ov; bp = op; bid = oid; }
        }
        if (lane == 0u) { sm_v[sg] = bv; sm_p[sg] = bp; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gv = (lane < 8u) ? sm_v[lane] : -1e30f;
            int gp = (lane < 8u) ? sm_p[lane] : 0;
            int gid = (lane < 8u) ? c_id[uint(gp)] : -1;
            for (ushort st = 4; st >= 1; st >>= 1) {
                float ov = simd_shuffle_down(gv, st);
                int op = simd_shuffle_down(gp, st);
                int oid = simd_shuffle_down(gid, st);
                if (ov > gv || (ov == gv && oid >= 0 && (gid < 0 || oid < gid))) { gv = ov; gp = op; gid = oid; }
            }
            if (lane == 0u) {
                part_cands[out_base + k] = Df2TopKCandM{ c_val[uint(gp)], c_id[uint(gp)] };
                c_val[uint(gp)] = -1e30f;
                c_id[uint(gp)] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_spec_sample_s2(
    device const Df2TopKCandM *part_cands [[buffer(0)]], /* [M, 256] */
    device const float2 *part_stats [[buffer(1)]],       /* [M, 32] */
    device const int *draft_ids [[buffer(2)]],           /* [M] (mode==1) */
    device const Df2TopKCandM *draft_q [[buffer(3)]],    /* [M, 16] optional soft draft q(val=prob, id=tok) */
    device const uint *depth_map [[buffer(4)]],          /* [M] optional tree depth */
    device int *out_tok [[buffer(5)]],                   /* [M] */
    device uint *out_accept [[buffer(6)]],               /* [M] (mode==1) */
    constant SpecSampleP &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float c_val[256];
    threadgroup int   c_id[256];
    threadgroup float s_p[128];
    threadgroup float s_r[128];
    threadgroup float s_cm[32];
    threadgroup float s_cl[32];

    Df2TopKCandM c = part_cands[ulong(row) * 256u + tid];
    c_val[tid] = c.val;
    c_id[tid]  = c.id;
    if (tid < 32u) {
        float2 st = part_stats[ulong(row) * 32u + tid];
        s_cm[tid] = st.x;
        s_cl[tid] = st.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Exact 256-element parallel Bitonic Sort descending (tie-break smaller token ID) */
    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0u);
                float va = c_val[tid], vb = c_val[ixj];
                int ia = c_id[tid], ib = c_id[ixj];
                bool a_gt_b = (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
                if (desc ? (!a_gt_b) : a_gt_b) {
                    c_val[tid] = vb; c_id[tid] = ib;
                    c_val[ixj] = va; c_id[ixj] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        if (p.temp <= 1e-6f || c_id[0] < 0) {
            int top0 = (c_id[0] >= 0) ? c_id[0] : 0;
            out_tok[row] = top0;
            if (p.mode != 0u) out_accept[row] = (draft_ids[row] == top0) ? 1u : 0u;
            return;
        }
        float inv_t = 1.0f / p.temp;
        float gmax = -1e30f;
        for (uint i = 0u; i < 32u; ++i) gmax = max(gmax, s_cm[i]);
        float gsum = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            if (s_cm[i] > -1e29f) gsum += s_cl[i] * metal::precise::exp((s_cm[i] - gmax) * inv_t);
        }
        float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 1.0f;
        float p0 = (c_id[0] >= 0) ? (metal::precise::exp((c_val[0] - gmax) * inv_t) * inv_g) : 0.0f;
        float min_thresh = (p.min_p > 0.0f) ? (p.min_p * p0) : 0.0f;

        uint keep = 0u;
        float cum_p = 0.0f;
        float top_p_lim = (p.top_p > 0.0f && p.top_p < 1.0f) ? p.top_p : 1.0f;
        for (uint i = 0u; i < 128u; ++i) {
            if (c_id[i] < 0) break;
            float pi = metal::precise::exp((c_val[i] - gmax) * inv_t) * inv_g;
            if (i > 0u && pi < min_thresh) break;
            s_p[i] = pi;
            cum_p += pi;
            keep = i + 1u;
            if (cum_p >= top_p_lim) break;
        }
        if (keep == 0u) { s_p[0] = 1.0f; keep = 1u; cum_p = 1.0f; }
        float inv_norm = (cum_p > 0.0f) ? (1.0f / cum_p) : 1.0f;
        for (uint i = 0u; i < keep; ++i) s_p[i] *= inv_norm;

        ulong seed = ulong(p.seed_lo) | (ulong(p.seed_hi) << 32u);
        ulong step_id = ulong(p.step_base) + ulong((p.use_depth != 0u) ? depth_map[row] : row);

        if (p.mode == 0u) {
            float u = spec_sm64_u01(seed, step_id);
            float acc = 0.0f;
            int chosen = c_id[0];
            for (uint i = 0u; i < keep; ++i) {
                acc += s_p[i];
                if (u <= acc || i + 1u == keep) { chosen = c_id[i]; break; }
            }
            out_tok[row] = chosen;
            out_accept[row] = 0u;
        } else {
            int dtok = draft_ids[row];
            float pd = 0.0f;
            for (uint i = 0u; i < keep; ++i) if (c_id[i] == dtok) { pd = s_p[i]; break; }
            float qd = (dtok >= 0) ? 1.0f : 0.0f;
            if (p.has_qdist != 0u && dtok >= 0) {
                qd = 0.0f;
                for (uint k = 0u; k < 16u; ++k) {
                    Df2TopKCandM qc = draft_q[ulong(row) * 16u + k];
                    if (qc.id == dtok) { qd = max(qc.val, 1e-7f); break; }
                }
                if (qd <= 0.0f) qd = 1e-7f;
            }
            float u_acc = spec_sm64_u01(seed, step_id * 2ul);
            bool accepted = (dtok >= 0) && (u_acc * qd <= pd);
            out_accept[row] = accepted ? 1u : 0u;

            /* Coupled lossless residual norm(max(0, p(x) - q(x))) (or full p(x) if dtok < 0 bonus slot!) */
            float rsum = 0.0f;
            for (uint i = 0u; i < keep; ++i) {
                float qi = 0.0f;
                if (dtok >= 0) {
                    if (p.has_qdist != 0u) {
                        for (uint k = 0u; k < 16u; ++k) {
                            Df2TopKCandM qc = draft_q[ulong(row) * 16u + k];
                            if (qc.id == c_id[i]) { qi = qc.val; break; }
                        }
                    } else if (c_id[i] == dtok) {
                        qi = 1.0f;
                    }
                }
                float ri = max(0.0f, s_p[i] - qi);
                s_r[i] = ri;
                rsum += ri;
            }
            float u_res = spec_sm64_u01(seed, step_id * 2ul + 1ul);
            int chosen = c_id[0];
            if (rsum > 1e-12f) {
                float inv_r = 1.0f / rsum, acc = 0.0f;
                for (uint i = 0u; i < keep; ++i) {
                    acc += s_r[i] * inv_r;
                    if (u_res <= acc || i + 1u == keep) { chosen = c_id[i]; break; }
                }
            } else {
                float acc = 0.0f;
                for (uint i = 0u; i < keep; ++i) {
                    acc += s_p[i];
                    if (u_res <= acc || i + 1u == keep) { chosen = c_id[i]; break; }
                }
            }
            out_tok[row] = chosen;
        }
    }
}
)MSL";

struct Df2TreeOutHost {
    uint32_t count;
    int32_t  toks[32];
    int32_t  parent[32];
    uint32_t depth[32];
    uint32_t anc_mask[32];
    float    node_prob[32];
    float    prefix_exp[33];
};

/* Rule-0 Empirical Adaptive Speculative Controller + Verbatim N-Gram Lookup (PR #55 port!) */
class BeMetalAdaptiveSpecCtrl {
public:
    void reset(uint32_t max_depth = 15u, uint32_t trained_block = 8u) {
        max_depth_ = std::max(2u, std::min(15u, max_depth));
        start_depth_ = std::max(2u, std::min(max_depth_, (trained_block > 1u) ? (trained_block - 1u) : 7u));
        for (int i = 0; i < 16; ++i) {
            pos_acc_[i] = 0.0;
            pos_obs_[i] = 0.0;
        }
        all_acc_ = 2.0 * 0.84;
        all_obs_ = 2.0;
        ar_steps_ = 0;
        ar_ms_ = 0.0;
        memset(draft_ms_, 0, sizeof(draft_ms_));
        memset(verify_ms_, 0, sizeof(verify_ms_));
        parked_ar_left_ = 0;
        sub_ar_streak_ = 0;
        reprobe_span_ = 8;
        lookup_acc_ema_ = 0.85;
        ngram_index_.clear();
        indexed_len_ = 0;
        spec_cycles_ = 0;
        last_depth_ = start_depth_;
        any_draft_ms_ = 0.0;
        last_w_ = 0u;
        tree_calib_ = 1.0;
        tree_draft_ms_ = 0.0;
    }

    uint32_t choose_tree_width(const Df2TreeOutHost& tree, uint32_t remaining_budget, uint32_t fixed_w) const {
        if (remaining_budget <= 1u || tree.count <= 1u) return 1u;
        if (fixed_w > 0u) return std::max<uint32_t>(2u, std::min<uint32_t>(fixed_w, tree.count));
        if (parked_ar_left_ > 0) return 1u;
        const uint32_t max_w = std::min<uint32_t>(tree.count, 32u);
        if (spec_cycles_ < 2u) return std::min<uint32_t>(max_w, 16u);

        double est_ar = ar_ms_;
        if (est_ar <= 0.0) {
            for (int w = 32; w >= 2; --w) {
                if (verify_ms_[w] > 0.0) {
                    est_ar = verify_ms_[w] / (1.0 + 0.14 * (double)(w - 1));
                    break;
                }
            }
        }
        if (est_ar <= 0.0) return std::min<uint32_t>(max_w, 16u);

        auto est_v_ms = [&](uint32_t w) -> double {
            if (verify_ms_[w] > 0.0) return verify_ms_[w];
            int lo = -1, hi = -1;
            for (int i = (int)w - 1; i >= 2; --i) if (verify_ms_[i] > 0.0) { lo = i; break; }
            for (int i = (int)w + 1; i <= 32; ++i) if (verify_ms_[i] > 0.0) { hi = i; break; }
            if (lo > 0 && hi > 0) {
                double t = (double)((int)w - lo) / (double)(hi - lo);
                return verify_ms_[lo] * (1.0 - t) + verify_ms_[hi] * t;
            }
            if (lo > 0) return verify_ms_[lo] * ((1.0 + 0.14 * (double)(w - 1)) / (1.0 + 0.14 * (double)(lo - 1)));
            if (hi > 0) return verify_ms_[hi] * ((1.0 + 0.14 * (double)(w - 1)) / (1.0 + 0.14 * (double)(hi - 1)));
            return est_ar * (1.0 + 0.14 * (double)(w - 1));
        };
        double d_ms = (tree_draft_ms_ > 0.0) ? tree_draft_ms_ : (0.28 * est_ar);
        /* Wave 12C Wide [8, 16, 32] Lattice Tree Ladder */
        static constexpr uint32_t kWLadder[] = { 4u, 8u, 12u, 16u, 24u, 32u };
        uint32_t best_w = std::min<uint32_t>(max_w, 8u);
        double best_rate = (1.0 / est_ar) * 0.85;
        for (uint32_t wc : kWLadder) {
            uint32_t w = std::min(wc, max_w);
            if (w < 2u) continue;
            double exp_toks = 1.0 + tree_calib_ * (double)tree.prefix_exp[w];
            double rate = exp_toks / std::max(d_ms + est_v_ms(w), 1e-4);
            if (rate > best_rate) { best_rate = rate; best_w = w; }
            if (w == max_w) break;
        }
        return best_w;
    }

    void observe_tree(uint32_t W, double pred_exp, uint32_t accepted, double draft_ms, double verify_ms, bool hit_leaf) {
        ++spec_cycles_;
        ar_steps_ = 0;
        if (draft_ms > 0.0) tree_draft_ms_ = (tree_draft_ms_ <= 0.0) ? draft_ms : (0.75 * tree_draft_ms_ + 0.25 * draft_ms);
        if (W >= 2u && W <= 32u && verify_ms > 0.0) {
            verify_ms_[W] = (verify_ms_[W] <= 0.0) ? verify_ms : (0.75 * verify_ms_[W] + 0.25 * verify_ms);
            last_w_ = W;
        }
        double obs_ratio = (double)accepted / std::max(0.25, pred_exp);
        if (obs_ratio > 1.6) obs_ratio = 1.6;
        /* Wiki Dead-End #42: only exempt childless-leaf saturation when acc >= max(3, W/2)! */
        if (hit_leaf && accepted >= std::max<uint32_t>(3u, W / 2u)) {
            if (obs_ratio > tree_calib_) tree_calib_ = std::min(1.35, 0.85 * tree_calib_ + 0.15 * obs_ratio);
        } else {
            tree_calib_ = std::max(0.35, std::min(1.35, 0.85 * tree_calib_ + 0.15 * obs_ratio));
        }
        if (ar_ms_ > 0.0) {
            double spec_rate = (double)(accepted + 1u) / std::max(draft_ms + verify_ms, 1e-4);
            if (spec_rate < (1.0 / ar_ms_) * 0.85) {
                if (++sub_ar_streak_ >= 4) {
                    parked_ar_left_ = reprobe_span_;
                    reprobe_span_ = std::min(16, reprobe_span_ * 2);
                    sub_ar_streak_ = 0;
                }
            } else {
                sub_ar_streak_ = 0;
                reprobe_span_ = 8;
            }
        }
    }

    uint32_t try_prompt_lookup(const std::vector<int32_t>& history, uint32_t max_k, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        const int n = (int)history.size();
        if (max_k == 0u || n < 16 || lookup_acc_ema_ < 0.35) return 0u;
        const int scan_lo = std::max(0, n - 32768);
        if (indexed_len_ > n) { ngram_index_.clear(); indexed_len_ = 0; }
        const int idx_start = std::max(2, std::max(indexed_len_, scan_lo + 2));
        for (int i = idx_start; i < n - 1; ++i) {
            uint64_t h = ((uint64_t)(uint32_t)history[i - 2] * 0x9E3779B97F4A7C15ULL)
                       ^ ((uint64_t)(uint32_t)history[i - 1] * 0xBF58476D1CE4E5B9ULL)
                       ^ ((uint64_t)(uint32_t)history[i]     * 0x94D049BB133111EBULL);
            h ^= (h >> 30);
            auto& b = ngram_index_[h];
            b.pos[3] = b.pos[2]; b.pos[2] = b.pos[1]; b.pos[1] = b.pos[0];
            b.pos[0] = i;
            if (b.cnt < 4) ++b.cnt;
        }
        indexed_len_ = std::max(indexed_len_, n - 1);
        uint64_t qh = ((uint64_t)(uint32_t)history[n - 3] * 0x9E3779B97F4A7C15ULL)
                    ^ ((uint64_t)(uint32_t)history[n - 2] * 0xBF58476D1CE4E5B9ULL)
                    ^ ((uint64_t)(uint32_t)history[n - 1] * 0x94D049BB133111EBULL);
        qh ^= (qh >> 30);
        auto it = ngram_index_.find(qh);
        if (it == ngram_index_.end()) return 0u;
        const int max_gram = std::min(16, n - 1);
        int best_pos = -1, best_len = 0;
        for (int c = 0; c < it->second.cnt; ++c) {
            const int end_i = it->second.pos[c];
            if (end_i < scan_lo + 4 || end_i >= n - 1) continue;
            if (history[end_i] != history[n - 1] || history[end_i - 1] != history[n - 2] || history[end_i - 2] != history[n - 3]) continue;
            int mlen = 3;
            while (mlen < max_gram && end_i - mlen >= scan_lo && history[end_i - mlen] == history[n - 1 - mlen]) ++mlen;
            if (mlen >= 5 && mlen > best_len && end_i + 1 < n) {
                best_len = mlen; best_pos = end_i + 1;
                if (mlen >= 8) break;
            }
        }
        if (best_pos < 0) return 0u;
        int copy_k = std::min((int)max_k, n - best_pos);
        if (best_len < 6) copy_k = std::min(copy_k, 10);
        if (copy_k < 4) return 0u;
        out_draft.assign(history.begin() + best_pos, history.begin() + best_pos + copy_k);
        return (uint32_t)copy_k;
    }

    uint32_t choose_depth(uint32_t remaining_budget, uint32_t fixed_k) const {
        if (remaining_budget <= 1u) return 0u;
        if (fixed_k > 0u) return std::min({ fixed_k, 15u, remaining_budget - 1u });
        if (parked_ar_left_ > 0) return 0u;
        const uint32_t cap = std::min(max_depth_, remaining_budget - 1u);
        const double est_ar = (ar_ms_ > 0.0) ? ar_ms_ : ((last_w_ > 0u && verify_ms_[last_w_] > 0.0) ? (verify_ms_[last_w_] / width_cost(last_w_)) : 0.0);
        if (est_ar <= 0.0) return std::min(start_depth_, cap);

        static constexpr uint32_t kLadder[] = { 3u, 5u, 7u, 9u, 11u, 13u, 15u };
        uint32_t best_k = 0u;
        double best_rate = (1.0 / est_ar) * 0.90;
        double expected = 1.0, reach = 1.0;
        uint32_t j = 0u, last = 0u;
        for (uint32_t k : kLadder) {
            const uint32_t kc = std::min(k, cap);
            if (kc == last) break;
            last = kc;
            for (; j < kc; ++j) {
                reach *= accept_rate(j);
                expected += reach;
            }
            const double v_ms = (verify_ms_[kc + 1u] > 0.0) ? verify_ms_[kc + 1u] : (est_ar * width_cost(kc + 1u));
            const double d_ms = (draft_ms_[kc] > 0.0) ? draft_ms_[kc] : ((any_draft_ms_ > 0.0) ? any_draft_ms_ : (0.13 * est_ar));
            const double rate = expected / std::max(d_ms + v_ms, 1e-4);
            if (rate > best_rate) { best_rate = rate; best_k = kc; }
        }
        if (best_k == 0u && ar_steps_ >= 16) best_k = std::min(3u, cap);
        return best_k;
    }

    void observe_ar(double ar_ms) {
        if (ar_ms <= 0.0) return;
        ar_ms_ = (ar_ms_ <= 0.0) ? ar_ms : (0.75 * ar_ms_ + 0.25 * ar_ms);
        ++ar_steps_;
        if (parked_ar_left_ > 0) --parked_ar_left_;
    }

    void observe_spec(uint32_t depth, uint32_t accepted, double draft_ms, double verify_ms, bool used_lookup) {
        ++spec_cycles_;
        last_depth_ = depth;
        if (used_lookup) {
            double frac = (double)accepted / std::max(1u, depth);
            lookup_acc_ema_ = 0.8 * lookup_acc_ema_ + 0.2 * frac;
        } else {
            ar_steps_ = 0;
            constexpr double kDecay = 0.90;
            const uint32_t seen = std::min(accepted + 1u, depth);
            const double keep = std::pow(0.97, (double)seen);
            all_acc_ = all_acc_ * keep + (double)std::min(accepted, depth);
            all_obs_ = all_obs_ * keep + (double)seen;
            for (uint32_t j = 0; j < depth && j < 16u; ++j) {
                if (j < accepted) {
                    pos_acc_[j] = pos_acc_[j] * kDecay + 1.0;
                    pos_obs_[j] = pos_obs_[j] * kDecay + 1.0;
                } else if (j == accepted) {
                    pos_acc_[j] = pos_acc_[j] * kDecay;
                    pos_obs_[j] = pos_obs_[j] * kDecay + 1.0;
                    break;
                }
            }
            if (depth >= 1u && depth <= 15u && draft_ms > 0.0) {
                draft_ms_[depth] = (draft_ms_[depth] <= 0.0) ? draft_ms : (0.75 * draft_ms_[depth] + 0.25 * draft_ms);
                any_draft_ms_ = draft_ms_[depth];
            }
        }
        const uint32_t W = depth + 1u;
        if (W >= 2u && W <= 16u && verify_ms > 0.0) {
            verify_ms_[W] = (verify_ms_[W] <= 0.0) ? verify_ms : (0.75 * verify_ms_[W] + 0.25 * verify_ms);
            last_w_ = W;
        }
        if (ar_ms_ > 0.0) {
            double spec_rate = (double)(accepted + 1u) / std::max(draft_ms + verify_ms, 1e-4);
            if (spec_rate < (1.0 / ar_ms_) * 0.85) {
                if (++sub_ar_streak_ >= 4) {
                    parked_ar_left_ = reprobe_span_;
                    reprobe_span_ = std::min(16, reprobe_span_ * 2); /* Wave 14 cap <= 16 */
                    sub_ar_streak_ = 0;
                }
            } else {
                sub_ar_streak_ = 0;
                reprobe_span_ = 8;
            }
        }
    }

private:
    double accept_rate(uint32_t j) const {
        constexpr double kLean = 4.0;
        return (pos_acc_[j] + kLean * all_acc_ / all_obs_) / (pos_obs_[j] + kLean);
    }
    static double width_cost(uint32_t W) { return 1.0 + 0.03 * (double)(W - 1u); }

    struct PosBucket { int32_t pos[4] = { -1, -1, -1, -1 }; int8_t cnt = 0; };
    uint32_t max_depth_ = 15u, start_depth_ = 7u, last_depth_ = 7u;
    double   pos_acc_[16]{}, pos_obs_[16]{};
    double   all_acc_ = 1.68, all_obs_ = 2.0;
    int      ar_steps_ = 0;
    double   ar_ms_ = 0.0;
    double   draft_ms_[17]{}, verify_ms_[34]{};
    int      parked_ar_left_ = 0, sub_ar_streak_ = 0, reprobe_span_ = 8;
    double   lookup_acc_ema_ = 0.85;
    std::unordered_map<uint64_t, PosBucket> ngram_index_;
    int      indexed_len_ = 0;
    uint64_t spec_cycles_ = 0;
    double   any_draft_ms_ = 0.0;
    uint32_t last_w_ = 0u;
    double   tree_calib_ = 1.0, tree_draft_ms_ = 0.0;
};

struct MetalDFlash2Layer {
    id<MTLBuffer> in_norm = nil, post_attn_norm = nil, q_norm = nil, k_norm = nil;
    id<MTLBuffer> attn_conv_base = nil, mlp_conv_base = nil;
    MetalMatrix   attn_conv_proj, mlp_conv_proj;
    MetalMatrix   q_proj, k_proj, v_proj, o_proj;
    MetalMatrix   gate_proj, up_proj, down_proj;
    id<MTLBuffer> k_cache = nil, v_cache = nil;
};

struct BeMetalDFlash2Drafter {
    bool loaded = false;
    uint32_t num_layers = 5, hidden_size = 2048, inter_size = 6144;
    uint32_t q_heads = 16, kv_heads = 2, head_dim = 128, vocab_size = 248320;
    uint32_t sliding_window = 2048, kv_cap = 2176, block_size = 8;
    int32_t  mask_token_id = 248077;
    uint32_t conv_kernel_size = 2, conv_group_size = 16;
    uint32_t selector_rank = 256, selector_top_k = 16;
    float    rms_eps = 1e-6f, rope_theta = 10000000.0f, output_mult = 1.0f, final_softcap = 0.0f;
    bool     softcap_after_corr = false, has_selector = false, is_causal = true;
    std::vector<uint8_t> layer_causal;
    std::vector<uint32_t> target_layer_ids;
    std::unordered_map<uint32_t, uint32_t> tap_slot_by_layer;

    /* Pipelines */
    id<MTLComputePipelineState> p_cap_tap = nil, p_conv0 = nil, p_conv1_rms = nil;
    id<MTLComputePipelineState> p_qkr_kv = nil, p_attn = nil;
    id<MTLComputePipelineState> p_idx_aff = nil, p_idx_bf16 = nil, p_q4_sg32_lm = nil, p_top16 = nil, p_top16_part = nil, p_top16_merge = nil, p_markov = nil, p_lattice_edges = nil, p_markov_tree = nil, p_gather_taps = nil;
    id<MTLComputePipelineState> p_spec_sample_s1 = nil, p_spec_sample_s2 = nil;

    /* Weights */
    MetalMatrix fc, sel_hidden_proj, q4_head;
    id<MTLBuffer> hidden_norm = nil, final_norm = nil, inv_freq = nil;
    id<MTLBuffer> pred_cb = nil, succ_cb = nil;
    std::vector<MetalDFlash2Layer> layers;
    uint64_t weight_bytes = 0;
    uint64_t checkpoint = 0ULL; /* PR #49: config + shard file identity for saved KV windows */

    /* Runtime state & GPU buffers */
    uint32_t kv_len = 0, commit_chunk = 2048, max_rows = 16, tap_cap_rows = 0;
    id<MTLBuffer> b_taps = nil, b_ids = nil, b_h = nil, b_x = nil, b_prep = nil, b_y = nil, b_delta = nil;
    id<MTLBuffer> b_q = nil, b_k = nil, b_v = nil, b_attn = nil, b_gate = nil, b_up = nil, b_act = nil;
    id<MTLBuffer> b_k_conc = nil, b_v_conc = nil;
    id<MTLBuffer> b_sel_h = nil, b_logits = nil, b_top16 = nil, b_top16_part = nil, b_out_ids = nil, b_lattice_edges = nil, b_tree_out = nil;
    id<MTLBuffer> b_samp_cands = nil, b_samp_stats = nil, b_samp_draft = nil, b_samp_depth = nil, b_samp_tok = nil, b_samp_acc = nil;

    /* Wave 12C: 2-Tier Progressive Draft Vocabulary (Tier 1: 32K fast base -> auto-promotes to Tier 2: 96K on OOV rise!) */
    uint32_t tier1_base_vocab = 32768u;
    uint32_t tier2_base_vocab = 98304u;
    uint32_t active_base_vocab = 32768u;
    uint32_t vocab_tier = 1u;
    uint32_t vocab_oov_hits = 0u, vocab_obs = 0u;
    std::vector<int32_t> h_active_rows;
    std::vector<uint8_t> h_active_bitmap;
    id<MTLBuffer> b_active_rows = nil;
    uint32_t active_count = 0;
    bool active_dirty = true;
    bool sampler_ready = false;

    BeMetalAdaptiveSpecCtrl ctrl;

    void reset_kv() { kv_len = 0; }

    void reset_active_vocab() {
        vocab_tier = (getenv("BE_DF2_TIER2") != nullptr && atoi(getenv("BE_DF2_TIER2")) != 0) ? 2u : 1u;
        active_base_vocab = (vocab_tier == 1u && vocab_size > 65536u) ? tier1_base_vocab : tier2_base_vocab;
        vocab_oov_hits = 0u; vocab_obs = 0u;
        h_active_rows.clear();
        h_active_bitmap.assign(vocab_size, 0u);
        active_dirty = true;
        auto add = [&](int32_t t) {
            if (t >= 0 && (uint32_t)t < vocab_size && !h_active_bitmap[(size_t)t]) {
                h_active_bitmap[(size_t)t] = 1u;
                h_active_rows.push_back(t);
            }
        };
        uint32_t base_lim = std::min(vocab_size, active_base_vocab);
        h_active_rows.reserve(std::min(vocab_size, tier2_base_vocab) + 1024u);
        for (uint32_t t = 0u; t < base_lim; ++t) add((int32_t)t);
        if (vocab_size > 248000u) {
            for (uint32_t t = 248000u; t < std::min(vocab_size, 248100u); ++t) add((int32_t)t);
        }
    }

    void promote_vocab_tier2() {
        if (vocab_tier >= 2u || vocab_size <= active_base_vocab) return;
        vocab_tier = 2u;
        active_base_vocab = std::min(vocab_size, tier2_base_vocab);
        /* Rebuild contiguous [0 .. active_base_vocab) prefix first so q4_head aligns identically! */
        std::vector<int32_t> extras;
        for (int32_t t : h_active_rows) if ((uint32_t)t >= active_base_vocab) extras.push_back(t);
        h_active_rows.clear();
        h_active_bitmap.assign(vocab_size, 0u);
        for (uint32_t t = 0u; t < active_base_vocab; ++t) { h_active_bitmap[t] = 1u; h_active_rows.push_back((int32_t)t); }
        for (int32_t t : extras) {
            if (t >= 0 && (uint32_t)t < vocab_size && !h_active_bitmap[(size_t)t]) {
                h_active_bitmap[(size_t)t] = 1u;
                h_active_rows.push_back(t);
            }
        }
        active_dirty = true;
    }

    void note_token(int32_t t) {
        if (t < 0 || (uint32_t)t >= vocab_size) return;
        ++vocab_obs;
        if (!h_active_bitmap[(size_t)t]) {
            ++vocab_oov_hits;
            h_active_bitmap[(size_t)t] = 1u;
            h_active_rows.push_back(t);
            active_dirty = true;
            if (vocab_tier == 1u && vocab_obs >= 64u && (vocab_oov_hits * 25u > vocab_obs || h_active_rows.size() > active_base_vocab + 2048u)) {
                promote_vocab_tier2();
            }
        }
    }

    void note_tokens(const int32_t* toks, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) note_token(toks[i]);
    }

    void sync_active_vocab() {
        if (!active_dirty || !b_active_rows) return;
        active_count = (uint32_t)h_active_rows.size();
        if (active_count > 0u) memcpy([b_active_rows contents], h_active_rows.data(), active_count * 4u);
        active_dirty = false;
    }

    template <typename AotCacheT = void>
    bool init_pipelines(id<MTLDevice> dev, AotCacheT* aot_cache = nullptr) {
        if (p_cap_tap && p_spec_sample_s1 && p_spec_sample_s2 && p_lattice_edges) return true;
        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        if constexpr (!std::is_void_v<AotCacheT>) {
            if (aot_cache) {
                lib = aot_cache->load_library("dflash2", kMetalDFlash2MSL, false, true, true, nullptr, &err);
            }
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDFlash2MSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) {
            fprintf(stderr, "kMetalDFlash2MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> pso = aot_cache->get_pso("dflash2", lib, nm, false);
                    if (pso) return pso;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_cap_tap        = mk("be_m_df2_capture_tap");
        p_conv0          = mk("be_m_df2_conv0");
        p_conv1_rms      = mk("be_m_df2_conv1_add_rms");
        p_qkr_kv         = mk("be_m_df2_qknorm_rope_kv_ring");
        p_attn           = mk("be_m_df2_noncausal_attn");
        p_idx_aff        = mk("be_m_df2_idx_lm_affine");
        p_idx_bf16       = mk("be_m_df2_idx_lm_bf16");
        p_q4_sg32_lm     = mk("be_m_df2_q4_sg32_lm");
        p_top16          = mk("be_m_df2_extract_top16");
        p_top16_part     = mk("be_m_df2_top16_part");
        p_top16_merge    = mk("be_m_df2_top16_merge");
        p_markov         = mk("be_m_df2_markov_select");
        p_lattice_edges  = mk("be_m_dflash2_lattice_edges");
        p_markov_tree    = mk("be_m_df2_markov_tree_select");
        p_gather_taps    = mk("be_m_df2_gather_taps");
        p_spec_sample_s1 = mk("be_m_spec_sample_s1");
        p_spec_sample_s2 = mk("be_m_spec_sample_s2");
        return (p_cap_tap && p_conv0 && p_conv1_rms && p_qkr_kv && p_attn && p_idx_aff && p_idx_bf16 && p_q4_sg32_lm &&
                p_top16 && p_top16_part && p_top16_merge && p_markov && p_lattice_edges && p_markov_tree && p_gather_taps &&
                p_spec_sample_s1 && p_spec_sample_s2);
    }

    template <typename AotCacheT = void>
    bool init_sampler(id<MTLDevice> dev, uint32_t max_samp_m = 36u, AotCacheT* aot_cache = nullptr) {
        if (sampler_ready) return true;
        if (!init_pipelines(dev, aot_cache)) return false;
        b_samp_cands = [dev newBufferWithLength:(size_t)max_samp_m * 256u * 8u options:MTLResourceStorageModePrivate];
        b_samp_stats = [dev newBufferWithLength:(size_t)max_samp_m * 32u * 8u options:MTLResourceStorageModePrivate];
        b_samp_draft = [dev newBufferWithLength:(size_t)max_samp_m * 4u options:MTLResourceStorageModeShared];
        b_samp_depth = [dev newBufferWithLength:(size_t)max_samp_m * 4u options:MTLResourceStorageModeShared];
        b_samp_tok   = [dev newBufferWithLength:(size_t)max_samp_m * 4u options:MTLResourceStorageModeShared];
        b_samp_acc   = [dev newBufferWithLength:(size_t)max_samp_m * 4u options:MTLResourceStorageModeShared];
        sampler_ready = (p_spec_sample_s1 && p_spec_sample_s2 && b_samp_cands && b_samp_stats && b_samp_draft && b_samp_depth && b_samp_tok && b_samp_acc);
        return sampler_ready;
    }

    /* Wave 8B + 12C: Build Contiguous Q4/g64 Proposal-Only Head up to Tier-2 (96K) so Tier-1->Tier-2 promotion is instant! */
    void build_q4_proposal_head(id<MTLDevice> dev, const MetalMatrix& d_head) {
        if (getenv("BE_DF2_Q4_HEAD") != nullptr && atoi(getenv("BE_DF2_Q4_HEAD")) == 0) return;
        if (d_head.kind != 4u || d_head.bits != 8u || d_head.gs != 64u || d_head.signs != nil) return;
        if ((d_head.K & 63u) != 0u || d_head.N < 100000u || !d_head.w || !d_head.s || !d_head.b) return;
        const uint32_t N = std::min<uint32_t>(d_head.N, tier2_base_vocab);
        const uint32_t K = d_head.K, gs = 64u, gpr = K / gs, wpr = K / 8u;
        const uint8_t* sw = (const uint8_t*)[d_head.w contents];
        const uint16_t* ss = (const uint16_t*)[d_head.s contents];
        const uint16_t* sb = (const uint16_t*)[d_head.b contents];
        if (!sw || !ss || !sb) return;
        auto bf16_f = [](uint16_t b) -> float { uint32_t u = (uint32_t)b << 16u; float f = 0.0f; memcpy(&f, &u, 4); return f; };
        auto f_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0; memcpy(&u, &f, 4);
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16u) | 0x0040u);
            return (uint16_t)((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
        };
        id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)N * wpr * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)N * gpr * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)N * gpr * 2u options:MTLResourceStorageModeShared];
        uint32_t* dw = (uint32_t*)[bw contents];
        uint16_t* ds = (uint16_t*)[bs contents];
        uint16_t* db = (uint16_t*)[bb contents];
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* wr = sw + (size_t)r * K;
            const uint16_t* sr = ss + (size_t)r * gpr;
            const uint16_t* br = sb + (size_t)r * gpr;
            uint32_t* dwr = dw + (size_t)r * wpr;
            uint16_t* dsr = ds + (size_t)r * gpr;
            uint16_t* dbr = db + (size_t)r * gpr;
            for (uint32_t g = 0u; g < gpr; ++g) {
                float sc8 = bf16_f(sr[g]), bi8 = bf16_f(br[g]);
                const uint8_t* wg = wr + g * gs;
                uint8_t mn = wg[0], mx = wg[0];
                for (uint32_t j = 1u; j < gs; ++j) { if (wg[j] < mn) mn = wg[j]; if (wg[j] > mx) mx = wg[j]; }
                float fmin = bi8 + sc8 * (float)mn;
                float fmax = bi8 + sc8 * (float)mx;
                uint16_t b_bf = f_bf16(fmin);
                float bi4 = bf16_f(b_bf);
                uint16_t s_bf = f_bf16((fmax > bi4) ? ((fmax - bi4) * (1.0f / 15.0f)) : 0.0f);
                float sc4 = bf16_f(s_bf);
                float inv_s = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;
                dsr[g] = s_bf; dbr[g] = b_bf;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    uint32_t pack = 0u;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        float v = bi8 + sc8 * (float)wg[w * 8u + i];
                        int q = (int)lrintf((v - bi4) * inv_s);
                        if (q < 0) q = 0; else if (q > 15) q = 15;
                        pack |= ((uint32_t)q << (i * 4u));
                    }
                    dwr[g * 8u + w] = pack;
                }
            }
        }
        q4_head.w = bw; q4_head.s = bs; q4_head.b = bb;
        q4_head.kind = 4u; q4_head.bits = 4u; q4_head.gs = gs; q4_head.wpr = wpr;
        q4_head.N = N; q4_head.K = K;
        weight_bytes += [bw length] + [bs length] + [bb length];
    }

    template <typename AotCacheT = void>
    bool load(id<MTLDevice> dev, const std::string& ddir, uint32_t target_H, uint32_t target_V, uint32_t target_L, uint32_t max_m_in, AotCacheT* aot_cache = nullptr) {
        std::string cfg_path = ddir + "/config.json";
        FILE* cf = fopen(cfg_path.c_str(), "rb");
        if (!cf) return false;
        fseek(cf, 0, SEEK_END); long csz = ftell(cf); fseek(cf, 0, SEEK_SET);
        std::string ctxt(csz, '\0'); fread(ctxt.data(), 1, csz, cf); fclose(cf);
        JVal rcfg; JParser jp{ ctxt.data(), ctxt.size(), 0 };
        if (!jp.pval(rcfg)) return false;
        if (!init_pipelines(dev, aot_cache)) return false;

        const JVal* tcfg = (rcfg.get("text_config") && rcfg.get("text_config")->kind == JVal::Obj) ? rcfg.get("text_config") : &rcfg;
        hidden_size    = (uint32_t)tcfg->i64("hidden_size", rcfg.i64("hidden_size", target_H));
        if (hidden_size != target_H) return false;
        num_layers     = (uint32_t)tcfg->i64("num_hidden_layers", rcfg.i64("num_hidden_layers", 5));
        inter_size     = (uint32_t)tcfg->i64("intermediate_size", rcfg.i64("intermediate_size", hidden_size * 3));
        q_heads        = (uint32_t)tcfg->i64("num_attention_heads", rcfg.i64("num_attention_heads", 16));
        kv_heads       = (uint32_t)tcfg->i64("num_key_value_heads", rcfg.i64("num_key_value_heads", 2));
        head_dim       = (uint32_t)tcfg->i64("head_dim", rcfg.i64("head_dim", hidden_size / q_heads));
        vocab_size     = target_V;
        sliding_window = (uint32_t)tcfg->i64("sliding_window", rcfg.i64("sliding_window", 2048));
        rms_eps        = (float)tcfg->f64("rms_norm_eps", rcfg.f64("rms_norm_eps", 1e-6));
        rope_theta     = (float)tcfg->f64("rope_theta", rcfg.f64("rope_theta", 10000000.0));
        if (const JVal* rp = tcfg->get("rope_parameters"); rp && rp->kind == JVal::Obj && rp->get("rope_theta")) {
            rope_theta = (float)rp->f64("rope_theta", rope_theta);
        }
        block_size     = (uint32_t)rcfg.i64("block_size", tcfg->i64("block_size", 8));
        bool has_is_causal = (tcfg->get("is_causal") && tcfg->get("is_causal")->kind == JVal::Bool) ||
                             (rcfg.get("is_causal") && rcfg.get("is_causal")->kind == JVal::Bool);
        is_causal = has_is_causal ? tcfg->boolean("is_causal", rcfg.boolean("is_causal", true)) : true;
        layer_causal.assign(num_layers, is_causal ? 1u : 0u);
        if (!has_is_causal) {
            const JVal* lt = tcfg->get("layer_types") ? tcfg->get("layer_types") : rcfg.get("layer_types");
            if (lt && lt->kind == JVal::Arr) {
                for (uint32_t i = 0u; i < num_layers && i < lt->arr.size(); ++i) {
                    layer_causal[i] = (lt->arr[i].str == "sliding_attention") ? 1u : 0u;
                }
            }
        }

        const JVal* dc = rcfg.get("dflash_config");
        if (!dc || dc->kind != JVal::Obj) dc = rcfg.get("dspark_config");
        if (dc && dc->kind == JVal::Obj) {
            block_size       = (uint32_t)dc->i64("block_size", block_size);
            mask_token_id    = (int32_t)dc->i64("mask_token_id", dc->i64("noise_token_id", mask_token_id));
            conv_kernel_size = (uint32_t)dc->i64("conv_kernel_size", 0);
            conv_group_size  = (uint32_t)dc->i64("conv_group_size", 16);
            selector_rank    = (uint32_t)dc->i64("selector_rank", selector_rank);
            selector_top_k   = (uint32_t)dc->i64("selector_top_k", selector_top_k);
            output_mult      = (float)dc->f64("output_multiplier", 1.0);
            if (dc->get("final_logit_softcapping") && dc->get("final_logit_softcapping")->kind == JVal::Num) {
                final_softcap = (float)dc->f64("final_logit_softcapping", 0.0);
            }
            if (const JVal* tids = dc->get("target_layer_ids"); tids && tids->kind == JVal::Arr) {
                target_layer_ids.clear();
                for (const auto& x : tids->arr) target_layer_ids.push_back((uint32_t)llround(x.num));
            }
        } else {
            conv_kernel_size = 0u;
            mask_token_id = (int32_t)rcfg.i64("mask_token_id", rcfg.i64("noise_token_id", tcfg->i64("mask_token_id", mask_token_id)));
            if (const JVal* tids = rcfg.get("target_layer_ids"); tids && tids->kind == JVal::Arr) {
                target_layer_ids.clear();
                for (const auto& x : tids->arr) target_layer_ids.push_back((uint32_t)llround(x.num));
            } else if (const JVal* tids2 = tcfg->get("target_layer_ids"); tids2 && tids2->kind == JVal::Arr) {
                target_layer_ids.clear();
                for (const auto& x : tids2->arr) target_layer_ids.push_back((uint32_t)llround(x.num));
            }
        }
        if (target_layer_ids.empty()) return false;
        /* Handle 1-based target_layer_ids (e.g. Inkling-2-Mini [5, 23, 41, 48] on 48 virtual layers!) */
        uint32_t max_tid = 0u;
        for (uint32_t tid_v : target_layer_ids) max_tid = std::max(max_tid, tid_v);
        bool one_based_taps = (max_tid == target_L && target_L > 0u);
        tap_slot_by_layer.clear();
        for (uint32_t i = 0; i < target_layer_ids.size(); ++i) {
            uint32_t li_idx = one_based_taps ? (target_layer_ids[i] - 1u) : target_layer_ids[i];
            if (li_idx < target_L) tap_slot_by_layer[li_idx] = i;
        }

        /* Index safetensors in ddir */
        std::unordered_map<std::string, TensorInfo> dts;
        DIR* dp = opendir(ddir.c_str());
        if (!dp) return false;
        std::vector<std::string> shards;
        while (struct dirent* e = readdir(dp)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") shards.push_back(ddir + "/" + n);
        }
        closedir(dp);
        std::sort(shards.begin(), shards.end());
        if (shards.empty()) return false;
        for (const auto& sp : shards) {
            FILE* f = fopen(sp.c_str(), "rb"); if (!f) continue;
            uint64_t hl = 0; fread(&hl, 8, 1, f);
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
                dts[kv.first] = std::move(ti);
            }
        }

        uint32_t n_taps = (uint32_t)target_layer_ids.size();
        uint64_t wt = 0;
        const bool quant_trunk_q8 = (getenv("BE_DF2_BF16") == nullptr || atoi(getenv("BE_DF2_BF16")) == 0);
        const bool quant_mlp_q4   = (getenv("BE_DF2_MLP_Q4") != nullptr && atoi(getenv("BE_DF2_MLP_Q4")) != 0);
        const bool quant_fc_q8    = (getenv("BE_DF2_FC_Q8") != nullptr && atoi(getenv("BE_DF2_FC_Q8")) != 0);
        auto q_bf16_mat = [&](MetalMatrix& m, uint32_t bits) {
            if (!quant_trunk_q8 || m.kind != 2u || !m.w || (m.K & 63u) != 0u || m.N == 0u) return;
            const uint32_t gs = 64u, gpr = m.K / gs, wpr = (bits == 4u) ? (m.K / 8u) : (m.K / 4u);
            const uint16_t* src = (const uint16_t*)[m.w contents];
            if (!src) return;
            auto f32_to_bf16 = [](float f) -> uint16_t {
                uint32_t u = 0; memcpy(&u, &f, 4);
                if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16u) | 0x0040u);
                uint32_t rb = 0x7FFFu + ((u >> 16u) & 1u);
                return (uint16_t)((u + rb) >> 16u);
            };
            auto bf16_to_f32 = [](uint16_t b) -> float {
                uint32_t u = (uint32_t)b << 16u; float f = 0.0f; memcpy(&f, &u, 4); return f;
            };
            id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)m.N * wpr * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)m.N * gpr * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)m.N * gpr * 2u options:MTLResourceStorageModeShared];
            uint32_t* dst_w32 = (uint32_t*)[bw contents];
            uint8_t* dst_w8 = (uint8_t*)[bw contents];
            uint16_t* dst_s = (uint16_t*)[bs contents];
            uint16_t* dst_b = (uint16_t*)[bb contents];
            const float inv_qmax = (bits == 4u) ? (1.0f / 15.0f) : (1.0f / 255.0f);
            const int qmax = (bits == 4u) ? 15 : 255;
            for (uint32_t r = 0u; r < m.N; ++r) {
                const uint16_t* sr = src + (size_t)r * m.K;
                uint32_t* dr32 = dst_w32 + (size_t)r * wpr;
                uint8_t* dr8 = dst_w8 + (size_t)r * m.K;
                uint16_t* dsr = dst_s + (size_t)r * gpr;
                uint16_t* dbr = dst_b + (size_t)r * gpr;
                for (uint32_t g = 0u; g < gpr; ++g) {
                    const uint16_t* sg = sr + g * gs;
                    float vals[64];
                    float mn = bf16_to_f32(sg[0]), mx = mn;
                    vals[0] = mn;
                    for (uint32_t j = 1u; j < gs; ++j) {
                        float v = bf16_to_f32(sg[j]); vals[j] = v;
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    uint16_t b_bf = f32_to_bf16(mn);
                    float bi = bf16_to_f32(b_bf);
                    float sc_raw = (mx > bi) ? ((mx - bi) * inv_qmax) : 0.0f;
                    uint16_t s_bf = f32_to_bf16(sc_raw);
                    float sc = bf16_to_f32(s_bf);
                    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    dsr[g] = s_bf; dbr[g] = b_bf;
                    if (bits == 4u) {
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            uint32_t pack = 0u;
                            for (uint32_t i = 0u; i < 8u; ++i) {
                                int q = (int)lrintf((vals[w * 8u + i] - bi) * inv_s);
                                if (q < 0) q = 0; else if (q > qmax) q = qmax;
                                pack |= ((uint32_t)q << (i * 4u));
                            }
                            dr32[g * 8u + w] = pack;
                        }
                    } else {
                        uint8_t* dg = dr8 + g * gs;
                        for (uint32_t j = 0u; j < gs; ++j) {
                            int q = (int)lrintf((vals[j] - bi) * inv_s);
                            if (q < 0) q = 0; else if (q > qmax) q = qmax;
                            dg[j] = (uint8_t)q;
                        }
                    }
                }
            }
            size_t old_b = [m.w length];
            size_t new_b = [bw length] + [bs length] + [bb length];
            m.w = bw; m.s = bs; m.b = bb;
            m.kind = 4u; m.bits = bits; m.gs = gs; m.wpr = wpr;
            if (wt >= old_b) wt = wt - old_b + new_b;
        };
        auto q8_bf16_mat = [&](MetalMatrix& m) { q_bf16_mat(m, 8u); };

        /* Auto-detect tensor prefix (DFlash2 "", Qwen3DSpark "model."/"dspark.", DSparkMiniMax "language_model.model.dspark.") */
        std::string pfx;
        for (const char* cand : { "", "model.", "dspark.", "language_model.model.dspark." }) {
            if (mtl_has_any(dts, std::string(cand) + "fc")) { pfx = cand; break; }
        }
        load_mtl_matrix(dev, dts, pfx + "fc", hidden_size, n_taps * hidden_size, fc, wt, 0u, false);
        if (quant_fc_q8) q8_bf16_mat(fc);
        hidden_norm = load_vec_f32_mtl(dev, dts, pfx + "hidden_norm.weight", wt);
        final_norm  = load_vec_f32_mtl(dev, dts, pfx + "norm.weight", wt);
        if (!final_norm) final_norm = load_vec_f32_mtl(dev, dts, pfx + "final_norm.weight", wt);
        if (!fc.w || !hidden_norm || !final_norm) return false;

        if (mtl_has_any(dts, pfx + "candidate_selector.hidden_projection") &&
            dts.count(pfx + "candidate_selector.predecessor_codebook") &&
            dts.count(pfx + "candidate_selector.successor_codebook")) {
            load_mtl_matrix(dev, dts, pfx + "candidate_selector.hidden_projection", selector_rank, hidden_size, sel_hidden_proj, wt, 0u, false);
            pred_cb = load_mtl_buf_nocache(dev, dts.at(pfx + "candidate_selector.predecessor_codebook"), wt);
            succ_cb = load_mtl_buf_nocache(dev, dts.at(pfx + "candidate_selector.successor_codebook"), wt);
            has_selector = (sel_hidden_proj.w && pred_cb && succ_cb);
        }

        const uint32_t conv_out = (conv_kernel_size > 0u && conv_group_size > 0u)
            ? (2u * conv_kernel_size * (hidden_size / conv_group_size)) : 0u;
        kv_cap = sliding_window + 128u;
        layers.resize(num_layers);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            auto& L = layers[li];
            std::string lp = pfx + "layers." + std::to_string(li);
            if (dts.count(lp + ".decoder_layer.input_layernorm.weight")) lp += ".decoder_layer";
            L.in_norm        = load_vec_f32_mtl(dev, dts, lp + ".input_layernorm.weight", wt);
            L.post_attn_norm = load_vec_f32_mtl(dev, dts, lp + ".post_attention_layernorm.weight", wt);
            L.q_norm         = load_vec_f32_mtl(dev, dts, lp + ".self_attn.q_norm.weight", wt);
            L.k_norm         = load_vec_f32_mtl(dev, dts, lp + ".self_attn.k_norm.weight", wt);
            if (dts.count(lp + ".attention_conv.base_kernel") && mtl_has_any(dts, lp + ".attention_conv.kernel_projection")) {
                L.attn_conv_base = load_mtl_buf_nocache(dev, dts.at(lp + ".attention_conv.base_kernel"), wt);
                load_mtl_matrix(dev, dts, lp + ".attention_conv.kernel_projection", conv_out, hidden_size, L.attn_conv_proj, wt, 0u, false);
            }
            if (dts.count(lp + ".mlp_conv.base_kernel") && mtl_has_any(dts, lp + ".mlp_conv.kernel_projection")) {
                L.mlp_conv_base = load_mtl_buf_nocache(dev, dts.at(lp + ".mlp_conv.base_kernel"), wt);
                load_mtl_matrix(dev, dts, lp + ".mlp_conv.kernel_projection", conv_out, hidden_size, L.mlp_conv_proj, wt, 0u, false);
            }
            load_mtl_matrix(dev, dts, lp + ".self_attn.q_proj", q_heads * head_dim, hidden_size, L.q_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".self_attn.k_proj", kv_heads * head_dim, hidden_size, L.k_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".self_attn.v_proj", kv_heads * head_dim, hidden_size, L.v_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".self_attn.o_proj", hidden_size, q_heads * head_dim, L.o_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".mlp.gate_proj", inter_size, hidden_size, L.gate_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".mlp.up_proj",   inter_size, hidden_size, L.up_proj,   wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".mlp.down_proj", hidden_size, inter_size, L.down_proj, wt, 0u, false);
            q8_bf16_mat(L.q_proj); q8_bf16_mat(L.o_proj);
            uint32_t mlp_bits = quant_mlp_q4 ? 4u : 8u;
            q_bf16_mat(L.gate_proj, mlp_bits); q_bf16_mat(L.up_proj, mlp_bits); q_bf16_mat(L.down_proj, mlp_bits);
            size_t kv_bytes = (size_t)kv_heads * kv_cap * head_dim * 2u;
            L.k_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
            L.v_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        }
        weight_bytes = wt;
        /* PR #49: Tie saved DFlash2 KV windows to exact drafter config + shard files. */
        {
            std::string cid = "DF2|" + ctxt;
            bool ok_ck = !shards.empty();
            for (const auto& sp : shards) {
                struct stat st{};
                if (stat(sp.c_str(), &st) != 0) { ok_ck = false; break; }
                cid += "|" + sp + "|" + std::to_string((long long)st.st_size) + "|" +
                       std::to_string((long long)st.st_mtimespec.tv_sec) + "." +
                       std::to_string((long long)st.st_mtimespec.tv_nsec) + "|" +
                       std::to_string((unsigned long long)st.st_ino);
            }
            checkpoint = ok_ck ? be_ssd_fnv1a_64(cid.data(), cid.size()) : 0ULL;
        }

        /* Precompute RoPE inverse frequencies */
        std::vector<float> inv(head_dim / 2u);
        for (uint32_t i = 0; i < head_dim / 2u; ++i) {
            inv[i] = powf(rope_theta, -(float)(2u * i) / (float)head_dim);
        }
        inv_freq = [dev newBufferWithBytes:inv.data() length:inv.size() * 4u options:MTLResourceStorageModeShared];

        /* Allocate runtime scratch buffers */
        commit_chunk = std::max(max_m_in, 2048u);
        tap_cap_rows = commit_chunk;
        b_taps        = [dev newBufferWithLength:(size_t)tap_cap_rows * n_taps * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_ids         = [dev newBufferWithLength:max_rows * 4u options:MTLResourceStorageModeShared];
        b_h           = [dev newBufferWithLength:(size_t)commit_chunk * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_x           = [dev newBufferWithLength:(size_t)commit_chunk * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_prep        = [dev newBufferWithLength:(size_t)max_rows * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_y           = [dev newBufferWithLength:(size_t)max_rows * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_delta       = [dev newBufferWithLength:(size_t)max_rows * std::max(1u, conv_out) * 4u options:MTLResourceStorageModeShared];
        b_q           = [dev newBufferWithLength:(size_t)max_rows * q_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_k           = [dev newBufferWithLength:(size_t)commit_chunk * kv_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_v           = [dev newBufferWithLength:(size_t)commit_chunk * kv_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_k_conc      = [dev newBufferWithLength:(size_t)num_layers * max_rows * kv_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_v_conc      = [dev newBufferWithLength:(size_t)num_layers * max_rows * kv_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_attn        = [dev newBufferWithLength:(size_t)max_rows * q_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_gate        = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_up          = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_act         = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_sel_h       = [dev newBufferWithLength:(size_t)max_rows * std::max(1u, selector_rank) * 4u options:MTLResourceStorageModeShared];
        b_logits      = [dev newBufferWithLength:(size_t)max_rows * vocab_size * 4u options:MTLResourceStorageModeShared];
        b_top16       = [dev newBufferWithLength:(size_t)max_rows * 16u * 8u options:MTLResourceStorageModeShared];
        b_top16_part  = [dev newBufferWithLength:(size_t)max_rows * 32u * 16u * 8u options:MTLResourceStorageModePrivate];
        b_out_ids     = [dev newBufferWithLength:max_rows * 4u options:MTLResourceStorageModeShared];
        b_lattice_edges = [dev newBufferWithLength:(size_t)max_rows * 16u * 16u * 4u options:MTLResourceStorageModePrivate];
        b_tree_out    = [dev newBufferWithLength:sizeof(Df2TreeOutHost) options:MTLResourceStorageModeShared];
        b_active_rows = [dev newBufferWithLength:(size_t)vocab_size * 4u options:MTLResourceStorageModeShared];

        reset_active_vocab();
        uint32_t neural_max_k = (block_size > 1u) ? std::min<uint32_t>(15u, block_size - 1u) : 7u;
        ctrl.reset(neural_max_k, block_size);
        loaded = true;
        printf("METAL_DFLASH2_LOADED layers=%u block=%u taps=%u sel_rank=%u active_v=%zu wt=%.2fGB dir=%s\n",
               num_layers, block_size, n_taps, has_selector ? selector_rank : 0u,
               h_active_rows.size(), (double)weight_bytes / (1024.0 * 1024.0 * 1024.0), ddir.c_str());
        return true;
    }

    void add_to_rset(id<MTLResidencySet> rset) API_AVAILABLE(macos(15.0)) {
        if (!loaded || !rset) return;
        auto ab = [&](id<MTLBuffer> b) { if (b) [rset addAllocation:b]; };
        auto am = [&](const MetalMatrix& m) { ab(m.w); ab(m.s); ab(m.b); ab(m.b_eff); ab(m.bias); };
        am(fc); am(sel_hidden_proj); am(q4_head);
        ab(hidden_norm); ab(final_norm); ab(inv_freq); ab(pred_cb); ab(succ_cb);
        for (const auto& L : layers) {
            ab(L.in_norm); ab(L.post_attn_norm); ab(L.q_norm); ab(L.k_norm);
            ab(L.attn_conv_base); ab(L.mlp_conv_base); ab(L.k_cache); ab(L.v_cache);
            am(L.attn_conv_proj); am(L.mlp_conv_proj);
            am(L.q_proj); am(L.k_proj); am(L.v_proj); am(L.o_proj);
            am(L.gate_proj); am(L.up_proj); am(L.down_proj);
        }
        id<MTLBuffer> sc[] = { b_taps, b_ids, b_h, b_x, b_prep, b_y, b_delta, b_q, b_k, b_v, b_k_conc, b_v_conc, b_attn,
                               b_gate, b_up, b_act, b_sel_h, b_logits, b_top16, b_top16_part, b_out_ids, b_lattice_edges, b_tree_out, b_active_rows };
        for (id<MTLBuffer> b : sc) ab(b);
    }
};
