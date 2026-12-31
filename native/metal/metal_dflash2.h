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
#include <string>
#include <unordered_map>
#include <vector>

static const char* kMetalDFlash2MSL = R"MSL(
#include <metal_stdlib>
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

/* 4-SG Non-Causal SWA-2048 Circular Ring GQA Attention for DFlash2 (Grid (qh, M) x 128 threads, HD <= 256!) */
struct Df2AttnP { uint M; uint qh; uint kvh; uint hd; uint kv_cap; uint block_ctx_len; uint window; float scale; };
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
    const int bcl = int(p.block_ctx_len);
    const int k_hi = bcl + int(p.M);
    const int k_lo = (p.window > 0u) ? min(bcl, max(0, bcl + int(row) + 1 - int(p.window))) : 0;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];

    float qv[8];
    ulong qbase = (ulong(row) * p.qh + qh) * hd;
    uint chunks = (hd + 31u) >> 5u;
    for (uint c = 0u; c < chunks; ++c) {
        uint d = c * 32u + lane;
        qv[c] = (d < hd) ? (q[qbase + d] * p.scale) : 0.0f;
    }

    float acc[8] = {0,0,0,0,0,0,0,0};
    float m_max = -1e30f, l_sum = 0.0f;
    ulong kh_base = ulong(kh) * p.kv_cap * hd;

    for (int kp = k_lo + int(sg); kp < k_hi; kp += 4) {
        uint slot = uint(kp) % p.kv_cap;
        ulong kbase = kh_base + ulong(slot) * hd;
        float dot = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < hd) dot = fma(qv[c], float(k_cache[kbase + d]), dot);
        }
        float sc = simd_sum(dot);
        float nm = max(m_max, sc);
        float al = (m_max <= -1e29f) ? 0.0f : exp(m_max - nm);
        float be = exp(sc - nm);
        l_sum = l_sum * al + be;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = c * 32u + lane;
            float vv = (d < hd) ? float(v_cache[kbase + d]) : 0.0f;
            acc[c] = fma(be, vv, acc[c] * al);
        }
        m_max = nm;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    for (uint c = 0u; c < chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < hd) sm_o[sg][d] = acc[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] <= -1e29f) ? 0.0f : exp(sm_m[0] - gm);
        float w1 = (sm_m[1] <= -1e29f) ? 0.0f : exp(sm_m[1] - gm);
        float w2 = (sm_m[2] <= -1e29f) ? 0.0f : exp(sm_m[2] - gm);
        float w3 = (sm_m[3] <= -1e29f) ? 0.0f : exp(sm_m[3] - gm);
        float gl = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ulong obase = (ulong(row) * p.qh + qh) * hd;
        for (uint d = lane; d < hd; d += 32u) {
            float v_out = w0 * sm_o[0][d] + w1 * sm_o[1][d] + w2 * sm_o[2][d] + w3 * sm_o[3][d];
            out[obase + d] = v_out * inv_l;
        }
    }
}

/* Row-Indexed Active-Vocab Draft LM-Head (Affine 2..8b / BF16 / JANGH2, M <= 16, 7.6x faster than 248K!) */
struct Df2IdxLmP { uint M; uint num_active; uint K; uint bits; uint gs; uint wpr; float out_mult; float softcap; };

kernel void be_m_df2_idx_lm_affine(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const int *active_rows [[buffer(3)]],
    device const float *x [[buffer(4)]],
    device float *logits [[buffer(5)]],
    constant Df2IdxLmP &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint a_idx = tgid * 8u + sg;
    bool valid = (a_idx < p.num_active);
    uint v_row = valid ? uint(active_rows[a_idx]) : 0u;
    uint gpr = p.K / p.gs;
    uint mask = (1u << p.bits) - 1u;
    device const uint *wr = w + ulong(v_row) * p.wpr;
    device const uint16_t *sr = s + ulong(v_row) * gpr;
    device const uint16_t *br = b + ulong(v_row) * gpr;

    /* Zero-Spill Explicit-Scalar M-Tiled Loop (8.3 KiB TG SRAM <= 16 KiB -> 2x occupancy + 0 stack spills for M=1..16!) */
    threadgroup float s_x[8][260];
    for (uint m0 = 0u; m0 < p.M; m0 += 8u) {
        uint mc = min(8u, p.M - m0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint k0 = 0u; k0 < p.K; k0 += 256u) {
            uint kc = min(256u, p.K - k0);
            for (uint idx = tid; idx < mc * kc; idx += 256u) {
                uint rm = idx / kc, ck = idx - rm * kc;
                s_x[rm][ck] = x[ulong(m0 + rm) * p.K + k0 + ck];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid) {
                #define DF2_ACC4(WV, CK) do { \
                    a0 = fma((WV).x, s_x[0][(CK)+0u], fma((WV).y, s_x[0][(CK)+1u], fma((WV).z, s_x[0][(CK)+2u], fma((WV).w, s_x[0][(CK)+3u], a0)))); \
                    if (mc > 1u) a1 = fma((WV).x, s_x[1][(CK)+0u], fma((WV).y, s_x[1][(CK)+1u], fma((WV).z, s_x[1][(CK)+2u], fma((WV).w, s_x[1][(CK)+3u], a1)))); \
                    if (mc > 2u) a2 = fma((WV).x, s_x[2][(CK)+0u], fma((WV).y, s_x[2][(CK)+1u], fma((WV).z, s_x[2][(CK)+2u], fma((WV).w, s_x[2][(CK)+3u], a2)))); \
                    if (mc > 3u) a3 = fma((WV).x, s_x[3][(CK)+0u], fma((WV).y, s_x[3][(CK)+1u], fma((WV).z, s_x[3][(CK)+2u], fma((WV).w, s_x[3][(CK)+3u], a3)))); \
                    if (mc > 4u) a4 = fma((WV).x, s_x[4][(CK)+0u], fma((WV).y, s_x[4][(CK)+1u], fma((WV).z, s_x[4][(CK)+2u], fma((WV).w, s_x[4][(CK)+3u], a4)))); \
                    if (mc > 5u) a5 = fma((WV).x, s_x[5][(CK)+0u], fma((WV).y, s_x[5][(CK)+1u], fma((WV).z, s_x[5][(CK)+2u], fma((WV).w, s_x[5][(CK)+3u], a5)))); \
                    if (mc > 6u) a6 = fma((WV).x, s_x[6][(CK)+0u], fma((WV).y, s_x[6][(CK)+1u], fma((WV).z, s_x[6][(CK)+2u], fma((WV).w, s_x[6][(CK)+3u], a6)))); \
                    if (mc > 7u) a7 = fma((WV).x, s_x[7][(CK)+0u], fma((WV).y, s_x[7][(CK)+1u], fma((WV).z, s_x[7][(CK)+2u], fma((WV).w, s_x[7][(CK)+3u], a7)))); \
                } while (0)
                if (p.bits == 8u && (kc & 3u) == 0u && p.gs >= 4u) {
                    for (uint ck = lane * 4u; ck < kc; ck += 128u) {
                        uint col = k0 + ck, g = col / p.gs;
                        float4 wv = fma(float4(as_type<uchar4>(wr[col >> 2u])), df2_bf16(sr[g]), df2_bf16(br[g]));
                        DF2_ACC4(wv, ck);
                    }
                } else if (p.bits == 6u && (kc & 15u) == 0u && p.gs >= 16u) {
                    for (uint ck = lane * 16u; ck < kc; ck += 512u) {
                        uint col = k0 + ck, wb = (col >> 4u) * 3u, g = col / p.gs;
                        uint w0 = wr[wb], w1 = wr[wb + 1u], w2 = wr[wb + 2u];
                        float sc = df2_bf16(sr[g]), bi = df2_bf16(br[g]);
                        float4 v0 = fma(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), sc, bi);
                        float4 v1 = fma(float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | ((w1 & 15u) << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), sc, bi);
                        float4 v2 = fma(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | ((w2 & 3u) << 4u)) & 63u), float((w2 >> 2u) & 63u)), sc, bi);
                        float4 v3 = fma(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), sc, bi);
                        DF2_ACC4(v0, ck + 0u); DF2_ACC4(v1, ck + 4u); DF2_ACC4(v2, ck + 8u); DF2_ACC4(v3, ck + 12u);
                    }
                } else if (p.bits == 4u && (kc & 7u) == 0u && p.gs >= 8u) {
                    for (uint ck = lane * 8u; ck < kc; ck += 256u) {
                        uint col = k0 + ck, word = wr[col >> 3u], g = col / p.gs;
                        float sc = df2_bf16(sr[g]), bi = df2_bf16(br[g]);
                        float4 v0 = fma(float4(float(word & 15u), float((word >> 4u) & 15u), float((word >> 8u) & 15u), float((word >> 12u) & 15u)), sc, bi);
                        float4 v1 = fma(float4(float((word >> 16u) & 15u), float((word >> 20u) & 15u), float((word >> 24u) & 15u), float((word >> 28u) & 15u)), sc, bi);
                        DF2_ACC4(v0, ck + 0u); DF2_ACC4(v1, ck + 4u);
                    }
                } else {
                    for (uint ck = lane; ck < kc; ck += 32u) {
                        uint col = k0 + ck, bit = col * p.bits, wi = bit >> 5u, sh = bit & 31u;
                        uint q = wr[wi] >> sh;
                        if (sh + p.bits > 32u && wi + 1u < p.wpr) q |= wr[wi + 1u] << (32u - sh);
                        uint g = col / p.gs;
                        float wv = fma(float(q & mask), df2_bf16(sr[g]), df2_bf16(br[g]));
                        a0 = fma(wv, s_x[0][ck], a0);
                        if (mc > 1u) a1 = fma(wv, s_x[1][ck], a1);
                        if (mc > 2u) a2 = fma(wv, s_x[2][ck], a2);
                        if (mc > 3u) a3 = fma(wv, s_x[3][ck], a3);
                        if (mc > 4u) a4 = fma(wv, s_x[4][ck], a4);
                        if (mc > 5u) a5 = fma(wv, s_x[5][ck], a5);
                        if (mc > 6u) a6 = fma(wv, s_x[6][ck], a6);
                        if (mc > 7u) a7 = fma(wv, s_x[7][ck], a7);
                    }
                }
                #undef DF2_ACC4
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid) {
            #define DF2_STORE(M_IDX, ACC) do { \
                if ((M_IDX) < mc) { \
                    float v = simd_sum(ACC) * p.out_mult; \
                    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap); \
                    if (lane == 0u) logits[ulong(m0 + (M_IDX)) * p.num_active + a_idx] = v; \
                } \
            } while (0)
            DF2_STORE(0u, a0); DF2_STORE(1u, a1); DF2_STORE(2u, a2); DF2_STORE(3u, a3);
            DF2_STORE(4u, a4); DF2_STORE(5u, a5); DF2_STORE(6u, a6); DF2_STORE(7u, a7);
            #undef DF2_STORE
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_df2_idx_lm_bf16(
    device const bfloat *w [[buffer(0)]],
    device const int *active_rows [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *logits [[buffer(3)]],
    constant Df2IdxLmP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_x[16][260];
    uint a_idx = tgid * 8u + sg;
    bool valid = (a_idx < p.num_active);
    uint v_row = valid ? uint(active_rows[a_idx]) : 0u;
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    device const bfloat *wr = w + ulong(v_row) * p.K;

    for (uint k0 = 0u; k0 < p.K; k0 += 256u) {
        uint kc = min(256u, p.K - k0);
        for (uint idx = tid; idx < p.M * kc; idx += 256u) {
            uint rm = idx / kc, ck = idx - rm * kc;
            s_x[rm][ck] = x[ulong(rm) * p.K + k0 + ck];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            for (uint ck = lane * 4u; ck < kc; ck += 128u) {
                float4 wv = float4(*(device const bfloat4 *)(wr + k0 + ck));
                for (uint m = 0u; m < p.M; ++m) {
                    acc[m] = fma(wv.x, s_x[m][ck+0u], fma(wv.y, s_x[m][ck+1u],
                             fma(wv.z, s_x[m][ck+2u], fma(wv.w, s_x[m][ck+3u], acc[m]))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!valid) return;
    for (uint m = 0u; m < p.M; ++m) {
        float v = simd_sum(acc[m]) * p.out_mult;
        if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
        if (lane == 0u) logits[ulong(m) * p.num_active + a_idx] = v;
    }
}

struct Df2TopKCandM { float val; int id; };
struct Df2TopKP { uint depth; uint num_cols; uint has_ids; };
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
)MSL";

/* Rule-0 Adaptive Speculative Controller + Verbatim N-Gram Lookup (zero hard depth caps!) */
class BeMetalAdaptiveSpecCtrl {
public:
    void reset(uint32_t max_depth = 15u, uint32_t trained_block = 8u) {
        max_depth_ = std::max(2u, std::min(15u, max_depth));
        start_depth_ = std::max(2u, std::min(max_depth_, (trained_block > 1u) ? (trained_block - 1u) : 7u));
        for (int i = 0; i < 16; ++i) {
            double p0 = std::pow(0.84, (double)(i + 1));
            pos_acc_[i] = 2.0 * p0;
            pos_obs_[i] = 2.0;
        }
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
        if (spec_cycles_ < 2u) return std::min(start_depth_, cap);

        double est_ar = ar_ms_;
        if (est_ar <= 0.0) {
            for (int w = 16; w >= 2; --w) {
                if (verify_ms_[w] > 0.0) {
                    est_ar = verify_ms_[w] / (1.0 + 0.06 * (double)(w - 1));
                    break;
                }
            }
        }
        if (est_ar <= 0.0) return std::min(last_depth_, cap);

        static constexpr uint32_t kLadder[] = { 2u, 3u, 4u, 5u, 7u, 10u, 12u, 15u };
        uint32_t best_k = 0u;
        double best_rate = (1.0 / est_ar) * 0.85; /* Wave 14 0.85 hysteresis */
        for (uint32_t k : kLadder) {
            uint32_t kc = std::min(k, cap);
            if (kc < 2u) continue;
            double expected = 1.0, reach = 1.0;
            for (uint32_t j = 0; j < kc; ++j) {
                double pj = (pos_obs_[j] > 0.0) ? (pos_acc_[j] / pos_obs_[j]) : 0.65;
                reach *= pj;
                expected += reach;
            }
            double v_ms = (verify_ms_[kc + 1u] > 0.0) ? verify_ms_[kc + 1u] : (est_ar * (1.0 + 0.06 * (double)kc));
            double d_ms = (draft_ms_[kc] > 0.0) ? draft_ms_[kc] : (0.12 * est_ar);
            double rate = expected / std::max(d_ms + v_ms, 1e-4);
            if (rate > best_rate) { best_rate = rate; best_k = kc; }
        }
        return best_k;
    }

    void observe_ar(double ar_ms) {
        if (ar_ms <= 0.0) return;
        ar_ms_ = (ar_ms_ <= 0.0) ? ar_ms : (0.75 * ar_ms_ + 0.25 * ar_ms);
        if (parked_ar_left_ > 0) --parked_ar_left_;
    }

    void observe_spec(uint32_t depth, uint32_t accepted, double draft_ms, double verify_ms, bool used_lookup) {
        ++spec_cycles_;
        last_depth_ = depth;
        if (used_lookup) {
            double frac = (double)accepted / std::max(1u, depth);
            lookup_acc_ema_ = 0.8 * lookup_acc_ema_ + 0.2 * frac;
        } else {
            constexpr double kDecay = 0.90;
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
            if (accepted >= depth && depth < max_depth_) {
                /* saturatesStepUp: lift tail priors smoothly when full block accepted! */
                for (uint32_t j = depth; j < std::min(max_depth_, depth + 4u); ++j) {
                    pos_acc_[j] = std::max(pos_acc_[j], 0.78 * pos_obs_[j]);
                }
            }
            if (depth >= 1u && depth <= 15u && draft_ms > 0.0) {
                draft_ms_[depth] = (draft_ms_[depth] <= 0.0) ? draft_ms : (0.75 * draft_ms_[depth] + 0.25 * draft_ms);
            }
        }
        const uint32_t W = depth + 1u;
        if (W >= 2u && W <= 16u && verify_ms > 0.0) {
            verify_ms_[W] = (verify_ms_[W] <= 0.0) ? verify_ms : (0.75 * verify_ms_[W] + 0.25 * verify_ms);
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
    struct PosBucket { int32_t pos[4] = { -1, -1, -1, -1 }; int8_t cnt = 0; };
    uint32_t max_depth_ = 15u, start_depth_ = 7u, last_depth_ = 7u;
    double   pos_acc_[16]{}, pos_obs_[16]{};
    double   ar_ms_ = 0.0;
    double   draft_ms_[17]{}, verify_ms_[18]{};
    int      parked_ar_left_ = 0, sub_ar_streak_ = 0, reprobe_span_ = 8;
    double   lookup_acc_ema_ = 0.85;
    std::unordered_map<uint64_t, PosBucket> ngram_index_;
    int      indexed_len_ = 0;
    uint64_t spec_cycles_ = 0;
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
    bool     softcap_after_corr = false, has_selector = false;
    std::vector<uint32_t> target_layer_ids;
    std::unordered_map<uint32_t, uint32_t> tap_slot_by_layer;

    /* Pipelines */
    id<MTLComputePipelineState> p_cap_tap = nil, p_conv0 = nil, p_conv1_rms = nil;
    id<MTLComputePipelineState> p_qkr_kv = nil, p_attn = nil;
    id<MTLComputePipelineState> p_idx_aff = nil, p_idx_bf16 = nil, p_top16 = nil, p_markov = nil;

    /* Weights */
    MetalMatrix fc, sel_hidden_proj;
    id<MTLBuffer> hidden_norm = nil, final_norm = nil, inv_freq = nil;
    id<MTLBuffer> pred_cb = nil, succ_cb = nil;
    std::vector<MetalDFlash2Layer> layers;
    uint64_t weight_bytes = 0;

    /* Runtime state & GPU buffers */
    uint32_t kv_len = 0, commit_chunk = 2048, max_rows = 16, tap_cap_rows = 0;
    id<MTLBuffer> b_taps = nil, b_ids = nil, b_h = nil, b_x = nil, b_prep = nil, b_y = nil, b_delta = nil;
    id<MTLBuffer> b_q = nil, b_k = nil, b_v = nil, b_attn = nil, b_gate = nil, b_up = nil, b_act = nil;
    id<MTLBuffer> b_sel_h = nil, b_logits = nil, b_top16 = nil, b_out_ids = nil;

    /* Active draft vocabulary (32K base + prompt/generated high IDs -> 7.6x faster draft lm_head!) */
    uint32_t active_base_vocab = 32768;
    std::vector<int32_t> h_active_rows;
    std::vector<uint8_t> h_active_bitmap;
    id<MTLBuffer> b_active_rows = nil;
    uint32_t active_count = 0;
    bool active_dirty = true;

    BeMetalAdaptiveSpecCtrl ctrl;

    void reset_kv() { kv_len = 0; }

    void reset_active_vocab() {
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
        h_active_rows.reserve(base_lim + 1024u);
        for (uint32_t t = 0u; t < base_lim; ++t) add((int32_t)t);
        if (vocab_size > 248000u) {
            for (uint32_t t = 248000u; t < std::min(vocab_size, 248100u); ++t) add((int32_t)t);
        }
    }

    void note_token(int32_t t) {
        if (t >= 0 && (uint32_t)t < vocab_size && !h_active_bitmap[(size_t)t]) {
            h_active_bitmap[(size_t)t] = 1u;
            h_active_rows.push_back(t);
            active_dirty = true;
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

    bool init_pipelines(id<MTLDevice> dev) {
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDFlash2MSL]
                                               options:[[MTLCompileOptions alloc] init]
                                                 error:&err];
        if (!lib) {
            fprintf(stderr, "kMetalDFlash2MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_cap_tap   = mk("be_m_df2_capture_tap");
        p_conv0     = mk("be_m_df2_conv0");
        p_conv1_rms = mk("be_m_df2_conv1_add_rms");
        p_qkr_kv    = mk("be_m_df2_qknorm_rope_kv_ring");
        p_attn      = mk("be_m_df2_noncausal_attn");
        p_idx_aff   = mk("be_m_df2_idx_lm_affine");
        p_idx_bf16  = mk("be_m_df2_idx_lm_bf16");
        p_top16     = mk("be_m_df2_extract_top16");
        p_markov    = mk("be_m_df2_markov_select");
        return (p_cap_tap && p_conv0 && p_conv1_rms && p_qkr_kv && p_attn && p_idx_aff && p_idx_bf16 && p_top16 && p_markov);
    }

    bool load(id<MTLDevice> dev, const std::string& ddir, uint32_t target_H, uint32_t target_V, uint32_t target_L, uint32_t max_m_in) {
        std::string cfg_path = ddir + "/config.json";
        FILE* cf = fopen(cfg_path.c_str(), "rb");
        if (!cf) return false;
        fseek(cf, 0, SEEK_END); long csz = ftell(cf); fseek(cf, 0, SEEK_SET);
        std::string ctxt(csz, '\0'); fread(ctxt.data(), 1, csz, cf); fclose(cf);
        JVal rcfg; JParser jp{ ctxt.data(), ctxt.size(), 0 };
        if (!jp.pval(rcfg)) return false;
        if (!init_pipelines(dev)) return false;

        hidden_size    = (uint32_t)rcfg.i64("hidden_size", target_H);
        if (hidden_size != target_H) return false;
        num_layers     = (uint32_t)rcfg.i64("num_hidden_layers", 5);
        inter_size     = (uint32_t)rcfg.i64("intermediate_size", hidden_size * 3);
        q_heads        = (uint32_t)rcfg.i64("num_attention_heads", 16);
        kv_heads       = (uint32_t)rcfg.i64("num_key_value_heads", 2);
        head_dim       = (uint32_t)rcfg.i64("head_dim", hidden_size / q_heads);
        vocab_size     = target_V;
        sliding_window = (uint32_t)rcfg.i64("sliding_window", 2048);
        rms_eps        = (float)rcfg.f64("rms_norm_eps", 1e-6);
        rope_theta     = (float)rcfg.f64("rope_theta", 10000000.0);
        block_size     = (uint32_t)rcfg.i64("block_size", 8);

        const JVal* dc = rcfg.get("dflash_config");
        if (dc && dc->kind == JVal::Obj) {
            block_size       = (uint32_t)dc->i64("block_size", block_size);
            mask_token_id    = (int32_t)dc->i64("mask_token_id", mask_token_id);
            conv_kernel_size = (uint32_t)dc->i64("conv_kernel_size", conv_kernel_size);
            conv_group_size  = (uint32_t)dc->i64("conv_group_size", conv_group_size);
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
        }
        if (target_layer_ids.empty()) return false;
        tap_slot_by_layer.clear();
        for (uint32_t i = 0; i < target_layer_ids.size(); ++i) {
            if (target_layer_ids[i] < target_L) tap_slot_by_layer[target_layer_ids[i]] = i;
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
        load_mtl_matrix(dev, dts, "fc", hidden_size, n_taps * hidden_size, fc, wt, 0u, false);
        hidden_norm = load_vec_f32_mtl(dev, dts, "hidden_norm.weight", wt);
        final_norm  = load_vec_f32_mtl(dev, dts, "norm.weight", wt);
        if (!fc.w || !hidden_norm || !final_norm) return false;

        if (mtl_has_any(dts, "candidate_selector.hidden_projection") &&
            dts.count("candidate_selector.predecessor_codebook") &&
            dts.count("candidate_selector.successor_codebook")) {
            load_mtl_matrix(dev, dts, "candidate_selector.hidden_projection", selector_rank, hidden_size, sel_hidden_proj, wt, 0u, false);
            pred_cb = load_mtl_buf_nocache(dev, dts.at("candidate_selector.predecessor_codebook"), wt);
            succ_cb = load_mtl_buf_nocache(dev, dts.at("candidate_selector.successor_codebook"), wt);
            has_selector = (sel_hidden_proj.w && pred_cb && succ_cb);
        }

        const uint32_t conv_out = (conv_kernel_size > 0u && conv_group_size > 0u)
            ? (2u * conv_kernel_size * (hidden_size / conv_group_size)) : 0u;
        kv_cap = sliding_window + 128u;
        layers.resize(num_layers);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            auto& L = layers[li];
            std::string lp = "layers." + std::to_string(li);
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
            size_t kv_bytes = (size_t)kv_heads * kv_cap * head_dim * 2u;
            L.k_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
            L.v_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        }
        weight_bytes = wt;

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
        b_attn        = [dev newBufferWithLength:(size_t)max_rows * q_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_gate        = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_up          = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_act         = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_sel_h       = [dev newBufferWithLength:(size_t)max_rows * std::max(1u, selector_rank) * 4u options:MTLResourceStorageModeShared];
        b_logits      = [dev newBufferWithLength:(size_t)max_rows * vocab_size * 4u options:MTLResourceStorageModeShared];
        b_top16       = [dev newBufferWithLength:(size_t)max_rows * 16u * 8u options:MTLResourceStorageModeShared];
        b_out_ids     = [dev newBufferWithLength:max_rows * 4u options:MTLResourceStorageModeShared];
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
        am(fc); am(sel_hidden_proj);
        ab(hidden_norm); ab(final_norm); ab(inv_freq); ab(pred_cb); ab(succ_cb);
        for (const auto& L : layers) {
            ab(L.in_norm); ab(L.post_attn_norm); ab(L.q_norm); ab(L.k_norm);
            ab(L.attn_conv_base); ab(L.mlp_conv_base); ab(L.k_cache); ab(L.v_cache);
            am(L.attn_conv_proj); am(L.mlp_conv_proj);
            am(L.q_proj); am(L.k_proj); am(L.v_proj); am(L.o_proj);
            am(L.gate_proj); am(L.up_proj); am(L.down_proj);
        }
        id<MTLBuffer> sc[] = { b_taps, b_ids, b_h, b_x, b_prep, b_y, b_delta, b_q, b_k, b_v, b_attn,
                               b_gate, b_up, b_act, b_sel_h, b_logits, b_top16, b_out_ids, b_active_rows };
        for (id<MTLBuffer> b : sc) ab(b);
    }
};
