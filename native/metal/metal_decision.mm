/*
 * metal_decision.mm — Native Apple Silicon Metal Universal Decision, Classifier,
 *                     Guardrail, Cross-Encoder Reranker & Embedding Engine.
 *
 * Supported Bidirectional Encoder Architectures (auto-detected from config.json):
 *   1. DeBERTa-v2 / DeBERTa-v3 (ForSequenceClassification, ForTokenClassification, Embed)
 *      — Fused single-pass SIMD online-softmax disentangled relative attention (c2c+c2p+p2c)
 *        with exact HF log-bucket relative position mapping (0 B score-matrix DRAM traffic!)
 *   2. ModernBERT (Pre-Norm LN, Dual Global/Local RoPE theta, Local SWA, GeGLU MLP)
 *   3. BERT / BGE / MiniLM / RoBERTa / XLM-RoBERTa (Sequence/Token Classify, Rerank, Embed)
 *
 * Accelerators:
 *   - Batched B=1..64 single-CB execution (M = B * S packed tokens)
 *   - Apple M5+ Metal 4.0 NAX (58 TFLOPS FP16 / 119 TOPS INT8) with fused epilogue
 *   - Apple M1-M4 Metal 3.2 simdgroup_half8x8 32x32 GEMM (<= 9.7 KiB TG SRAM, 0 B alloca)
 *
 * Build on macOS:
 *   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -Inative/common \
 *     -framework Metal -framework Foundation native/metal/metal_decision.mm -o /tmp/be_metal_decision
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../common/be_parakeet_common.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

/* ============================================================================
 * 1. Metal 3.2 Universal Encoder & Decision Kernels (M1 -> M5, 0 B alloca)
 * ============================================================================ */
static const char* kMetalDecisionMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float dec_erf(float x) {
    float a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    return (x < 0.0f ? -1.0f : 1.0f) * (1.0f - poly * metal::precise::exp(-a * a));
}
inline float dec_act(float x, uint act) {
    if (act == 1u) return 0.5f * x * (1.0f + dec_erf(x * 0.7071067811865475f)); /* exact GELU */
    if (act == 2u) return 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); /* GELU tanh */
    if (act == 3u) return x / (1.0f + metal::precise::exp(-x)); /* SiLU */
    if (act == 4u) return tanh(x);
    if (act == 5u) return max(x, 0.0f);
    return x;
}

/* ---------- 32x32 Metal 3.2 simdgroup_half8x8 GEMM (9.73 KiB TG SRAM, 0 B alloca) ---------- */
struct DecLinP { uint M; uint N; uint K; uint has_bias; uint act; float res_scale; };
kernel void be_dec_linear_f16_sg(
    device const half *w [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant DecLinP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u, n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half  sA[32][40];
    threadgroup half  sB[32][40];
    threadgroup float sC[32][36];

    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid * 2u; idx < 1024u; idx += 256u) {
            uint r = idx >> 5u, c = idx & 31u;
            uint gm = m0 + r, gn = n0 + r, gk = k0 + c;
            if (gm < p.M && gk + 1u < p.K) {
                float2 xv = *(device const float2 *)(x + ulong(gm) * p.K + gk);
                sA[r][c]      = half(clamp(xv.x, -65504.0f, 65504.0f));
                sA[r][c + 1u] = half(clamp(xv.y, -65504.0f, 65504.0f));
            } else {
                sA[r][c]      = (gm < p.M && gk < p.K) ? half(clamp(x[ulong(gm) * p.K + gk], -65504.0f, 65504.0f)) : half(0);
                sA[r][c + 1u] = (gm < p.M && gk + 1u < p.K) ? half(clamp(x[ulong(gm) * p.K + gk + 1u], -65504.0f, 65504.0f)) : half(0);
            }
            if (gn < p.N && gk + 1u < p.K) {
                half2 wv = *(device const half2 *)(w + ulong(gn) * p.K + gk);
                sB[r][c]      = wv.x;
                sB[r][c + 1u] = wv.y;
            } else {
                sB[r][c]      = (gn < p.N && gk < p.K) ? w[ulong(gn) * p.K + gk] : half(0);
                sB[r][c + 1u] = (gn < p.N && gk + 1u < p.K) ? w[ulong(gn) * p.K + gk + 1u] : half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_r][kk], 40);
            simdgroup_load(a1, &sA[sg_r + 8u][kk], 40);
            simdgroup_load(b0, &sB[sg_c][kk], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg_c + 8u][kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sC[sg_r][sg_c], 36);
    simdgroup_store(c01, &sC[sg_r][sg_c + 8u], 36);
    simdgroup_store(c10, &sC[sg_r + 8u][sg_c], 36);
    simdgroup_store(c11, &sC[sg_r + 8u][sg_c + 8u], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u;
        uint gm = m0 + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float s = sC[r][c] + ((p.has_bias != 0u) ? b[gn] : 0.0f);
            s = dec_act(s, p.act);
            if (p.res_scale > 0.0f) y[ulong(gm) * p.N + gn] += p.res_scale * s;
            else y[ulong(gm) * p.N + gn] = s;
        }
    }
}

/* ---------- Embeddings Lookup (Word + Optional Position + Optional Token Type) ---------- */
struct DecEmbP { uint B; uint S; uint E; uint has_pos; uint has_tt; uint pos_offset; };
kernel void be_dec_embed(
    device const uint *ids [[buffer(0)]],
    device const uint *tt_ids [[buffer(1)]],
    device const half *word_w [[buffer(2)]],
    device const half *pos_w [[buffer(3)]],
    device const half *tt_w [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant DecEmbP &p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, row = gid.y;
    uint tot_rows = p.B * p.S;
    if (d >= p.E || row >= tot_rows) return;
    uint tok = ids[row];
    uint s = row % p.S;
    float v = float(word_w[ulong(tok) * p.E + d]);
    if (p.has_pos != 0u) v += float(pos_w[ulong(s + p.pos_offset) * p.E + d]);
    if (p.has_tt != 0u)  v += float(tt_w[ulong(tt_ids[row]) * p.E + d]);
    out[ulong(row) * p.E + d] = v;
}

/* ---------- LayerNorm (with optional bias + optional pre-add residual) ---------- */
struct DecLnP { uint M; uint D; float eps; uint has_bias; uint add_res; };
kernel void be_dec_layernorm(
    device const float *x [[buffer(0)]],
    device const float *res [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *b [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant DecLnP &p [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm0[8], sm1[8];
    device const float *xm = x + ulong(m) * p.D;
    device const float *rm = res + ulong(m) * p.D;
    device float *ym = y + ulong(m) * p.D;
    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = xm[i] + ((p.add_res != 0u) ? rm[i] : 0.0f);
        s1 += v;
    }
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
        float v = xm[i] + ((p.add_res != 0u) ? rm[i] : 0.0f);
        float d = v - mean;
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
        float v = xm[i] + ((p.add_res != 0u) ? rm[i] : 0.0f);
        float bv = (p.has_bias != 0u) ? b[i] : 0.0f;
        ym[i] = fma((v - mean) * inv, w[i], bv);
    }
}

/* ---------- ModernBERT Split QKV + Standard Half-Split RoPE ---------- */
struct DecRopeQkvP { uint B; uint S; uint H; uint Hd; float theta; };
kernel void be_dec_modernbert_qkv_rope(
    device const float *qkv [[buffer(0)]], /* [B*S, 3*D] */
    device float *q [[buffer(1)]],
    device float *k [[buffer(2)]],
    device float *v [[buffer(3)]],
    constant DecRopeQkvP &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint half_hd = p.Hd >> 1u;
    uint j = gid.x, h = gid.y, row = gid.z;
    if (j >= half_hd || h >= p.H || row >= p.B * p.S) return;
    uint s = row % p.S;
    uint D = p.H * p.Hd;
    ulong in_base = ulong(row) * (3u * D);
    ulong out_base = ulong(row) * D + h * p.Hd;
    float inv_f = pow(p.theta, -float(2u * j) / float(p.Hd));
    float ang = float(s) * inv_f;
    float c = cos(ang), sn = sin(ang);

    /* Q half-split RoPE */
    float q0 = qkv[in_base + h * p.Hd + j];
    float q1 = qkv[in_base + h * p.Hd + j + half_hd];
    q[out_base + j]           = q0 * c - q1 * sn;
    q[out_base + j + half_hd] = q1 * c + q0 * sn;
    /* K half-split RoPE */
    float k0 = qkv[in_base + D + h * p.Hd + j];
    float k1 = qkv[in_base + D + h * p.Hd + j + half_hd];
    k[out_base + j]           = k0 * c - k1 * sn;
    k[out_base + j + half_hd] = k1 * c + k0 * sn;
    /* V copy */
    v[out_base + j]           = qkv[in_base + 2u * D + h * p.Hd + j];
    v[out_base + j + half_hd] = qkv[in_base + 2u * D + h * p.Hd + j + half_hd];
}

/* ---------- ModernBERT GeGLU: Wi -> [gate, val] -> gelu(gate) * val ---------- */
struct DecGegluP { uint M; uint I; uint act; };
kernel void be_dec_geglu(
    device const float *wi [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant DecGegluP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.M * p.I;
    if (idx >= tot) return;
    uint m = idx / p.I, i = idx - m * p.I;
    ulong base = ulong(m) * (2u * p.I);
    out[idx] = dec_act(wi[base + i], p.act) * wi[base + p.I + i];
}

/* ---------- Batched Bidirectional / Local-SWA SDPA (BERT, RoBERTa, ModernBERT, Hd <= 128) ---------- */
struct DecSdpaP { uint B; uint S; uint H; uint Hd; float scale; uint window_half; };
kernel void be_dec_sdpa_batched(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const uint *lens [[buffer(3)]], /* valid length per batch item */
    device float *out [[buffer(4)]],
    constant DecSdpaP &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y, bi = tgid.z;
    if (h >= p.H || tq >= p.S || bi >= p.B) return;
    uint vlen = lens[bi];
    uint D = p.H * p.Hd;
    ulong row_q = ulong(bi) * p.S + tq;
    device float *oh = out + row_q * D + h * p.Hd;
    if (tq >= vlen) {
        if (lane        < p.Hd) oh[lane]       = 0.0f;
        if (lane + 32u  < p.Hd) oh[lane + 32u] = 0.0f;
        if (lane + 64u  < p.Hd) oh[lane + 64u] = 0.0f;
        if (lane + 96u  < p.Hd) oh[lane + 96u] = 0.0f;
        return;
    }
    device const float *qh = q + row_q * D + h * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]       : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u] : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u] : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u] : 0.0f;

    uint k_beg = (p.window_half > 0u && tq > p.window_half) ? (tq - p.window_half) : 0u;
    uint k_end = (p.window_half > 0u) ? min(vlen, tq + p.window_half + 1u) : vlen;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;
    ulong b_off = ulong(bi) * p.S;
    for (uint tk = k_beg; tk < k_end; ++tk) {
        device const float *kh = k + (b_off + tk) * D + h * p.Hd;
        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, kh[lane],       dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, kh[lane + 32u], dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, kh[lane + 64u], dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, kh[lane + 96u], dot);
        float sc = simd_sum(dot) * p.scale;
        float m_new = max(m_max, sc);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(sc - m_new);
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + (b_off + tk) * D + h * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
        m_max = m_new;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (lane        < p.Hd) oh[lane]       = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u] = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u] = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u] = a3 * inv;
}

/* ---------- FUSED Single-Pass Online-Softmax DeBERTa-v2/v3 Disentangled Attention ----------
 * Zero [B, S, H, S] DRAM score matrix, exact HF make_log_bucket_position on the fly, 0 B alloca! */
struct DecDebertaAttP {
    uint B; uint S; uint H; uint Hd;
    uint span; uint buckets; uint c2p; uint p2c;
    float scale; float log_denom;
};
inline int deberta_rel_bucket(int dist, uint buckets, uint span, float log_denom) {
    int r = dist;
    if (buckets > 0u) {
        int mid = int(buckets >> 1u);
        int ad = (dist > -mid && dist < mid) ? (mid - 1) : abs(dist);
        if (ad > mid) {
            float lg = ceil((log(float(ad) / float(mid)) / log_denom) * float(mid - 1)) + float(mid);
            r = int(lg * (dist < 0 ? -1.0f : 1.0f));
        }
    }
    return clamp(r + int(span), 0, int(2u * span) - 1);
}

kernel void be_dec_deberta_fused_attn(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *pk [[buffer(3)]], /* [2*span, D] */
    device const float *pq [[buffer(4)]], /* [2*span, D] */
    device const uint *lens [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant DecDebertaAttP &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y, bi = tgid.z;
    if (h >= p.H || tq >= p.S || bi >= p.B) return;
    uint vlen = lens[bi];
    uint D = p.H * p.Hd;
    ulong row_q = ulong(bi) * p.S + tq;
    device float *oh = out + row_q * D + h * p.Hd;
    if (tq >= vlen) {
        if (lane        < p.Hd) oh[lane]       = 0.0f;
        if (lane + 32u  < p.Hd) oh[lane + 32u] = 0.0f;
        if (lane + 64u  < p.Hd) oh[lane + 64u] = 0.0f;
        if (lane + 96u  < p.Hd) oh[lane + 96u] = 0.0f;
        return;
    }
    device const float *qh = q + row_q * D + h * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]       : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u] : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u] : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;
    ulong b_off = ulong(bi) * p.S;

    for (uint tk = 0u; tk < vlen; ++tk) {
        device const float *kh = k + (b_off + tk) * D + h * p.Hd;
        int rb = deberta_rel_bucket(int(tq) - int(tk), p.buckets, p.span, p.log_denom);
        /* Note: HF DeBERTa p2c indexes rel_pos[tk, tq] = -dist when using pos_query on k[tk], OR
         * equivalently rel_pos[tq, tk] with reversed sign; check c2p uses rel(i-j) and p2c uses rel(j-i)! */
        int rb_p2c = deberta_rel_bucket(int(tk) - int(tq), p.buckets, p.span, p.log_denom);
        device const float *pkh = pk + ulong(rb) * D + h * p.Hd;
        device const float *pqh = pq + ulong(rb_p2c) * D + h * p.Hd;

        float cc = 0.0f, cp = 0.0f, pc = 0.0f;
        if (lane < p.Hd) {
            float kv = kh[lane];
            cc = fma(q0, kv, cc);
            if (p.c2p != 0u) cp = fma(q0, pkh[lane], cp);
            if (p.p2c != 0u) pc = fma(kv, pqh[lane], pc);
        }
        if (lane + 32u < p.Hd) {
            float kv = kh[lane + 32u];
            cc = fma(q1, kv, cc);
            if (p.c2p != 0u) cp = fma(q1, pkh[lane + 32u], cp);
            if (p.p2c != 0u) pc = fma(kv, pqh[lane + 32u], pc);
        }
        if (lane + 64u < p.Hd) {
            float kv = kh[lane + 64u];
            cc = fma(q2, kv, cc);
            if (p.c2p != 0u) cp = fma(q2, pkh[lane + 64u], cp);
            if (p.p2c != 0u) pc = fma(kv, pqh[lane + 64u], pc);
        }
        if (lane + 96u < p.Hd) {
            float kv = kh[lane + 96u];
            cc = fma(q3, kv, cc);
            if (p.c2p != 0u) cp = fma(q3, pkh[lane + 96u], cp);
            if (p.p2c != 0u) pc = fma(kv, pqh[lane + 96u], pc);
        }
        float sc = simd_sum(cc + cp + pc) * p.scale;
        float m_new = max(m_max, sc);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(sc - m_new);
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + (b_off + tk) * D + h * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
        m_max = m_new;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (lane        < p.Hd) oh[lane]       = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u] = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u] = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u] = a3 * inv;
}

/* ---------- Batched CLS / Mean Pooling + Optional L2 Norm ---------- */
struct DecPoolP { uint B; uint S; uint D; uint mode; /* 0=cls, 1=mean */ uint l2_norm; };
kernel void be_dec_pool(
    device const float *x [[buffer(0)]],
    device const uint *lens [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant DecPoolP &p [[buffer(3)]],
    uint bi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (bi >= p.B) return;
    uint vlen = max(lens[bi], 1u);
    device float *dst = out + ulong(bi) * p.D;
    threadgroup float sm[8];
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float v = 0.0f;
        if (p.mode == 0u) {
            v = x[ulong(bi) * p.S * p.D + d];
        } else {
            for (uint s = 0u; s < vlen; ++s) v += x[(ulong(bi) * p.S + s) * p.D + d];
            v /= float(vlen);
        }
        dst[d] = v;
        sq = fma(v, v, sq);
    }
    if (p.l2_norm != 0u) {
        sq = simd_sum(sq);
        if (lane == 0u) sm[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = rsqrt(max(tot, 1e-12f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        for (uint d = tid; d < p.D; d += 256u) dst[d] *= inv;
    }
}
)MSL";

/* ============================================================================
 * 2. Metal 4.0 M5 NAX Kernels (58 TFLOPS FP16 + 119 TOPS INT8, Fused Epilogue)
 * ============================================================================ */
static const char* kMetalDecisionNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float nax_erf(float x) {
    float a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    return (x < 0.0f ? -1.0f : 1.0f) * (1.0f - poly * metal::precise::exp(-a * a));
}
inline float nax_act(float x, uint act) {
    if (act == 1u) return 0.5f * x * (1.0f + nax_erf(x * 0.7071067811865475f));
    if (act == 2u) return 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    if (act == 3u) return x / (1.0f + metal::precise::exp(-x));
    if (act == 4u) return tanh(x);
    if (act == 5u) return max(x, 0.0f);
    return x;
}

kernel void be_dec_nax_f32_to_f16(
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

struct DecNaxQXP { uint M; uint K; };
kernel void be_dec_nax_quant_x_i8(
    device const float *x [[buffer(0)]],
    device int8_t *dst [[buffer(1)]],
    device float *scales [[buffer(2)]],
    constant DecNaxQXP &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float sm[8];
    device const float *xr = x + ulong(m) * p.K;
    float am = 0.0f;
    uint k4 = p.K >> 2u;
    device const float4 *xr4 = (device const float4 *)xr;
    for (uint i = tid; i < k4; i += 256u) {
        float4 v = fabs(xr4[i]);
        am = max(am, max(max(v.x, v.y), max(v.z, v.w)));
    }
    for (uint c = (k4 << 2u) + tid; c < p.K; c += 256u) am = max(am, fabs(xr[c]));
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float g = simd_max((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = sm[0];
    float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0u) scales[m] = sc;
    device int8_t *dr = dst + ulong(m) * p.K;
    device char4 *dr4 = (device char4 *)dr;
    for (uint i = tid; i < k4; i += 256u) {
        float4 v = xr4[i] * inv;
        dr4[i] = char4(
            int8_t(clamp(int(rint(v.x)), -127, 127)),
            int8_t(clamp(int(rint(v.y)), -127, 127)),
            int8_t(clamp(int(rint(v.z)), -127, 127)),
            int8_t(clamp(int(rint(v.w)), -127, 127)));
    }
    for (uint c = (k4 << 2u) + tid; c < p.K; c += 256u) dr[c] = int8_t(clamp(int(rint(xr[c] * inv)), -127, 127));
}

struct DecNaxLinP { uint M; uint N; uint K; uint has_bias; uint act; float res_scale; };
kernel void be_dec_nax_f16_64x128(
    device half *A [[buffer(0)]],
    device half *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant DecNaxLinP &p [[buffer(4)]],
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
                float v = nax_act(ct[i] + ((p.has_bias != 0u) ? bias[gn] : 0.0f), p.act);
                if (p.res_scale > 0.0f) C[ulong(gm) * p.N + gn] += p.res_scale * v;
                else C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

kernel void be_dec_nax_i8_64x128(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *B [[buffer(2)]],
    device const float *w_sc [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *C [[buffer(5)]],
    constant DecNaxLinP &p [[buffer(6)]],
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
                uint gm = y_row + lr, gn = y_col + lc;
                float v = nax_act(float(ct[i]) * (x_sc[gm] * w_sc[gn]) + ((p.has_bias != 0u) ? bias[gn] : 0.0f), p.act);
                if (p.res_scale > 0.0f) C[ulong(gm) * p.N + gn] += p.res_scale * v;
                else C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}
)MSL";

/* ============================================================================
 * 3. Context, Config Helpers & Multi-Shard Safetensors Loader
 * ============================================================================ */
struct DecLin {
    id<MTLBuffer> w_f16 = nil, w_i8 = nil, w_sc = nil, bias = nil;
    uint32_t N = 0, K = 0;
};

struct MtlDecCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil, lib4 = nil;
    bool has_nax = false, use_i8 = false;
    id<MTLComputePipelineState> p_lin, p_emb, p_ln, p_mrope, p_geglu, p_sdpa, p_debatt, p_pool;
    id<MTLComputePipelineState> p_nax_f2h = nil, p_nax_qx = nil, p_nax_f16 = nil, p_nax_i8 = nil;
    id<MTLBuffer> dummy = nil, b_xh = nil, b_xi8 = nil, b_xsc = nil;
    size_t x_cap = 0, row_cap = 0;

    bool init(bool qi8) {
        use_i8 = qi8;
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = [dev newCommandQueue];
        NSError* err = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDecisionMSL]
                                options:[[MTLCompileOptions alloc] init] error:&err];
        if (!lib) { fprintf(stderr, "Decision MSL error: %s\n", [[err localizedDescription] UTF8String]); return false; }
        auto mk = [&](const char* n) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:n]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_lin    = mk("be_dec_linear_f16_sg");
        p_emb    = mk("be_dec_embed");
        p_ln     = mk("be_dec_layernorm");
        p_mrope  = mk("be_dec_modernbert_qkv_rope");
        p_geglu  = mk("be_dec_geglu");
        p_sdpa   = mk("be_dec_sdpa_batched");
        p_debatt = mk("be_dec_deberta_fused_attn");
        p_pool   = mk("be_dec_pool");
        dummy    = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];

        const char* no_nax = getenv("BE_EMULATE_NO_NAX");
        if (!no_nax || atoi(no_nax) == 0) {
            NSString* arch = nil;
            if ([dev respondsToSelector:@selector(architecture)]) {
                id aobj = [dev performSelector:@selector(architecture)];
                if ([aobj respondsToSelector:@selector(name)]) arch = [aobj performSelector:@selector(name)];
            }
            if (arch && [arch hasPrefix:@"applegpu_g"]) {
                int gen = atoi([arch UTF8String] + 10);
                bool ends_p = [arch hasSuffix:@"p"];
                has_nax = (gen >= (ends_p ? 18 : 17));
            }
            if (has_nax) {
                MTLCompileOptions* o4 = [[MTLCompileOptions alloc] init];
                o4.languageVersion = (MTLLanguageVersion)0x40000;
                NSError* e4 = nil;
                lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDecisionNaxMSL] options:o4 error:&e4];
                if (lib4) {
                    auto mk4 = [&](const char* n) {
                        id<MTLFunction> fn = [lib4 newFunctionWithName:[NSString stringWithUTF8String:n]];
                        return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
                    };
                    p_nax_f2h = mk4("be_dec_nax_f32_to_f16");
                    p_nax_qx  = mk4("be_dec_nax_quant_x_i8");
                    p_nax_f16 = mk4("be_dec_nax_f16_64x128");
                    p_nax_i8  = mk4("be_dec_nax_i8_64x128");
                    if (!p_nax_f16 || !p_nax_i8) has_nax = false;
                } else {
                    fprintf(stderr, "[DEC-NAX] Metal 4.0 compile failed: %s\n", e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                    has_nax = false;
                }
            }
        }
        return (p_lin != nil && p_debatt != nil && p_sdpa != nil);
    }

    void ensure_x(size_t elems, size_t rows) {
        if (elems > x_cap) {
            x_cap = elems;
            b_xh  = [dev newBufferWithLength:x_cap * 2 options:MTLResourceStorageModeShared];
            b_xi8 = [dev newBufferWithLength:x_cap options:MTLResourceStorageModeShared];
        }
        if (rows > row_cap) {
            row_cap = rows;
            b_xsc = [dev newBufferWithLength:row_cap * 4 options:MTLResourceStorageModeShared];
        }
    }

    DecLin make_lin(const std::vector<float>& w, const std::vector<float>* bias, uint32_t N, uint32_t K, uint64_t& wt_bytes) {
        DecLin L; L.N = N; L.K = K;
        L.w_f16 = [dev newBufferWithLength:(size_t)N * K * 2 options:MTLResourceStorageModeShared];
        __fp16* dh = (__fp16*)[L.w_f16 contents];
        for (size_t i = 0; i < (size_t)N * K; ++i) {
            float v = w[i]; if (v > 65504.0f) v = 65504.0f; else if (v < -65504.0f) v = -65504.0f;
            dh[i] = (__fp16)v;
        }
        wt_bytes += (size_t)N * K * 2;
        if (use_i8 && has_nax && K >= 64u && (K & 15u) == 0u) {
            L.w_i8 = [dev newBufferWithLength:(size_t)N * K options:MTLResourceStorageModeShared];
            L.w_sc = [dev newBufferWithLength:(size_t)N * 4 options:MTLResourceStorageModeShared];
            int8_t* qi = (int8_t*)[L.w_i8 contents];
            float* sc = (float*)[L.w_sc contents];
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = w.data() + (size_t)r * K;
                float am = 0.0f;
                for (uint32_t c = 0; c < K; ++c) am = std::max(am, fabsf(row[c]));
                float s = (am > 0.0f) ? (am / 127.0f) : 1.0f, inv = 1.0f / s;
                sc[r] = s;
                for (uint32_t c = 0; c < K; ++c) qi[(size_t)r * K + c] = (int8_t)std::max(-127, std::min(127, (int)lroundf(row[c] * inv)));
            }
            wt_bytes += (size_t)N * K + (size_t)N * 4;
        }
        if (bias && !bias->empty()) {
            L.bias = [dev newBufferWithBytes:bias->data() length:bias->size() * 4 options:MTLResourceStorageModeShared];
            wt_bytes += bias->size() * 4;
        }
        return L;
    }

    void enc_lin(id<MTLComputeCommandEncoder> enc, const DecLin& L, id<MTLBuffer> xb, id<MTLBuffer> yb,
                 uint32_t M, uint32_t act = 0u, float rsc = 0.0f)
    {
        struct { uint32_t M, N, K, hb, act; float rsc; } lp = { M, L.N, L.K, L.bias ? 1u : 0u, act, rsc };
        if (has_nax && M >= 32u && L.N >= 32u && L.K >= 64u && (L.K & 15u) == 0u) {
            ensure_x((size_t)M * L.K, M);
            if (use_i8 && L.w_i8 && L.w_sc) {
                struct { uint32_t M, K; } qp = { M, L.K };
                [enc setComputePipelineState:p_nax_qx];
                [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:b_xi8 offset:0 atIndex:1];
                [enc setBuffer:b_xsc offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_nax_i8];
                [enc setBuffer:b_xi8 offset:0 atIndex:0]; [enc setBuffer:b_xsc offset:0 atIndex:1];
                [enc setBuffer:L.w_i8 offset:0 atIndex:2]; [enc setBuffer:L.w_sc offset:0 atIndex:3];
                [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:4];
                [enc setBuffer:yb offset:0 atIndex:5]; [enc setBytes:&lp length:sizeof(lp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((L.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            uint32_t nx = M * L.K;
            [enc setComputePipelineState:p_nax_f2h];
            [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:b_xh offset:0 atIndex:1]; [enc setBytes:&nx length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nx + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_nax_f16];
            [enc setBuffer:b_xh offset:0 atIndex:0]; [enc setBuffer:L.w_f16 offset:0 atIndex:1];
            [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:2];
            [enc setBuffer:yb offset:0 atIndex:3]; [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((L.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:p_lin];
        [enc setBuffer:L.w_f16 offset:0 atIndex:0]; [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:1];
        [enc setBuffer:xb offset:0 atIndex:2]; [enc setBuffer:yb offset:0 atIndex:3]; [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((L.N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_ln(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, id<MTLBuffer> resb, id<MTLBuffer> wb, id<MTLBuffer> bb,
                id<MTLBuffer> yb, uint32_t M, uint32_t D, float eps)
    {
        struct { uint32_t M, D; float eps; uint32_t hb, ar; } p = { M, D, eps, bb ? 1u : 0u, resb ? 1u : 0u };
        [enc setComputePipelineState:p_ln];
        [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:(resb ? resb : dummy) offset:0 atIndex:1];
        [enc setBuffer:wb offset:0 atIndex:2]; [enc setBuffer:(bb ? bb : dummy) offset:0 atIndex:3];
        [enc setBuffer:yb offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
};

static std::string read_str_file(const std::string& p) {
    std::ifstream ifs(p);
    if (!ifs.is_open()) return "";
    std::stringstream ss; ss << ifs.rdbuf(); return ss.str();
}
static int64_t j_int(const std::string& s, const std::string& k, int64_t def) {
    std::string pat = "\"" + k + "\"";
    size_t p = s.find(pat); if (p == std::string::npos) return def;
    p = s.find(':', p + pat.size()); if (p == std::string::npos) return def;
    ++p; while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    if (p >= s.size() || (s[p] != '-' && (s[p] < '0' || s[p] > '9'))) return def;
    return strtoll(s.c_str() + p, nullptr, 10);
}
static double j_flt(const std::string& s, const std::string& k, double def) {
    std::string pat = "\"" + k + "\"";
    size_t p = s.find(pat); if (p == std::string::npos) return def;
    p = s.find(':', p + pat.size()); if (p == std::string::npos) return def;
    ++p; while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    return (p < s.size()) ? strtod(s.c_str() + p, nullptr) : def;
}
static std::string j_str(const std::string& s, const std::string& k, const std::string& def = "") {
    std::string pat = "\"" + k + "\"";
    size_t p = s.find(pat); if (p == std::string::npos) return def;
    p = s.find(':', p + pat.size()); if (p == std::string::npos) return def;
    size_t q1 = s.find('"', p + 1); if (q1 == std::string::npos) return def;
    size_t q2 = s.find('"', q1 + 1); if (q2 == std::string::npos) return def;
    return s.substr(q1 + 1, q2 - q1 - 1);
}

static uint32_t parse_act_id(const std::string& a) {
    if (a == "gelu" || a == "geglu") return 1u;
    if (a == "gelu_new" || a == "gelu_fast" || a == "gelu_pytorch_tanh") return 2u;
    if (a == "silu" || a == "swish") return 3u;
    if (a == "tanh") return 4u;
    if (a == "relu") return 5u;
    return 1u;
}

static std::vector<std::vector<uint32_t>> parse_batch_ids(const std::string& spec, uint32_t default_batch, uint32_t default_len, uint32_t cls_id, uint32_t sep_id) {
    std::vector<std::vector<uint32_t>> batch;
    if (!spec.empty()) {
        /* Format: "101,2023,2003,102;101,7592,102" */
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t sc = spec.find(';', pos);
            std::string seq = (sc == std::string::npos) ? spec.substr(pos) : spec.substr(pos, sc - pos);
            std::vector<uint32_t> row;
            size_t p = 0;
            while (p < seq.size()) {
                size_t cm = seq.find(',', p);
                std::string tok = (cm == std::string::npos) ? seq.substr(p) : seq.substr(p, cm - p);
                if (!tok.empty()) row.push_back((uint32_t)strtoul(tok.c_str(), nullptr, 10));
                if (cm == std::string::npos) break;
                p = cm + 1;
            }
            if (!row.empty()) batch.push_back(std::move(row));
            if (sc == std::string::npos) break;
            pos = sc + 1;
        }
    } else {
        for (uint32_t b = 0; b < default_batch; ++b) {
            std::vector<uint32_t> row(default_len);
            row[0] = cls_id;
            for (uint32_t s = 1; s + 1u < default_len; ++s) row[s] = 1000u + ((b * 97u + s * 17u) % 4000u);
            if (default_len > 1u) row[default_len - 1u] = sep_id;
            batch.push_back(std::move(row));
        }
    }
    return batch;
}

/* ============================================================================
 * 4. Universal Encoder Runner (DeBERTa-v2/v3, ModernBERT, BERT/RoBERTa/XLM-R)
 * ============================================================================ */
struct EncLayer {
    /* BERT/RoBERTa/DeBERTa */
    DecLin q, k, v, pk, pq, o, fc1, fc2;
    id<MTLBuffer> ln1w = nil, ln1b = nil, ln2w = nil, ln2b = nil;
    /* ModernBERT */
    DecLin wqkv, wo, wi, mwo;
    id<MTLBuffer> attn_nw = nil, mlp_nw = nil;
    bool has_pk = false, has_pq = false;
};

static int run_decision_model(MtlDecCtx& ctx, const std::string& model_dir, const std::string& mode,
                              const std::string& ids_spec, uint32_t batch_n, uint32_t seq_len, uint32_t iters)
{
    auto t0 = std::chrono::steady_clock::now();
    std::string cfg = read_str_file(model_dir + "/config.json");
    std::string mt = j_str(cfg, "model_type", "bert");
    uint32_t D   = (uint32_t)j_int(cfg, "hidden_size", 768);
    uint32_t I   = (uint32_t)j_int(cfg, "intermediate_size", D * 4u);
    uint32_t L   = (uint32_t)j_int(cfg, "num_hidden_layers", 12);
    uint32_t H   = (uint32_t)j_int(cfg, "num_attention_heads", 12);
    uint32_t V   = (uint32_t)j_int(cfg, "vocab_size", 30522);
    uint32_t Hd  = D / H;
    float eps    = (float)j_flt(cfg, "layer_norm_eps", j_flt(cfg, "norm_eps", 1e-12));
    if (mt == "deberta-v2") eps = (float)j_flt(cfg, "layer_norm_eps", 1e-7);
    if (mt == "modernbert") eps = (float)j_flt(cfg, "norm_eps", 1e-5);
    uint32_t act = parse_act_id(j_str(cfg, mt == "modernbert" ? "hidden_activation" : "hidden_act", "gelu"));

    BeAudioSafetensors st;
    if (!st.open(model_dir + "/model.safetensors")) { fprintf(stderr, "Decision: cannot open model.safetensors\n"); return 1; }
    uint64_t wt_bytes = 0;

    auto has_t = [&](const std::string& n) { return st.map.count(n) > 0; };
    auto up_f32 = [&](const std::string& n, bool req = true) -> id<MTLBuffer> {
        std::vector<float> v;
        if (!st.read_f32(n, v)) {
            if (req) { fprintf(stderr, "Decision missing: %s\n", n.c_str()); exit(1); }
            return nil;
        }
        wt_bytes += v.size() * 4;
        return [ctx.dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
    };
    auto up_f16 = [&](const std::string& n, bool req = true) -> id<MTLBuffer> {
        std::vector<float> v;
        if (!st.read_f32(n, v)) {
            if (req) { fprintf(stderr, "Decision missing: %s\n", n.c_str()); exit(1); }
            return nil;
        }
        id<MTLBuffer> b = [ctx.dev newBufferWithLength:v.size() * 2 options:MTLResourceStorageModeShared];
        __fp16* d = (__fp16*)[b contents];
        for (size_t i = 0; i < v.size(); ++i) d[i] = (__fp16)std::max(-65504.0f, std::min(65504.0f, v[i]));
        wt_bytes += v.size() * 2;
        return b;
    };
    auto up_lin = [&](const std::string& pre, uint32_t N, uint32_t K, bool req = true) -> DecLin {
        std::vector<float> w, b;
        if (!st.read_f32(pre + ".weight", w)) {
            if (req) { fprintf(stderr, "Decision missing: %s.weight\n", pre.c_str()); exit(1); }
            return DecLin{};
        }
        bool hb = st.read_f32(pre + ".bias", b);
        if (N == 0 || K == 0) {
            const auto& sh = st.map.at(pre + ".weight").shape;
            if (sh.size() == 2) { N = (uint32_t)sh[0]; K = (uint32_t)sh[1]; }
        }
        return ctx.make_lin(w, hb ? &b : nullptr, N, K, wt_bytes);
    };
    auto joinp = [](const std::string& p, const std::string& s) { return p.empty() ? s : (p + "." + s); };

    /* Detect backbone prefix */
    std::string pfx;
    for (const char* cand : { "", "deberta", "bert", "roberta", "model", "encoder" }) {
        std::string c(cand);
        if (has_t(joinp(c, "embeddings.word_embeddings.weight")) || has_t(joinp(c, "embeddings.tok_embeddings.weight"))) {
            pfx = c; break;
        }
    }

    const bool is_deberta = (mt == "deberta-v2");
    const bool is_modern  = (mt == "modernbert");
    const bool is_roberta = (mt == "roberta" || mt == "xlm-roberta");

    id<MTLBuffer> w_emb = up_f16(joinp(pfx, is_modern ? "embeddings.tok_embeddings.weight" : "embeddings.word_embeddings.weight"));
    id<MTLBuffer> pos_emb = is_modern ? nil : up_f16(joinp(pfx, "embeddings.position_embeddings.weight"), false);
    id<MTLBuffer> tt_emb  = is_modern ? nil : up_f16(joinp(pfx, "embeddings.token_type_embeddings.weight"), false);
    id<MTLBuffer> emb_lnw = up_f32(joinp(pfx, is_modern ? "embeddings.norm.weight" : "embeddings.LayerNorm.weight"));
    id<MTLBuffer> emb_lnb = up_f32(joinp(pfx, is_modern ? "embeddings.norm.bias"   : "embeddings.LayerNorm.bias"), false);
    id<MTLBuffer> final_nw = is_modern ? up_f32(joinp(pfx, "final_norm.weight")) : nil;
    id<MTLBuffer> final_nb = is_modern ? up_f32(joinp(pfx, "final_norm.bias"), false) : nil;

    /* DeBERTa relative embeddings */
    uint32_t deb_buckets = 0, deb_span = 0, deb_c2p = 0, deb_p2c = 0;
    float deb_log_denom = 1.0f;
    id<MTLBuffer> deb_rel_emb = nil, deb_rel_lnw = nil, deb_rel_lnb = nil;
    if (is_deberta) {
        int64_t bkt = j_int(cfg, "position_buckets", -1);
        int64_t max_rel = j_int(cfg, "max_relative_positions", -1);
        int64_t max_pos = j_int(cfg, "max_position_embeddings", 512);
        if (max_rel <= 0) max_rel = max_pos;
        deb_buckets = (bkt > 0) ? (uint32_t)bkt : 0u;
        deb_span = (deb_buckets > 0u) ? deb_buckets : (uint32_t)max_rel;
        uint32_t mid = std::max(1u, deb_buckets >> 1u);
        if (deb_buckets > 0u && max_rel > 1) deb_log_denom = logf((float)(max_rel - 1) / (float)mid);
        deb_c2p = (cfg.find("\"c2p\"") != std::string::npos) ? 1u : 0u;
        deb_p2c = (cfg.find("\"p2c\"") != std::string::npos) ? 1u : 0u;
        if (!deb_c2p && !deb_p2c) { deb_c2p = 1u; deb_p2c = 1u; }
        std::vector<float> rw;
        if (st.read_f32(joinp(pfx, "encoder.rel_embeddings.weight"), rw)) {
            deb_span = (uint32_t)(rw.size() / (2u * D));
            deb_rel_emb = [ctx.dev newBufferWithBytes:rw.data() length:rw.size() * 4 options:MTLResourceStorageModeShared];
            wt_bytes += rw.size() * 4;
        }
        deb_rel_lnw = up_f32(joinp(pfx, "encoder.LayerNorm.weight"), false);
        deb_rel_lnb = up_f32(joinp(pfx, "encoder.LayerNorm.bias"), false);
    }

    uint32_t mb_global_every = (uint32_t)j_int(cfg, "global_attn_every_n_layers", 3);
    uint32_t mb_local_win    = (uint32_t)j_int(cfg, "local_attention", 128);
    float mb_global_theta    = (float)j_flt(cfg, "global_rope_theta", 160000.0);
    float mb_local_theta     = (float)j_flt(cfg, "local_rope_theta", 10000.0);

    std::vector<EncLayer> layers(L);
    for (uint32_t i = 0; i < L; ++i) {
        auto& ly = layers[i];
        if (is_modern) {
            std::string lp = joinp(pfx, "layers." + std::to_string(i));
            ly.attn_nw = up_f32(lp + ".attn_norm.weight", false);
            ly.wqkv    = up_lin(lp + ".attn.Wqkv", 3u * D, D);
            ly.wo      = up_lin(lp + ".attn.Wo", D, D);
            ly.mlp_nw  = up_f32(lp + ".mlp_norm.weight");
            ly.wi      = up_lin(lp + ".mlp.Wi", 2u * I, D);
            ly.mwo     = up_lin(lp + ".mlp.Wo", D, I);
        } else if (is_deberta) {
            std::string lp = joinp(pfx, "encoder.layer." + std::to_string(i));
            ly.q    = up_lin(lp + ".attention.self.query_proj", D, D);
            ly.k    = up_lin(lp + ".attention.self.key_proj", D, D);
            ly.v    = up_lin(lp + ".attention.self.value_proj", D, D);
            if (has_t(lp + ".attention.self.pos_key_proj.weight"))   { ly.pk = up_lin(lp + ".attention.self.pos_key_proj", D, D);   ly.has_pk = true; }
            if (has_t(lp + ".attention.self.pos_query_proj.weight")) { ly.pq = up_lin(lp + ".attention.self.pos_query_proj", D, D); ly.has_pq = true; }
            ly.o    = up_lin(lp + ".attention.output.dense", D, D);
            ly.ln1w = up_f32(lp + ".attention.output.LayerNorm.weight");
            ly.ln1b = up_f32(lp + ".attention.output.LayerNorm.bias");
            ly.fc1  = up_lin(lp + ".intermediate.dense", I, D);
            ly.fc2  = up_lin(lp + ".output.dense", D, I);
            ly.ln2w = up_f32(lp + ".output.LayerNorm.weight");
            ly.ln2b = up_f32(lp + ".output.LayerNorm.bias");
        } else {
            std::string lp = joinp(pfx, "encoder.layer." + std::to_string(i));
            ly.q    = up_lin(lp + ".attention.self.query", D, D);
            ly.k    = up_lin(lp + ".attention.self.key", D, D);
            ly.v    = up_lin(lp + ".attention.self.value", D, D);
            ly.o    = up_lin(lp + ".attention.output.dense", D, D);
            ly.ln1w = up_f32(lp + ".attention.output.LayerNorm.weight");
            ly.ln1b = up_f32(lp + ".attention.output.LayerNorm.bias");
            ly.fc1  = up_lin(lp + ".intermediate.dense", I, D);
            ly.fc2  = up_lin(lp + ".output.dense", D, I);
            ly.ln2w = up_f32(lp + ".output.LayerNorm.weight");
            ly.ln2b = up_f32(lp + ".output.LayerNorm.bias");
        }
    }

    /* Optional Classification / Reranker Head (DeBERTa pooler+classifier, RoBERTa dense+out_proj, BERT pooler+classifier, ModernBERT head+classifier) */
    DecLin h_dense, h_out;
    id<MTLBuffer> h_nw = nil, h_nb = nil;
    uint32_t h_act = 1u; /* 1=gelu, 4=tanh */
    bool has_head = false;
    if (has_t("pooler.dense.weight") && has_t("classifier.weight")) {
        h_dense = up_lin("pooler.dense", D, D);
        h_out   = up_lin("classifier", 0, D);
        h_act   = is_deberta ? 1u : 4u;
        has_head = true;
    } else if (has_t("classifier.dense.weight") && has_t("classifier.out_proj.weight")) {
        h_dense = up_lin("classifier.dense", D, D);
        h_out   = up_lin("classifier.out_proj", 0, D);
        h_act   = 4u; /* RoBERTa ClassificationHead uses tanh */
        has_head = true;
    } else if (has_t("head.dense.weight") && has_t("classifier.weight")) {
        h_dense = up_lin("head.dense", D, D);
        h_nw    = up_f32("head.norm.weight", false);
        h_nb    = up_f32("head.norm.bias", false);
        h_out   = up_lin("classifier", 0, D);
        h_act   = 1u;
        has_head = true;
    } else if (has_t("classifier.weight")) {
        h_out = up_lin("classifier", 0, D);
        has_head = true;
    }
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    uint32_t cls_id = (uint32_t)j_int(cfg, "cls_token_id", is_roberta ? 0 : (is_modern ? 50281 : (is_deberta ? 1 : 101)));
    uint32_t sep_id = (uint32_t)j_int(cfg, "sep_token_id", is_roberta ? 2 : (is_modern ? 50282 : (is_deberta ? 2 : 102)));
    uint32_t pad_id = (uint32_t)j_int(cfg, "pad_token_id", is_roberta ? 1 : 0);
    auto batch = parse_batch_ids(ids_spec, batch_n, seq_len, cls_id, sep_id);
    uint32_t B = (uint32_t)batch.size();
    uint32_t S = 0;
    for (const auto& r : batch) S = std::max<uint32_t>(S, (uint32_t)r.size());
    uint32_t M = B * S;

    std::vector<uint32_t> flat_ids(M, pad_id), flat_tt(M, 0u), lens(B, 0u);
    for (uint32_t b = 0; b < B; ++b) {
        lens[b] = (uint32_t)batch[b].size();
        for (uint32_t s = 0; s < batch[b].size(); ++s) flat_ids[b * S + s] = std::min(batch[b][s], V - 1u);
    }

    id<MTLBuffer> b_ids  = [ctx.dev newBufferWithBytes:flat_ids.data() length:M * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_tt   = [ctx.dev newBufferWithBytes:flat_tt.data()  length:M * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_lens = [ctx.dev newBufferWithBytes:lens.data()     length:B * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_x    = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_y    = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_z    = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_q    = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_k    = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_v    = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_att  = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_qkv  = is_modern ? [ctx.dev newBufferWithLength:(size_t)M * 3u * D * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_ff   = [ctx.dev newBufferWithLength:(size_t)M * (is_modern ? 2u * I : I) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ff2  = is_modern ? [ctx.dev newBufferWithLength:(size_t)M * I * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_rel  = (is_deberta && deb_rel_emb) ? [ctx.dev newBufferWithLength:(size_t)(2u * deb_span) * D * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_pk   = (is_deberta && deb_rel_emb) ? [ctx.dev newBufferWithLength:(size_t)(2u * deb_span) * D * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_pq   = (is_deberta && deb_rel_emb) ? [ctx.dev newBufferWithLength:(size_t)(2u * deb_span) * D * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_pool = [ctx.dev newBufferWithLength:(size_t)B * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_hd   = [ctx.dev newBufferWithLength:(size_t)B * D * 4 options:MTLResourceStorageModeShared];
    uint32_t out_cols = has_head ? h_out.N : D;
    id<MTLBuffer> b_out  = [ctx.dev newBufferWithLength:(size_t)(mode == "token-classify" ? M : B) * out_cols * 4 options:MTLResourceStorageModeShared];

    auto run_once = [&]() {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        struct { uint32_t B, S, E, hp, ht, poff; } ep = { B, S, D, pos_emb ? 1u : 0u, tt_emb ? 1u : 0u, is_roberta ? (pad_id + 1u) : 0u };
        [enc setComputePipelineState:ctx.p_emb];
        [enc setBuffer:b_ids offset:0 atIndex:0]; [enc setBuffer:b_tt offset:0 atIndex:1];
        [enc setBuffer:w_emb offset:0 atIndex:2]; [enc setBuffer:(pos_emb ? pos_emb : ctx.dummy) offset:0 atIndex:3];
        [enc setBuffer:(tt_emb ? tt_emb : ctx.dummy) offset:0 atIndex:4];
        [enc setBuffer:b_y offset:0 atIndex:5]; [enc setBytes:&ep length:sizeof(ep) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        ctx.enc_ln(enc, b_y, nil, emb_lnw, emb_lnb, b_x, M, D, eps);

        if (is_deberta && deb_rel_emb) {
            if (deb_rel_lnw) ctx.enc_ln(enc, deb_rel_emb, nil, deb_rel_lnw, deb_rel_lnb, b_rel, 2u * deb_span, D, eps);
            else b_rel = deb_rel_emb;
        }

        for (uint32_t i = 0; i < L; ++i) {
            const auto& ly = layers[i];
            if (is_modern) {
                id<MTLBuffer> x_in = b_x;
                if (ly.attn_nw) { ctx.enc_ln(enc, b_x, nil, ly.attn_nw, nil, b_y, M, D, eps); x_in = b_y; }
                ctx.enc_lin(enc, ly.wqkv, x_in, b_qkv, M);
                bool is_glob = (i % mb_global_every == 0u);
                struct { uint32_t B, S, H, Hd; float th; } rp = { B, S, H, Hd, is_glob ? mb_global_theta : mb_local_theta };
                [enc setComputePipelineState:ctx.p_mrope];
                [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_q offset:0 atIndex:1];
                [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBuffer:b_v offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(Hd >> 1u, H, M) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];

                struct { uint32_t B, S, H, Hd; float sc; uint32_t wh; } sp = { B, S, H, Hd, 1.0f / sqrtf((float)Hd), is_glob ? 0u : (mb_local_win >> 1u) };
                [enc setComputePipelineState:ctx.p_sdpa];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_lens offset:0 atIndex:3];
                [enc setBuffer:b_att offset:0 atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(H, S, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ctx.enc_lin(enc, ly.wo, b_att, b_x, M, 0u, 1.0f);

                ctx.enc_ln(enc, b_x, nil, ly.mlp_nw, nil, b_y, M, D, eps);
                ctx.enc_lin(enc, ly.wi, b_y, b_ff, M);
                struct { uint32_t M, I, act; } gp = { M, I, act };
                [enc setComputePipelineState:ctx.p_geglu];
                [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBuffer:b_ff2 offset:0 atIndex:1]; [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * I, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.enc_lin(enc, ly.mwo, b_ff2, b_x, M, 0u, 1.0f);
            } else {
                ctx.enc_lin(enc, ly.q, b_x, b_q, M);
                ctx.enc_lin(enc, ly.k, b_x, b_k, M);
                ctx.enc_lin(enc, ly.v, b_x, b_v, M);
                if (is_deberta && deb_rel_emb) {
                    if (deb_c2p) ctx.enc_lin(enc, ly.has_pk ? ly.pk : ly.k, b_rel, b_pk, 2u * deb_span);
                    if (deb_p2c) ctx.enc_lin(enc, ly.has_pq ? ly.pq : ly.q, b_rel, b_pq, 2u * deb_span);
                    float sc = 1.0f / sqrtf((float)(Hd * (1u + deb_c2p + deb_p2c)));
                    struct { uint32_t B, S, H, Hd, sp, bk, c2p, p2c; float sc, ld; } dp = {
                        B, S, H, Hd, deb_span, deb_buckets, deb_c2p, deb_p2c, sc, deb_log_denom
                    };
                    [enc setComputePipelineState:ctx.p_debatt];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                    [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_pk offset:0 atIndex:3];
                    [enc setBuffer:b_pq offset:0 atIndex:4]; [enc setBuffer:b_lens offset:0 atIndex:5];
                    [enc setBuffer:b_att offset:0 atIndex:6]; [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(H, S, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    struct { uint32_t B, S, H, Hd; float sc; uint32_t wh; } sp = { B, S, H, Hd, 1.0f / sqrtf((float)Hd), 0u };
                    [enc setComputePipelineState:ctx.p_sdpa];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                    [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_lens offset:0 atIndex:3];
                    [enc setBuffer:b_att offset:0 atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(H, S, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                ctx.enc_lin(enc, ly.o, b_att, b_y, M);
                ctx.enc_ln(enc, b_y, b_x, ly.ln1w, ly.ln1b, b_z, M, D, eps);
                ctx.enc_lin(enc, ly.fc1, b_z, b_ff, M, act, 0.0f);
                ctx.enc_lin(enc, ly.fc2, b_ff, b_y, M);
                ctx.enc_ln(enc, b_y, b_z, ly.ln2w, ly.ln2b, b_x, M, D, eps);
            }
        }
        if (is_modern && final_nw) {
            ctx.enc_ln(enc, b_x, nil, final_nw, final_nb, b_y, M, D, eps);
            std::swap(b_x, b_y);
        }

        if (mode == "token-classify" && has_head) {
            ctx.enc_lin(enc, h_out, b_x, b_out, M);
        } else {
            uint32_t pool_mode = (mode == "embed" && is_modern) ? 1u : 0u; /* CLS default; ModernBERT mean */
            struct { uint32_t B, S, D, mode, l2; } pp = { B, S, D, pool_mode, (mode == "embed") ? 1u : 0u };
            [enc setComputePipelineState:ctx.p_pool];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_lens offset:0 atIndex:1];
            [enc setBuffer:(has_head ? b_pool : b_out) offset:0 atIndex:2]; [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (has_head && mode != "embed") {
                id<MTLBuffer> cur = b_pool;
                if (h_dense.w_f16) {
                    ctx.enc_lin(enc, h_dense, cur, b_hd, B, h_act, 0.0f);
                    cur = b_hd;
                    if (h_nw) { ctx.enc_ln(enc, cur, nil, h_nw, h_nb, b_pool, B, D, eps); cur = b_pool; }
                }
                ctx.enc_lin(enc, h_out, cur, b_out, B);
            }
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    };

    run_once(); /* warmup */
    auto tr0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0; it < iters; ++it) run_once();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count() / (double)iters;

    const float* outp = (const float*)[b_out contents];
    size_t n_check = (size_t)(mode == "token-classify" ? M : B) * out_cols;
    size_t fin = 0;
    for (size_t i = 0; i < n_check; ++i) if (std::isfinite(outp[i])) ++fin;

    printf("METAL_DECISION arch=%s mode=%s nax=%d q=%s B=%u S=%u D=%u L=%u wt=%.2fGB load=%.1fms lat=%.2fms thr=%.1f_seq/s tok_s=%.0f finite=%zu/%zu\n",
           mt.c_str(), mode.c_str(), ctx.has_nax ? 1 : 0, ctx.use_i8 ? "int8" : "f16",
           B, S, D, L, (double)wt_bytes / (1024.0 * 1024.0 * 1024.0), load_ms,
           ms, (ms > 0.0 ? (double)B * 1000.0 / ms : 0.0), (ms > 0.0 ? (double)M * 1000.0 / ms : 0.0), fin, n_check);

    if (mode == "embed") {
        printf("EMBED_B0_FIRST4=%.5f,%.5f,%.5f,%.5f", outp[0], outp[1], outp[2], outp[3]);
        if (B >= 2u) {
            double cos01 = 0.0;
            for (uint32_t d = 0; d < D; ++d) cos01 += (double)outp[d] * (double)outp[D + d];
            printf(" COS_0_1=%.5f", cos01);
        }
        printf("\n");
    } else if (has_head && mode != "token-classify") {
        for (uint32_t b = 0; b < std::min(B, 4u); ++b) {
            printf("DECISION_B%u logits=", b);
            const float* lr = outp + (size_t)b * out_cols;
            for (uint32_t c = 0; c < out_cols; ++c) printf("%s%.4f", c ? "," : "", lr[c]);
            if (out_cols == 1u) {
                float p = 1.0f / (1.0f + expf(-lr[0]));
                printf(" score=%.5f", p);
            } else {
                float mx = lr[0]; uint32_t argm = 0;
                for (uint32_t c = 1; c < out_cols; ++c) if (lr[c] > mx) { mx = lr[c]; argm = c; }
                double sm = 0.0;
                for (uint32_t c = 0; c < out_cols; ++c) sm += exp((double)lr[c] - (double)mx);
                printf(" pred=%u prob=%.5f", argm, exp(0.0) / sm);
            }
            printf("\n");
        }
    }
    return (fin == n_check) ? 0 : 1;
}

/* ============================================================================
 * 5. Main + Exact FP64 Oracle Selftest (NAX + Metal 3 + DeBERTa Fused Attn)
 * ============================================================================ */
int main(int argc, char** argv) {
    @autoreleasepool {
        std::string model_dir, mode = "classify", quant = "f16", ids_spec;
        uint32_t batch = 1, seq_len = 128, iters = 10;
        bool selftest = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") {
                printf("BloodEngine Metal Decision / Classifier / Reranker / Embedder Engine\n"
                       "Usage: %s [--selftest] --model <dir> [--mode classify|token-classify|rerank|embed] [--quant f16|int8] [--batch B] [--seq S] [--ids \"...\"]\n", argv[0]);
                return 0;
            }
            else if (a == "--selftest") selftest = true;
            else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
            else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
            else if (a == "--quant" && i + 1 < argc) quant = argv[++i];
            else if (a == "--ids" && i + 1 < argc) ids_spec = argv[++i];
            else if (a == "--batch" && i + 1 < argc) batch = (uint32_t)atoi(argv[++i]);
            else if (a == "--seq" && i + 1 < argc) seq_len = (uint32_t)atoi(argv[++i]);
            else if (a == "--iters" && i + 1 < argc) iters = (uint32_t)atoi(argv[++i]);
        }
        MtlDecCtx ctx;
        if (!ctx.init(quant == "int8")) { fprintf(stderr, "Metal Decision init failed\n"); return 1; }

        if (selftest) {
            /* 1. Verify NAX/M3 batched GEMM + GELU */
            const uint32_t M = 75u, N = 64u, K = 128u;
            std::vector<float> hw(N * K), hb(N), hx(M * K);
            for (uint32_t i = 0; i < N * K; ++i) hw[i] = sinf((float)i * 0.13f) * 0.4f;
            for (uint32_t i = 0; i < N; ++i)     hb[i] = cosf((float)i * 0.17f) * 0.2f;
            for (uint32_t i = 0; i < M * K; ++i) hx[i] = cosf((float)i * 0.09f) * 0.5f;
            uint64_t wb = 0;
            DecLin L = ctx.make_lin(hw, &hb, N, K, wb);
            id<MTLBuffer> bx = [ctx.dev newBufferWithBytes:hx.data() length:M * K * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> by = [ctx.dev newBufferWithLength:M * N * 4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.enc_lin(enc, L, bx, by, M, 1u /* exact GELU */, 0.0f);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float* hy = (const float*)[by contents];
            double gemm_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                double acc = hb[n];
                for (uint32_t k = 0; k < K; ++k) acc += (double)(__fp16)hw[n * K + k] * (double)hx[m * K + k];
                double ref = 0.5 * acc * (1.0 + erf(acc / sqrt(2.0)));
                gemm_err = std::max(gemm_err, fabs((double)hy[m * N + n] - ref));
            }
            /* 2. Verify Fused Single-Pass DeBERTa Disentangled Relative Attention (B=2, S=17, H=4, Hd=64) vs FP64 CPU! */
            const uint32_t B = 2u, S = 17u, H = 4u, Hd = 64u, D = H * Hd, span = 16u, buckets = 16u;
            const float ld = logf(31.0f / 8.0f), sc = 1.0f / sqrtf((float)(Hd * 3u));
            std::vector<float> q(B*S*D), k(B*S*D), v(B*S*D), pk(2*span*D), pq(2*span*D);
            for (size_t i = 0; i < q.size(); ++i)  { q[i] = sinf((float)i * 0.03f) * 0.4f; k[i] = cosf((float)i * 0.05f) * 0.4f; v[i] = sinf((float)i * 0.07f) * 0.5f; }
            for (size_t i = 0; i < pk.size(); ++i) { pk[i] = cosf((float)i * 0.04f) * 0.3f; pq[i] = sinf((float)i * 0.06f) * 0.3f; }
            uint32_t vl[2] = { 17u, 11u };
            id<MTLBuffer> bq = [ctx.dev newBufferWithBytes:q.data() length:q.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk = [ctx.dev newBufferWithBytes:k.data() length:k.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [ctx.dev newBufferWithBytes:v.data() length:v.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bpk= [ctx.dev newBufferWithBytes:pk.data() length:pk.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bpq= [ctx.dev newBufferWithBytes:pq.data() length:pq.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bl = [ctx.dev newBufferWithBytes:vl length:8 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo = [ctx.dev newBufferWithLength:q.size()*4 options:MTLResourceStorageModeShared];
            struct { uint32_t B, S, H, Hd, sp, bk, c2p, p2c; float sc, ld; } dp = { B, S, H, Hd, span, buckets, 1u, 1u, sc, ld };
            id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            [enc2 setComputePipelineState:ctx.p_debatt];
            [enc2 setBuffer:bq offset:0 atIndex:0]; [enc2 setBuffer:bk offset:0 atIndex:1];
            [enc2 setBuffer:bv offset:0 atIndex:2]; [enc2 setBuffer:bpk offset:0 atIndex:3];
            [enc2 setBuffer:bpq offset:0 atIndex:4]; [enc2 setBuffer:bl offset:0 atIndex:5];
            [enc2 setBuffer:bo offset:0 atIndex:6]; [enc2 setBytes:&dp length:sizeof(dp) atIndex:7];
            [enc2 dispatchThreadgroups:MTLSizeMake(H, S, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
            const float* ho = (const float*)[bo contents];
            auto cpu_bkt = [&](int dist) -> int {
                int mid = (int)(buckets >> 1u);
                int ad = (dist > -mid && dist < mid) ? (mid - 1) : abs(dist);
                int r = dist;
                if (ad > mid) r = (int)(ceilf((logf((float)ad / (float)mid) / ld) * (float)(mid - 1)) + (float)mid) * (dist < 0 ? -1 : 1);
                return std::max(0, std::min((int)(2u * span) - 1, r + (int)span));
            };
            double deb_err = 0.0;
            for (uint32_t bi = 0; bi < B; ++bi) for (uint32_t tq = 0; tq < vl[bi]; ++tq) for (uint32_t h = 0; h < H; ++h) {
                std::vector<double> scores(vl[bi], 0.0);
                double mx = -1e30;
                for (uint32_t tk = 0; tk < vl[bi]; ++tk) {
                    int r1 = cpu_bkt((int)tq - (int)tk), r2 = cpu_bkt((int)tk - (int)tq);
                    double s = 0.0;
                    for (uint32_t d = 0; d < Hd; ++d) {
                        double qv = q[((bi*S+tq)*H+h)*Hd+d], kv = k[((bi*S+tk)*H+h)*Hd+d];
                        s += qv * kv + qv * pk[(r1*H+h)*Hd+d] + kv * pq[(r2*H+h)*Hd+d];
                    }
                    scores[tk] = s * sc; mx = std::max(mx, scores[tk]);
                }
                double sm = 0.0;
                for (uint32_t tk = 0; tk < vl[bi]; ++tk) { scores[tk] = exp(scores[tk] - mx); sm += scores[tk]; }
                for (uint32_t d = 0; d < Hd; ++d) {
                    double acc = 0.0;
                    for (uint32_t tk = 0; tk < vl[bi]; ++tk) acc += (scores[tk] / sm) * v[((bi*S+tk)*H+h)*Hd+d];
                    deb_err = std::max(deb_err, fabs((double)ho[((bi*S+tq)*H+h)*Hd+d] - acc));
                }
            }
            printf("METAL_DECISION_SELFTEST nax=%d q=%s gemm_gelu_err=%.3e deberta_fused_err=%.3e\n",
                   ctx.has_nax ? 1 : 0, ctx.use_i8 ? "int8" : "f16", gemm_err, deb_err);
            double lim = ctx.use_i8 ? 4e-2 : 5e-3;
            return (gemm_err < lim && deb_err < 1e-5) ? 0 : 1;
        }
        if (model_dir.empty()) { fprintf(stderr, "Missing --model <dir>\n"); return 2; }
        return run_decision_model(ctx, model_dir, mode, ids_spec, batch, seq_len, iters);
    }
}
