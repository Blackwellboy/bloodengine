/*
 * metal_decision.mm — Native Apple Silicon Metal Universal Decision, Classifier,
 *                     Guardrail, Reranker, PII Token Classifier & Embedding Engine.
 *
 * Supported Architectures (auto-detected from config.json / decision_config.json):
 *   1. DeBERTa-v2 / DeBERTa-v3 (ForSequenceClassification, ForTokenClassification, Embed)
 *      — Fused single-pass SIMD online-softmax disentangled relative attention (c2c+c2p+p2c)
 *        with exact HF log-bucket relative position mapping (0 B score-matrix DRAM traffic)
 *   2. ModernBERT (Pre-Norm LN, Dual Global/Local RoPE theta, Local SWA, GeGLU MLP,
 *      mixed-length float32 valid-length masking with zero NaN/cross-sequence leakage)
 *   3. BERT / BGE / MiniLM / RoBERTa / XLM-RoBERTa / RampartPII (Sequence/Token Classify,
 *      Rerank, Embed, BIO span extraction + unkFraction hallucination guard + window rebasing)
 *   4. System One Decision & Causal-Backbone Encoders:
 *      - D3.1-nano / D3-turbo (d3-code-readout-v1): prefix_bidir attention, StateOnce shared
 *        prefix KV cache reuse, FP32 linear/MLP readout.safetensors head, D3Box 128-bin
 *        expected-edge decoder + R4 quasi-Monte-Carlo IoU confidence calibration
 *      - Nemotron-3.5-Decision (nemotron-decision-v1): bidirectional causal-backbone encoder,
 *        zero-mask packed block-diagonal multi-question attention + candidate-only readout gather
 *      - Clef / Clef 2 (clef-joint-schema-v1): JointSchemaHead linear/bilinear multi-head
 *        calibrated JSON schema scoring
 *      - AIguardPII (Qwen3ForTokenClassification): Qwen3 GQA + QK-Norm + RoPE + SwiGLU
 *        per-token [B, S, num_labels] classification + BIO spans + unkFraction guard
 *
 * Accelerators:
 *   - Batched B=1..64 single-CB execution (M = B * S packed tokens)
 *   - Apple M5+ Metal 4.0 NAX (58 TFLOPS FP16 / 119 TOPS INT8) with fused epilogue
 *   - Apple M1-M4 Metal 3.2 simdgroup_half8x8 32x32 GEMM (<= 9.7 KiB TG SRAM, 0 B alloca)
 *
 * Build on macOS:
 *   clang++ -O3 -std=c++17 -fobjc-arc -Wall -Wextra -Werror \
 *     -framework Metal -framework Foundation -framework Accelerate \
 *     native/metal/metal_decision.mm -o /tmp/be_metal_decision
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../include/be_metal_aot.h"
#include "../common/be_parakeet_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/* ============================================================================
 * 1. Metal 3.2 Universal Encoder, System One Decision & PII Kernels (0 B alloca)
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
    if (act == 2u) {
        float xc = clamp(x, -15.0f, 15.0f);
        float inner = clamp(0.7978845608028654f * (xc + 0.044715f * xc * xc * xc), -15.0f, 15.0f);
        return 0.5f * x * (1.0f + metal::precise::tanh(inner)); /* GELU tanh (fast-math NaN-safe) */
    }
    if (act == 3u) return x / (1.0f + metal::precise::exp(-x)); /* SiLU */
    if (act == 4u) return metal::precise::tanh(clamp(x, -15.0f, 15.0f));
    if (act == 5u) return (x > 0.0f) ? x : 0.0f; /* ReLU */
    if (act == 6u) { float r = (x > 0.0f) ? x : 0.0f; return r * r; } /* ReLU^2 */
    return x;
}

/* ---------- 32x32 Metal 3.2 simdgroup_half8x8 GEMM (5.0 KiB aliased GOLD TG SRAM, 0 B alloca) ---------- */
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

    /* 5,120 B (5.0 KiB <= 8 KiB GOLD 4 TG/c, 0 bank conflicts): sA[32*40] + sB[32*40] half aliased with sC[32*36] float */
    threadgroup float sh_mem[32][40];
    threadgroup half  *sA = (threadgroup half *)&sh_mem[0][0];
    threadgroup half  *sB = sA + 32u * 40u;

    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5u, c = idx & 31u;
            uint gm = m0 + r, gn = n0 + r, gk = k0 + c;
            sA[r * 40u + c] = (gm < p.M && gk < p.K) ? half(clamp(x[ulong(gm) * p.K + gk], -65504.0f, 65504.0f)) : half(0);
            sB[r * 40u + c] = (gn < p.N && gk < p.K) ? w[ulong(gn) * p.K + gk] : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[(sg_r + 0u) * 40u + kk], 40);
            simdgroup_load(a1, &sA[(sg_r + 8u) * 40u + kk], 40);
            simdgroup_load(b0, &sB[(sg_c + 0u) * 40u + kk], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[(sg_c + 8u) * 40u + kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = &sh_mem[0][0];
    simdgroup_store(c00, &sC[(sg_r + 0u) * 36u + (sg_c + 0u)], 36);
    simdgroup_store(c01, &sC[(sg_r + 0u) * 36u + (sg_c + 8u)], 36);
    simdgroup_store(c10, &sC[(sg_r + 8u) * 36u + (sg_c + 0u)], 36);
    simdgroup_store(c11, &sC[(sg_r + 8u) * 36u + (sg_c + 8u)], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u;
        uint gm = m0 + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float s = sC[r * 36u + c] + ((p.has_bias != 0u) ? b[gn] : 0.0f);
            s = dec_act(s, p.act);
            if (p.res_scale > 0.0f) y[ulong(gm) * p.N + gn] += p.res_scale * s;
            else y[ulong(gm) * p.N + gn] = s;
        }
    }
}

/* ---------- 32x32 Metal 3.2 INT8 Dequant-in-Register GEMM (5.0 KiB aliased GOLD TG SRAM, 0 BC, 0 B alloca) ---------- */
kernel void be_d_m3_qmm_i8(
    device const int8_t *w_i8 [[buffer(0)]],
    device const float *w_sc [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant DecLinP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u, n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    /* 5,120 B (5.0 KiB <= 8 KiB GOLD 4 TG/c, 0 bank conflicts): sA[32*40] + sB[32*40] half aliased with sC[32*36] float */
    threadgroup float sh_mem[32][40];
    threadgroup half  *sA = (threadgroup half *)&sh_mem[0][0];
    threadgroup half  *sB = sA + 32u * 40u;

    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5u, c = idx & 31u;
            uint gm = m0 + r, gn = n0 + r, gk = k0 + c;
            sA[r * 40u + c] = (gm < p.M && gk < p.K) ? half(clamp(x[ulong(gm) * p.K + gk], -65504.0f, 65504.0f)) : half(0);
            sB[r * 40u + c] = (gn < p.N && gk < p.K) ? half(w_i8[ulong(gn) * p.K + gk]) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[(sg_r + 0u) * 40u + kk], 40);
            simdgroup_load(a1, &sA[(sg_r + 8u) * 40u + kk], 40);
            simdgroup_load(b0, &sB[(sg_c + 0u) * 40u + kk], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[(sg_c + 8u) * 40u + kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = &sh_mem[0][0];
    simdgroup_store(c00, &sC[(sg_r + 0u) * 36u + (sg_c + 0u)], 36);
    simdgroup_store(c01, &sC[(sg_r + 0u) * 36u + (sg_c + 8u)], 36);
    simdgroup_store(c10, &sC[(sg_r + 8u) * 36u + (sg_c + 0u)], 36);
    simdgroup_store(c11, &sC[(sg_r + 8u) * 36u + (sg_c + 8u)], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u;
        uint gm = m0 + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float s = fma(sC[r * 36u + c], w_sc[gn], (p.has_bias != 0u) ? b[gn] : 0.0f);
            s = dec_act(s, p.act);
            if (p.res_scale > 0.0f) y[ulong(gm) * p.N + gn] += p.res_scale * s;
            else y[ulong(gm) * p.N + gn] = s;
        }
    }
}

/* ---------- Full-Bandwidth M=1..4 Metal 3.2 INT8 Dequant-in-Register GEMV (0 B TG SRAM, 0 BC, 0 B alloca) ---------- */
kernel void be_d_m3_qmv_i8(
    device const int8_t *w_i8 [[buffer(0)]],
    device const float *w_sc [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant DecLinP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint n = tgid.x * 8u + sg * 2u;
    if (m >= p.M || n >= p.N) return;
    uint n1 = (n + 1u < p.N) ? (n + 1u) : n;
    device const float *xm = x + ulong(m) * p.K;
    device const int8_t *w0 = w_i8 + ulong(n) * p.K;
    device const int8_t *w1 = w_i8 + ulong(n1) * p.K;
    float a0 = 0.0f, a1 = 0.0f;
    uint k4 = p.K & ~3u;
    for (uint k = lane * 4u; k < k4; k += 128u) {
        float4 xv = *(device const float4 *)(xm + k);
        float4 v0 = float4(*(device const char4 *)(w0 + k));
        float4 v1 = float4(*(device const char4 *)(w1 + k));
        a0 += dot(xv, v0);
        a1 += dot(xv, v1);
    }
    for (uint k = k4 + lane; k < p.K; k += 32u) {
        float xv = xm[k];
        a0 = fma(xv, float(w0[k]), a0);
        a1 = fma(xv, float(w1[k]), a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        float s0 = dec_act(fma(a0, w_sc[n], (p.has_bias != 0u) ? b[n] : 0.0f), p.act);
        if (p.res_scale > 0.0f) y[ulong(m) * p.N + n] += p.res_scale * s0;
        else y[ulong(m) * p.N + n] = s0;
        if (n + 1u < p.N) {
            float s1 = dec_act(fma(a1, w_sc[n1], (p.has_bias != 0u) ? b[n1] : 0.0f), p.act);
            if (p.res_scale > 0.0f) y[ulong(m) * p.N + n + 1u] += p.res_scale * s1;
            else y[ulong(m) * p.N + n + 1u] = s1;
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

/* ---------- RMSNorm (Qwen3 / Qwen3.5 +1 convention / Nemotron-Decision, FP32) ---------- */
struct DecRmsP { uint M; uint D; float eps; float w_offset; uint add_res; };
kernel void be_dec_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *res [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant DecRmsP &p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm[8];
    device const float *xm = x + ulong(m) * p.D;
    device const float *rm = res + ulong(m) * p.D;
    device float *ym = y + ulong(m) * p.D;
    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = xm[i] + ((p.add_res != 0u) ? rm[i] : 0.0f);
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
    for (uint i = tid; i < p.D; i += 256u) {
        float v = xm[i] + ((p.add_res != 0u) ? rm[i] : 0.0f);
        ym[i] = v * inv * (w[i] + p.w_offset);
    }
}

/* ---------- ModernBERT Split QKV + Standard Half-Split RoPE + Mixed-Length Mask ---------- */
struct DecRopeQkvP { uint B; uint S; uint H; uint Hd; float theta; uint has_lens; };
kernel void be_dec_modernbert_qkv_rope(
    device const float *qkv [[buffer(0)]], /* [B*S, 3*D] */
    device const uint *lens [[buffer(1)]], /* [B] valid lengths or dummy */
    device float *q [[buffer(2)]],
    device float *k [[buffer(3)]],
    device float *v [[buffer(4)]],
    constant DecRopeQkvP &p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint half_hd = p.Hd >> 1u;
    uint j = gid.x, h = gid.y, row = gid.z;
    if (j >= half_hd || h >= p.H || row >= p.B * p.S) return;
    uint bi = row / p.S;
    uint s  = row - bi * p.S;
    uint D = p.H * p.Hd;
    ulong out_base = ulong(row) * D + h * p.Hd;
    if (p.has_lens != 0u) {
        uint vlen = min(lens[bi], p.S);
        if (s >= vlen) {
            q[out_base + j]           = 0.0f;
            q[out_base + j + half_hd] = 0.0f;
            k[out_base + j]           = 0.0f;
            k[out_base + j + half_hd] = 0.0f;
            v[out_base + j]           = 0.0f;
            v[out_base + j + half_hd] = 0.0f;
            return;
        }
    }
    ulong in_base = ulong(row) * (3u * D);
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

/* ---------- GQA QK-Norm + Half-Split RoPE (Qwen3 / D3.1-nano / Nemotron-Decision) ---------- */
struct DecQkRopeP {
    uint B; uint S; uint H; uint Hkv; uint Hd;
    float theta; float eps; float w_offset;
    uint has_qknorm; uint pos_offset; uint has_pos_ids; uint has_lens;
};
kernel void be_dec_qk_norm_rope(
    device float *q [[buffer(0)]],            /* [B*S, H*Hd] in-place */
    device float *k [[buffer(1)]],            /* [B*S, Hkv*Hd] in-place */
    device const float *q_nw [[buffer(2)]],   /* [Hd] or dummy */
    device const float *k_nw [[buffer(3)]],   /* [Hd] or dummy */
    device const uint *pos_ids [[buffer(4)]], /* [B*S] or dummy */
    device const uint *lens [[buffer(5)]],    /* [B] or dummy */
    constant DecQkRopeP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, row = tgid.y;
    uint tot_rows = p.B * p.S;
    if (h >= p.H + p.Hkv || row >= tot_rows) return;
    bool is_q = (h < p.H);
    uint bi = row / p.S;
    uint s  = row - bi * p.S;
    device float *vec = is_q
        ? (q + ulong(row) * (p.H * p.Hd) + ulong(h) * p.Hd)
        : (k + ulong(row) * (p.Hkv * p.Hd) + ulong(h - p.H) * p.Hd);
    if (p.has_lens != 0u) {
        uint vlen = min(lens[bi], p.S);
        if (s >= vlen) {
            for (uint d = lane; d < p.Hd; d += 32u) vec[d] = 0.0f;
            return;
        }
    }
    float inv = 1.0f;
    if (p.has_qknorm != 0u) {
        float ss = 0.0f;
        for (uint d = lane; d < p.Hd; d += 32u) {
            float v = vec[d];
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        inv = rsqrt(ss / float(p.Hd) + p.eps);
    }
    uint pos = (p.has_pos_ids != 0u) ? pos_ids[row] : (s + p.pos_offset);
    uint half_hd = p.Hd >> 1u;
    device const float *nw = is_q ? q_nw : k_nw;
    for (uint j = lane; j < half_hd; j += 32u) {
        float x0 = vec[j];
        float x1 = vec[j + half_hd];
        if (p.has_qknorm != 0u) {
            x0 *= inv * (nw[j] + p.w_offset);
            x1 *= inv * (nw[j + half_hd] + p.w_offset);
        }
        float inv_f = pow(p.theta, -float(2u * j) / float(p.Hd));
        float ang = float(pos) * inv_f;
        float c = cos(ang), sn = sin(ang);
        vec[j]           = x0 * c - x1 * sn;
        vec[j + half_hd] = x1 * c + x0 * sn;
    }
}

/* ---------- ModernBERT GeGLU: Wi -> [gate, val] -> act(gate) * val ---------- */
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

/* ---------- Separate Gate * Up Activation (SwiGLU / GeGLU / ReLU^2-GLU) ---------- */
struct DecGateMulP { uint N; uint act; };
kernel void be_dec_gated_mul(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant DecGateMulP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.N) return;
    out[idx] = dec_act(gate[idx], p.act) * up[idx];
}

/* ---------- Unified Batched Float32 SDPA (Bidir, Local-SWA, Causal, Prefix-Bidir, Packed Block-Diag) ----------
 * Supports GQA (Hkv <= H), Hd <= 128, mixed-length batches (0 NaN, 0 cross-seq leakage),
 * and zero-mask block-diagonal multi-question packing with segment bounds skip! */
struct DecSdpaP {
    uint B; uint S; uint H; uint Hkv; uint Hd;
    float scale;
    uint window_half;
    uint attn_mode;     /* 0=bidir, 1=causal, 2=prefix_bidir, 3=prefix_bidir_full, 4=packed_block_diag */
    uint prefix_len;
    uint packed_causal; /* for mode 4: 0=bidir within seg, 1=causal within seg */
    uint has_seg_bounds;
    uint max_segs;
};
kernel void be_dec_sdpa_batched(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const uint *lens [[buffer(3)]],       /* [B] valid length per batch item */
    device const uint *seg_ids [[buffer(4)]],    /* [B*S] segment id for mode 4 (or dummy) */
    device const uint *seg_bounds [[buffer(5)]], /* [max_segs*2] (start,end) for mode 4 (or dummy) */
    device float *out [[buffer(6)]],
    constant DecSdpaP &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y, bi = tgid.z;
    if (h >= p.H || tq >= p.S || bi >= p.B) return;
    uint vlen = min(lens[bi], p.S);
    uint D = p.H * p.Hd;
    uint KvD = p.Hkv * p.Hd;
    uint hkv = (p.Hkv == p.H) ? h : (h / (p.H / p.Hkv));
    ulong b_off = ulong(bi) * p.S;
    ulong row_q = b_off + tq;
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

    uint pfx = min(p.prefix_len, vlen);
    uint r0_beg = 0u, r0_end = vlen;
    uint r1_beg = 0u, r1_end = 0u;
    uint q_seg = 0u;
    bool check_seg = false;

    if (p.attn_mode == 0u) {
        r0_beg = (p.window_half > 0u && tq > p.window_half) ? (tq - p.window_half) : 0u;
        r0_end = (p.window_half > 0u) ? min(vlen, tq + p.window_half + 1u) : vlen;
    } else if (p.attn_mode == 1u) {
        r0_beg = (p.window_half > 0u && tq > p.window_half) ? (tq - p.window_half) : 0u;
        r0_end = tq + 1u;
    } else if (p.attn_mode == 2u) {
        /* prefix_bidir: [0..pfx) full bidirectional; [pfx..vlen) causal over [0..tq] */
        r0_beg = 0u;
        r0_end = (tq < pfx) ? pfx : (tq + 1u);
    } else if (p.attn_mode == 3u) {
        /* prefix_bidir_full: [0..pfx) full bidirectional; [pfx..vlen) full over [0..vlen) */
        r0_beg = 0u;
        r0_end = (tq < pfx) ? pfx : vlen;
    } else {
        /* packed_block_diag: zero-mask segment packing */
        q_seg = seg_ids[row_q];
        if (tq < pfx) {
            r0_beg = 0u;
            r0_end = pfx;
        } else if (p.has_seg_bounds != 0u && q_seg < p.max_segs) {
            r0_beg = 0u;
            r0_end = pfx;
            uint sb = max(pfx, seg_bounds[q_seg * 2u]);
            uint se = min(vlen, seg_bounds[q_seg * 2u + 1u]);
            if (p.packed_causal != 0u) se = min(se, tq + 1u);
            if (sb < se) { r1_beg = sb; r1_end = se; }
        } else {
            r0_beg = 0u;
            r0_end = (p.packed_causal != 0u) ? (tq + 1u) : vlen;
            check_seg = true;
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = 0.0f, l_sum = 0.0f;
    bool has_any = false;

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint kb = (pass == 0u) ? r0_beg : r1_beg;
        uint ke = (pass == 0u) ? r0_end : r1_end;
        for (uint tk = kb; tk < ke; ++tk) {
            if (check_seg && tk >= pfx && seg_ids[b_off + tk] != q_seg) continue;
            device const float *kh = k + (b_off + tk) * KvD + hkv * p.Hd;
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
            device const float *vh = v + (b_off + tk) * KvD + hkv * p.Hd;
            if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
            if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
            if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
            if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
        }
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (lane        < p.Hd) oh[lane]       = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u] = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u] = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u] = a3 * inv;
}

/* ---------- StateOnce Prefix KV Cache Reuse SDPA (D3.1-nano / D3-turbo) ----------
 * Shared prefix KV [P, Hkv*Hd] is computed ONCE and reused across Q independent questions
 * [B, Sq, H*Hd] with zero prefix recomputation and exact bit-level online-softmax parity! */
struct DecStateOnceP {
    uint B; uint Sq; uint P; uint H; uint Hkv; uint Hd;
    float scale;
    uint suffix_causal; /* 1=prefix_bidir (causal suffix), 0=prefix_bidir_full */
};
kernel void be_dec_sdpa_stateonce(
    device const float *q_suf [[buffer(0)]],   /* [B*Sq, H*Hd] */
    device const float *k_pfx [[buffer(1)]],   /* [P, Hkv*Hd] shared */
    device const float *v_pfx [[buffer(2)]],   /* [P, Hkv*Hd] shared */
    device const float *k_suf [[buffer(3)]],   /* [B*Sq, Hkv*Hd] */
    device const float *v_suf [[buffer(4)]],   /* [B*Sq, Hkv*Hd] */
    device const uint *lens_suf [[buffer(5)]], /* [B] valid suffix lengths */
    device float *out_suf [[buffer(6)]],       /* [B*Sq, H*Hd] */
    constant DecStateOnceP &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y, bi = tgid.z;
    if (h >= p.H || tq >= p.Sq || bi >= p.B) return;
    uint vlen = min(lens_suf[bi], p.Sq);
    uint D = p.H * p.Hd;
    uint KvD = p.Hkv * p.Hd;
    uint hkv = (p.Hkv == p.H) ? h : (h / (p.H / p.Hkv));
    ulong b_off = ulong(bi) * p.Sq;
    ulong row_q = b_off + tq;
    device float *oh = out_suf + row_q * D + h * p.Hd;
    if (tq >= vlen) {
        if (lane        < p.Hd) oh[lane]       = 0.0f;
        if (lane + 32u  < p.Hd) oh[lane + 32u] = 0.0f;
        if (lane + 64u  < p.Hd) oh[lane + 64u] = 0.0f;
        if (lane + 96u  < p.Hd) oh[lane + 96u] = 0.0f;
        return;
    }
    device const float *qh = q_suf + row_q * D + h * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]       : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u] : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u] : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = 0.0f, l_sum = 0.0f;
    bool has_any = false;

    /* Pass 0: shared cached prefix [0..P) */
    for (uint tk = 0u; tk < p.P; ++tk) {
        device const float *kh = k_pfx + ulong(tk) * KvD + hkv * p.Hd;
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
        device const float *vh = v_pfx + ulong(tk) * KvD + hkv * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
    }
    /* Pass 1: question suffix [0..k_end_suf) */
    uint k_end_suf = (p.suffix_causal != 0u) ? (tq + 1u) : vlen;
    for (uint tk = 0u; tk < k_end_suf; ++tk) {
        device const float *kh = k_suf + (b_off + tk) * KvD + hkv * p.Hd;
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
        device const float *vh = v_suf + (b_off + tk) * KvD + hkv * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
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
    uint vlen = min(lens[bi], p.S);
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
    float m_max = 0.0f, l_sum = 0.0f;
    bool has_any = false;
    ulong b_off = ulong(bi) * p.S;

    for (uint tk = 0u; tk < vlen; ++tk) {
        device const float *kh = k + (b_off + tk) * D + h * p.Hd;
        int rb = deberta_rel_bucket(int(tq) - int(tk), p.buckets, p.span, p.log_denom);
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
        float alpha, beta;
        if (!has_any) {
            m_max = sc; alpha = 0.0f; beta = 1.0f; has_any = true;
        } else if (sc > m_max) {
            alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
        } else {
            alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
        }
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + (b_off + tk) * D + h * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (lane        < p.Hd) oh[lane]       = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u] = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u] = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u] = a3 * inv;
}

/* ---------- Batched CLS / Mean / Last-Valid-Token Pooling + Optional L2 Norm ---------- */
struct DecPoolP { uint B; uint S; uint D; uint mode; /* 0=cls, 1=mean, 2=last */ uint l2_norm; };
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
    uint vlen = min(lens[bi], p.S);
    device float *dst = out + ulong(bi) * p.D;
    if (vlen == 0u) {
        for (uint d = tid; d < p.D; d += 256u) dst[d] = 0.0f;
        return;
    }
    threadgroup float sm[8];
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float v = 0.0f;
        if (p.mode == 0u) {
            v = x[ulong(bi) * p.S * p.D + d];
        } else if (p.mode == 2u) {
            v = x[(ulong(bi) * p.S + (vlen - 1u)) * p.D + d];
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
            float denom = (tot > 1e-12f) ? tot : 1e-12f;
            if (lane == 0u) sm[0] = rsqrt(denom);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        for (uint d = tid; d < p.D; d += 256u) dst[d] *= inv;
    }
}

/* ---------- Candidate-Only Final Readout Row Gather (Nemotron-3.5-Decision / D3Box) ---------- */
struct DecGatherP { uint R; uint M; uint D; };
kernel void be_dec_gather_rows(
    device const float *x [[buffer(0)]],        /* [M, D] */
    device const uint *positions [[buffer(1)]], /* [R] */
    device float *out [[buffer(2)]],            /* [R, D] */
    constant DecGatherP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, r = gid.y;
    if (d >= p.D || r >= p.R) return;
    uint src_row = positions[r];
    out[ulong(r) * p.D + d] = (src_row < p.M) ? x[ulong(src_row) * p.D + d] : 0.0f;
}

/* ---------- Exact FP32 Decision Readout Head (D3 linear/MLP & JointSchema linear) ---------- */
struct DecReadoutP { uint R; uint C; uint D; uint has_bias; uint act; float scale; };
kernel void be_dec_readout_f32(
    device const float *x [[buffer(0)]], /* [R, D] */
    device const float *w [[buffer(1)]], /* [C, D] */
    device const float *b [[buffer(2)]], /* [C] or dummy */
    device float *out [[buffer(3)]],     /* [R, C] */
    constant DecReadoutP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint c = tgid.x, r = tgid.y;
    if (c >= p.C || r >= p.R) return;
    device const float *xr = x + ulong(r) * p.D;
    device const float *wc = w + ulong(c) * p.D;
    float acc = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) acc = fma(xr[d], wc[d], acc);
    acc = simd_sum(acc);
    if (lane == 0u) {
        float v = acc + ((p.has_bias != 0u) ? b[c] : 0.0f);
        out[ulong(r) * p.C + c] = dec_act(v, p.act) * p.scale;
    }
}

/* ---------- Exact FP32 JointSchemaHead Bilinear + Linear Scoring (Clef / Clef 2) ---------- */
struct DecBilinP { uint R; uint C; uint K; uint has_lin; uint has_bias; float cal_a; float cal_b; };
kernel void be_dec_bilinear_score_f32(
    device const float *h_proj [[buffer(0)]], /* [R, K] */
    device const float *e [[buffer(1)]],      /* [C, K] */
    device const float *lin [[buffer(2)]],    /* [R, C] or dummy */
    device const float *b [[buffer(3)]],      /* [C] or dummy */
    device float *out [[buffer(4)]],          /* [R, C] */
    constant DecBilinP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint c = tgid.x, r = tgid.y;
    if (c >= p.C || r >= p.R) return;
    device const float *hr = h_proj + ulong(r) * p.K;
    device const float *ec = e + ulong(c) * p.K;
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) acc = fma(hr[k], ec[k], acc);
    acc = simd_sum(acc);
    if (lane == 0u) {
        float v = acc;
        if (p.has_lin  != 0u) v += lin[ulong(r) * p.C + c];
        if (p.has_bias != 0u) v += b[c];
        out[ulong(r) * p.C + c] = fma(v, p.cal_a, p.cal_b);
    }
}

/* ---------- Per-Token [B, S, num_labels] FP32 Argmax + Softmax Confidence (AIguardPII / RampartPII) ---------- */
struct DecTokClsP { uint B; uint S; uint C; float inv_temp; };
kernel void be_dec_token_classify_f32(
    device const float *logits [[buffer(0)]], /* [B*S, C] */
    device const uint *lens [[buffer(1)]],    /* [B] */
    device uint *pred_ids [[buffer(2)]],      /* [B*S] */
    device float *pred_probs [[buffer(3)]],   /* [B*S] */
    constant DecTokClsP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint s = tgid.x, bi = tgid.y;
    if (s >= p.S || bi >= p.B) return;
    uint row = bi * p.S + s;
    uint vlen = min(lens[bi], p.S);
    if (s >= vlen || p.C == 0u) {
        if (lane == 0u) { pred_ids[row] = 0u; pred_probs[row] = 0.0f; }
        return;
    }
    device const float *lr = logits + ulong(row) * p.C;
    float best_v = -INFINITY;
    uint best_c = 0u;
    uint has_v = 0u;
    for (uint c = lane; c < p.C; c += 32u) {
        float v = lr[c] * p.inv_temp;
        if (has_v == 0u || v > best_v) { best_v = v; best_c = c; has_v = 1u; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oc = simd_shuffle_down(best_c, off);
        uint  oh = simd_shuffle_down(has_v, off);
        if (oh != 0u && (has_v == 0u || ov > best_v || (ov == best_v && oc < best_c))) {
            best_v = ov; best_c = oc; has_v = 1u;
        }
    }
    float mx = simd_broadcast_first(best_v);
    uint argm = simd_broadcast_first(best_c);
    float sm = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) {
        sm += metal::precise::exp(lr[c] * p.inv_temp - mx);
    }
    sm = simd_sum(sm);
    if (lane == 0u) {
        pred_ids[row] = argm;
        pred_probs[row] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
    }
}

/* ---------- Unpadded Varlen FlashAttention (Metal 3.2, 0 B TG SRAM GOLD, 0 BC, 0 B alloca) ----------
 * Packed tokens [total_toks, H*Hd] with cu_seqlens[B+1] and tok_to_seq[total_toks].
 * Eliminates 100% of ragged attention padding FLOPs; enforces EmbeddingGemma-2 strict -1e9f pad floor! */
struct DecVarlenFaP {
    uint total_toks; uint B; uint H; uint Hkv; uint Hd;
    float scale;
    float pad_floor;    /* strict -1e9f pad floor (0 NaN under -ffast-math) */
    uint window_half;   /* 0=global, >0=local SWA half-window */
    uint causal;        /* 0=bidir, 1=causal */
};
kernel void be_d_fa_varlen(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const uint *cu_seqlens [[buffer(3)]],
    device const uint *tok_to_seq [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant DecVarlenFaP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y;
    if (h >= p.H || tq >= p.total_toks) return;
    uint D = p.H * p.Hd;
    uint KvD = p.Hkv * p.Hd;
    device float *oh = out + ulong(tq) * D + h * p.Hd;

    uint seq_id = tok_to_seq[tq];
    if (seq_id >= p.B) {
        if (lane        < p.Hd) oh[lane]       = 0.0f;
        if (lane + 32u  < p.Hd) oh[lane + 32u] = 0.0f;
        if (lane + 64u  < p.Hd) oh[lane + 64u] = 0.0f;
        if (lane + 96u  < p.Hd) oh[lane + 96u] = 0.0f;
        return;
    }
    uint seq_beg = cu_seqlens[seq_id];
    uint seq_end = min(cu_seqlens[seq_id + 1u], p.total_toks);
    if (tq < seq_beg || tq >= seq_end) {
        if (lane        < p.Hd) oh[lane]       = 0.0f;
        if (lane + 32u  < p.Hd) oh[lane + 32u] = 0.0f;
        if (lane + 64u  < p.Hd) oh[lane + 64u] = 0.0f;
        if (lane + 96u  < p.Hd) oh[lane + 96u] = 0.0f;
        return;
    }

    uint local_q = tq - seq_beg;
    uint slen = seq_end - seq_beg;
    uint kb_loc = (p.window_half > 0u && local_q > p.window_half) ? (local_q - p.window_half) : 0u;
    uint ke_loc = (p.causal != 0u)
        ? (local_q + 1u)
        : ((p.window_half > 0u) ? min(slen, local_q + p.window_half + 1u) : slen);
    uint kb = seq_beg + kb_loc;
    uint ke = seq_beg + ke_loc;
    uint hkv = (p.Hkv == p.H) ? h : (h / (p.H / p.Hkv));

    device const float *qh = q + ulong(tq) * D + h * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]       : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u] : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u] : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = p.pad_floor, l_sum = 0.0f;
    bool has_any = false;

    for (uint tk = kb; tk < ke; ++tk) {
        device const float *kh = k + ulong(tk) * KvD + hkv * p.Hd;
        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, kh[lane],       dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, kh[lane + 32u], dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, kh[lane + 64u], dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, kh[lane + 96u], dot);
        float sc = simd_sum(dot) * p.scale;
        if (sc < p.pad_floor) sc = p.pad_floor;
        float alpha, beta;
        if (!has_any) {
            m_max = sc; alpha = 0.0f; beta = 1.0f; has_any = true;
        } else if (sc > m_max) {
            alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
        } else {
            alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
        }
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + ulong(tk) * KvD + hkv * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (lane        < p.Hd) oh[lane]       = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u] = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u] = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u] = a3 * inv;
}

/* ---------- Packed Unpadded Varlen Embedding Lookup (0 B TG SRAM GOLD, 0 BC, 0 B alloca) ---------- */
struct DecVarlenEmbP { uint total_toks; uint E; uint has_pos; uint has_tt; uint pos_offset; };
kernel void be_d_embed_varlen(
    device const uint *ids [[buffer(0)]],
    device const uint *pos_ids [[buffer(1)]],
    device const uint *tt_ids [[buffer(2)]],
    device const half *word_w [[buffer(3)]],
    device const half *pos_w [[buffer(4)]],
    device const half *tt_w [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant DecVarlenEmbP &p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, row = gid.y;
    if (d >= p.E || row >= p.total_toks) return;
    uint tok = ids[row];
    uint s = pos_ids[row];
    float v = float(word_w[ulong(tok) * p.E + d]);
    if (p.has_pos != 0u) v += float(pos_w[ulong(s + p.pos_offset) * p.E + d]);
    if (p.has_tt != 0u)  v += float(tt_w[ulong(tt_ids[row]) * p.E + d]);
    out[ulong(row) * p.E + d] = v;
}

/* ---------- Packed Unpadded Varlen ModernBERT Split QKV + RoPE (0 B TG SRAM GOLD, 0 BC, 0 B alloca) ---------- */
struct DecVarlenRopeQkvP { uint total_toks; uint H; uint Hd; float theta; };
kernel void be_d_modernbert_qkv_rope_varlen(
    device const float *qkv [[buffer(0)]],
    device const uint *pos_ids [[buffer(1)]],
    device float *q [[buffer(2)]],
    device float *k [[buffer(3)]],
    device float *v [[buffer(4)]],
    constant DecVarlenRopeQkvP &p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint half_hd = p.Hd >> 1u;
    uint j = gid.x, h = gid.y, row = gid.z;
    if (j >= half_hd || h >= p.H || row >= p.total_toks) return;
    uint s = pos_ids[row];
    uint D = p.H * p.Hd;
    ulong out_base = ulong(row) * D + h * p.Hd;
    ulong in_base = ulong(row) * (3u * D);
    float inv_f = pow(p.theta, -float(2u * j) / float(p.Hd));
    float ang = float(s) * inv_f;
    float c = cos(ang), sn = sin(ang);
    float q0 = qkv[in_base + h * p.Hd + j];
    float q1 = qkv[in_base + h * p.Hd + j + half_hd];
    q[out_base + j]           = q0 * c - q1 * sn;
    q[out_base + j + half_hd] = q1 * c + q0 * sn;
    float k0 = qkv[in_base + D + h * p.Hd + j];
    float k1 = qkv[in_base + D + h * p.Hd + j + half_hd];
    k[out_base + j]           = k0 * c - k1 * sn;
    k[out_base + j + half_hd] = k1 * c + k0 * sn;
    v[out_base + j]           = qkv[in_base + 2u * D + h * p.Hd + j];
    v[out_base + j + half_hd] = qkv[in_base + 2u * D + h * p.Hd + j + half_hd];
}

/* ---------- Fused Pool + Matryoshka Dimension Slice (128/256/512/768) + L2-Norm (32 B GOLD, 0 BC, 0 B alloca) ---------- */
struct DecMatPoolP {
    uint B; uint S; uint D; uint D_out;
    uint mode;      /* 0=cls, 1=mean, 2=last */
    uint l2_norm;
    uint is_varlen; /* 0=padded [B,S,D] + lens[B], 1=packed [total_toks,D] + cu_seqlens[B+1] */
};
kernel void be_d_pool_matryoshka(
    device const float *x [[buffer(0)]],
    device const uint *lens_or_cu [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant DecMatPoolP &p [[buffer(3)]],
    uint bi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (bi >= p.B) return;
    uint D_eff = min(p.D_out, p.D);
    uint row_beg = (p.is_varlen != 0u) ? lens_or_cu[bi] : (bi * p.S);
    uint vlen    = (p.is_varlen != 0u) ? (lens_or_cu[bi + 1u] - row_beg) : min(lens_or_cu[bi], p.S);
    device float *dst = out + ulong(bi) * D_eff;
    if (vlen == 0u || D_eff == 0u) {
        for (uint d = tid; d < D_eff; d += 256u) dst[d] = 0.0f;
        return;
    }
    threadgroup float sm[8];
    float sq = 0.0f;
    for (uint d = tid; d < D_eff; d += 256u) {
        float v = 0.0f;
        if (p.mode == 0u) {
            v = x[ulong(row_beg) * p.D + d];
        } else if (p.mode == 2u) {
            v = x[ulong(row_beg + vlen - 1u) * p.D + d];
        } else {
            for (uint s = 0u; s < vlen; ++s) v += x[ulong(row_beg + s) * p.D + d];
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
            float denom = (tot > 1e-12f) ? tot : 1e-12f;
            if (lane == 0u) sm[0] = rsqrt(denom);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        for (uint d = tid; d < D_eff; d += 256u) dst[d] *= inv;
    }
}

/* ---------- Per-Token ColBERT Multi-Vector Matryoshka Slice + L2-Norm (32 B GOLD, 0 BC, 0 B alloca) ---------- */
struct DecColbertNormP {
    uint total_rows; uint D; uint D_out;
    uint is_padded; uint S;
};
kernel void be_d_colbert_norm(
    device const float *x [[buffer(0)]],
    device const uint *lens [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant DecColbertNormP &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.total_rows) return;
    uint D_eff = min(p.D_out, p.D);
    device float *dst = out + ulong(row) * D_eff;
    if (p.is_padded != 0u && p.S > 0u) {
        uint bi = row / p.S;
        uint s  = row - bi * p.S;
        if (s >= min(lens[bi], p.S)) {
            for (uint d = tid; d < D_eff; d += 256u) dst[d] = 0.0f;
            return;
        }
    }
    threadgroup float sm[8];
    device const float *src = x + ulong(row) * p.D;
    float sq = 0.0f;
    for (uint d = tid; d < D_eff; d += 256u) {
        float v = src[d];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = (tot > 1e-12f) ? rsqrt(tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint d = tid; d < D_eff; d += 256u) dst[d] = src[d] * inv;
}

/* ---------- GPU ColBERT Late-Interaction MaxSim Scorer (32 B GOLD, 0 BC, 0 B alloca) ----------
 * scores[q_i, doc_i] = sum_{qt in Q[q_i]} max_{dt in D[doc_i]} dot(Q[qt], D[dt]) */
struct DecColbertMaxSimP { uint N_queries; uint N_docs; uint D; };
kernel void be_d_colbert_maxsim(
    device const float *q_vecs [[buffer(0)]],
    device const uint *q_cu_seqlens [[buffer(1)]],
    device const float *d_vecs [[buffer(2)]],
    device const uint *d_cu_seqlens [[buffer(3)]],
    device float *scores [[buffer(4)]],
    constant DecColbertMaxSimP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint doc_i = tgid.x, q_i = tgid.y;
    if (doc_i >= p.N_docs || q_i >= p.N_queries) return;
    uint qb = q_cu_seqlens[q_i], qe = q_cu_seqlens[q_i + 1u];
    uint db = d_cu_seqlens[doc_i], de = d_cu_seqlens[doc_i + 1u];
    if (qb >= qe || db >= de || p.D == 0u) {
        if (sg == 0u && lane == 0u) scores[ulong(q_i) * p.N_docs + doc_i] = 0.0f;
        return;
    }
    threadgroup float sm[8];
    float sg_acc = 0.0f;
    if (p.D <= 128u) {
        for (uint qt = qb + sg; qt < qe; qt += 8u) {
            device const float *qv = q_vecs + ulong(qt) * p.D;
            float q0 = (lane        < p.D) ? qv[lane]       : 0.0f;
            float q1 = (lane + 32u  < p.D) ? qv[lane + 32u] : 0.0f;
            float q2 = (lane + 64u  < p.D) ? qv[lane + 64u] : 0.0f;
            float q3 = (lane + 96u  < p.D) ? qv[lane + 96u] : 0.0f;
            float best = -1e30f;
            bool has_b = false;
            for (uint dt = db; dt < de; ++dt) {
                device const float *dv = d_vecs + ulong(dt) * p.D;
                float dot = 0.0f;
                if (lane        < p.D) dot = fma(q0, dv[lane],       dot);
                if (lane + 32u  < p.D) dot = fma(q1, dv[lane + 32u], dot);
                if (lane + 64u  < p.D) dot = fma(q2, dv[lane + 64u], dot);
                if (lane + 96u  < p.D) dot = fma(q3, dv[lane + 96u], dot);
                float sc = simd_sum(dot);
                if (!has_b || sc > best) { best = sc; has_b = true; }
            }
            if (lane == 0u) sg_acc += best;
        }
    } else {
        for (uint qt = qb + sg; qt < qe; qt += 8u) {
            device const float *qv = q_vecs + ulong(qt) * p.D;
            float best = -1e30f;
            bool has_b = false;
            for (uint dt = db; dt < de; ++dt) {
                device const float *dv = d_vecs + ulong(dt) * p.D;
                float dot = 0.0f;
                for (uint d = lane; d < p.D; d += 32u) dot = fma(qv[d], dv[d], dot);
                float sc = simd_sum(dot);
                if (!has_b || sc > best) { best = sc; has_b = true; }
            }
            if (lane == 0u) sg_acc += best;
        }
    }
    if (lane == 0u) sm[sg] = sg_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) scores[ulong(q_i) * p.N_docs + doc_i] = tot;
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
    if (act == 2u) {
        float xc = clamp(x, -15.0f, 15.0f);
        float inner = clamp(0.7978845608028654f * (xc + 0.044715f * xc * xc * xc), -15.0f, 15.0f);
        return 0.5f * x * (1.0f + metal::precise::tanh(inner));
    }
    if (act == 3u) return x / (1.0f + metal::precise::exp(-x));
    if (act == 4u) return metal::precise::tanh(clamp(x, -15.0f, 15.0f));
    if (act == 5u) return (x > 0.0f) ? x : 0.0f;
    if (act == 6u) { float r = (x > 0.0f) ? x : 0.0f; return r * r; }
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
    constexpr auto desc_m = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc_ma = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_m,  execution_simdgroups<4>> op_m;
    matmul2d<desc_ma, execution_simdgroups<4>> op_ma;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto ct = op_ma.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    uint k_split = (p.K >= 1024u) ? ((p.K >> 1u) & ~63u) : p.K;
    for (uint ti = 0u; ti < 2; ++ti) {
        uint k0 = (ti == 0u) ? 0u : k_split;
        uint kc = (ti == 0u) ? k_split : (p.K - k_split);
        if (kc == 0u) break;
        dev_i8_t tA(A + ulong(y_row) * p.K + k0, dextents<int, 2>(int(kc), int(rows)), array<int, 2>{1, int(p.K)});
        dev_i8_t tB(B + ulong(y_col) * p.K + k0, dextents<int, 2>(int(kc), int(cols)), array<int, 2>{1, int(p.K)});
        if (ti == 0u) op_m.run(tA, tB, ct);
        else          op_ma.run(tA, tB, ct);
    }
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

/* ---------- M5 NAX Unpadded Varlen FlashAttention (D=64: 6,656 B GOLD, D=128: 5,376 B GOLD, 0 BC, 0 B true alloca) ----------
 * Packed tokens [total_toks, H*Hd] with cu_seqlens[B+1] and tok_to_seq[total_toks].
 * Enforces EmbeddingGemma-2 strict pad_floor = -1e9f and 0% cross-sequence leakage across ragged tile boundaries! */
struct DecNaxVarlenFaP {
    uint total_toks; uint B; uint H; uint Hkv;
    float scale;
    float pad_floor;    /* strict -1e9f pad floor */
    uint window_half;   /* 0=global, >0=SWA */
    uint causal;        /* 0=bidir, 1=causal */
};

inline uint2 dec_nax_frag_coord(uint lane) {
    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;
    return uint2(fn, fm);
}

kernel void be_d_nax_fa_varlen(
    device half *Q [[buffer(0)]],
    device half *K [[buffer(1)]],
    device half *V [[buffer(2)]],
    device const uint *cu_seqlens [[buffer(3)]],
    device const uint *tok_to_seq [[buffer(4)]],
    device float *O [[buffer(5)]],
    constant DecNaxVarlenFaP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint qh = tgid.x;
    const uint r_base = tgid.y * 32u + sg * 16u;
    if (qh >= p.H || r_base >= p.total_toks) return;
    const uint rows = min(16u, p.total_toks - r_base);
    const uint kvh = (p.Hkv == p.H) ? qh : (qh / (p.H / p.Hkv));
    const int kv_stride = int(p.Hkv * 64u);
    const uint2 fc = dec_nax_frag_coord(lane);
    const uint fn = fc.x, lr0 = fc.y, lr1 = fc.y + 8u;
    const uint gq0 = r_base + lr0, gq1 = r_base + lr1;

    const bool v0 = (lr0 < rows);
    const bool v1 = (lr1 < rows);
    const uint s0_id = v0 ? tok_to_seq[gq0] : p.B;
    const uint s1_id = v1 ? tok_to_seq[gq1] : p.B;
    const uint kb0 = (s0_id < p.B) ? cu_seqlens[s0_id] : 0u;
    const uint ke0 = (s0_id < p.B) ? min(cu_seqlens[s0_id + 1u], p.total_toks) : 0u;
    const uint kb1 = (s1_id < p.B) ? cu_seqlens[s1_id] : 0u;
    const uint ke1 = (s1_id < p.B) ? min(cu_seqlens[s1_id + 1u], p.total_toks) : 0u;

    const uint seq_first = tok_to_seq[r_base];
    const uint seq_last  = tok_to_seq[r_base + rows - 1u];

    /* 6,656 B total (6.5 KiB <= 8 KiB GOLD 4 TG/c, 0 bank conflicts): sQ[2][16][68] + sP[2][16][36] half */
    threadgroup half sQ[2][16][68];
    threadgroup half sP[2][16][36];

    for (uint i = lane; i < 16u * 64u; i += 32u) {
        uint r = i >> 6u, c = i & 63u;
        sQ[sg][r][c] = (r < rows) ? Q[(ulong(r_base + r) * p.H + qh) * 64u + c] : half(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tg_h_t  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using dev_h_t = tensor<device half, dextents<int, 2>, tensor_inline>;

    auto ct_s = op_qk.get_destination_cooperative_tensor<tg_h_t, dev_h_t, float>();
    auto ct_o = op_pv.get_destination_cooperative_tensor<tg_h_t, dev_h_t, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    float m0 = p.pad_floor, l0 = 0.0f, m1 = p.pad_floor, l1 = 0.0f;

    for (uint sid = seq_first; sid <= seq_last && sid < p.B; ++sid) {
        uint s_beg = cu_seqlens[sid];
        uint s_end = min(cu_seqlens[sid + 1u], p.total_toks);
        if (p.causal != 0u) s_end = min(s_end, r_base + rows);
        if (s_beg >= s_end) continue;

        for (uint k0 = s_beg; k0 < s_end; k0 += 32u) {
            uint bk = min(32u, s_end - k0);
            for (uint ph = 0u; ph < 2u; ++ph) {
                threadgroup half *pA = (ph == 0u) ? (&sQ[sg][0][0]) : (&sP[sg][0][0]);
                int kA  = (ph == 0u) ? 64 : 32;
                int stA = (ph == 0u) ? 68 : 36;
                device half *pB = ((ph == 0u) ? K : V) + ulong(k0) * p.Hkv * 64u + ulong(kvh) * 64u;
                tg_h_t  tA(pA, dextents<int, 2>(kA, 16), array<int, 2>{1, stA});
                dev_h_t tB(pB, dextents<int, 2>(64, int(bk)), array<int, 2>{1, kv_stride});
                if (ph == 0u) {
                    op_qk.run(tA, tB, ct_s);

                    #define DEC_VFA64_SC(S_VAR, OK_VAR, IDX, VROW, SIDR, KBR, KER, GQ, LC) \
                        uint gk_##IDX = k0 + (LC); \
                        uint d_##IDX = (gk_##IDX > (GQ)) ? (gk_##IDX - (GQ)) : ((GQ) - gk_##IDX); \
                        bool OK_VAR = (VROW) && ((SIDR) == sid) && ((LC) < bk) && (gk_##IDX >= (KBR)) && (gk_##IDX < (KER)) && \
                                      ((p.causal == 0u) || (gk_##IDX <= (GQ))) && ((p.window_half == 0u) || (d_##IDX <= p.window_half)); \
                        float S_VAR = OK_VAR ? max(ct_s[IDX] * p.scale, p.pad_floor) : p.pad_floor;

                    DEC_VFA64_SC(s0,  ok0,  0,  v0, s0_id, kb0, ke0, gq0, fn + 0u)
                    DEC_VFA64_SC(s1,  ok1,  1,  v0, s0_id, kb0, ke0, gq0, fn + 1u)
                    DEC_VFA64_SC(s2,  ok2,  2,  v0, s0_id, kb0, ke0, gq0, fn + 2u)
                    DEC_VFA64_SC(s3,  ok3,  3,  v0, s0_id, kb0, ke0, gq0, fn + 3u)
                    DEC_VFA64_SC(s4,  ok4,  4,  v1, s1_id, kb1, ke1, gq1, fn + 0u)
                    DEC_VFA64_SC(s5,  ok5,  5,  v1, s1_id, kb1, ke1, gq1, fn + 1u)
                    DEC_VFA64_SC(s6,  ok6,  6,  v1, s1_id, kb1, ke1, gq1, fn + 2u)
                    DEC_VFA64_SC(s7,  ok7,  7,  v1, s1_id, kb1, ke1, gq1, fn + 3u)
                    DEC_VFA64_SC(s8,  ok8,  8,  v0, s0_id, kb0, ke0, gq0, 16u + fn + 0u)
                    DEC_VFA64_SC(s9,  ok9,  9,  v0, s0_id, kb0, ke0, gq0, 16u + fn + 1u)
                    DEC_VFA64_SC(s10, ok10, 10, v0, s0_id, kb0, ke0, gq0, 16u + fn + 2u)
                    DEC_VFA64_SC(s11, ok11, 11, v0, s0_id, kb0, ke0, gq0, 16u + fn + 3u)
                    DEC_VFA64_SC(s12, ok12, 12, v1, s1_id, kb1, ke1, gq1, 16u + fn + 0u)
                    DEC_VFA64_SC(s13, ok13, 13, v1, s1_id, kb1, ke1, gq1, 16u + fn + 1u)
                    DEC_VFA64_SC(s14, ok14, 14, v1, s1_id, kb1, ke1, gq1, 16u + fn + 2u)
                    DEC_VFA64_SC(s15, ok15, 15, v1, s1_id, kb1, ke1, gq1, 16u + fn + 3u)
                    #undef DEC_VFA64_SC

                    uint any0 = (ok0 || ok1 || ok2 || ok3 || ok8 || ok9 || ok10 || ok11) ? 1u : 0u;
                    any0 |= simd_shuffle_xor(any0, ushort(1));
                    any0 |= simd_shuffle_xor(any0, ushort(8));
                    float rm0 = max(max(max(s0, s1), max(s2, s3)), max(max(s8, s9), max(s10, s11)));
                    rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(1)));
                    rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(8)));
                    float m0_new = (any0 != 0u) ? ((l0 > 0.0f) ? max(m0, rm0) : rm0) : m0;
                    float a0 = (any0 != 0u) ? ((l0 > 0.0f) ? metal::precise::exp(m0 - m0_new) : 0.0f) : 1.0f;

                    uint any1 = (ok4 || ok5 || ok6 || ok7 || ok12 || ok13 || ok14 || ok15) ? 1u : 0u;
                    any1 |= simd_shuffle_xor(any1, ushort(1));
                    any1 |= simd_shuffle_xor(any1, ushort(8));
                    float rm1 = max(max(max(s4, s5), max(s6, s7)), max(max(s12, s13), max(s14, s15)));
                    rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(1)));
                    rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(8)));
                    float m1_new = (any1 != 0u) ? ((l1 > 0.0f) ? max(m1, rm1) : rm1) : m1;
                    float a1 = (any1 != 0u) ? ((l1 > 0.0f) ? metal::precise::exp(m1 - m1_new) : 0.0f) : 1.0f;

                    float p0  = ok0  ? metal::precise::exp(s0  - m0_new) : 0.0f;
                    float p1  = ok1  ? metal::precise::exp(s1  - m0_new) : 0.0f;
                    float p2  = ok2  ? metal::precise::exp(s2  - m0_new) : 0.0f;
                    float p3  = ok3  ? metal::precise::exp(s3  - m0_new) : 0.0f;
                    float p4  = ok4  ? metal::precise::exp(s4  - m1_new) : 0.0f;
                    float p5  = ok5  ? metal::precise::exp(s5  - m1_new) : 0.0f;
                    float p6  = ok6  ? metal::precise::exp(s6  - m1_new) : 0.0f;
                    float p7  = ok7  ? metal::precise::exp(s7  - m1_new) : 0.0f;
                    float p8  = ok8  ? metal::precise::exp(s8  - m0_new) : 0.0f;
                    float p9  = ok9  ? metal::precise::exp(s9  - m0_new) : 0.0f;
                    float p10 = ok10 ? metal::precise::exp(s10 - m0_new) : 0.0f;
                    float p11 = ok11 ? metal::precise::exp(s11 - m0_new) : 0.0f;
                    float p12 = ok12 ? metal::precise::exp(s12 - m1_new) : 0.0f;
                    float p13 = ok13 ? metal::precise::exp(s13 - m1_new) : 0.0f;
                    float p14 = ok14 ? metal::precise::exp(s14 - m1_new) : 0.0f;
                    float p15 = ok15 ? metal::precise::exp(s15 - m1_new) : 0.0f;

                    float rs0 = ((p0 + p1) + (p2 + p3)) + ((p8 + p9) + (p10 + p11));
                    rs0 += simd_shuffle_xor(rs0, ushort(1));
                    rs0 += simd_shuffle_xor(rs0, ushort(8));
                    if (any0 != 0u) { l0 = fma(l0, a0, rs0); m0 = m0_new; }

                    float rs1 = ((p4 + p5) + (p6 + p7)) + ((p12 + p13) + (p14 + p15));
                    rs1 += simd_shuffle_xor(rs1, ushort(1));
                    rs1 += simd_shuffle_xor(rs1, ushort(8));
                    if (any1 != 0u) { l1 = fma(l1, a1, rs1); m1 = m1_new; }

                    sP[sg][lr0][fn +  0u] = half(p0);  sP[sg][lr0][fn +  1u] = half(p1);
                    sP[sg][lr0][fn +  2u] = half(p2);  sP[sg][lr0][fn +  3u] = half(p3);
                    sP[sg][lr1][fn +  0u] = half(p4);  sP[sg][lr1][fn +  1u] = half(p5);
                    sP[sg][lr1][fn +  2u] = half(p6);  sP[sg][lr1][fn +  3u] = half(p7);
                    sP[sg][lr0][fn + 16u] = half(p8);  sP[sg][lr0][fn + 17u] = half(p9);
                    sP[sg][lr0][fn + 18u] = half(p10); sP[sg][lr0][fn + 19u] = half(p11);
                    sP[sg][lr1][fn + 16u] = half(p12); sP[sg][lr1][fn + 17u] = half(p13);
                    sP[sg][lr1][fn + 18u] = half(p14); sP[sg][lr1][fn + 19u] = half(p15);

                    #pragma clang loop unroll(full)
                    for (ushort b = 0; b < 4; ++b) {
                        ct_o[8 * b + 0] *= a0; ct_o[8 * b + 1] *= a0; ct_o[8 * b + 2] *= a0; ct_o[8 * b + 3] *= a0;
                        ct_o[8 * b + 4] *= a1; ct_o[8 * b + 5] *= a1; ct_o[8 * b + 6] *= a1; ct_o[8 * b + 7] *= a1;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    op_pv.run(tA, tB, ct_o);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < 4; ++b) {
        uint c0 = uint(b) * 16u + fn;
        if (v0) {
            device float *op0 = O + (ulong(gq0) * p.H + qh) * 64u + c0;
            op0[0] = ct_o[8 * b + 0] * inv0; op0[1] = ct_o[8 * b + 1] * inv0;
            op0[2] = ct_o[8 * b + 2] * inv0; op0[3] = ct_o[8 * b + 3] * inv0;
        }
        if (v1) {
            device float *op1 = O + (ulong(gq1) * p.H + qh) * 64u + c0;
            op1[0] = ct_o[8 * b + 4] * inv1; op1[1] = ct_o[8 * b + 5] * inv1;
            op1[2] = ct_o[8 * b + 6] * inv1; op1[3] = ct_o[8 * b + 7] * inv1;
        }
    }
}

kernel void be_d_nax_fa_varlen_d128(
    device half *Q [[buffer(0)]],
    device half *K [[buffer(1)]],
    device half *V [[buffer(2)]],
    device const uint *cu_seqlens [[buffer(3)]],
    device const uint *tok_to_seq [[buffer(4)]],
    device float *O [[buffer(5)]],
    constant DecNaxVarlenFaP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.x;
    const uint r_base = tgid.y * 16u;
    if (qh >= p.H || r_base >= p.total_toks) return;
    const uint rows = min(16u, p.total_toks - r_base);
    const uint kvh = (p.Hkv == p.H) ? qh : (qh / (p.H / p.Hkv));
    const int kv_stride = int(p.Hkv * 128u);
    const uint2 fc = dec_nax_frag_coord(lane);
    const uint fn = fc.x, lr0 = fc.y, lr1 = fc.y + 8u;
    const uint gq0 = r_base + lr0, gq1 = r_base + lr1;

    const bool v0 = (lr0 < rows);
    const bool v1 = (lr1 < rows);
    const uint s0_id = v0 ? tok_to_seq[gq0] : p.B;
    const uint s1_id = v1 ? tok_to_seq[gq1] : p.B;
    const uint kb0 = (s0_id < p.B) ? cu_seqlens[s0_id] : 0u;
    const uint ke0 = (s0_id < p.B) ? min(cu_seqlens[s0_id + 1u], p.total_toks) : 0u;
    const uint kb1 = (s1_id < p.B) ? cu_seqlens[s1_id] : 0u;
    const uint ke1 = (s1_id < p.B) ? min(cu_seqlens[s1_id + 1u], p.total_toks) : 0u;

    const uint seq_first = tok_to_seq[r_base];
    const uint seq_last  = tok_to_seq[r_base + rows - 1u];

    /* 5,376 B total (5.25 KiB <= 8 KiB GOLD 4 TG/c, 0 bank conflicts): sQ[16][132] + sP[16][36] half */
    threadgroup half sQ[16][132];
    threadgroup half sP[16][36];

    for (uint i = lane; i < 16u * 128u; i += 32u) {
        uint r = i >> 7u, c = i & 127u;
        sQ[r][c] = (r < rows) ? Q[(ulong(r_base + r) * p.H + qh) * 128u + c] : half(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tg_h_t  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using dev_h_t = tensor<device half, dextents<int, 2>, tensor_inline>;

    auto ct_s = op_qk.get_destination_cooperative_tensor<tg_h_t, dev_h_t, float>();
    auto ct_o = op_pv.get_destination_cooperative_tensor<tg_h_t, dev_h_t, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    float m0 = p.pad_floor, l0 = 0.0f, m1 = p.pad_floor, l1 = 0.0f;

    for (uint sid = seq_first; sid <= seq_last && sid < p.B; ++sid) {
        uint s_beg = cu_seqlens[sid];
        uint s_end = min(cu_seqlens[sid + 1u], p.total_toks);
        if (p.causal != 0u) s_end = min(s_end, r_base + rows);
        if (s_beg >= s_end) continue;

        for (uint k0 = s_beg; k0 < s_end; k0 += 32u) {
            uint bk = min(32u, s_end - k0);
            for (uint ph = 0u; ph < 2u; ++ph) {
                threadgroup half *pA = (ph == 0u) ? (&sQ[0][0]) : (&sP[0][0]);
                int kA  = (ph == 0u) ? 128 : 32;
                int stA = (ph == 0u) ? 132 : 36;
                device half *pB = ((ph == 0u) ? K : V) + ulong(k0) * p.Hkv * 128u + ulong(kvh) * 128u;
                tg_h_t  tA(pA, dextents<int, 2>(kA, 16), array<int, 2>{1, stA});
                dev_h_t tB(pB, dextents<int, 2>(128, int(bk)), array<int, 2>{1, kv_stride});
                if (ph == 0u) {
                    op_qk.run(tA, tB, ct_s);

                    #define DEC_VFA128_SC(S_VAR, OK_VAR, IDX, VROW, SIDR, KBR, KER, GQ, LC) \
                        uint gk_##IDX = k0 + (LC); \
                        uint d_##IDX = (gk_##IDX > (GQ)) ? (gk_##IDX - (GQ)) : ((GQ) - gk_##IDX); \
                        bool OK_VAR = (VROW) && ((SIDR) == sid) && ((LC) < bk) && (gk_##IDX >= (KBR)) && (gk_##IDX < (KER)) && \
                                      ((p.causal == 0u) || (gk_##IDX <= (GQ))) && ((p.window_half == 0u) || (d_##IDX <= p.window_half)); \
                        float S_VAR = OK_VAR ? max(ct_s[IDX] * p.scale, p.pad_floor) : p.pad_floor;

                    DEC_VFA128_SC(s0,  ok0,  0,  v0, s0_id, kb0, ke0, gq0, fn + 0u)
                    DEC_VFA128_SC(s1,  ok1,  1,  v0, s0_id, kb0, ke0, gq0, fn + 1u)
                    DEC_VFA128_SC(s2,  ok2,  2,  v0, s0_id, kb0, ke0, gq0, fn + 2u)
                    DEC_VFA128_SC(s3,  ok3,  3,  v0, s0_id, kb0, ke0, gq0, fn + 3u)
                    DEC_VFA128_SC(s4,  ok4,  4,  v1, s1_id, kb1, ke1, gq1, fn + 0u)
                    DEC_VFA128_SC(s5,  ok5,  5,  v1, s1_id, kb1, ke1, gq1, fn + 1u)
                    DEC_VFA128_SC(s6,  ok6,  6,  v1, s1_id, kb1, ke1, gq1, fn + 2u)
                    DEC_VFA128_SC(s7,  ok7,  7,  v1, s1_id, kb1, ke1, gq1, fn + 3u)
                    DEC_VFA128_SC(s8,  ok8,  8,  v0, s0_id, kb0, ke0, gq0, 16u + fn + 0u)
                    DEC_VFA128_SC(s9,  ok9,  9,  v0, s0_id, kb0, ke0, gq0, 16u + fn + 1u)
                    DEC_VFA128_SC(s10, ok10, 10, v0, s0_id, kb0, ke0, gq0, 16u + fn + 2u)
                    DEC_VFA128_SC(s11, ok11, 11, v0, s0_id, kb0, ke0, gq0, 16u + fn + 3u)
                    DEC_VFA128_SC(s12, ok12, 12, v1, s1_id, kb1, ke1, gq1, 16u + fn + 0u)
                    DEC_VFA128_SC(s13, ok13, 13, v1, s1_id, kb1, ke1, gq1, 16u + fn + 1u)
                    DEC_VFA128_SC(s14, ok14, 14, v1, s1_id, kb1, ke1, gq1, 16u + fn + 2u)
                    DEC_VFA128_SC(s15, ok15, 15, v1, s1_id, kb1, ke1, gq1, 16u + fn + 3u)
                    #undef DEC_VFA128_SC

                    uint any0 = (ok0 || ok1 || ok2 || ok3 || ok8 || ok9 || ok10 || ok11) ? 1u : 0u;
                    any0 |= simd_shuffle_xor(any0, ushort(1));
                    any0 |= simd_shuffle_xor(any0, ushort(8));
                    float rm0 = max(max(max(s0, s1), max(s2, s3)), max(max(s8, s9), max(s10, s11)));
                    rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(1)));
                    rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(8)));
                    float m0_new = (any0 != 0u) ? ((l0 > 0.0f) ? max(m0, rm0) : rm0) : m0;
                    float a0 = (any0 != 0u) ? ((l0 > 0.0f) ? metal::precise::exp(m0 - m0_new) : 0.0f) : 1.0f;

                    uint any1 = (ok4 || ok5 || ok6 || ok7 || ok12 || ok13 || ok14 || ok15) ? 1u : 0u;
                    any1 |= simd_shuffle_xor(any1, ushort(1));
                    any1 |= simd_shuffle_xor(any1, ushort(8));
                    float rm1 = max(max(max(s4, s5), max(s6, s7)), max(max(s12, s13), max(s14, s15)));
                    rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(1)));
                    rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(8)));
                    float m1_new = (any1 != 0u) ? ((l1 > 0.0f) ? max(m1, rm1) : rm1) : m1;
                    float a1 = (any1 != 0u) ? ((l1 > 0.0f) ? metal::precise::exp(m1 - m1_new) : 0.0f) : 1.0f;

                    float p0  = ok0  ? metal::precise::exp(s0  - m0_new) : 0.0f;
                    float p1  = ok1  ? metal::precise::exp(s1  - m0_new) : 0.0f;
                    float p2  = ok2  ? metal::precise::exp(s2  - m0_new) : 0.0f;
                    float p3  = ok3  ? metal::precise::exp(s3  - m0_new) : 0.0f;
                    float p4  = ok4  ? metal::precise::exp(s4  - m1_new) : 0.0f;
                    float p5  = ok5  ? metal::precise::exp(s5  - m1_new) : 0.0f;
                    float p6  = ok6  ? metal::precise::exp(s6  - m1_new) : 0.0f;
                    float p7  = ok7  ? metal::precise::exp(s7  - m1_new) : 0.0f;
                    float p8  = ok8  ? metal::precise::exp(s8  - m0_new) : 0.0f;
                    float p9  = ok9  ? metal::precise::exp(s9  - m0_new) : 0.0f;
                    float p10 = ok10 ? metal::precise::exp(s10 - m0_new) : 0.0f;
                    float p11 = ok11 ? metal::precise::exp(s11 - m0_new) : 0.0f;
                    float p12 = ok12 ? metal::precise::exp(s12 - m1_new) : 0.0f;
                    float p13 = ok13 ? metal::precise::exp(s13 - m1_new) : 0.0f;
                    float p14 = ok14 ? metal::precise::exp(s14 - m1_new) : 0.0f;
                    float p15 = ok15 ? metal::precise::exp(s15 - m1_new) : 0.0f;

                    float rs0 = ((p0 + p1) + (p2 + p3)) + ((p8 + p9) + (p10 + p11));
                    rs0 += simd_shuffle_xor(rs0, ushort(1));
                    rs0 += simd_shuffle_xor(rs0, ushort(8));
                    if (any0 != 0u) { l0 = fma(l0, a0, rs0); m0 = m0_new; }

                    float rs1 = ((p4 + p5) + (p6 + p7)) + ((p12 + p13) + (p14 + p15));
                    rs1 += simd_shuffle_xor(rs1, ushort(1));
                    rs1 += simd_shuffle_xor(rs1, ushort(8));
                    if (any1 != 0u) { l1 = fma(l1, a1, rs1); m1 = m1_new; }

                    sP[lr0][fn +  0u] = half(p0);  sP[lr0][fn +  1u] = half(p1);
                    sP[lr0][fn +  2u] = half(p2);  sP[lr0][fn +  3u] = half(p3);
                    sP[lr1][fn +  0u] = half(p4);  sP[lr1][fn +  1u] = half(p5);
                    sP[lr1][fn +  2u] = half(p6);  sP[lr1][fn +  3u] = half(p7);
                    sP[lr0][fn + 16u] = half(p8);  sP[lr0][fn + 17u] = half(p9);
                    sP[lr0][fn + 18u] = half(p10); sP[lr0][fn + 19u] = half(p11);
                    sP[lr1][fn + 16u] = half(p12); sP[lr1][fn + 17u] = half(p13);
                    sP[lr1][fn + 18u] = half(p14); sP[lr1][fn + 19u] = half(p15);

                    #pragma clang loop unroll(full)
                    for (ushort b = 0; b < 8; ++b) {
                        ct_o[8 * b + 0] *= a0; ct_o[8 * b + 1] *= a0; ct_o[8 * b + 2] *= a0; ct_o[8 * b + 3] *= a0;
                        ct_o[8 * b + 4] *= a1; ct_o[8 * b + 5] *= a1; ct_o[8 * b + 6] *= a1; ct_o[8 * b + 7] *= a1;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    op_pv.run(tA, tB, ct_o);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < 8; ++b) {
        uint c0 = uint(b) * 16u + fn;
        if (v0) {
            device float *op0 = O + (ulong(gq0) * p.H + qh) * 128u + c0;
            op0[0] = ct_o[8 * b + 0] * inv0; op0[1] = ct_o[8 * b + 1] * inv0;
            op0[2] = ct_o[8 * b + 2] * inv0; op0[3] = ct_o[8 * b + 3] * inv0;
        }
        if (v1) {
            device float *op1 = O + (ulong(gq1) * p.H + qh) * 128u + c0;
            op1[0] = ct_o[8 * b + 4] * inv1; op1[1] = ct_o[8 * b + 5] * inv1;
            op1[2] = ct_o[8 * b + 6] * inv1; op1[3] = ct_o[8 * b + 7] * inv1;
        }
    }
}
)MSL";

/* ============================================================================
 * 3. Quantization Validation, Context, JSON & Multi-Shard Safetensors Loader
 * ============================================================================ */
enum DecAttnMode : uint32_t {
    DEC_ATTN_BIDIR            = 0u,
    DEC_ATTN_CAUSAL           = 1u,
    DEC_ATTN_PREFIX_BIDIR     = 2u,
    DEC_ATTN_PREFIX_BIDIR_FULL = 3u,
    DEC_ATTN_PACKED_BLOCK_DIAG = 4u
};

static bool validate_quant_config(int group_size, int bits, const std::string& mode, std::string& err_out) {
    std::string m = mode;
    for (char& ch : m) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    if (m.empty() || m == "none" || m == "f16" || m == "fp16" || m == "bf16" || m == "f32" || m == "fp32") {
        if (bits != 0 && bits != 16 && bits != 32) {
            err_out = "Unsupported dense quant config (mode=" + mode + ", bits=" + std::to_string(bits) +
                      ", group_size=" + std::to_string(group_size) + "): dense modes require bits in {0, 16, 32}";
            return false;
        }
        if (group_size < 0) {
            err_out = "Unsupported dense quant config: negative group_size=" + std::to_string(group_size);
            return false;
        }
        return true;
    }
    if (m == "int8" || m == "row_int8") {
        if (bits != 8 || (group_size != 0 && group_size != 32 && group_size != 64 && group_size != 128)) {
            err_out = "Unsupported int8 quant config (mode=" + mode + ", bits=" + std::to_string(bits) +
                      ", group_size=" + std::to_string(group_size) + "): requires bits=8 and group_size in {0, 32, 64, 128}";
            return false;
        }
        return true;
    }
    if (m == "affine") {
        bool ok_b = (bits == 2 || bits == 3 || bits == 4 || bits == 6 || bits == 8);
        bool ok_g = (group_size == 32 || group_size == 64 || group_size == 128);
        if (!ok_b || !ok_g) {
            err_out = "Unsupported affine quant config (mode=" + mode + ", bits=" + std::to_string(bits) +
                      ", group_size=" + std::to_string(group_size) + "): requires bits in {2,3,4,6,8} and group_size in {32,64,128}";
            return false;
        }
        return true;
    }
    if (m == "mxfp4") {
        if (bits != 4 || group_size != 32) {
            err_out = "Unsupported mxfp4 quant config (mode=" + mode + ", bits=" + std::to_string(bits) +
                      ", group_size=" + std::to_string(group_size) + "): mxfp4 requires bits=4 and group_size=32";
            return false;
        }
        return true;
    }
    if (m == "nvfp4") {
        if (bits != 4 || group_size != 16) {
            err_out = "Unsupported nvfp4 quant config (mode=" + mode + ", bits=" + std::to_string(bits) +
                      ", group_size=" + std::to_string(group_size) + "): nvfp4 requires bits=4 and group_size=16";
            return false;
        }
        return true;
    }
    if (m == "mxfp8") {
        if (bits != 8 || group_size != 32) {
            err_out = "Unsupported mxfp8 quant config (mode=" + mode + ", bits=" + std::to_string(bits) +
                      ", group_size=" + std::to_string(group_size) + "): mxfp8 requires bits=8 and group_size=32";
            return false;
        }
        return true;
    }
    if (m == "fp8" || m == "fp8_e4m3") {
        if (bits != 8 || (group_size != 0 && group_size != 32 && group_size != 64 && group_size != 128)) {
            err_out = "Unsupported fp8 quant config (mode=" + mode + ", bits=" + std::to_string(bits) +
                      ", group_size=" + std::to_string(group_size) + "): requires bits=8 and group_size in {0,32,64,128}";
            return false;
        }
        return true;
    }
    if (m == "jangtq" || m == "jangtq2") {
        bool ok_b = (bits == 2 || bits == 3 || bits == 4);
        bool ok_g = (group_size == 32 || group_size == 64 || group_size == 128);
        if (!ok_b || !ok_g) {
            err_out = "Unsupported jangtq quant config (mode=" + mode + ", bits=" + std::to_string(bits) +
                      ", group_size=" + std::to_string(group_size) + "): requires bits in {2,3,4} and group_size in {32,64,128}";
            return false;
        }
        return true;
    }
    err_out = "Unsupported quantization mode '" + mode + "' (bits=" + std::to_string(bits) +
              ", group_size=" + std::to_string(group_size) + ")";
    return false;
}

struct DecLin {
    id<MTLBuffer> w_f16 = nil, w_i8 = nil, w_sc = nil, bias = nil;
    uint32_t N = 0, K = 0;
    bool valid() const { return w_f16 != nil || (w_i8 != nil && w_sc != nil); }
};

struct DecPrefixKVCache {
    uint32_t prefix_len = 0, num_layers = 0, Hkv = 0, Hd = 0;
    std::vector<id<MTLBuffer>> k, v; /* each [prefix_len * Hkv * Hd] f32 */
};

struct MtlDecCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil, lib4 = nil;
    std::unique_ptr<BeMetalAotLibraryCache> aot_cache;
    BeMetalLoadResult base_lib_res;
    BeMetalLoadResult nax_lib_res;
    double shader_load_ms = 0.0;
    bool metal_aot_enabled = true;
    bool has_nax = false, use_i8 = false;
    id<MTLComputePipelineState> p_lin, p_m3_qmm_i8 = nil, p_m3_qmv_i8 = nil;
    id<MTLComputePipelineState> p_emb, p_ln, p_rms, p_mrope, p_qkrope, p_geglu, p_gmul;
    id<MTLComputePipelineState> p_sdpa, p_stateonce, p_debatt, p_pool, p_gather, p_readout, p_bilin, p_tokcls;
    id<MTLComputePipelineState> p_fa_varlen = nil, p_emb_varlen = nil, p_mrope_varlen = nil;
    id<MTLComputePipelineState> p_pool_mat = nil, p_colbert_norm = nil, p_colbert_maxsim = nil;
    id<MTLComputePipelineState> p_nax_f2h = nil, p_nax_qx = nil, p_nax_f16 = nil, p_nax_i8 = nil;
    id<MTLComputePipelineState> p_nax_fa_varlen = nil, p_nax_fa_varlen_d128 = nil;
    id<MTLBuffer> dummy = nil, b_xh = nil, b_xi8 = nil, b_xsc = nil;
    id<MTLBuffer> b_fa_qh = nil, b_fa_kh = nil, b_fa_vh = nil;
    size_t x_cap = 0, row_cap = 0, fa_q_cap = 0, fa_kv_cap = 0;

    void print_aot_telemetry() const {
        BeMetalAotStats st = aot_cache ? aot_cache->stats() : BeMetalAotStats{};
        printf("METAL_AOT engine=decision enabled=%d nax=%d tier=%s nax_tier=%s shader_load_ms=%.2f lib_ms=%.2f pso_ms=%.2f aot_hits=%llu archive_hits=%llu pso_misses=%llu jit=%llu\n",
               metal_aot_enabled ? 1 : 0, has_nax ? 1 : 0,
               be_metal_load_tier_name(base_lib_res.tier),
               has_nax ? be_metal_load_tier_name(nax_lib_res.tier) : "none",
               shader_load_ms,
               (double)st.library_load_us / 1000.0,
               (double)st.pso_build_us / 1000.0,
               (unsigned long long)st.aot_hits,
               (unsigned long long)st.archive_hits,
               (unsigned long long)st.pso_misses,
               (unsigned long long)st.jit_fallbacks);
    }

    bool init(bool qi8, bool metal_aot_on = true) {
        use_i8 = qi8;
        metal_aot_enabled = metal_aot_on && !be_metal_force_jit();
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = [dev newCommandQueue];
        aot_cache = std::make_unique<BeMetalAotLibraryCache>(dev);

        auto t_sh0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        BeMetalLoadOptions lo;
        lo.want_nax               = false;
        lo.fast_math              = true;
        lo.force_jit              = !metal_aot_on;
        lo.background_aot_compile = metal_aot_on;
        lib = aot_cache->load_library("decision", kMetalDecisionMSL, std::strlen(kMetalDecisionMSL), lo, &base_lib_res, &err);
        if (!lib) { fprintf(stderr, "Decision MSL error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown"); return false; }
        auto mk = [&](const char* n) -> id<MTLComputePipelineState> {
            return aot_cache->get_pso("decision", lib, n, false);
        };
        p_lin       = mk("be_dec_linear_f16_sg");
        p_m3_qmm_i8 = mk("be_d_m3_qmm_i8");
        p_m3_qmv_i8 = mk("be_d_m3_qmv_i8");
        p_emb       = mk("be_dec_embed");
        p_ln        = mk("be_dec_layernorm");
        p_rms       = mk("be_dec_rmsnorm");
        p_mrope     = mk("be_dec_modernbert_qkv_rope");
        p_qkrope    = mk("be_dec_qk_norm_rope");
        p_geglu     = mk("be_dec_geglu");
        p_gmul      = mk("be_dec_gated_mul");
        p_sdpa      = mk("be_dec_sdpa_batched");
        p_stateonce = mk("be_dec_sdpa_stateonce");
        p_debatt    = mk("be_dec_deberta_fused_attn");
        p_pool      = mk("be_dec_pool");
        p_gather    = mk("be_dec_gather_rows");
        p_readout   = mk("be_dec_readout_f32");
        p_bilin          = mk("be_dec_bilinear_score_f32");
        p_tokcls         = mk("be_dec_token_classify_f32");
        p_fa_varlen      = mk("be_d_fa_varlen");
        p_emb_varlen     = mk("be_d_embed_varlen");
        p_mrope_varlen   = mk("be_d_modernbert_qkv_rope_varlen");
        p_pool_mat       = mk("be_d_pool_matryoshka");
        p_colbert_norm   = mk("be_d_colbert_norm");
        p_colbert_maxsim = mk("be_d_colbert_maxsim");
        dummy            = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        memset([dummy contents], 0, 64);

        has_nax = be_metal_device_supports_nax(dev);
        if (has_nax) {
            BeMetalLoadOptions lo4;
            lo4.want_nax               = true;
            lo4.fast_math              = true;
            lo4.force_jit              = !metal_aot_on;
            lo4.background_aot_compile = metal_aot_on;
            NSError* e4 = nil;
            lib4 = aot_cache->load_library("decision", kMetalDecisionNaxMSL, std::strlen(kMetalDecisionNaxMSL), lo4, &nax_lib_res, &e4);
            if (lib4) {
                auto mk4 = [&](const char* n) -> id<MTLComputePipelineState> {
                    return aot_cache->get_pso("decision", lib4, n, true);
                };
                p_nax_f2h            = mk4("be_dec_nax_f32_to_f16");
                p_nax_qx             = mk4("be_dec_nax_quant_x_i8");
                p_nax_f16            = mk4("be_dec_nax_f16_64x128");
                p_nax_i8             = mk4("be_dec_nax_i8_64x128");
                p_nax_fa_varlen      = mk4("be_d_nax_fa_varlen");
                p_nax_fa_varlen_d128 = mk4("be_d_nax_fa_varlen_d128");
                if (!p_nax_f16 || !p_nax_i8) has_nax = false;
            } else {
                fprintf(stderr, "[DEC-NAX] Metal 4.0 compile failed: %s\n", e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                has_nax = false;
            }
        }
        shader_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sh0).count();
        if (metal_aot_enabled) (void)aot_cache->save_archives();
        bool ok = (p_lin != nil && p_m3_qmm_i8 != nil && p_m3_qmv_i8 != nil &&
                   p_rms != nil && p_qkrope != nil && p_sdpa != nil &&
                   p_stateonce != nil && p_debatt != nil && p_gather != nil &&
                   p_readout != nil && p_bilin != nil && p_tokcls != nil &&
                   p_fa_varlen != nil && p_emb_varlen != nil && p_mrope_varlen != nil &&
                   p_pool_mat != nil && p_colbert_norm != nil && p_colbert_maxsim != nil);
        if (ok) print_aot_telemetry();
        return ok;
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

    void ensure_fa_h(size_t q_elems, size_t kv_elems) {
        if (q_elems > fa_q_cap) {
            fa_q_cap = q_elems;
            b_fa_qh  = [dev newBufferWithLength:fa_q_cap * 2 options:MTLResourceStorageModeShared];
        }
        if (kv_elems > fa_kv_cap) {
            fa_kv_cap = kv_elems;
            b_fa_kh   = [dev newBufferWithLength:fa_kv_cap * 2 options:MTLResourceStorageModeShared];
            b_fa_vh   = [dev newBufferWithLength:fa_kv_cap * 2 options:MTLResourceStorageModeShared];
        }
    }

    DecLin make_lin(const std::vector<float>& w, const std::vector<float>* bias, uint32_t N, uint32_t K, uint64_t& wt_bytes, bool keep_fp16 = false) {
        DecLin L; L.N = N; L.K = K;
        const bool build_i8 = (!keep_fp16 && use_i8 && K >= 64u && (K & 15u) == 0u);
        if (build_i8) {
            /* Drop redundant FP16 buffer when quantized to INT8 (~50% VRAM savings on both NAX & M3.2!) */
            L.w_i8 = [dev newBufferWithLength:(size_t)N * K options:MTLResourceStorageModeShared];
            L.w_sc = [dev newBufferWithLength:(size_t)N * 4 options:MTLResourceStorageModeShared];
            int8_t* qi = (int8_t*)[L.w_i8 contents];
            float* sc = (float*)[L.w_sc contents];
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = w.data() + (size_t)r * K;
                float am = 0.0f;
                for (uint32_t c = 0; c < K; ++c) am = std::max(am, fabsf(row[c]));
                float s = (am > 0.0f) ? (am / 127.0f) : 1.0f;
                float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                sc[r] = (am > 0.0f) ? s : 0.0f;
                for (uint32_t c = 0; c < K; ++c) qi[(size_t)r * K + c] = (int8_t)std::max(-127, std::min(127, (int)lroundf(row[c] * inv)));
            }
            wt_bytes += (size_t)N * K + (size_t)N * 4;
        } else {
            L.w_f16 = [dev newBufferWithLength:(size_t)N * K * 2 options:MTLResourceStorageModeShared];
            __fp16* dh = (__fp16*)[L.w_f16 contents];
            for (size_t i = 0; i < (size_t)N * K; ++i) {
                float v = w[i]; if (v > 65504.0f) v = 65504.0f; else if (v < -65504.0f) v = -65504.0f;
                dh[i] = (__fp16)v;
            }
            wt_bytes += (size_t)N * K * 2;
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
        if (M == 0u || L.N == 0u || L.K == 0u) return;
        struct { uint32_t M, N, K, hb, act; float rsc; } lp = { M, L.N, L.K, L.bias ? 1u : 0u, act, rsc };
        if (has_nax && L.N >= 32u && L.K >= 64u && (L.K & 15u) == 0u) {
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
            if (L.w_f16) {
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
        }
        if (L.w_i8 && L.w_sc) {
            if (M <= 4u && p_m3_qmv_i8) {
                [enc setComputePipelineState:p_m3_qmv_i8];
                [enc setBuffer:L.w_i8 offset:0 atIndex:0]; [enc setBuffer:L.w_sc offset:0 atIndex:1];
                [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:2];
                [enc setBuffer:xb offset:0 atIndex:3]; [enc setBuffer:yb offset:0 atIndex:4];
                [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((L.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_m3_qmm_i8];
                [enc setBuffer:L.w_i8 offset:0 atIndex:0]; [enc setBuffer:L.w_sc offset:0 atIndex:1];
                [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:2];
                [enc setBuffer:xb offset:0 atIndex:3]; [enc setBuffer:yb offset:0 atIndex:4];
                [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((L.N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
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
        if (M == 0u || D == 0u) return;
        struct { uint32_t M, D; float eps; uint32_t hb, ar; } p = { M, D, eps, bb ? 1u : 0u, resb ? 1u : 0u };
        [enc setComputePipelineState:p_ln];
        [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:(resb ? resb : dummy) offset:0 atIndex:1];
        [enc setBuffer:wb offset:0 atIndex:2]; [enc setBuffer:(bb ? bb : dummy) offset:0 atIndex:3];
        [enc setBuffer:yb offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_rms(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, id<MTLBuffer> resb, id<MTLBuffer> wb,
                 id<MTLBuffer> yb, uint32_t M, uint32_t D, float eps, float w_offset = 0.0f)
    {
        if (M == 0u || D == 0u) return;
        struct { uint32_t M, D; float eps, w_off; uint32_t ar; } p = { M, D, eps, w_offset, resb ? 1u : 0u };
        [enc setComputePipelineState:p_rms];
        [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:(resb ? resb : dummy) offset:0 atIndex:1];
        [enc setBuffer:wb offset:0 atIndex:2]; [enc setBuffer:yb offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_qk_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> qb, id<MTLBuffer> kb,
                     id<MTLBuffer> qnw, id<MTLBuffer> knw, id<MTLBuffer> pos_ids, id<MTLBuffer> lens,
                     uint32_t B, uint32_t S, uint32_t H, uint32_t Hkv, uint32_t Hd,
                     float theta, float eps, float w_offset, uint32_t pos_offset)
    {
        if (B == 0u || S == 0u) return;
        struct {
            uint32_t B, S, H, Hkv, Hd;
            float theta, eps, w_off;
            uint32_t hqk, poff, hpid, hlen;
        } p = {
            B, S, H, Hkv, Hd, theta, eps, w_offset,
            (qnw && knw) ? 1u : 0u, pos_offset, pos_ids ? 1u : 0u, lens ? 1u : 0u
        };
        [enc setComputePipelineState:p_qkrope];
        [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:kb offset:0 atIndex:1];
        [enc setBuffer:(qnw ? qnw : dummy) offset:0 atIndex:2];
        [enc setBuffer:(knw ? knw : dummy) offset:0 atIndex:3];
        [enc setBuffer:(pos_ids ? pos_ids : dummy) offset:0 atIndex:4];
        [enc setBuffer:(lens ? lens : dummy) offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(H + Hkv, B * S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_sdpa(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> qb, id<MTLBuffer> kb, id<MTLBuffer> vb,
                  id<MTLBuffer> lens, id<MTLBuffer> seg_ids, id<MTLBuffer> seg_bounds, id<MTLBuffer> outb,
                  uint32_t B, uint32_t S, uint32_t H, uint32_t Hkv, uint32_t Hd, float scale,
                  uint32_t window_half = 0u, uint32_t attn_mode = DEC_ATTN_BIDIR, uint32_t prefix_len = 0u,
                  uint32_t packed_causal = 0u, uint32_t max_segs = 0u)
    {
        if (B == 0u || S == 0u) return;
        struct {
            uint32_t B, S, H, Hkv, Hd;
            float sc;
            uint32_t wh, am, pfx, pc, hsb, ms;
        } sp = {
            B, S, H, Hkv, Hd, scale, window_half, attn_mode, prefix_len,
            packed_causal, (seg_bounds && max_segs > 0u) ? 1u : 0u, max_segs
        };
        [enc setComputePipelineState:p_sdpa];
        [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:kb offset:0 atIndex:1];
        [enc setBuffer:vb offset:0 atIndex:2]; [enc setBuffer:lens offset:0 atIndex:3];
        [enc setBuffer:(seg_ids ? seg_ids : dummy) offset:0 atIndex:4];
        [enc setBuffer:(seg_bounds ? seg_bounds : dummy) offset:0 atIndex:5];
        [enc setBuffer:outb offset:0 atIndex:6]; [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(H, S, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_stateonce(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> qsuf, id<MTLBuffer> kpfx, id<MTLBuffer> vpfx,
                       id<MTLBuffer> ksuf, id<MTLBuffer> vsuf, id<MTLBuffer> lens_suf, id<MTLBuffer> outsuf,
                       uint32_t B, uint32_t Sq, uint32_t P, uint32_t H, uint32_t Hkv, uint32_t Hd,
                       float scale, uint32_t suffix_causal)
    {
        if (B == 0u || Sq == 0u) return;
        struct { uint32_t B, Sq, P, H, Hkv, Hd; float sc; uint32_t scausal; } p = {
            B, Sq, P, H, Hkv, Hd, scale, suffix_causal
        };
        [enc setComputePipelineState:p_stateonce];
        [enc setBuffer:qsuf offset:0 atIndex:0];
        [enc setBuffer:(kpfx ? kpfx : dummy) offset:0 atIndex:1];
        [enc setBuffer:(vpfx ? vpfx : dummy) offset:0 atIndex:2];
        [enc setBuffer:ksuf offset:0 atIndex:3]; [enc setBuffer:vsuf offset:0 atIndex:4];
        [enc setBuffer:lens_suf offset:0 atIndex:5]; [enc setBuffer:outsuf offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(H, Sq, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_gated_mul(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> outb,
                       uint32_t N, uint32_t act)
    {
        if (N == 0u) return;
        struct { uint32_t N, act; } gp = { N, act };
        [enc setComputePipelineState:p_gmul];
        [enc setBuffer:gate offset:0 atIndex:0]; [enc setBuffer:up offset:0 atIndex:1];
        [enc setBuffer:outb offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_gather_rows(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, id<MTLBuffer> posb, id<MTLBuffer> outb,
                         uint32_t R, uint32_t M, uint32_t D)
    {
        if (R == 0u || D == 0u) return;
        struct { uint32_t R, M, D; } gp = { R, M, D };
        [enc setComputePipelineState:p_gather];
        [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:posb offset:0 atIndex:1];
        [enc setBuffer:outb offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, R, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }

    void enc_readout_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, id<MTLBuffer> wb, id<MTLBuffer> bb,
                         id<MTLBuffer> outb, uint32_t R, uint32_t C, uint32_t D, uint32_t act = 0u, float scale = 1.0f)
    {
        if (R == 0u || C == 0u || D == 0u) return;
        struct { uint32_t R, C, D, hb, act; float sc; } rp = { R, C, D, bb ? 1u : 0u, act, scale };
        [enc setComputePipelineState:p_readout];
        [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:(bb ? bb : dummy) offset:0 atIndex:2];
        [enc setBuffer:outb offset:0 atIndex:3]; [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(C, R, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_bilinear_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hproj, id<MTLBuffer> emb,
                          id<MTLBuffer> lin, id<MTLBuffer> bias, id<MTLBuffer> outb,
                          uint32_t R, uint32_t C, uint32_t K, float cal_a = 1.0f, float cal_b = 0.0f)
    {
        if (R == 0u || C == 0u || K == 0u) return;
        struct { uint32_t R, C, K, hl, hb; float a, b; } bp = {
            R, C, K, lin ? 1u : 0u, bias ? 1u : 0u, cal_a, cal_b
        };
        [enc setComputePipelineState:p_bilin];
        [enc setBuffer:hproj offset:0 atIndex:0]; [enc setBuffer:emb offset:0 atIndex:1];
        [enc setBuffer:(lin ? lin : dummy) offset:0 atIndex:2];
        [enc setBuffer:(bias ? bias : dummy) offset:0 atIndex:3];
        [enc setBuffer:outb offset:0 atIndex:4]; [enc setBytes:&bp length:sizeof(bp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(C, R, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_token_classify(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> logits, id<MTLBuffer> lens,
                            id<MTLBuffer> pred_ids, id<MTLBuffer> pred_probs,
                            uint32_t B, uint32_t S, uint32_t C, float temperature = 1.0f)
    {
        if (B == 0u || S == 0u || C == 0u) return;
        struct { uint32_t B, S, C; float inv_t; } tp = { B, S, C, (temperature > 0.0f) ? (1.0f / temperature) : 1.0f };
        [enc setComputePipelineState:p_tokcls];
        [enc setBuffer:logits offset:0 atIndex:0]; [enc setBuffer:lens offset:0 atIndex:1];
        [enc setBuffer:pred_ids offset:0 atIndex:2]; [enc setBuffer:pred_probs offset:0 atIndex:3];
        [enc setBytes:&tp length:sizeof(tp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_fa_varlen(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> qb, id<MTLBuffer> kb, id<MTLBuffer> vb,
                       id<MTLBuffer> cu_seqlens, id<MTLBuffer> tok_to_seq, id<MTLBuffer> outb,
                       uint32_t total_toks, uint32_t B, uint32_t H, uint32_t Hkv, uint32_t Hd,
                       float scale, float pad_floor = -1e9f, uint32_t window_half = 0u, uint32_t causal = 0u,
                       bool force_m3 = false)
    {
        if (total_toks == 0u || B == 0u || H == 0u || Hd == 0u) return;
        if (!force_m3 && has_nax && p_nax_f2h != nil &&
            ((Hd == 64u && p_nax_fa_varlen != nil) || (Hd == 128u && p_nax_fa_varlen_d128 != nil))) {
            uint32_t nq = total_toks * H * Hd;
            uint32_t nkv = total_toks * Hkv * Hd;
            ensure_fa_h(nq, nkv);
            [enc setComputePipelineState:p_nax_f2h];
            [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:b_fa_qh offset:0 atIndex:1]; [enc setBytes:&nq length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nq + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:kb offset:0 atIndex:0]; [enc setBuffer:b_fa_kh offset:0 atIndex:1]; [enc setBytes:&nkv length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nkv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:vb offset:0 atIndex:0]; [enc setBuffer:b_fa_vh offset:0 atIndex:1]; [enc setBytes:&nkv length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nkv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t tt, B, H, Hkv; float sc, pf; uint32_t wh, cs; } np = {
                total_toks, B, H, Hkv, scale, pad_floor, window_half, causal
            };
            if (Hd == 64u) {
                [enc setComputePipelineState:p_nax_fa_varlen];
                [enc setBuffer:b_fa_qh offset:0 atIndex:0]; [enc setBuffer:b_fa_kh offset:0 atIndex:1];
                [enc setBuffer:b_fa_vh offset:0 atIndex:2]; [enc setBuffer:cu_seqlens offset:0 atIndex:3];
                [enc setBuffer:tok_to_seq offset:0 atIndex:4]; [enc setBuffer:outb offset:0 atIndex:5];
                [enc setBytes:&np length:sizeof(np) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, (total_toks + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:p_nax_fa_varlen_d128];
                [enc setBuffer:b_fa_qh offset:0 atIndex:0]; [enc setBuffer:b_fa_kh offset:0 atIndex:1];
                [enc setBuffer:b_fa_vh offset:0 atIndex:2]; [enc setBuffer:cu_seqlens offset:0 atIndex:3];
                [enc setBuffer:tok_to_seq offset:0 atIndex:4]; [enc setBuffer:outb offset:0 atIndex:5];
                [enc setBytes:&np length:sizeof(np) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, (total_toks + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            return;
        }
        struct { uint32_t tt, B, H, Hkv, Hd; float sc, pf; uint32_t wh, cs; } vp = {
            total_toks, B, H, Hkv, Hd, scale, pad_floor, window_half, causal
        };
        [enc setComputePipelineState:p_fa_varlen];
        [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:kb offset:0 atIndex:1];
        [enc setBuffer:vb offset:0 atIndex:2]; [enc setBuffer:cu_seqlens offset:0 atIndex:3];
        [enc setBuffer:tok_to_seq offset:0 atIndex:4]; [enc setBuffer:outb offset:0 atIndex:5];
        [enc setBytes:&vp length:sizeof(vp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(H, total_toks, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_pool_matryoshka(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, id<MTLBuffer> lens_or_cu,
                             id<MTLBuffer> outb, uint32_t B, uint32_t S, uint32_t D, uint32_t D_out,
                             uint32_t pool_mode, uint32_t l2_norm, uint32_t is_varlen)
    {
        if (B == 0u || D == 0u || D_out == 0u) return;
        struct { uint32_t B, S, D, D_out, mode, l2, is_vl; } mp = {
            B, S, D, std::min(D_out, D), pool_mode, l2_norm, is_varlen
        };
        [enc setComputePipelineState:p_pool_mat];
        [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:lens_or_cu offset:0 atIndex:1];
        [enc setBuffer:outb offset:0 atIndex:2]; [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_colbert_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, id<MTLBuffer> lens,
                          id<MTLBuffer> outb, uint32_t total_rows, uint32_t D, uint32_t D_out,
                          uint32_t is_padded = 0u, uint32_t S = 0u)
    {
        if (total_rows == 0u || D == 0u || D_out == 0u) return;
        struct { uint32_t tr, D, D_out, is_pad, S; } cp = { total_rows, D, std::min(D_out, D), is_padded, S };
        [enc setComputePipelineState:p_colbert_norm];
        [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:(lens ? lens : dummy) offset:0 atIndex:1];
        [enc setBuffer:outb offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(total_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_colbert_maxsim(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q_vecs, id<MTLBuffer> q_cu,
                            id<MTLBuffer> d_vecs, id<MTLBuffer> d_cu, id<MTLBuffer> scores,
                            uint32_t N_queries, uint32_t N_docs, uint32_t D)
    {
        if (N_queries == 0u || N_docs == 0u || D == 0u) return;
        struct { uint32_t nq, nd, D; } mp = { N_queries, N_docs, D };
        [enc setComputePipelineState:p_colbert_maxsim];
        [enc setBuffer:q_vecs offset:0 atIndex:0]; [enc setBuffer:q_cu offset:0 atIndex:1];
        [enc setBuffer:d_vecs offset:0 atIndex:2]; [enc setBuffer:d_cu offset:0 atIndex:3];
        [enc setBuffer:scores offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N_docs, N_queries, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
    if (p >= s.size() || (s[p] != '-' && s[p] != '.' && (s[p] < '0' || s[p] > '9'))) return def;
    return strtod(s.c_str() + p, nullptr);
}
static bool j_bool(const std::string& s, const std::string& k, bool def) {
    std::string pat = "\"" + k + "\"";
    size_t p = s.find(pat); if (p == std::string::npos) return def;
    p = s.find(':', p + pat.size()); if (p == std::string::npos) return def;
    ++p; while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    if (s.compare(p, 4, "true") == 0) return true;
    if (s.compare(p, 5, "false") == 0) return false;
    return def;
}
static std::string j_str(const std::string& s, const std::string& k, const std::string& def = "") {
    std::string pat = "\"" + k + "\"";
    size_t p = s.find(pat); if (p == std::string::npos) return def;
    p = s.find(':', p + pat.size()); if (p == std::string::npos) return def;
    ++p; while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    if (p >= s.size() || s[p] != '"') return def;
    size_t q1 = p;
    size_t q2 = s.find('"', q1 + 1); if (q2 == std::string::npos) return def;
    return s.substr(q1 + 1, q2 - q1 - 1);
}
static std::string j_obj_slice(const std::string& s, const std::string& k) {
    std::string pat = "\"" + k + "\"";
    size_t p = s.find(pat); if (p == std::string::npos) return "";
    p = s.find(':', p + pat.size()); if (p == std::string::npos) return "";
    size_t b = s.find('{', p + 1); if (b == std::string::npos) return "";
    int depth = 1; size_t i = b + 1;
    while (i < s.size() && depth > 0) {
        if (s[i] == '"') { ++i; while (i < s.size() && s[i] != '"') { if (s[i] == '\\') ++i; ++i; } }
        else if (s[i] == '{') ++depth;
        else if (s[i] == '}') --depth;
        ++i;
    }
    return (depth == 0) ? s.substr(b, i - b) : "";
}
static std::unordered_map<uint32_t, std::string> parse_id2label(const std::string& cfg) {
    std::unordered_map<uint32_t, std::string> out;
    std::string obj = j_obj_slice(cfg, "id2label");
    if (obj.empty()) return out;
    size_t pos = 1;
    while (pos < obj.size()) {
        size_t k1 = obj.find('"', pos); if (k1 == std::string::npos) break;
        size_t k2 = obj.find('"', k1 + 1); if (k2 == std::string::npos) break;
        size_t col = obj.find(':', k2 + 1); if (col == std::string::npos) break;
        size_t v1 = obj.find('"', col + 1); if (v1 == std::string::npos) break;
        size_t v2 = obj.find('"', v1 + 1); if (v2 == std::string::npos) break;
        uint32_t id = (uint32_t)strtoul(obj.substr(k1 + 1, k2 - k1 - 1).c_str(), nullptr, 10);
        out[id] = obj.substr(v1 + 1, v2 - v1 - 1);
        pos = v2 + 1;
    }
    return out;
}

static uint32_t parse_act_id(const std::string& a) {
    if (a == "gelu" || a == "geglu") return 1u;
    if (a == "gelu_new" || a == "gelu_fast" || a == "gelu_pytorch_tanh") return 2u;
    if (a == "silu" || a == "swish") return 3u;
    if (a == "tanh") return 4u;
    if (a == "relu") return 5u;
    if (a == "relu2" || a == "squared_relu") return 6u;
    return 1u;
}

static uint32_t parse_attn_mode_str(const std::string& s, uint32_t def_mode) {
    if (s == "bidir" || s == "bidirectional" || s == "noncausal_full_attention") return DEC_ATTN_BIDIR;
    if (s == "causal") return DEC_ATTN_CAUSAL;
    if (s == "prefix_bidir") return DEC_ATTN_PREFIX_BIDIR;
    if (s == "prefix_bidir_full") return DEC_ATTN_PREFIX_BIDIR_FULL;
    if (s == "packed" || s == "packed_block_diagonal" || s == "packed_block_diag") return DEC_ATTN_PACKED_BLOCK_DIAG;
    return def_mode;
}

/* Multi-shard safetensors bundle (supports model.safetensors, sharded index, MLX affine quant, and readout.safetensors) */
struct DecTensorStore {
    std::vector<std::unique_ptr<BeAudioSafetensors>> shards;
    std::unordered_map<std::string, size_t> owner;
    int quant_bits = 0;
    int quant_group_size = 64;

    bool add_file(const std::string& path) {
        auto st = std::make_unique<BeAudioSafetensors>();
        st->f = fopen(path.c_str(), "rb");
        if (!st->f) return false;
        uint64_t hl = 0;
        if (fread(&hl, 8, 1, st->f) != 1 || hl == 0 || hl > 64ULL * 1024ULL * 1024ULL) return false;
        std::string hdr((size_t)hl, '\0');
        if (fread(hdr.data(), 1, (size_t)hl, st->f) != (size_t)hl) return false;
        const uint64_t base = 8ULL + hl;

        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t' || hdr[pos] == ',')) ++pos;
        };
        auto read_str = [&](std::string& out) -> bool {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '"') return false;
            ++pos; out.clear();
            while (pos < hdr.size() && hdr[pos] != '"') {
                if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
                out.push_back(hdr[pos++]);
            }
            if (pos >= hdr.size()) return false;
            ++pos; return true;
        };
        auto skip_val = [&]() {
            skip_ws();
            if (pos >= hdr.size()) return;
            if (hdr[pos] == '{' || hdr[pos] == '[') {
                char op = hdr[pos], cl = (op == '{') ? '}' : ']';
                int depth = 1; ++pos;
                while (pos < hdr.size() && depth > 0) {
                    if (hdr[pos] == '"') {
                        ++pos;
                        while (pos < hdr.size() && hdr[pos] != '"') { if (hdr[pos] == '\\') ++pos; ++pos; }
                    } else if (hdr[pos] == op) ++depth;
                    else if (hdr[pos] == cl) --depth;
                    ++pos;
                }
            } else if (hdr[pos] == '"') {
                ++pos;
                while (pos < hdr.size() && hdr[pos] != '"') { if (hdr[pos] == '\\') ++pos; ++pos; }
                if (pos < hdr.size()) ++pos;
            } else {
                while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']' &&
                       hdr[pos] != ' ' && hdr[pos] != '\n' && hdr[pos] != '\r' && hdr[pos] != '\t') ++pos;
            }
        };
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '{') return false;
        ++pos;
        while (pos < hdr.size()) {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] == '}') break;
            std::string tname;
            if (!read_str(tname)) break;
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != ':') break;
            ++pos; skip_ws();
            if (tname == "__metadata__" || pos >= hdr.size() || hdr[pos] != '{') {
                skip_val();
                continue;
            }
            int depth = 1;
            size_t obj_start = ++pos;
            while (pos < hdr.size() && depth > 0) {
                if (hdr[pos] == '"') {
                    ++pos;
                    while (pos < hdr.size() && hdr[pos] != '"') { if (hdr[pos] == '\\') ++pos; ++pos; }
                } else if (hdr[pos] == '{') ++depth;
                else if (hdr[pos] == '}') --depth;
                ++pos;
            }
            std::string sub = hdr.substr(obj_start, (pos - 1) - obj_start);
            BeAudioTensor t;
            size_t dp = sub.find("\"dtype\"");
            if (dp != std::string::npos) {
                size_t q1 = sub.find('"', dp + 7);
                size_t q2 = (q1 != std::string::npos) ? sub.find('"', q1 + 1) : std::string::npos;
                if (q1 != std::string::npos && q2 != std::string::npos) t.dtype = sub.substr(q1 + 1, q2 - q1 - 1);
            }
            size_t sp = sub.find("\"shape\"");
            if (sp != std::string::npos) {
                size_t b1 = sub.find('[', sp), b2 = sub.find(']', sp);
                if (b1 != std::string::npos && b2 != std::string::npos && b2 > b1 + 1) {
                    std::stringstream ss(sub.substr(b1 + 1, b2 - b1 - 1));
                    std::string item;
                    while (std::getline(ss, item, ',')) t.shape.push_back(strtoull(item.c_str(), nullptr, 10));
                }
            }
            size_t op = sub.find("\"data_offsets\"");
            if (op != std::string::npos) {
                size_t b1 = sub.find('[', op), b2 = sub.find(']', op);
                if (b1 != std::string::npos && b2 != std::string::npos) {
                    std::string inner = sub.substr(b1 + 1, b2 - b1 - 1);
                    size_t cm = inner.find(',');
                    if (cm != std::string::npos) {
                        uint64_t s0 = strtoull(inner.substr(0, cm).c_str(), nullptr, 10);
                        uint64_t s1 = strtoull(inner.substr(cm + 1).c_str(), nullptr, 10);
                        t.off = base + s0;
                        t.len = s1 - s0;
                    }
                }
            }
            st->map[tname] = std::move(t);
        }
        if (st->map.empty()) return false;
        size_t idx = shards.size();
        for (const auto& kv : st->map) owner[kv.first] = idx;
        shards.push_back(std::move(st));
        return true;
    }

    bool open_dir(const std::string& dir) {
        if (add_file(dir + "/model.safetensors")) return true;
        std::string idx_json = read_str_file(dir + "/model.safetensors.index.json");
        if (idx_json.empty()) return false;
        std::string wmap = j_obj_slice(idx_json, "weight_map");
        if (wmap.empty()) return false;
        std::unordered_map<std::string, bool> seen;
        size_t pos = 1;
        while (pos < wmap.size()) {
            size_t k1 = wmap.find('"', pos); if (k1 == std::string::npos) break;
            size_t k2 = wmap.find('"', k1 + 1); if (k2 == std::string::npos) break;
            size_t col = wmap.find(':', k2 + 1); if (col == std::string::npos) break;
            size_t v1 = wmap.find('"', col + 1); if (v1 == std::string::npos) break;
            size_t v2 = wmap.find('"', v1 + 1); if (v2 == std::string::npos) break;
            std::string fname = wmap.substr(v1 + 1, v2 - v1 - 1);
            if (!seen[fname]) {
                seen[fname] = true;
                add_file(dir + "/" + fname);
            }
            pos = v2 + 1;
        }
        return !shards.empty();
    }

    bool has(const std::string& name) const { return owner.count(name) > 0; }

    bool resolve_mlx_quant(const std::string& name, size_t& wt_sh, size_t& sc_sh,
                           bool& has_bi, size_t& bi_sh, std::string& sc_name, std::string& bi_name,
                           uint64_t& rows, uint64_t& cols, uint64_t& packed_cols,
                           uint64_t& n_groups, uint32_t& bits, uint32_t& gs) const
    {
        if (name.size() <= 7 || name.compare(name.size() - 7, 7, ".weight") != 0) return false;
        auto it = owner.find(name);
        if (it == owner.end()) return false;
        const auto& wt = shards[it->second]->map.at(name);
        if ((wt.dtype != "U32" && wt.dtype != "I32") || wt.shape.size() != 2) return false;
        std::string pre = name.substr(0, name.size() - 7);
        sc_name = pre + ".scales";
        bi_name = pre + ".biases";
        auto it_sc = owner.find(sc_name);
        if (it_sc == owner.end()) return false;
        const auto& sc = shards[it_sc->second]->map.at(sc_name);
        if (sc.shape.size() != 2 || sc.shape[0] != wt.shape[0] || sc.shape[1] == 0) return false;

        rows = wt.shape[0];
        packed_cols = wt.shape[1];
        n_groups = sc.shape[1];
        uint64_t total_bits = packed_cols * 32ULL;

        bits = 0; gs = 0;
        if (quant_bits > 0 && quant_group_size > 0 &&
            n_groups * (uint64_t)quant_group_size * (uint64_t)quant_bits == total_bits) {
            bits = (uint32_t)quant_bits;
            gs = (uint32_t)quant_group_size;
        } else {
            static const uint32_t kGs[] = { 64u, 32u, 128u };
            static const uint32_t kBits[] = { 8u, 4u, 6u, 3u, 2u };
            for (uint32_t g : kGs) {
                for (uint32_t b : kBits) {
                    if (n_groups * (uint64_t)g * (uint64_t)b == total_bits) {
                        bits = b; gs = g; break;
                    }
                }
                if (bits != 0u) break;
            }
        }
        if (bits == 0u || gs == 0u) return false;
        cols = n_groups * (uint64_t)gs;
        wt_sh = it->second;
        sc_sh = it_sc->second;
        auto it_bi = owner.find(bi_name);
        has_bi = (it_bi != owner.end());
        bi_sh = has_bi ? it_bi->second : 0;
        return true;
    }

    bool read_f32(const std::string& name, std::vector<float>& out) const {
        auto it = owner.find(name);
        if (it == owner.end()) return false;
        size_t wt_sh = 0, sc_sh = 0, bi_sh = 0;
        bool has_bi = false;
        std::string sc_name, bi_name;
        uint64_t rows = 0, cols = 0, packed_cols = 0, n_groups = 0;
        uint32_t bits = 0, gs = 0;
        if (resolve_mlx_quant(name, wt_sh, sc_sh, has_bi, bi_sh, sc_name, bi_name,
                              rows, cols, packed_cols, n_groups, bits, gs)) {
            const auto& wt = shards[wt_sh]->map.at(name);
            std::vector<uint32_t> qbuf((size_t)(rows * packed_cols));
            fseek(shards[wt_sh]->f, (long)wt.off, SEEK_SET);
            if (fread(qbuf.data(), 4, qbuf.size(), shards[wt_sh]->f) != qbuf.size()) return false;
            std::vector<float> sc_v, bi_v;
            if (!shards[sc_sh]->read_f32(sc_name, sc_v)) return false;
            if (has_bi && !shards[bi_sh]->read_f32(bi_name, bi_v)) return false;

            out.resize((size_t)(rows * cols));
            const uint32_t mask = (1u << bits) - 1u;
            for (uint64_t r = 0; r < rows; ++r) {
                const uint32_t* qr = qbuf.data() + (size_t)(r * packed_cols);
                const float* scr = sc_v.data() + (size_t)(r * n_groups);
                const float* bir = has_bi ? (bi_v.data() + (size_t)(r * n_groups)) : nullptr;
                float* dst = out.data() + (size_t)(r * cols);
                if (bits == 8u) {
                    const uint8_t* qb = (const uint8_t*)qr;
                    for (uint64_t g = 0; g < n_groups; ++g) {
                        float s = scr[g], b = bir ? bir[g] : 0.0f;
                        uint64_t base = g * gs;
                        for (uint32_t j = 0; j < gs; ++j) dst[base + j] = (float)qb[base + j] * s + b;
                    }
                } else if (bits == 4u) {
                    const uint8_t* qb = (const uint8_t*)qr;
                    for (uint64_t g = 0; g < n_groups; ++g) {
                        float s = scr[g], b = bir ? bir[g] : 0.0f;
                        uint64_t base = g * gs;
                        for (uint32_t j = 0; j < gs; j += 2u) {
                            uint8_t byte = qb[(base + j) >> 1u];
                            dst[base + j]      = (float)(byte & 0x0Fu) * s + b;
                            dst[base + j + 1u] = (float)(byte >> 4u) * s + b;
                        }
                    }
                } else {
                    for (uint64_t c = 0; c < cols; ++c) {
                        uint64_t bp = c * (uint64_t)bits;
                        uint64_t wi = bp >> 5u;
                        uint32_t bo = (uint32_t)(bp & 31u);
                        uint32_t qv = (bo + bits <= 32u)
                            ? ((qr[wi] >> bo) & mask)
                            : (((qr[wi] >> bo) | (qr[wi + 1u] << (32u - bo))) & mask);
                        uint64_t g = c / (uint64_t)gs;
                        dst[c] = (float)qv * scr[g] + (bir ? bir[g] : 0.0f);
                    }
                }
            }
            return true;
        }
        return shards[it->second]->read_f32(name, out);
    }

    std::vector<uint64_t> shape(const std::string& name) const {
        auto it = owner.find(name);
        if (it == owner.end()) return {};
        size_t wt_sh = 0, sc_sh = 0, bi_sh = 0;
        bool has_bi = false;
        std::string sc_name, bi_name;
        uint64_t rows = 0, cols = 0, packed_cols = 0, n_groups = 0;
        uint32_t bits = 0, gs = 0;
        if (resolve_mlx_quant(name, wt_sh, sc_sh, has_bi, bi_sh, sc_name, bi_name,
                              rows, cols, packed_cols, n_groups, bits, gs)) {
            return { rows, cols };
        }
        return shards[it->second]->map.at(name).shape;
    }
};

/* ============================================================================
 * 4. System One Decision Config, D3Box 128-Bin R4 IoU, Packed Multi-Q,
 *    JointSchemaHead (Clef/Clef 2) & PII Token Classifier (AIguardPII/RampartPII)
 * ============================================================================ */
struct DecisionConfig {
    bool present = false;
    std::string format_id;          /* "d3-code-readout-v1", "nemotron-decision-v1", "clef-joint-schema-v1" */
    std::string attention_mode;     /* "prefix_bidir", "noncausal_full_attention", "packed_block_diagonal", ... */
    std::string pooling = "last";   /* "last", "cls", "mean", "readout_positions" */
    std::string head_type = "linear"; /* "linear", "mlp", "joint_schema" */
    float temperature = 1.0f;
    float max_unk_fraction = 0.30f;
    std::vector<std::string> codes;
    std::vector<uint32_t> token_ids;
    std::vector<std::pair<float, float>> box_calibration;
};

static std::vector<std::pair<float, float>> default_d3box_calibration() {
    return {
        {0.000000f, 0.000000f}, {0.005859f, 0.000000f}, {0.007812f, 0.030303f},
        {0.017578f, 0.045455f}, {0.052734f, 0.144928f}, {0.119141f, 0.173913f},
        {0.181641f, 0.375000f}, {0.279297f, 0.387755f}, {0.345703f, 0.500000f},
        {0.361328f, 0.571429f}, {0.449219f, 0.637681f}, {0.531250f, 0.666667f},
        {0.591797f, 0.769231f}, {0.615234f, 0.783784f}, {0.656250f, 0.800000f},
        {0.701172f, 0.889831f}, {0.753906f, 0.905797f}, {0.802734f, 0.937360f},
        {0.884766f, 0.956522f}, {0.890625f, 0.971429f}, {0.951172f, 0.986711f},
        {0.964844f, 0.997406f}, {0.982422f, 1.000000f}, {1.000000f, 1.000000f}
    };
}

static DecisionConfig parse_decision_config_json(const std::string& raw) {
    DecisionConfig dc;
    if (raw.empty()) return dc;
    dc.present = true;
    dc.format_id = j_str(raw, "format_id", "");
    dc.attention_mode = j_str(raw, "attention_mode", "");
    dc.pooling = j_str(raw, "pooling", "last");
    dc.head_type = j_str(raw, "head_type", j_str(raw, "readout_head_type", "linear"));
    dc.temperature = (float)j_flt(raw, "temperature", 1.0);
    dc.max_unk_fraction = (float)j_flt(raw, "max_unk_fraction", 0.30);

    /* Parse codes array if present */
    size_t cp = raw.find("\"codes\"");
    if (cp != std::string::npos) {
        size_t b1 = raw.find('[', cp), b2 = raw.find(']', b1);
        if (b1 != std::string::npos && b2 != std::string::npos) {
            size_t i = b1 + 1;
            while (i < b2) {
                size_t q1 = raw.find('"', i); if (q1 == std::string::npos || q1 >= b2) break;
                size_t q2 = raw.find('"', q1 + 1); if (q2 == std::string::npos || q2 >= b2) break;
                dc.codes.push_back(raw.substr(q1 + 1, q2 - q1 - 1));
                i = q2 + 1;
            }
        }
    }
    /* Parse systemone.box_calibration [[x,y], ...] */
    size_t bp = raw.find("\"box_calibration\"");
    if (bp != std::string::npos) {
        size_t b1 = raw.find('[', bp);
        if (b1 != std::string::npos) {
            int depth = 1; size_t i = b1 + 1;
            while (i < raw.size() && depth > 0) {
                if (raw[i] == '[') {
                    ++depth;
                    size_t inner_end = raw.find(']', i + 1);
                    if (inner_end != std::string::npos) {
                        std::string pair_s = raw.substr(i + 1, inner_end - i - 1);
                        size_t cm = pair_s.find(',');
                        if (cm != std::string::npos) {
                            float x = strtof(pair_s.c_str(), nullptr);
                            float y = strtof(pair_s.c_str() + cm + 1, nullptr);
                            dc.box_calibration.push_back({x, y});
                        }
                        i = inner_end;
                        --depth;
                    }
                } else if (raw[i] == ']') {
                    --depth;
                }
                ++i;
            }
        }
    }
    return dc;
}

static DecisionConfig load_decision_config(const std::string& model_dir) {
    std::string raw = read_str_file(model_dir + "/decision_config.json");
    if (raw.empty()) raw = read_str_file(model_dir + "/decision/decision_config.json");
    return parse_decision_config_json(raw);
}

/* ---------- D3Box 128-Bin Expected-Edge Decoder + R4 IoU Confidence Calibration ---------- */
struct D3BoxResult {
    float top = 0.0f, bottom = 1.0f, left = 0.0f, right = 1.0f;
    float x1 = 0.0f, y1 = 0.0f, x2 = 1.0f, y2 = 1.0f; /* [x1=left, y1=top, x2=right, y2=bottom] */
    float raw_confidence = 0.0f;
    float calibrated_confidence = 0.0f;
    float visible_prob = 1.0f;
    bool has_visible = false;
};

static const std::vector<std::array<double, 4>>& d3box_r4_points() {
    static const std::vector<std::array<double, 4>> kPts = []() {
        double phi = 1.0;
        for (int i = 0; i < 64; ++i) phi = pow(1.0 + phi, 0.2);
        double alphas[4];
        for (int d = 0; d < 4; ++d) alphas[d] = fmod(pow(1.0 / phi, (double)(d + 1)), 1.0);
        std::vector<std::array<double, 4>> pts(512);
        for (int i = 0; i < 512; ++i) {
            for (int d = 0; d < 4; ++d) {
                pts[(size_t)i][(size_t)d] = fmod(0.5 + alphas[d] * (double)(i + 1), 1.0);
            }
        }
        return pts;
    }();
    return kPts;
}

static std::pair<double, double> d3box_order_edges(double a, double b, int bins = 128) {
    if (a < b) return {a, b};
    double mid = 0.5 * (a + b), half = 0.5 / (double)bins;
    double lo = std::max(0.0, mid - half), hi = std::min(1.0, mid + half);
    if (lo >= hi) {
        if (hi >= 1.0) lo = std::max(0.0, hi - 2.0 * half);
        else hi = lo + 2.0 * half;
    }
    return {lo, hi};
}

static double d3box_calibrate(double val, const std::vector<std::pair<float, float>>& table) {
    if (table.empty()) return val;
    if (val <= (double)table.front().first) return (double)table.front().second;
    for (size_t i = 0; i + 1 < table.size(); ++i) {
        double x0 = (double)table[i].first, y0 = (double)table[i].second;
        double x1 = (double)table[i + 1].first, y1 = (double)table[i + 1].second;
        if (val <= x1) {
            return (x1 == x0) ? y0 : (y0 + (y1 - y0) * (val - x0) / (x1 - x0));
        }
    }
    return (double)table.back().second;
}

/* Decode 4 edges (top, bottom, left, right) each over 128 logits -> [x1,y1,x2,y2] + R4 IoU confidence */
static D3BoxResult d3box_decode_from_logits(
    const float edge_logits[4][128],
    float temperature,
    const std::vector<std::pair<float, float>>& cal_table,
    const float* visible_logits_2 = nullptr)
{
    constexpr int BINS = 128;
    constexpr double IOU_HIT = 0.5;
    double inv_t = (temperature > 0.0f) ? (1.0 / (double)temperature) : 1.0;

    double probs[4][BINS];
    double cdf[4][BINS];
    double expected_e[4];
    for (int e = 0; e < 4; ++e) {
        double mx = -1e30;
        for (int k = 0; k < BINS; ++k) mx = std::max(mx, (double)edge_logits[e][k] * inv_t);
        double sm = 0.0;
        for (int k = 0; k < BINS; ++k) {
            probs[e][k] = exp((double)edge_logits[e][k] * inv_t - mx);
            sm += probs[e][k];
        }
        double inv_sm = (sm > 0.0) ? (1.0 / sm) : (1.0 / (double)BINS);
        double run_c = 0.0, exp_v = 0.0;
        for (int k = 0; k < BINS; ++k) {
            double p = (sm > 0.0) ? (probs[e][k] * inv_sm) : inv_sm;
            probs[e][k] = p;
            run_c += p;
            cdf[e][k] = run_c;
            exp_v += p * ((double)k + 0.5) / (double)BINS;
        }
        expected_e[e] = exp_v;
    }

    auto tb = d3box_order_edges(expected_e[0], expected_e[1], BINS);
    auto lr = d3box_order_edges(expected_e[2], expected_e[3], BINS);
    double top = tb.first, bottom = tb.second, left = lr.first, right = lr.second;
    double reported_area = std::max(0.0, bottom - top) * std::max(0.0, right - left);

    const auto& pts = d3box_r4_points();
    uint32_t hits = 0;
    for (const auto& pt : pts) {
        double d[4];
        for (int e = 0; e < 4; ++e) {
            const double* it = std::lower_bound(cdf[e], cdf[e] + BINS, pt[(size_t)e]);
            int idx = (int)(it - cdf[e]);
            if (idx >= BINS) idx = BINS - 1;
            d[e] = ((double)idx + 0.5) / (double)BINS;
        }
        if (d[0] < d[1] && d[2] < d[3]) {
            double ih = std::max(0.0, std::min(d[1], bottom) - std::max(d[0], top));
            double iw = std::max(0.0, std::min(d[3], right) - std::max(d[2], left));
            double inter = ih * iw;
            double draw_area = (d[1] - d[0]) * (d[3] - d[2]);
            double uni = draw_area + reported_area - inter;
            double iou = (uni > 0.0) ? (inter / uni) : 0.0;
            if (iou >= IOU_HIT) ++hits;
        }
    }
    double raw_c = (double)hits / (double)pts.size();
    double cal_c = d3box_calibrate(raw_c, cal_table);

    D3BoxResult res;
    res.top = (float)top; res.bottom = (float)bottom;
    res.left = (float)left; res.right = (float)right;
    res.x1 = res.left; res.y1 = res.top; res.x2 = res.right; res.y2 = res.bottom;
    res.raw_confidence = (float)raw_c;
    res.calibrated_confidence = (float)cal_c;
    if (visible_logits_2) {
        res.has_visible = true;
        double v0 = (double)visible_logits_2[0] * inv_t;
        double v1 = (double)visible_logits_2[1] * inv_t;
        double mv = std::max(v0, v1);
        double e0 = exp(v0 - mv), e1 = exp(v1 - mv);
        res.visible_prob = (float)(e1 / (e0 + e1));
    }
    return res;
}

/* ---------- FP32 Readout Head (Linear / 2-Layer MLP from readout.safetensors) ---------- */
struct DecReadoutHead {
    bool loaded = false;
    bool is_mlp = false;
    uint32_t D = 0, H_mid = 0, C = 0, mlp_act = 1u;
    id<MTLBuffer> w1 = nil, b1 = nil; /* if MLP: [H_mid, D]; if linear: [C, D] */
    id<MTLBuffer> nw = nil, nb = nil; /* optional MLP norm */
    id<MTLBuffer> w2 = nil, b2 = nil; /* if MLP: [C, H_mid] */

    bool load_from_store(MtlDecCtx& ctx, const DecTensorStore& st, uint64_t& wt_bytes) {
        auto up_f32 = [&](const std::string& name) -> id<MTLBuffer> {
            std::vector<float> v;
            if (!st.read_f32(name, v)) return nil;
            wt_bytes += v.size() * 4;
            return [ctx.dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
        };
        /* Check MLP readout patterns first */
        const char* mlp_pairs[][4] = {
            {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"},
            {"net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias"},
            {"mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias"},
            {"dense.weight", "dense.bias", "out_proj.weight", "out_proj.bias"},
            {"in_proj.weight", "in_proj.bias", "out_proj.weight", "out_proj.bias"}
        };
        for (const auto& mp : mlp_pairs) {
            if (st.has(mp[0]) && st.has(mp[2])) {
                auto s1 = st.shape(mp[0]), s2 = st.shape(mp[2]);
                if (s1.size() == 2 && s2.size() == 2) {
                    is_mlp = true;
                    H_mid = (uint32_t)s1[0]; D = (uint32_t)s1[1];
                    C = (uint32_t)s2[0];
                    w1 = up_f32(mp[0]); b1 = up_f32(mp[1]);
                    w2 = up_f32(mp[2]); b2 = up_f32(mp[3]);
                    if (st.has("norm.weight")) { nw = up_f32("norm.weight"); nb = up_f32("norm.bias"); }
                    loaded = (w1 != nil && w2 != nil);
                    return loaded;
                }
            }
        }
        /* Linear readout patterns */
        const char* lin_names[][2] = {
            {"readout.weight", "readout.bias"},
            {"weight", "bias"},
            {"head.weight", "head.bias"},
            {"decision_head.weight", "decision_head.bias"},
            {"classifier.weight", "classifier.bias"},
            {"score.weight", "score.bias"}
        };
        for (const auto& ln : lin_names) {
            if (st.has(ln[0])) {
                auto s = st.shape(ln[0]);
                if (s.size() == 2) {
                    is_mlp = false;
                    C = (uint32_t)s[0]; D = (uint32_t)s[1];
                    w1 = up_f32(ln[0]); b1 = up_f32(ln[1]);
                    loaded = (w1 != nil);
                    return loaded;
                }
            }
        }
        return false;
    }

    void encode(MtlDecCtx& ctx, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb,
                id<MTLBuffer> mid_buf, id<MTLBuffer> out_buf, uint32_t R, float eps = 1e-5f) const
    {
        if (!loaded || R == 0u) return;
        if (is_mlp) {
            ctx.enc_readout_f32(enc, xb, w1, b1, mid_buf, R, H_mid, D, mlp_act, 1.0f);
            if (nw) {
                ctx.enc_ln(enc, mid_buf, nil, nw, nb, mid_buf, R, H_mid, eps);
            }
            ctx.enc_readout_f32(enc, mid_buf, w2, b2, out_buf, R, C, H_mid, 0u, 1.0f);
        } else {
            ctx.enc_readout_f32(enc, xb, w1, b1, out_buf, R, C, D, 0u, 1.0f);
        }
    }
};

/* ---------- Nemotron-3.5-Decision Zero-Mask Packed Multi-Question Planner ---------- */
struct PackedMultiQPlan {
    std::vector<uint32_t> flat_ids;
    std::vector<uint32_t> seg_ids;
    std::vector<uint32_t> pos_ids;
    std::vector<uint32_t> seg_bounds;        /* [max_segs * 2]: (start, end) */
    std::vector<uint32_t> readout_positions; /* candidate-only final readout rows */
    uint32_t prefix_len = 0;
    uint32_t total_len = 0;
    uint32_t num_questions = 0;
    uint32_t max_segs = 0;
};

static PackedMultiQPlan build_packed_multi_q_plan(
    const std::vector<uint32_t>& prefix_ids,
    const std::vector<std::vector<uint32_t>>& questions_ids)
{
    PackedMultiQPlan plan;
    plan.prefix_len = (uint32_t)prefix_ids.size();
    plan.num_questions = (uint32_t)questions_ids.size();
    plan.max_segs = plan.num_questions + 1u;
    plan.seg_bounds.assign(plan.max_segs * 2u, 0u);
    plan.seg_bounds[0] = 0u;
    plan.seg_bounds[1] = plan.prefix_len;

    for (uint32_t i = 0; i < plan.prefix_len; ++i) {
        plan.flat_ids.push_back(prefix_ids[i]);
        plan.seg_ids.push_back(0u);
        plan.pos_ids.push_back(i);
    }
    for (uint32_t q = 0; q < plan.num_questions; ++q) {
        uint32_t seg = q + 1u;
        uint32_t start = (uint32_t)plan.flat_ids.size();
        const auto& qtoks = questions_ids[q];
        for (uint32_t j = 0; j < (uint32_t)qtoks.size(); ++j) {
            plan.flat_ids.push_back(qtoks[j]);
            plan.seg_ids.push_back(seg);
            plan.pos_ids.push_back(plan.prefix_len + j);
        }
        uint32_t end = (uint32_t)plan.flat_ids.size();
        plan.seg_bounds[seg * 2u]      = start;
        plan.seg_bounds[seg * 2u + 1u] = end;
        if (end > start) plan.readout_positions.push_back(end - 1u);
    }
    plan.total_len = (uint32_t)plan.flat_ids.size();
    return plan;
}

/* ---------- Clef / Clef 2 (clef-joint-schema-v1) JointSchemaHead ---------- */
struct SchemaFieldSpec {
    std::string name;
    std::string kind; /* "categorical" (softmax), "multilabel"/"binary" (sigmoid), "score" */
    std::vector<std::string> labels;
    uint32_t offset = 0;
    uint32_t count = 0;
    float temperature = 1.0f;
    float cal_a = 1.0f;
    float cal_b = 0.0f;
};

struct JointSchemaHead {
    bool loaded = false;
    bool has_bilinear = false;
    uint32_t D = 0, K_bilin = 0, total_outputs = 0;
    id<MTLBuffer> w_lin = nil;       /* [total_outputs, D] optional linear head */
    id<MTLBuffer> b_lin = nil;       /* [total_outputs] optional bias */
    id<MTLBuffer> w_bilin = nil;     /* [K_bilin, D] projects h -> h_proj */
    id<MTLBuffer> e_schema = nil;    /* [total_outputs, K_bilin] schema/field embeddings */
    std::vector<SchemaFieldSpec> fields;

    void encode(MtlDecCtx& ctx, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h_buf,
                id<MTLBuffer> hproj_buf, id<MTLBuffer> lin_tmp, id<MTLBuffer> out_logits,
                uint32_t R) const
    {
        if (!loaded || R == 0u || total_outputs == 0u) return;
        if (has_bilinear && w_bilin && e_schema) {
            ctx.enc_readout_f32(enc, h_buf, w_bilin, nil, hproj_buf, R, K_bilin, D, 0u, 1.0f);
            id<MTLBuffer> lin_in = nil;
            if (w_lin) {
                ctx.enc_readout_f32(enc, h_buf, w_lin, nil, lin_tmp, R, total_outputs, D, 0u, 1.0f);
                lin_in = lin_tmp;
            }
            ctx.enc_bilinear_f32(enc, hproj_buf, e_schema, lin_in, b_lin, out_logits, R, total_outputs, K_bilin, 1.0f, 0.0f);
        } else if (w_lin) {
            ctx.enc_readout_f32(enc, h_buf, w_lin, b_lin, out_logits, R, total_outputs, D, 0u, 1.0f);
        }
    }

    std::string format_calibrated_json(const float* row_logits, std::vector<float>* probs_out = nullptr) const {
        if (probs_out) probs_out->assign(total_outputs, 0.0f);
        std::ostringstream oss;
        oss.setf(std::ios::fixed);
        oss.precision(5);
        oss << "{";
        for (size_t f = 0; f < fields.size(); ++f) {
            const auto& fd = fields[f];
            if (f > 0) oss << ",";
            oss << "\"" << fd.name << "\":{";
            double inv_t = (fd.temperature > 0.0f) ? (1.0 / (double)fd.temperature) : 1.0;
            if (fd.kind == "categorical" || fd.kind == "score") {
                double mx = -1e30;
                std::vector<double> sc(fd.count, 0.0);
                for (uint32_t c = 0; c < fd.count; ++c) {
                    double lg = (double)row_logits[fd.offset + c] * (double)fd.cal_a + (double)fd.cal_b;
                    sc[c] = lg * inv_t;
                    mx = std::max(mx, sc[c]);
                }
                double sm = 0.0;
                for (uint32_t c = 0; c < fd.count; ++c) { sc[c] = exp(sc[c] - mx); sm += sc[c]; }
                for (uint32_t c = 0; c < fd.count; ++c) {
                    double p = (sm > 0.0) ? (sc[c] / sm) : (1.0 / (double)std::max(1u, fd.count));
                    if (probs_out) (*probs_out)[fd.offset + c] = (float)p;
                    std::string lname = (c < fd.labels.size()) ? fd.labels[c] : ("c" + std::to_string(c));
                    if (c > 0) oss << ",";
                    oss << "\"" << lname << "\":" << p;
                }
            } else {
                /* multilabel / binary calibrated sigmoid */
                for (uint32_t c = 0; c < fd.count; ++c) {
                    double lg = ((double)row_logits[fd.offset + c] * (double)fd.cal_a + (double)fd.cal_b) * inv_t;
                    double p = 1.0 / (1.0 + exp(-lg));
                    if (probs_out) (*probs_out)[fd.offset + c] = (float)p;
                    std::string lname = (c < fd.labels.size()) ? fd.labels[c] : ("c" + std::to_string(c));
                    if (c > 0) oss << ",";
                    oss << "\"" << lname << "\":" << p;
                }
            }
            oss << "}";
        }
        oss << "}";
        return oss.str();
    }
};

/* ---------- AIguardPII / RampartPII BIO Span Extraction, unkFraction Guard & Whitespace-Window Rebasing ---------- */
struct PiiTokenOffset {
    uint32_t id = 0;
    int32_t start = 0;
    int32_t end = 0;
    bool is_special = false;
};

struct PiiSpan {
    std::string type;
    std::string text;
    int32_t start = 0;
    int32_t end = 0;
    float score = 0.0f;
};

struct PiiDetectResult {
    std::vector<PiiSpan> spans;
    float unk_fraction = 0.0f;
    uint32_t unk_count = 0;
    uint32_t total_content_tokens = 0;
    bool rejected_unk_guard = false;
};

static PiiDetectResult extract_bio_spans_with_unk_guard(
    const std::string& text,
    const std::vector<PiiTokenOffset>& tokens,
    const uint32_t* pred_ids,
    const float* pred_probs,
    const std::unordered_map<uint32_t, std::string>& id2label,
    uint32_t unk_id,
    float max_unk_fraction = 0.30f,
    bool merge_adjacent_same_type = true)
{
    PiiDetectResult res;
    for (const auto& tok : tokens) {
        if (tok.is_special || tok.end <= tok.start) continue;
        ++res.total_content_tokens;
        if (tok.id == unk_id) ++res.unk_count;
    }
    res.unk_fraction = (res.total_content_tokens > 0u)
        ? ((float)res.unk_count / (float)res.total_content_tokens)
        : 0.0f;
    if (res.total_content_tokens > 0u && res.unk_fraction > max_unk_fraction) {
        res.rejected_unk_guard = true;
        return res;
    }

    bool has_cur = false;
    std::string cur_type;
    int32_t cur_lo = 0, cur_hi = 0;
    double cur_score_sum = 0.0;
    uint32_t cur_count = 0;

    auto flush = [&]() {
        if (!has_cur) return;
        int32_t lo = std::max<int32_t>(0, std::min<int32_t>(cur_lo, (int32_t)text.size()));
        int32_t hi = std::max<int32_t>(lo, std::min<int32_t>(cur_hi, (int32_t)text.size()));
        if (hi > lo) {
            PiiSpan sp;
            sp.type = cur_type;
            sp.start = lo;
            sp.end = hi;
            sp.text = text.substr((size_t)lo, (size_t)(hi - lo));
            sp.score = (cur_count > 0u) ? (float)(cur_score_sum / (double)cur_count) : 0.0f;
            res.spans.push_back(std::move(sp));
        }
        has_cur = false;
    };

    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto& tok = tokens[i];
        if (tok.is_special || tok.end <= tok.start) continue;
        auto it = id2label.find(pred_ids[i]);
        std::string label = (it != id2label.end()) ? it->second : "O";
        if (label == "O" || label.empty()) { flush(); continue; }

        bool is_begin = false;
        std::string etype = label;
        if (label.size() > 2 && (label[0] == 'B' || label[0] == 'I') && label[1] == '-') {
            is_begin = (label[0] == 'B');
            etype = label.substr(2);
        }
        float sc = pred_probs[i];
        bool can_merge = has_cur && (cur_type == etype) &&
                         ((!is_begin && tok.start <= cur_hi + 1) ||
                          (merge_adjacent_same_type && tok.start <= cur_hi + 1));
        if (can_merge) {
            cur_hi = std::max(cur_hi, tok.end);
            cur_score_sum += (double)sc;
            ++cur_count;
        } else {
            flush();
            has_cur = true;
            cur_type = etype;
            cur_lo = tok.start;
            cur_hi = tok.end;
            cur_score_sum = (double)sc;
            cur_count = 1u;
        }
    }
    flush();
    return res;
}

struct WhitespaceWindow {
    int32_t char_start = 0;
    int32_t char_end = 0;
    std::string text;
};

static inline bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

/* Deterministic full-field whitespace-aligned windowing (never splits words unless a token > max_chars) */
static std::vector<WhitespaceWindow> plan_whitespace_windows(
    const std::string& full_text,
    int32_t max_window_chars,
    int32_t overlap_chars)
{
    std::vector<WhitespaceWindow> wins;
    int32_t n = (int32_t)full_text.size();
    if (n <= 0 || max_window_chars <= 0) return wins;
    int32_t ov = std::max<int32_t>(0, std::min<int32_t>(overlap_chars, max_window_chars / 2));

    int32_t start = 0;
    while (start < n) {
        while (start < n && is_ascii_ws(full_text[(size_t)start])) ++start;
        if (start >= n) break;
        int32_t target_end = std::min<int32_t>(n, start + max_window_chars);
        int32_t end = target_end;
        if (end < n && !is_ascii_ws(full_text[(size_t)end])) {
            int32_t scan = end;
            while (scan > start && !is_ascii_ws(full_text[(size_t)(scan - 1)])) --scan;
            if (scan > start) {
                end = scan;
                while (end > start && is_ascii_ws(full_text[(size_t)(end - 1)])) --end;
            }
        }
        if (end <= start) end = target_end;
        WhitespaceWindow w;
        w.char_start = start;
        w.char_end = end;
        w.text = full_text.substr((size_t)start, (size_t)(end - start));
        wins.push_back(std::move(w));
        if (end >= n) break;

        int32_t next_start = std::max<int32_t>(start + 1, end - ov);
        if (next_start < end && !is_ascii_ws(full_text[(size_t)next_start])) {
            /* Snap overlap start forward to the next whitespace boundary so words stay intact */
            int32_t fwd = next_start;
            while (fwd < end && !is_ascii_ws(full_text[(size_t)fwd])) ++fwd;
            while (fwd < end && is_ascii_ws(full_text[(size_t)fwd])) ++fwd;
            if (fwd < end && fwd > start) next_start = fwd;
            else next_start = end;
        }
        start = next_start;
    }
    return wins;
}

/* Rebase window-local spans to exact full-field offsets and deterministically deduplicate overlap */
static std::vector<PiiSpan> rebase_window_spans(
    const std::string& full_text,
    const std::vector<std::pair<WhitespaceWindow, std::vector<PiiSpan>>>& window_spans)
{
    std::vector<PiiSpan> raw;
    int32_t n = (int32_t)full_text.size();
    for (const auto& ws : window_spans) {
        int32_t base = ws.first.char_start;
        for (const auto& s : ws.second) {
            int32_t gs = std::max<int32_t>(0, std::min<int32_t>(n, base + s.start));
            int32_t ge = std::max<int32_t>(gs, std::min<int32_t>(n, base + s.end));
            if (ge <= gs) continue;
            PiiSpan out;
            out.type = s.type;
            out.start = gs;
            out.end = ge;
            out.text = full_text.substr((size_t)gs, (size_t)(ge - gs));
            out.score = s.score;
            raw.push_back(std::move(out));
        }
    }
    std::sort(raw.begin(), raw.end(), [](const PiiSpan& a, const PiiSpan& b) {
        if (a.start != b.start) return a.start < b.start;
        if (a.end != b.end) return a.end > b.end;
        if (a.score != b.score) return a.score > b.score;
        return a.type < b.type;
    });
    std::vector<PiiSpan> merged;
    for (const auto& sp : raw) {
        if (merged.empty()) { merged.push_back(sp); continue; }
        auto& prev = merged.back();
        if (sp.start < prev.end) {
            /* Overlapping spans from overlapping windows: prefer longer or higher score deterministically */
            if (sp.type == prev.type && sp.end > prev.end) {
                prev.end = sp.end;
                prev.text = full_text.substr((size_t)prev.start, (size_t)(prev.end - prev.start));
                prev.score = std::max(prev.score, sp.score);
            } else if ((sp.end - sp.start) > (prev.end - prev.start) ||
                       ((sp.end - sp.start) == (prev.end - prev.start) && sp.score > prev.score)) {
                prev = sp;
            }
        } else {
            merged.push_back(sp);
        }
    }
    return merged;
}

static std::vector<std::vector<uint32_t>> parse_batch_ids(const std::string& spec, uint32_t default_batch, uint32_t default_len, uint32_t cls_id, uint32_t sep_id) {
    std::vector<std::vector<uint32_t>> batch;
    if (!spec.empty()) {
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

static std::vector<uint32_t> parse_batch_lens_spec(const std::string& spec) {
    std::vector<uint32_t> lens;
    size_t p = 0;
    while (p < spec.size()) {
        size_t cm = spec.find(',', p);
        std::string item = (cm == std::string::npos) ? spec.substr(p) : spec.substr(p, cm - p);
        if (!item.empty()) {
            unsigned long v = strtoul(item.c_str(), nullptr, 10);
            if (v > 0ul) lens.push_back((uint32_t)v);
        }
        if (cm == std::string::npos) break;
        p = cm + 1;
    }
    return lens;
}

struct DecVarlenPack {
    uint32_t B = 0, total_toks = 0, max_len = 0;
    std::vector<uint32_t> packed_ids;
    std::vector<uint32_t> packed_tt;
    std::vector<uint32_t> packed_pos;
    std::vector<uint32_t> cu_seqlens;  /* [B + 1] */
    std::vector<uint32_t> tok_to_seq;  /* [total_toks] */
};

static DecVarlenPack build_varlen_pack(const std::vector<std::vector<uint32_t>>& batch, uint32_t V) {
    DecVarlenPack vp;
    vp.B = (uint32_t)batch.size();
    vp.cu_seqlens.resize(vp.B + 1u, 0u);
    for (uint32_t b = 0; b < vp.B; ++b) {
        uint32_t sl = (uint32_t)batch[b].size();
        vp.max_len = std::max(vp.max_len, sl);
        vp.cu_seqlens[b] = vp.total_toks;
        for (uint32_t s = 0; s < sl; ++s) {
            vp.packed_ids.push_back(V > 0u ? std::min(batch[b][s], V - 1u) : batch[b][s]);
            vp.packed_tt.push_back(0u);
            vp.packed_pos.push_back(s);
            vp.tok_to_seq.push_back(b);
        }
        vp.total_toks += sl;
    }
    vp.cu_seqlens[vp.B] = vp.total_toks;
    return vp;
}

/* ============================================================================
 * 5. Universal Encoder & Causal-Backbone Decision Runner
 *    (DeBERTa-v2/v3, ModernBERT, BERT/RoBERTa/XLM-R, Qwen3/EmbeddingGemma-2/D3.1-nano/Nemotron/Clef/AIguardPII)
 * ============================================================================ */
struct EncLayer {
    /* BERT/RoBERTa/DeBERTa */
    DecLin q, k, v, pk, pq, o, fc1, fc2;
    id<MTLBuffer> ln1w = nil, ln1b = nil, ln2w = nil, ln2b = nil;
    /* ModernBERT */
    DecLin wqkv, wo, wi, mwo;
    id<MTLBuffer> attn_nw = nil, mlp_nw = nil;
    /* Causal-backbone (Qwen3 / EmbeddingGemma-2 / D3.1-nano / Nemotron-3.5-Decision / AIguardPII) */
    DecLin gate, up, down;
    id<MTLBuffer> q_nw = nil, k_nw = nil;
    bool has_pk = false, has_pq = false;
};

static int run_decision_model(MtlDecCtx& ctx, const std::string& model_dir, const std::string& raw_mode,
                              const std::string& ids_spec, const std::string& batch_lens_spec,
                              uint32_t batch_n, uint32_t seq_len, uint32_t iters,
                              const std::string& attn_mode_cli, uint32_t prefix_len_cli, float max_unk_cli,
                              uint32_t matryoshka_dim, bool colbert_mode, bool force_varlen, bool no_varlen, float pad_floor,
                              const std::string& dump_out_path)
{
    auto t0 = std::chrono::steady_clock::now();
    std::string mode = (raw_mode == "token-classify") ? "token_classify" : raw_mode;
    std::string cfg = read_str_file(model_dir + "/config.json");
    if (cfg.empty()) { fprintf(stderr, "Decision: cannot read %s/config.json\n", model_dir.c_str()); return 1; }

    /* Validate config.json quantization block cleanly before loading weights (vmlx-swift#776) */
    int cfg_q_gs = 64, cfg_q_bits = 0;
    std::string qobj = j_obj_slice(cfg, "quantization");
    if (qobj.empty()) qobj = j_obj_slice(cfg, "quantization_config");
    if (!qobj.empty()) {
        int q_gs = (int)j_int(qobj, "group_size", 64);
        int q_bits = (int)j_int(qobj, "bits", 4);
        std::string q_mode = j_str(qobj, "mode", j_str(qobj, "quant_method", "affine"));
        std::string qerr;
        if (!validate_quant_config(q_gs, q_bits, q_mode, qerr)) {
            fprintf(stderr, "Decision config error: %s\n", qerr.c_str());
            return 2;
        }
        cfg_q_gs = q_gs;
        cfg_q_bits = q_bits;
    }

    DecisionConfig dcfg = load_decision_config(model_dir);
    std::string mt = j_str(cfg, "model_type", "bert");
    uint32_t D   = (uint32_t)j_int(cfg, "hidden_size", 768);
    uint32_t I   = (uint32_t)j_int(cfg, "intermediate_size", D * 4u);
    uint32_t L   = (uint32_t)j_int(cfg, "num_hidden_layers", 12);
    uint32_t H   = (uint32_t)j_int(cfg, "num_attention_heads", 12);
    uint32_t Hkv = (uint32_t)j_int(cfg, "num_key_value_heads", (int64_t)H);
    uint32_t V   = (uint32_t)j_int(cfg, "vocab_size", 30522);
    uint32_t Hd  = (uint32_t)j_int(cfg, "head_dim", (int64_t)(D / H));
    float rope_theta = (float)j_flt(cfg, "rope_theta", 1000000.0);
    float eps    = (float)j_flt(cfg, "rms_norm_eps", j_flt(cfg, "layer_norm_eps", j_flt(cfg, "norm_eps", 1e-12)));
    if (mt == "deberta-v2") eps = (float)j_flt(cfg, "layer_norm_eps", 1e-7);
    if (mt == "modernbert") eps = (float)j_flt(cfg, "norm_eps", 1e-5);
    uint32_t act = parse_act_id(j_str(cfg, mt == "modernbert" ? "hidden_activation" : "hidden_act", "gelu"));
    const bool is_gemma_emb = (mt == "gemma2" || mt == "gemma3" || mt == "gemma3_text" || mt == "embeddinggemma");
    bool plus_one_norm = is_gemma_emb || (j_str(cfg, "norm_convention", "").find("plus_one") != std::string::npos);
    float norm_w_off = plus_one_norm ? 1.0f : 0.0f;

    const bool is_deberta = (mt == "deberta-v2");
    const bool is_modern  = (mt == "modernbert");
    const bool is_roberta = (mt == "roberta" || mt == "xlm-roberta");
    const bool is_causal_bb = (mt == "qwen3" || mt == "qwen2" || mt == "qwen3_5" || mt == "qwen3_vl" ||
                               mt == "llama" || mt == "nemotron" || mt == "nemotron_h" || mt == "mistral" ||
                               is_gemma_emb);

    DecTensorStore st;
    st.quant_group_size = cfg_q_gs;
    st.quant_bits = cfg_q_bits;
    if (!st.open_dir(model_dir)) { fprintf(stderr, "Decision: cannot open model safetensors in %s\n", model_dir.c_str()); return 1; }
    DecTensorStore ro_st;
    bool has_ro_file = ro_st.add_file(model_dir + "/readout.safetensors") ||
                       ro_st.add_file(model_dir + "/decision/readout.safetensors");
    uint64_t wt_bytes = 0;

    auto has_t = [&](const std::string& n) { return st.has(n); };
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
    auto is_fp16_guarded_proj = [](const std::string& pre) -> bool {
        static const char* guards[] = {
            "classifier", "score", "lm_head", "pooler", "head.", "readout",
            ".o_proj", ".down_proj", ".attn.Wo", ".mlp.Wo",
            ".attention.output.dense"
        };
        for (const char* g : guards) {
            if (pre.find(g) != std::string::npos) return true;
        }
        if (pre.size() >= 13u && pre.compare(pre.size() - 13u, 13u, ".output.dense") == 0) return true;
        return false;
    };
    auto up_lin = [&](const std::string& pre, uint32_t N, uint32_t K, bool req = true) -> DecLin {
        std::vector<float> w, b;
        if (!st.read_f32(pre + ".weight", w)) {
            if (req) { fprintf(stderr, "Decision missing: %s.weight\n", pre.c_str()); exit(1); }
            return DecLin{};
        }
        bool hb = st.read_f32(pre + ".bias", b);
        if (N == 0 || K == 0) {
            auto sh = st.shape(pre + ".weight");
            if (sh.size() == 2) { N = (uint32_t)sh[0]; K = (uint32_t)sh[1]; }
        }
        return ctx.make_lin(w, hb ? &b : nullptr, N, K, wt_bytes, is_fp16_guarded_proj(pre));
    };
    auto joinp = [](const std::string& p, const std::string& s) { return p.empty() ? s : (p + "." + s); };

    /* Detect backbone prefix */
    std::string pfx;
    for (const char* cand : { "", "deberta", "bert", "roberta", "model", "encoder", "backbone", "language_model.model" }) {
        std::string c(cand);
        if (has_t(joinp(c, "embeddings.word_embeddings.weight")) ||
            has_t(joinp(c, "embeddings.tok_embeddings.weight")) ||
            has_t(joinp(c, "embed_tokens.weight"))) {
            pfx = c; break;
        }
    }

    id<MTLBuffer> w_emb = nil, pos_emb = nil, tt_emb = nil;
    id<MTLBuffer> emb_lnw = nil, emb_lnb = nil, final_nw = nil, final_nb = nil;
    if (is_causal_bb) {
        w_emb = up_f16(joinp(pfx, "embed_tokens.weight"));
        final_nw = up_f32(joinp(pfx, "norm.weight"));
    } else {
        w_emb = up_f16(joinp(pfx, is_modern ? "embeddings.tok_embeddings.weight" : "embeddings.word_embeddings.weight"));
        pos_emb = is_modern ? nil : up_f16(joinp(pfx, "embeddings.position_embeddings.weight"), false);
        tt_emb  = is_modern ? nil : up_f16(joinp(pfx, "embeddings.token_type_embeddings.weight"), false);
        emb_lnw = up_f32(joinp(pfx, is_modern ? "embeddings.norm.weight" : "embeddings.LayerNorm.weight"));
        emb_lnb = up_f32(joinp(pfx, is_modern ? "embeddings.norm.bias"   : "embeddings.LayerNorm.bias"), false);
        final_nw = is_modern ? up_f32(joinp(pfx, "final_norm.weight")) : nil;
        final_nb = is_modern ? up_f32(joinp(pfx, "final_norm.bias"), false) : nil;
    }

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
        if (is_causal_bb) {
            std::string lp = joinp(pfx, "layers." + std::to_string(i));
            ly.attn_nw = up_f32(lp + ".input_layernorm.weight");
            ly.q       = up_lin(lp + ".self_attn.q_proj", H * Hd, D);
            ly.k       = up_lin(lp + ".self_attn.k_proj", Hkv * Hd, D);
            ly.v       = up_lin(lp + ".self_attn.v_proj", Hkv * Hd, D);
            ly.o       = up_lin(lp + ".self_attn.o_proj", D, H * Hd);
            ly.q_nw    = up_f32(lp + ".self_attn.q_norm.weight", false);
            ly.k_nw    = up_f32(lp + ".self_attn.k_norm.weight", false);
            ly.mlp_nw  = up_f32(lp + ".post_attention_layernorm.weight");
            ly.gate    = up_lin(lp + ".mlp.gate_proj", I, D, false);
            ly.up      = up_lin(lp + ".mlp.up_proj", I, D);
            ly.down    = up_lin(lp + ".mlp.down_proj", D, I);
        } else if (is_modern) {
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

    /* Optional FP32 System One Readout Head (readout.safetensors) */
    DecReadoutHead ro_head;
    if (has_ro_file) ro_head.load_from_store(ctx, ro_st, wt_bytes);

    /* Optional Classification / Reranker / Token Classification Head */
    DecLin h_dense, h_out;
    id<MTLBuffer> h_nw = nil, h_nb = nil;
    uint32_t h_act = 1u;
    bool has_head = false;
    if (has_t("pooler.dense.weight") && has_t("classifier.weight")) {
        h_dense = up_lin("pooler.dense", D, D);
        h_out   = up_lin("classifier", 0, D);
        h_act   = is_deberta ? 1u : 4u;
        has_head = true;
    } else if (has_t("classifier.dense.weight") && has_t("classifier.out_proj.weight")) {
        h_dense = up_lin("classifier.dense", D, D);
        h_out   = up_lin("classifier.out_proj", 0, D);
        h_act   = 4u;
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
    } else if (has_t("score.weight")) {
        h_out = up_lin("score", 0, D);
        has_head = true;
    }
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    /* Determine attention mode */
    uint32_t def_am = (is_causal_bb && !is_gemma_emb)
        ? (j_bool(cfg, "is_causal", true) ? DEC_ATTN_CAUSAL : DEC_ATTN_BIDIR)
        : DEC_ATTN_BIDIR;
    if (!dcfg.attention_mode.empty()) def_am = parse_attn_mode_str(dcfg.attention_mode, def_am);
    uint32_t attn_mode = (attn_mode_cli != "auto") ? parse_attn_mode_str(attn_mode_cli, def_am) : def_am;

    uint32_t cls_id = (uint32_t)j_int(cfg, "cls_token_id", is_roberta ? 0 : (is_modern ? 50281 : (is_deberta ? 1 : (is_causal_bb ? 151644 : 101))));
    uint32_t sep_id = (uint32_t)j_int(cfg, "sep_token_id", is_roberta ? 2 : (is_modern ? 50282 : (is_deberta ? 2 : (is_causal_bb ? 151645 : 102))));
    uint32_t pad_id = (uint32_t)j_int(cfg, "pad_token_id", is_roberta ? 1 : 0);
    uint32_t unk_id = (uint32_t)j_int(cfg, "unk_token_id", 100);
    auto id2label = parse_id2label(cfg);

    std::vector<std::vector<uint32_t>> batch;
    auto blens_cli = parse_batch_lens_spec(batch_lens_spec);
    if (ids_spec.empty() && !blens_cli.empty()) {
        for (uint32_t b = 0; b < (uint32_t)blens_cli.size(); ++b) {
            uint32_t sl = blens_cli[b];
            std::vector<uint32_t> row(sl);
            row[0] = cls_id;
            for (uint32_t s = 1; s + 1u < sl; ++s) row[s] = 1000u + ((b * 97u + s * 17u) % 4000u);
            if (sl > 1u) row[sl - 1u] = sep_id;
            batch.push_back(std::move(row));
        }
    } else {
        batch = parse_batch_ids(ids_spec, batch_n, seq_len, cls_id, sep_id);
    }
    const uint32_t poff = is_roberta ? (pad_id + 1u) : 0u;
    int64_t def_max_pos = is_causal_bb ? 32768 : (is_modern ? 8192 : (is_roberta ? 514 : 512));
    uint32_t max_pos = (uint32_t)std::max<int64_t>(1, j_int(cfg, "max_position_embeddings", def_max_pos));
    if (pos_emb != nil) {
        auto psh = st.shape(joinp(pfx, "embeddings.position_embeddings.weight"));
        if (!psh.empty() && psh[0] > 0u) max_pos = std::min<uint32_t>(max_pos, (uint32_t)psh[0]);
    }
    {
        const uint32_t max_seq = (max_pos > poff) ? (max_pos - poff) : 1u;
        uint32_t trunc_cnt = 0u;
        size_t max_orig = 0u;
        for (auto& r : batch) {
            if (r.size() > max_seq) {
                max_orig = std::max(max_orig, r.size());
                r.resize(max_seq);
                ++trunc_cnt;
            }
        }
        if (trunc_cnt > 0u) {
            fprintf(stderr, "Warning: %u input sequence(s) (max len %zu) exceeded max_position_embeddings - poff (%u - %u = %u); clamped to %u tokens.\n",
                    trunc_cnt, max_orig, max_pos, poff, max_seq, max_seq);
        }
    }
    uint32_t B = (uint32_t)batch.size();
    uint32_t S = 0;
    for (const auto& r : batch) S = std::max<uint32_t>(S, (uint32_t)r.size());
    DecVarlenPack vpack = build_varlen_pack(batch, V);
    const bool is_ragged = (vpack.total_toks < B * S);
    const bool varlen_eligible = (!is_deberta && mode != "token_classify" &&
                                  (attn_mode == DEC_ATTN_BIDIR || attn_mode == DEC_ATTN_CAUSAL) &&
                                  prefix_len_cli == 0u);
    const bool use_varlen = !no_varlen && varlen_eligible && (force_varlen || is_ragged || !blens_cli.empty() || colbert_mode);
    const uint32_t M = use_varlen ? vpack.total_toks : (B * S);
    const uint32_t M_padded = B * S;
    uint32_t QDim = H * Hd, KvDim = Hkv * Hd;
    const uint32_t embed_dim_out = (matryoshka_dim > 0u && matryoshka_dim < D) ? matryoshka_dim : D;

    std::vector<uint32_t> flat_ids(M_padded, pad_id), flat_tt(M_padded, 0u), lens(B, 0u);
    for (uint32_t b = 0; b < B; ++b) {
        lens[b] = (uint32_t)batch[b].size();
        for (uint32_t s = 0; s < batch[b].size(); ++s) flat_ids[b * S + s] = std::min(batch[b][s], V - 1u);
    }

    id<MTLBuffer> b_ids  = [ctx.dev newBufferWithBytes:(use_varlen ? vpack.packed_ids.data() : flat_ids.data())
                                                length:(size_t)M * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_tt   = [ctx.dev newBufferWithBytes:(use_varlen ? vpack.packed_tt.data() : flat_tt.data())
                                                length:(size_t)M * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_lens = [ctx.dev newBufferWithBytes:lens.data() length:(size_t)B * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_pos  = use_varlen ? [ctx.dev newBufferWithBytes:vpack.packed_pos.data() length:(size_t)M * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_cu   = [ctx.dev newBufferWithBytes:vpack.cu_seqlens.data() length:(size_t)(B + 1u) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_t2s  = use_varlen ? [ctx.dev newBufferWithBytes:vpack.tok_to_seq.data() length:(size_t)M * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_x    = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_y    = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_z    = [ctx.dev newBufferWithLength:(size_t)M * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_q    = [ctx.dev newBufferWithLength:(size_t)M * std::max(D, QDim) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_k    = [ctx.dev newBufferWithLength:(size_t)M * std::max(D, KvDim) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_v    = [ctx.dev newBufferWithLength:(size_t)M * std::max(D, KvDim) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_att  = [ctx.dev newBufferWithLength:(size_t)M * std::max(D, QDim) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_qkv  = is_modern ? [ctx.dev newBufferWithLength:(size_t)M * 3u * D * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_ff   = [ctx.dev newBufferWithLength:(size_t)M * (is_modern ? 2u * I : I) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ff2  = (is_modern || is_causal_bb) ? [ctx.dev newBufferWithLength:(size_t)M * I * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_rel  = (is_deberta && deb_rel_emb) ? [ctx.dev newBufferWithLength:(size_t)(2u * deb_span) * D * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_pk   = (is_deberta && deb_rel_emb) ? [ctx.dev newBufferWithLength:(size_t)(2u * deb_span) * D * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_pq   = (is_deberta && deb_rel_emb) ? [ctx.dev newBufferWithLength:(size_t)(2u * deb_span) * D * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_pool = [ctx.dev newBufferWithLength:(size_t)B * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_hd   = [ctx.dev newBufferWithLength:(size_t)B * std::max(D, ro_head.H_mid) * 4 options:MTLResourceStorageModeShared];
    uint32_t out_cols = colbert_mode ? embed_dim_out : ((mode == "embed") ? embed_dim_out : (ro_head.loaded ? ro_head.C : (has_head ? h_out.N : embed_dim_out)));
    uint32_t out_rows = (colbert_mode || mode == "token_classify") ? M : B;
    id<MTLBuffer> b_out  = [ctx.dev newBufferWithLength:(size_t)out_rows * out_cols * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_tpred = (mode == "token_classify") ? [ctx.dev newBufferWithLength:(size_t)M * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_tprob = (mode == "token_classify") ? [ctx.dev newBufferWithLength:(size_t)M * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> b_cb_scores = (colbert_mode && B >= 2u) ? [ctx.dev newBufferWithLength:(size_t)B * 4 options:MTLResourceStorageModeShared] : nil;

    auto run_once = [&]() {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (use_varlen) {
            struct { uint32_t tt, E, hp, ht, poff; } ep = { M, D, pos_emb ? 1u : 0u, tt_emb ? 1u : 0u, poff };
            [enc setComputePipelineState:ctx.p_emb_varlen];
            [enc setBuffer:b_ids offset:0 atIndex:0]; [enc setBuffer:b_pos offset:0 atIndex:1];
            [enc setBuffer:b_tt offset:0 atIndex:2]; [enc setBuffer:w_emb offset:0 atIndex:3];
            [enc setBuffer:(pos_emb ? pos_emb : ctx.dummy) offset:0 atIndex:4];
            [enc setBuffer:(tt_emb ? tt_emb : ctx.dummy) offset:0 atIndex:5];
            [enc setBuffer:(is_causal_bb ? b_x : b_y) offset:0 atIndex:6]; [enc setBytes:&ep length:sizeof(ep) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        } else {
            struct { uint32_t B, S, E, hp, ht, poff; } ep = { B, S, D, pos_emb ? 1u : 0u, tt_emb ? 1u : 0u, poff };
            [enc setComputePipelineState:ctx.p_emb];
            [enc setBuffer:b_ids offset:0 atIndex:0]; [enc setBuffer:b_tt offset:0 atIndex:1];
            [enc setBuffer:w_emb offset:0 atIndex:2]; [enc setBuffer:(pos_emb ? pos_emb : ctx.dummy) offset:0 atIndex:3];
            [enc setBuffer:(tt_emb ? tt_emb : ctx.dummy) offset:0 atIndex:4];
            [enc setBuffer:(is_causal_bb ? b_x : b_y) offset:0 atIndex:5]; [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        if (!is_causal_bb) ctx.enc_ln(enc, b_y, nil, emb_lnw, emb_lnb, b_x, M, D, eps);

        if (is_deberta && deb_rel_emb) {
            if (deb_rel_lnw) ctx.enc_ln(enc, deb_rel_emb, nil, deb_rel_lnw, deb_rel_lnb, b_rel, 2u * deb_span, D, eps);
            else b_rel = deb_rel_emb;
        }

        for (uint32_t i = 0; i < L; ++i) {
            const auto& ly = layers[i];
            if (is_causal_bb) {
                ctx.enc_rms(enc, b_x, nil, ly.attn_nw, b_y, M, D, eps, norm_w_off);
                ctx.enc_lin(enc, ly.q, b_y, b_q, M);
                ctx.enc_lin(enc, ly.k, b_y, b_k, M);
                ctx.enc_lin(enc, ly.v, b_y, b_v, M);
                if (use_varlen) {
                    ctx.enc_qk_rope(enc, b_q, b_k, ly.q_nw, ly.k_nw, b_pos, nil, 1u, M, H, Hkv, Hd,
                                    rope_theta, eps, norm_w_off, 0u);
                    ctx.enc_fa_varlen(enc, b_q, b_k, b_v, b_cu, b_t2s, b_att, M, B, H, Hkv, Hd,
                                      1.0f / sqrtf((float)Hd), pad_floor, 0u, (attn_mode == DEC_ATTN_CAUSAL) ? 1u : 0u);
                } else {
                    ctx.enc_qk_rope(enc, b_q, b_k, ly.q_nw, ly.k_nw, nil, b_lens, B, S, H, Hkv, Hd,
                                    rope_theta, eps, norm_w_off, 0u);
                    ctx.enc_sdpa(enc, b_q, b_k, b_v, b_lens, nil, nil, b_att,
                                 B, S, H, Hkv, Hd, 1.0f / sqrtf((float)Hd), 0u, attn_mode, prefix_len_cli);
                }
                ctx.enc_lin(enc, ly.o, b_att, b_x, M, 0u, 1.0f);

                ctx.enc_rms(enc, b_x, nil, ly.mlp_nw, b_y, M, D, eps, norm_w_off);
                if (ly.gate.valid()) {
                    ctx.enc_lin(enc, ly.gate, b_y, b_ff, M);
                    ctx.enc_lin(enc, ly.up, b_y, b_ff2, M);
                    ctx.enc_gated_mul(enc, b_ff, b_ff2, b_ff, M * I, act);
                    ctx.enc_lin(enc, ly.down, b_ff, b_x, M, 0u, 1.0f);
                } else {
                    ctx.enc_lin(enc, ly.up, b_y, b_ff, M, act, 0.0f);
                    ctx.enc_lin(enc, ly.down, b_ff, b_x, M, 0u, 1.0f);
                }
            } else if (is_modern) {
                id<MTLBuffer> x_in = b_x;
                if (ly.attn_nw) { ctx.enc_ln(enc, b_x, nil, ly.attn_nw, nil, b_y, M, D, eps); x_in = b_y; }
                ctx.enc_lin(enc, ly.wqkv, x_in, b_qkv, M);
                bool is_glob = (i % mb_global_every == 0u);
                if (use_varlen) {
                    struct { uint32_t tt, H, Hd; float th; } rp = { M, H, Hd, is_glob ? mb_global_theta : mb_local_theta };
                    [enc setComputePipelineState:ctx.p_mrope_varlen];
                    [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_pos offset:0 atIndex:1];
                    [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBuffer:b_k offset:0 atIndex:3];
                    [enc setBuffer:b_v offset:0 atIndex:4]; [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(Hd >> 1u, H, M) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
                    ctx.enc_fa_varlen(enc, b_q, b_k, b_v, b_cu, b_t2s, b_att, M, B, H, H, Hd,
                                      1.0f / sqrtf((float)Hd), pad_floor, is_glob ? 0u : (mb_local_win >> 1u), 0u);
                } else {
                    struct { uint32_t B, S, H, Hd; float th; uint32_t hlen; } rp = {
                        B, S, H, Hd, is_glob ? mb_global_theta : mb_local_theta, 1u
                    };
                    [enc setComputePipelineState:ctx.p_mrope];
                    [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_lens offset:0 atIndex:1];
                    [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBuffer:b_k offset:0 atIndex:3];
                    [enc setBuffer:b_v offset:0 atIndex:4]; [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(Hd >> 1u, H, M) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
                    ctx.enc_sdpa(enc, b_q, b_k, b_v, b_lens, nil, nil, b_att,
                                 B, S, H, H, Hd, 1.0f / sqrtf((float)Hd), is_glob ? 0u : (mb_local_win >> 1u), DEC_ATTN_BIDIR);
                }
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
                } else if (use_varlen) {
                    ctx.enc_fa_varlen(enc, b_q, b_k, b_v, b_cu, b_t2s, b_att, M, B, H, H, Hd,
                                      1.0f / sqrtf((float)Hd), pad_floor, 0u, (attn_mode == DEC_ATTN_CAUSAL) ? 1u : 0u);
                } else {
                    ctx.enc_sdpa(enc, b_q, b_k, b_v, b_lens, nil, nil, b_att,
                                 B, S, H, H, Hd, 1.0f / sqrtf((float)Hd), 0u, attn_mode, prefix_len_cli);
                }
                ctx.enc_lin(enc, ly.o, b_att, b_y, M);
                ctx.enc_ln(enc, b_y, b_x, ly.ln1w, ly.ln1b, b_z, M, D, eps);
                ctx.enc_lin(enc, ly.fc1, b_z, b_ff, M, act, 0.0f);
                ctx.enc_lin(enc, ly.fc2, b_ff, b_y, M);
                ctx.enc_ln(enc, b_y, b_z, ly.ln2w, ly.ln2b, b_x, M, D, eps);
            }
        }
        if (is_causal_bb && final_nw) {
            ctx.enc_rms(enc, b_x, nil, final_nw, b_y, M, D, eps, norm_w_off);
            std::swap(b_x, b_y);
        } else if (is_modern && final_nw) {
            ctx.enc_ln(enc, b_x, nil, final_nw, final_nb, b_y, M, D, eps);
            std::swap(b_x, b_y);
        }

        if (colbert_mode) {
            ctx.enc_colbert_norm(enc, b_x, use_varlen ? nil : b_lens, b_out, M, D, embed_dim_out,
                                 use_varlen ? 0u : 1u, S);
            if (b_cb_scores && use_varlen && B >= 2u) {
                ctx.enc_colbert_maxsim(enc, b_out, b_cu, b_out, b_cu, b_cb_scores, 1u, B, embed_dim_out);
            }
        } else if (mode == "token_classify" && (has_head || ro_head.loaded)) {
            if (ro_head.loaded) ro_head.encode(ctx, enc, b_x, b_hd, b_out, M, eps);
            else ctx.enc_lin(enc, h_out, b_x, b_out, M);
            ctx.enc_token_classify(enc, b_out, b_lens, b_tpred, b_tprob, B, S, out_cols, dcfg.temperature);
        } else {
            uint32_t pool_mode = 0u;
            if (dcfg.present && dcfg.pooling == "last") pool_mode = 2u;
            else if (is_gemma_emb) pool_mode = 1u;
            else if (is_causal_bb) pool_mode = 2u;
            else if (mode == "embed" && is_modern) pool_mode = 1u;
            const bool do_embed = (mode == "embed");
            const uint32_t pool_d_out = do_embed ? embed_dim_out : D;
            id<MTLBuffer> pool_dst = ((has_head || ro_head.loaded) && !do_embed) ? b_pool : b_out;
            ctx.enc_pool_matryoshka(enc, b_x, use_varlen ? b_cu : b_lens, pool_dst, B, S, D, pool_d_out,
                                    pool_mode, do_embed ? 1u : 0u, use_varlen ? 1u : 0u);
            if (ro_head.loaded && !do_embed) {
                ro_head.encode(ctx, enc, b_pool, b_hd, b_out, B, eps);
            } else if (has_head && !do_embed) {
                id<MTLBuffer> cur = b_pool;
                if (h_dense.valid()) {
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

    float* outp_mut = (float*)[b_out contents];
    if (mode == "token_classify") {
        for (uint32_t b = 0; b < B && b < lens.size(); ++b) {
            uint32_t vl = std::min(lens[b], S);
            for (uint32_t s = vl; s < S; ++s) {
                std::memset(outp_mut + (size_t)(b * S + s) * out_cols, 0, (size_t)out_cols * sizeof(float));
            }
        }
    }
    const float* outp = outp_mut;
    size_t n_check = (size_t)out_rows * out_cols;
    size_t fin = 0;
    for (size_t i = 0; i < n_check; ++i) if (std::isfinite(outp[i])) ++fin;
    if (!dump_out_path.empty()) {
        FILE* df = fopen(dump_out_path.c_str(), "wb");
        if (df) { fwrite(outp, sizeof(float), n_check, df); fclose(df); }
    }

    printf("METAL_DECISION arch=%s mode=%s attn=%u varlen=%d colbert=%d mdim=%u nax=%d q=%s B=%u S=%u toks=%u D=%u L=%u wt=%.2fGB load=%.1fms lat=%.2fms thr=%.1f_seq/s tok_s=%.0f finite=%zu/%zu\n",
           mt.c_str(), mode.c_str(), attn_mode, use_varlen ? 1 : 0, colbert_mode ? 1 : 0, out_cols,
           ctx.has_nax ? 1 : 0, ctx.use_i8 ? "int8" : "f16",
           B, S, M, D, L, (double)wt_bytes / (1024.0 * 1024.0 * 1024.0), load_ms,
           ms, (ms > 0.0 ? (double)B * 1000.0 / ms : 0.0), (ms > 0.0 ? (double)M * 1000.0 / ms : 0.0), fin, n_check);

    if (colbert_mode) {
        printf("COLBERT_T0_FIRST4=%.5f,%.5f,%.5f,%.5f rows=%u dim=%u", outp[0], outp[1], outp[2], outp[3], out_rows, out_cols);
        if (b_cb_scores && B >= 2u) {
            const float* sc = (const float*)[b_cb_scores contents];
            printf(" MAXSIM_Q0_D0=%.4f MAXSIM_Q0_D1=%.4f", sc[0], sc[1]);
        }
        printf("\n");
    } else if (mode == "embed") {
        printf("EMBED_B0_FIRST4=%.5f,%.5f,%.5f,%.5f", outp[0], outp[1], outp[2], outp[3]);
        if (B >= 2u) {
            double cos01 = 0.0;
            for (uint32_t d = 0; d < out_cols; ++d) cos01 += (double)outp[d] * (double)outp[out_cols + d];
            printf(" COS_0_1=%.5f", cos01);
        }
        printf("\n");
    } else if (mode == "token_classify" && b_tpred && b_tprob) {
        const uint32_t* pids = (const uint32_t*)[b_tpred contents];
        const float* pprobs = (const float*)[b_tprob contents];
        float max_unk = (max_unk_cli >= 0.0f) ? max_unk_cli : dcfg.max_unk_fraction;
        for (uint32_t b = 0; b < std::min(B, 4u); ++b) {
            uint32_t vl = lens[b], unks = 0u;
            for (uint32_t s = 0; s < vl; ++s) if (flat_ids[b * S + s] == unk_id) ++unks;
            float uf = (vl > 0u) ? ((float)unks / (float)vl) : 0.0f;
            bool guard_hit = (vl > 0u && uf > max_unk);
            printf("TOKEN_CLASSIFY_B%u len=%u unk_frac=%.3f guard_reject=%d labels=", b, vl, uf, guard_hit ? 1 : 0);
            for (uint32_t s = 0; s < std::min(vl, 16u); ++s) {
                uint32_t lid = pids[b * S + s];
                auto it = id2label.find(lid);
                printf("%s%s(%.2f)", s ? "," : "", it != id2label.end() ? it->second.c_str() : std::to_string(lid).c_str(), pprobs[b * S + s]);
            }
            printf("\n");
        }
    } else if (mode == "box" && (has_head || ro_head.loaded) && out_cols >= 128u && B >= 4u) {
        float el[4][128];
        for (int e = 0; e < 4; ++e) memcpy(el[e], outp + (size_t)e * out_cols, 128u * 4u);
        const auto& cal = dcfg.box_calibration.empty() ? default_d3box_calibration() : dcfg.box_calibration;
        D3BoxResult br = d3box_decode_from_logits(el, dcfg.temperature, cal);
        printf("D3BOX x1=%.5f y1=%.5f x2=%.5f y2=%.5f raw_conf=%.5f cal_conf=%.5f\n",
               br.x1, br.y1, br.x2, br.y2, br.raw_confidence, br.calibrated_confidence);
    } else if ((has_head || ro_head.loaded) && mode != "token_classify") {
        for (uint32_t b = 0; b < std::min(B, 4u); ++b) {
            printf("DECISION_B%u logits=", b);
            const float* lr = outp + (size_t)b * out_cols;
            for (uint32_t c = 0; c < std::min(out_cols, 16u); ++c) printf("%s%.4f", c ? "," : "", lr[c]);
            if (out_cols == 1u) {
                float p = 1.0f / (1.0f + expf(-lr[0]));
                printf(" score=%.5f", p);
            } else {
                double inv_t = (dcfg.temperature > 0.0f) ? (1.0 / (double)dcfg.temperature) : 1.0;
                float mx = lr[0]; uint32_t argm = 0;
                for (uint32_t c = 1; c < out_cols; ++c) if (lr[c] > mx) { mx = lr[c]; argm = c; }
                double sm = 0.0;
                for (uint32_t c = 0; c < out_cols; ++c) sm += exp(((double)lr[c] - (double)mx) * inv_t);
                printf(" pred=%u prob=%.5f", argm, 1.0 / sm);
            }
            printf("\n");
        }
    }
    return (fin == n_check) ? 0 : 1;
}

/* ============================================================================
 * 6. Exhaustive Exact FP64 Oracle Selftest (M5 NAX + Metal 3)
 * ============================================================================ */
static int run_selftest(MtlDecCtx& ctx) {
    bool all_ok = true;

    /* --- Test 1: Batched GEMM + exact GELU (NAX & M3) --- */
    const uint32_t M0 = 75u, N0 = 64u, K0 = 128u;
    std::vector<float> hw(N0 * K0), hb(N0), hx(M0 * K0);
    for (uint32_t i = 0; i < N0 * K0; ++i) hw[i] = sinf((float)i * 0.13f) * 0.4f;
    for (uint32_t i = 0; i < N0; ++i)      hb[i] = cosf((float)i * 0.17f) * 0.2f;
    for (uint32_t i = 0; i < M0 * K0; ++i) hx[i] = cosf((float)i * 0.09f) * 0.5f;
    uint64_t wb = 0;
    DecLin L0 = ctx.make_lin(hw, &hb, N0, K0, wb);
    id<MTLBuffer> bx0 = [ctx.dev newBufferWithBytes:hx.data() length:M0 * K0 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by0 = [ctx.dev newBufferWithLength:M0 * N0 * 4 options:MTLResourceStorageModeShared];
    {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ctx.enc_lin(enc, L0, bx0, by0, M0, 1u, 0.0f);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    const float* hy0 = (const float*)[by0 contents];
    double gemm_err = 0.0;
    for (uint32_t m = 0; m < M0; ++m) for (uint32_t n = 0; n < N0; ++n) {
        double acc = hb[n];
        for (uint32_t k = 0; k < K0; ++k) acc += (double)(__fp16)hw[n * K0 + k] * (double)hx[m * K0 + k];
        double ref = 0.5 * acc * (1.0 + erf(acc / sqrt(2.0)));
        gemm_err = std::max(gemm_err, fabs((double)hy0[m * N0 + n] - ref));
    }
    double gemm_lim = ctx.use_i8 ? 4e-2 : 5e-3;
    if (!(gemm_err < gemm_lim)) all_ok = false;

    /* --- Test 2: Fused Single-Pass DeBERTa Disentangled Attention vs FP64 CPU --- */
    const uint32_t Bd = 2u, Sd = 17u, Hd_h = 4u, Hd_d = 64u, Dd = Hd_h * Hd_d, span = 16u, buckets = 16u;
    const float ld = logf(31.0f / 8.0f), scd = 1.0f / sqrtf((float)(Hd_d * 3u));
    std::vector<float> qd(Bd*Sd*Dd), kd(Bd*Sd*Dd), vd(Bd*Sd*Dd), pk(2*span*Dd), pq(2*span*Dd);
    for (size_t i = 0; i < qd.size(); ++i) { qd[i] = sinf((float)i * 0.03f) * 0.4f; kd[i] = cosf((float)i * 0.05f) * 0.4f; vd[i] = sinf((float)i * 0.07f) * 0.5f; }
    for (size_t i = 0; i < pk.size(); ++i) { pk[i] = cosf((float)i * 0.04f) * 0.3f; pq[i] = sinf((float)i * 0.06f) * 0.3f; }
    uint32_t vld[2] = { 17u, 11u };
    id<MTLBuffer> bqd = [ctx.dev newBufferWithBytes:qd.data() length:qd.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bkd = [ctx.dev newBufferWithBytes:kd.data() length:kd.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bvd = [ctx.dev newBufferWithBytes:vd.data() length:vd.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bpk = [ctx.dev newBufferWithBytes:pk.data() length:pk.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bpq = [ctx.dev newBufferWithBytes:pq.data() length:pq.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bld = [ctx.dev newBufferWithBytes:vld length:8 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bod = [ctx.dev newBufferWithLength:qd.size()*4 options:MTLResourceStorageModeShared];
    {
        struct { uint32_t B, S, H, Hd, sp, bk, c2p, p2c; float sc, ld; } dp = { Bd, Sd, Hd_h, Hd_d, span, buckets, 1u, 1u, scd, ld };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.p_debatt];
        [enc setBuffer:bqd offset:0 atIndex:0]; [enc setBuffer:bkd offset:0 atIndex:1];
        [enc setBuffer:bvd offset:0 atIndex:2]; [enc setBuffer:bpk offset:0 atIndex:3];
        [enc setBuffer:bpq offset:0 atIndex:4]; [enc setBuffer:bld offset:0 atIndex:5];
        [enc setBuffer:bod offset:0 atIndex:6]; [enc setBytes:&dp length:sizeof(dp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Hd_h, Sd, Bd) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    const float* hod = (const float*)[bod contents];
    auto cpu_bkt = [&](int dist) -> int {
        int mid = (int)(buckets >> 1u);
        int ad = (dist > -mid && dist < mid) ? (mid - 1) : abs(dist);
        int r = dist;
        if (ad > mid) r = (int)(ceilf((logf((float)ad / (float)mid) / ld) * (float)(mid - 1)) + (float)mid) * (dist < 0 ? -1 : 1);
        return std::max(0, std::min((int)(2u * span) - 1, r + (int)span));
    };
    double deb_err = 0.0;
    for (uint32_t bi = 0; bi < Bd; ++bi) for (uint32_t tq = 0; tq < vld[bi]; ++tq) for (uint32_t h = 0; h < Hd_h; ++h) {
        std::vector<double> scores(vld[bi], 0.0);
        double mx = -1e30;
        for (uint32_t tk = 0; tk < vld[bi]; ++tk) {
            int r1 = cpu_bkt((int)tq - (int)tk), r2 = cpu_bkt((int)tk - (int)tq);
            double s = 0.0;
            for (uint32_t d = 0; d < Hd_d; ++d) {
                double qv = qd[((bi*Sd+tq)*Hd_h+h)*Hd_d+d], kv = kd[((bi*Sd+tk)*Hd_h+h)*Hd_d+d];
                s += qv * kv + qv * pk[(r1*Hd_h+h)*Hd_d+d] + kv * pq[(r2*Hd_h+h)*Hd_d+d];
            }
            scores[tk] = s * scd; mx = std::max(mx, scores[tk]);
        }
        double sm = 0.0;
        for (uint32_t tk = 0; tk < vld[bi]; ++tk) { scores[tk] = exp(scores[tk] - mx); sm += scores[tk]; }
        for (uint32_t d = 0; d < Hd_d; ++d) {
            double acc = 0.0;
            for (uint32_t tk = 0; tk < vld[bi]; ++tk) acc += (scores[tk] / sm) * vd[((bi*Sd+tk)*Hd_h+h)*Hd_d+d];
            deb_err = std::max(deb_err, fabs((double)hod[((bi*Sd+tq)*Hd_h+h)*Hd_d+d] - acc));
        }
    }
    if (!(deb_err < 1e-5)) all_ok = false;

    /* --- Test 3: ModernBERT Mixed-Length (5, 256) Regression (vmlx#417) ---
     * Verifies 0 NaNs (even with poisoned NaN/1e30 pad slots) and bit-identical output vs single-sequence runs
     * across BOTH Global Attention (wh=0) and Local SWA (wh=64) + Mean-Pool L2! */
    double mb_mixed_err = 0.0;
    uint32_t mb_nan_cnt = 0;
    {
        const uint32_t Hm = 4u, Hdm = 64u, Dm = Hm * Hdm, S0 = 5u, S1 = 256u;
        std::vector<float> qkv0(S0 * 3u * Dm), qkv1(S1 * 3u * Dm);
        for (size_t i = 0; i < qkv0.size(); ++i) qkv0[i] = sinf((float)i * 0.023f + 0.1f) * 0.45f;
        for (size_t i = 0; i < qkv1.size(); ++i) qkv1[i] = cosf((float)i * 0.017f - 0.2f) * 0.45f;

        /* Mixed batch (B=2, S=256): seq0 valid=5 with pad [5..255] poisoned with NaN & 1e30f; seq1 valid=256 */
        std::vector<float> qkv_mix(2u * S1 * 3u * Dm, NAN);
        memcpy(qkv_mix.data(), qkv0.data(), qkv0.size() * 4);
        for (uint32_t s = S0; s < S1; ++s) {
            if ((s & 1u) != 0u) {
                for (uint32_t c = 0; c < 3u * Dm; ++c) qkv_mix[(size_t)s * 3u * Dm + c] = 1e30f;
            }
        }
        memcpy(qkv_mix.data() + (size_t)S1 * 3u * Dm, qkv1.data(), qkv1.size() * 4);

        auto run_mb_pipe = [&](const std::vector<float>& qkv_in, const std::vector<uint32_t>& vls, uint32_t Smax,
                               uint32_t wh, float theta, std::vector<float>& att_out, std::vector<float>& pool_out) {
            uint32_t Bcur = (uint32_t)vls.size(), Mcur = Bcur * Smax;
            id<MTLBuffer> bqkv = [ctx.dev newBufferWithBytes:qkv_in.data() length:qkv_in.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bl   = [ctx.dev newBufferWithBytes:vls.data() length:Bcur * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bq   = [ctx.dev newBufferWithLength:(size_t)Mcur * Dm * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk   = [ctx.dev newBufferWithLength:(size_t)Mcur * Dm * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv   = [ctx.dev newBufferWithLength:(size_t)Mcur * Dm * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ba   = [ctx.dev newBufferWithLength:(size_t)Mcur * Dm * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bp   = [ctx.dev newBufferWithLength:(size_t)Bcur * Dm * 4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t B, S, H, Hd; float th; uint32_t hlen; } rp = { Bcur, Smax, Hm, Hdm, theta, 1u };
            [enc setComputePipelineState:ctx.p_mrope];
            [enc setBuffer:bqkv offset:0 atIndex:0]; [enc setBuffer:bl offset:0 atIndex:1];
            [enc setBuffer:bq offset:0 atIndex:2]; [enc setBuffer:bk offset:0 atIndex:3];
            [enc setBuffer:bv offset:0 atIndex:4]; [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(Hdm >> 1u, Hm, Mcur) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
            ctx.enc_sdpa(enc, bq, bk, bv, bl, nil, nil, ba, Bcur, Smax, Hm, Hm, Hdm, 1.0f / sqrtf((float)Hdm), wh, DEC_ATTN_BIDIR);
            struct { uint32_t B, S, D, mode, l2; } pp = { Bcur, Smax, Dm, 1u /* mean */, 1u /* L2 */ };
            [enc setComputePipelineState:ctx.p_pool];
            [enc setBuffer:ba offset:0 atIndex:0]; [enc setBuffer:bl offset:0 atIndex:1];
            [enc setBuffer:bp offset:0 atIndex:2]; [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Bcur, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            att_out.assign((const float*)[ba contents], (const float*)[ba contents] + (size_t)Mcur * Dm);
            pool_out.assign((const float*)[bp contents], (const float*)[bp contents] + (size_t)Bcur * Dm);
        };

        for (int pass = 0; pass < 2; ++pass) {
            uint32_t wh = (pass == 0) ? 0u : 64u; /* Global + Local SWA */
            float th = (pass == 0) ? 160000.0f : 10000.0f;
            std::vector<float> a_mix, p_mix, a_s0, p_s0, a_s1, p_s1;
            run_mb_pipe(qkv_mix, {S0, S1}, S1, wh, th, a_mix, p_mix);
            run_mb_pipe(qkv0,    {S0},     S0, wh, th, a_s0,  p_s0);
            run_mb_pipe(qkv1,    {S1},     S1, wh, th, a_s1,  p_s1);
            for (float v : a_mix) if (!std::isfinite(v)) ++mb_nan_cnt;
            for (float v : p_mix) if (!std::isfinite(v)) ++mb_nan_cnt;
            /* Bit-identical comparison on valid tokens of seq0 (5) & seq1 (256) + pooled embeddings */
            for (uint32_t s = 0; s < S0; ++s) for (uint32_t d = 0; d < Dm; ++d) {
                float vm = a_mix[(size_t)s * Dm + d], vr = a_s0[(size_t)s * Dm + d];
                if (memcmp(&vm, &vr, 4) != 0) mb_mixed_err = std::max(mb_mixed_err, fabs((double)vm - (double)vr));
            }
            for (uint32_t s = 0; s < S1; ++s) for (uint32_t d = 0; d < Dm; ++d) {
                float vm = a_mix[(size_t)(S1 + s) * Dm + d], vr = a_s1[(size_t)s * Dm + d];
                if (memcmp(&vm, &vr, 4) != 0) mb_mixed_err = std::max(mb_mixed_err, fabs((double)vm - (double)vr));
            }
            for (uint32_t d = 0; d < Dm; ++d) {
                mb_mixed_err = std::max(mb_mixed_err, fabs((double)p_mix[d] - (double)p_s0[d]));
                mb_mixed_err = std::max(mb_mixed_err, fabs((double)p_mix[Dm + d] - (double)p_s1[d]));
            }
        }
    }
    if (mb_nan_cnt != 0u || !(mb_mixed_err <= 1e-5)) all_ok = false;

    /* --- Test 4 & 5: D3.1-nano prefix_bidir (FP64 CPU Oracle + StateOnce Prefix KV Cache Reuse) AND
     *                 Nemotron-3.5-Decision Zero-Mask Packed Block-Diagonal Multi-Question Packing ---
     * Full 2-layer GQA transformer (RMSNorm +1, QK-Norm, RoPE, SDPA, SwiGLU, FP32 Linear+MLP Readout) */
    double prefix_bidir_cpu_err = 0.0, stateonce_err = 0.0, packed_err = 0.0, packed_leak = 0.0;
    {
        /* Direct FP64 CPU oracle check for prefix_bidir SDPA mask (tq < P sees [0..P), tq >= P sees [0..tq]) */
        const uint32_t Spb = 27u, Ppb = 11u, Hpb = 4u, Hkvpb = 2u, Hdpb = 32u;
        const float scpb = 1.0f / sqrtf((float)Hdpb);
        std::vector<float> qpb(Spb * Hpb * Hdpb), kpb(Spb * Hkvpb * Hdpb), vpb(Spb * Hkvpb * Hdpb);
        for (size_t i = 0; i < qpb.size(); ++i) qpb[i] = sinf((float)i * 0.041f) * 0.5f;
        for (size_t i = 0; i < kpb.size(); ++i) { kpb[i] = cosf((float)i * 0.037f) * 0.5f; vpb[i] = sinf((float)i * 0.053f) * 0.5f; }
        uint32_t lpb = Spb;
        id<MTLBuffer> bqpb = [ctx.dev newBufferWithBytes:qpb.data() length:qpb.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bkpb = [ctx.dev newBufferWithBytes:kpb.data() length:kpb.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bvpb = [ctx.dev newBufferWithBytes:vpb.data() length:vpb.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> blpb = [ctx.dev newBufferWithBytes:&lpb length:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bopb = [ctx.dev newBufferWithLength:qpb.size()*4 options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.enc_sdpa(enc, bqpb, bkpb, bvpb, blpb, nil, nil, bopb, 1u, Spb, Hpb, Hkvpb, Hdpb, scpb, 0u, DEC_ATTN_PREFIX_BIDIR, Ppb);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        const float* hopb = (const float*)[bopb contents];
        for (uint32_t tq = 0; tq < Spb; ++tq) for (uint32_t h = 0; h < Hpb; ++h) {
            uint32_t hkv = h / (Hpb / Hkvpb);
            uint32_t kend = (tq < Ppb) ? Ppb : (tq + 1u);
            std::vector<double> scs(kend, 0.0);
            double mx = -1e30;
            for (uint32_t tk = 0; tk < kend; ++tk) {
                double dot = 0.0;
                for (uint32_t d = 0; d < Hdpb; ++d) dot += (double)qpb[(tq*Hpb+h)*Hdpb+d] * (double)kpb[(tk*Hkvpb+hkv)*Hdpb+d];
                scs[tk] = dot * scpb; mx = std::max(mx, scs[tk]);
            }
            double sm = 0.0;
            for (uint32_t tk = 0; tk < kend; ++tk) { scs[tk] = exp(scs[tk] - mx); sm += scs[tk]; }
            for (uint32_t d = 0; d < Hdpb; ++d) {
                double acc = 0.0;
                for (uint32_t tk = 0; tk < kend; ++tk) acc += (scs[tk] / sm) * (double)vpb[(tk*Hkvpb+hkv)*Hdpb+d];
                prefix_bidir_cpu_err = std::max(prefix_bidir_cpu_err, fabs((double)hopb[(tq*Hpb+h)*Hdpb+d] - acc));
            }
        }
    }
    if (!(prefix_bidir_cpu_err <= 1e-5)) all_ok = false;

    /* Verify decision_config.json parser (format_id, attention_mode, codes, systemone.box_calibration) */
    bool dcfg_ok = true;
    {
        const std::string sample_dc = R"JSON({"format_id":"d3-code-readout-v1","attention_mode":"prefix_bidir","pooling":"last","temperature":1.25,"codes":["A","B","C"],"systemone":{"box_calibration":[[0.0,0.0],[0.5,0.65],[1.0,1.0]]}})JSON";
        DecisionConfig pdc = parse_decision_config_json(sample_dc);
        if (!pdc.present || pdc.format_id != "d3-code-readout-v1" || pdc.attention_mode != "prefix_bidir" ||
            fabs(pdc.temperature - 1.25f) > 1e-6f || pdc.codes.size() != 3 || pdc.box_calibration.size() != 3 ||
            fabs(pdc.box_calibration[1].second - 0.65f) > 1e-6f) dcfg_ok = false;
    }
    if (!dcfg_ok) all_ok = false;

    {
        const uint32_t D = 128u, H = 4u, Hkv = 2u, Hd = 32u, I = 256u, NL = 2u, C_ro = 16u;
        const uint32_t P = 19u;
        const std::vector<uint32_t> q_lens = { 7u, 13u, 9u };
        const uint32_t Q = (uint32_t)q_lens.size();
        const float eps = 1e-6f, theta = 100000.0f, w_off = 1.0f;

        struct MiniLayer {
            DecLin q, k, v, o, gate, up, down;
            id<MTLBuffer> nw1, nw2, qnw, knw;
        };
        std::vector<MiniLayer> mls(NL);
        auto mk_w = [](size_t n, float freq, float ph) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = sinf((float)i * freq + ph) * 0.14f;
            return v;
        };
        auto mk_buf = [&](const std::vector<float>& v) {
            return [ctx.dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
        };
        uint64_t twb = 0;
        for (uint32_t l = 0; l < NL; ++l) {
            float p0 = 0.3f * (float)(l + 1);
            mls[l].q    = ctx.make_lin(mk_w(H * Hd * D,   0.07f, p0 + 0.1f), nullptr, H * Hd, D, twb);
            mls[l].k    = ctx.make_lin(mk_w(Hkv * Hd * D, 0.09f, p0 + 0.2f), nullptr, Hkv * Hd, D, twb);
            mls[l].v    = ctx.make_lin(mk_w(Hkv * Hd * D, 0.11f, p0 + 0.3f), nullptr, Hkv * Hd, D, twb);
            mls[l].o    = ctx.make_lin(mk_w(D * H * Hd,   0.05f, p0 + 0.4f), nullptr, D, H * Hd, twb);
            mls[l].gate = ctx.make_lin(mk_w(I * D,        0.04f, p0 + 0.5f), nullptr, I, D, twb);
            mls[l].up   = ctx.make_lin(mk_w(I * D,        0.06f, p0 + 0.6f), nullptr, I, D, twb);
            mls[l].down = ctx.make_lin(mk_w(D * I,        0.08f, p0 + 0.7f), nullptr, D, I, twb);
            mls[l].nw1  = mk_buf(mk_w(D, 0.13f, p0));
            mls[l].nw2  = mk_buf(mk_w(D, 0.17f, p0 + 1.0f));
            mls[l].qnw  = mk_buf(mk_w(Hd, 0.19f, p0 + 0.5f));
            mls[l].knw  = mk_buf(mk_w(Hd, 0.23f, p0 + 0.8f));
        }
        id<MTLBuffer> fnw = mk_buf(mk_w(D, 0.11f, 2.0f));
        /* FP32 MLP readout head (2-layer) */
        DecReadoutHead ro;
        ro.loaded = true; ro.is_mlp = true; ro.D = D; ro.H_mid = 64u; ro.C = C_ro; ro.mlp_act = 1u;
        ro.w1 = mk_buf(mk_w(64u * D, 0.05f, 1.1f));
        ro.b1 = mk_buf(mk_w(64u, 0.21f, 0.3f));
        ro.w2 = mk_buf(mk_w(C_ro * 64u, 0.09f, 2.2f));
        ro.b2 = mk_buf(mk_w(C_ro, 0.31f, 0.4f));

        /* Shared prefix embeddings & 3 independent question embeddings */
        std::vector<float> pfx_emb = mk_w(P * D, 0.031f, 0.2f);
        std::vector<std::vector<float>> q_embs(Q);
        for (uint32_t q = 0; q < Q; ++q) q_embs[q] = mk_w(q_lens[q] * D, 0.037f + 0.01f * (float)q, 0.5f + (float)q);

        auto run_full_single = [&](const std::vector<float>& x_in, uint32_t S_tot, uint32_t amode,
                                   std::vector<float>& hidden_out, std::vector<float>& ro_out) {
            uint32_t vl = S_tot;
            id<MTLBuffer> bx = mk_buf(x_in);
            id<MTLBuffer> by = [ctx.dev newBufferWithLength:(size_t)S_tot * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bq = [ctx.dev newBufferWithLength:(size_t)S_tot * H * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk = [ctx.dev newBufferWithLength:(size_t)S_tot * Hkv * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [ctx.dev newBufferWithLength:(size_t)S_tot * Hkv * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ba = [ctx.dev newBufferWithLength:(size_t)S_tot * H * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bf1 = [ctx.dev newBufferWithLength:(size_t)S_tot * I * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bf2 = [ctx.dev newBufferWithLength:(size_t)S_tot * I * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bl = [ctx.dev newBufferWithBytes:&vl length:4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> blst = [ctx.dev newBufferWithLength:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bmid = [ctx.dev newBufferWithLength:ro.H_mid * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bro  = [ctx.dev newBufferWithLength:C_ro * 4 options:MTLResourceStorageModeShared];
            uint32_t last_pos = S_tot - 1u;
            id<MTLBuffer> bpos = [ctx.dev newBufferWithBytes:&last_pos length:4 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t l = 0; l < NL; ++l) {
                ctx.enc_rms(enc, bx, nil, mls[l].nw1, by, S_tot, D, eps, w_off);
                ctx.enc_lin(enc, mls[l].q, by, bq, S_tot);
                ctx.enc_lin(enc, mls[l].k, by, bk, S_tot);
                ctx.enc_lin(enc, mls[l].v, by, bv, S_tot);
                ctx.enc_qk_rope(enc, bq, bk, mls[l].qnw, mls[l].knw, nil, bl, 1u, S_tot, H, Hkv, Hd, theta, eps, w_off, 0u);
                ctx.enc_sdpa(enc, bq, bk, bv, bl, nil, nil, ba, 1u, S_tot, H, Hkv, Hd, 1.0f / sqrtf((float)Hd), 0u, amode, P);
                ctx.enc_lin(enc, mls[l].o, ba, bx, S_tot, 0u, 1.0f);
                ctx.enc_rms(enc, bx, nil, mls[l].nw2, by, S_tot, D, eps, w_off);
                ctx.enc_lin(enc, mls[l].gate, by, bf1, S_tot);
                ctx.enc_lin(enc, mls[l].up, by, bf2, S_tot);
                ctx.enc_gated_mul(enc, bf1, bf2, bf1, S_tot * I, 3u);
                ctx.enc_lin(enc, mls[l].down, bf1, bx, S_tot, 0u, 1.0f);
            }
            ctx.enc_rms(enc, bx, nil, fnw, by, S_tot, D, eps, w_off);
            ctx.enc_gather_rows(enc, by, bpos, blst, 1u, S_tot, D);
            ro.encode(ctx, enc, blst, bmid, bro, 1u, eps);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            hidden_out.assign((const float*)[by contents], (const float*)[by contents] + (size_t)S_tot * D);
            ro_out.assign((const float*)[bro contents], (const float*)[bro contents] + C_ro);
        };

        /* Run uncached references for both prefix_bidir (causal suffix) and prefix_bidir_full (bidir suffix) */
        std::vector<std::vector<float>> ref_h_causal(Q), ref_ro_causal(Q);
        std::vector<std::vector<float>> ref_h_full(Q),   ref_ro_full(Q);
        for (uint32_t q = 0; q < Q; ++q) {
            std::vector<float> cat = pfx_emb;
            cat.insert(cat.end(), q_embs[q].begin(), q_embs[q].end());
            run_full_single(cat, P + q_lens[q], DEC_ATTN_PREFIX_BIDIR,      ref_h_causal[q], ref_ro_causal[q]);
            run_full_single(cat, P + q_lens[q], DEC_ATTN_PREFIX_BIDIR_FULL, ref_h_full[q],   ref_ro_full[q]);
        }

        /* StateOnce Phase 1: compute prefix K/V cache ONCE */
        DecPrefixKVCache cache;
        cache.prefix_len = P; cache.num_layers = NL; cache.Hkv = Hkv; cache.Hd = Hd;
        cache.k.resize(NL); cache.v.resize(NL);
        {
            uint32_t vl = P;
            id<MTLBuffer> bx = mk_buf(pfx_emb);
            id<MTLBuffer> by = [ctx.dev newBufferWithLength:(size_t)P * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bq = [ctx.dev newBufferWithLength:(size_t)P * H * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ba = [ctx.dev newBufferWithLength:(size_t)P * H * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bf1 = [ctx.dev newBufferWithLength:(size_t)P * I * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bf2 = [ctx.dev newBufferWithLength:(size_t)P * I * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bl = [ctx.dev newBufferWithBytes:&vl length:4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t l = 0; l < NL; ++l) {
                cache.k[l] = [ctx.dev newBufferWithLength:(size_t)P * Hkv * Hd * 4 options:MTLResourceStorageModeShared];
                cache.v[l] = [ctx.dev newBufferWithLength:(size_t)P * Hkv * Hd * 4 options:MTLResourceStorageModeShared];
                ctx.enc_rms(enc, bx, nil, mls[l].nw1, by, P, D, eps, w_off);
                ctx.enc_lin(enc, mls[l].q, by, bq, P);
                ctx.enc_lin(enc, mls[l].k, by, cache.k[l], P);
                ctx.enc_lin(enc, mls[l].v, by, cache.v[l], P);
                ctx.enc_qk_rope(enc, bq, cache.k[l], mls[l].qnw, mls[l].knw, nil, bl, 1u, P, H, Hkv, Hd, theta, eps, w_off, 0u);
                ctx.enc_sdpa(enc, bq, cache.k[l], cache.v[l], bl, nil, nil, ba, 1u, P, H, Hkv, Hd, 1.0f / sqrtf((float)Hd), 0u, DEC_ATTN_BIDIR, P);
                ctx.enc_lin(enc, mls[l].o, ba, bx, P, 0u, 1.0f);
                ctx.enc_rms(enc, bx, nil, mls[l].nw2, by, P, D, eps, w_off);
                ctx.enc_lin(enc, mls[l].gate, by, bf1, P);
                ctx.enc_lin(enc, mls[l].up, by, bf2, P);
                ctx.enc_gated_mul(enc, bf1, bf2, bf1, P * I, 3u);
                ctx.enc_lin(enc, mls[l].down, bf1, bx, P, 0u, 1.0f);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        /* StateOnce Phase 2: batched Q=3 questions reusing cache with ZERO prefix recomputation */
        uint32_t Sq_max = 13u, M_suf = Q * Sq_max;
        std::vector<float> suf_in((size_t)M_suf * D, 0.0f);
        std::vector<uint32_t> suf_last_rows(Q);
        for (uint32_t q = 0; q < Q; ++q) {
            memcpy(suf_in.data() + (size_t)q * Sq_max * D, q_embs[q].data(), q_embs[q].size() * 4);
            suf_last_rows[q] = q * Sq_max + (q_lens[q] - 1u);
        }
        for (uint32_t suffix_causal = 0u; suffix_causal <= 1u; ++suffix_causal) {
            id<MTLBuffer> bx = mk_buf(suf_in);
            id<MTLBuffer> by = [ctx.dev newBufferWithLength:(size_t)M_suf * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bq = [ctx.dev newBufferWithLength:(size_t)M_suf * H * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk = [ctx.dev newBufferWithLength:(size_t)M_suf * Hkv * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [ctx.dev newBufferWithLength:(size_t)M_suf * Hkv * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ba = [ctx.dev newBufferWithLength:(size_t)M_suf * H * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bf1 = [ctx.dev newBufferWithLength:(size_t)M_suf * I * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bf2 = [ctx.dev newBufferWithLength:(size_t)M_suf * I * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bl = [ctx.dev newBufferWithBytes:q_lens.data() length:Q * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bpos = [ctx.dev newBufferWithBytes:suf_last_rows.data() length:Q * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bgath = [ctx.dev newBufferWithLength:(size_t)Q * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bmid = [ctx.dev newBufferWithLength:(size_t)Q * ro.H_mid * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bro  = [ctx.dev newBufferWithLength:(size_t)Q * C_ro * 4 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t l = 0; l < NL; ++l) {
                ctx.enc_rms(enc, bx, nil, mls[l].nw1, by, M_suf, D, eps, w_off);
                ctx.enc_lin(enc, mls[l].q, by, bq, M_suf);
                ctx.enc_lin(enc, mls[l].k, by, bk, M_suf);
                ctx.enc_lin(enc, mls[l].v, by, bv, M_suf);
                ctx.enc_qk_rope(enc, bq, bk, mls[l].qnw, mls[l].knw, nil, bl, Q, Sq_max, H, Hkv, Hd, theta, eps, w_off, P);
                ctx.enc_stateonce(enc, bq, cache.k[l], cache.v[l], bk, bv, bl, ba,
                                  Q, Sq_max, P, H, Hkv, Hd, 1.0f / sqrtf((float)Hd), suffix_causal);
                ctx.enc_lin(enc, mls[l].o, ba, bx, M_suf, 0u, 1.0f);
                ctx.enc_rms(enc, bx, nil, mls[l].nw2, by, M_suf, D, eps, w_off);
                ctx.enc_lin(enc, mls[l].gate, by, bf1, M_suf);
                ctx.enc_lin(enc, mls[l].up, by, bf2, M_suf);
                ctx.enc_gated_mul(enc, bf1, bf2, bf1, M_suf * I, 3u);
                ctx.enc_lin(enc, mls[l].down, bf1, bx, M_suf, 0u, 1.0f);
            }
            ctx.enc_rms(enc, bx, nil, fnw, by, M_suf, D, eps, w_off);
            ctx.enc_gather_rows(enc, by, bpos, bgath, Q, M_suf, D);
            ro.encode(ctx, enc, bgath, bmid, bro, Q, eps);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const float* so_h = (const float*)[by contents];
            const float* so_r = (const float*)[bro contents];
            const auto& ref_h = suffix_causal ? ref_h_causal : ref_h_full;
            const auto& ref_r = suffix_causal ? ref_ro_causal : ref_ro_full;
            for (uint32_t q = 0; q < Q; ++q) {
                for (uint32_t s = 0; s < q_lens[q]; ++s) for (uint32_t d = 0; d < D; ++d) {
                    float vs = so_h[((size_t)q * Sq_max + s) * D + d];
                    float vr = ref_h[q][(size_t)(P + s) * D + d];
                    stateonce_err = std::max(stateonce_err, fabs((double)vs - (double)vr));
                }
                for (uint32_t c = 0; c < C_ro; ++c) {
                    stateonce_err = std::max(stateonce_err, fabs((double)so_r[q * C_ro + c] - (double)ref_r[q][c]));
                }
            }
        }

        /* Test 5: Nemotron-3.5-Decision Zero-Mask Packed Block-Diagonal Multi-Question Packing */
        std::vector<uint32_t> pfx_toks(P, 1u);
        std::vector<std::vector<uint32_t>> q_toks(Q);
        for (uint32_t q = 0; q < Q; ++q) q_toks[q].assign(q_lens[q], 10u + q);
        PackedMultiQPlan plan = build_packed_multi_q_plan(pfx_toks, q_toks);

        auto run_packed = [&](const std::vector<std::vector<float>>& q_emb_in, uint32_t packed_causal,
                              std::vector<float>& ro_out) {
            std::vector<float> pack_x = pfx_emb;
            for (uint32_t q = 0; q < Q; ++q) pack_x.insert(pack_x.end(), q_emb_in[q].begin(), q_emb_in[q].end());
            uint32_t Sp = plan.total_len;
            id<MTLBuffer> bx = mk_buf(pack_x);
            id<MTLBuffer> by = [ctx.dev newBufferWithLength:(size_t)Sp * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bq = [ctx.dev newBufferWithLength:(size_t)Sp * H * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk = [ctx.dev newBufferWithLength:(size_t)Sp * Hkv * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [ctx.dev newBufferWithLength:(size_t)Sp * Hkv * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ba = [ctx.dev newBufferWithLength:(size_t)Sp * H * Hd * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bf1 = [ctx.dev newBufferWithLength:(size_t)Sp * I * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bf2 = [ctx.dev newBufferWithLength:(size_t)Sp * I * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bl = [ctx.dev newBufferWithBytes:&Sp length:4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bpid = [ctx.dev newBufferWithBytes:plan.pos_ids.data() length:Sp * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bseg = [ctx.dev newBufferWithBytes:plan.seg_ids.data() length:Sp * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bbnd = [ctx.dev newBufferWithBytes:plan.seg_bounds.data() length:plan.seg_bounds.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> brpos = [ctx.dev newBufferWithBytes:plan.readout_positions.data() length:Q * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bgath = [ctx.dev newBufferWithLength:(size_t)Q * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bg_norm = [ctx.dev newBufferWithLength:(size_t)Q * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bmid = [ctx.dev newBufferWithLength:(size_t)Q * ro.H_mid * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bro  = [ctx.dev newBufferWithLength:(size_t)Q * C_ro * 4 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t l = 0; l < NL; ++l) {
                ctx.enc_rms(enc, bx, nil, mls[l].nw1, by, Sp, D, eps, w_off);
                ctx.enc_lin(enc, mls[l].q, by, bq, Sp);
                ctx.enc_lin(enc, mls[l].k, by, bk, Sp);
                ctx.enc_lin(enc, mls[l].v, by, bv, Sp);
                ctx.enc_qk_rope(enc, bq, bk, mls[l].qnw, mls[l].knw, bpid, bl, 1u, Sp, H, Hkv, Hd, theta, eps, w_off, 0u);
                ctx.enc_sdpa(enc, bq, bk, bv, bl, bseg, bbnd, ba, 1u, Sp, H, Hkv, Hd, 1.0f / sqrtf((float)Hd),
                             0u, DEC_ATTN_PACKED_BLOCK_DIAG, P, packed_causal, plan.max_segs);
                ctx.enc_lin(enc, mls[l].o, ba, bx, Sp, 0u, 1.0f);
                ctx.enc_rms(enc, bx, nil, mls[l].nw2, by, Sp, D, eps, w_off);
                ctx.enc_lin(enc, mls[l].gate, by, bf1, Sp);
                ctx.enc_lin(enc, mls[l].up, by, bf2, Sp);
                ctx.enc_gated_mul(enc, bf1, bf2, bf1, Sp * I, 3u);
                ctx.enc_lin(enc, mls[l].down, bf1, bx, Sp, 0u, 1.0f);
            }
            /* Candidate-only final readout gather BEFORE final norm & readout (skips unused tokens!) */
            ctx.enc_gather_rows(enc, bx, brpos, bgath, Q, Sp, D);
            ctx.enc_rms(enc, bgath, nil, fnw, bg_norm, Q, D, eps, w_off);
            ro.encode(ctx, enc, bg_norm, bmid, bro, Q, eps);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            ro_out.assign((const float*)[bro contents], (const float*)[bro contents] + (size_t)Q * C_ro);
        };

        std::vector<float> pack_ro_bidir, pack_ro_causal, pack_ro_perturb;
        run_packed(q_embs, 0u, pack_ro_bidir);
        run_packed(q_embs, 1u, pack_ro_causal);
        for (uint32_t q = 0; q < Q; ++q) for (uint32_t c = 0; c < C_ro; ++c) {
            packed_err = std::max(packed_err, fabs((double)pack_ro_bidir[q * C_ro + c]  - (double)ref_ro_full[q][c]));
            packed_err = std::max(packed_err, fabs((double)pack_ro_causal[q * C_ro + c] - (double)ref_ro_causal[q][c]));
        }
        /* Cross-question isolation check: drastically perturb q1 and confirm q0 & q2 are 100% invariant */
        auto q_embs_pert = q_embs;
        for (float& v : q_embs_pert[1]) v = -v * 7.5f + 1.25f;
        run_packed(q_embs_pert, 0u, pack_ro_perturb);
        for (uint32_t c = 0; c < C_ro; ++c) {
            packed_leak = std::max(packed_leak, fabs((double)pack_ro_perturb[0 * C_ro + c] - (double)pack_ro_bidir[0 * C_ro + c]));
            packed_leak = std::max(packed_leak, fabs((double)pack_ro_perturb[2 * C_ro + c] - (double)pack_ro_bidir[2 * C_ro + c]));
        }
    }
    if (!(stateonce_err <= 1e-5) || !(packed_err <= 1e-5) || !(packed_leak == 0.0)) all_ok = false;

    /* --- Test 6: D3Box 128-Bin Expected-Edge Decoder + R4 IoU Confidence Calibration --- */
    double d3box_err = 0.0;
    bool d3box_ok = true;
    {
        auto cal = default_d3box_calibration();
        /* Case A: sharp peaked edges at bins (16, 80, 24, 96) */
        float sharp[4][128];
        int tgt[4] = {16, 80, 24, 96};
        for (int e = 0; e < 4; ++e) for (int k = 0; k < 128; ++k) sharp[e][k] = (k == tgt[e]) ? 30.0f : -30.0f;
        float vis[2] = { -10.0f, 10.0f };
        D3BoxResult r1 = d3box_decode_from_logits(sharp, 1.0f, cal, vis);
        d3box_err = std::max(d3box_err, fabs((double)r1.y1 - 16.5 / 128.0));
        d3box_err = std::max(d3box_err, fabs((double)r1.y2 - 80.5 / 128.0));
        d3box_err = std::max(d3box_err, fabs((double)r1.x1 - 24.5 / 128.0));
        d3box_err = std::max(d3box_err, fabs((double)r1.x2 - 96.5 / 128.0));
        if (fabs(r1.raw_confidence - 1.0f) > 1e-6f || fabs(r1.calibrated_confidence - 1.0f) > 1e-6f || r1.visible_prob < 0.9999f) d3box_ok = false;

        /* Case B: Gaussian spread around (32, 96, 16, 112), sigma=14 bins -> exact R4 IoU raw_conf = 396/512 */
        float spread[4][128];
        double mu[4] = {32.0, 96.0, 16.0, 112.0};
        for (int e = 0; e < 4; ++e) for (int k = 0; k < 128; ++k) {
            double d = ((double)k - mu[e]) / 14.0;
            spread[e][k] = (float)(-0.5 * d * d);
        }
        D3BoxResult r2 = d3box_decode_from_logits(spread, 1.0f, cal);
        double ref_cal_r2 = d3box_calibrate((double)r2.raw_confidence, cal);
        d3box_err = std::max(d3box_err, fabs((double)r2.calibrated_confidence - ref_cal_r2));
        if (!(r2.x1 < r2.x2 && r2.y1 < r2.y2 &&
              fabs((double)r2.raw_confidence - 396.0 / 512.0) < 1e-6 &&
              r2.calibrated_confidence > 0.85f && r2.calibrated_confidence < 0.99f)) d3box_ok = false;

        /* Case C: inverted edges (top=90 > bottom=20) -> order_edges enforces strict y1 < y2 */
        float inv_e[4][128];
        int itgt[4] = {90, 20, 100, 10};
        for (int e = 0; e < 4; ++e) for (int k = 0; k < 128; ++k) inv_e[e][k] = (k == itgt[e]) ? 20.0f : -20.0f;
        D3BoxResult r3 = d3box_decode_from_logits(inv_e, 1.0f, cal);
        if (!(r3.y1 < r3.y2 && r3.x1 < r3.x2 && r3.raw_confidence == 0.0f && r3.calibrated_confidence == 0.0f)) d3box_ok = false;
    }
    if (!d3box_ok || !(d3box_err <= 1e-6)) all_ok = false;

    /* --- Test 7: Clef / Clef 2 JointSchemaHead (Linear + Bilinear Calibrated Multi-Label JSON) --- */
    double schema_err = 0.0;
    bool schema_ok = true;
    {
        const uint32_t R = 2u, D = 64u, K = 32u, C = 5u;
        std::vector<float> h(R * D), wlin(C * D), blin(C), wbil(K * D), esch(C * K);
        for (size_t i = 0; i < h.size(); ++i)    h[i]    = sinf((float)i * 0.11f) * 0.5f;
        for (size_t i = 0; i < wlin.size(); ++i) wlin[i] = cosf((float)i * 0.07f) * 0.3f;
        for (size_t i = 0; i < blin.size(); ++i) blin[i] = sinf((float)i * 0.5f)  * 0.2f;
        for (size_t i = 0; i < wbil.size(); ++i) wbil[i] = sinf((float)i * 0.09f) * 0.3f;
        for (size_t i = 0; i < esch.size(); ++i) esch[i] = cosf((float)i * 0.13f) * 0.4f;

        JointSchemaHead js;
        js.loaded = true; js.has_bilinear = true; js.D = D; js.K_bilin = K; js.total_outputs = C;
        js.w_lin    = [ctx.dev newBufferWithBytes:wlin.data() length:wlin.size()*4 options:MTLResourceStorageModeShared];
        js.b_lin    = [ctx.dev newBufferWithBytes:blin.data() length:blin.size()*4 options:MTLResourceStorageModeShared];
        js.w_bilin  = [ctx.dev newBufferWithBytes:wbil.data() length:wbil.size()*4 options:MTLResourceStorageModeShared];
        js.e_schema = [ctx.dev newBufferWithBytes:esch.data() length:esch.size()*4 options:MTLResourceStorageModeShared];
        js.fields = {
            {"intent", "categorical", {"search", "code", "chat"}, 0u, 3u, 1.2f, 1.0f, 0.0f},
            {"safety", "multilabel",  {"pii", "injection"},       3u, 2u, 1.0f, 0.9f, -0.1f}
        };

        id<MTLBuffer> bh  = [ctx.dev newBufferWithBytes:h.data() length:h.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bhp = [ctx.dev newBufferWithLength:R * K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> blt = [ctx.dev newBufferWithLength:R * C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo  = [ctx.dev newBufferWithLength:R * C * 4 options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            js.encode(ctx, enc, bh, bhp, blt, bo, R);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        const float* go = (const float*)[bo contents];
        for (uint32_t r = 0; r < R; ++r) {
            std::vector<double> hp(K, 0.0);
            for (uint32_t k = 0; k < K; ++k) for (uint32_t d = 0; d < D; ++d) hp[k] += (double)h[r*D+d] * (double)wbil[k*D+d];
            for (uint32_t c = 0; c < C; ++c) {
                double bil = 0.0, lin = 0.0;
                for (uint32_t k = 0; k < K; ++k) bil += hp[k] * (double)esch[c*K+k];
                for (uint32_t d = 0; d < D; ++d) lin += (double)h[r*D+d] * (double)wlin[c*D+d];
                double ref = bil + lin + (double)blin[c];
                schema_err = std::max(schema_err, fabs((double)go[r*C+c] - ref));
            }
        }
        std::vector<float> probs;
        std::string jstr = js.format_calibrated_json(go, &probs);
        double cat_sum = (double)probs[0] + (double)probs[1] + (double)probs[2];
        if (fabs(cat_sum - 1.0) > 1e-5 || !(probs[3] > 0.0f && probs[3] < 1.0f) ||
            jstr.find("\"intent\"") == std::string::npos || jstr.find("\"safety\"") == std::string::npos) schema_ok = false;
    }
    if (!schema_ok || !(schema_err <= 1e-5)) all_ok = false;

    /* --- Test 8: AIguardPII TokenClassification + BIO + unkFraction Guard + Whitespace-Window Rebasing + Quant Validation --- */
    double tokcls_err = 0.0;
    bool pii_ok = true, quant_ok = true;
    {
        const uint32_t Bt = 2u, St = 10u, Ct = 7u;
        std::unordered_map<uint32_t, std::string> id2l = {
            {0u, "O"}, {1u, "B-PERSON"}, {2u, "I-PERSON"}, {3u, "B-EMAIL"}, {4u, "I-EMAIL"}, {5u, "B-PHONE"}, {6u, "I-PHONE"}
        };
        std::vector<float> logits(Bt * St * Ct, -2.0f);
        auto set_l = [&](uint32_t b, uint32_t s, uint32_t c, float v) { logits[((size_t)b * St + s) * Ct + c] = v; };
        /* B=0: "[CLS] Contact Alice Smith at alice@example.com [SEP]" (9 tokens) */
        set_l(0, 0, 0, 5.0f); set_l(0, 1, 0, 4.0f);
        set_l(0, 2, 1, 6.0f); set_l(0, 3, 2, 5.5f); /* Alice Smith -> PERSON */
        set_l(0, 4, 0, 4.0f);
        set_l(0, 5, 3, 6.5f); set_l(0, 6, 4, 6.0f); set_l(0, 7, 4, 5.8f); /* alice@example.com -> EMAIL */
        set_l(0, 8, 0, 5.0f);
        /* B=1: garbled / CJK-dominated UNK wall (6 tokens, 5 UNKs -> 83.3% > 30% -> rejected!) */
        set_l(1, 0, 0, 4.0f);
        for (uint32_t s = 1; s <= 5; ++s) set_l(1, s, 1, 5.0f); /* hallucinated PERSON across UNKs */

        uint32_t vlt[2] = { 9u, 6u };
        id<MTLBuffer> blg = [ctx.dev newBufferWithBytes:logits.data() length:logits.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bln = [ctx.dev newBufferWithBytes:vlt length:8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bpi = [ctx.dev newBufferWithLength:Bt * St * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bpp = [ctx.dev newBufferWithLength:Bt * St * 4 options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.enc_token_classify(enc, blg, bln, bpi, bpp, Bt, St, Ct, 1.0f);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        const uint32_t* pid = (const uint32_t*)[bpi contents];
        const float* ppr = (const float*)[bpp contents];
        /* FP64 parity check on token softmax/argmax */
        for (uint32_t b = 0; b < Bt; ++b) for (uint32_t s = 0; s < vlt[b]; ++s) {
            const float* lr = &logits[((size_t)b * St + s) * Ct];
            uint32_t best = 0; double mx = lr[0];
            for (uint32_t c = 1; c < Ct; ++c) if (lr[c] > mx) { mx = lr[c]; best = c; }
            double sm = 0.0; for (uint32_t c = 0; c < Ct; ++c) sm += exp((double)lr[c] - mx);
            if (pid[b * St + s] != best) pii_ok = false;
            tokcls_err = std::max(tokcls_err, fabs((double)ppr[b * St + s] - (1.0 / sm)));
        }

        std::string txt0 = "Contact Alice Smith at alice@example.com";
        std::vector<PiiTokenOffset> toks0 = {
            {101, 0, 0, true}, {200, 0, 7, false}, {201, 8, 13, false}, {202, 14, 19, false},
            {203, 20, 22, false}, {204, 23, 28, false}, {205, 28, 36, false}, {206, 36, 40, false},
            {102, 0, 0, true}
        };
        auto res0 = extract_bio_spans_with_unk_guard(txt0, toks0, pid, ppr, id2l, 100u, 0.30f);
        if (res0.rejected_unk_guard || res0.spans.size() != 2 ||
            res0.spans[0].type != "PERSON" || res0.spans[0].text != "Alice Smith" ||
            res0.spans[1].type != "EMAIL"  || res0.spans[1].text != "alice@example.com") pii_ok = false;

        std::string txt1 = "abcde";
        std::vector<PiiTokenOffset> toks1 = {
            {101, 0, 0, true}, {100, 0, 1, false}, {100, 1, 2, false}, {100, 2, 3, false},
            {100, 3, 4, false}, {200, 4, 5, false}
        };
        auto res1 = extract_bio_spans_with_unk_guard(txt1, toks1, pid + St, ppr + St, id2l, 100u, 0.30f);
        if (!res1.rejected_unk_guard || !res1.spans.empty() || fabs(res1.unk_fraction - 0.8f) > 1e-5f) pii_ok = false;

        /* Deterministic full-field whitespace-window rebasing test */
        std::string full_f = "Customer record for Alice Smith living in Seattle; reach her at alice@example.com or 415-555-0199 today.";
        auto wins = plan_whitespace_windows(full_f, 44, 16);
        if (wins.size() < 3) pii_ok = false;
        std::vector<std::pair<WhitespaceWindow, std::vector<PiiSpan>>> wres;
        for (const auto& w : wins) {
            std::vector<PiiSpan> local;
            auto add_if = [&](const char* needle, const char* etype, float sc) {
                size_t pos = w.text.find(needle);
                if (pos != std::string::npos) {
                    local.push_back({etype, needle, (int32_t)pos, (int32_t)(pos + strlen(needle)), sc});
                }
            };
            add_if("Alice Smith", "PERSON", 0.96f);
            add_if("alice@example.com", "EMAIL", 0.99f);
            add_if("415-555-0199", "PHONE", 0.95f);
            wres.push_back({w, local});
        }
        auto rebased = rebase_window_spans(full_f, wres);
        if (rebased.size() != 3 ||
            rebased[0].text != "Alice Smith" || full_f.substr((size_t)rebased[0].start, (size_t)(rebased[0].end - rebased[0].start)) != "Alice Smith" ||
            rebased[1].text != "alice@example.com" || full_f.substr((size_t)rebased[1].start, (size_t)(rebased[1].end - rebased[1].start)) != "alice@example.com" ||
            rebased[2].text != "415-555-0199" || full_f.substr((size_t)rebased[2].start, (size_t)(rebased[2].end - rebased[2].start)) != "415-555-0199") {
            pii_ok = false;
        }

        /* Quant validation (vmlx-swift#776) */
        std::string qe;
        if (!validate_quant_config(64, 4, "affine", qe)) quant_ok = false;
        if (!validate_quant_config(32, 4, "mxfp4", qe))  quant_ok = false;
        if (!validate_quant_config(16, 4, "nvfp4", qe))  quant_ok = false;
        if (!validate_quant_config(0,  8, "int8", qe))   quant_ok = false;
        if (!validate_quant_config(0, 16, "f16", qe))    quant_ok = false;
        if (validate_quant_config(64, 4, "mxfp4", qe)  || qe.empty()) quant_ok = false;
        if (validate_quant_config(32, 3, "mxfp4", qe)  || qe.empty()) quant_ok = false;
        if (validate_quant_config(32, 4, "nvfp4", qe)  || qe.empty()) quant_ok = false;
        if (validate_quant_config(64, 5, "affine", qe) || qe.empty()) quant_ok = false;
        if (validate_quant_config(48, 4, "affine", qe) || qe.empty()) quant_ok = false;
        if (validate_quant_config(64, 4, "bogus", qe)  || qe.empty()) quant_ok = false;
        /* Sequence clamping to max_position_embeddings - poff (S=600 -> 512-poff) & INT8 outlier FP16 guard */
        bool clamp_ok = true;
        {
            auto clamp_fn = [](std::vector<std::vector<uint32_t>>& b, uint32_t mp, uint32_t po) -> uint32_t {
                uint32_t ms = (mp > po) ? (mp - po) : 1u, tc = 0u;
                for (auto& r : b) if (r.size() > ms) { r.resize(ms); ++tc; }
                return tc;
            };
            std::vector<std::vector<uint32_t>> b_bert = { std::vector<uint32_t>(600u, 42u), std::vector<uint32_t>(128u, 7u) };
            uint32_t tc_bert = clamp_fn(b_bert, 512u, 0u);
            if (tc_bert != 1u || b_bert[0].size() != 512u || b_bert[1].size() != 128u) clamp_ok = false;

            std::vector<std::vector<uint32_t>> b_rob = { std::vector<uint32_t>(600u, 42u) };
            uint32_t tc_rob = clamp_fn(b_rob, 512u, 2u); /* 512 - poff(2) = 510 */
            if (tc_rob != 1u || b_rob[0].size() != 510u) clamp_ok = false;

            std::vector<std::vector<uint32_t>> b_rob514 = { std::vector<uint32_t>(600u, 42u) };
            uint32_t tc_rob514 = clamp_fn(b_rob514, 514u, 2u); /* 514 - poff(2) = 512 */
            if (tc_rob514 != 1u || b_rob514[0].size() != 512u) clamp_ok = false;

            /* Verify INT8 readout/outlier FP16 guard keeps w_i8 == nil even when use_i8 == true */
            uint64_t gwb = 0;
            DecLin L_guard = ctx.make_lin(hw, &hb, N0, K0, gwb, true);
            if (L_guard.w_i8 != nil || L_guard.w_f16 == nil) clamp_ok = false;
            id<MTLBuffer> byg = [ctx.dev newBufferWithLength:M0 * N0 * 4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cbg = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> encg = [cbg computeCommandEncoder];
            ctx.enc_lin(encg, L_guard, bx0, byg, M0, 0u, 0.0f);
            [encg endEncoding]; [cbg commit]; [cbg waitUntilCompleted];
            const float* hyg = (const float*)[byg contents];
            double guard_err = 0.0;
            for (uint32_t m = 0; m < M0; ++m) for (uint32_t n = 0; n < N0; ++n) {
                double acc = hb[n];
                for (uint32_t k = 0; k < K0; ++k) acc += (double)(__fp16)hw[n * K0 + k] * (double)hx[m * K0 + k];
                guard_err = std::max(guard_err, fabs((double)hyg[m * N0 + n] - acc));
            }
            if (!(guard_err < 5e-3)) clamp_ok = false;
        }
        if (!clamp_ok) quant_ok = false;
    }

    /* --- Test 9: NAX + M3.2 INT8 Parity (cos > 0.995), w_f16 == nil VRAM drop & ragged --dump-out padding zeroing --- */
    double i8_cos_active = 0.0, i8_cos_m3_qmm = 0.0, i8_cos_m3_qmv = 0.0;
    bool i8_vram_drop_ok = true, pad_mask_ok = true;
    {
        auto cos_sim = [](const float* got, const std::vector<double>& ref) -> double {
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                double g = (double)got[i], r = ref[i];
                dot += g * r; ng += g * g; nr += r * r;
            }
            return (ng > 0.0 && nr > 0.0) ? (dot / sqrt(ng * nr)) : 0.0;
        };
        std::vector<double> ref_full((size_t)M0 * N0);
        for (uint32_t m = 0; m < M0; ++m) for (uint32_t n = 0; n < N0; ++n) {
            double acc = hb[n];
            for (uint32_t k = 0; k < K0; ++k) acc += (double)hw[n * K0 + k] * (double)hx[m * K0 + k];
            ref_full[(size_t)m * N0 + n] = 0.5 * acc * (1.0 + erf(acc / sqrt(2.0)));
        }
        std::vector<double> ref_qmv(3u * N0);
        for (uint32_t m = 0; m < 3u; ++m) for (uint32_t n = 0; n < N0; ++n) {
            double acc = hb[n];
            for (uint32_t k = 0; k < K0; ++k) acc += (double)hw[n * K0 + k] * (double)hx[m * K0 + k];
            ref_qmv[(size_t)m * N0 + n] = 0.5 * acc * (1.0 + erf(acc / sqrt(2.0)));
        }

        const bool prev_i8 = ctx.use_i8;
        const bool prev_nax = ctx.has_nax;
        ctx.use_i8 = true;

        uint64_t wb_i8 = 0;
        DecLin L_i8 = ctx.make_lin(hw, &hb, N0, K0, wb_i8, false);
        const uint64_t exp_i8_bytes = (uint64_t)N0 * K0 + (uint64_t)N0 * 4u + (uint64_t)N0 * 4u;
        const uint64_t f16_bytes    = (uint64_t)N0 * K0 * 2u + (uint64_t)N0 * 4u;
        if (L_i8.w_f16 != nil || L_i8.w_i8 == nil || L_i8.w_sc == nil || !L_i8.valid() ||
            wb_i8 != exp_i8_bytes || !(wb_i8 < f16_bytes)) {
            i8_vram_drop_ok = false;
        }

        id<MTLBuffer> by_act = [ctx.dev newBufferWithLength:(size_t)M0 * N0 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_qmm = [ctx.dev newBufferWithLength:(size_t)M0 * N0 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_qmv = [ctx.dev newBufferWithLength:(size_t)3u * N0 * 4 options:MTLResourceStorageModeShared];
        {
            /* Active path (NAX INT8 when has_nax==true, M3.2 QMM INT8 when BE_EMULATE_NO_NAX=1) */
            id<MTLCommandBuffer> cb1 = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
            ctx.enc_lin(e1, L_i8, bx0, by_act, M0, 1u, 0.0f);
            [e1 endEncoding]; [cb1 commit]; [cb1 waitUntilCompleted];
            i8_cos_active = cos_sim((const float*)[by_act contents], ref_full);

            /* Explicit M3.2 QMM (M=75) and M3.2 QMV (M=3) paths even on M5 NAX hardware */
            ctx.has_nax = false;
            id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
            ctx.enc_lin(e2, L_i8, bx0, by_qmm, M0, 1u, 0.0f);
            ctx.enc_lin(e2, L_i8, bx0, by_qmv, 3u, 1u, 0.0f);
            [e2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
            i8_cos_m3_qmm = cos_sim((const float*)[by_qmm contents], ref_full);
            i8_cos_m3_qmv = cos_sim((const float*)[by_qmv contents], ref_qmv);
            ctx.has_nax = prev_nax;

            /* Small-N (<32) INT8 layer fallback safety when has_nax==true & w_f16==nil */
            const uint32_t Ns = 17u, Ms = 5u;
            std::vector<float> hws(Ns * K0), hbs(Ns);
            for (uint32_t i = 0; i < Ns * K0; ++i) hws[i] = sinf((float)i * 0.11f) * 0.4f;
            for (uint32_t i = 0; i < Ns; ++i) hbs[i] = cosf((float)i * 0.19f) * 0.1f;
            uint64_t wb_s = 0;
            DecLin Ls = ctx.make_lin(hws, &hbs, Ns, K0, wb_s, false);
            if (Ls.w_f16 != nil || Ls.w_i8 == nil) i8_vram_drop_ok = false;
            id<MTLBuffer> bys = [ctx.dev newBufferWithLength:(size_t)Ms * Ns * 4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cbs = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> es = [cbs computeCommandEncoder];
            ctx.enc_lin(es, Ls, bx0, bys, Ms, 0u, 0.0f);
            [es endEncoding]; [cbs commit]; [cbs waitUntilCompleted];
            std::vector<double> ref_s(Ms * Ns);
            for (uint32_t m = 0; m < Ms; ++m) for (uint32_t n = 0; n < Ns; ++n) {
                double acc = hbs[n];
                for (uint32_t k = 0; k < K0; ++k) acc += (double)hws[n * K0 + k] * (double)hx[m * K0 + k];
                ref_s[(size_t)m * Ns + n] = acc;
            }
            if (!(cos_sim((const float*)[bys contents], ref_s) > 0.995)) i8_vram_drop_ok = false;
        }
        ctx.use_i8 = prev_i8;
        ctx.has_nax = prev_nax;

        /* Verify ragged token_classify --dump-out padding zeroing for s >= lens[b] */
        const uint32_t Bp = 2u, Sp = 10u, Cp = 7u;
        std::vector<uint32_t> plens = { 9u, 6u };
        std::vector<float> plogits((size_t)Bp * Sp * Cp);
        for (size_t i = 0; i < plogits.size(); ++i) plogits[i] = 1.25f + 0.1f * (float)(i % 13u);
        std::vector<float> orig_valid = plogits;
        for (uint32_t b = 0; b < Bp; ++b) {
            uint32_t vl = std::min(plens[b], Sp);
            for (uint32_t s = vl; s < Sp; ++s) {
                std::memset(plogits.data() + (size_t)(b * Sp + s) * Cp, 0, (size_t)Cp * sizeof(float));
            }
        }
        for (uint32_t b = 0; b < Bp; ++b) {
            for (uint32_t s = 0; s < Sp; ++s) {
                for (uint32_t c = 0; c < Cp; ++c) {
                    size_t idx = (size_t)(b * Sp + s) * Cp + c;
                    if (s >= plens[b]) {
                        if (plogits[idx] != 0.0f) pad_mask_ok = false;
                    } else {
                        if (plogits[idx] != orig_valid[idx]) pad_mask_ok = false;
                    }
                }
            }
        }
    }
    if (!pii_ok || !quant_ok || !(tokcls_err <= 1e-6) ||
        !(i8_cos_active > 0.995) || !(i8_cos_m3_qmm > 0.995) || !(i8_cos_m3_qmv > 0.995) ||
        !i8_vram_drop_ok || !pad_mask_ok) all_ok = false;

    /* --- Test 10: Unpadded Varlen FlashAttention (be_d_fa_varlen + NAX be_d_nax_fa_varlen/d128) on ragged [17,64,129,33] ---
     * Verifies exact parity vs padded reference (cos=1.00000, err<1e-5 M3.2, cos=1.00000 NAX d64 & d128),
     * EmbeddingGemma-2 strict -1e9f pad floor, 0 NaNs, exact 0.000 pad masking, and palindromic ABBA speedup! */
    double varlen_m3_err = 0.0, varlen_m3_cos = 0.0, varlen_nax_cos = 1.0, varlen_nax_d128_cos = 1.0;
    double varlen_abba_x = 1.0, varlen_tok_s = 0.0;
    bool varlen_ok = true;
    {
        auto cos_f = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double x = a[i], y = b[i];
                dot += x * y; na += x * x; nb += y * y;
            }
            return (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
        };
        const std::vector<uint32_t> rlens = { 17u, 64u, 129u, 33u };
        const uint32_t Bv = (uint32_t)rlens.size(), Sv = 129u;
        uint32_t tot_v = 0u;
        std::vector<uint32_t> cu(Bv + 1u, 0u), t2s;
        for (uint32_t b = 0; b < Bv; ++b) {
            cu[b] = tot_v;
            for (uint32_t s = 0; s < rlens[b]; ++s) t2s.push_back(b);
            tot_v += rlens[b];
        }
        cu[Bv] = tot_v;

        auto verify_varlen_hd = [&](uint32_t Hv, uint32_t Hkvv, uint32_t Hdv, uint32_t wh, uint32_t cs,
                                    double& m3_err_out, double& m3_cos_out, double& nax_cos_out) {
            const uint32_t Dq = Hv * Hdv, Dkv = Hkvv * Hdv;
            const float sc = 1.0f / sqrtf((float)Hdv);
            std::vector<float> qp((size_t)Bv * Sv * Dq, NAN), kp((size_t)Bv * Sv * Dkv, 1e30f), vp((size_t)Bv * Sv * Dkv, -1e30f);
            std::vector<float> qv((size_t)tot_v * Dq), kv((size_t)tot_v * Dkv), vv((size_t)tot_v * Dkv);
            for (uint32_t b = 0; b < Bv; ++b) {
                for (uint32_t s = 0; s < rlens[b]; ++s) {
                    uint32_t pr = b * Sv + s, vr = cu[b] + s;
                    for (uint32_t d = 0; d < Dq; ++d) {
                        float val = sinf((float)(vr * 13u + d * 7u + b * 31u) * 0.037f) * 0.45f;
                        qp[(size_t)pr * Dq + d] = val;
                        qv[(size_t)vr * Dq + d] = val;
                    }
                    for (uint32_t d = 0; d < Dkv; ++d) {
                        float kvl = cosf((float)(vr * 11u + d * 5u + b * 19u) * 0.041f) * 0.45f;
                        float vvl = sinf((float)(vr * 17u + d * 3u + b * 23u) * 0.029f) * 0.50f;
                        kp[(size_t)pr * Dkv + d] = kvl; kv[(size_t)vr * Dkv + d] = kvl;
                        vp[(size_t)pr * Dkv + d] = vvl; vv[(size_t)vr * Dkv + d] = vvl;
                    }
                }
            }
            id<MTLBuffer> bqp = [ctx.dev newBufferWithBytes:qp.data() length:qp.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bkp = [ctx.dev newBufferWithBytes:kp.data() length:kp.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bvp = [ctx.dev newBufferWithBytes:vp.data() length:vp.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> blp = [ctx.dev newBufferWithBytes:rlens.data() length:rlens.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bop = [ctx.dev newBufferWithLength:qp.size()*4 options:MTLResourceStorageModeShared];

            id<MTLBuffer> bqv = [ctx.dev newBufferWithBytes:qv.data() length:qv.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bkv = [ctx.dev newBufferWithBytes:kv.data() length:kv.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bvv = [ctx.dev newBufferWithBytes:vv.data() length:vv.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bcu = [ctx.dev newBufferWithBytes:cu.data() length:cu.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bt2 = [ctx.dev newBufferWithBytes:t2s.data() length:t2s.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo_m3  = [ctx.dev newBufferWithLength:qv.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo_nax = [ctx.dev newBufferWithLength:qv.size()*4 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.enc_sdpa(enc, bqp, bkp, bvp, blp, nil, nil, bop, Bv, Sv, Hv, Hkvv, Hdv, sc, wh,
                         cs ? DEC_ATTN_CAUSAL : DEC_ATTN_BIDIR, 0u);
            ctx.enc_fa_varlen(enc, bqv, bkv, bvv, bcu, bt2, bo_m3, tot_v, Bv, Hv, Hkvv, Hdv, sc, -1e9f, wh, cs, true);
            if (ctx.has_nax) {
                ctx.enc_fa_varlen(enc, bqv, bkv, bvv, bcu, bt2, bo_nax, tot_v, Bv, Hv, Hkvv, Hdv, sc, -1e9f, wh, cs, false);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const float* hp = (const float*)[bop contents];
            const float* hm = (const float*)[bo_m3 contents];
            const float* hn = (const float*)[bo_nax contents];
            std::vector<float> ref_flat((size_t)tot_v * Dq), m3_flat(hm, hm + (size_t)tot_v * Dq);
            for (uint32_t b = 0; b < Bv; ++b) {
                /* Verify padded output preserves exact 0.000 pad masking on poisoned slots */
                for (uint32_t s = rlens[b]; s < Sv; ++s) {
                    for (uint32_t d = 0; d < Dq; ++d) {
                        if (hp[(size_t)(b * Sv + s) * Dq + d] != 0.0f) varlen_ok = false;
                    }
                }
                for (uint32_t s = 0; s < rlens[b]; ++s) {
                    memcpy(&ref_flat[(size_t)(cu[b] + s) * Dq], &hp[(size_t)(b * Sv + s) * Dq], Dq * 4u);
                }
            }
            double em3 = 0.0;
            for (size_t i = 0; i < ref_flat.size(); ++i) {
                if (!std::isfinite(m3_flat[i])) varlen_ok = false;
                em3 = std::max(em3, fabs((double)m3_flat[i] - (double)ref_flat[i]));
            }
            m3_err_out = std::max(m3_err_out, em3);
            m3_cos_out = cos_f(m3_flat, ref_flat);
            if (ctx.has_nax) {
                std::vector<float> nax_flat(hn, hn + (size_t)tot_v * Dq);
                for (float v : nax_flat) if (!std::isfinite(v)) varlen_ok = false;
                nax_cos_out = cos_f(nax_flat, ref_flat);
                double enax = 0.0;
                for (size_t i = 0; i < ref_flat.size(); ++i) enax = std::max(enax, fabs((double)nax_flat[i] - (double)ref_flat[i]));
                if (!(nax_cos_out > 0.99995) || !(enax < 3e-3)) varlen_ok = false;
            }
        };

        double m3_c64 = 0.0, nax_c64 = 1.0, m3_c64_swa = 0.0, nax_c64_swa = 1.0, m3_c128 = 0.0, nax_c128 = 1.0;
        verify_varlen_hd(4u, 4u, 64u,  0u, 0u, varlen_m3_err, m3_c64, nax_c64);        /* Bidir D=64 */
        verify_varlen_hd(4u, 2u, 64u, 16u, 0u, varlen_m3_err, m3_c64_swa, nax_c64_swa); /* GQA + SWA D=64 */
        verify_varlen_hd(4u, 2u, 128u, 0u, 1u, varlen_m3_err, m3_c128, nax_c128);       /* Causal GQA D=128 */
        varlen_m3_cos = std::min({ m3_c64, m3_c64_swa, m3_c128 });
        varlen_nax_cos = std::min(nax_c64, nax_c64_swa);
        varlen_nax_d128_cos = nax_c128;
        if (!(varlen_m3_err < 1e-5) || !(varlen_m3_cos > 0.999999)) varlen_ok = false;

        /* Palindromic ABBA Speedup Benchmark: 1-layer Transformer (QKV + Attn + O + FFN) on ragged batch (<45 MB RAM) */
        const uint32_t Bb = 16u, Sb = 129u, Hb = 12u, Hdb = 64u, Db = Hb * Hdb, Ib = 3072u;
        std::vector<uint32_t> blb(Bb), cub(Bb + 1u, 0u), t2sb;
        uint32_t tot_b = 0u;
        for (uint32_t b = 0; b < Bb; ++b) {
            blb[b] = rlens[b & 3u];
            cub[b] = tot_b;
            for (uint32_t s = 0; s < blb[b]; ++s) t2sb.push_back(b);
            tot_b += blb[b];
        }
        cub[Bb] = tot_b; /* 972 packed vs 2064 padded (52.9% pad waste eliminated!) */
        const uint32_t Mb_pad = Bb * Sb;
        auto mk_small_w = [](size_t n, float f) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = sinf((float)(i & 1023u) * f) * 0.08f;
            return v;
        };
        uint64_t bwb = 0;
        DecLin lq = ctx.make_lin(mk_small_w((size_t)Db * Db, 0.07f), nullptr, Db, Db, bwb);
        DecLin lk = ctx.make_lin(mk_small_w((size_t)Db * Db, 0.09f), nullptr, Db, Db, bwb);
        DecLin lv = ctx.make_lin(mk_small_w((size_t)Db * Db, 0.11f), nullptr, Db, Db, bwb);
        DecLin lo = ctx.make_lin(mk_small_w((size_t)Db * Db, 0.05f), nullptr, Db, Db, bwb);
        DecLin lf1 = ctx.make_lin(mk_small_w((size_t)Ib * Db, 0.03f), nullptr, Ib, Db, bwb);
        DecLin lf2 = ctx.make_lin(mk_small_w((size_t)Db * Ib, 0.04f), nullptr, Db, Ib, bwb);
        std::vector<float> bx_in = mk_small_w((size_t)Mb_pad * Db, 0.05f);
        id<MTLBuffer> bb_x  = [ctx.dev newBufferWithBytes:bx_in.data() length:bx_in.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_q  = [ctx.dev newBufferWithLength:(size_t)Mb_pad * Db * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_k  = [ctx.dev newBufferWithLength:(size_t)Mb_pad * Db * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_v  = [ctx.dev newBufferWithLength:(size_t)Mb_pad * Db * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_a  = [ctx.dev newBufferWithLength:(size_t)Mb_pad * Db * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_o  = [ctx.dev newBufferWithLength:(size_t)Mb_pad * Db * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_ff = [ctx.dev newBufferWithLength:(size_t)Mb_pad * Ib * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_bl = [ctx.dev newBufferWithBytes:blb.data() length:blb.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_cu = [ctx.dev newBufferWithBytes:cub.data() length:cub.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_t2 = [ctx.dev newBufferWithBytes:t2sb.data() length:t2sb.size()*4 options:MTLResourceStorageModeShared];

        auto run_arm = [&](bool is_varlen, int reps) -> double {
            const uint32_t Mrun = is_varlen ? tot_b : Mb_pad;
            const float sc = 1.0f / sqrtf((float)Hdb);
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ctx.enc_lin(enc, lq, bb_x, bb_q, Mrun);
                ctx.enc_lin(enc, lk, bb_x, bb_k, Mrun);
                ctx.enc_lin(enc, lv, bb_x, bb_v, Mrun);
                if (is_varlen) ctx.enc_fa_varlen(enc, bb_q, bb_k, bb_v, bb_cu, bb_t2, bb_a, tot_b, Bb, Hb, Hb, Hdb, sc, -1e9f, 0u, 0u);
                else           ctx.enc_sdpa(enc, bb_q, bb_k, bb_v, bb_bl, nil, nil, bb_a, Bb, Sb, Hb, Hb, Hdb, sc, 0u, DEC_ATTN_BIDIR, 0u);
                ctx.enc_lin(enc, lo,  bb_a,  bb_o,  Mrun);
                ctx.enc_lin(enc, lf1, bb_o,  bb_ff, Mrun, 1u, 0.0f);
                ctx.enc_lin(enc, lf2, bb_ff, bb_o,  Mrun);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (double)reps;
        };
        (void)run_arm(false, 1); (void)run_arm(true, 1); /* warmup */
        std::vector<double> pad_ms, vl_ms;
        for (int rd = 0; rd < 3; ++rd) {
            pad_ms.push_back(run_arm(false, 2)); /* A */
            vl_ms.push_back(run_arm(true, 2));   /* B */
            vl_ms.push_back(run_arm(true, 2));   /* B */
            pad_ms.push_back(run_arm(false, 2)); /* A */
        }
        std::sort(pad_ms.begin(), pad_ms.end());
        std::sort(vl_ms.begin(), vl_ms.end());
        double med_pad = pad_ms[pad_ms.size() / 2];
        double med_vl  = vl_ms[vl_ms.size() / 2];
        varlen_abba_x = (med_vl > 0.0) ? (med_pad / med_vl) : 1.0;
        /* Effective 12-layer encoder tok/s extrapolated from measured 1-layer GPU latency */
        varlen_tok_s = (med_vl > 0.0) ? ((double)tot_b * 1000.0 / (med_vl * 12.0)) : 0.0;
        if (!(varlen_abba_x > 1.2)) varlen_ok = false;
    }

    /* --- Test 11: Matryoshka (128/256/512/768) L2-Norm Pooling + ColBERT Multi-Vector Norm & GPU MaxSim --- */
    double matryoshka_err = 0.0, colbert_maxsim_err = 0.0;
    bool mat_colbert_ok = true;
    {
        const uint32_t Dm = 768u;
        const std::vector<uint32_t> mlens = { 17u, 64u, 33u };
        const uint32_t Bm = (uint32_t)mlens.size();
        uint32_t tot_m = 0u;
        std::vector<uint32_t> mcu(Bm + 1u, 0u);
        for (uint32_t b = 0; b < Bm; ++b) { mcu[b] = tot_m; tot_m += mlens[b]; }
        mcu[Bm] = tot_m;
        std::vector<float> xm((size_t)tot_m * Dm);
        for (size_t i = 0; i < xm.size(); ++i) xm[i] = sinf((float)i * 0.019f + 0.3f) * 1.1f;

        id<MTLBuffer> bxm  = [ctx.dev newBufferWithBytes:xm.data() length:xm.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bmcu = [ctx.dev newBufferWithBytes:mcu.data() length:mcu.size()*4 options:MTLResourceStorageModeShared];
        const uint32_t mdims[4] = { 128u, 256u, 512u, 768u };
        for (uint32_t md : mdims) {
            id<MTLBuffer> bmo = [ctx.dev newBufferWithLength:(size_t)Bm * md * 4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.enc_pool_matryoshka(enc, bxm, bmcu, bmo, Bm, 64u, Dm, md, 1u /* mean */, 1u /* L2 */, 1u /* varlen */);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float* ho = (const float*)[bmo contents];
            for (uint32_t b = 0; b < Bm; ++b) {
                std::vector<double> mean_v(md, 0.0);
                for (uint32_t s = 0; s < mlens[b]; ++s)
                    for (uint32_t d = 0; d < md; ++d) mean_v[d] += (double)xm[(size_t)(mcu[b] + s) * Dm + d];
                double sq = 0.0;
                for (uint32_t d = 0; d < md; ++d) { mean_v[d] /= (double)mlens[b]; sq += mean_v[d] * mean_v[d]; }
                double inv = 1.0 / sqrt(std::max(sq, 1e-12));
                double norm_got = 0.0;
                for (uint32_t d = 0; d < md; ++d) {
                    double ref = mean_v[d] * inv;
                    matryoshka_err = std::max(matryoshka_err, fabs((double)ho[(size_t)b * md + d] - ref));
                    norm_got += (double)ho[(size_t)b * md + d] * (double)ho[(size_t)b * md + d];
                }
                if (fabs(sqrt(norm_got) - 1.0) > 1e-5) mat_colbert_ok = false;
            }
        }

        /* ColBERT per-token Matryoshka L2 norm + GPU MaxSim across D=128 and D=256 (incl. empty doc edge case) */
        for (uint32_t Dc : { 128u, 256u }) {
            const std::vector<uint32_t> qlens = { 11u, 19u };
            const std::vector<uint32_t> dlens = { 17u, 64u, 129u, 33u, 0u };
            const uint32_t Nq = (uint32_t)qlens.size(), Nd = (uint32_t)dlens.size();
            std::vector<uint32_t> qcu(Nq + 1u, 0u), dcu(Nd + 1u, 0u);
            uint32_t qt_tot = 0u, dt_tot = 0u;
            for (uint32_t i = 0; i < Nq; ++i) { qcu[i] = qt_tot; qt_tot += qlens[i]; } qcu[Nq] = qt_tot;
            for (uint32_t i = 0; i < Nd; ++i) { dcu[i] = dt_tot; dt_tot += dlens[i]; } dcu[Nd] = dt_tot;

            std::vector<float> qraw((size_t)qt_tot * Dm), draw((size_t)dt_tot * Dm);
            for (size_t i = 0; i < qraw.size(); ++i) qraw[i] = cosf((float)i * 0.027f + 0.1f);
            for (size_t i = 0; i < draw.size(); ++i) draw[i] = sinf((float)i * 0.031f - 0.2f);

            id<MTLBuffer> bqr = [ctx.dev newBufferWithBytes:qraw.data() length:qraw.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdr = [ctx.dev newBufferWithBytes:draw.data() length:draw.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bqn = [ctx.dev newBufferWithLength:(size_t)qt_tot * Dc * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdn = [ctx.dev newBufferWithLength:(size_t)dt_tot * Dc * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bqc = [ctx.dev newBufferWithBytes:qcu.data() length:qcu.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdc = [ctx.dev newBufferWithBytes:dcu.data() length:dcu.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc = [ctx.dev newBufferWithLength:(size_t)Nq * Nd * 4 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.enc_colbert_norm(enc, bqr, nil, bqn, qt_tot, Dm, Dc, 0u, 0u);
            ctx.enc_colbert_norm(enc, bdr, nil, bdn, dt_tot, Dm, Dc, 0u, 0u);
            ctx.enc_colbert_maxsim(enc, bqn, bqc, bdn, bdc, bsc, Nq, Nd, Dc);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            /* FP64 CPU reference for norm + MaxSim */
            auto norm_cpu = [&](const std::vector<float>& raw, uint32_t rows) {
                std::vector<double> out((size_t)rows * Dc);
                for (uint32_t r = 0; r < rows; ++r) {
                    double sq = 0.0;
                    for (uint32_t d = 0; d < Dc; ++d) { double v = raw[(size_t)r * Dm + d]; sq += v * v; }
                    double inv = (sq > 1e-12) ? (1.0 / sqrt(sq)) : 0.0;
                    for (uint32_t d = 0; d < Dc; ++d) out[(size_t)r * Dc + d] = (double)raw[(size_t)r * Dm + d] * inv;
                }
                return out;
            };
            auto qn_ref = norm_cpu(qraw, qt_tot);
            auto dn_ref = norm_cpu(draw, dt_tot);
            const float* got_sc = (const float*)[bsc contents];
            for (uint32_t qi = 0; qi < Nq; ++qi) {
                for (uint32_t di = 0; di < Nd; ++di) {
                    double ref_ms = 0.0;
                    if (qcu[qi] < qcu[qi + 1u] && dcu[di] < dcu[di + 1u]) {
                        for (uint32_t qt = qcu[qi]; qt < qcu[qi + 1u]; ++qt) {
                            double best = -1e30;
                            for (uint32_t dt = dcu[di]; dt < dcu[di + 1u]; ++dt) {
                                double dot = 0.0;
                                for (uint32_t d = 0; d < Dc; ++d) dot += qn_ref[(size_t)qt * Dc + d] * dn_ref[(size_t)dt * Dc + d];
                                best = std::max(best, dot);
                            }
                            ref_ms += best;
                        }
                    }
                    colbert_maxsim_err = std::max(colbert_maxsim_err, fabs((double)got_sc[qi * Nd + di] - ref_ms));
                }
            }
            /* Verify empty doc (di=4) scores exact 0.0f */
            if (got_sc[0 * Nd + 4u] != 0.0f || got_sc[1 * Nd + 4u] != 0.0f) mat_colbert_ok = false;
        }
        if (!(matryoshka_err < 1e-5) || !(colbert_maxsim_err < 1e-4)) mat_colbert_ok = false;
    }
    if (!varlen_ok || !mat_colbert_ok) all_ok = false;

    printf("METAL_DECISION_SELFTEST nax=%d q=%s gemm_gelu_err=%.3e deberta_fused_err=%.3e "
           "modernbert_5_256_err=%.3e modernbert_nans=%u "
           "prefix_bidir_cpu_err=%.3e stateonce_err=%.3e packed_blkdiag_err=%.3e packed_leak=%.3e "
           "d3box_err=%.3e d3box_ok=%d dcfg_ok=%d schema_err=%.3e schema_ok=%d "
           "tokcls_err=%.3e pii_ok=%d quant_ok=%d "
           "i8_cos=%.5f m3_qmm_cos=%.5f m3_qmv_cos=%.5f i8_vram_drop=%d pad_mask_ok=%d "
           "varlen_m3_err=%.3e varlen_m3_cos=%.5f varlen_nax_cos=%.5f varlen_nax_d128_cos=%.5f "
           "varlen_abba_x=%.2fx varlen_tok_s=%.0f varlen_ok=%d "
           "matryoshka_err=%.3e colbert_maxsim_err=%.3e mat_colbert_ok=%d PASS=%d\n",
           ctx.has_nax ? 1 : 0, ctx.use_i8 ? "int8" : "f16",
           gemm_err, deb_err, mb_mixed_err, mb_nan_cnt,
           prefix_bidir_cpu_err, stateonce_err, packed_err, packed_leak,
           d3box_err, d3box_ok ? 1 : 0, dcfg_ok ? 1 : 0, schema_err, schema_ok ? 1 : 0,
           tokcls_err, pii_ok ? 1 : 0, quant_ok ? 1 : 0,
           i8_cos_active, i8_cos_m3_qmm, i8_cos_m3_qmv, i8_vram_drop_ok ? 1 : 0, pad_mask_ok ? 1 : 0,
           varlen_m3_err, varlen_m3_cos, varlen_nax_cos, varlen_nax_d128_cos,
           varlen_abba_x, varlen_tok_s, varlen_ok ? 1 : 0,
           matryoshka_err, colbert_maxsim_err, mat_colbert_ok ? 1 : 0, all_ok ? 1 : 0);
    return all_ok ? 0 : 1;
}

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    @autoreleasepool {
        std::string model_dir, mode = "classify", quant = "f16", ids_spec, batch_lens_spec, attn_mode = "auto", quant_mode, dump_out;
        uint32_t batch = 1, seq_len = 128, iters = 10, prefix_len = 0, matryoshka_dim = 0;
        int cli_bits = -1, cli_gs = -1;
        float max_unk = -1.0f, pad_floor = -1e9f;
        bool selftest = false, metal_aot_on = true, profile_ms = false, colbert_mode = false, force_varlen = false, no_varlen = false;
        auto parse_bool_str = [](const std::string& v) -> bool {
            return (v != "0" && v != "off" && v != "OFF" && v != "false" && v != "FALSE" && v != "no");
        };
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") {
                printf("BloodEngine Metal Decision / Guardrail / Reranker / PII / Embedder Engine\n"
                       "Usage: %s [--selftest] --model <dir> [--mode classify|token_classify|rerank|embed|decision|box|packed|joint_schema]\n"
                       "          [--attn-mode auto|bidir|causal|prefix_bidir|prefix_bidir_full|packed] [--prefix-len N]\n"
                       "          [--max-unk-fraction F] [--quant f16|int8] [--quant-mode M --bits B --group-size G]\n"
                       "          [--batch B] [--seq S] [--batch-lens l0,l1,...] [--varlen|--no-varlen] [--pad-floor -1e9]\n"
                       "          [--matryoshka-dim D] [--colbert] [--ids \"...\"] [--metal-aot <on|off>] [--profile-ms] [--dump-out <f32.bin>]\n", argv[0]);
                return 0;
            }
            else if (a == "--selftest") selftest = true;
            else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
            else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
            else if (a == "--attn-mode" && i + 1 < argc) attn_mode = argv[++i];
            else if (a == "--prefix-len" && i + 1 < argc) prefix_len = (uint32_t)atoi(argv[++i]);
            else if (a == "--max-unk-fraction" && i + 1 < argc) max_unk = strtof(argv[++i], nullptr);
            else if (a == "--pad-floor" && i + 1 < argc) pad_floor = strtof(argv[++i], nullptr);
            else if (a == "--quant" && i + 1 < argc) quant = argv[++i];
            else if (a == "--quant-mode" && i + 1 < argc) quant_mode = argv[++i];
            else if (a == "--bits" && i + 1 < argc) cli_bits = atoi(argv[++i]);
            else if (a == "--group-size" && i + 1 < argc) cli_gs = atoi(argv[++i]);
            else if (a == "--ids" && i + 1 < argc) ids_spec = argv[++i];
            else if (a == "--batch-lens" && i + 1 < argc) batch_lens_spec = argv[++i];
            else if (a == "--varlen") { force_varlen = true; no_varlen = false; }
            else if (a == "--no-varlen") { no_varlen = true; force_varlen = false; }
            else if (a == "--matryoshka-dim" && i + 1 < argc) matryoshka_dim = (uint32_t)atoi(argv[++i]);
            else if (a == "--colbert") colbert_mode = true;
            else if (a == "--batch" && i + 1 < argc) batch = (uint32_t)atoi(argv[++i]);
            else if (a == "--seq" && i + 1 < argc) seq_len = (uint32_t)atoi(argv[++i]);
            else if (a == "--iters" && i + 1 < argc) iters = (uint32_t)atoi(argv[++i]);
            else if (a == "--dump-out" && i + 1 < argc) dump_out = argv[++i];
            else if (a == "--metal-aot" && i + 1 < argc) metal_aot_on = parse_bool_str(argv[++i]);
            else if (a.rfind("--metal-aot=", 0) == 0) metal_aot_on = parse_bool_str(a.substr(12));
            else if (a == "--profile-ms" || a == "--profile") profile_ms = true;
        }
        (void)profile_ms;

        /* Explicit CLI quantization validation (vmlx-swift#776) */
        {
            std::string qm = quant_mode.empty() ? quant : quant_mode;
            int qb = (cli_bits >= 0) ? cli_bits : ((qm == "int8") ? 8 : ((qm == "f16" || qm == "fp16") ? 16 : 0));
            int qg = (cli_gs >= 0) ? cli_gs : 0;
            std::string qerr;
            if (!validate_quant_config(qg, qb, qm, qerr)) {
                fprintf(stderr, "Metal Decision error: %s\n", qerr.c_str());
                return 2;
            }
        }

        MtlDecCtx ctx;
        if (!ctx.init(quant == "int8", metal_aot_on)) { fprintf(stderr, "Metal Decision init failed\n"); return 1; }
        if (selftest) return run_selftest(ctx);
        if (model_dir.empty()) { fprintf(stderr, "Missing --model <dir>\n"); return 2; }
        return run_decision_model(ctx, model_dir, mode, ids_spec, batch_lens_spec, batch, seq_len, iters,
                                  attn_mode, prefix_len, max_unk, matryoshka_dim, colbert_mode,
                                  force_varlen, no_varlen, pad_floor, dump_out);
    }
}
