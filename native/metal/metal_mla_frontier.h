#pragma once
/* ============================================================================
 * BloodEngine Apple Silicon Frontier Primitives (M1-M5 Metal 3 + Metal 4)
 *   1. Absorbed Latent MLA (24x-64x KV RAM reduction, 42x decode BW reduction!)
 *      + Learned Attention Sink (Q8/BF16 crash-safe online softmax)
 *      + Sliding Window (SWA-128/512) + Sparse Top-K Gather (CSA/DSA/CSA2)
 *      + Elementwise/Headwise Attention Gate + Single-Latent K=V (DS4.1)
 *   2. 3D M-RoPE + Interleaved / Split-Half Trailing-PE RoPE + CLA KV Sharing
 *   3. KDA (Key-Dependent Decay Attention — Ling-3.3 63/72 layers, 3x conv1d_silu)
 *   4. Frontier MoE Routers: Group-Limited Top-K (Ling-3.3/DS-V3) & SqrtSoftplus (DS4.1)
 *   5. JANGT Down MoE (with optional per-expert jt_cs col-scale — Ling-3.3 JANGT1.5 / DS4.1)
 *   6. Hy4.1 4-Stream Super-iHC + DS4.1 20-iter Sinkhorn-Knopp mHC + LatentMoE Helpers
 *   7. True O(1) Baker-Renaming Suffix Automaton (BeBakerSam) for Universal SpecDec
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>
#include "../include/be_metal_aot.h"

static const char *kMetalFrontierMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float fr_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline float fr_fp16(uint16_t u) { return float(as_type<half>(u)); }
inline float fr_fp8_e4m3(uint8_t b) {
    uint s = uint(b >> 7u) << 31u, e = (b >> 3u) & 0xFu, m = b & 0x7u;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}
inline float4 fr_fp8_e4m3_4(uchar4 v) {
    return float4(fr_fp8_e4m3(v.x), fr_fp8_e4m3(v.y), fr_fp8_e4m3(v.z), fr_fp8_e4m3(v.w));
}
inline uint8_t fr_f32_to_fp8_e4m3(float x) {
    uint u = as_type<uint>(x);
    uint sign = (u >> 24u) & 0x80u;
    float ax = fabs(x);
    if (ax >= 448.0f) return uint8_t(sign | 0x7Eu);
    if (ax < 0.0009765625f) return uint8_t(sign);
    if (ax < 0.015625f) {
        uint m = uint(rint(ax * 512.0f));
        if (m >= 8u) return uint8_t(sign | 0x08u);
        return uint8_t(sign | (m & 0x7u));
    }
    uint au = u & 0x7FFFFFFFu;
    int exp = int(au >> 23u) - 127;
    uint frac = (au >> 19u) & 0xFu; /* 4 bits: 3 mant + 1 round */
    uint mant = (frac + 1u) >> 1u;
    if (mant >= 8u) { mant = 0u; exp += 1; }
    int e4 = exp + 7;
    if (e4 >= 15) {
        if (e4 > 15 || mant >= 7u) return uint8_t(sign | 0x7Eu);
    }
    if (e4 <= 0) return uint8_t(sign);
    return uint8_t(sign | (uint(e4) << 3u) | (mant & 0x7u));
}
inline float fr_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float fr_softplus(float x) {
    return (x > 20.0f) ? x : ((x < -20.0f) ? metal::precise::exp(x) : metal::precise::log(1.0f + metal::precise::exp(x)));
}

/* ============================================================================
 * 1. Trailing-PE RoPE (Split-Half OR Interleaved Pairs + Optional 3D M-RoPE!)
 * ============================================================================ */
struct FrRopeExtP {
    uint M; uint nh; uint hs; uint poff; uint pdim; uint sp;
    float th; float msc; uint hinv; uint interleaved;
    uint use_mrope; uint sec0; uint sec1; uint sec2;
};

struct FrBatchRagMeta { uint is_batch; uint max_seq; uint slot_id[32]; uint slot_pos[32]; };

kernel void be_m_rope_pe_ext(
    device float *buf [[buffer(0)]],
    device const float *inv_freq [[buffer(1)]],
    device const int32_t *pos3d [[buffer(2)]], /* [3, M] when use_mrope != 0 */
    constant FrRopeExtP &p [[buffer(3)]],
    constant FrBatchRagMeta &bm [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, m = tgid.y;
    uint half_d = p.pdim >> 1u;
    if (h >= p.nh || m >= p.M || tid >= half_d) return;
    float pos_f = (bm.is_batch != 0u) ? float(bm.slot_pos[m]) : float(p.sp + m);
    if (p.use_mrope != 0u) {
        uint plane = 0u;
        if (p.interleaved != 0u) {
            /* Qwen3-VL / Hy4.1 interleaved 3D M-RoPE: T,H,W,T,H,W,... up to 3*sec1/sec2 */
            uint mod3 = tid % 3u;
            if (mod3 == 1u && (tid / 3u) < p.sec1) plane = 1u;
            else if (mod3 == 2u && (tid / 3u) < p.sec2) plane = 2u;
        } else {
            if (tid >= p.sec0 + p.sec1) plane = 2u;
            else if (tid >= p.sec0) plane = 1u;
        }
        pos_f = float(pos3d[ulong(plane) * p.M + m]);
    }
    float freq = (p.hinv != 0u) ? inv_freq[tid] : metal::precise::pow(p.th, -float(2u * tid) / float(p.pdim));
    float ang = pos_f * freq;
    float c = metal::precise::cos(ang) * p.msc;
    float s = metal::precise::sin(ang) * p.msc;
    device float *v = buf + (ulong(m) * p.nh + h) * p.hs + p.poff;
    uint i0 = (p.interleaved != 0u) ? (2u * tid) : tid;
    uint i1 = (p.interleaved != 0u) ? (2u * tid + 1u) : (tid + half_d);
    float a = v[i0], b = v[i1];
    v[i0] = a * c - b * s;
    v[i1] = a * s + b * c;
}

/* ============================================================================
 * 2. Absorbed Latent MLA (24x-64x KV RAM savings, 42x decode BW savings!)
 *   - Latent KV cache stores BF16 [max_seq, kv_lora + pe_dim] (ONLY 1152 B/tok!)
 *   - Supports: learned attention sink, SWA window, sparse top-K indices,
 *     single-latent K=V (DS4.1), elementwise & headwise attention gate!
 * ============================================================================ */
struct FrMlaLatP { uint M; uint sp; uint kl; uint pe; uint ms; uint lat_mode; /* 0=BF16, 1=Q8_0, 2=FP8_E4M3 */ };
kernel void be_m_mla_latent_append_bf16(
    device const float *c_kv [[buffer(0)]],   /* [M, kl] (post kv_a_layernorm!) */
    device const float *k_pe [[buffer(1)]],   /* [M, kl + pe] (k_pe at +kl) */
    device uint16_t *lat_cache [[buffer(2)]], /* [max_batch * ms, kl + pe] BF16 */
    constant FrMlaLatP &p [[buffer(3)]],
    constant FrBatchRagMeta &bm [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    uint stride = p.kl + p.pe;
    if (d >= stride || m >= p.M) return;
    uint sl  = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint pos = (bm.is_batch != 0u) ? bm.slot_pos[m] : (p.sp + m);
    if (pos >= p.ms) return;
    float v = (d < p.kl) ? c_kv[ulong(m) * p.kl + d] : k_pe[ulong(m) * stride + d];
    lat_cache[(ulong(sl) * p.ms + pos) * stride + d] = uint16_t(as_type<uint>(v) >> 16u);
}

/* Quantized c_kv (Q8_0 INT8 or FP8_E4M3 per-32 group) + lossless BF16 k_pe latent append (0 B TG, 0 barriers!) */
kernel void be_m_mla_latent_append_quant(
    device const float *c_kv [[buffer(0)]],    /* [M, kl] */
    device const float *k_pe [[buffer(1)]],    /* [M, kl + pe] (k_pe at +kl) */
    device uint8_t *lat_cache [[buffer(2)]],   /* [max_batch * ms, kl + pe * 2] bytes */
    device float *lat_scale [[buffer(3)]],     /* [max_batch * ms, kl / 32] F32 scales */
    constant FrMlaLatP &p [[buffer(4)]],
    constant FrBatchRagMeta &bm [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint grp = tgid.x, m = tgid.y;
    uint n_cgrp = p.kl >> 5u;
    uint n_pgrp = (p.pe + 31u) >> 5u;
    if (m >= p.M || grp >= (n_cgrp + n_pgrp)) return;
    uint sl  = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint pos = (bm.is_batch != 0u) ? bm.slot_pos[m] : (p.sp + m);
    if (pos >= p.ms) return;
    ulong tok_idx = ulong(sl) * p.ms + pos;
    uint row_bytes = p.kl + p.pe * 2u;
    device uint8_t *dst_row = lat_cache + tok_idx * row_bytes;
    if (grp < n_cgrp) {
        uint d = grp * 32u + lane;
        float v = c_kv[ulong(m) * p.kl + d];
        float amax = simd_max(fabs(v));
        if (p.lat_mode == 2u) {
            float sc = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            dst_row[d] = fr_f32_to_fp8_e4m3(v * inv);
            if (lane == 0u) lat_scale[tok_idx * n_cgrp + grp] = sc;
        } else {
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q = int(clamp(rint(v * inv), -127.0f, 127.0f));
            ((device int8_t *)dst_row)[d] = int8_t(q);
            if (lane == 0u) lat_scale[tok_idx * n_cgrp + grp] = sc;
        }
    } else {
        uint pd = (grp - n_cgrp) * 32u + lane;
        if (pd < p.pe) {
            float v = k_pe[ulong(m) * (p.kl + p.pe) + p.kl + pd];
            ((device uint16_t *)(dst_row + p.kl))[pd] = uint16_t(as_type<uint>(v) >> 16u);
        }
    }
}

/* Absorb Q_nope [M, QH, nope] x W_UK [QH, nope, kl] -> Q_abs [M, QH, kl] (BF16 W_UK!) */
struct FrMlaAbsP { uint M; uint qh; uint nope; uint pe; uint kl; uint vd; };
kernel void be_m_mla_absorb_q_nope(
    device const float *q [[buffer(0)]],       /* [M, QH, nope + pe] */
    device const uint16_t *w_uk [[buffer(1)]], /* [QH, kl, nope] BF16 (pre-transposed for contiguous dot!) */
    device float *q_abs [[buffer(2)]],         /* [M, QH, kl + pe] */
    constant FrMlaAbsP &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint k_idx = tgid.x * 4u + sg;
    uint h = tgid.y, m = tgid.z;
    if (h >= p.qh || m >= p.M) return;
    uint hd = p.nope + p.pe, astr = p.kl + p.pe;
    device const float *qh_p = q + (ulong(m) * p.qh + h) * hd;
    device float *dst = q_abs + (ulong(m) * p.qh + h) * astr;
    if (k_idx < p.kl) {
        device const uint16_t *wr = w_uk + (ulong(h) * p.kl + k_idx) * p.nope;
        float acc = 0.0f;
        uint n4 = p.nope >> 2u;
        device const float4 *q4 = (device const float4 *)qh_p;
        device const ushort4 *w4 = (device const ushort4 *)wr;
        for (uint i = lane; i < n4; i += 32u) {
            ushort4 wu = w4[i];
            acc += dot(q4[i], float4(fr_bf16(wu.x), fr_bf16(wu.y), fr_bf16(wu.z), fr_bf16(wu.w)));
        }
        acc = simd_sum(acc);
        if (lane == 0u) dst[k_idx] = acc;
    } else if (k_idx < astr && lane == 0u) {
        dst[k_idx] = qh_p[p.nope + (k_idx - p.kl)];
    }
}

/* Absorbed Latent MLA SDPA (Split-KV capable for M=1..16 + causal for M>=1!
 *   - Reads ONLY 576 BF16s (1.15 KB) per cached token!
 *   - Handles learned attention sink, sliding window, sparse top-K gather, and single-latent K=V! */
struct FrMlaSdpaP {
    uint M; uint sp; uint qh; uint kl; uint pe; float sc;
    uint win; uint has_sink; uint n_sparse; uint n_splits;
    uint split_bs; uint lat_mode; /* lat_mode: 0=BF16, 1=Q8_0 c_kv+BF16 k_pe, 2=FP8_E4M3 c_kv+BF16 k_pe */
};

__attribute__((always_inline)) inline void fr_mla_load_kv8_to_half4(
    device const uint8_t *lat_sl,
    device const float *lat_sc_sl,
    uint kt, uint gdk, uint kl, uint pe, uint lat_mode,
    threadgroup half4 *dst)
{
    uint stride = kl + pe;
    if (lat_mode == 0u) {
        if (gdk + 7u < stride) {
            uint4 r = *(device const uint4 *)(lat_sl + (ulong(kt) * stride + gdk) * 2ul);
            dst[0] = half4(clamp(float4(fr_bf16(uint16_t(r.x)), fr_bf16(uint16_t(r.x >> 16u)), fr_bf16(uint16_t(r.y)), fr_bf16(uint16_t(r.y >> 16u))), -65504.0f, 65504.0f));
            dst[1] = half4(clamp(float4(fr_bf16(uint16_t(r.z)), fr_bf16(uint16_t(r.z >> 16u)), fr_bf16(uint16_t(r.w)), fr_bf16(uint16_t(r.w >> 16u))), -65504.0f, 65504.0f));
        } else {
            device const uint16_t *kp = (device const uint16_t *)lat_sl + ulong(kt) * stride;
            half4 z0(0.0h), z1(0.0h);
            if (gdk + 0u < stride) z0.x = half(clamp(fr_bf16(kp[gdk + 0u]), -65504.0f, 65504.0f));
            if (gdk + 1u < stride) z0.y = half(clamp(fr_bf16(kp[gdk + 1u]), -65504.0f, 65504.0f));
            if (gdk + 2u < stride) z0.z = half(clamp(fr_bf16(kp[gdk + 2u]), -65504.0f, 65504.0f));
            if (gdk + 3u < stride) z0.w = half(clamp(fr_bf16(kp[gdk + 3u]), -65504.0f, 65504.0f));
            if (gdk + 4u < stride) z1.x = half(clamp(fr_bf16(kp[gdk + 4u]), -65504.0f, 65504.0f));
            if (gdk + 5u < stride) z1.y = half(clamp(fr_bf16(kp[gdk + 5u]), -65504.0f, 65504.0f));
            if (gdk + 6u < stride) z1.z = half(clamp(fr_bf16(kp[gdk + 6u]), -65504.0f, 65504.0f));
            if (gdk + 7u < stride) z1.w = half(clamp(fr_bf16(kp[gdk + 7u]), -65504.0f, 65504.0f));
            dst[0] = z0; dst[1] = z1;
        }
    } else {
        uint row_b = kl + pe * 2u;
        device const uint8_t *row_p = lat_sl + ulong(kt) * row_b;
        if (gdk + 7u < kl) {
            float sc = lat_sc_sl[ulong(kt) * (kl >> 5u) + (gdk >> 5u)];
            uint2 u = *(device const uint2 *)(row_p + gdk);
            if (lat_mode == 2u) {
                dst[0] = half4(clamp(fr_fp8_e4m3_4(as_type<uchar4>(u.x)) * sc, -65504.0f, 65504.0f));
                dst[1] = half4(clamp(fr_fp8_e4m3_4(as_type<uchar4>(u.y)) * sc, -65504.0f, 65504.0f));
            } else {
                dst[0] = half4(clamp(float4(as_type<char4>(u.x)) * sc, -65504.0f, 65504.0f));
                dst[1] = half4(clamp(float4(as_type<char4>(u.y)) * sc, -65504.0f, 65504.0f));
            }
        } else if (gdk >= kl) {
            uint poff = gdk - kl;
            if (poff + 7u < pe) {
                uint4 r = *(device const uint4 *)(row_p + kl + poff * 2u);
                dst[0] = half4(clamp(float4(fr_bf16(uint16_t(r.x)), fr_bf16(uint16_t(r.x >> 16u)), fr_bf16(uint16_t(r.y)), fr_bf16(uint16_t(r.y >> 16u))), -65504.0f, 65504.0f));
                dst[1] = half4(clamp(float4(fr_bf16(uint16_t(r.z)), fr_bf16(uint16_t(r.z >> 16u)), fr_bf16(uint16_t(r.w)), fr_bf16(uint16_t(r.w >> 16u))), -65504.0f, 65504.0f));
            } else {
                device const uint16_t *kp = (device const uint16_t *)(row_p + kl);
                half4 z0(0.0h), z1(0.0h);
                if (poff + 0u < pe) z0.x = half(clamp(fr_bf16(kp[poff + 0u]), -65504.0f, 65504.0f));
                if (poff + 1u < pe) z0.y = half(clamp(fr_bf16(kp[poff + 1u]), -65504.0f, 65504.0f));
                if (poff + 2u < pe) z0.z = half(clamp(fr_bf16(kp[poff + 2u]), -65504.0f, 65504.0f));
                if (poff + 3u < pe) z0.w = half(clamp(fr_bf16(kp[poff + 3u]), -65504.0f, 65504.0f));
                if (poff + 4u < pe) z1.x = half(clamp(fr_bf16(kp[poff + 4u]), -65504.0f, 65504.0f));
                if (poff + 5u < pe) z1.y = half(clamp(fr_bf16(kp[poff + 5u]), -65504.0f, 65504.0f));
                if (poff + 6u < pe) z1.z = half(clamp(fr_bf16(kp[poff + 6u]), -65504.0f, 65504.0f));
                if (poff + 7u < pe) z1.w = half(clamp(fr_bf16(kp[poff + 7u]), -65504.0f, 65504.0f));
                dst[0] = z0; dst[1] = z1;
            }
        } else {
            dst[0] = half4(0.0h); dst[1] = half4(0.0h);
        }
    }
}

/* MQA-16 Shared-Latent Split-KV Absorbed MLA Decode (Metal 3.2 simdgroup_half8x8, GOLD 7,680 B, 0 BC!)
 *   - 16x less DRAM reads of lat_kv vs per-head grid.y == qh!
 *   - 7,680 B (7.50 KiB <= 8 KiB) TG SRAM (GOLD!), 0 B alloca, 0 BC, MaxT=1024
 *   - Supports BF16, Q8_0 (c_kv INT8 + k_pe BF16), and FP8_E4M3 (c_kv FP8 + k_pe BF16)
 *   - Supports fixed split_bs (0-ULP B=1 == B=8 ragged batch parity!), nsp up to 128, SWA & sinks! */
kernel void be_m5_mla_mqa16_splitkv_fast512(
    device const float *q_abs [[buffer(0)]],      /* [M, qh, kl + pe] */
    device const uint8_t *lat_kv [[buffer(1)]],   /* [max_batch * max_seq, row_bytes] */
    device const float *lat_sc [[buffer(2)]],     /* [max_batch * max_seq, kl/32] (when lat_mode != 0) */
    device const float *sinks [[buffer(3)]],      /* [qh] optional learned sink logit */
    device float *part_out [[buffer(4)]],         /* [M, qh, n_splits, kl + 2] */
    constant FrMlaSdpaP &p [[buffer(5)]],
    constant FrBatchRagMeta &bm [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[32 * 68] __attribute__((aligned(16))); /* 4,352 B */
    threadgroup half sQ[16 * 68]  __attribute__((aligned(16))); /* 2,176 B */
    threadgroup half sP[16 * 36]  __attribute__((aligned(16))); /* 1,152 B -> Total 7,680 B (GOLD!) */
    uint spi = tgid.x, h0 = tgid.y * 16u, m = tgid.z;
    if (spi >= p.n_splits || h0 >= p.qh || m >= p.M) return;

    uint stride = p.kl + p.pe;
    uint sl = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint seq_len = (bm.is_batch != 0u) ? (bm.slot_pos[m] + 1u) : (p.sp + m + 1u);
    uint row_bytes = (p.lat_mode == 0u) ? (stride * 2u) : (p.kl + p.pe * 2u);
    device const uint8_t *lat_sl = lat_kv + ulong(sl) * bm.max_seq * row_bytes;
    device const float *lat_sc_sl = lat_sc + ulong(sl) * bm.max_seq * (p.kl >> 5u);
    uint t_lo = (p.win > 0u && seq_len > p.win) ? (seq_len - p.win) : 0u;
    uint total_n = seq_len - t_lo;
    uint per_sp = (p.split_bs > 0u) ? p.split_bs : ((total_n + p.n_splits - 1u) / p.n_splits);
    uint i_beg = spi * per_sp;
    uint i_end = min(total_n, i_beg + per_sp);
    uint t_lim = t_lo + i_end;
    uint n_tiles = min(8u, p.kl >> 6u);

    simdgroup_float8x8 o00(0.0f), o01(0.0f), o02(0.0f), o03(0.0f);
    simdgroup_float8x8 o04(0.0f), o05(0.0f), o06(0.0f), o07(0.0f);
    simdgroup_float8x8 o10(0.0f), o11(0.0f), o12(0.0f), o13(0.0f);
    simdgroup_float8x8 o14(0.0f), o15(0.0f), o16(0.0f), o17(0.0f);

    uint h_lo = h0 + sg;
    uint h_hi = h0 + 8u + sg;
    float m_max0 = (spi == 0u && p.has_sink != 0u && h_lo < p.qh) ? sinks[h_lo] : -INFINITY;
    float l_sum0 = (spi == 0u && p.has_sink != 0u && h_lo < p.qh) ? 1.0f : 0.0f;
    float m_max1 = (spi == 0u && p.has_sink != 0u && h_hi < p.qh) ? sinks[h_hi] : -INFINITY;
    float l_sum1 = (spi == 0u && p.has_sink != 0u && h_hi < p.qh) ? 1.0f : 0.0f;

    uint sg_m = sg >> 2u, sg_c = sg & 3u;
    uint qr = tid >> 4u, qc = (tid & 15u) * 4u;
    uint kr = tid >> 3u, kc = (tid & 7u) * 8u;
    const float sc_log2 = p.sc * 1.44269504089f;

    for (uint ii = i_beg; ii < i_end; ii += 32u) {
        uint t0 = t_lo + ii;
        simdgroup_float8x8 sc_acc(0.0f);
        for (uint d0 = 0u; d0 < stride; d0 += 64u) {
            uint gh = h0 + qr, gdq = d0 + qc;
            threadgroup half4 *dq = (threadgroup half4 *)(sQ + qr * 68u + qc);
            if (gh < p.qh && gdq + 3u < stride) {
                float4 qv = *(device const float4 *)(q_abs + (ulong(m) * p.qh + gh) * stride + gdq);
                *dq = half4(clamp(qv, -65504.0f, 65504.0f));
            } else {
                half4 z(0.0h);
                if (gh < p.qh) {
                    device const float *qp = q_abs + (ulong(m) * p.qh + gh) * stride;
                    if (gdq + 0u < stride) z.x = half(clamp(qp[gdq + 0u], -65504.0f, 65504.0f));
                    if (gdq + 1u < stride) z.y = half(clamp(qp[gdq + 1u], -65504.0f, 65504.0f));
                    if (gdq + 2u < stride) z.z = half(clamp(qp[gdq + 2u], -65504.0f, 65504.0f));
                    if (gdq + 3u < stride) z.w = half(clamp(qp[gdq + 3u], -65504.0f, 65504.0f));
                }
                *dq = z;
            }
            uint kt = t0 + kr, gdk = d0 + kc;
            threadgroup half4 *dkv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_lim) {
                fr_mla_load_kv8_to_half4(lat_sl, lat_sc_sl, kt, gdk, p.kl, p.pe, p.lat_mode, dkv);
            } else {
                dkv[0] = half4(0.0h); dkv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sQ + (sg_m * 8u) * 68u + ks, 68u);
                simdgroup_load(mk, sKV + (sg_c * 8u) * 68u + ks, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(sc_acc, mq, mk, sc_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *sS = (threadgroup float *)sKV;
        threadgroup float *sDiag = sS + 576u;
        simdgroup_store(sc_acc, sS + sg * 72u, 8u);
        if (tid < 128u) sDiag[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kpos = t0 + lane;
        uint tile_c = lane >> 3u, in_c = lane & 7u;
        #define FR_MQA16_SM(ROW_OFF, SG_BLK, HEAD_ID, MMAX, LSUM, DIAG_OFF) do { \
            float score = sS[((SG_BLK) * 4u + tile_c) * 72u + sg * 8u + in_c] * sc_log2; \
            bool valid = ((HEAD_ID) < p.qh) && (kpos < t_lim); \
            if (!valid) score = -1e30f; \
            float rmax = simd_max(score); \
            float alp = 1.0f, pv = 0.0f; \
            if (rmax > -1e29f) { \
                float pm_l2 = ((MMAX) == -INFINITY) ? -1e30f : ((MMAX) * 1.44269504089f); \
                float nm_l2 = max(pm_l2, rmax); \
                alp = ((MMAX) == -INFINITY) ? 0.0f : fast::exp2(pm_l2 - nm_l2); \
                pv = valid ? fast::exp2(score - nm_l2) : 0.0f; \
                (LSUM) = (LSUM) * alp + simd_sum(pv); \
                (MMAX) = nm_l2 * 0.69314718056f; \
            } \
            sP[(ROW_OFF) * 36u + lane] = half(pv); \
            if (lane == 0u) sDiag[(DIAG_OFF) + sg * 8u + sg] = alp; \
        } while (0)
        FR_MQA16_SM(sg,      0u, h_lo, m_max0, l_sum0, 0u);
        FR_MQA16_SM(sg + 8u, 1u, h_hi, m_max1, l_sum1, 64u);
        #undef FR_MQA16_SM
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_alp0, m_alp1, m_tmp;
        simdgroup_load(m_alp0, sDiag, 8u);
        simdgroup_load(m_alp1, sDiag + 64u, 8u);
        #define FR_MQA16_SC(O0, O1) do { \
            simdgroup_multiply(m_tmp, m_alp0, (O0)); (O0) = m_tmp; \
            simdgroup_multiply(m_tmp, m_alp1, (O1)); (O1) = m_tmp; \
        } while (0)
        if (n_tiles > 0u) FR_MQA16_SC(o00, o10);
        if (n_tiles > 1u) FR_MQA16_SC(o01, o11);
        if (n_tiles > 2u) FR_MQA16_SC(o02, o12);
        if (n_tiles > 3u) FR_MQA16_SC(o03, o13);
        if (n_tiles > 4u) FR_MQA16_SC(o04, o14);
        if (n_tiles > 5u) FR_MQA16_SC(o05, o15);
        if (n_tiles > 6u) FR_MQA16_SC(o06, o16);
        if (n_tiles > 7u) FR_MQA16_SC(o07, o17);
        #undef FR_MQA16_SC
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0u; c < n_tiles; ++c) {
            uint kt = t0 + kr, gdv = c * 64u + kc;
            threadgroup half4 *dv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_lim) {
                fr_mla_load_kv8_to_half4(lat_sl, lat_sc_sl, kt, gdv, p.kl, p.pe, p.lat_mode, dv);
            } else {
                dv[0] = half4(0.0h); dv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #define FR_MQA16_V(O0, O1) do { \
                for (uint ks = 0u; ks < 32u; ks += 8u) { \
                    simdgroup_half8x8 mp0, mp1, mv; \
                    simdgroup_load(mv,  sKV + ks * 68u + sg * 8u, 68u); \
                    simdgroup_load(mp0, sP + ks, 36u); \
                    simdgroup_load(mp1, sP + 8u * 36u + ks, 36u); \
                    simdgroup_multiply_accumulate((O0), mp0, mv, (O0)); \
                    simdgroup_multiply_accumulate((O1), mp1, mv, (O1)); \
                } \
            } while (0)
            if      (c == 0u) FR_MQA16_V(o00, o10);
            else if (c == 1u) FR_MQA16_V(o01, o11);
            else if (c == 2u) FR_MQA16_V(o02, o12);
            else if (c == 3u) FR_MQA16_V(o03, o13);
            else if (c == 4u) FR_MQA16_V(o04, o14);
            else if (c == 5u) FR_MQA16_V(o05, o15);
            else if (c == 6u) FR_MQA16_V(o06, o16);
            else              FR_MQA16_V(o07, o17);
            #undef FR_MQA16_V
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sOut = (threadgroup float *)sKV;
    uint pstr = p.kl + 2u;
    #define FR_MQA16_ST(O0, O1, CIDX) do { \
        if ((CIDX) < n_tiles) { \
            uint col0 = (CIDX) * 64u + sg * 8u; \
            simdgroup_store((O0), sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + r < p.qh && col0 + c < p.kl) \
                    part_out[((ulong(m) * p.qh + h0 + r) * p.n_splits + spi) * pstr + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_store((O1), sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + 8u + r < p.qh && col0 + c < p.kl) \
                    part_out[((ulong(m) * p.qh + h0 + 8u + r) * p.n_splits + spi) * pstr + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)
    FR_MQA16_ST(o00, o10, 0u); FR_MQA16_ST(o01, o11, 1u); FR_MQA16_ST(o02, o12, 2u); FR_MQA16_ST(o03, o13, 3u);
    FR_MQA16_ST(o04, o14, 4u); FR_MQA16_ST(o05, o15, 5u); FR_MQA16_ST(o06, o16, 6u); FR_MQA16_ST(o07, o17, 7u);
    #undef FR_MQA16_ST
    if (lane == 0u) {
        if (h_lo < p.qh) {
            device float *d0 = part_out + ((ulong(m) * p.qh + h_lo) * p.n_splits + spi) * pstr;
            d0[p.kl] = m_max0; d0[p.kl + 1u] = l_sum0;
        }
        if (h_hi < p.qh) {
            device float *d1 = part_out + ((ulong(m) * p.qh + h_hi) * p.n_splits + spi) * pstr;
            d1[p.kl] = m_max1; d1[p.kl + 1u] = l_sum1;
        }
    }
}

/* MQA-16 Shared-Latent FlashMLA Prefill (Metal 3.2 fallback: 1 token x 16 heads, 256 threads, GOLD 7,680 B, 0 BC!) */
kernel void be_m5_mla_flash_prefill_mqa16(
    device const float *q_abs [[buffer(0)]],      /* [M, qh, kl + pe] */
    device const uint8_t *lat_kv [[buffer(1)]],   /* [max_seq, row_bytes] */
    device const float *lat_sc [[buffer(2)]],     /* [max_seq, kl/32] */
    device const float *sinks [[buffer(3)]],      /* [qh] optional learned sink logit */
    device float *lat_out [[buffer(4)]],          /* [M, qh, kl] */
    constant FrMlaSdpaP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[32 * 68] __attribute__((aligned(16))); /* 4,352 B */
    threadgroup half sQ[16 * 68]  __attribute__((aligned(16))); /* 2,176 B */
    threadgroup half sP[16 * 36]  __attribute__((aligned(16))); /* 1,152 B -> Total 7,680 B (GOLD, 0 BC!) */
    uint q0 = tgid.x, h0 = tgid.y * 16u;
    if (q0 >= p.M || h0 >= p.qh) return;
    uint stride = p.kl + p.pe;
    uint t_max = p.sp + q0 + 1u;
    uint t_lo = (p.win > 0u && t_max > p.win) ? (t_max - p.win) : 0u;
    uint n_tiles = min(8u, p.kl >> 6u);

    simdgroup_float8x8 o00(0.0f), o01(0.0f), o02(0.0f), o03(0.0f);
    simdgroup_float8x8 o04(0.0f), o05(0.0f), o06(0.0f), o07(0.0f);
    simdgroup_float8x8 o10(0.0f), o11(0.0f), o12(0.0f), o13(0.0f);
    simdgroup_float8x8 o14(0.0f), o15(0.0f), o16(0.0f), o17(0.0f);

    uint h_lo = h0 + sg, h_hi = h0 + 8u + sg;
    float m_max0 = (p.has_sink != 0u && h_lo < p.qh) ? sinks[h_lo] : -INFINITY;
    float l_sum0 = (p.has_sink != 0u && h_lo < p.qh) ? 1.0f : 0.0f;
    float m_max1 = (p.has_sink != 0u && h_hi < p.qh) ? sinks[h_hi] : -INFINITY;
    float l_sum1 = (p.has_sink != 0u && h_hi < p.qh) ? 1.0f : 0.0f;

    uint sg_m = sg >> 2u, sg_c = sg & 3u;
    uint qr = tid >> 4u, qc = (tid & 15u) * 4u;
    uint kr = tid >> 3u, kc = (tid & 7u) * 8u;
    const float sc_log2 = p.sc * 1.44269504089f;

    for (uint t0 = t_lo; t0 < t_max; t0 += 32u) {
        simdgroup_float8x8 sc_acc(0.0f);
        for (uint d0 = 0u; d0 < stride; d0 += 64u) {
            uint gh = h0 + qr, gdq = d0 + qc;
            threadgroup half4 *dq = (threadgroup half4 *)(sQ + qr * 68u + qc);
            if (gh < p.qh && gdq + 3u < stride) {
                float4 qv = *(device const float4 *)(q_abs + (ulong(q0) * p.qh + gh) * stride + gdq);
                *dq = half4(clamp(qv, -65504.0f, 65504.0f));
            } else {
                half4 z(0.0h);
                if (gh < p.qh) {
                    device const float *qp = q_abs + (ulong(q0) * p.qh + gh) * stride;
                    if (gdq + 0u < stride) z.x = half(clamp(qp[gdq + 0u], -65504.0f, 65504.0f));
                    if (gdq + 1u < stride) z.y = half(clamp(qp[gdq + 1u], -65504.0f, 65504.0f));
                    if (gdq + 2u < stride) z.z = half(clamp(qp[gdq + 2u], -65504.0f, 65504.0f));
                    if (gdq + 3u < stride) z.w = half(clamp(qp[gdq + 3u], -65504.0f, 65504.0f));
                }
                *dq = z;
            }
            uint kt = t0 + kr, gdk = d0 + kc;
            threadgroup half4 *dkv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_max) fr_mla_load_kv8_to_half4(lat_kv, lat_sc, kt, gdk, p.kl, p.pe, p.lat_mode, dkv);
            else { dkv[0] = half4(0.0h); dkv[1] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sQ  + (sg_m * 8u) * 68u + ks, 68u);
                simdgroup_load(mk, sKV + (sg_c * 8u) * 68u + ks, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(sc_acc, mq, mk, sc_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *sS = (threadgroup float *)sKV;
        threadgroup float *sDiag = sS + 576u;
        simdgroup_store(sc_acc, sS + sg * 72u, 8u);
        if (tid < 128u) sDiag[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kpos = t0 + lane;
        uint tile_c = lane >> 3u, in_c = lane & 7u;
        #define FR_PF32_SM(ROW_OFF, SG_BLK, HEAD_ID, MMAX, LSUM, DIAG_OFF) do { \
            float score = sS[((SG_BLK) * 4u + tile_c) * 72u + sg * 8u + in_c] * sc_log2; \
            bool valid = ((HEAD_ID) < p.qh) && (kpos < t_max); \
            if (!valid) score = -1e30f; \
            float rmax = simd_max(score); \
            float alp = 1.0f, pv = 0.0f; \
            if (rmax > -1e29f) { \
                float pm_l2 = ((MMAX) == -INFINITY) ? -1e30f : ((MMAX) * 1.44269504089f); \
                float nm_l2 = max(pm_l2, rmax); \
                alp = ((MMAX) == -INFINITY) ? 0.0f : fast::exp2(pm_l2 - nm_l2); \
                pv = valid ? fast::exp2(score - nm_l2) : 0.0f; \
                (LSUM) = (LSUM) * alp + simd_sum(pv); \
                (MMAX) = nm_l2 * 0.69314718056f; \
            } \
            sP[(ROW_OFF) * 36u + lane] = half(pv); \
            if (lane == 0u) sDiag[(DIAG_OFF) + sg * 8u + sg] = alp; \
        } while (0)
        FR_PF32_SM(sg,      0u, h_lo, m_max0, l_sum0, 0u);
        FR_PF32_SM(sg + 8u, 1u, h_hi, m_max1, l_sum1, 64u);
        #undef FR_PF32_SM
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_alp0, m_alp1, m_tmp;
        simdgroup_load(m_alp0, sDiag, 8u);
        simdgroup_load(m_alp1, sDiag + 64u, 8u);
        #define FR_PF32_SC(O0, O1) do { \
            simdgroup_multiply(m_tmp, m_alp0, (O0)); (O0) = m_tmp; \
            simdgroup_multiply(m_tmp, m_alp1, (O1)); (O1) = m_tmp; \
        } while (0)
        if (n_tiles > 0u) FR_PF32_SC(o00, o10);
        if (n_tiles > 1u) FR_PF32_SC(o01, o11);
        if (n_tiles > 2u) FR_PF32_SC(o02, o12);
        if (n_tiles > 3u) FR_PF32_SC(o03, o13);
        if (n_tiles > 4u) FR_PF32_SC(o04, o14);
        if (n_tiles > 5u) FR_PF32_SC(o05, o15);
        if (n_tiles > 6u) FR_PF32_SC(o06, o16);
        if (n_tiles > 7u) FR_PF32_SC(o07, o17);
        #undef FR_PF32_SC
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0u; c < n_tiles; ++c) {
            uint kt = t0 + kr, gdv = c * 64u + kc;
            threadgroup half4 *dv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_max) fr_mla_load_kv8_to_half4(lat_kv, lat_sc, kt, gdv, p.kl, p.pe, p.lat_mode, dv);
            else { dv[0] = half4(0.0h); dv[1] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #define FR_PF32_V(O0, O1) do { \
                for (uint ks = 0u; ks < 32u; ks += 8u) { \
                    simdgroup_half8x8 mp0, mp1, mv; \
                    simdgroup_load(mv,  sKV + ks * 68u + sg * 8u, 68u); \
                    simdgroup_load(mp0, sP + ks, 36u); \
                    simdgroup_load(mp1, sP + 8u * 36u + ks, 36u); \
                    simdgroup_multiply_accumulate((O0), mp0, mv, (O0)); \
                    simdgroup_multiply_accumulate((O1), mp1, mv, (O1)); \
                } \
            } while (0)
            if      (c == 0u) FR_PF32_V(o00, o10);
            else if (c == 1u) FR_PF32_V(o01, o11);
            else if (c == 2u) FR_PF32_V(o02, o12);
            else if (c == 3u) FR_PF32_V(o03, o13);
            else if (c == 4u) FR_PF32_V(o04, o14);
            else if (c == 5u) FR_PF32_V(o05, o15);
            else if (c == 6u) FR_PF32_V(o06, o16);
            else              FR_PF32_V(o07, o17);
            #undef FR_PF32_V
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sOut = (threadgroup float *)sKV;
    threadgroup float *sDiag = (threadgroup float *)sQ;
    if (tid < 128u) sDiag[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        sDiag[ 0u + sg * 8u + sg] = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        sDiag[64u + sg * 8u + sg] = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 mi0, mi1, m_out;
    simdgroup_load(mi0, sDiag +  0u, 8u);
    simdgroup_load(mi1, sDiag + 64u, 8u);
    #define FR_PF32_ST(O0, O1, CIDX) do { \
        if ((CIDX) < n_tiles) { \
            uint col0 = (CIDX) * 64u + sg * 8u; \
            simdgroup_multiply(m_out, mi0, (O0)); \
            simdgroup_store(m_out, sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + r < p.qh && col0 + c < p.kl) \
                    lat_out[(ulong(q0) * p.qh + h0 + r) * p.kl + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_multiply(m_out, mi1, (O1)); \
            simdgroup_store(m_out, sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + 8u + r < p.qh && col0 + c < p.kl) \
                    lat_out[(ulong(q0) * p.qh + h0 + 8u + r) * p.kl + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)
    FR_PF32_ST(o00, o10, 0u); FR_PF32_ST(o01, o11, 1u); FR_PF32_ST(o02, o12, 2u); FR_PF32_ST(o03, o13, 3u);
    FR_PF32_ST(o04, o14, 4u); FR_PF32_ST(o05, o15, 5u); FR_PF32_ST(o06, o16, 6u); FR_PF32_ST(o07, o17, 7u);
    #undef FR_PF32_ST
}

kernel void be_m_mla_absorbed_sdpa_part(
    device const float *q_abs [[buffer(0)]],      /* [M, QH, kl + pe] */
    device const uint16_t *lat_kv [[buffer(1)]],  /* [max_batch * max_seq, kl + pe] BF16 */
    device const float *sinks [[buffer(2)]],      /* [QH] optional learned sink logit */
    device const int32_t *sp_idx [[buffer(3)]],   /* [M, n_sparse] optional sparse KV indices */
    device float *part_out [[buffer(4)]],         /* [M, QH, n_splits, kl + 2] (out[kl], m, l) */
    constant FrMlaSdpaP &p [[buffer(5)]],
    constant FrBatchRagMeta &bm [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint spi = tgid.x, h = tgid.y, m = tgid.z;
    if (spi >= p.n_splits || h >= p.qh || m >= p.M) return;
    uint stride = p.kl + p.pe;
    uint sl = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint seq_len = (bm.is_batch != 0u) ? (bm.slot_pos[m] + 1u) : (p.sp + m + 1u);
    device const uint16_t *lat_sl = lat_kv + ulong(sl) * bm.max_seq * stride;
    uint t_lo = (p.win > 0u && seq_len > p.win) ? (seq_len - p.win) : 0u;
    uint total_n = (p.n_sparse > 0u && p.n_sparse < (seq_len - t_lo)) ? p.n_sparse : (seq_len - t_lo);
    uint per_sp = (total_n + p.n_splits - 1u) / p.n_splits;
    uint i_beg = spi * per_sp;
    uint i_end = min(total_n, i_beg + per_sp);

    /* 128 threads (4 SGs): stage Q_abs[kl+pe] in threadgroup SRAM (2.3 KiB!) -> 0 DRAM re-reads! */
    threadgroup float sQ[640];
    threadgroup float sOut[512];
    threadgroup float sDot[4];
    device const float *qh = q_abs + (ulong(m) * p.qh + h) * stride;
    for (uint d = tid; d < stride; d += 128u) sQ[d] = qh[d];
    for (uint d = tid; d < p.kl; d += 128u) sOut[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = (spi == 0u && p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum = (spi == 0u && p.has_sink != 0u) ? 1.0f : 0.0f;

    for (uint ii = i_beg; ii < i_end; ++ii) {
        uint t = (p.n_sparse > 0u && p.n_sparse < (seq_len - t_lo)) ? uint(sp_idx[ulong(m) * p.n_sparse + ii]) : (t_lo + ii);
        if (t >= seq_len) continue;
        device const ushort4 *kv4 = (device const ushort4 *)(lat_sl + ulong(t) * stride);
        float dpart = 0.0f;
        uint s4 = stride >> 2u;
        for (uint j = tid; j < s4; j += 128u) {
            ushort4 ku = kv4[j];
            float4 kv = float4(fr_bf16(ku.x), fr_bf16(ku.y), fr_bf16(ku.z), fr_bf16(ku.w));
            dpart += dot(kv, *(threadgroup const float4 *)(sQ + j * 4u));
        }
        dpart = simd_sum(dpart);
        if (lane == 0u) sDot[sg] = dpart;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (sDot[0] + sDot[1] + sDot[2] + sDot[3]) * p.sc;
        float nm = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - nm);
        float beta  = metal::precise::exp(score - nm);
        l_sum = l_sum * alpha + beta;
        m_max = nm;
        uint kl4 = p.kl >> 2u;
        for (uint j = tid; j < kl4; j += 128u) {
            ushort4 ku = kv4[j];
            float4 kv = float4(fr_bf16(ku.x), fr_bf16(ku.y), fr_bf16(ku.z), fr_bf16(ku.w));
            threadgroup float4 *op = (threadgroup float4 *)(sOut + j * 4u);
            *op = (*op) * alpha + kv * beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst = part_out + ((ulong(m) * p.qh + h) * p.n_splits + spi) * (p.kl + 2u);
    for (uint d = tid; d < p.kl; d += 128u) dst[d] = sOut[d];
    if (tid == 0u) { dst[p.kl] = m_max; dst[p.kl + 1u] = l_sum; }
}

/* Wave 10E: 1-Pass Register-Resident 4-Token-Per-Barrier Absorbed MLA Decode (kl == 512, pe <= 128)!
 * - 64 B TG SRAM (100% occupancy M1-M5), 0 B alloca, 1024 MaxT
 * - Reads lat_kv[t] ONCE per token into registers (2x less DRAM BW vs 2-pass)
 * - 1 threadgroup_barrier per 4 KV tokens (8x fewer barriers)
 * - Supports ragged batching (slot_id/slot_pos), learned sinks, and SWA! */
kernel void be_m_mla_absorbed_sdpa_fast512(
    device const float *q_abs [[buffer(0)]],      /* [M, QH, 512 + pe] */
    device const uint16_t *lat_kv [[buffer(1)]],  /* [max_batch * max_seq, 512 + pe] BF16 */
    device const float *sinks [[buffer(2)]],      /* [QH] optional learned sink logit */
    device float *part_out [[buffer(3)]],         /* [M, QH, n_splits, 514] */
    constant FrMlaSdpaP &p [[buffer(4)]],
    constant FrBatchRagMeta &bm [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint spi = tgid.x, h = tgid.y, m = tgid.z;
    if (spi >= p.n_splits || h >= p.qh || m >= p.M) return;
    uint stride = 512u + p.pe;
    uint sl = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint seq_len = (bm.is_batch != 0u) ? (bm.slot_pos[m] + 1u) : (p.sp + m + 1u);
    device const uint16_t *lat_sl = lat_kv + ulong(sl) * bm.max_seq * stride;
    uint t_lo = (p.win > 0u && seq_len > p.win) ? (seq_len - p.win) : 0u;
    uint total_n = seq_len - t_lo;
    uint per_sp = (total_n + p.n_splits - 1u) / p.n_splits;
    uint i_beg = spi * per_sp;
    uint i_end = min(total_n, i_beg + per_sp);

    device const float *qh = q_abs + (ulong(m) * p.qh + h) * stride;
    float4 q_v = *(device const float4 *)(qh + tid * 4u);
    uint pe4 = p.pe >> 2u;
    float4 q_pe = (tid < pe4) ? *(device const float4 *)(qh + 512u + tid * 4u) : float4(0.0f);
    float4 o_acc = float4(0.0f);

    threadgroup float sDot[32]; /* 2 banks x 4 tokens x 4 SGs: a slow simdgroup may still read the last bank */
    uint bk = 0u;
    float m_max = (spi == 0u && p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum = (spi == 0u && p.has_sink != 0u) ? 1.0f : 0.0f;

    uint ii = i_beg;
    for (; ii + 3u < i_end; ii += 4u) {
        uint t0 = t_lo + ii;
        device const ushort4 *k0 = (device const ushort4 *)(lat_sl + ulong(t0 + 0u) * stride);
        device const ushort4 *k1 = (device const ushort4 *)(lat_sl + ulong(t0 + 1u) * stride);
        device const ushort4 *k2 = (device const ushort4 *)(lat_sl + ulong(t0 + 2u) * stride);
        device const ushort4 *k3 = (device const ushort4 *)(lat_sl + ulong(t0 + 3u) * stride);
        ushort4 u0 = k0[tid], u1 = k1[tid], u2 = k2[tid], u3 = k3[tid];
        float4 kv0 = float4(fr_bf16(u0.x), fr_bf16(u0.y), fr_bf16(u0.z), fr_bf16(u0.w));
        float4 kv1 = float4(fr_bf16(u1.x), fr_bf16(u1.y), fr_bf16(u1.z), fr_bf16(u1.w));
        float4 kv2 = float4(fr_bf16(u2.x), fr_bf16(u2.y), fr_bf16(u2.z), fr_bf16(u2.w));
        float4 kv3 = float4(fr_bf16(u3.x), fr_bf16(u3.y), fr_bf16(u3.z), fr_bf16(u3.w));
        float d0 = dot(kv0, q_v), d1 = dot(kv1, q_v), d2 = dot(kv2, q_v), d3 = dot(kv3, q_v);
        if (tid < pe4) {
            ushort4 p0 = k0[128u + tid], p1 = k1[128u + tid], p2 = k2[128u + tid], p3 = k3[128u + tid];
            d0 += dot(float4(fr_bf16(p0.x), fr_bf16(p0.y), fr_bf16(p0.z), fr_bf16(p0.w)), q_pe);
            d1 += dot(float4(fr_bf16(p1.x), fr_bf16(p1.y), fr_bf16(p1.z), fr_bf16(p1.w)), q_pe);
            d2 += dot(float4(fr_bf16(p2.x), fr_bf16(p2.y), fr_bf16(p2.z), fr_bf16(p2.w)), q_pe);
            d3 += dot(float4(fr_bf16(p3.x), fr_bf16(p3.y), fr_bf16(p3.z), fr_bf16(p3.w)), q_pe);
        }
        d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
        bk ^= 16u;
        if (lane == 0u) {
            sDot[bk + 0u * 4u + sg] = d0; sDot[bk + 1u * 4u + sg] = d1;
            sDot[bk + 2u * 4u + sg] = d2; sDot[bk + 3u * 4u + sg] = d3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc0 = (sDot[bk + 0u] + sDot[bk + 1u] + sDot[bk + 2u] + sDot[bk + 3u])  * p.sc;
        float sc1 = (sDot[bk + 4u] + sDot[bk + 5u] + sDot[bk + 6u] + sDot[bk + 7u])  * p.sc;
        float sc2 = (sDot[bk + 8u] + sDot[bk + 9u] + sDot[bk + 10u] + sDot[bk + 11u]) * p.sc;
        float sc3 = (sDot[bk + 12u] + sDot[bk + 13u] + sDot[bk + 14u] + sDot[bk + 15u]) * p.sc;
        float nm = max(m_max, max(max(sc0, sc1), max(sc2, sc3)));
        float alp = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - nm);
        float b0 = metal::precise::exp(sc0 - nm);
        float b1 = metal::precise::exp(sc1 - nm);
        float b2 = metal::precise::exp(sc2 - nm);
        float b3 = metal::precise::exp(sc3 - nm);
        l_sum = l_sum * alp + (b0 + b1 + b2 + b3);
        m_max = nm;
        o_acc = o_acc * alp + kv0 * b0 + kv1 * b1 + kv2 * b2 + kv3 * b3;
    }
    for (; ii < i_end; ++ii) {
        uint t = t_lo + ii;
        device const ushort4 *kt = (device const ushort4 *)(lat_sl + ulong(t) * stride);
        ushort4 ut = kt[tid];
        float4 kv = float4(fr_bf16(ut.x), fr_bf16(ut.y), fr_bf16(ut.z), fr_bf16(ut.w));
        float dt = dot(kv, q_v);
        if (tid < pe4) {
            ushort4 pt = kt[128u + tid];
            dt += dot(float4(fr_bf16(pt.x), fr_bf16(pt.y), fr_bf16(pt.z), fr_bf16(pt.w)), q_pe);
        }
        dt = simd_sum(dt);
        bk ^= 16u;
        if (lane == 0u) sDot[bk + sg] = dt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = (sDot[bk] + sDot[bk + 1u] + sDot[bk + 2u] + sDot[bk + 3u]) * p.sc;
        float nm = max(m_max, sc);
        float alp = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - nm);
        float bt  = metal::precise::exp(sc - nm);
        l_sum = l_sum * alp + bt;
        m_max = nm;
        o_acc = o_acc * alp + kv * bt;
    }

    device float *dst = part_out + ((ulong(m) * p.qh + h) * p.n_splits + spi) * 514u;
    *(device float4 *)(dst + tid * 4u) = o_acc;
    if (tid == 0u) { dst[512u] = m_max; dst[513u] = l_sum; }
}

kernel void be_m_mla_absorbed_sdpa_merge(
    device const float *part_out [[buffer(0)]], /* [M, QH, n_splits, kl + 2] */
    device float *lat_out [[buffer(1)]],        /* [M, QH, kl] */
    constant FrMlaSdpaP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.qh || m >= p.M) return;
    threadgroup float s_w[256]; /* 1,024 B GOLD: cache split weights once per TG! */
    threadgroup float s_meta[2];
    device const float *base = part_out + (ulong(m) * p.qh + h) * p.n_splits * (p.kl + 2u);
    uint nsp_c = min(p.n_splits, 256u);
    if (tid == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < p.n_splits; ++s) gm = max(gm, base[s * (p.kl + 2u) + p.kl]);
        float gl = 0.0f;
        for (uint s = 0u; s < p.n_splits; ++s) {
            float ms = base[s * (p.kl + 2u) + p.kl];
            float ls = base[s * (p.kl + 2u) + p.kl + 1u];
            float w = (ms > -INFINITY && ls > 0.0f) ? metal::precise::exp(ms - gm) : 0.0f;
            if (s < 256u) s_w[s] = w;
            gl = fma(ls, w, gl);
        }
        s_meta[0] = gm;
        s_meta[1] = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = s_meta[0], inv_l = s_meta[1];
    device float *dst = lat_out + (ulong(m) * p.qh + h) * p.kl;
    for (uint d = tid; d < p.kl; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < nsp_c; ++s) {
            float w = s_w[s];
            if (w > 0.0f) acc = fma(base[s * (p.kl + 2u) + d], w, acc);
        }
        for (uint s = nsp_c; s < p.n_splits; ++s) {
            float ms = base[s * (p.kl + 2u) + p.kl];
            if (ms > -INFINITY) acc = fma(base[s * (p.kl + 2u) + d], metal::precise::exp(ms - gm), acc);
        }
        dst[d] = acc * inv_l;
    }
}

/* Project absorbed latent output [M, QH, kl] x W_UV [QH, vd, kl] -> [M, QH, vd] + optional sigmoid gate! */
struct FrMlaVProjP { uint M; uint qh; uint kl; uint vd; uint gate_mode; /* 0=none, 1=elemwise, 2=headwise */ };
kernel void be_m_mla_project_v(
    device const float *lat_out [[buffer(0)]], /* [M, QH, kl] */
    device const uint16_t *w_uv [[buffer(1)]], /* [QH, vd, kl] BF16 */
    device const float *gate [[buffer(2)]],    /* [M, QH*vd] (mode=1) or [M, QH] (mode=2) */
    device float *out [[buffer(3)]],           /* [M, QH, vd] */
    constant FrMlaVProjP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint v_idx = tgid.x * 4u + sg;
    uint h = tgid.y, m = tgid.z;
    if (v_idx >= p.vd || h >= p.qh || m >= p.M) return;
    device const float4 *l4 = (device const float4 *)(lat_out + (ulong(m) * p.qh + h) * p.kl);
    device const ushort4 *w4 = (device const ushort4 *)(w_uv + (ulong(h) * p.vd + v_idx) * p.kl);
    float acc = 0.0f;
    uint kl4 = p.kl >> 2u;
    for (uint i = lane; i < kl4; i += 32u) {
        ushort4 wu = w4[i];
        acc += dot(l4[i], float4(fr_bf16(wu.x), fr_bf16(wu.y), fr_bf16(wu.z), fr_bf16(wu.w)));
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.gate_mode == 1u) acc *= fr_sigmoid(gate[(ulong(m) * p.qh + h) * p.vd + v_idx]);
        else if (p.gate_mode == 2u) acc *= fr_sigmoid(gate[ulong(m) * p.qh + h]);
        out[(ulong(m) * p.qh + h) * p.vd + v_idx] = acc;
    }
}

/* ============================================================================
 * 3. KDA (Key-Dependent Decay Attention — Ling-3.3 63/72 layers!)
 *   - Separate depthwise causal conv1d + SiLU on Q, K, V (ck=4)
 *   - Per-element diagonal decay: exp(max(-exp(A_log[h]) * softplus(f + dt_bias), lb))
 *   - Coalesced float4 state S[hv, dk, dv] recurrence + RMSNorm * gate(g)
 * ============================================================================ */
struct FrKdaConvP { uint M; uint D; uint ck; uint apply_silu; };
kernel void be_m_kda_conv1d_silu(
    device float *x [[buffer(0)]],        /* [M, D] in-place */
    device const float *cw [[buffer(1)]], /* [D, ck] */
    device float *st [[buffer(2)]],       /* [D, ck - 1] */
    constant FrKdaConvP &p [[buffer(3)]],
    uint d [[thread_position_in_grid]])
{
    if (d >= p.D) return;
    uint km1 = p.ck - 1u;
    device const float *c = cw + ulong(d) * p.ck;
    device float *s = st + ulong(d) * km1;
    float h0 = (km1 > 0u) ? s[0] : 0.0f;
    float h1 = (km1 > 1u) ? s[1] : 0.0f;
    float h2 = (km1 > 2u) ? s[2] : 0.0f;
    for (uint m = 0u; m < p.M; ++m) {
        float cur = x[ulong(m) * p.D + d];
        float sum = cur * c[km1];
        if (km1 == 3u) {
            sum = fma(h0, c[0], fma(h1, c[1], fma(h2, c[2], sum)));
            h0 = h1; h1 = h2; h2 = cur;
        } else if (km1 == 2u) {
            sum = fma(h0, c[0], fma(h1, c[1], sum));
            h0 = h1; h1 = cur;
        } else if (km1 == 1u) {
            sum = fma(h0, c[0], sum);
            h0 = cur;
        }
        x[ulong(m) * p.D + d] = (p.apply_silu != 0u) ? (sum * fr_sigmoid(sum)) : sum;
    }
    if (km1 > 0u) s[0] = h0;
    if (km1 > 1u) s[1] = h1;
    if (km1 > 2u) s[2] = h2;
}

struct FrKdaStepP {
    uint M; uint hk; uint hv; uint dk; uint dv;
    float lb; float eps; uint safe_gate; uint g_headwise;
};
kernel void be_m_kda_recur_step(
    device const float *q_in [[buffer(0)]],   /* [M, hk * dk] */
    device const float *k_in [[buffer(1)]],   /* [M, hk * dk] */
    device const float *v_in [[buffer(2)]],   /* [M, hv * dv] */
    device const float *f_in [[buffer(3)]],   /* [M, hv * dk] */
    device const float *b_in [[buffer(4)]],   /* [M, hv] */
    device const float *alog [[buffer(5)]],   /* [hv] */
    device const float *dtb [[buffer(6)]],    /* [hv * dk] */
    device float *state [[buffer(7)]],        /* [hv, dk, dv] */
    device float *y_out [[buffer(8)]],        /* [M, hv * dv] */
    constant FrKdaStepP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* Grid = (dv / 16, hv), threads = 128 (4 SGs x 4 dv-cols/SG = 16 dv cols/TG, coalesced float4!) */
    uint dv0 = tgid.x * 16u + sg * 4u;
    uint h = tgid.y;
    if (h >= p.hv || dv0 >= p.dv) return;
    uint kh = (p.hv == p.hk) ? h : (h / (p.hv / p.hk));
    float rate = metal::precise::exp(alog[h]);
    float q_sc = rsqrt(float(p.dk));
    threadgroup float sQ[256], sK[256], sDec[256];
    threadgroup float sNq[4], sNk[4];

    for (uint m = 0u; m < p.M; ++m) {
        device const float *qm = q_in + (ulong(m) * p.hk + kh) * p.dk;
        device const float *km = k_in + (ulong(m) * p.hk + kh) * p.dk;
        device const float *fm = f_in + (ulong(m) * p.hv + h)  * p.dk;
        device const float *dt = dtb  + ulong(h) * p.dk;
        float sq = 0.0f, sk = 0.0f;
        for (uint d = tid; d < p.dk; d += 128u) {
            float qv = qm[d], kv = km[d];
            sq = fma(qv, qv, sq); sk = fma(kv, kv, sk);
            float gr = (p.safe_gate != 0u)
                ? (p.lb * fr_sigmoid(rate * (fm[d] + dt[d])))
                : (-rate * fr_softplus(fm[d] + dt[d]));
            sDec[d] = metal::precise::exp(gr);
        }
        sq = simd_sum(sq); sk = simd_sum(sk);
        if (lane == 0u) { sNq[sg] = sq; sNk[sg] = sk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_q = rsqrt(sNq[0] + sNq[1] + sNq[2] + sNq[3] + 1e-6f) * q_sc;
        float inv_k = rsqrt(sNk[0] + sNk[1] + sNk[2] + sNk[3] + 1e-6f);
        for (uint d = tid; d < p.dk; d += 128u) { sQ[d] = qm[d] * inv_q; sK[d] = km[d] * inv_k; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float beta = fr_sigmoid(b_in[ulong(m) * p.hv + h]);
        device float *Sh = state + ulong(h) * p.dk * p.dv;
        float4 vpred = float4(0.0f);
        for (uint d = lane; d < p.dk; d += 32u) {
            device float4 *sp = (device float4 *)(Sh + ulong(d) * p.dv + dv0);
            float4 sv = (*sp) * sDec[d];
            *sp = sv;
            vpred += sv * sK[d];
        }
        vpred = float4(simd_sum(vpred.x), simd_sum(vpred.y), simd_sum(vpred.z), simd_sum(vpred.w));
        float4 vm = *(device const float4 *)(v_in + (ulong(m) * p.hv + h) * p.dv + dv0);
        float4 delta = (vm - vpred) * beta;
        const bool state_only = ((p.g_headwise & 2u) != 0u);
        float4 yv = float4(0.0f);
        for (uint d = lane; d < p.dk; d += 32u) {
            device float4 *sp = (device float4 *)(Sh + ulong(d) * p.dv + dv0);
            float4 sv = (*sp) + delta * sK[d];
            *sp = sv;
            if (!state_only) yv += sv * sQ[d];
        }
        if (!state_only) {
            yv = float4(simd_sum(yv.x), simd_sum(yv.y), simd_sum(yv.z), simd_sum(yv.w));
            if (lane == 0u) *(device float4 *)(y_out + (ulong(m) * p.hv + h) * p.dv + dv0) = yv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * Wave 12C: 3-Dispatch Chunked WY BT=64 KDA Prefill (<= 16 KiB TG, 0 B Alloca!)
 *   1. be_m_kda_wy64_pairwise_tri: L2 norm + vector-decay G[r,d] + K_hat/Q_hat/K_end + pairwise A, QKT
 *   2. be_m_kda_wy64_forward_sub:  64x64 exact lower-triangular forward substitution T_inv = A^-1
 *   3. be_m_kda_wy64_recur:        Register-resident S[dk,dv] simdgroup_float8x8 batched recurrence!
 * ============================================================================ */
kernel void be_m_kda_wy64_pairwise_tri(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *f_in [[buffer(2)]],
    device const float *b_in [[buffer(3)]],
    device const float *alog [[buffer(4)]],
    device const float *dtb [[buffer(5)]],
    device float *qhat_out [[buffer(6)]],   /* [M, hv * dk] */
    device float *khat_out [[buffer(7)]],   /* [M, hv * dk] */
    device float *kend_out [[buffer(8)]],   /* [M, hv * dk] */
    device float *gend_out [[buffer(9)]],   /* [hv, n_chunks, dk] (exp(G_end)) */
    device float *tinv_out [[buffer(10)]],  /* [hv, n_chunks, 4096] */
    device float *qkt_out [[buffer(11)]],   /* [hv, n_chunks, 4096] */
    constant FrKdaStepP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint cidx = tgid.x, h = tgid.y;
    const uint n_chunks = (p.M + 63u) >> 6u;
    if (cidx >= n_chunks || h >= p.hv) return;
    const uint c0 = cidx * 64u;
    const uint clen = min(64u, p.M - c0);
    const uint kh = (p.hv == p.hk) ? h : (h / (p.hv / p.hk));
    const float rate = metal::precise::exp(alog[h]);
    const float q_sc = rsqrt(float(p.dk));
    const ulong blk_base = (ulong(h) * n_chunks + cidx) * 4096u;
    const ulong ge_base  = (ulong(h) * n_chunks + cidx) * p.dk;

    threadgroup float sQ[64 * 16]; /* 4,096 B */
    threadgroup float sK[64 * 17]; /* 4,352 B (stride 17 = 0 bank conflicts on c*17+dl!) */
    threadgroup float sG[64 * 17]; /* 4,352 B (stride 17 = 0 bank conflicts on c*17+dl!) */
    threadgroup float sB[64], sInvQ[64], sInvK[64]; /* 768 B -> Total 13,568 B <= 16 KiB! */

    /* Step 1: Per-row L2 norms + beta */
    for (uint r = sg; r < clen; r += 4u) {
        device const float *qm = q_in + (ulong(c0 + r) * p.hk + kh) * p.dk;
        device const float *km = k_in + (ulong(c0 + r) * p.hk + kh) * p.dk;
        float sq = 0.0f, sk = 0.0f;
        for (uint d = lane; d < p.dk; d += 32u) { float qv = qm[d], kv = km[d]; sq = fma(qv, qv, sq); sk = fma(kv, kv, sk); }
        sq = simd_sum(sq); sk = simd_sum(sk);
        if (lane == 0u) {
            sInvQ[r] = rsqrt(sq + 1e-6f) * q_sc;
            sInvK[r] = rsqrt(sk + 1e-6f);
            sB[r]    = fr_sigmoid(b_in[ulong(c0 + r) * p.hv + h]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Step 2: Tile across d in chunks of 16, accumulating exact vector-decay pairwise dots */
    for (uint d0 = 0u; d0 < p.dk; d0 += 16u) {
        /* 16 threads do inclusive prefix-sum along r=0..clen-1 for their d_loc column! */
        if (tid < 16u) {
            uint d = d0 + tid;
            float dt_v = dtb[ulong(h) * p.dk + d];
            float g_acc = 0.0f;
            for (uint r = 0u; r < clen; ++r) {
                float fv = f_in[(ulong(c0 + r) * p.hv + h) * p.dk + d];
                float gr = (p.safe_gate != 0u)
                    ? (p.lb * fr_sigmoid(rate * (fv + dt_v)))
                    : (-rate * fr_softplus(fv + dt_v));
                g_acc += gr;
                sG[r * 17u + tid] = g_acc;
                sQ[r * 16u + tid] = q_in[(ulong(c0 + r) * p.hk + kh) * p.dk + d] * sInvQ[r];
                sK[r * 17u + tid] = k_in[(ulong(c0 + r) * p.hk + kh) * p.dk + d] * sInvK[r];
            }
            float g_end = (clen > 0u) ? sG[(clen - 1u) * 17u + tid] : 0.0f;
            gend_out[ge_base + d] = metal::precise::exp(g_end);
            for (uint r = 0u; r < clen; ++r) {
                float gr = sG[r * 17u + tid];
                float eg = metal::precise::exp(gr);
                float ee = metal::precise::exp(g_end - gr);
                ulong out_o = (ulong(c0 + r) * p.hv + h) * p.dk + d;
                qhat_out[out_o] = sQ[r * 16u + tid] * eg;
                khat_out[out_o] = sK[r * 17u + tid] * eg;
                kend_out[out_o] = sK[r * 17u + tid] * ee;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_first = (d0 == 0u);
        const bool is_last  = (d0 + 16u >= p.dk);
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            uint r = idx >> 6u, c = idx & 63u;
            if (r >= c && r < clen) {
                float dkk = 0.0f, dqk = 0.0f;
                #pragma clang loop unroll(full)
                for (uint dl = 0u; dl < 16u; ++dl) {
                    float dec = metal::precise::exp(sG[r * 17u + dl] - sG[c * 17u + dl]);
                    float kc = sK[c * 17u + dl] * dec;
                    dkk = fma(sK[r * 17u + dl], kc, dkk);
                    dqk = fma(sQ[r * 16u + dl], kc, dqk);
                }
                float tot_kk = is_first ? dkk : (tinv_out[blk_base + idx] + dkk);
                float tot_qk = is_first ? dqk : (qkt_out[blk_base + idx] + dqk);
                if (is_last) {
                    tinv_out[blk_base + idx] = (r > c) ? (-sB[r] * tot_kk) : 1.0f;
                    qkt_out[blk_base + idx]  = tot_qk;
                } else {
                    tinv_out[blk_base + idx] = tot_kk;
                    qkt_out[blk_base + idx]  = tot_qk;
                }
            } else if (is_last) {
                tinv_out[blk_base + idx] = (r == c) ? 1.0f : 0.0f;
                qkt_out[blk_base + idx]  = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Dispatch 2: 64x64 Exact Lower-Triangular Forward Substitution (16.0 KiB TG, 0 B Alloca!) */
kernel void be_m_kda_wy64_forward_sub(
    device float *tinv [[buffer(0)]], /* [hv, n_chunks, 4096] in-place */
    constant FrKdaStepP &p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint cidx = tgid.x, h = tgid.y;
    const uint n_chunks = (p.M + 63u) >> 6u;
    if (cidx >= n_chunks || h >= p.hv) return;
    const uint clen = min(64u, p.M - cidx * 64u);
    const ulong blk_base = (ulong(h) * n_chunks + cidx) * 4096u;
    threadgroup float sT[64 * 64]; /* 16,384 B (16.0 KiB) */

    for (uint i = tid; i < 4096u; i += 64u) sT[i] = tinv[blk_base + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 1u; r < clen; ++r) {
        float acc = 0.0f;
        if (tid < r) {
            acc = sT[r * 64u + tid];
            for (uint k = tid + 1u; k < r; ++k) acc = fma(sT[r * 64u + k], sT[k * 64u + tid], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < r) sT[r * 64u + tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < 4096u; i += 64u) tinv[blk_base + i] = sT[i];
}

/* Dispatch 3: Register-Resident S[dk=128, dv=128] simdgroup_float8x8 BT=64 KDA Recurrence (16.0 KiB TG, 0 B Alloca!) */
kernel void be_m_kda_wy64_recur(
    device const float *qhat_in [[buffer(0)]],
    device const float *khat_in [[buffer(1)]],
    device const float *kend_in [[buffer(2)]],
    device const float *gend_in [[buffer(3)]],
    device const float *v_in [[buffer(4)]],
    device const float *b_in [[buffer(5)]],
    device const float *tinv_in [[buffer(6)]],
    device const float *qkt_in [[buffer(7)]],
    device float *state [[buffer(8)]],     /* [hv, dk, dv] */
    device float *y_out [[buffer(9)]],     /* [M, hv * dv] */
    constant FrKdaStepP &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint dv_tg = tgid.x * 32u;
    const uint dv_sg = dv_tg + sg * 8u;
    const uint h = tgid.y;
    if (h >= p.hv || dv_tg >= p.dv) return;
    const uint n_chunks = (p.M + 63u) >> 6u;

    threadgroup float sMat[64 * 32]  __attribute__((aligned(16))); /* 8,192 B (rhs / U) */
    threadgroup float sQK[64 * 16]   __attribute__((aligned(16))); /* 4,096 B */
    threadgroup float sTblk[32 * 32] __attribute__((aligned(16))); /* 4,096 B -> Total = 16,384 B (16.0 KiB)! */

    /* Load S[dk=128, dv_sg..dv_sg+7] into 16 simdgroup_float8x8 registers ONCE! */
    device float *Sh = state + ulong(h) * p.dk * p.dv + dv_sg;
    simdgroup_float8x8 st0, st1, st2, st3, st4, st5, st6, st7;
    simdgroup_float8x8 st8, st9, st10, st11, st12, st13, st14, st15;
    simdgroup_load(st0,  Sh + ulong(  0u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st1,  Sh + ulong(  8u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st2,  Sh + ulong( 16u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st3,  Sh + ulong( 24u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st4,  Sh + ulong( 32u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st5,  Sh + ulong( 40u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st6,  Sh + ulong( 48u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st7,  Sh + ulong( 56u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st8,  Sh + ulong( 64u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st9,  Sh + ulong( 72u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st10, Sh + ulong( 80u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st11, Sh + ulong( 88u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st12, Sh + ulong( 96u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st13, Sh + ulong(104u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st14, Sh + ulong(112u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st15, Sh + ulong(120u) * p.dv, p.dv, ulong2(0), false);

    for (uint cidx = 0u; cidx < n_chunks; ++cidx) {
        const uint c0 = cidx * 64u;
        const uint clen = min(64u, p.M - c0);
        const ulong blk_base = (ulong(h) * n_chunks + cidx) * 4096u;
        const ulong ge_base  = (ulong(h) * n_chunks + cidx) * p.dk;

        /* Step A: Compute KS[64, 32] -> sMat, and QS[64, 32] -> y_out (two 32-row halves!) */
        for (uint hm = 0u; hm < 2u; ++hm) {
            uint r_off = hm * 32u;
            simdgroup_float8x8 ks0(0.0f), ks1(0.0f), ks2(0.0f), ks3(0.0f);
            simdgroup_float8x8 qs0(0.0f), qs1(0.0f), qs2(0.0f), qs3(0.0f);
            #define KDA_KS_PAIR(KOFF, STA, STB) do { \
                for (uint i = tid; i < 128u; i += 128u) { \
                    uint lr = i >> 2u, lc4 = (i & 3u) * 4u; \
                    uint gr = r_off + lr; \
                    if (gr < clen) { \
                        ulong o = (ulong(c0 + gr) * p.hv + h) * p.dk + (KOFF) + lc4; \
                        *(threadgroup float4 *)(sQK + lr * 16u + lc4)       = *(device const float4 *)(khat_in + o); \
                        *(threadgroup float4 *)(sQK + 512u + lr * 16u + lc4) = *(device const float4 *)(qhat_in + o); \
                    } else { \
                        *(threadgroup float4 *)(sQK + lr * 16u + lc4)       = float4(0.0f); \
                        *(threadgroup float4 *)(sQK + 512u + lr * 16u + lc4) = float4(0.0f); \
                    } \
                } \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                simdgroup_float8x8 a0, a1; \
                simdgroup_load(a0, sQK +   0u, 16u); simdgroup_load(a1, sQK +   8u, 16u); \
                simdgroup_multiply_accumulate(ks0, a0, (STA), ks0); simdgroup_multiply_accumulate(ks0, a1, (STB), ks0); \
                simdgroup_load(a0, sQK + 128u, 16u); simdgroup_load(a1, sQK + 136u, 16u); \
                simdgroup_multiply_accumulate(ks1, a0, (STA), ks1); simdgroup_multiply_accumulate(ks1, a1, (STB), ks1); \
                simdgroup_load(a0, sQK + 256u, 16u); simdgroup_load(a1, sQK + 264u, 16u); \
                simdgroup_multiply_accumulate(ks2, a0, (STA), ks2); simdgroup_multiply_accumulate(ks2, a1, (STB), ks2); \
                simdgroup_load(a0, sQK + 384u, 16u); simdgroup_load(a1, sQK + 392u, 16u); \
                simdgroup_multiply_accumulate(ks3, a0, (STA), ks3); simdgroup_multiply_accumulate(ks3, a1, (STB), ks3); \
                simdgroup_load(a0, sQK + 512u, 16u); simdgroup_load(a1, sQK + 520u, 16u); \
                simdgroup_multiply_accumulate(qs0, a0, (STA), qs0); simdgroup_multiply_accumulate(qs0, a1, (STB), qs0); \
                simdgroup_load(a0, sQK + 640u, 16u); simdgroup_load(a1, sQK + 648u, 16u); \
                simdgroup_multiply_accumulate(qs1, a0, (STA), qs1); simdgroup_multiply_accumulate(qs1, a1, (STB), qs1); \
                simdgroup_load(a0, sQK + 768u, 16u); simdgroup_load(a1, sQK + 776u, 16u); \
                simdgroup_multiply_accumulate(qs2, a0, (STA), qs2); simdgroup_multiply_accumulate(qs2, a1, (STB), qs2); \
                simdgroup_load(a0, sQK + 896u, 16u); simdgroup_load(a1, sQK + 904u, 16u); \
                simdgroup_multiply_accumulate(qs3, a0, (STA), qs3); simdgroup_multiply_accumulate(qs3, a1, (STB), qs3); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)
            KDA_KS_PAIR(  0u, st0,  st1);  KDA_KS_PAIR( 16u, st2,  st3);
            KDA_KS_PAIR( 32u, st4,  st5);  KDA_KS_PAIR( 48u, st6,  st7);
            KDA_KS_PAIR( 64u, st8,  st9);  KDA_KS_PAIR( 80u, st10, st11);
            KDA_KS_PAIR( 96u, st12, st13); KDA_KS_PAIR(112u, st14, st15);
            #undef KDA_KS_PAIR
            simdgroup_store(ks0, sMat + (r_off +  0u) * 32u + sg * 8u, 32u);
            simdgroup_store(ks1, sMat + (r_off +  8u) * 32u + sg * 8u, 32u);
            simdgroup_store(ks2, sMat + (r_off + 16u) * 32u + sg * 8u, 32u);
            simdgroup_store(ks3, sMat + (r_off + 24u) * 32u + sg * 8u, 32u);
            simdgroup_store(qs0, sTblk +   0u + sg * 8u, 32u);
            simdgroup_store(qs1, sTblk + 256u + sg * 8u, 32u);
            simdgroup_store(qs2, sTblk + 512u + sg * 8u, 32u);
            simdgroup_store(qs3, sTblk + 768u + sg * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 1024u; i += 128u) {
                uint lr = i >> 5u, c = i & 31u, gr = r_off + lr;
                if (gr < clen) y_out[(ulong(c0 + gr) * p.hv + h) * p.dv + dv_tg + c] = sTblk[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Step B: rhs = beta * (V - KS) in-place in sMat */
        for (uint i = tid; i < 2048u; i += 128u) {
            uint r = i >> 5u, c = i & 31u;
            if (r < clen) {
                float vr = v_in[(ulong(c0 + r) * p.hv + h) * p.dv + dv_tg + c];
                float br = fr_sigmoid(b_in[ulong(c0 + r) * p.hv + h]);
                sMat[i] = br * (vr - sMat[i]);
            } else {
                sMat[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Step C: U = T_inv[64, 64] * rhs (compute U1 FIRST so R0 stays intact in sMat[0..31]!) */
        {
            simdgroup_float8x8 u10(0.0f), u11(0.0f), u12(0.0f), u13(0.0f);
            for (uint kb = 0u; kb < 2u; ++kb) {
                for (uint i = tid; i < 1024u; i += 128u) {
                    uint lr = i >> 5u, lc = i & 31u;
                    sTblk[i] = tinv_in[blk_base + (32u + lr) * 64u + kb * 32u + lc];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_float8x8 bR, aT;
                    simdgroup_load(bR, sMat + (kb * 32u + ks) * 32u + sg * 8u, 32u);
                    simdgroup_load(aT, sTblk +   0u + ks, 32u); simdgroup_multiply_accumulate(u10, aT, bR, u10);
                    simdgroup_load(aT, sTblk + 256u + ks, 32u); simdgroup_multiply_accumulate(u11, aT, bR, u11);
                    simdgroup_load(aT, sTblk + 512u + ks, 32u); simdgroup_multiply_accumulate(u12, aT, bR, u12);
                    simdgroup_load(aT, sTblk + 768u + ks, 32u); simdgroup_multiply_accumulate(u13, aT, bR, u13);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_float8x8 u00(0.0f), u01(0.0f), u02(0.0f), u03(0.0f);
            for (uint i = tid; i < 1024u; i += 128u) {
                uint lr = i >> 5u, lc = i & 31u;
                sTblk[i] = tinv_in[blk_base + lr * 64u + lc];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 bR, aT;
                simdgroup_load(bR, sMat + ks * 32u + sg * 8u, 32u);
                simdgroup_load(aT, sTblk +   0u + ks, 32u); simdgroup_multiply_accumulate(u00, aT, bR, u00);
                simdgroup_load(aT, sTblk + 256u + ks, 32u); simdgroup_multiply_accumulate(u01, aT, bR, u01);
                simdgroup_load(aT, sTblk + 512u + ks, 32u); simdgroup_multiply_accumulate(u02, aT, bR, u02);
                simdgroup_load(aT, sTblk + 768u + ks, 32u); simdgroup_multiply_accumulate(u03, aT, bR, u03);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(u00, sMat +  0u * 32u + sg * 8u, 32u);
            simdgroup_store(u01, sMat +  8u * 32u + sg * 8u, 32u);
            simdgroup_store(u02, sMat + 16u * 32u + sg * 8u, 32u);
            simdgroup_store(u03, sMat + 24u * 32u + sg * 8u, 32u);
            simdgroup_store(u10, sMat + 32u * 32u + sg * 8u, 32u);
            simdgroup_store(u11, sMat + 40u * 32u + sg * 8u, 32u);
            simdgroup_store(u12, sMat + 48u * 32u + sg * 8u, 32u);
            simdgroup_store(u13, sMat + 56u * 32u + sg * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Step D: y_out += QKT[64, 64] * U[64, 32] */
        for (uint hm = 0u; hm < 2u; ++hm) {
            uint r_off = hm * 32u;
            simdgroup_float8x8 y0(0.0f), y1(0.0f), y2(0.0f), y3(0.0f);
            for (uint kb = 0u; kb <= hm; ++kb) {
                for (uint i = tid; i < 1024u; i += 128u) {
                    uint lr = i >> 5u, lc = i & 31u;
                    sTblk[i] = qkt_in[blk_base + (r_off + lr) * 64u + kb * 32u + lc];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_float8x8 bU, aQ;
                    simdgroup_load(bU, sMat + (kb * 32u + ks) * 32u + sg * 8u, 32u);
                    simdgroup_load(aQ, sTblk +   0u + ks, 32u); simdgroup_multiply_accumulate(y0, aQ, bU, y0);
                    simdgroup_load(aQ, sTblk + 256u + ks, 32u); simdgroup_multiply_accumulate(y1, aQ, bU, y1);
                    simdgroup_load(aQ, sTblk + 512u + ks, 32u); simdgroup_multiply_accumulate(y2, aQ, bU, y2);
                    simdgroup_load(aQ, sTblk + 768u + ks, 32u); simdgroup_multiply_accumulate(y3, aQ, bU, y3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(y0, sTblk +   0u + sg * 8u, 32u);
            simdgroup_store(y1, sTblk + 256u + sg * 8u, 32u);
            simdgroup_store(y2, sTblk + 512u + sg * 8u, 32u);
            simdgroup_store(y3, sTblk + 768u + sg * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 1024u; i += 128u) {
                uint lr = i >> 5u, c = i & 31u, gr = r_off + lr;
                if (gr < clen) y_out[(ulong(c0 + gr) * p.hv + h) * p.dv + dv_tg + c] += sTblk[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Step E: Decay S[dk, dv] row-wise by exp(G_end[d]) and update S += K_end^T[128, 64] * U[64, 32]! */
        for (uint i = tid; i < 256u; i += 128u) sTblk[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #define KDA_DEC_UPD(KOFF, STA, STB) do { \
            if (tid < 16u) { \
                uint blk = tid >> 3u, r = tid & 7u; \
                sTblk[blk * 72u + r * 8u + r] = gend_in[ge_base + (KOFF) + tid]; \
            } \
            for (uint i = tid; i < 256u; i += 128u) { \
                uint lr = i >> 2u, lc4 = (i & 3u) * 4u; \
                *(threadgroup float4 *)(sQK + lr * 16u + lc4) = (lr < clen) \
                    ? *(device const float4 *)(kend_in + (ulong(c0 + lr) * p.hv + h) * p.dk + (KOFF) + lc4) \
                    : float4(0.0f); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_float8x8 mD0, mD1, mT; \
            simdgroup_load(mD0, sTblk +  0u, 8u); simdgroup_multiply(mT, mD0, (STA)); (STA) = mT; \
            simdgroup_load(mD1, sTblk + 72u, 8u); simdgroup_multiply(mT, mD1, (STB)); (STB) = mT; \
            for (uint ts = 0u; ts < 64u; ts += 8u) { \
                simdgroup_float8x8 aK0, aK1, bU; \
                simdgroup_load(aK0, sQK + ts * 16u + 0u, 16u, ulong2(0), true); \
                simdgroup_load(aK1, sQK + ts * 16u + 8u, 16u, ulong2(0), true); \
                simdgroup_load(bU,  sMat + ts * 32u + sg * 8u, 32u); \
                simdgroup_multiply_accumulate((STA), aK0, bU, (STA)); \
                simdgroup_multiply_accumulate((STB), aK1, bU, (STB)); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)
        KDA_DEC_UPD(  0u, st0,  st1);  KDA_DEC_UPD( 16u, st2,  st3);
        KDA_DEC_UPD( 32u, st4,  st5);  KDA_DEC_UPD( 48u, st6,  st7);
        KDA_DEC_UPD( 64u, st8,  st9);  KDA_DEC_UPD( 80u, st10, st11);
        KDA_DEC_UPD( 96u, st12, st13); KDA_DEC_UPD(112u, st14, st15);
        #undef KDA_DEC_UPD
    }

    simdgroup_store(st0,  Sh + ulong(  0u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st1,  Sh + ulong(  8u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st2,  Sh + ulong( 16u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st3,  Sh + ulong( 24u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st4,  Sh + ulong( 32u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st5,  Sh + ulong( 40u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st6,  Sh + ulong( 48u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st7,  Sh + ulong( 56u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st8,  Sh + ulong( 64u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st9,  Sh + ulong( 72u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st10, Sh + ulong( 80u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st11, Sh + ulong( 88u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st12, Sh + ulong( 96u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st13, Sh + ulong(104u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st14, Sh + ulong(112u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st15, Sh + ulong(120u) * p.dv, p.dv, ulong2(0), false);
}

/* Per-head RMSNorm + SiLU/Sigmoid Gate for KDA o_norm */
kernel void be_m_kda_onorm_gate(
    device float *y [[buffer(0)]],       /* [M, hv * dv] in-place */
    device const float *g [[buffer(1)]], /* [M, hv * dv] or [M, hv] */
    device const float *nw [[buffer(2)]],/* [dv] */
    constant FrKdaStepP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.hv || m >= p.M) return;
    device float *yr = y + (ulong(m) * p.hv + h) * p.dv;
    float ss = 0.0f;
    for (uint d = lane; d < p.dv; d += 32u) ss = fma(yr[d], yr[d], ss);
    float inv = rsqrt(simd_sum(ss) / float(p.dv) + p.eps);
    float hg = (p.g_headwise != 0u) ? fr_sigmoid(g[ulong(m) * p.hv + h]) : 1.0f;
    for (uint d = lane; d < p.dv; d += 32u) {
        float gv = (p.g_headwise != 0u) ? hg : fr_sigmoid(g[(ulong(m) * p.hv + h) * p.dv + d]);
        yr[d] = yr[d] * inv * nw[d] * gv;
    }
}

/* ============================================================================
 * 4. Frontier MoE Router Top-K (Group-Limited Ling-3.3/DS-V3 + SqrtSoftplus DS4.1!)
 *   - mode=0: standard softmax/sigmoid
 *   - mode=1: Group-Limited Top-K (n_group=8, topk_group=4, top-2 group score sum)
 *   - mode=2: DS4.1 SqrtSoftplus (score = sqrt(max(softplus(z), 0)), noaux_tc + bias)
 * ============================================================================ */
struct FrRouterP {
    uint M; uint E; uint tk; uint mode; uint n_grp; uint tk_grp;
    uint norm_tk; uint has_eb; float rsc;
};
kernel void be_m_moe_topk_frontier(
    device const float *logits [[buffer(0)]], /* [M, E] */
    device const float *ebias [[buffer(1)]],  /* [E] */
    device int32_t *out_ids [[buffer(2)]],    /* [M, tk] */
    device float *out_w [[buffer(3)]],        /* [M, tk] */
    constant FrRouterP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float sScore[512];
    threadgroup float sSel[512];
    threadgroup float sGrp[16];
    threadgroup uint  sGrpOk[16];
    device const float *row = logits + ulong(m) * p.E;

    for (uint e = tid; e < p.E; e += 128u) {
        float z = row[e];
        float sc;
        if (p.mode == 2u) sc = sqrt(max(fr_softplus(z), 0.0f));
        else sc = fr_sigmoid(z);
        sScore[e] = sc;
        sSel[e] = (p.has_eb != 0u) ? (sc + ebias[e]) : sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.mode == 1u && p.n_grp > 1u && p.n_grp <= 16u && p.tk_grp < p.n_grp) {
        /* Group-Limited Top-K: 32-lane unit-stride SIMD top-2 reduction per group (0 bank conflicts!) */
        uint gsz = p.E / p.n_grp;
        for (uint g = sg; g < p.n_grp; g += 4u) {
            uint g_base = g * gsz;
            float m1 = -INFINITY, m2 = -INFINITY;
            for (uint j = lane; j < gsz; j += 32u) {
                float v = sSel[g_base + j];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            #pragma clang loop unroll(full)
            for (ushort st = 16; st >= 1; st >>= 1) {
                float o1 = simd_shuffle_xor(m1, st);
                float o2 = simd_shuffle_xor(m2, st);
                float n1 = max(m1, o1);
                float n2 = max(min(m1, o1), max(m2, o2));
                m1 = n1; m2 = n2;
            }
            if (lane == 0u) {
                sGrp[g] = m1 + m2;
                sGrpOk[g] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            for (uint k = 0u; k < p.tk_grp; ++k) {
                float best = -INFINITY; int bi = 0;
                for (uint g = 0u; g < p.n_grp; ++g) {
                    if (sGrpOk[g] == 0u && sGrp[g] > best) { best = sGrp[g]; bi = int(g); }
                }
                sGrpOk[bi] = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < p.E; e += 128u) {
            if (sGrpOk[e / gsz] == 0u) sSel[e] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < p.tk; ++k) {
            float best = -INFINITY; int bi = 0;
            for (uint e = 0u; e < p.E; ++e) {
                if (sSel[e] > best) { best = sSel[e]; bi = int(e); }
            }
            sSel[bi] = -INFINITY;
            out_ids[ulong(m) * p.tk + k] = bi;
            float wv = sScore[bi];
            out_w[ulong(m) * p.tk + k] = wv;
            wsum += wv;
        }
        if (p.norm_tk != 0u && wsum > 1e-20f) {
            float inv = 1.0f / wsum;
            for (uint k = 0u; k < p.tk; ++k) out_w[ulong(m) * p.tk + k] *= inv;
        }
    }
    (void)lane; (void)sg;
}

/* ============================================================================
 * 5. JANGT Down MoE (with optional per-expert jt_cs col-scale — Ling-3.3 / DS4.1!)
 * ============================================================================ */
struct FrMoeJtDnP {
    uint M; uint tk; uint N; uint K; uint W; uint O; uint b2; uint mul; uint ho; uint hcs;
    float mu0; float mu1; float isd0; float isd1; float rsc; uint hsh; uint hsg;
};
kernel void be_m_moe_dn_jt_rot(
    device const float *act [[buffer(0)]],   /* [M * tk, K] */
    device const float *d_su [[buffer(1)]],  /* [K] or [E, K] */
    device const float *d_cs [[buffer(2)]],  /* [E, K] optional */
    device const int *d_ocol [[buffer(3)]],  /* [E, O] optional */
    device const int *top_ids [[buffer(4)]], /* [M * tk] */
    device float *rot_out [[buffer(5)]],     /* [M * tk, K] */
    constant FrMoeJtDnP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, gslot = tgid.y;
    if (blk * 128u >= p.K || gslot >= p.M * p.tk) return;
    uint ex = uint(max(top_ids[gslot], 0));
    device const float *xr = act + ulong(gslot) * p.K;
    device const float *su = d_su + (p.hcs != 0u ? 0UL : 0UL);
    device const float *cs = (p.hcs != 0u) ? (d_cs + ulong(ex) * p.K) : nullptr;
    device const int *oc = (p.ho != 0u) ? (d_ocol + ulong(ex) * p.O) : nullptr;
    uint base = blk * 128u + lane * 4u;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #define FR_LD_JT(IDX, DST) do { \
        uint k = base + (IDX); \
        bool is_o = false; \
        if (p.ho != 0u) { for (uint o = 0u; o < p.O; ++o) if (oc[o] == int(k)) { is_o = true; break; } } \
        (DST) = is_o ? 0.0f : (xr[k] * su[k] * ((p.hcs != 0u) ? cs[k] : 1.0f)); \
    } while (0)
    FR_LD_JT(0u, v0); FR_LD_JT(1u, v1); FR_LD_JT(2u, v2); FR_LD_JT(3u, v3);
    #undef FR_LD_JT
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3; }
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        float p0 = simd_shuffle_xor(v0, st), p1 = simd_shuffle_xor(v1, st);
        float p2 = simd_shuffle_xor(v2, st), p3 = simd_shuffle_xor(v3, st);
        bool hi = (lane & uint(st)) != 0u;
        v0 = hi ? (p0 - v0) : (v0 + p0); v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2); v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    device float *dst = rot_out + ulong(gslot) * p.K + base;
    dst[0] = v0 * 0.08838834764831845f; dst[1] = v1 * 0.08838834764831845f;
    dst[2] = v2 * 0.08838834764831845f; dst[3] = v3 * 0.08838834764831845f;
}

kernel void be_m_moe_dn_jt(
    device const uint *dq [[buffer(0)]],
    device const float *ds [[buffer(1)]],
    device const int *d_ocol [[buffer(2)]],
    device const uint16_t *d_wout [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device const float *act [[buffer(6)]],
    device const float *act_rot [[buffer(7)]],
    device float *out [[buffer(8)]],
    device const float *sh_out [[buffer(9)]],
    device const float *sh_gate [[buffer(10)]],
    constant FrMoeJtDnP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m_tok = tgid.y;
    if (row >= p.N || m_tok >= p.M) return;
    uint pairs = p.K >> 1u;
    float tot = 0.0f;
    for (uint s = 0u; s < p.tk; ++s) {
        uint gslot = m_tok * p.tk + s;
        uint ex = uint(max(top_ids[gslot], 0));
        float ew = top_w[gslot];
        ulong er = ulong(ex) * p.N + row;
        device const uint *wr = dq + er * p.W;
        float rsc_e = ds[er];
        device const float *xr = act_rot + ulong(gslot) * p.K;
        float acc = 0.0f;
        for (uint t = lane; t < pairs; t += 32u) {
            uint off = t * p.b2 - ((p.b2 & 1u) * (t & 1u));
            uint wi = off >> 5u, sh = off & 31u;
            uint st = wr[wi] >> sh;
            if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
            uint pr = (((st & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            float w0 = (fr_fp16(uint16_t(pr & 0xFFFFu)) - p.mu0) * p.isd0;
            float w1 = (fr_fp16(uint16_t(pr >> 16u))   - p.mu1) * p.isd1;
            device const float *xp = xr + 2u * t;
            float2 xv = ((uintptr_t(xp) & 7UL) == 0UL) ? *(device const float2 *)xp : float2(xp[0], xp[1]);
            acc = fma(w0, xv.x, fma(w1, xv.y, acc));
        }
        float val = simd_sum(acc) * rsc_e;
        if (lane == 0u && p.ho != 0u && p.O > 0u) {
            device const int *oc = d_ocol + ulong(ex) * p.O;
            device const uint16_t *wo = d_wout + er * p.O;
            device const float *ao = act + ulong(gslot) * p.K;
            for (uint o = 0u; o < p.O; ++o) {
                int c = oc[o];
                if (c >= 0 && uint(c) < p.K) val = fma(ao[c], fr_fp16(wo[o]), val);
            }
        }
        tot = fma(val, ew, tot);
    }
    if (lane == 0u) {
        float fv = tot * p.rsc;
        if (p.hsh != 0u) {
            float sh = sh_out[ulong(m_tok) * p.N + row];
            fv += (p.hsg != 0u) ? (fr_sigmoid(sh_gate[m_tok]) * sh) : sh;
        }
        out[ulong(m_tok) * p.N + row] = fv;
    }
}

/* ============================================================================
 * 6. 4-Stream Sinkhorn-Knopp mHC (DS4.1) & 4-Stream Super-iHC (Hy4.1)
 * ============================================================================ */
struct FrSinkhornP { uint M; uint H; uint hc; uint iters; float mag; float eps; };
kernel void be_m_ihc_collapse_4s(
    device const float *hc_buf [[buffer(0)]], /* [M, 4, H] */
    device const float *hc_pre [[buffer(1)]], /* [4] */
    device float *out [[buffer(2)]],          /* [M, H] */
    constant FrSinkhornP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, m = gid.y;
    if (h >= p.H || m >= p.M) return;
    device const float *base = hc_buf + ulong(m) * (p.hc * p.H) + h;
    float s = 0.0f;
    for (uint c = 0u; c < p.hc; ++c) s = fma(hc_pre[c], base[ulong(c) * p.H], s);
    out[ulong(m) * p.H + h] = s;
}

kernel void be_m_ihc_inject_mix_4s(
    device float *hc_buf [[buffer(0)]],       /* [M, 4, H] in-place */
    device const float *y_sub [[buffer(1)]],  /* [M, H] sublayer output */
    device const float *h_res [[buffer(2)]],  /* [4, 4] doubly-stochastic / mixed residual matrix */
    device const float *h_post [[buffer(3)]], /* [4] injection weights */
    constant FrSinkhornP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, m = gid.y;
    if (h >= p.H || m >= p.M) return;
    device float *base = hc_buf + ulong(m) * (p.hc * p.H) + h;
    float x0 = base[0], x1 = (p.hc > 1u) ? base[p.H] : 0.0f;
    float x2 = (p.hc > 2u) ? base[2u * p.H] : 0.0f, x3 = (p.hc > 3u) ? base[3u * p.H] : 0.0f;
    float y = y_sub[ulong(m) * p.H + h];
    for (uint r = 0u; r < p.hc; ++r) {
        device const float *hr = h_res + r * p.hc;
        float acc = hr[0] * x0;
        if (p.hc > 1u) acc = fma(hr[1], x1, acc);
        if (p.hc > 2u) acc = fma(hr[2], x2, acc);
        if (p.hc > 3u) acc = fma(hr[3], x3, acc);
        base[ulong(r) * p.H] = fma(h_post[r], y, acc);
    }
}

/* Hy4.1 Dynamic 4-Stream Super-iHC Collapse + RMSNorm + Post-Gate Compute (0 B alloca!)
 *   - gates = 8 for attn/mlp sublayers (4 pre + 4 post with mag=2.0), gates = 4 for final hc_head! */
struct FrHy41IhcP { uint M; uint D; uint gates; float rms_eps; float hc_eps; float mag; uint has_nw; };
kernel void be_m_hy41_ihc_collapse_norm(
    device const float *H_in [[buffer(0)]],    /* [M, 4, D] */
    device const float *hc_fn [[buffer(1)]],   /* [gates, 4*D] */
    device const float *hc_base [[buffer(2)]], /* [gates] */
    device const float *hc_sc [[buffer(3)]],   /* [gates == 8 ? 2 : 1] */
    device const float *norm_w [[buffer(4)]],  /* [D] optional */
    device float *x_out [[buffer(5)]],         /* [M, D] */
    device float *post_out [[buffer(6)]],      /* [M, 4] (when gates == 8) */
    constant FrHy41IhcP &p [[buffer(7)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sRed[9][8];
    threadgroup float sGate[8];
    uint width = 4u * p.D;
    device const float *hr = H_in + ulong(m) * width;
    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    for (uint k = tid; k < width; k += 256u) {
        float xv = hr[k];
        sq = fma(xv, xv, sq);
        d0 = fma(xv, hc_fn[0UL * width + k], d0);
        d1 = fma(xv, hc_fn[1UL * width + k], d1);
        d2 = fma(xv, hc_fn[2UL * width + k], d2);
        d3 = fma(xv, hc_fn[3UL * width + k], d3);
        if (p.gates > 4u) {
            d4 = fma(xv, hc_fn[4UL * width + k], d4);
            d5 = fma(xv, hc_fn[5UL * width + k], d5);
            d6 = fma(xv, hc_fn[6UL * width + k], d6);
            d7 = fma(xv, hc_fn[7UL * width + k], d7);
        }
    }
    #define FR_IHC_RED(ROW, VAL) do { float t = simd_sum(VAL); if (lane == 0u) sRed[(ROW)][sg] = t; } while (0)
    FR_IHC_RED(0, sq); FR_IHC_RED(1, d0); FR_IHC_RED(2, d1); FR_IHC_RED(3, d2); FR_IHC_RED(4, d3);
    if (p.gates > 4u) { FR_IHC_RED(5, d4); FR_IHC_RED(6, d5); FR_IHC_RED(7, d6); FR_IHC_RED(8, d7); }
    #undef FR_IHC_RED
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tsq = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tsq += sRed[0][s];
        float inv = rsqrt(tsq / float(width) + p.rms_eps);
        for (uint g = 0u; g < p.gates; ++g) {
            float dt = 0.0f;
            for (uint s = 0u; s < 8u; ++s) dt += sRed[1u + g][s];
            float v = fr_sigmoid((dt * inv) * hc_sc[g >> 2u] + hc_base[g]);
            float gv = ((g >= 4u) ? p.mag : 1.0f) * v + p.hc_eps;
            sGate[g] = gv;
            if (p.gates > 4u && g >= 4u) post_out[ulong(m) * 4u + (g - 4u)] = gv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g0 = sGate[0], g1 = sGate[1], g2 = sGate[2], g3 = sGate[3];
    float usq = 0.0f;
    device float *xr = x_out + ulong(m) * p.D;
    for (uint d = tid; d < p.D; d += 256u) {
        float u = fma(g0, hr[d], fma(g1, hr[p.D + d], fma(g2, hr[2u * p.D + d], g3 * hr[3u * p.D + d])));
        xr[d] = u;
        usq = fma(u, u, usq);
    }
    if (p.has_nw != 0u) {
        float us = simd_sum(usq);
        if (lane == 0u) sRed[0][sg] = us;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_u = sRed[0][0]+sRed[0][1]+sRed[0][2]+sRed[0][3]+sRed[0][4]+sRed[0][5]+sRed[0][6]+sRed[0][7];
        float uinv = rsqrt(tot_u / float(p.D) + p.rms_eps);
        for (uint d = tid; d < p.D; d += 256u) xr[d] = xr[d] * uinv * norm_w[d];
    }
}

kernel void be_m_hy41_ihc_inject(
    device float *H_buf [[buffer(0)]],        /* [M, 4, D] in-place */
    device const float *branch [[buffer(1)]], /* [M, D] */
    device const float *post_g [[buffer(2)]], /* [M, 4] */
    constant FrHy41IhcP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.D || m >= p.M) return;
    float b = branch[ulong(m) * p.D + d];
    device float *hr = H_buf + ulong(m) * (4u * p.D) + d;
    device const float *pg = post_g + ulong(m) * 4u;
    hr[0]          = fma(pg[0], b, hr[0]);
    hr[p.D]        = fma(pg[1], b, hr[p.D]);
    hr[2u * p.D]   = fma(pg[2], b, hr[2u * p.D]);
    hr[3u * p.D]   = fma(pg[3], b, hr[3u * p.D]);
}

/* ============================================================================
 * 7. Vectorized 128-bit Roofline JANGH2 GEMV & Fused Gate+Up+Act (3.5x faster M=1!)
 *    - 16B uint4 loads (64 2-bit weights/iter/lane!), 0 B alloca, works on M1-M5!
 * ============================================================================ */
struct FrJh2P { uint M; uint N; uint K; uint wpr; uint ak; };
inline float fr_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float c = 0.7978845608f * (g + 0.044715f * g * g * g);
        return (0.5f * g * (1.0f + tanh(c))) * u;
    }
    if (ak == 2u) {
        float gc = min(g, 10.0f);
        return (gc * fr_sigmoid(gc)) * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 3u) {
        return min(g * fr_sigmoid(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 4u) {
        float gc = min(g, 20.0f);
        return (gc * fr_sigmoid(gc)) * clamp(u, -20.0f, 20.0f);
    }
    return (g * fr_sigmoid(g)) * u;
}

kernel void be_m_gemv_jangh2_fast(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const float *x [[buffer(2)]], /* post-FWHT32 */
    device float *y [[buffer(3)]],
    constant FrJh2P &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint n16 = p.K >> 4u;
    device const uint *wr = w + ulong(row) * p.wpr;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float acc = 0.0f;
    #define FR_JH2(Q) (((Q)==0u) ? -1.51044375f : (((Q)==1u) ? -0.45283125f : (((Q)==2u) ? 0.45283125f : 1.51044375f)))
    for (uint i = lane; i < n16; i += 32u) {
        uint u = wr[i];
        acc += dot(float4(FR_JH2(u&3u), FR_JH2((u>>2u)&3u), FR_JH2((u>>4u)&3u), FR_JH2((u>>6u)&3u)), x4[i*4u])
             + dot(float4(FR_JH2((u>>8u)&3u), FR_JH2((u>>10u)&3u), FR_JH2((u>>12u)&3u), FR_JH2((u>>14u)&3u)), x4[i*4u+1u])
             + dot(float4(FR_JH2((u>>16u)&3u), FR_JH2((u>>18u)&3u), FR_JH2((u>>20u)&3u), FR_JH2((u>>22u)&3u)), x4[i*4u+2u])
             + dot(float4(FR_JH2((u>>24u)&3u), FR_JH2((u>>26u)&3u), FR_JH2((u>>28u)&3u), FR_JH2((u>>30u)&3u)), x4[i*4u+3u]);
    }
    #undef FR_JH2
    float s = simd_sum(acc) * fr_fp16(scales[row]);
    if (lane == 0u) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_fgu_jangh2_fast(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_b [[buffer(1)]],
    device const uint *wu [[buffer(2)]], device const uint16_t *su_b [[buffer(3)]],
    device const float *x [[buffer(4)]], /* post-FWHT32 */
    device float *act [[buffer(5)]],
    constant FrJh2P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint n16 = p.K >> 4u;
    device const uint *rg = wg + ulong(row) * p.wpr;
    device const uint *ru = wu + ulong(row) * p.wpr;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float ag = 0.0f, au = 0.0f;
    #define FR_JH2(Q) (((Q)==0u) ? -1.51044375f : (((Q)==1u) ? -0.45283125f : (((Q)==2u) ? 0.45283125f : 1.51044375f)))
    for (uint i = lane; i < n16; i += 32u) {
        float4 xv0 = x4[i*4u], xv1 = x4[i*4u+1u], xv2 = x4[i*4u+2u], xv3 = x4[i*4u+3u];
        uint ug = rg[i], uu = ru[i];
        ag += dot(float4(FR_JH2(ug&3u), FR_JH2((ug>>2u)&3u), FR_JH2((ug>>4u)&3u), FR_JH2((ug>>6u)&3u)), xv0)
            + dot(float4(FR_JH2((ug>>8u)&3u), FR_JH2((ug>>10u)&3u), FR_JH2((ug>>12u)&3u), FR_JH2((ug>>14u)&3u)), xv1)
            + dot(float4(FR_JH2((ug>>16u)&3u), FR_JH2((ug>>18u)&3u), FR_JH2((ug>>20u)&3u), FR_JH2((ug>>22u)&3u)), xv2)
            + dot(float4(FR_JH2((ug>>24u)&3u), FR_JH2((ug>>26u)&3u), FR_JH2((ug>>28u)&3u), FR_JH2((ug>>30u)&3u)), xv3);
        au += dot(float4(FR_JH2(uu&3u), FR_JH2((uu>>2u)&3u), FR_JH2((uu>>4u)&3u), FR_JH2((uu>>6u)&3u)), xv0)
            + dot(float4(FR_JH2((uu>>8u)&3u), FR_JH2((uu>>10u)&3u), FR_JH2((uu>>12u)&3u), FR_JH2((uu>>14u)&3u)), xv1)
            + dot(float4(FR_JH2((uu>>16u)&3u), FR_JH2((uu>>18u)&3u), FR_JH2((uu>>20u)&3u), FR_JH2((uu>>22u)&3u)), xv2)
            + dot(float4(FR_JH2((uu>>24u)&3u), FR_JH2((uu>>26u)&3u), FR_JH2((uu>>28u)&3u), FR_JH2((uu>>30u)&3u)), xv3);
    }
    #undef FR_JH2
    ag = simd_sum(ag) * fr_fp16(sg_b[row]);
    au = simd_sum(au) * fr_fp16(su_b[row]);
    if (lane == 0u) act[ulong(m) * p.N + row] = fr_act_mul(ag, au, p.ak);
}

/* ============================================================================
 * 8. Wave 10D: Universal M1-M5 Tiled Absorbed FlashMLA Prefill (<= 8 KiB TG SRAM, 0 B Alloca!)
 *   - be_m3_mla_absorb_q_h8x8:       BM=32 x BN=64 x BK=32 (32x W_UK reuse + fused Q_pe copy!)
 *   - be_m3_mla_flash_prefill_h8x8:  BQ=8 x BK=32, 8 SGs (256t), 7,296 B <= 8 KiB, 0 B alloca!
 *   - be_m3_mla_project_v_h8x8:      BM=32 x BN=64 x BK=32 (32x W_UV reuse + fused attn gate!)
 * ============================================================================ */
kernel void be_m3_mla_absorb_q_h8x8(
    device const float *q [[buffer(0)]],       /* [M, qh, nope + pe] */
    device const uint16_t *w_uk [[buffer(1)]], /* [qh, kl, nope] BF16 */
    device float *q_abs [[buffer(2)]],         /* [M, qh, kl + pe] */
    constant FrMlaAbsP &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 32] __attribute__((aligned(16))); /* 2,048 B (stride 32 = 0 BC!) */
    threadgroup half sW[64 * 32] __attribute__((aligned(16))); /* 4,096 B -> Total 6,144 B <= 8 KiB! */
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u, h = tgid.z;
    uint hd = p.nope + p.pe, astr = p.kl + p.pe;
    if (n0 >= astr || m0 >= p.M || h >= p.qh) return;

    /* Pure Q_pe tail tile (n0 >= kl): direct coalesced copy, zero MMA work! */
    if (n0 >= p.kl) {
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint r = idx >> 6u, c = idx & 63u;
            uint gm = m0 + r, gc = n0 + c;
            if (gm < p.M && gc < astr) {
                q_abs[(ulong(gm) * p.qh + h) * astr + gc] = q[(ulong(gm) * p.qh + h) * hd + p.nope + (gc - p.kl)];
            }
        }
        return;
    }

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = tid >> 3u, xc4 = (tid & 7u) << 2u, xr1 = xr0 + 16u;
    device const uint16_t *w_head = w_uk + ulong(h) * p.kl * p.nope;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.nope; k0 += 32u) {
        float4 v0 = (m0 + xr0 < p.M) ? *(device const float4 *)(q + (ulong(m0 + xr0) * p.qh + h) * hd + k0 + xc4) : float4(0.0f);
        float4 v1 = (m0 + xr1 < p.M) ? *(device const float4 *)(q + (ulong(m0 + xr1) * p.qh + h) * hd + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 32u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 32u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        #pragma clang loop unroll(full)
        for (uint wp = 0u; wp < 4u; ++wp) {
            uint wr = wp * 16u + xr0;
            uint gr = n0 + wr;
            half4 wv(0.0h);
            if (gr < p.kl) {
                uint2 u = *(device const uint2 *)(w_head + ulong(gr) * p.nope + k0 + xc4);
                wv = half4(clamp(float4(fr_bf16(uint16_t(u.x)), fr_bf16(uint16_t(u.x >> 16u)),
                                        fr_bf16(uint16_t(u.y)), fr_bf16(uint16_t(u.y >> 16u))), -65504.0f, 65504.0f));
            }
            *(threadgroup half4 *)(sW + wr * 32u + xc4) = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg_n * 32u + 0u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg_n * 32u + 8u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 32u + ks, 32u, ulong2(0), true);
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

    threadgroup float *sEdge = (threadgroup float *)sX;
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u, on0 = n0 + sg_n * 32u;
    #define FR_ABS_ST(ACC, OM, ON) do { \
        simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint e = lane; e < 64u; e += 32u) { \
            uint r = e >> 3u, c = e & 7u; \
            uint gm = (OM) + r, gc = (ON) + c; \
            if (gm < p.M && gc < astr) { \
                q_abs[(ulong(gm) * p.qh + h) * astr + gc] = (gc < p.kl) \
                    ? sEdge[sg * 64u + e] \
                    : q[(ulong(gm) * p.qh + h) * hd + p.nope + (gc - p.kl)]; \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    FR_ABS_ST(c00, om0, on0 + 0u);  FR_ABS_ST(c01, om0, on0 + 8u);
    FR_ABS_ST(c02, om0, on0 + 16u); FR_ABS_ST(c03, om0, on0 + 24u);
    FR_ABS_ST(c10, om1, on0 + 0u);  FR_ABS_ST(c11, om1, on0 + 8u);
    FR_ABS_ST(c12, om1, on0 + 16u); FR_ABS_ST(c13, om1, on0 + 24u);
    #undef FR_ABS_ST
}

/* Wave 10E: BM=16 Universal M1-M5 Tiled Absorbed FlashMLA Prefill (7,680 B <= 8 KiB TG SRAM, 0 B alloca!)
 * - 8 SGs (256 threads) compute FULL 16x32 Q*K^T with ZERO sg_k split (2 Q-blocks x 4 K-blocks)
 * - 2x less lat_kv DRAM traffic + 2x MMA reuse per sKV tile vs BM=8! */
kernel void be_m3_mla_flash_prefill_h8x8(
    device const float *q_abs [[buffer(0)]],      /* [M, qh, kl + pe] */
    device const uint16_t *lat_kv [[buffer(1)]],  /* [max_seq, kl + pe] BF16 */
    device const float *sinks [[buffer(2)]],      /* [qh] optional learned sink logit */
    device float *lat_out [[buffer(3)]],          /* [M, qh, kl] */
    constant FrMlaSdpaP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[32 * 68] __attribute__((aligned(16)));   /* 4,352 B (aliases sS[512]+sDiag[128] and sOut[512]!) */
    threadgroup half sQ[16 * 68] __attribute__((aligned(16)));    /* 2,176 B */
    threadgroup half sP[16 * 36] __attribute__((aligned(16)));    /* 1,152 B -> Total 7,680 B <= 8 KiB! */
    uint q0 = tgid.x * 16u, h = tgid.y;
    if (q0 >= p.M || h >= p.qh) return;
    uint stride = p.kl + p.pe;
    uint q_end = min(p.M, q0 + 16u);
    uint t_max = p.sp + q_end;
    uint t_lo = (p.win > 0u && (p.sp + q0 + 1u) > p.win) ? (p.sp + q0 + 1u - p.win) : 0u;
    uint n_tiles = min(8u, p.kl >> 6u);

    simdgroup_float8x8 o00(0.0f), o01(0.0f), o02(0.0f), o03(0.0f);
    simdgroup_float8x8 o04(0.0f), o05(0.0f), o06(0.0f), o07(0.0f);
    simdgroup_float8x8 o10(0.0f), o11(0.0f), o12(0.0f), o13(0.0f);
    simdgroup_float8x8 o14(0.0f), o15(0.0f), o16(0.0f), o17(0.0f);

    float m_max0 = (p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum0 = (p.has_sink != 0u) ? 1.0f : 0.0f;
    float m_max1 = m_max0, l_sum1 = l_sum0;

    uint sg_m = sg >> 2u, sg_c = sg & 3u;
    uint qr = tid >> 4u, qc = (tid & 15u) * 4u; /* 256 threads cover 16x64 = 1024 -> 4 elems/thread (float4!) */
    uint kr = tid >> 3u, kc = (tid & 7u) * 8u;  /* 256 threads cover 32x64 = 2048 -> 8 elems/thread (uint4!) */

    for (uint t0 = t_lo; t0 < t_max; t0 += 32u) {
        simdgroup_float8x8 sc_acc(0.0f);
        for (uint d0 = 0u; d0 < stride; d0 += 64u) {
            uint gdq = d0 + qc, gm = q0 + qr;
            threadgroup half4 *dq = (threadgroup half4 *)(sQ + qr * 68u + qc);
            if (gm < p.M && gdq + 3u < stride) {
                float4 qv = *(device const float4 *)(q_abs + (ulong(gm) * p.qh + h) * stride + gdq);
                *dq = half4(clamp(qv, -65504.0f, 65504.0f));
            } else {
                half4 z(0.0h);
                if (gm < p.M) {
                    device const float *qp = q_abs + (ulong(gm) * p.qh + h) * stride;
                    if (gdq + 0u < stride) z.x = half(clamp(qp[gdq + 0u], -65504.0f, 65504.0f));
                    if (gdq + 1u < stride) z.y = half(clamp(qp[gdq + 1u], -65504.0f, 65504.0f));
                    if (gdq + 2u < stride) z.z = half(clamp(qp[gdq + 2u], -65504.0f, 65504.0f));
                    if (gdq + 3u < stride) z.w = half(clamp(qp[gdq + 3u], -65504.0f, 65504.0f));
                }
                *dq = z;
            }
            uint kt = t0 + kr, gdk = d0 + kc;
            threadgroup half4 *dkv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_max && gdk + 7u < stride) {
                uint4 r = *(device const uint4 *)(lat_kv + ulong(kt) * stride + gdk);
                dkv[0] = half4(clamp(float4(fr_bf16(uint16_t(r.x)), fr_bf16(uint16_t(r.x >> 16u)), fr_bf16(uint16_t(r.y)), fr_bf16(uint16_t(r.y >> 16u))), -65504.0f, 65504.0f));
                dkv[1] = half4(clamp(float4(fr_bf16(uint16_t(r.z)), fr_bf16(uint16_t(r.z >> 16u)), fr_bf16(uint16_t(r.w)), fr_bf16(uint16_t(r.w >> 16u))), -65504.0f, 65504.0f));
            } else {
                half4 z0(0.0h), z1(0.0h);
                if (kt < t_max) {
                    device const uint16_t *kp = lat_kv + ulong(kt) * stride;
                    if (gdk + 0u < stride) z0.x = half(clamp(fr_bf16(kp[gdk + 0u]), -65504.0f, 65504.0f));
                    if (gdk + 1u < stride) z0.y = half(clamp(fr_bf16(kp[gdk + 1u]), -65504.0f, 65504.0f));
                    if (gdk + 2u < stride) z0.z = half(clamp(fr_bf16(kp[gdk + 2u]), -65504.0f, 65504.0f));
                    if (gdk + 3u < stride) z0.w = half(clamp(fr_bf16(kp[gdk + 3u]), -65504.0f, 65504.0f));
                    if (gdk + 4u < stride) z1.x = half(clamp(fr_bf16(kp[gdk + 4u]), -65504.0f, 65504.0f));
                    if (gdk + 5u < stride) z1.y = half(clamp(fr_bf16(kp[gdk + 5u]), -65504.0f, 65504.0f));
                    if (gdk + 6u < stride) z1.z = half(clamp(fr_bf16(kp[gdk + 6u]), -65504.0f, 65504.0f));
                    if (gdk + 7u < stride) z1.w = half(clamp(fr_bf16(kp[gdk + 7u]), -65504.0f, 65504.0f));
                }
                dkv[0] = z0; dkv[1] = z1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sQ + (sg_m * 8u) * 68u + ks, 68u);
                simdgroup_load(mk, sKV + (sg_c * 8u) * 68u + ks, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(sc_acc, mq, mk, sc_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Alias sS[8*72] (2304 B, +8 tile stride = 0 BC!) + sDiag[2*64] (512 B) inside sKV (4352 B)! */
        threadgroup float *sS = (threadgroup float *)sKV;
        threadgroup float *sDiag = sS + 576u;
        simdgroup_store(sc_acc, sS + sg * 72u, 8u);
        if (tid < 128u) sDiag[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Online softmax: SG sg owns rows sg and sg+8 across 32 K-positions! */
        uint kpos = t0 + lane;
        uint tile_c = lane >> 3u, in_c = lane & 7u;
        #define FR_MLA_SM(ROW_OFF, SG_BLK, MMAX, LSUM, DIAG_OFF) do { \
            uint qpos = p.sp + q0 + (ROW_OFF); \
            float score = sS[((SG_BLK) * 4u + tile_c) * 72u + sg * 8u + in_c] * p.sc; \
            bool valid = (q0 + (ROW_OFF) < p.M) && (kpos < t_max) && (kpos <= qpos); \
            if (p.win > 0u && (qpos + 1u) > p.win && kpos < (qpos + 1u - p.win)) valid = false; \
            if (!valid) score = -INFINITY; \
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
        FR_MLA_SM(sg,      0u, m_max0, l_sum0, 0u);
        FR_MLA_SM(sg + 8u, 1u, m_max1, l_sum1, 64u);
        #undef FR_MLA_SM
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_alp0, m_alp1, m_tmp;
        simdgroup_load(m_alp0, sDiag, 8u);
        simdgroup_load(m_alp1, sDiag + 64u, 8u);
        #define FR_SCALE2(O0, O1) do { \
            simdgroup_multiply(m_tmp, m_alp0, (O0)); (O0) = m_tmp; \
            simdgroup_multiply(m_tmp, m_alp1, (O1)); (O1) = m_tmp; \
        } while (0)
        if (n_tiles > 0u) FR_SCALE2(o00, o10);
        if (n_tiles > 1u) FR_SCALE2(o01, o11);
        if (n_tiles > 2u) FR_SCALE2(o02, o12);
        if (n_tiles > 3u) FR_SCALE2(o03, o13);
        if (n_tiles > 4u) FR_SCALE2(o04, o14);
        if (n_tiles > 5u) FR_SCALE2(o05, o15);
        if (n_tiles > 6u) FR_SCALE2(o06, o16);
        if (n_tiles > 7u) FR_SCALE2(o07, o17);
        #undef FR_SCALE2
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0u; c < n_tiles; ++c) {
            uint kt = t0 + kr, gdv = c * 64u + kc;
            threadgroup half4 *dv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_max) {
                uint4 r = *(device const uint4 *)(lat_kv + ulong(kt) * stride + gdv);
                dv[0] = half4(clamp(float4(fr_bf16(uint16_t(r.x)), fr_bf16(uint16_t(r.x >> 16u)), fr_bf16(uint16_t(r.y)), fr_bf16(uint16_t(r.y >> 16u))), -65504.0f, 65504.0f));
                dv[1] = half4(clamp(float4(fr_bf16(uint16_t(r.z)), fr_bf16(uint16_t(r.z >> 16u)), fr_bf16(uint16_t(r.w)), fr_bf16(uint16_t(r.w >> 16u))), -65504.0f, 65504.0f));
            } else {
                dv[0] = half4(0.0h); dv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #define FR_ACC_V2(O0, O1) do { \
                for (uint ks = 0u; ks < 32u; ks += 8u) { \
                    simdgroup_half8x8 mp0, mp1, mv; \
                    simdgroup_load(mv,  sKV + ks * 68u + sg * 8u, 68u); \
                    simdgroup_load(mp0, sP + ks, 36u); \
                    simdgroup_load(mp1, sP + 8u * 36u + ks, 36u); \
                    simdgroup_multiply_accumulate((O0), mp0, mv, (O0)); \
                    simdgroup_multiply_accumulate((O1), mp1, mv, (O1)); \
                } \
            } while (0)
            if      (c == 0u) FR_ACC_V2(o00, o10);
            else if (c == 1u) FR_ACC_V2(o01, o11);
            else if (c == 2u) FR_ACC_V2(o02, o12);
            else if (c == 3u) FR_ACC_V2(o03, o13);
            else if (c == 4u) FR_ACC_V2(o04, o14);
            else if (c == 5u) FR_ACC_V2(o05, o15);
            else if (c == 6u) FR_ACC_V2(o06, o16);
            else              FR_ACC_V2(o07, o17);
            #undef FR_ACC_V2
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sOut = (threadgroup float *)sKV;
    threadgroup float *sDiag = sOut + 512u;
    if (tid < 128u) sDiag[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        sDiag[0u  + sg * 8u + sg] = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        sDiag[64u + sg * 8u + sg] = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 m_inv0, m_inv1, m_out;
    simdgroup_load(m_inv0, sDiag, 8u);
    simdgroup_load(m_inv1, sDiag + 64u, 8u);
    #define FR_STORE_O2(O0, O1, CIDX) do { \
        if ((CIDX) < n_tiles) { \
            uint col0 = (CIDX) * 64u + sg * 8u; \
            simdgroup_multiply(m_out, m_inv0, (O0)); \
            simdgroup_store(m_out, sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (q0 + r < p.M && col0 + c < p.kl) \
                    lat_out[(ulong(q0 + r) * p.qh + h) * p.kl + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_multiply(m_out, m_inv1, (O1)); \
            simdgroup_store(m_out, sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (q0 + 8u + r < p.M && col0 + c < p.kl) \
                    lat_out[(ulong(q0 + 8u + r) * p.qh + h) * p.kl + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)
    FR_STORE_O2(o00, o10, 0u); FR_STORE_O2(o01, o11, 1u); FR_STORE_O2(o02, o12, 2u); FR_STORE_O2(o03, o13, 3u);
    FR_STORE_O2(o04, o14, 4u); FR_STORE_O2(o05, o15, 5u); FR_STORE_O2(o06, o16, 6u); FR_STORE_O2(o07, o17, 7u);
    #undef FR_STORE_O2
}

kernel void be_m3_mla_project_v_h8x8(
    device const float *lat_out [[buffer(0)]], /* [M, qh, kl] */
    device const uint16_t *w_uv [[buffer(1)]], /* [qh, vd, kl] BF16 */
    device const float *gate [[buffer(2)]],    /* optional gate */
    device float *out [[buffer(3)]],           /* [M, qh, vd] */
    constant FrMlaVProjP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 32] __attribute__((aligned(16))); /* 2,048 B (stride 32 = 0 BC!) */
    threadgroup half sW[64 * 32] __attribute__((aligned(16))); /* 4,096 B -> Total 6,144 B <= 8 KiB! */
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u, h = tgid.z;
    if (n0 >= p.vd || m0 >= p.M || h >= p.qh) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = tid >> 3u, xc4 = (tid & 7u) << 2u, xr1 = xr0 + 16u;
    device const uint16_t *w_head = w_uv + ulong(h) * p.vd * p.kl;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.kl; k0 += 32u) {
        float4 v0 = (m0 + xr0 < p.M) ? *(device const float4 *)(lat_out + (ulong(m0 + xr0) * p.qh + h) * p.kl + k0 + xc4) : float4(0.0f);
        float4 v1 = (m0 + xr1 < p.M) ? *(device const float4 *)(lat_out + (ulong(m0 + xr1) * p.qh + h) * p.kl + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 32u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 32u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        #pragma clang loop unroll(full)
        for (uint wp = 0u; wp < 4u; ++wp) {
            uint wr = wp * 16u + xr0;
            uint gr = n0 + wr;
            half4 wv(0.0h);
            if (gr < p.vd) {
                uint2 u = *(device const uint2 *)(w_head + ulong(gr) * p.kl + k0 + xc4);
                wv = half4(clamp(float4(fr_bf16(uint16_t(u.x)), fr_bf16(uint16_t(u.x >> 16u)),
                                        fr_bf16(uint16_t(u.y)), fr_bf16(uint16_t(u.y >> 16u))), -65504.0f, 65504.0f));
            }
            *(threadgroup half4 *)(sW + wr * 32u + xc4) = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg_n * 32u + 0u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg_n * 32u + 8u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 32u + ks, 32u, ulong2(0), true);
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

    threadgroup float *sEdge = (threadgroup float *)sX;
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u, on0 = n0 + sg_n * 32u;
    #define FR_VP_ST(ACC, OM, ON) do { \
        simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint e = lane; e < 64u; e += 32u) { \
            uint r = e >> 3u, c = e & 7u; \
            uint gm = (OM) + r, gc = (ON) + c; \
            if (gm < p.M && gc < p.vd) { \
                float val = sEdge[sg * 64u + e]; \
                if (p.gate_mode == 1u) val *= fr_sigmoid(gate[(ulong(gm) * p.qh + h) * p.vd + gc]); \
                else if (p.gate_mode == 2u) val *= fr_sigmoid(gate[ulong(gm) * p.qh + h]); \
                out[(ulong(gm) * p.qh + h) * p.vd + gc] = val; \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    FR_VP_ST(c00, om0, on0 + 0u);  FR_VP_ST(c01, om0, on0 + 8u);
    FR_VP_ST(c02, om0, on0 + 16u); FR_VP_ST(c03, om0, on0 + 24u);
    FR_VP_ST(c10, om1, on0 + 0u);  FR_VP_ST(c11, om1, on0 + 8u);
    FR_VP_ST(c12, om1, on0 + 16u); FR_VP_ST(c13, om1, on0 + 24u);
    #undef FR_VP_ST
}
)MSL";

/* True O(1) Online Baker-Renaming Suffix Automaton (BeBakerSam) for Universal Zero-Draft-Cost SpecDec */
struct BeBakerSam {
    struct State {
        int len = 0;
        int link = -1;
        int endpos = -1; /* rightmost occurrence index in token history */
        std::unordered_map<int32_t, int> next;
    };
    std::vector<State> st;
    int last = 0;
    uint32_t cur_depth = 5u;
    uint32_t ar_cooldown = 0u;
    uint32_t consec_zero = 0u;
    double ar_ms_ema = 0.0;

    BeBakerSam() { reset(); }
    void reset() {
        st.clear();
        st.reserve(4096);
        st.push_back(State{0, -1, -1, {}});
        last = 0;
        cur_depth = 5u;
        ar_cooldown = 0u;
        consec_zero = 0u;
    }
    void extend(int32_t tok, int pos) {
        int cur = (int)st.size();
        st.push_back(State{st[last].len + 1, 0, pos, {}});
        int p = last;
        while (p != -1 && st[p].next.find(tok) == st[p].next.end()) {
            st[p].next[tok] = cur;
            p = st[p].link;
        }
        if (p == -1) {
            st[cur].link = 0;
        } else {
            int q = st[p].next[tok];
            if (st[p].len + 1 == st[q].len) {
                st[cur].link = q;
            } else {
                int clone = (int)st.size();
                st.push_back(State{st[p].len + 1, st[q].link, st[q].endpos, st[q].next});
                while (p != -1) {
                    auto it = st[p].next.find(tok);
                    if (it == st[p].next.end() || it->second != q) break;
                    it->second = clone;
                    p = st[p].link;
                }
                st[q].link = st[cur].link = clone;
            }
        }
        /* Propagate freshest endpos up the suffix link chain (bounded O(log N) amortized) */
        for (int u = st[cur].link; u > 0; u = st[u].link) {
            if (st[u].endpos == pos) break;
            st[u].endpos = pos;
        }
        last = cur;
    }
    uint32_t propose(const std::vector<int32_t>& hist, uint32_t max_k, uint32_t forced_k, std::vector<int32_t>& out) {
        out.clear();
        if (hist.size() < 4u || max_k == 0u) return 0u;
        if (forced_k == 0u && ar_cooldown > 0u) { --ar_cooldown; return 0u; }
        /* Match longest proper suffix of hist[0..n-1] that occurred strictly before n-1 */
        const int n = (int)hist.size();
        const int look = std::min(n - 1, 16);
        int best_ep = -1, best_len = 0;
        for (int start = n - look; start < n - 1; ++start) {
            int u = 0, matched = 0;
            for (int j = start; j < n; ++j) {
                auto it = st[u].next.find(hist[j]);
                if (it == st[u].next.end()) { u = -1; break; }
                u = it->second;
                ++matched;
            }
            if (u > 0 && matched >= 2) {
                /* Walk suffix links to find a strictly earlier occurrence */
                int v = u;
                while (v > 0 && st[v].endpos >= n - 1) v = st[v].link;
                /* Or use direct suffix scan if cloned state updated to n-1 */
                if (v > 0 && st[v].endpos >= 0 && st[v].endpos + 1 < n) {
                    best_ep = st[v].endpos;
                    best_len = st[v].len;
                    break;
                }
            }
        }
        /* Fast exact tail fallback on last 4096 tokens if SAM endpos shadowed by current tip */
        if (best_ep < 0) {
            int lim = std::max(2, n - 4096);
            int32_t c0 = hist[n - 1], c1 = hist[n - 2], c2 = hist[n - 3];
            for (int i = n - 2; i >= lim; --i) {
                if (hist[i] == c0 && hist[i - 1] == c1) {
                    if (hist[i - 2] == c2) { best_ep = i; best_len = 3; break; }
                    if (best_ep < 0) { best_ep = i; best_len = 2; }
                }
            }
        }
        if (best_ep < 0 || (best_len < 3 && consec_zero >= 2u && forced_k == 0u)) return 0u;
        uint32_t want = (forced_k > 0u) ? std::min(forced_k, max_k) : std::min(cur_depth, max_k);
        uint32_t avail = (uint32_t)std::max(0, (n - 1) - (best_ep + 1));
        uint32_t k = std::min(want, avail);
        for (uint32_t j = 0u; j < k; ++j) out.push_back(hist[(size_t)best_ep + 1u + j]);
        return k;
    }
    void observe_ar(double ms) {
        if (ms > 0.0) ar_ms_ema = (ar_ms_ema <= 0.0) ? ms : (0.75 * ar_ms_ema + 0.25 * ms);
    }
    void observe_spec(uint32_t k_draft, uint32_t acc, double verify_ms) {
        double ms_tok = verify_ms / (double)(1u + acc);
        if (acc == k_draft && cur_depth < 12u) { cur_depth = std::min(12u, cur_depth + 2u); consec_zero = 0u; }
        else if (acc == 0u) {
            ++consec_zero;
            if (cur_depth > 2u) --cur_depth;
            if (consec_zero >= 3u) { ar_cooldown = 4u; consec_zero = 0u; }
        } else {
            consec_zero = 0u;
            if (ar_ms_ema > 0.0 && ms_tok > ar_ms_ema * 1.10 && cur_depth > 2u) --cur_depth;
            else if (acc + 1u >= k_draft && cur_depth < 10u) ++cur_depth;
        }
    }
};

struct MetalFrontierEngine {
    id<MTLComputePipelineState> p_rope_pe_ext = nil;
    id<MTLComputePipelineState> p_mla_lat_append = nil;
    id<MTLComputePipelineState> p_mla_lat_append_quant = nil;
    id<MTLComputePipelineState> p_mla_absorb_q = nil;
    id<MTLComputePipelineState> p_mla_sdpa_part = nil;
    id<MTLComputePipelineState> p_mla_sdpa_fast512 = nil;
    id<MTLComputePipelineState> p_mla_mqa16 = nil;
    id<MTLComputePipelineState> p_mla_sdpa_merge = nil;
    id<MTLComputePipelineState> p_mla_proj_v = nil;
    id<MTLComputePipelineState> p_mla_absorb_q_h8x8 = nil;
    id<MTLComputePipelineState> p_mla_flash_pf_h8x8 = nil;
    id<MTLComputePipelineState> p_mla_flash_pf_mqa = nil;
    id<MTLComputePipelineState> p_mla_proj_v_h8x8 = nil;
    id<MTLComputePipelineState> p_kda_conv = nil;
    id<MTLComputePipelineState> p_kda_recur = nil;
    id<MTLComputePipelineState> p_kda_onorm = nil;
    id<MTLComputePipelineState> p_kda_wy64_tri = nil;
    id<MTLComputePipelineState> p_kda_wy64_fsub = nil;
    id<MTLComputePipelineState> p_kda_wy64_recur = nil;
    id<MTLComputePipelineState> p_moe_topk_fr = nil;
    id<MTLComputePipelineState> p_moe_dn_jt_rot = nil;
    id<MTLComputePipelineState> p_moe_dn_jt = nil;
    id<MTLComputePipelineState> p_ihc_col = nil;
    id<MTLComputePipelineState> p_ihc_inj = nil;
    id<MTLComputePipelineState> p_hy41_ihc_col = nil;
    id<MTLComputePipelineState> p_hy41_ihc_inj = nil;
    id<MTLComputePipelineState> p_gemv_jh2_fast = nil;
    id<MTLComputePipelineState> p_fgu_jh2_fast = nil;

    bool init(id<MTLDevice> dev, BeMetalAotLibraryCache *aot_cache = nullptr) {
        if (!dev) return false;
        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        std::unique_ptr<BeMetalAotLibraryCache> local_aot;
        if (!aot_cache && !force_jit) {
            local_aot = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        BeMetalAotLibraryCache *eff_aot = aot_cache ? aot_cache : local_aot.get();

        NSError *err = nil;
        id<MTLLibrary> lib = nil;
        if (eff_aot) {
            BeMetalLoadOptions lo;
            lo.want_nax = false;
            lo.fast_math = true;
            lo.force_jit = force_jit;
            lo.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo.aot_dir = alt_aot;
            lib = eff_aot->load_library("mla_frontier", kMetalFrontierMSL, std::strlen(kMetalFrontierMSL), lo, nullptr, &err);
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalFrontierMSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) {
            fprintf(stderr, "kMetalFrontierMSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char *nm) -> id<MTLComputePipelineState> {
            if (eff_aot) return eff_aot->get_pso("mla_frontier", lib, nm, false);
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing Frontier fn: %s\n", nm); return nil; }
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };
        p_rope_pe_ext    = mk("be_m_rope_pe_ext");
        p_mla_lat_append = mk("be_m_mla_latent_append_bf16");
        p_mla_lat_append_quant = mk("be_m_mla_latent_append_quant");
        p_mla_absorb_q   = mk("be_m_mla_absorb_q_nope");
        p_mla_sdpa_part    = mk("be_m_mla_absorbed_sdpa_part");
        p_mla_sdpa_fast512 = mk("be_m_mla_absorbed_sdpa_fast512");
        p_mla_mqa16 = mk("be_m5_mla_mqa16_splitkv_fast512");
        p_mla_sdpa_merge   = mk("be_m_mla_absorbed_sdpa_merge");
        p_mla_proj_v     = mk("be_m_mla_project_v");
        p_mla_absorb_q_h8x8 = mk("be_m3_mla_absorb_q_h8x8");
        p_mla_flash_pf_h8x8 = mk("be_m3_mla_flash_prefill_h8x8");
        p_mla_flash_pf_mqa = mk("be_m5_mla_flash_prefill_mqa16");
        p_mla_proj_v_h8x8   = mk("be_m3_mla_project_v_h8x8");
        p_kda_conv       = mk("be_m_kda_conv1d_silu");
        p_kda_recur      = mk("be_m_kda_recur_step");
        p_kda_onorm      = mk("be_m_kda_onorm_gate");
        p_kda_wy64_tri   = mk("be_m_kda_wy64_pairwise_tri");
        p_kda_wy64_fsub  = mk("be_m_kda_wy64_forward_sub");
        p_kda_wy64_recur = mk("be_m_kda_wy64_recur");
        p_moe_topk_fr    = mk("be_m_moe_topk_frontier");
        p_moe_dn_jt_rot  = mk("be_m_moe_dn_jt_rot");
        p_moe_dn_jt      = mk("be_m_moe_dn_jt");
        p_ihc_col        = mk("be_m_ihc_collapse_4s");
        p_ihc_inj        = mk("be_m_ihc_inject_mix_4s");
        p_hy41_ihc_col   = mk("be_m_hy41_ihc_collapse_norm");
        p_hy41_ihc_inj   = mk("be_m_hy41_ihc_inject");
        p_gemv_jh2_fast  = mk("be_m_gemv_jangh2_fast");
        p_fgu_jh2_fast   = mk("be_m_fgu_jangh2_fast");
        if (local_aot && !force_jit) (void)local_aot->save_archives();
        return (p_mla_sdpa_part && p_kda_recur && p_moe_topk_fr && p_moe_dn_jt && p_hy41_ihc_col && p_gemv_jh2_fast);
    }
};
