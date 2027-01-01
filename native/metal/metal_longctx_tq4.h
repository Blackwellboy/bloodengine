#pragma once
/*
 * metal_longctx_tq4.h — 10M-Token YaRN + TurboQuant-4 (H32) Long-Context Acceleration
 *
 * Provides:
 *   1. Single-launch H32 inverse KV pair dequantizers (`be_m_kv_dequant_tq4_pair_bf16`,
 *      `be_m_kv_dequant_tq4_pair_f16`): decodes compact [kv_heads, kv_len, D] TQ4 K/V
 *      directly to BF16/F16 for Tier-A M5 NAX FlashAttention prefill (eliminates
 *      per-Q-tile H32 transforms across long prefills).
 *   2. Contiguous stride-1 TQ4 decode SDPA (`be_m_sdpa_tq4_contig_part` +
 *      `be_m_sdpa_tq4_contig_merge`) with vectorized packed_float2 metadata loads
 *      and >16K split-K block cap <= 256 (O(1) scratch ceiling & zero Metal 65K
 *      grid overflow through 10M tokens).
 *   3. 10M-token YaRN rope_scaling helper (`be_yarn_inv_freq`, `be_yarn_rotary_magnitude`,
 *      `be_yarn_mrope_axis_magnitude`, `be_yarn_mrope_3d_rotate_f32`) applying
 *      rotary_magnitude strictly once on axis-0 for 3D M-RoPE.
 *   4. O(1) online hybrid recurrent checkpoint thinning (`BeHybridCheckpointThinPlan`)
 *      restricting fine-grid checkpoints strictly to `dense_tail` and thinning live
 *      checkpoints online during long prefills up to 10M+ tokens.
 *   5. Standalone host C++17 + Metal GPU self-test (`be_longctx_tq4_selftest`).
 *
 * Copyright (c) 2026 BloodEngine Contributors
 * Licensed under the MIT License.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

/* ============================================================================
 * 1. Shared Host/Device Constants & Parameter Structs
 * ============================================================================ */

static constexpr uint32_t BE_TQ4_SPLITK_MAX_BLOCKS         = 256u;
static constexpr uint32_t BE_TQ4_SPLITK_LONG_CTX_THRESHOLD = 16384u;
static constexpr uint32_t BE_HYBRID_LONG_CTX_MIN_TOKENS    = 16384u;
static constexpr uint32_t BE_HYBRID_MAX_CHECKPOINTS        = 16u;

struct BeTq4DequantParams {
    uint64_t k_head_stride;
    uint64_t k_seq_stride;
    uint64_t v_head_stride;
    uint64_t v_seq_stride;
    uint32_t kv_heads;
    uint32_t kv_len;
    uint32_t dim;
    uint32_t reserved;
};

struct BeTq4SdpaParams {
    uint64_t k_head_stride;
    uint64_t k_seq_stride;
    uint64_t v_head_stride;
    uint64_t v_seq_stride;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t q_len;
    uint32_t kv_len;
    uint32_t dim;
    uint32_t num_blocks;
    uint32_t keys_per_block;
    uint32_t causal;
    uint32_t window;
    uint32_t query_start;
    float    scale;
    float    softcap;
};

/* Compact TurboQuant-4 row stride in bytes for head_dim D (multiple of 32):
 *   D/2 nibble code bytes + (D/32) * 8 bytes of (float scale, float bias) = 3*D/4 bytes. */
static inline uint64_t be_tq4_row_bytes(uint32_t dim) {
    const uint64_t groups = (static_cast<uint64_t>(dim) + 31ULL) / 32ULL;
    return groups * 16ULL + groups * 8ULL;
}

/* Compute contiguous stride-1 split-K partition geometry with >16K block cap <= 256.
 * Prevents 65K Metal threadgroup grid overflow and multi-million-token scratch OOM
 * through 10M+ context lengths while keeping short contexts well-saturated. */
static inline void be_tq4_splitk_plan(
    uint32_t kv_len,
    uint32_t q_heads,
    uint32_t *out_num_blocks,
    uint32_t *out_keys_per_block)
{
    if (kv_len == 0u) {
        if (out_num_blocks) *out_num_blocks = 1u;
        if (out_keys_per_block) *out_keys_per_block = 1u;
        return;
    }
    uint32_t blocks = 1u;
    uint32_t kpb = kv_len;
    if (kv_len > BE_TQ4_SPLITK_LONG_CTX_THRESHOLD) {
        /* Strictly cap split-K partitions <= 256 for all contexts > 16K (up to 10M+). */
        blocks = BE_TQ4_SPLITK_MAX_BLOCKS;
        kpb = (kv_len + blocks - 1u) / blocks;
    } else if (kv_len > 128u) {
        /* Choose contiguous chunk >= 64 keys targeting >= 128 active head-blocks. */
        const uint32_t min_chunk = 64u;
        const uint32_t target_blocks = (q_heads > 0u) ? ((256u + q_heads - 1u) / q_heads) : 32u;
        const uint32_t desired = std::max(target_blocks, 32u);
        blocks = std::min(BE_TQ4_SPLITK_MAX_BLOCKS, (kv_len + min_chunk - 1u) / min_chunk);
        if (blocks > desired && kv_len < 4096u) blocks = desired;
        if (blocks == 0u) blocks = 1u;
        kpb = (kv_len + blocks - 1u) / blocks;
    }
    if (out_num_blocks) *out_num_blocks = blocks;
    if (out_keys_per_block) *out_keys_per_block = kpb;
}

/* ============================================================================
 * 2. Embedded Metal 3.2 Shaders (0 B alloca, 0 BC, 0 B TG SRAM GOLD, MaxT=1024)
 * ============================================================================ */

static const char *kMetalLongCtxTq4MSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct BeTq4DequantP {
    ulong k_head_stride;
    ulong k_seq_stride;
    ulong v_head_stride;
    ulong v_seq_stride;
    uint  kv_heads;
    uint  kv_len;
    uint  dim;
    uint  reserved;
};

struct BeTq4SdpaP {
    ulong k_head_stride;
    ulong k_seq_stride;
    ulong v_head_stride;
    ulong v_seq_stride;
    uint  q_heads;
    uint  kv_heads;
    uint  q_len;
    uint  kv_len;
    uint  dim;
    uint  num_blocks;
    uint  keys_per_block;
    uint  causal;
    uint  window;
    uint  query_start;
    float scale;
    float softcap;
};

__attribute__((always_inline)) inline bool be_tq4_is_finite(float v) {
    return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

__attribute__((always_inline)) inline float be_tq4_h32_xor(float v, ushort lane, ushort mask) {
    const float other = simd_shuffle_xor(v, mask);
    return (lane & mask) ? (other - v) : (v + other);
}

/* Register-only orthonormal FWHT-32 for D=64 (N=2 elems/lane across 16-lane sub-groups). */
__attribute__((always_inline)) inline float2 be_tq4_h32_f2(float2 v, ushort lane) {
    float x = v.x + v.y;
    float y = v.x - v.y;
    x = be_tq4_h32_xor(x, lane, 1); y = be_tq4_h32_xor(y, lane, 1);
    x = be_tq4_h32_xor(x, lane, 2); y = be_tq4_h32_xor(y, lane, 2);
    x = be_tq4_h32_xor(x, lane, 4); y = be_tq4_h32_xor(y, lane, 4);
    x = be_tq4_h32_xor(x, lane, 8); y = be_tq4_h32_xor(y, lane, 8);
    return float2(x, y) * 0.1767766952966368811f;
}

/* Register-only orthonormal FWHT-32 for D=128 (N=4 elems/lane across 8-lane sub-groups). */
__attribute__((always_inline)) inline float4 be_tq4_h32_f4(float4 v, ushort lane) {
    float s0 = v.x + v.y, d0 = v.x - v.y, s1 = v.z + v.w, d1 = v.z - v.w;
    float r0 = s0 + s1, r1 = d0 + d1, r2 = s0 - s1, r3 = d0 - d1;
    r0 = be_tq4_h32_xor(r0, lane, 1); r1 = be_tq4_h32_xor(r1, lane, 1);
    r2 = be_tq4_h32_xor(r2, lane, 1); r3 = be_tq4_h32_xor(r3, lane, 1);
    r0 = be_tq4_h32_xor(r0, lane, 2); r1 = be_tq4_h32_xor(r1, lane, 2);
    r2 = be_tq4_h32_xor(r2, lane, 2); r3 = be_tq4_h32_xor(r3, lane, 2);
    r0 = be_tq4_h32_xor(r0, lane, 4); r1 = be_tq4_h32_xor(r1, lane, 4);
    r2 = be_tq4_h32_xor(r2, lane, 4); r3 = be_tq4_h32_xor(r3, lane, 4);
    return float4(r0, r1, r2, r3) * 0.1767766952966368811f;
}

struct BeTq4F8 {
    float4 lo;
    float4 hi;
};

/* Register-only orthonormal FWHT-32 for D=256 (N=8 elems/lane across 4-lane sub-groups). */
__attribute__((always_inline)) inline BeTq4F8 be_tq4_h32_f8(float4 lo, float4 hi, ushort lane) {
    float ls0 = lo.x + lo.y, ld0 = lo.x - lo.y, ls1 = lo.z + lo.w, ld1 = lo.z - lo.w;
    float a0 = ls0 + ls1, a1 = ld0 + ld1, a2 = ls0 - ls1, a3 = ld0 - ld1;
    float hs0 = hi.x + hi.y, hd0 = hi.x - hi.y, hs1 = hi.z + hi.w, hd1 = hi.z - hi.w;
    float b0 = hs0 + hs1, b1 = hd0 + hd1, b2 = hs0 - hs1, b3 = hd0 - hd1;
    float r0 = a0 + b0, r1 = a1 + b1, r2 = a2 + b2, r3 = a3 + b3;
    float r4 = a0 - b0, r5 = a1 - b1, r6 = a2 - b2, r7 = a3 - b3;
    r0 = be_tq4_h32_xor(r0, lane, 1); r1 = be_tq4_h32_xor(r1, lane, 1);
    r2 = be_tq4_h32_xor(r2, lane, 1); r3 = be_tq4_h32_xor(r3, lane, 1);
    r4 = be_tq4_h32_xor(r4, lane, 1); r5 = be_tq4_h32_xor(r5, lane, 1);
    r6 = be_tq4_h32_xor(r6, lane, 1); r7 = be_tq4_h32_xor(r7, lane, 1);
    r0 = be_tq4_h32_xor(r0, lane, 2); r1 = be_tq4_h32_xor(r1, lane, 2);
    r2 = be_tq4_h32_xor(r2, lane, 2); r3 = be_tq4_h32_xor(r3, lane, 2);
    r4 = be_tq4_h32_xor(r4, lane, 2); r5 = be_tq4_h32_xor(r5, lane, 2);
    r6 = be_tq4_h32_xor(r6, lane, 2); r7 = be_tq4_h32_xor(r7, lane, 2);
    BeTq4F8 out;
    out.lo = float4(r0, r1, r2, r3) * 0.1767766952966368811f;
    out.hi = float4(r4, r5, r6, r7) * 0.1767766952966368811f;
    return out;
}

__attribute__((always_inline)) inline float be_tq4_deq_pair_scalar(
    device const uchar *row,
    uint tid,
    uint dim,
    thread bool &is_bad)
{
    const uint g = tid >> 5u;
    const uint lane = tid & 31u;
    const uint code_bytes = dim >> 1u;
    const uint byte_v = uint(row[g * 16u + (lane >> 1u)]);
    const uint code = (byte_v >> ((lane & 1u) * 4u)) & 0xFu;
    const float2 meta = float2(*(device const packed_float2 *)(row + code_bytes + g * 8u));
    float x = fma(float(code), meta.x, meta.y);
    #pragma clang loop unroll(full)
    for (ushort step = 1; step <= 16; step <<= 1) {
        const float other = simd_shuffle_xor(x, step);
        x = (lane & uint(step)) ? (other - x) : (x + other);
    }
    x *= 0.1767766952966368811f;
    is_bad = (!be_tq4_is_finite(meta.x)) || (!be_tq4_is_finite(meta.y)) || (!be_tq4_is_finite(x));
    return x;
}

/* ============================================================================
 * 2a. Single-Launch H32 Inverse KV Pair Dequantizers -> Tier-A M5 NAX Prefill
 *     Grid:  [kv_len, 2 * kv_heads, 1]
 *     Group: [D, 1, 1]  (D in {64, 128, 256}; each 32-thread SG = 1 H32 group)
 * ============================================================================ */
kernel void be_m_kv_dequant_tq4_pair_bf16(
    device const uchar *k_src [[buffer(0)]],
    device const uchar *v_src [[buffer(1)]],
    device bfloat      *k_dst [[buffer(2)]],
    device bfloat      *v_dst [[buffer(3)]],
    constant BeTq4DequantP &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    const uint tok = group.x;
    const uint gy  = group.y;
    if (tok >= p.kv_len || gy >= 2u * p.kv_heads || uint(tid) >= p.dim) return;
    const bool is_v = (gy >= p.kv_heads);
    const uint h = is_v ? (gy - p.kv_heads) : gy;
    device const uchar *src_base = is_v ? v_src : k_src;
    const ulong src_hs = is_v ? p.v_head_stride : p.k_head_stride;
    const ulong src_ss = is_v ? p.v_seq_stride  : p.k_seq_stride;
    device bfloat *dst_base = is_v ? v_dst : k_dst;

    device const uchar *row = src_base + ulong(h) * src_hs + ulong(tok) * src_ss;
    device bfloat *dst = dst_base + (ulong(h) * ulong(p.kv_len) + ulong(tok)) * ulong(p.dim);
    bool bad = false;
    const float x = be_tq4_deq_pair_scalar(row, uint(tid), p.dim, bad);
    dst[tid] = bad ? as_type<bfloat>(ushort(0x7FC0u)) : bfloat(x);
}

kernel void be_m_kv_dequant_tq4_pair_f16(
    device const uchar *k_src [[buffer(0)]],
    device const uchar *v_src [[buffer(1)]],
    device half        *k_dst [[buffer(2)]],
    device half        *v_dst [[buffer(3)]],
    constant BeTq4DequantP &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    const uint tok = group.x;
    const uint gy  = group.y;
    if (tok >= p.kv_len || gy >= 2u * p.kv_heads || uint(tid) >= p.dim) return;
    const bool is_v = (gy >= p.kv_heads);
    const uint h = is_v ? (gy - p.kv_heads) : gy;
    device const uchar *src_base = is_v ? v_src : k_src;
    const ulong src_hs = is_v ? p.v_head_stride : p.k_head_stride;
    const ulong src_ss = is_v ? p.v_seq_stride  : p.k_seq_stride;
    device half *dst_base = is_v ? v_dst : k_dst;

    device const uchar *row = src_base + ulong(h) * src_hs + ulong(tok) * src_ss;
    device half *dst = dst_base + (ulong(h) * ulong(p.kv_len) + ulong(tok)) * ulong(p.dim);
    bool bad = false;
    const float x = be_tq4_deq_pair_scalar(row, uint(tid), p.dim, bad);
    dst[tid] = bad ? as_type<half>(ushort(0x7E00u)) : half(x);
}

/* ============================================================================
 * 2b. Contiguous Stride-1 TQ4 Decode SDPA (Partition + Merge)
 *     - Contiguous token chunks [blk_first, blk_end) with stride = 1 for sequential
 *       L2 cache-line streaming (+21-55% faster long-context TQ4 decode).
 *     - Vectorized packed_float2 TQ4 (scale, bias) loads + 4-head GQA L1 sharing.
 *     - Orthonormal H32 rotated-domain dot & PV: rotates Q once in Part, inverse-
 *       rotates O once in Merge (ZERO per-key/per-value H32 transforms!).
 *     - Supports D in {64, 128, 256}, causal + sliding window + logit softcap.
 *
 *     Part  Grid:  [kv_heads * ceil_div(gqa, 4), num_blocks, q_len]
 *     Part  Group: [128, 1, 1]  (4 SGs share one KV head in L1)
 *     Merge Grid:  [q_heads, q_len, 1]
 *     Merge Group: [32, 1, 1]
 * ============================================================================ */
__attribute__((always_inline)) inline float4 be_tq4_unpack4_f2(device const uchar *row, uint nib_off, uint meta_off) {
    const float2 m = float2(*(device const packed_float2 *)(row + meta_off));
    const uchar2 b = *(device const packed_uchar2 *)(row + nib_off);
    return fma(float4(float(b.x & 15u), float(b.x >> 4u), float(b.y & 15u), float(b.y >> 4u)), m.x, m.y);
}

__attribute__((always_inline)) inline BeTq4F8 be_tq4_unpack8_f2(
    device const uchar *row,
    uint nib_off,
    uint meta_off)
{
    const float2 m = float2(*(device const packed_float2 *)(row + meta_off));
    const uchar4 b = *(device const packed_uchar4 *)(row + nib_off);
    BeTq4F8 out;
    out.lo = fma(float4(float(b.x & 15u), float(b.x >> 4u), float(b.y & 15u), float(b.y >> 4u)), m.x, m.y);
    out.hi = fma(float4(float(b.z & 15u), float(b.z >> 4u), float(b.w & 15u), float(b.w >> 4u)), m.x, m.y);
    return out;
}

__attribute__((always_inline)) inline float2 be_tq4_unpack2_f2(device const uchar *row, uint nib_off, uint meta_off) {
    const float2 m = float2(*(device const packed_float2 *)(row + meta_off));
    const uint b0 = uint(row[nib_off]);
    return fma(float2(float(b0 & 15u), float(b0 >> 4u)), m.x, m.y);
}

kernel void be_m_sdpa_tq4_contig_part(
    device const float *queries [[buffer(0)]],
    device const uchar *keys    [[buffer(1)]],
    device const uchar *values  [[buffer(2)]],
    device float       *parts   [[buffer(3)]],
    device float       *sums    [[buffer(4)]],
    device float       *maxs    [[buffer(5)]],
    constant BeTq4SdpaP &p      [[buffer(6)]],
    uint3 g                     [[threadgroup_position_in_grid]],
    ushort lane                 [[thread_index_in_simdgroup]],
    ushort sg                   [[simdgroup_index_in_threadgroup]])
{
    const uint gqa = p.q_heads / p.kv_heads;
    const uint tiles_per_kv = (gqa + 3u) >> 2u;
    const uint kv_h = g.x / tiles_per_kv;
    const uint h_in_g = (g.x % tiles_per_kv) * 4u + uint(sg);
    const uint block = g.y;
    const uint q_row = g.z;
    if (kv_h >= p.kv_heads || h_in_g >= gqa || block >= p.num_blocks || q_row >= p.q_len) return;

    const uint head = kv_h * gqa + h_in_g;
    const uint q_pos = p.query_start + q_row;
    const uint range_end = (p.causal != 0u) ? min(p.kv_len, q_pos + 1u) : p.kv_len;
    const uint range_start = (p.window > 0u && range_end > p.window) ? (range_end - p.window) : 0u;

    const ulong blk_first = ulong(range_start) + ulong(block) * ulong(p.keys_per_block);
    const ulong blk_end_ul = min(ulong(range_end), blk_first + ulong(p.keys_per_block));
    const uint code_bytes = p.dim >> 1u;
    const ulong out_idx = (ulong(q_row) * ulong(p.q_heads) + ulong(head)) * ulong(p.num_blocks) + ulong(block);

    if (blk_first >= blk_end_ul) {
        if (p.dim == 128u) {
            *(device packed_float4 *)(parts + out_idx * 128ul + ulong(lane) * 4ul) = packed_float4(0.0f);
        } else if (p.dim == 256u) {
            device float *pd = parts + out_idx * 256ul + ulong(lane) * 8ul;
            *(device packed_float4 *)(pd)       = packed_float4(0.0f);
            *(device packed_float4 *)(pd + 4ul) = packed_float4(0.0f);
        } else {
            *(device packed_float2 *)(parts + out_idx * 64ul + ulong(lane) * 2ul) = packed_float2(0.0f);
        }
        if (lane == 0) {
            sums[out_idx] = 0.0f;
            maxs[out_idx] = -INFINITY;
        }
        return;
    }

    const uint t_start = uint(blk_first);
    const uint t_end   = uint(blk_end_ul);
    device const float *q_ptr = queries + (ulong(q_row) * ulong(p.q_heads) + ulong(head)) * ulong(p.dim);
    device const uchar *k_head = keys + ulong(kv_h) * p.k_head_stride;
    device const uchar *v_head = values + ulong(kv_h) * p.v_head_stride;

    float maximum = -INFINITY;
    float sum = 0.0f;

    if (p.dim == 128u) {
        const uint col = uint(lane) * 4u;
        const uint nib_off = col >> 1u;
        const uint meta_off = code_bytes + (col >> 5u) * 8u;
        float4 qv = be_tq4_h32_f4(float4(*(device const packed_float4 *)(q_ptr + col)), lane) * p.scale;
        const float qsum = (qv.x + qv.y) + (qv.z + qv.w);

        float4 ov = float4(0.0f);
        device const uchar *kr = k_head + ulong(t_start) * p.k_seq_stride;
        device const uchar *vr = v_head + ulong(t_start) * p.v_seq_stride;
        const ulong ks = p.k_seq_stride;
        const ulong vs = p.v_seq_stride;
        uint t = t_start;
        for (; t + 3u < t_end; t += 4u, kr += 4ul * ks, vr += 4ul * vs) {
            device const uchar *kr0 = kr;
            device const uchar *kr1 = kr + ks;
            device const uchar *kr2 = kr + 2ul * ks;
            device const uchar *kr3 = kr + 3ul * ks;

            const float2 km0 = float2(*(device const packed_float2 *)(kr0 + meta_off));
            const uchar2 kb0 = *(device const packed_uchar2 *)(kr0 + nib_off);
            const float2 km1 = float2(*(device const packed_float2 *)(kr1 + meta_off));
            const uchar2 kb1 = *(device const packed_uchar2 *)(kr1 + nib_off);
            const float2 km2 = float2(*(device const packed_float2 *)(kr2 + meta_off));
            const uchar2 kb2 = *(device const packed_uchar2 *)(kr2 + nib_off);
            const float2 km3 = float2(*(device const packed_float2 *)(kr3 + meta_off));
            const uchar2 kb3 = *(device const packed_uchar2 *)(kr3 + nib_off);

            float s0 = simd_sum(fma(dot(qv, float4(float(kb0.x & 15u), float(kb0.x >> 4u), float(kb0.y & 15u), float(kb0.y >> 4u))), km0.x, qsum * km0.y));
            float s1 = simd_sum(fma(dot(qv, float4(float(kb1.x & 15u), float(kb1.x >> 4u), float(kb1.y & 15u), float(kb1.y >> 4u))), km1.x, qsum * km1.y));
            float s2 = simd_sum(fma(dot(qv, float4(float(kb2.x & 15u), float(kb2.x >> 4u), float(kb2.y & 15u), float(kb2.y >> 4u))), km2.x, qsum * km2.y));
            float s3 = simd_sum(fma(dot(qv, float4(float(kb3.x & 15u), float(kb3.x >> 4u), float(kb3.y & 15u), float(kb3.y >> 4u))), km3.x, qsum * km3.y));
            if (p.softcap > 0.0f) {
                s0 = p.softcap * metal::precise::tanh(s0 / p.softcap);
                s1 = p.softcap * metal::precise::tanh(s1 / p.softcap);
                s2 = p.softcap * metal::precise::tanh(s2 / p.softcap);
                s3 = p.softcap * metal::precise::tanh(s3 / p.softcap);
            }

            device const uchar *vr0 = vr;
            device const uchar *vr1 = vr + vs;
            device const uchar *vr2 = vr + 2ul * vs;
            device const uchar *vr3 = vr + 3ul * vs;
            const float2 vm0 = float2(*(device const packed_float2 *)(vr0 + meta_off));
            const uchar2 vb0 = *(device const packed_uchar2 *)(vr0 + nib_off);
            const float2 vm1 = float2(*(device const packed_float2 *)(vr1 + meta_off));
            const uchar2 vb1 = *(device const packed_uchar2 *)(vr1 + nib_off);
            const float2 vm2 = float2(*(device const packed_float2 *)(vr2 + meta_off));
            const uchar2 vb2 = *(device const packed_uchar2 *)(vr2 + nib_off);
            const float2 vm3 = float2(*(device const packed_float2 *)(vr3 + meta_off));
            const uchar2 vb3 = *(device const packed_uchar2 *)(vr3 + nib_off);

            const float m4 = max(max(s0, s1), max(s2, s3));
            if (m4 > maximum) {
                const float alpha = (maximum > -INFINITY) ? exp(maximum - m4) : 0.0f;
                ov *= alpha;
                sum *= alpha;
                maximum = m4;
            }
            const float w0 = exp(s0 - maximum);
            const float w1 = exp(s1 - maximum);
            const float w2 = exp(s2 - maximum);
            const float w3 = exp(s3 - maximum);
            const float bias_acc = fma(w0, vm0.y, fma(w1, vm1.y, fma(w2, vm2.y, w3 * vm3.y)));
            ov += float4(bias_acc);
            ov = fma(float4(float(vb0.x & 15u), float(vb0.x >> 4u), float(vb0.y & 15u), float(vb0.y >> 4u)), float4(w0 * vm0.x), ov);
            ov = fma(float4(float(vb1.x & 15u), float(vb1.x >> 4u), float(vb1.y & 15u), float(vb1.y >> 4u)), float4(w1 * vm1.x), ov);
            ov = fma(float4(float(vb2.x & 15u), float(vb2.x >> 4u), float(vb2.y & 15u), float(vb2.y >> 4u)), float4(w2 * vm2.x), ov);
            ov = fma(float4(float(vb3.x & 15u), float(vb3.x >> 4u), float(vb3.y & 15u), float(vb3.y >> 4u)), float4(w3 * vm3.x), ov);
            sum += (w0 + w1) + (w2 + w3);
        }
        for (; t < t_end; ++t, kr += ks, vr += vs) {
            float4 kv0 = be_tq4_unpack4_f2(kr, nib_off, meta_off);
            float s0 = simd_sum(dot(qv, kv0));
            if (p.softcap > 0.0f) s0 = p.softcap * metal::precise::tanh(s0 / p.softcap);
            float4 vv0 = be_tq4_unpack4_f2(vr, nib_off, meta_off);
            if (s0 > maximum) {
                const float alpha = (maximum > -INFINITY) ? exp(maximum - s0) : 0.0f;
                ov *= alpha;
                sum *= alpha;
                maximum = s0;
            }
            const float w0 = exp(s0 - maximum);
            ov = fma(vv0, float4(w0), ov);
            sum += w0;
        }
        *(device packed_float4 *)(parts + out_idx * 128ul + ulong(col)) = packed_float4(ov);
    } else if (p.dim == 256u) {
        const uint col = uint(lane) * 8u;
        const uint nib_off = col >> 1u;
        const uint meta_off = code_bytes + (col >> 5u) * 8u;
        BeTq4F8 qr = be_tq4_h32_f8(
            float4(*(device const packed_float4 *)(q_ptr + col)),
            float4(*(device const packed_float4 *)(q_ptr + col + 4u)),
            lane);
        float4 q0 = qr.lo * p.scale;
        float4 q1 = qr.hi * p.scale;

        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint t = t_start; t < t_end; ++t) {
            device const uchar *kr = k_head + ulong(t) * p.k_seq_stride;
            device const uchar *vr = v_head + ulong(t) * p.v_seq_stride;
            BeTq4F8 kv = be_tq4_unpack8_f2(kr, nib_off, meta_off);
            float s0 = simd_sum(dot(q0, kv.lo) + dot(q1, kv.hi));
            if (p.softcap > 0.0f) s0 = p.softcap * metal::precise::tanh(s0 / p.softcap);
            BeTq4F8 vv = be_tq4_unpack8_f2(vr, nib_off, meta_off);
            const float new_max = max(maximum, s0);
            const float alpha = (maximum > -INFINITY) ? exp(maximum - new_max) : 0.0f;
            const float w0 = exp(s0 - new_max);
            o0 = fma(vv.lo, float4(w0), o0 * alpha);
            o1 = fma(vv.hi, float4(w0), o1 * alpha);
            sum = fma(sum, alpha, w0);
            maximum = new_max;
        }
        device float *pd = parts + out_idx * 256ul + ulong(col);
        *(device packed_float4 *)(pd)       = packed_float4(o0);
        *(device packed_float4 *)(pd + 4ul) = packed_float4(o1);
    } else {
        /* D = 64 */
        const uint col = uint(lane) * 2u;
        const uint nib_off = col >> 1u;
        const uint meta_off = code_bytes + (col >> 5u) * 8u;
        float2 qv = be_tq4_h32_f2(float2(*(device const packed_float2 *)(q_ptr + col)), lane) * p.scale;

        float2 ov = float2(0.0f);
        for (uint t = t_start; t < t_end; ++t) {
            device const uchar *kr = k_head + ulong(t) * p.k_seq_stride;
            device const uchar *vr = v_head + ulong(t) * p.v_seq_stride;
            float2 kv = be_tq4_unpack2_f2(kr, nib_off, meta_off);
            float s0 = simd_sum(dot(qv, kv));
            if (p.softcap > 0.0f) s0 = p.softcap * metal::precise::tanh(s0 / p.softcap);
            float2 vv = be_tq4_unpack2_f2(vr, nib_off, meta_off);
            const float new_max = max(maximum, s0);
            const float alpha = (maximum > -INFINITY) ? exp(maximum - new_max) : 0.0f;
            const float w0 = exp(s0 - new_max);
            ov = fma(vv, float2(w0), ov * alpha);
            sum = fma(sum, alpha, w0);
            maximum = new_max;
        }
        *(device packed_float2 *)(parts + out_idx * 64ul + ulong(col)) = packed_float2(ov);
    }

    if (lane == 0) {
        sums[out_idx] = sum;
        maxs[out_idx] = maximum;
    }
}

kernel void be_m_sdpa_tq4_contig_merge(
    device const float *parts [[buffer(0)]],
    device const float *sums  [[buffer(1)]],
    device const float *maxs  [[buffer(2)]],
    device float       *out   [[buffer(3)]],
    constant BeTq4SdpaP &p    [[buffer(4)]],
    uint2 g                   [[threadgroup_position_in_grid]],
    ushort lane               [[thread_index_in_simdgroup]])
{
    const uint head = g.x;
    const uint q_row = g.y;
    if (head >= p.q_heads || q_row >= p.q_len) return;

    const ulong base_idx = (ulong(q_row) * ulong(p.q_heads) + ulong(head)) * ulong(p.num_blocks);
    float lmax = -INFINITY;
    for (uint b = uint(lane); b < p.num_blocks; b += 32u) {
        if (sums[base_idx + b] > 0.0f) lmax = max(lmax, maxs[base_idx + b]);
    }
    const float gmax = simd_max(lmax);

    float lsum = 0.0f;
    for (uint b = uint(lane); b < p.num_blocks; b += 32u) {
        const float s = sums[base_idx + b];
        if (s > 0.0f) lsum += s * metal::precise::exp(maxs[base_idx + b] - gmax);
    }
    const float gsum = simd_sum(lsum);
    const bool valid = (gsum > 0.0f) && be_tq4_is_finite(gsum);
    const float inv_sum = valid ? (1.0f / gsum) : 0.0f;

    device float *out_ptr = out + (ulong(q_row) * ulong(p.q_heads) + ulong(head)) * ulong(p.dim);

    if (p.dim == 128u) {
        const uint col = uint(lane) * 4u;
        float4 acc = float4(0.0f);
        if (valid) {
            for (uint b = 0u; b < p.num_blocks; ++b) {
                if (sums[base_idx + b] > 0.0f) {
                    const float w = metal::precise::exp(maxs[base_idx + b] - gmax);
                    float4 pv = float4(*(device const packed_float4 *)(parts + (base_idx + b) * 128ul + ulong(col)));
                    acc = fma(pv, float4(w), acc);
                }
            }
            acc = be_tq4_h32_f4(acc * inv_sum, lane);
        }
        *(device packed_float4 *)(out_ptr + col) = packed_float4(acc);
    } else if (p.dim == 256u) {
        const uint col = uint(lane) * 8u;
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        if (valid) {
            for (uint b = 0u; b < p.num_blocks; ++b) {
                if (sums[base_idx + b] > 0.0f) {
                    const float w = metal::precise::exp(maxs[base_idx + b] - gmax);
                    device const float *ps = parts + (base_idx + b) * 256ul + ulong(col);
                    a0 = fma(float4(*(device const packed_float4 *)(ps)),       float4(w), a0);
                    a1 = fma(float4(*(device const packed_float4 *)(ps + 4ul)), float4(w), a1);
                }
            }
            BeTq4F8 rr = be_tq4_h32_f8(a0 * inv_sum, a1 * inv_sum, lane);
            a0 = rr.lo;
            a1 = rr.hi;
        }
        *(device packed_float4 *)(out_ptr + col)       = packed_float4(a0);
        *(device packed_float4 *)(out_ptr + col + 4ul) = packed_float4(a1);
    } else {
        const uint col = uint(lane) * 2u;
        float2 acc = float2(0.0f);
        if (valid) {
            for (uint b = 0u; b < p.num_blocks; ++b) {
                if (sums[base_idx + b] > 0.0f) {
                    const float w = metal::precise::exp(maxs[base_idx + b] - gmax);
                    float2 pv = float2(*(device const packed_float2 *)(parts + (base_idx + b) * 64ul + ulong(col)));
                    acc = fma(pv, float2(w), acc);
                }
            }
            acc = be_tq4_h32_f2(acc * inv_sum, lane);
        }
        *(device packed_float2 *)(out_ptr + col) = packed_float2(acc);
    }
}
)MSL";

/* ============================================================================
 * 3. 10M-Token YaRN RoPE Scaling + 3D M-RoPE Axis-0-Once Rotary Magnitude
 * ============================================================================ */

struct BeYarnConfig {
    uint32_t rotary_dim           = 128u;
    double   rope_theta           = 1000000.0;
    double   factor               = 1.0;        /* e.g. 40.0 for 262144 -> 10M tokens */
    uint32_t original_max_pos     = 262144u;
    double   beta_fast            = 32.0;
    double   beta_slow            = 1.0;
    double   mscale               = 0.0;        /* 0.0 = unset */
    double   mscale_all_dim       = 0.0;        /* 0.0 = unset */
    double   explicit_attn_factor = 0.0;        /* > 0.0 overrides computed mscale */
    bool     truncate             = true;       /* floor(low), ceil(high) */
};

static inline double be_yarn_get_mscale(double scale, double mscale) {
    if (scale <= 1.0) return 1.0;
    return 1.0 + 0.1 * mscale * std::log(scale);
}

static inline float be_yarn_rotary_magnitude(const BeYarnConfig &cfg) {
    if (cfg.explicit_attn_factor > 0.0 && std::isfinite(cfg.explicit_attn_factor)) {
        return static_cast<float>(cfg.explicit_attn_factor);
    }
    if (!std::isfinite(cfg.factor) || cfg.factor <= 1.0) return 1.0f;
    double mag = 1.0;
    if (cfg.mscale != 0.0 && cfg.mscale_all_dim != 0.0) {
        mag = be_yarn_get_mscale(cfg.factor, cfg.mscale) /
              be_yarn_get_mscale(cfg.factor, cfg.mscale_all_dim);
    } else if (cfg.mscale != 0.0) {
        mag = be_yarn_get_mscale(cfg.factor, cfg.mscale);
    } else {
        mag = be_yarn_get_mscale(cfg.factor, 1.0);
    }
    return (std::isfinite(mag) && mag > 0.0) ? static_cast<float>(mag) : 1.0f;
}

/* Compute YaRN frequency-interpolated inverse frequencies and attention magnitude.
 * Writes `cfg.rotary_dim / 2` floats to `out_inv_freq` and sets `*out_rotary_magnitude`. */
static inline bool be_yarn_inv_freq(
    const BeYarnConfig &cfg,
    float *out_inv_freq,
    float *out_rotary_magnitude)
{
    if (!out_inv_freq || cfg.rotary_dim < 2u || (cfg.rotary_dim & 1u) != 0u) return false;
    if (!std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 1.0) return false;
    if (!std::isfinite(cfg.factor) || cfg.factor <= 0.0) return false;
    if (cfg.original_max_pos == 0u) return false;
    if (!std::isfinite(cfg.beta_fast) || cfg.beta_fast <= 0.0) return false;
    if (!std::isfinite(cfg.beta_slow) || cfg.beta_slow <= 0.0) return false;

    const uint32_t half = cfg.rotary_dim >> 1u;
    const double inv_dim = 1.0 / static_cast<double>(cfg.rotary_dim);

    if (cfg.factor <= 1.0) {
        for (uint32_t i = 0u; i < half; ++i) {
            out_inv_freq[i] = static_cast<float>(
                std::pow(cfg.rope_theta, -2.0 * static_cast<double>(i) * inv_dim));
        }
        if (out_rotary_magnitude) *out_rotary_magnitude = 1.0f;
        return true;
    }

    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double log_theta = std::log(cfg.rope_theta);
    auto corr_dim = [&](double rotations) -> double {
        return static_cast<double>(cfg.rotary_dim) *
               std::log(static_cast<double>(cfg.original_max_pos) / (rotations * kTwoPi)) /
               (2.0 * log_theta);
    };

    double low  = corr_dim(cfg.beta_fast);
    double high = corr_dim(cfg.beta_slow);
    if (cfg.truncate) {
        low  = std::floor(low);
        high = std::ceil(high);
    }
    low  = std::max(low, 0.0);
    high = std::min(high, static_cast<double>(cfg.rotary_dim - 1u));
    const double width = (low == high) ? 0.001 : (high - low);

    for (uint32_t i = 0u; i < half; ++i) {
        const double base_f = std::pow(cfg.rope_theta, -2.0 * static_cast<double>(i) * inv_dim);
        double ramp = (static_cast<double>(i) - low) / width;
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
        const double extrap = 1.0 - ramp;
        const double scaled = (base_f / cfg.factor) * (1.0 - extrap) + base_f * extrap;
        out_inv_freq[i] = static_cast<float>(scaled);
    }

    const float mag = be_yarn_rotary_magnitude(cfg);
    if (!std::isfinite(mag) || mag <= 0.0f) return false;
    if (out_rotary_magnitude) *out_rotary_magnitude = mag;
    return true;
}

/* For 3D M-RoPE (temporal=0, height=1, width=2), YaRN rotary_magnitude MUST be applied
 * strictly ONCE on axis-0 (never cubed across all 3 passes!). */
static inline float be_yarn_mrope_axis_magnitude(uint32_t axis, float rotary_magnitude) {
    return (axis == 0u) ? rotary_magnitude : 1.0f;
}

/* Reference 3D M-RoPE single-head rotation with YaRN rotary_magnitude applied once on axis-0.
 * `section_halfs[3]` sums to `rotary_dim / 2`, `positions[3]` holds (t, h, w). */
static inline void be_yarn_mrope_3d_rotate_f32(
    float *vec,
    uint32_t rotary_dim,
    const float *inv_freq,
    const uint32_t section_halfs[3],
    const int32_t positions[3],
    float rotary_magnitude)
{
    const uint32_t half = rotary_dim >> 1u;
    uint32_t off = 0u;
    for (uint32_t axis = 0u; axis < 3u; ++axis) {
        const uint32_t seg = std::min(section_halfs[axis], half - off);
        const float mag = be_yarn_mrope_axis_magnitude(axis, rotary_magnitude);
        const double pos = static_cast<double>(positions[axis]);
        for (uint32_t j = 0u; j < seg; ++j) {
            const uint32_t idx = off + j;
            const double ang = pos * static_cast<double>(inv_freq[idx]);
            const float c = static_cast<float>(std::cos(ang)) * mag;
            const float s = static_cast<float>(std::sin(ang)) * mag;
            const float x0 = vec[idx];
            const float x1 = vec[idx + half];
            vec[idx]        = x0 * c - x1 * s;
            vec[idx + half] = x0 * s + x1 * c;
        }
        /* For axis > 0, pairs belonging to axis-0 already carry `rotary_magnitude`;
         * for axis-1/2 slices, apply `rotary_magnitude` once (via axis-0 pass or full-head norm). */
        if (axis > 0u && rotary_magnitude != 1.0f) {
            for (uint32_t j = 0u; j < seg; ++j) {
                const uint32_t idx = off + j;
                vec[idx]        *= rotary_magnitude;
                vec[idx + half] *= rotary_magnitude;
            }
        }
        off += seg;
    }
}

/* ============================================================================
 * 4. O(1) Online Hybrid Recurrent Checkpoint Thinning (10M-Token Safe)
 * ============================================================================ */

struct BeHybridCheckpointThinPlan {
    uint64_t sparse_grid     = 512ULL;
    uint64_t dense_tail      = 256ULL;
    uint64_t prefill_chunk   = 2048ULL;
    uint64_t anchor          = 0ULL; /* 0 = use planned_end */
    size_t   max_checkpoints = BE_HYBRID_MAX_CHECKPOINTS;
    uint64_t pinned[4]       = {0ULL, 0ULL, 0ULL, 0ULL};
    size_t   pinned_len      = 0u;

    void add_pinned(uint64_t pos) {
        if (pos == 0ULL || is_pinned(pos) || pinned_len >= 4u) return;
        pinned[pinned_len++] = pos;
    }

    bool is_pinned(uint64_t pos) const {
        if (pos == 0ULL) return false;
        for (size_t i = 0u; i < pinned_len; ++i) {
            if (pinned[i] == pos) return true;
        }
        return false;
    }

    /* Align interior periodic stride to prefill chunk boundaries [512..4096] for >=16K prefills. */
    uint64_t aligned_stride(uint64_t config_grid, uint64_t planned_end) const {
        if (config_grid == 0ULL || planned_end < BE_HYBRID_LONG_CTX_MIN_TOKENS || prefill_chunk == 0ULL) {
            return config_grid;
        }
        uint64_t clamped = prefill_chunk;
        if (clamped < 512ULL) clamped = 512ULL;
        if (clamped > 4096ULL) clamped = 4096ULL;
        const uint64_t target = std::max(clamped, config_grid);
        return ((target + config_grid - 1ULL) / config_grid) * config_grid;
    }

    uint64_t effective_sparse(uint64_t end) const {
        if (end >= BE_HYBRID_LONG_CTX_MIN_TOKENS && prefill_chunk > 0ULL && sparse_grid > 0ULL) {
            return aligned_stride(sparse_grid, end);
        }
        return sparse_grid;
    }

    /* Fine-grid checkpointing is restricted STRICTLY to `dense_tail` (never newest quarter!),
     * eliminating O(N) sink buffer accumulation during multi-million-token hybrid prefills. */
    bool in_dense_tail(uint64_t cur_pos, uint64_t chunk_tokens, uint64_t planned_end) const {
        return (cur_pos + chunk_tokens + dense_tail) >= planned_end;
    }

    uint64_t effective_grid(uint64_t config_grid, uint64_t cur_pos, uint64_t chunk_tokens, uint64_t planned_end) const {
        return in_dense_tail(cur_pos, chunk_tokens, planned_end)
            ? config_grid
            : aligned_stride(config_grid, planned_end);
    }

    bool keeps(uint64_t pos, uint64_t end, const uint64_t *extra_pinned = nullptr, size_t n_extra = 0u) const {
        if (is_pinned(pos)) return true;
        if (pos > 0ULL && extra_pinned) {
            for (size_t i = 0u; i < n_extra; ++i) {
                if (extra_pinned[i] == pos) return true;
            }
        }
        if (pos + dense_tail >= end) return true;
        if (end < BE_HYBRID_LONG_CTX_MIN_TOKENS) {
            return sparse_grid > 0ULL && (pos % sparse_grid) == 0ULL;
        }
        const uint64_t stride = effective_sparse(end);
        if (stride == 0ULL) return false;
        if (pos == stride) return true; /* Earliest anchor boundary */
        const uint64_t newest_quarter = end - (end / 4ULL);
        if (pos >= newest_quarter && (pos % stride) == 0ULL) return true;

        /* Exponential history ladder rungs: {1, 2, 4, 8, 16, 32} strides back from anchor. */
        const uint64_t anc = (anchor > 0ULL && anchor <= end) ? anchor : end;
        static const uint64_t kRungs[6] = {1ULL, 2ULL, 4ULL, 8ULL, 16ULL, 32ULL};
        for (size_t r = 0u; r < 6u; ++r) {
            const uint64_t dist = kRungs[r] * stride;
            if (anc > dist) {
                const uint64_t rung_pos = ((anc - dist) / stride) * stride;
                if (rung_pos > 0ULL && pos == rung_pos) return true;
            }
        }
        return false;
    }

    std::vector<uint64_t> thin_positions(
        const std::vector<uint64_t> &positions,
        uint64_t end,
        const uint64_t *extra_pinned = nullptr,
        size_t n_extra = 0u,
        size_t cap_override = 0u) const
    {
        const size_t max_keep = (cap_override > 0u) ? cap_override : max_checkpoints;
        if (positions.empty() || max_keep == 0u) return {};

        std::vector<uint64_t> sorted = positions;
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        if (sorted.size() <= max_keep) return sorted;

        auto is_must_keep = [&](uint64_t p) -> bool {
            if (is_pinned(p)) return true;
            if (p > 0ULL && extra_pinned) {
                for (size_t i = 0u; i < n_extra; ++i) {
                    if (extra_pinned[i] == p) return true;
                }
            }
            return false;
        };

        std::vector<uint64_t> kept;
        kept.reserve(max_keep);
        std::vector<uint64_t> interior;
        std::vector<uint64_t> tail;
        const uint64_t newest_quarter = end - (end / 4ULL);

        for (size_t i = 0u; i < sorted.size(); ++i) {
            const uint64_t p = sorted[i];
            if (i == 0u || is_must_keep(p)) {
                kept.push_back(p);
            } else if (p >= newest_quarter) {
                tail.push_back(p);
            } else {
                interior.push_back(p);
            }
        }

        if (kept.size() >= max_keep) {
            std::sort(kept.begin(), kept.end());
            kept.erase(std::unique(kept.begin(), kept.end()), kept.end());
            return kept;
        }

        const size_t budget = max_keep - kept.size();
        const size_t interior_reserve = interior.empty()
            ? 0u
            : std::min(interior.size(), std::max<size_t>(1u, budget / 4u));
        const size_t tail_cap = budget - interior_reserve;

        if (tail.size() <= tail_cap) {
            kept.insert(kept.end(), tail.begin(), tail.end());
        } else if (tail_cap > 0u) {
            size_t dense_start = tail.size();
            for (size_t i = 0u; i < tail.size(); ++i) {
                if (tail[i] + dense_tail >= end) { dense_start = i; break; }
            }
            const size_t dense_cnt = tail.size() - dense_start;
            const size_t dense_take = std::min(dense_cnt, tail_cap);
            for (size_t i = tail.size() - dense_take; i < tail.size(); ++i) {
                kept.push_back(tail[i]);
            }
            const size_t rem = tail_cap - dense_take;
            if (rem > 0u && dense_start > 0u) {
                if (dense_start <= rem) {
                    for (size_t i = 0u; i < dense_start; ++i) kept.push_back(tail[i]);
                } else {
                    for (size_t i = 0u; i < rem; ++i) {
                        const size_t pick = (dense_start - 1u) - (i * (dense_start - 1u)) / rem;
                        kept.push_back(tail[pick]);
                    }
                }
            }
        }

        const size_t rem_interior = (max_keep > kept.size()) ? (max_keep - kept.size()) : 0u;
        if (rem_interior > 0u && !interior.empty()) {
            if (interior.size() <= rem_interior) {
                kept.insert(kept.end(), interior.begin(), interior.end());
            } else {
                const size_t denom = (rem_interior > 1u) ? (rem_interior - 1u) : 1u;
                for (size_t i = 0u; i < rem_interior; ++i) {
                    const size_t pick = (i * (interior.size() - 1u)) / denom;
                    kept.push_back(interior[pick]);
                }
            }
        }

        std::sort(kept.begin(), kept.end());
        kept.erase(std::unique(kept.begin(), kept.end()), kept.end());
        return kept;
    }

    /* Online checkpoint retirement: keeps live GPU checkpoints strictly O(1) bounded
     * (<= 2 * max_checkpoints) throughout 10M+ token hybrid prefills! */
    void retire(
        std::vector<uint64_t> &live_positions,
        uint64_t new_pos,
        uint64_t planned_end,
        bool is_last,
        const uint64_t *extra_pinned = nullptr,
        size_t n_extra = 0u) const
    {
        if (new_pos > 0ULL && keeps(new_pos, planned_end, extra_pinned, n_extra)) {
            live_positions.push_back(new_pos);
        }
        if (is_last) {
            if (planned_end >= BE_HYBRID_LONG_CTX_MIN_TOKENS && live_positions.size() > max_checkpoints) {
                live_positions = thin_positions(live_positions, planned_end, extra_pinned, n_extra, max_checkpoints);
            }
        } else if (planned_end >= BE_HYBRID_LONG_CTX_MIN_TOKENS && live_positions.size() > max_checkpoints * 2u) {
            live_positions = thin_positions(live_positions, planned_end, extra_pinned, n_extra, max_checkpoints);
        }
    }
};

/* ============================================================================
 * 5. Metal Pipeline Wrapper + CPU FP64 Reference Helpers + Live GPU Self-Test
 * ============================================================================ */

struct MetalLongCtxTq4Engine {
    id<MTLComputePipelineState> p_deq_tq4_pair_bf16 = nil;
    id<MTLComputePipelineState> p_deq_tq4_pair_f16  = nil;
    id<MTLComputePipelineState> p_sdpa_tq4_part     = nil;
    id<MTLComputePipelineState> p_sdpa_tq4_merge    = nil;

    bool init(id<MTLDevice> dev) {
        if (!dev) return false;
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalLongCtxTq4MSL]
                                               options:opts
                                                 error:&err];
        if (!lib) {
            fprintf(stderr, "kMetalLongCtxTq4MSL compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char *nm) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing longctx TQ4 fn: %s\n", nm); return nil; }
            NSError *pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) {
                fprintf(stderr, "PSO error for %s: %s\n", nm,
                        pe ? [[pe localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };
        p_deq_tq4_pair_bf16 = mk("be_m_kv_dequant_tq4_pair_bf16");
        p_deq_tq4_pair_f16  = mk("be_m_kv_dequant_tq4_pair_f16");
        p_sdpa_tq4_part     = mk("be_m_sdpa_tq4_contig_part");
        p_sdpa_tq4_merge    = mk("be_m_sdpa_tq4_contig_merge");
        return (p_deq_tq4_pair_bf16 && p_deq_tq4_pair_f16 && p_sdpa_tq4_part && p_sdpa_tq4_merge);
    }
};

/* Exact FP64 orthonormal FWHT-32 on 32 doubles in-place. */
static inline void be_tq4_fwht32_f64(double *v) {
    for (uint32_t step = 1u; step < 32u; step <<= 1u) {
        for (uint32_t i = 0u; i < 32u; i += (step << 1u)) {
            for (uint32_t j = 0u; j < step; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + step];
                v[i + j]        = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const double inv_s32 = 1.0 / std::sqrt(32.0);
    for (uint32_t i = 0u; i < 32u; ++i) v[i] *= inv_s32;
}

/* Host TQ4 quantizer (H32 forward + 4-bit affine per 32-elem group). */
static inline void be_tq4_quantize_row_cpu(const float *src, uint32_t dim, uint8_t *dst_row) {
    const uint32_t groups = dim >> 5u;
    const uint32_t code_bytes = dim >> 1u;
    std::memset(dst_row, 0, static_cast<size_t>(be_tq4_row_bytes(dim)));
    for (uint32_t g = 0u; g < groups; ++g) {
        double rot[32];
        for (uint32_t j = 0u; j < 32u; ++j) rot[j] = static_cast<double>(src[g * 32u + j]);
        be_tq4_fwht32_f64(rot);
        double mn = rot[0], mx = rot[0];
        for (uint32_t j = 1u; j < 32u; ++j) {
            if (rot[j] < mn) mn = rot[j];
            if (rot[j] > mx) mx = rot[j];
        }
        const float scale = (mx > mn) ? static_cast<float>((mx - mn) / 15.0) : 0.0f;
        const float bias  = static_cast<float>(mn);
        const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            int q = (scale > 0.0f) ? static_cast<int>(std::lrint((static_cast<float>(rot[j]) - bias) * inv_s)) : 0;
            if (q < 0) q = 0;
            if (q > 15) q = 15;
            dst_row[g * 16u + (j >> 1u)] |= static_cast<uint8_t>((q & 15) << ((j & 1u) * 4u));
        }
        std::memcpy(dst_row + code_bytes + g * 8u,      &scale, 4u);
        std::memcpy(dst_row + code_bytes + g * 8u + 4u, &bias,  4u);
    }
}

/* Exact FP64 host TQ4 dequantizer (4-bit affine unpack + inverse H32). */
static inline void be_tq4_dequantize_row_f64(const uint8_t *src_row, uint32_t dim, double *dst) {
    const uint32_t groups = dim >> 5u;
    const uint32_t code_bytes = dim >> 1u;
    for (uint32_t g = 0u; g < groups; ++g) {
        float scale = 0.0f, bias = 0.0f;
        std::memcpy(&scale, src_row + code_bytes + g * 8u,      4u);
        std::memcpy(&bias,  src_row + code_bytes + g * 8u + 4u, 4u);
        double buf[32];
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t code = (static_cast<uint32_t>(src_row[g * 16u + (j >> 1u)]) >> ((j & 1u) * 4u)) & 0xFu;
            buf[j] = static_cast<double>(code) * static_cast<double>(scale) + static_cast<double>(bias);
        }
        be_tq4_fwht32_f64(buf);
        for (uint32_t j = 0u; j < 32u; ++j) dst[g * 32u + j] = buf[j];
    }
}

static inline float be_tq4_bf16_u16_to_f32(uint16_t u) {
    const uint32_t bits = static_cast<uint32_t>(u) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

static inline float be_tq4_f16_u16_to_f32(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            float v = static_cast<float>(m) * (1.0f / 16777216.0f);
            return (s != 0u) ? -v : v;
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

/* Standalone host C++17 + Metal GPU self-test verifying:
 *   1. `be_m_kv_dequant_tq4_pair_{bf16,f16}` exact vs FP64 reference across D={64,128,256}, kv_len=137
 *   2. `be_m_sdpa_tq4_contig_{part,merge}` exact vs FP64 reference at D={128,256}, S=137 & S=16384
 *      + split-K cap <= 256 verified at S=1,048,576 & S=10,485,760
 *      + live GPU timing vs strided TQ4 baseline at S=16384 & S=65536
 *   3. 10M YaRN `be_yarn_inv_freq` + 3D M-RoPE axis-0-once magnitude verification
 *   4. `BeHybridCheckpointThinPlan` O(1) live checkpoint bound up to 10,000,000 tokens
 * Returns true if ALL gates pass. */
static inline bool be_longctx_tq4_selftest(id<MTLDevice> dev, id<MTLCommandQueue> queue) {
    if (!dev || !queue) return false;

    MetalLongCtxTq4Engine eng;
    if (!eng.init(dev)) {
        fprintf(stderr, "[longctx_tq4] FAIL: engine init failed\n");
        return false;
    }

    auto lcg_f32 = [](uint64_t &st) -> float {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t v = static_cast<int32_t>((st >> 33u) & 0x7FFFFFFFu);
        return (static_cast<float>(v) / 1073741824.0f - 1.0f) * 1.25f;
    };

    /* --- Test 1: Single-launch H32 inverse pair dequantizer (BF16 & F16) across D={64,128,256}, odd kv_len=137 --- */
    const uint32_t test_dims[3] = {64u, 128u, 256u};
    const uint32_t kv_len_odd = 137u;
    const uint32_t kv_heads_t1 = 3u;
    uint64_t rng = 0x16B00001ULL;

    for (uint32_t d_idx = 0u; d_idx < 3u; ++d_idx) {
        const uint32_t D = test_dims[d_idx];
        const uint64_t row_b = be_tq4_row_bytes(D);
        const uint64_t hs = static_cast<uint64_t>(kv_len_odd) * row_b;
        const size_t tq_bytes = static_cast<size_t>(kv_heads_t1) * static_cast<size_t>(hs);
        const size_t elems = static_cast<size_t>(kv_heads_t1) * kv_len_odd * D;

        id<MTLBuffer> b_ksrc = [dev newBufferWithLength:tq_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vsrc = [dev newBufferWithLength:tq_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_kbf  = [dev newBufferWithLength:elems * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vbf  = [dev newBufferWithLength:elems * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_kf16 = [dev newBufferWithLength:elems * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vf16 = [dev newBufferWithLength:elems * 2u options:MTLResourceStorageModeShared];

        uint8_t *kp = static_cast<uint8_t *>([b_ksrc contents]);
        uint8_t *vp = static_cast<uint8_t *>([b_vsrc contents]);
        std::vector<float> tmp(D);
        std::vector<double> k_ref(elems), v_ref(elems);

        for (uint32_t h = 0u; h < kv_heads_t1; ++h) {
            for (uint32_t t = 0u; t < kv_len_odd; ++t) {
                for (uint32_t j = 0u; j < D; ++j) tmp[j] = lcg_f32(rng);
                uint8_t *kr = kp + h * hs + t * row_b;
                be_tq4_quantize_row_cpu(tmp.data(), D, kr);
                be_tq4_dequantize_row_f64(kr, D, k_ref.data() + (static_cast<size_t>(h) * kv_len_odd + t) * D);

                for (uint32_t j = 0u; j < D; ++j) tmp[j] = lcg_f32(rng);
                uint8_t *vr = vp + h * hs + t * row_b;
                be_tq4_quantize_row_cpu(tmp.data(), D, vr);
                be_tq4_dequantize_row_f64(vr, D, v_ref.data() + (static_cast<size_t>(h) * kv_len_odd + t) * D);
            }
        }

        BeTq4DequantParams dp = {hs, row_b, hs, row_b, kv_heads_t1, kv_len_odd, D, 0u};
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng.p_deq_tq4_pair_bf16];
        [enc setBuffer:b_ksrc offset:0 atIndex:0];
        [enc setBuffer:b_vsrc offset:0 atIndex:1];
        [enc setBuffer:b_kbf  offset:0 atIndex:2];
        [enc setBuffer:b_vbf  offset:0 atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kv_len_odd, 2u * kv_heads_t1, 1)
            threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];

        [enc setComputePipelineState:eng.p_deq_tq4_pair_f16];
        [enc setBuffer:b_ksrc offset:0 atIndex:0];
        [enc setBuffer:b_vsrc offset:0 atIndex:1];
        [enc setBuffer:b_kf16 offset:0 atIndex:2];
        [enc setBuffer:b_vf16 offset:0 atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kv_len_odd, 2u * kv_heads_t1, 1)
            threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const uint16_t *kbf_p  = static_cast<const uint16_t *>([b_kbf contents]);
        const uint16_t *vbf_p  = static_cast<const uint16_t *>([b_vbf contents]);
        const uint16_t *kf16_p = static_cast<const uint16_t *>([b_kf16 contents]);
        const uint16_t *vf16_p = static_cast<const uint16_t *>([b_vf16 contents]);
        double max_bf = 0.0, max_f16 = 0.0;
        for (size_t i = 0u; i < elems; ++i) {
            max_bf  = std::max(max_bf,  std::fabs(static_cast<double>(be_tq4_bf16_u16_to_f32(kbf_p[i])) - k_ref[i]));
            max_bf  = std::max(max_bf,  std::fabs(static_cast<double>(be_tq4_bf16_u16_to_f32(vbf_p[i])) - v_ref[i]));
            max_f16 = std::max(max_f16, std::fabs(static_cast<double>(be_tq4_f16_u16_to_f32(kf16_p[i])) - k_ref[i]));
            max_f16 = std::max(max_f16, std::fabs(static_cast<double>(be_tq4_f16_u16_to_f32(vf16_p[i])) - v_ref[i]));
        }
        printf("[longctx_tq4] dequant_tq4_pair D=%3u kv_len=%u: bf16_max_err=%.6f f16_max_err=%.6f\n",
               D, kv_len_odd, max_bf, max_f16);
        if (!(max_bf < 0.02 && max_f16 < 0.004)) {
            fprintf(stderr, "[longctx_tq4] FAIL: dequant error too large at D=%u\n", D);
            return false;
        }
    }

    /* --- Test 2: Contiguous TQ4 SDPA parity vs exact FP64 reference (D=128 & D=256, S=137 & S=16384) --- */
    auto run_sdpa_parity = [&](uint32_t D, uint32_t S, uint32_t q_heads, uint32_t kv_heads) -> bool {
        const uint64_t row_b = be_tq4_row_bytes(D);
        const uint64_t hs = static_cast<uint64_t>(S) * row_b;
        uint32_t n_blocks = 1u, kpb = S;
        be_tq4_splitk_plan(S, q_heads, &n_blocks, &kpb);

        id<MTLBuffer> b_q = [dev newBufferWithLength:static_cast<size_t>(q_heads) * D * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k = [dev newBufferWithLength:static_cast<size_t>(kv_heads) * hs options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v = [dev newBufferWithLength:static_cast<size_t>(kv_heads) * hs options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_parts = [dev newBufferWithLength:static_cast<size_t>(q_heads) * n_blocks * D * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sums  = [dev newBufferWithLength:static_cast<size_t>(q_heads) * n_blocks * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_maxs  = [dev newBufferWithLength:static_cast<size_t>(q_heads) * n_blocks * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out   = [dev newBufferWithLength:static_cast<size_t>(q_heads) * D * 4u options:MTLResourceStorageModeShared];

        float *qp = static_cast<float *>([b_q contents]);
        uint8_t *kp = static_cast<uint8_t *>([b_k contents]);
        uint8_t *vp = static_cast<uint8_t *>([b_v contents]);
        for (uint32_t i = 0u; i < q_heads * D; ++i) qp[i] = lcg_f32(rng) * 0.5f;

        std::vector<float> tmp(D);
        std::vector<double> kd(static_cast<size_t>(kv_heads) * S * D);
        std::vector<double> vd(static_cast<size_t>(kv_heads) * S * D);
        for (uint32_t h = 0u; h < kv_heads; ++h) {
            for (uint32_t t = 0u; t < S; ++t) {
                for (uint32_t j = 0u; j < D; ++j) tmp[j] = lcg_f32(rng) * 0.5f;
                be_tq4_quantize_row_cpu(tmp.data(), D, kp + h * hs + t * row_b);
                be_tq4_dequantize_row_f64(kp + h * hs + t * row_b, D, kd.data() + (static_cast<size_t>(h) * S + t) * D);

                for (uint32_t j = 0u; j < D; ++j) tmp[j] = lcg_f32(rng) * 0.5f;
                be_tq4_quantize_row_cpu(tmp.data(), D, vp + h * hs + t * row_b);
                be_tq4_dequantize_row_f64(vp + h * hs + t * row_b, D, vd.data() + (static_cast<size_t>(h) * S + t) * D);
            }
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        BeTq4SdpaParams sp = {
            hs, row_b, hs, row_b, q_heads, kv_heads, 1u, S, D, n_blocks, kpb,
            1u, 0u, S - 1u, scale, 0.0f
        };
        const uint32_t gqa = q_heads / kv_heads;
        const uint32_t tiles_per_kv = (gqa + 3u) >> 2u;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng.p_sdpa_tq4_part];
        [enc setBuffer:b_q offset:0 atIndex:0];
        [enc setBuffer:b_k offset:0 atIndex:1];
        [enc setBuffer:b_v offset:0 atIndex:2];
        [enc setBuffer:b_parts offset:0 atIndex:3];
        [enc setBuffer:b_sums offset:0 atIndex:4];
        [enc setBuffer:b_maxs offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads * tiles_per_kv, n_blocks, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:eng.p_sdpa_tq4_merge];
        [enc setBuffer:b_parts offset:0 atIndex:0];
        [enc setBuffer:b_sums offset:0 atIndex:1];
        [enc setBuffer:b_maxs offset:0 atIndex:2];
        [enc setBuffer:b_out offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(q_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const float *got = static_cast<const float *>([b_out contents]);
        double max_abs = 0.0;
        std::vector<double> scores(S);
        std::vector<double> ref_o(D);
        for (uint32_t h = 0u; h < q_heads; ++h) {
            const uint32_t kh = h / gqa;
            double m = -1e300;
            for (uint32_t t = 0u; t < S; ++t) {
                double dot_v = 0.0;
                const double *kr = kd.data() + (static_cast<size_t>(kh) * S + t) * D;
                for (uint32_t j = 0u; j < D; ++j) dot_v += static_cast<double>(qp[h * D + j]) * kr[j];
                scores[t] = dot_v * static_cast<double>(scale);
                if (scores[t] > m) m = scores[t];
            }
            double denom = 0.0;
            std::fill(ref_o.begin(), ref_o.end(), 0.0);
            for (uint32_t t = 0u; t < S; ++t) {
                const double w = std::exp(scores[t] - m);
                denom += w;
                const double *vr = vd.data() + (static_cast<size_t>(kh) * S + t) * D;
                for (uint32_t j = 0u; j < D; ++j) ref_o[j] += w * vr[j];
            }
            for (uint32_t j = 0u; j < D; ++j) {
                const double e = std::fabs(static_cast<double>(got[h * D + j]) - ref_o[j] / denom);
                if (e > max_abs) max_abs = e;
            }
        }
        printf("[longctx_tq4] sdpa_tq4_contig D=%3u S=%5u blocks=%3u kpb=%3u: max_abs_err=%.3e\n",
               D, S, n_blocks, kpb, max_abs);
        return max_abs < 5e-5;
    };

    if (!run_sdpa_parity(64u,  137u,   8u, 2u)) return false;
    if (!run_sdpa_parity(128u, 137u,   8u, 2u)) return false;
    if (!run_sdpa_parity(256u, 137u,   8u, 2u)) return false;
    if (!run_sdpa_parity(128u, 16384u, 4u, 1u)) return false;
    if (!run_sdpa_parity(256u, 16384u, 4u, 1u)) return false;

    /* --- Test 2b: Verify >16K split-K block cap <= 256 at S=1,048,576 and S=10,485,760 --- */
    uint32_t nb_1m = 0u, kpb_1m = 0u, nb_10m = 0u, kpb_10m = 0u;
    be_tq4_splitk_plan(1048576u,  32u, &nb_1m,  &kpb_1m);
    be_tq4_splitk_plan(10485760u, 32u, &nb_10m, &kpb_10m);
    printf("[longctx_tq4] splitk_cap S=1M: blocks=%u kpb=%u | S=10M: blocks=%u kpb=%u\n",
           nb_1m, kpb_1m, nb_10m, kpb_10m);
    if (nb_1m == 0u || nb_1m > BE_TQ4_SPLITK_MAX_BLOCKS || static_cast<uint64_t>(nb_1m) * kpb_1m < 1048576ULL ||
        nb_10m == 0u || nb_10m > BE_TQ4_SPLITK_MAX_BLOCKS || static_cast<uint64_t>(nb_10m) * kpb_10m < 10485760ULL) {
        fprintf(stderr, "[longctx_tq4] FAIL: split-K cap check failed\n");
        return false;
    }

    /* --- Test 2c: Live GPU A/B timing: contiguous stride-1 TQ4 vs legacy strided TQ4 at S=16384 & S=65536 --- */
    static const char *kStridedRefMSL = R"MSL(
    #include <metal_stdlib>
    using namespace metal;
    struct BeTq4SdpaP {
        ulong k_head_stride, k_seq_stride, v_head_stride, v_seq_stride;
        uint q_heads, kv_heads, q_len, kv_len, dim, num_blocks, keys_per_block, causal, window, query_start;
        float scale, softcap;
    };
    inline float4 strided_tq4_4(device const uchar *row, uint col, uint code_bytes) {
        device const float *meta = (device const float *)(row + code_bytes + (col >> 5u) * 8u);
        const float s = meta[0], b = meta[1];
        float4 r;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint bit = (col + j) * 4u;
            uint code = (uint(row[bit >> 3u]) >> (bit & 7u)) & 15u;
            r[j] = float(code) * s + b;
        }
        return r;
    }
    kernel void be_bench_sdpa_tq4_strided_part(
        device const float *queries [[buffer(0)]], device const uchar *keys [[buffer(1)]],
        device const uchar *values [[buffer(2)]], device float *parts [[buffer(3)]],
        device float *sums [[buffer(4)]], device float *maxs [[buffer(5)]],
        constant BeTq4SdpaP &p [[buffer(6)]], uint3 g [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]])
    {
        const uint gqa = p.q_heads / p.kv_heads;
        const uint tiles = (gqa + 3u) >> 2u;
        const uint kv_h = g.x / tiles, h_in_g = (g.x % tiles) * 4u + uint(sg), block = g.y, q_row = g.z;
        if (kv_h >= p.kv_heads || h_in_g >= gqa || block >= p.num_blocks || q_row >= p.q_len) return;
        const uint head = kv_h * gqa + h_in_g;
        const uint col = uint(lane) * 4u, code_bytes = p.dim >> 1u;
        float4 qv = float4(*(device const packed_float4 *)(queries + (ulong(q_row) * p.q_heads + head) * p.dim + col)) * p.scale;
        device const uchar *kh = keys + ulong(kv_h) * p.k_head_stride;
        device const uchar *vh = values + ulong(kv_h) * p.v_head_stride;
        float maximum = -INFINITY, sum = 0.0f;
        float4 ov = float4(0.0f);
        for (uint t = block; t < p.kv_len; t += p.num_blocks) {
            float4 kv = strided_tq4_4(kh + ulong(t) * p.k_seq_stride, col, code_bytes);
            float s0 = simd_sum(dot(qv, kv));
            float4 vv = strided_tq4_4(vh + ulong(t) * p.v_seq_stride, col, code_bytes);
            float nm = max(maximum, s0);
            float al = (maximum > -INFINITY) ? exp(maximum - nm) : 0.0f;
            float w0 = exp(s0 - nm);
            ov = fma(vv, float4(w0), ov * al);
            sum = fma(sum, al, w0);
            maximum = nm;
        }
        const ulong oi = (ulong(q_row) * p.q_heads + head) * p.num_blocks + block;
        *(device packed_float4 *)(parts + oi * 128ul + col) = packed_float4(ov);
        if (lane == 0) { sums[oi] = sum; maxs[oi] = maximum; }
    }
    )MSL";

    NSError *berr = nil;
    id<MTLLibrary> blib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kStridedRefMSL]
                                            options:[[MTLCompileOptions alloc] init]
                                              error:&berr];
    id<MTLComputePipelineState> p_strided = blib
        ? [dev newComputePipelineStateWithFunction:[blib newFunctionWithName:@"be_bench_sdpa_tq4_strided_part"] error:nil]
        : nil;

    if (p_strided) {
        const uint32_t bench_lens[2] = {16384u, 65536u};
        const uint32_t D = 128u, qh = 32u, kvh = 4u;
        const uint64_t row_b = be_tq4_row_bytes(D);
        for (uint32_t li = 0u; li < 2u; ++li) {
            const uint32_t S = bench_lens[li];
            const uint64_t hs = static_cast<uint64_t>(S) * row_b;
            uint32_t n_blocks = 0u, kpb = 0u;
            be_tq4_splitk_plan(S, qh, &n_blocks, &kpb);

            id<MTLBuffer> b_q = [dev newBufferWithLength:static_cast<size_t>(qh) * D * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_k = [dev newBufferWithLength:static_cast<size_t>(kvh) * hs options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_v = [dev newBufferWithLength:static_cast<size_t>(kvh) * hs options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_parts = [dev newBufferWithLength:static_cast<size_t>(qh) * n_blocks * D * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sums  = [dev newBufferWithLength:static_cast<size_t>(qh) * n_blocks * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_maxs  = [dev newBufferWithLength:static_cast<size_t>(qh) * n_blocks * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out   = [dev newBufferWithLength:static_cast<size_t>(qh) * D * 4u options:MTLResourceStorageModeShared];
            float *bqp = static_cast<float *>([b_q contents]);
            for (uint32_t i = 0u; i < qh * D; ++i) bqp[i] = 0.25f * std::sin(static_cast<float>(i) * 0.13f);
            std::vector<uint8_t> sample_row(static_cast<size_t>(row_b));
            std::vector<float> sample_f(D);
            for (uint32_t j = 0u; j < D; ++j) sample_f[j] = 0.5f * std::cos(static_cast<float>(j) * 0.17f);
            be_tq4_quantize_row_cpu(sample_f.data(), D, sample_row.data());
            uint8_t *bkp = static_cast<uint8_t *>([b_k contents]);
            uint8_t *bvp = static_cast<uint8_t *>([b_v contents]);
            for (uint32_t h = 0u; h < kvh; ++h) {
                for (uint32_t t = 0u; t < S; ++t) {
                    std::memcpy(bkp + h * hs + t * row_b, sample_row.data(), static_cast<size_t>(row_b));
                    std::memcpy(bvp + h * hs + t * row_b, sample_row.data(), static_cast<size_t>(row_b));
                }
            }

            BeTq4SdpaParams sp = {
                hs, row_b, hs, row_b, qh, kvh, 1u, S, D, n_blocks, kpb,
                1u, 0u, S - 1u, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f
            };
            const uint32_t tiles = ((qh / kvh) + 3u) >> 2u;

            auto time_variant = [&](id<MTLComputePipelineState> p_part) -> double {
                const int kBatch = 8;
                /* Warm GPU clocks to steady P-state */
                for (int w = 0; w < 3; ++w) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int r = 0; r < kBatch; ++r) {
                        [enc setComputePipelineState:p_part];
                        [enc setBuffer:b_q offset:0 atIndex:0];
                        [enc setBuffer:b_k offset:0 atIndex:1];
                        [enc setBuffer:b_v offset:0 atIndex:2];
                        [enc setBuffer:b_parts offset:0 atIndex:3];
                        [enc setBuffer:b_sums offset:0 atIndex:4];
                        [enc setBuffer:b_maxs offset:0 atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(kvh * tiles, n_blocks, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:eng.p_sdpa_tq4_merge];
                        [enc setBuffer:b_parts offset:0 atIndex:0];
                        [enc setBuffer:b_sums offset:0 atIndex:1];
                        [enc setBuffer:b_maxs offset:0 atIndex:2];
                        [enc setBuffer:b_out offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(qh, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                std::vector<double> samples;
                for (int it = 0; it < 5; ++it) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int r = 0; r < kBatch; ++r) {
                        [enc setComputePipelineState:p_part];
                        [enc setBuffer:b_q offset:0 atIndex:0];
                        [enc setBuffer:b_k offset:0 atIndex:1];
                        [enc setBuffer:b_v offset:0 atIndex:2];
                        [enc setBuffer:b_parts offset:0 atIndex:3];
                        [enc setBuffer:b_sums offset:0 atIndex:4];
                        [enc setBuffer:b_maxs offset:0 atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(kvh * tiles, n_blocks, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:eng.p_sdpa_tq4_merge];
                        [enc setBuffer:b_parts offset:0 atIndex:0];
                        [enc setBuffer:b_sums offset:0 atIndex:1];
                        [enc setBuffer:b_maxs offset:0 atIndex:2];
                        [enc setBuffer:b_out offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(qh, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const double dt_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / static_cast<double>(kBatch);
                    if (dt_ms > 0.0) samples.push_back(dt_ms);
                }
                if (samples.empty()) return 0.0;
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2u];
            };

            /* Palindromic ABBA order */
            const double t_str1 = time_variant(p_strided);
            const double t_con1 = time_variant(eng.p_sdpa_tq4_part);
            const double t_con2 = time_variant(eng.p_sdpa_tq4_part);
            const double t_str2 = time_variant(p_strided);
            const double t_str = 0.5 * (t_str1 + t_str2);
            const double t_con = 0.5 * (t_con1 + t_con2);
            const double pct = (t_con > 0.0) ? ((t_str / t_con - 1.0) * 100.0) : 0.0;
            printf("[longctx_tq4] GPU ABBA S=%5u (D=128 qh=32 kvh=4 blocks=%u): strided=%.3f ms contig=%.3f ms (speedup=%.2fx, %+.1f%%)\n",
                   S, n_blocks, t_str, t_con, (t_con > 0.0) ? (t_str / t_con) : 0.0, pct);
        }
    }

    /* --- Test 3: 10M YaRN inv_freq + 3D M-RoPE axis-0-once magnitude check --- */
    {
        BeYarnConfig yc;
        yc.rotary_dim = 128u;
        yc.rope_theta = 10000000.0;
        yc.factor = 40.0; /* 262,144 * 40 = 10,485,760 tokens (10M) */
        yc.original_max_pos = 262144u;
        yc.beta_fast = 32.0;
        yc.beta_slow = 1.0;
        std::vector<float> inv_f(64u, 0.0f);
        float mag = 0.0f;
        if (!be_yarn_inv_freq(yc, inv_f.data(), &mag)) return false;
        const float expected_mag = static_cast<float>(1.0 + 0.1 * std::log(40.0));
        if (std::fabs(mag - expected_mag) > 1e-5f) return false;
        if (be_yarn_mrope_axis_magnitude(0u, mag) != mag ||
            be_yarn_mrope_axis_magnitude(1u, mag) != 1.0f ||
            be_yarn_mrope_axis_magnitude(2u, mag) != 1.0f) return false;

        /* Verify 3D M-RoPE norm scales strictly by `mag` (never `mag^3`)! */
        std::vector<float> v(128u, 0.0f);
        for (uint32_t i = 0u; i < 128u; ++i) v[i] = 1.0f;
        const uint32_t secs[3] = {24u, 20u, 20u};
        const int32_t pos[3] = {1000000, 17, 29};
        be_yarn_mrope_3d_rotate_f32(v.data(), 128u, inv_f.data(), secs, pos, mag);
        double norm2 = 0.0;
        for (float x : v) norm2 += static_cast<double>(x) * static_cast<double>(x);
        const double ratio = std::sqrt(norm2 / 128.0);
        printf("[longctx_tq4] 10M YaRN (40x): rotary_mag=%.6f mrope_norm_ratio=%.6f inv_f[0]=%.6f inv_f[63]=%.3e\n",
               mag, ratio, inv_f[0], inv_f[63]);
        if (std::fabs(ratio - static_cast<double>(mag)) > 1e-4) return false;
    }

    /* --- Test 4: BeHybridCheckpointThinPlan O(1) live memory bound up to 10,000,000+ tokens --- */
    {
        const uint64_t end_10m = 10485760ULL;
        const uint64_t chunk = 2048ULL;
        BeHybridCheckpointThinPlan plan;
        plan.sparse_grid = 512ULL;
        plan.dense_tail = 256ULL;
        plan.prefill_chunk = chunk;
        plan.max_checkpoints = BE_HYBRID_MAX_CHECKPOINTS;
        plan.add_pinned(chunk);
        plan.add_pinned(end_10m - chunk);

        const uint64_t stride = plan.aligned_stride(128ULL, end_10m);
        if (stride != chunk) return false;
        /* Confirm newest quarter outside dense_tail does NOT drop back to fine 128 grid! */
        if (plan.in_dense_tail(end_10m - 100000ULL, chunk, end_10m)) return false;
        if (!plan.in_dense_tail(end_10m - chunk, chunk, end_10m)) return false;

        std::vector<uint64_t> live;
        size_t peak_live = 0u;
        for (uint64_t pos = stride; pos < end_10m; pos += stride) {
            plan.retire(live, pos, end_10m, false);
            if (live.size() > peak_live) peak_live = live.size();
        }
        plan.retire(live, 0ULL, end_10m, true);

        printf("[longctx_tq4] HybridCheckpointThinPlan 10M tokens: stride=%llu peak_live=%zu final_kept=%zu (limit<=64)\n",
               (unsigned long long)stride, peak_live, live.size());
        if (peak_live > BE_HYBRID_MAX_CHECKPOINTS * 2u || live.size() > BE_HYBRID_MAX_CHECKPOINTS) {
            fprintf(stderr, "[longctx_tq4] FAIL: checkpoint count exceeded O(1) bound\n");
            return false;
        }
        if (live.empty() || live.front() != chunk ||
            std::find(live.begin(), live.end(), end_10m - chunk) == live.end()) {
            fprintf(stderr, "[longctx_tq4] FAIL: pinned boundaries lost during 10M thinning\n");
            return false;
        }
    }

    printf("[longctx_tq4] ALL SELF-TESTS PASSED!\n");
    return true;
}
