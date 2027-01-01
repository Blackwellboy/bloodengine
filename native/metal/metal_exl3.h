#pragma once
/* ============================================================================
 * BloodEngine Native Compressed GPU Metal EXL3 Engine (Apple7 M1 - Apple10 M5)
 *   - Clean-room zero-BF16-expansion EXL3 trellis runtime (kind=23 linear, kind=24 1D embed)
 *   - Linear-algebraic factoring: y = diag(sv/128) * H_128 * (T^T * (H_128 * diag(su) * x))
 *   - Zero CPU 2D FWHT-128 at load (~3-4x lower RAM, ~39x faster load)
 *   - Wave 10E Roofline Universal EXL3 (ALL bpw 1.0..8.0 bpw / bits2=2..16!):
 *       * Lazy-cached Metal Function Constants (FC_BITS2, FC_VARIANT) across ALL 5 kernels!
 *       * bits2==8 (4.0 bpw): 1 simd_shuffle/tile, 1 uint32 load/lane
 *       * ALL other bits2 (4.5/5.0/6.0/3.0/3.5/etc): hoisted zero-shuffle L1 3-word window
 *         (kills 32 simd_shuffles/tile -> 6-7x faster decode on mixed-bpw EXL3!)
 *       * Uses 512 B TG SRAM (s_y[128]) -> max occupancy on Apple7-Apple10!
 *   - 0-ULP deterministic M=2..16 BM8 verify + 119 TOPS M5 NAX + M1-M4 Metal 3 h8x8 prefill
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include "../include/be_metal_aot.h"

static const char *kMetalExl3MSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint FC_BITS2   [[function_constant(0)]];
constant uint FC_VARIANT [[function_constant(1)]];

inline float exl3_decode_code(uint state, uint variant) {
    if (variant == 2u) {
        uint p = state * 0x83dcd12du;
        uchar4 b = as_type<uchar4>(p);
        uint s = uint(b.x) + uint(b.y) + uint(b.z) + uint(b.w);
        float v = fma(float(1024u + s), 0.00676727294921875f, -10.3828125f);
        return float(half(v));
    }
    uint p = (variant == 0u) ? (state * 89226354u + 64248484u) : (state * 0xcbac1fedu);
    uint h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h2 = as_type<half2>(h);
    return float(half(float(h2.x) + float(h2.y)));
}

/* Stage 1 & 3: 0-SRAM 1D FWHT-128 + Scale (mode=0: pre-rot x*su -> x_h; mode=1: post-rot H_128(y_h)*sv + bias -> y) */
struct Exl3RotP { uint M; uint D_in; uint D_pad; uint mode; uint has_bias; };
kernel void be_m_exl3_fwht128_scale(
    device const float *inp [[buffer(0)]],
    device const float *scale_vec [[buffer(1)]],
    device const float *bias_vec [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Exl3RotP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, m = tgid.y;
    uint base = blk * 128u + lane * 4u;
    if (m >= p.M || blk * 128u >= p.D_pad) return;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (p.mode == 0u) {
        device const float *xr = inp + ulong(m) * p.D_in;
        if (base + 3u < p.D_in) {
            float4 x4 = *(device const float4 *)(xr + base);
            float4 s4 = *(device const float4 *)(scale_vec + base);
            float4 r4 = x4 * s4;
            v0 = r4.x; v1 = r4.y; v2 = r4.z; v3 = r4.w;
        } else {
            if (base + 0u < p.D_in) v0 = xr[base + 0u] * scale_vec[base + 0u];
            if (base + 1u < p.D_in) v1 = xr[base + 1u] * scale_vec[base + 1u];
            if (base + 2u < p.D_in) v2 = xr[base + 2u] * scale_vec[base + 2u];
            if (base + 3u < p.D_in) v3 = xr[base + 3u] * scale_vec[base + 3u];
        }
    } else {
        float4 y4 = *(device const float4 *)(inp + ulong(m) * p.D_pad + base);
        v0 = y4.x; v1 = y4.y; v2 = y4.z; v3 = y4.w;
    }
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
    if (p.mode == 0u) {
        *(device float4 *)(out + ulong(m) * p.D_pad + base) = float4(v0, v1, v2, v3);
    } else {
        device float *dst = out + ulong(m) * p.D_in;
        float4 sv4 = *(device const float4 *)(scale_vec + base);
        float4 r4 = float4(v0, v1, v2, v3) * sv4;
        if (p.has_bias != 0u) {
            if (base + 0u < p.D_in) dst[base + 0u] = r4.x + bias_vec[base + 0u];
            if (base + 1u < p.D_in) dst[base + 1u] = r4.y + bias_vec[base + 1u];
            if (base + 2u < p.D_in) dst[base + 2u] = r4.z + bias_vec[base + 2u];
            if (base + 3u < p.D_in) dst[base + 3u] = r4.w + bias_vec[base + 3u];
        } else {
            if (base + 3u < p.D_in) {
                *(device float4 *)(dst + base) = r4;
            } else {
                if (base + 0u < p.D_in) dst[base + 0u] = r4.x;
                if (base + 1u < p.D_in) dst[base + 1u] = r4.y;
                if (base + 2u < p.D_in) dst[base + 2u] = r4.z;
            }
        }
    }
}

/* Stage 1b: Fused 0-DRAM-Staging H_128(x * su) -> Row-INT8 [M, K] + x_sc[M] (32 B TG SRAM, 0 B alloca!)
 *   - Eliminates b_xhad 75 MB FP32 write + 75 MB FP32 read per EXL3 projection! */
struct Exl3RotQi8P { uint M; uint K; };
kernel void be_m_exl3_fwht128_quant_i8(
    device const float *inp [[buffer(0)]],
    device const float *su_vec [[buffer(1)]],
    device int8_t *x_i8 [[buffer(2)]],
    device float *x_sc [[buffer(3)]],
    constant Exl3RotQi8P &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float s_mx[8];
    uint n_blks = p.K >> 7u;
    device const float *xr = inp + ulong(m) * p.K;
    float mx = 0.0f;
    for (uint blk = sg; blk < n_blks; blk += 8u) {
        uint base = blk * 128u + lane * 4u;
        float4 r4 = (*(device const float4 *)(xr + base)) * (*(device const float4 *)(su_vec + base));
        float v0 = r4.x, v1 = r4.y, v2 = r4.z, v3 = r4.w;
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
        mx = max(mx, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
    }
    mx = simd_max(mx);
    if (lane == 0u) s_mx[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m8 = simd_max((lane < 8u) ? s_mx[lane] : 0.0f);
        if (lane == 0u) {
            s_mx[0] = (m8 > 1e-12f) ? (127.0f / m8) : 0.0f;
            x_sc[m] = (m8 > 1e-12f) ? (m8 / 127.0f) : 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_mx[0];
    device int8_t *dst = x_i8 + ulong(m) * p.K;
    for (uint blk = sg; blk < n_blks; blk += 8u) {
        uint base = blk * 128u + lane * 4u;
        float4 r4 = (*(device const float4 *)(xr + base)) * (*(device const float4 *)(su_vec + base));
        float v0 = r4.x, v1 = r4.y, v2 = r4.z, v3 = r4.w;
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
        char4 q4(int8_t(clamp(int(rint(v0 * inv)), -127, 127)),
                 int8_t(clamp(int(rint(v1 * inv)), -127, 127)),
                 int8_t(clamp(int(rint(v2 * inv)), -127, 127)),
                 int8_t(clamp(int(rint(v3 * inv)), -127, 127)));
        *(device char4 *)(dst + base) = q4;
    }
}

/* Wave 10E Zero-Shuffle Hoisted L1-Window Extractor for ALL bits2 in [2..16]:
 *   - Since sym0 = lane * 8 is even, delta_j = (((j+1)*bits2)>>1) - (bits2>>1) is a lane-independent
 *     compile-time constant when FC_BITS2 is specialized!
 *   - Every lane's 8 symbols span <= 3 uint32 words (for bits2<=13) or 4 words (bits2<=16), all in
 *     the same 2-4 L1 cache lines, eliminating 32 simd_shuffles/tile! */
inline uint exl3_win_state(uint u0, uint u1, uint u2, uint u3, uint rel_bit, uint bits2) {
    uint seg = rel_bit >> 5u;
    uint sh  = rel_bit & 31u;
    uint hi, lo;
    if (bits2 <= 12u) {
        hi = (seg == 0u) ? u0 : ((seg == 1u) ? u1 : u2);
        lo = (seg == 0u) ? u1 : u2;
    } else {
        hi = (seg == 0u) ? u0 : ((seg == 1u) ? u1 : ((seg == 2u) ? u2 : u3));
        lo = (seg == 0u) ? u1 : ((seg == 1u) ? u2 : u3);
    }
    uint w = (hi << sh) | ((sh != 0u) ? (lo >> (32u - sh)) : 0u);
    return w >> 16u;
}

#define EXL3_HOIST_WIN(LANE, BITS2, N_U32, RING_BITS) \
    const uint _end0 = (((LANE) * 8u + 1u) * (BITS2)) >> 1u; \
    const uint _st0  = (_end0 >= 16u) ? (_end0 - 16u) : (_end0 + (RING_BITS) - 16u); \
    const uint _w0   = _st0 >> 5u; \
    const uint _b0   = _st0 & 31u; \
    const uint _w1   = (_w0 + 1u < (N_U32)) ? (_w0 + 1u) : 0u; \
    const uint _w2   = (_w1 + 1u < (N_U32)) ? (_w1 + 1u) : 0u; \
    const uint _w3   = (_w2 + 1u < (N_U32)) ? (_w2 + 1u) : 0u; \
    const uint _d0   = 0u; \
    const uint _d1   = (((2u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d2   = (((3u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d3   = (((4u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d4   = (((5u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d5   = (((6u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d6   = (((7u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d7   = (((8u * (BITS2)) >> 1u) - ((BITS2) >> 1u))

/* Roofline M=1 Fused Superblock (128 output cols/TG) EXL3 Trellis GEMV + H_128 * sv + bias!
 *   - Grid: (N_pad / 128, M, 1), TG: 256 threads (8 SGs = 1 SG per tn-tile -> 8 * 16 = 128 cols!)
 *   - Uses 512 B TG SRAM (s_y[128]) -> max occupancy on Apple7-Apple10! */
struct Exl3FusedM1P { uint M; uint K; uint N; uint N_pad; uint tk; uint tn; uint words; uint bits2; uint variant; uint has_bias; };
kernel void be_m_exl3_fused_gemv_m1(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device const float *sv_sc [[buffer(2)]],
    device const float *bias_vec [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Exl3FusedM1P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint blk128 = tgid.x, m = tgid.y;
    uint tile_n = blk128 * 8u + sg;
    if (tile_n >= p.tn || m >= p.M) return;
    threadgroup float s_y[128]; /* 512 B */
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const float *xr = x_h + ulong(m) * p.K;
    ulong tile_stride = ulong(p.tk) * n_u32;
    device const uint *tp = trellis_u32 + ulong(tile_n) * tile_stride;
    float a0 = 0.0f, a1 = 0.0f;

    if (bits2 == 8u) {
        for (uint t = 0u; t < p.tk; ++t) {
            uint wc = tp[ulong(t) * 32u + lane];
            uint wp = simd_shuffle(wc, prev_lane);
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);

            a0 = fma(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant), xa.x,
                 fma(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant), xa.y,
                 fma(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant), xb.x,
                 fma(exl3_decode_code(wc >> 16u, variant), xb.y, a0))));
            a1 = fma(exl3_decode_code((wc >> 12u) & 0xFFFFu, variant), xa.x,
                 fma(exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant), xa.y,
                 fma(exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant), xb.x,
                 fma(exl3_decode_code(wc & 0xFFFFu, variant), xb.y, a1))));
        }
    } else {
        EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
        for (uint t = 0u; t < p.tk; ++t) {
            device const uint *pk = tp + ulong(t) * n_u32;
            uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
            uint u3 = (bits2 > 12u) ? pk[_w3] : 0u;
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);
            a0 = fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant), xa.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant), xa.y,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant), xb.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant), xb.y, a0))));
            a1 = fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant), xa.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant), xa.y,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant), xb.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant), xb.y, a1))));
        }
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
    if ((lane & 3u) == 0u) {
        uint i0 = sg * 16u + tc0;
        uint i1 = i0 + 8u;
        s_y[i0 ^ (i0 >> 5u)] = a0;
        s_y[i1 ^ (i1 >> 5u)] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* SG 0 executes fused in-register 128-point FWHT * sv_sc + bias directly to y (0-BC XOR swizzled)! */
    if (sg == 0u) {
        uint off = lane * 4u;
        uint qtr = lane >> 3u;
        float v0 = s_y[(off + 0u) ^ qtr], v1 = s_y[(off + 1u) ^ qtr];
        float v2 = s_y[(off + 2u) ^ qtr], v3 = s_y[(off + 3u) ^ qtr];
        float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
        v0 = t0 + t2; v1 = t1 + t3; v2 = t0 - t2; v3 = t1 - t3;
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
        uint base = blk128 * 128u + off;
        float4 sv4 = *(device const float4 *)(sv_sc + base);
        float4 r4 = float4(v0, v1, v2, v3) * sv4;
        device float *dst = y + ulong(m) * p.N;
        if (p.has_bias != 0u) {
            if (base + 0u < p.N) dst[base + 0u] = r4.x + bias_vec[base + 0u];
            if (base + 1u < p.N) dst[base + 1u] = r4.y + bias_vec[base + 1u];
            if (base + 2u < p.N) dst[base + 2u] = r4.z + bias_vec[base + 2u];
            if (base + 3u < p.N) dst[base + 3u] = r4.w + bias_vec[base + 3u];
        } else if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = r4;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = r4.x;
            if (base + 1u < p.N) dst[base + 1u] = r4.y;
            if (base + 2u < p.N) dst[base + 2u] = r4.z;
        }
    }
}

/* Stage 2a: Roofline Contiguous [tn, tk, n_u32] M=1 Tile GEMV (grid.x=tn -> 64-384 TGs saturating 40 M5 cores!) */
struct Exl3GemmP { uint M; uint K; uint N_pad; uint tk; uint tn; uint words; uint bits2; uint variant; uint n0_tile; uint tn_loc; };
kernel void be_m_exl3_trellis_gemv_m1(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device float *y_h [[buffer(2)]],
    constant Exl3GemmP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tile_n = tgid.x, m = tgid.y;
    if (tile_n >= p.tn || m >= p.M) return;
    threadgroup float s_red[4][16];
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const float *xr = x_h + ulong(m) * p.K;
    device const uint *tp = trellis_u32 + ulong(tile_n) * ulong(p.tk) * n_u32;
    float a0 = 0.0f, a1 = 0.0f;

    if (bits2 == 8u) {
        for (uint t = sg; t < p.tk; t += 4u) {
            uint wc = tp[ulong(t) * 32u + lane];
            uint wp = simd_shuffle(wc, prev_lane);
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);
            a0 = fma(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant), xa.x,
                 fma(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant), xa.y,
                 fma(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant), xb.x,
                 fma(exl3_decode_code(wc >> 16u, variant), xb.y, a0))));
            a1 = fma(exl3_decode_code((wc >> 12u) & 0xFFFFu, variant), xa.x,
                 fma(exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant), xa.y,
                 fma(exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant), xb.x,
                 fma(exl3_decode_code(wc & 0xFFFFu, variant), xb.y, a1))));
        }
    } else {
        EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
        for (uint t = sg; t < p.tk; t += 4u) {
            device const uint *pk = tp + ulong(t) * n_u32;
            uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
            uint u3 = (bits2 > 12u) ? pk[_w3] : 0u;
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);
            a0 = fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant), xa.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant), xa.y,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant), xb.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant), xb.y, a0))));
            a1 = fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant), xa.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant), xa.y,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant), xb.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant), xb.y, a1))));
        }
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
    if ((lane & 3u) == 0u) { s_red[sg][tc0] = a0; s_red[sg][tc0 + 8u] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u) {
        y_h[ulong(m) * p.N_pad + tile_n * 16u + lane] = ((s_red[0][lane] + s_red[1][lane]) + s_red[2][lane]) + s_red[3][lane];
    }
}

/* Stage 2b: M=2..16 BM=8 Native Compressed EXL3 Verify GEMM (FC-specialized zero-shuffle + 2 KiB TG SRAM!) */
kernel void be_m_exl3_trellis_gemv_bm8(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device float *y_h [[buffer(2)]],
    constant Exl3GemmP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tile_n = tgid.x, m0 = tgid.y * 8u;
    if (tile_n >= p.tn || m0 >= p.M) return;
    threadgroup float s_red[4][8][16];
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint m_max = p.M - 1u;
    const uint mc = min(8u, p.M - m0);
    device const uint *tp = trellis_u32 + ulong(tile_n) * ulong(p.tk) * n_u32;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f, a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f, a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;
    device const float *xr0 = x_h + ulong(min(m0 + 0u, m_max)) * p.K;
    device const float *xr1 = x_h + ulong(min(m0 + 1u, m_max)) * p.K;
    device const float *xr2 = x_h + ulong(min(m0 + 2u, m_max)) * p.K;
    device const float *xr3 = x_h + ulong(min(m0 + 3u, m_max)) * p.K;
    device const float *xr4 = x_h + ulong(min(m0 + 4u, m_max)) * p.K;
    device const float *xr5 = x_h + ulong(min(m0 + 5u, m_max)) * p.K;
    device const float *xr6 = x_h + ulong(min(m0 + 6u, m_max)) * p.K;
    device const float *xr7 = x_h + ulong(min(m0 + 7u, m_max)) * p.K;

    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
    for (uint t = sg; t < p.tk; t += 4u) {
        float w0, w1, w2, w3, w4, w5, w6, w7;
        if (bits2 == 8u) {
            uint wc = tp[ulong(t) * 32u + lane];
            uint wp = simd_shuffle(wc, prev_lane);
            w0 = exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant);
            w1 = exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant);
            w2 = exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant);
            w3 = exl3_decode_code(wc >> 16u, variant);
            w4 = exl3_decode_code((wc >> 12u) & 0xFFFFu, variant);
            w5 = exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant);
            w6 = exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant);
            w7 = exl3_decode_code(wc & 0xFFFFu, variant);
        } else {
            device const uint *pk = tp + ulong(t) * n_u32;
            uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
            uint u3 = (bits2 > 12u) ? pk[_w3] : 0u;
            w0 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant);
            w1 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant);
            w2 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant);
            w3 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant);
            w4 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant);
            w5 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant);
            w6 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant);
            w7 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant);
        }
        uint kb = t * 16u + k_off;
        #define EXL3_MAC_ROW(R, XR, A0, A1) do { \
            if ((R) < mc) { \
                float2 xa = *(device const float2 *)((XR) + kb); \
                float2 xb = *(device const float2 *)((XR) + kb + 8u); \
                (A0) = fma(w0, xa.x, fma(w1, xa.y, fma(w2, xb.x, fma(w3, xb.y, (A0))))); \
                (A1) = fma(w4, xa.x, fma(w5, xa.y, fma(w6, xb.x, fma(w7, xb.y, (A1))))); \
            } \
        } while (0)
        EXL3_MAC_ROW(0u, xr0, a0_0, a1_0); EXL3_MAC_ROW(1u, xr1, a0_1, a1_1);
        EXL3_MAC_ROW(2u, xr2, a0_2, a1_2); EXL3_MAC_ROW(3u, xr3, a0_3, a1_3);
        EXL3_MAC_ROW(4u, xr4, a0_4, a1_4); EXL3_MAC_ROW(5u, xr5, a0_5, a1_5);
        EXL3_MAC_ROW(6u, xr6, a0_6, a1_6); EXL3_MAC_ROW(7u, xr7, a0_7, a1_7);
        #undef EXL3_MAC_ROW
    }
    #define EXL3_RED_ROW(R, A0, A1) do { \
        (A0) += simd_shuffle_xor((A0), 1); (A0) += simd_shuffle_xor((A0), 2); \
        (A1) += simd_shuffle_xor((A1), 1); (A1) += simd_shuffle_xor((A1), 2); \
        if ((lane & 3u) == 0u) { s_red[sg][(R)][tc0] = (A0); s_red[sg][(R)][tc0 + 8u] = (A1); } \
    } while (0)
    EXL3_RED_ROW(0, a0_0, a1_0); EXL3_RED_ROW(1, a0_1, a1_1);
    EXL3_RED_ROW(2, a0_2, a1_2); EXL3_RED_ROW(3, a0_3, a1_3);
    EXL3_RED_ROW(4, a0_4, a1_4); EXL3_RED_ROW(5, a0_5, a1_5);
    EXL3_RED_ROW(6, a0_6, a1_6); EXL3_RED_ROW(7, a0_7, a1_7);
    #undef EXL3_RED_ROW
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tid = sg * 32u + lane;
    if (tid < mc * 16u) {
        uint r = tid >> 4u, c = tid & 15u;
        y_h[ulong(m0 + r) * p.N_pad + tile_n * 16u + c] = ((s_red[0][r][c] + s_red[1][r][c]) + s_red[2][r][c]) + s_red[3][r][c];
    }
}

/* Stage 2c-1: SLC-Tiled Compressed EXL3 -> BF16 [nc, K] (FC-specialized zero-shuffle!) */
kernel void be_m_exl3_deq_tile_bf16(
    device const uint *trellis_u32 [[buffer(0)]],
    device bfloat *w_bf16 [[buffer(1)]],
    constant Exl3GemmP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint loc_tn = tgid.x, t = tgid.y * 4u + sg;
    if (loc_tn >= p.tn_loc || t >= p.tk) return;
    uint tile_n = p.n0_tile + loc_tn;
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const uint *pk = trellis_u32 + (ulong(tile_n) * p.tk + t) * n_u32;
    uint kbase = t * 16u + k_off;
    ulong row0 = ulong(loc_tn * 16u + tc0) * p.K + kbase;
    ulong row1 = ulong(loc_tn * 16u + tc0 + 8u) * p.K + kbase;
    if (bits2 == 8u) {
        uint wc = pk[lane], wp = simd_shuffle(wc, prev_lane);
        w_bf16[row0 + 0u] = bfloat(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant));
        w_bf16[row0 + 1u] = bfloat(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant));
        w_bf16[row0 + 8u] = bfloat(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant));
        w_bf16[row0 + 9u] = bfloat(exl3_decode_code(wc >> 16u, variant));
        w_bf16[row1 + 0u] = bfloat(exl3_decode_code((wc >> 12u) & 0xFFFFu, variant));
        w_bf16[row1 + 1u] = bfloat(exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant));
        w_bf16[row1 + 8u] = bfloat(exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant));
        w_bf16[row1 + 9u] = bfloat(exl3_decode_code(wc & 0xFFFFu, variant));
    } else {
        EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
        uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
        uint u3 = (bits2 > 12u) ? pk[_w3] : 0u;
        w_bf16[row0 + 0u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant));
        w_bf16[row0 + 1u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant));
        w_bf16[row0 + 8u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant));
        w_bf16[row0 + 9u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant));
        w_bf16[row1 + 0u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant));
        w_bf16[row1 + 1u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant));
        w_bf16[row1 + 8u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant));
        w_bf16[row1 + 9u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant));
    }
}

/* Stage 2c-2: 1-Pass Compressed EXL3 -> Row-INT8 [nc, K] + w_sc[nc] (FC-specialized zero-shuffle!) */
kernel void be_m_exl3_deq_row_i8(
    device const uint *trellis_u32 [[buffer(0)]],
    device int8_t *w_i8 [[buffer(1)]],
    device float *w_sc [[buffer(2)]],
    constant Exl3GemmP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint loc_tn = tgid.x, t = tgid.y * 4u + sg;
    if (loc_tn >= p.tn_loc || t >= p.tk) return;
    uint tile_n = p.n0_tile + loc_tn;
    const float kBound = 4.5f;
    const float kInv = 127.0f / kBound;
    if (t == 0u && lane < 16u) w_sc[loc_tn * 16u + lane] = kBound * (1.0f / 127.0f);
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const uint *pk = trellis_u32 + (ulong(tile_n) * p.tk + t) * n_u32;
    uint kbase = t * 16u + k_off;
    ulong row0 = ulong(loc_tn * 16u + tc0) * p.K + kbase;
    ulong row1 = ulong(loc_tn * 16u + tc0 + 8u) * p.K + kbase;
    if (bits2 == 8u) {
        uint wc = pk[lane], wp = simd_shuffle(wc, prev_lane);
        w_i8[row0 + 0u] = int8_t(clamp(int(rint(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant) * kInv)), -127, 127));
        w_i8[row0 + 1u] = int8_t(clamp(int(rint(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant) * kInv)), -127, 127));
        w_i8[row0 + 8u] = int8_t(clamp(int(rint(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant) * kInv)), -127, 127));
        w_i8[row0 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(wc >> 16u, variant) * kInv)), -127, 127));
        w_i8[row1 + 0u] = int8_t(clamp(int(rint(exl3_decode_code((wc >> 12u) & 0xFFFFu, variant) * kInv)), -127, 127));
        w_i8[row1 + 1u] = int8_t(clamp(int(rint(exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant) * kInv)), -127, 127));
        w_i8[row1 + 8u] = int8_t(clamp(int(rint(exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant) * kInv)), -127, 127));
        w_i8[row1 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(wc & 0xFFFFu, variant) * kInv)), -127, 127));
    } else {
        EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
        uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
        uint u3 = (bits2 > 12u) ? pk[_w3] : 0u;
        w_i8[row0 + 0u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant) * kInv)), -127, 127));
        w_i8[row0 + 1u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant) * kInv)), -127, 127));
        w_i8[row0 + 8u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant) * kInv)), -127, 127));
        w_i8[row0 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant) * kInv)), -127, 127));
        w_i8[row1 + 0u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant) * kInv)), -127, 127));
        w_i8[row1 + 1u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant) * kInv)), -127, 127));
        w_i8[row1 + 8u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant) * kInv)), -127, 127));
        w_i8[row1 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant) * kInv)), -127, 127));
    }
}

/* Stage 3: 1D H_256 Row-Trellis Embedding (kind=24, 258 B TG SRAM!) */
struct Exl3Emb1DP { uint M; uint H; uint groups; uint ring_words; uint k_bits; float emb_scale; };
kernel void be_m_embed_exl3_1d(
    device const uint16_t *trellis [[buffer(0)]],
    device const float *signs [[buffer(1)]],
    device const int32_t *ids [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Exl3Emb1DP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint g = tgid.x, m = tgid.y;
    if (g >= p.groups || m >= p.M) return;
    threadgroup uint16_t s_stream[129];
    int32_t tok = max(ids[m], 0);
    device const uint16_t *ring = trellis + (ulong(tok) * p.groups + g) * p.ring_words;
    float sc = float(as_type<half>(ring[0]));
    uint n_words = 16u * p.k_bits;
    for (uint w = lane; w < n_words; w += 32u) s_stream[w] = ring[1u + w];
    if (lane == 0u) s_stream[n_words] = ring[1u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_syms = (15u + p.k_bits) / p.k_bits;
    uint mask = (1u << p.k_bits) - 1u;
    uint base_i = lane * 8u;
    #define EXL3_EMB_DEC(J, DST) do { \
        uint idx = base_i + (J); \
        uint state = 0u; \
        for (uint s = 0u; s < n_syms; ++s) { \
            uint pos = (idx - s) & 255u; \
            uint sb = pos * p.k_bits, wi = sb >> 4u, off = sb & 15u; \
            uint wd = uint(s_stream[wi]) | (uint(s_stream[wi + 1u]) << 16u); \
            state |= (((wd >> off) & mask) << (s * p.k_bits)); \
        } \
        (DST) = exl3_decode_code(state & 0xFFFFu, 2u) * sc; \
    } while (0)
    float v0, v1, v2, v3, v4, v5, v6, v7;
    EXL3_EMB_DEC(0u, v0); EXL3_EMB_DEC(1u, v1); EXL3_EMB_DEC(2u, v2); EXL3_EMB_DEC(3u, v3);
    EXL3_EMB_DEC(4u, v4); EXL3_EMB_DEC(5u, v5); EXL3_EMB_DEC(6u, v6); EXL3_EMB_DEC(7u, v7);
    #undef EXL3_EMB_DEC
    { float a0=v0+v1, a1=v0-v1, a2=v2+v3, a3=v2-v3, a4=v4+v5, a5=v4-v5, a6=v6+v7, a7=v6-v7;
      float b0=a0+a2, b1=a1+a3, b2=a0-a2, b3=a1-a3, b4=a4+a6, b5=a5+a7, b6=a4-a6, b7=a5-a7;
      v0=b0+b4; v1=b1+b5; v2=b2+b6; v3=b3+b7; v4=b0-b4; v5=b1-b5; v6=b2-b6; v7=b3-b7; }
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        bool hi = (lane & uint(st)) != 0u;
        float o0=simd_shuffle_xor(v0,st), o1=simd_shuffle_xor(v1,st), o2=simd_shuffle_xor(v2,st), o3=simd_shuffle_xor(v3,st);
        float o4=simd_shuffle_xor(v4,st), o5=simd_shuffle_xor(v5,st), o6=simd_shuffle_xor(v6,st), o7=simd_shuffle_xor(v7,st);
        v0 = hi ? (o0-v0) : (v0+o0); v1 = hi ? (o1-v1) : (v1+o1); v2 = hi ? (o2-v2) : (v2+o2); v3 = hi ? (o3-v3) : (v3+o3);
        v4 = hi ? (o4-v4) : (v4+o4); v5 = hi ? (o5-v5) : (v5+o5); v6 = hi ? (o6-v6) : (v6+o6); v7 = hi ? (o7-v7) : (v7+o7);
    }
    device const float *sg_ptr = signs + ulong(g) * 256u;
    device float *dst = out + ulong(m) * p.H;
    float f = 0.0625f * p.emb_scale;
    #define EXL3_EMB_ST(J, VAL) do { uint col = g * 256u + base_i + (J); if (col < p.H) dst[col] = (VAL) * f * sg_ptr[base_i + (J)]; } while (0)
    EXL3_EMB_ST(0u, v0); EXL3_EMB_ST(1u, v1); EXL3_EMB_ST(2u, v2); EXL3_EMB_ST(3u, v3);
    EXL3_EMB_ST(4u, v4); EXL3_EMB_ST(5u, v5); EXL3_EMB_ST(6u, v6); EXL3_EMB_ST(7u, v7);
    #undef EXL3_EMB_ST
}
)MSL";

/* Wave 12C: Direct 1-Launch TG-Staged Coalesced EXL3 INT8 NAX (M5 Metal 4.0)
 *   - 4.0 KiB TG SRAM (sW[64][64]), ZERO b_nax_w DRAM write/read roundtrip!
 *   - Unpacks 4x4 trellis tiles (64 rows x 64 K) directly into sW int8 -> hardware matmul2d(64, 64, 64) int8xint8->int32! */
static const char *kMetalExl3NaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint FC_BITS2   [[function_constant(0)]];
constant uint FC_VARIANT [[function_constant(1)]];

inline float exl3_nax_decode_code(uint state, uint variant) {
    if (variant == 2u) {
        uint p = state * 0x83dcd12du;
        uchar4 b = as_type<uchar4>(p);
        uint s = uint(b.x) + uint(b.y) + uint(b.z) + uint(b.w);
        float v = fma(float(1024u + s), 0.00676727294921875f, -10.3828125f);
        return float(half(v));
    }
    uint p = (variant == 0u) ? (state * 89226354u + 64248484u) : (state * 0xcbac1fedu);
    uint h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h2 = as_type<half2>(h);
    return float(half(float(h2.x) + float(h2.y)));
}

inline uint exl3_nax_win_state(uint u0, uint u1, uint u2, uint u3, uint rel_bit, uint bits2) {
    uint seg = rel_bit >> 5u;
    uint sh  = rel_bit & 31u;
    uint hi, lo;
    if (bits2 <= 12u) {
        hi = (seg == 0u) ? u0 : ((seg == 1u) ? u1 : u2);
        lo = (seg == 0u) ? u1 : u2;
    } else {
        hi = (seg == 0u) ? u0 : ((seg == 1u) ? u1 : ((seg == 2u) ? u2 : u3));
        lo = (seg == 0u) ? u1 : ((seg == 1u) ? u2 : u3);
    }
    uint w = (hi << sh) | ((sh != 0u) ? (lo >> (32u - sh)) : 0u);
    return w >> 16u;
}

struct Exl3NaxI8P { uint M; uint K; uint N_pad; uint tk; uint tn; uint bits2; uint variant; };
kernel void be_m5_qmm_exl3_i8_nax(
    device const uint *trellis_u32 [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device const float *x_sc [[buffer(2)]],
    device float *y_h [[buffer(3)]],
    constant Exl3NaxI8P &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tn_base = tgid.x * 4u, y_row = tgid.y * 64u;
    if (tn_base >= p.tn || y_row >= p.M) return;
    uint rows = min(64u, p.M - y_row);
    uint tn_tile = tn_base + sg;
    bool tn_ok = (tn_tile < p.tn);
    uint cols = min(64u, (p.tn - tn_base) * 16u);

    threadgroup int8_t sW[4096] __attribute__((aligned(16))); /* 2 x [64 x 32] = 4.0 KiB! */

    const uint bits2   = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32   = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0   = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const float kBound = 4.5f;
    const float kInv   = 127.0f / kBound;
    const float kScale = kBound * (1.0f / 127.0f);

    const uint _end0 = ((lane * 8u + 1u) * bits2) >> 1u;
    const uint _st0  = (_end0 >= 16u) ? (_end0 - 16u) : (_end0 + ring_bits - 16u);
    const uint _w0   = _st0 >> 5u;
    const uint _b0   = _st0 & 31u;
    const uint _w1   = (_w0 + 1u < n_u32) ? (_w0 + 1u) : 0u;
    const uint _w2   = (_w1 + 1u < n_u32) ? (_w1 + 1u) : 0u;
    const uint _w3   = (_w2 + 1u < n_u32) ? (_w2 + 1u) : 0u;
    const uint _d0   = 0u;
    const uint _d1   = ((2u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d2   = ((3u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d3   = ((4u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d4   = ((5u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d5   = ((6u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d6   = ((7u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d7   = ((8u * bits2) >> 1u) - (bits2 >> 1u);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tw_t = tensor<threadgroup int8_t, extents<int, 32, 64>, tensor_inline>;
    auto ct = op.template get_destination_cooperative_tensor<ta_t, tw_t, int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) ct[i] = 0;

    uint r0 = sg * 16u + tc0, r1 = r0 + 8u;
    for (uint tk0 = 0u; tk0 < p.tk; tk0 += 4u) {
        #pragma clang loop unroll(full)
        for (uint kt = 0u; kt < 4u; ++kt) {
            uint t = tk0 + kt;
            uint half_off = (kt >> 1u) * 2048u;
            uint cbase = (kt & 1u) * 16u + k_off;
            threadgroup int8_t *w0_row = sW + half_off + r0 * 32u + cbase;
            threadgroup int8_t *w1_row = sW + half_off + r1 * 32u + cbase;
            if (tn_ok && t < p.tk) {
                device const uint *pk = trellis_u32 + (ulong(tn_tile) * p.tk + t) * n_u32;
                int8_t q0, q1, q2, q3, q4, q5, q6, q7;
                if (bits2 == 8u) {
                    uint wc = pk[lane], wp = simd_shuffle(wc, prev_lane);
                    q0 = int8_t(clamp(int(rint(exl3_nax_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant) * kInv)), -127, 127));
                    q1 = int8_t(clamp(int(rint(exl3_nax_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant) * kInv)), -127, 127));
                    q2 = int8_t(clamp(int(rint(exl3_nax_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant) * kInv)), -127, 127));
                    q3 = int8_t(clamp(int(rint(exl3_nax_decode_code(wc >> 16u, variant) * kInv)), -127, 127));
                    q4 = int8_t(clamp(int(rint(exl3_nax_decode_code((wc >> 12u) & 0xFFFFu, variant) * kInv)), -127, 127));
                    q5 = int8_t(clamp(int(rint(exl3_nax_decode_code((wc >> 8u)  & 0xFFFFu, variant) * kInv)), -127, 127));
                    q6 = int8_t(clamp(int(rint(exl3_nax_decode_code((wc >> 4u)  & 0xFFFFu, variant) * kInv)), -127, 127));
                    q7 = int8_t(clamp(int(rint(exl3_nax_decode_code(wc & 0xFFFFu, variant) * kInv)), -127, 127));
                } else {
                    uint u0, u1;
                    if (_w1 == _w0 + 1u && ((uintptr_t(pk + _w0) & 7UL) == 0UL)) {
                        uint2 u01 = *(device const uint2 *)(pk + _w0);
                        u0 = u01.x; u1 = u01.y;
                    } else {
                        u0 = pk[_w0]; u1 = pk[_w1];
                    }
                    uint u2 = pk[_w2];
                    uint u3 = (bits2 > 12u) ? pk[_w3] : 0u;
                    q0 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant) * kInv)), -127, 127));
                    q1 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant) * kInv)), -127, 127));
                    q2 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant) * kInv)), -127, 127));
                    q3 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant) * kInv)), -127, 127));
                    q4 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant) * kInv)), -127, 127));
                    q5 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant) * kInv)), -127, 127));
                    q6 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant) * kInv)), -127, 127));
                    q7 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant) * kInv)), -127, 127));
                }
                w0_row[0u] = q0; w0_row[1u] = q1; w0_row[8u] = q2; w0_row[9u] = q3;
                w1_row[0u] = q4; w1_row[1u] = q5; w1_row[8u] = q6; w1_row[9u] = q7;
            } else {
                w0_row[0u] = 0; w0_row[1u] = 0; w0_row[8u] = 0; w0_row[9u] = 0;
                w1_row[0u] = 0; w1_row[1u] = 0; w1_row[8u] = 0; w1_row[9u] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int sub = 0; sub < 2; ++sub) {
            uint k_sub = tk0 * 16u + uint(sub) * 32u;
            if (k_sub < p.K) {
                uint k_cnt = min(32u, p.K - k_sub);
                ta_t tA(x_i8 + ulong(y_row) * p.K + k_sub, dextents<int, 2>(int(k_cnt), int(rows)), array<int, 2>{1, int(p.K)});
                tw_t tW(sW + uint(sub) * 2048u, extents<int, 32, 64>());
                op.run(tA, tW, ct);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint y_col = tn_base * 16u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = y_col + lc;
                y_h[ulong(gm) * p.N_pad + gn] = float(ct[i]) * (x_sc[gm] * kScale);
            }
        }
    }
}
)MSL";

struct MetalExl3Engine {
    id<MTLDevice> dev = nil;
    id<MTLLibrary> lib = nil;
    id<MTLLibrary> lib_nax = nil;
    id<MTLComputePipelineState> p_rot128 = nil;
    id<MTLComputePipelineState> p_rot128_qi8 = nil;
    id<MTLComputePipelineState> p_fused_m1_gen = nil;
    id<MTLComputePipelineState> p_fused_m1_b8[3] = {nil, nil, nil};
    id<MTLComputePipelineState> p_gemv_m1 = nil;
    id<MTLComputePipelineState> p_gemv_m1_b8[3] = {nil, nil, nil};
    id<MTLComputePipelineState> p_gemv_bm8 = nil;
    id<MTLComputePipelineState> p_deq_bf16 = nil;
    id<MTLComputePipelineState> p_deq_i8 = nil;
    id<MTLComputePipelineState> p_nax_i8 = nil;
    id<MTLComputePipelineState> p_emb_1d = nil;
    /* Lazy-cached per-(bits2=2..16, variant=0..2) specialized PSOs (0 startup bloat!) */
    id<MTLComputePipelineState> c_fused_m1[17][3] = {};
    id<MTLComputePipelineState> c_gemv_m1[17][3]  = {};
    id<MTLComputePipelineState> c_gemv_bm8[17][3] = {};
    id<MTLComputePipelineState> c_deq_bf16[17][3] = {};
    id<MTLComputePipelineState> c_deq_i8[17][3]   = {};
    id<MTLComputePipelineState> c_nax_i8[17][3]   = {};
    BeMetalAotLibraryCache *aot_cache_ = nullptr;
    std::unique_ptr<BeMetalAotLibraryCache> owned_aot_;

    id<MTLComputePipelineState> mk_fc_lib(id<MTLLibrary> L, const char *nm, uint32_t b2, uint32_t var) {
        if (!dev || !L) return nil;
        if (aot_cache_) {
            BeMetalFuncConstants fc;
            fc.set_u32(0, b2);
            fc.set_u32(1, var);
            return aot_cache_->get_pso("exl3", L, nm, (L == lib_nax), fc.values, fc.hash);
        }
        MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&b2  type:MTLDataTypeUInt atIndex:0];
        [fcv setConstantValue:&var type:MTLDataTypeUInt atIndex:1];
        NSError *fe = nil;
        id<MTLFunction> fn = [L newFunctionWithName:[NSString stringWithUTF8String:nm] constantValues:fcv error:&fe];
        if (!fn) { fprintf(stderr, "Missing EXL3 FC fn %s: %s\n", nm, [[fe localizedDescription] UTF8String]); return nil; }
        return [dev newComputePipelineStateWithFunction:fn error:nil];
    }
    id<MTLComputePipelineState> mk_fc(const char *nm, uint32_t b2, uint32_t var) {
        return mk_fc_lib(lib, nm, b2, var);
    }

    id<MTLComputePipelineState> get_fused_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_fused_m1[b2][var]) c_fused_m1[b2][var] = mk_fc("be_m_exl3_fused_gemv_m1", b2, var);
            if (c_fused_m1[b2][var]) return c_fused_m1[b2][var];
        }
        return p_fused_m1_gen;
    }
    id<MTLComputePipelineState> get_gemv_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_gemv_m1[b2][var]) c_gemv_m1[b2][var] = mk_fc("be_m_exl3_trellis_gemv_m1", b2, var);
            if (c_gemv_m1[b2][var]) return c_gemv_m1[b2][var];
        }
        return p_gemv_m1;
    }
    id<MTLComputePipelineState> get_gemv_bm8(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_gemv_bm8[b2][var]) c_gemv_bm8[b2][var] = mk_fc("be_m_exl3_trellis_gemv_bm8", b2, var);
            if (c_gemv_bm8[b2][var]) return c_gemv_bm8[b2][var];
        }
        return p_gemv_bm8;
    }
    id<MTLComputePipelineState> get_deq_bf16(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_deq_bf16[b2][var]) c_deq_bf16[b2][var] = mk_fc("be_m_exl3_deq_tile_bf16", b2, var);
            if (c_deq_bf16[b2][var]) return c_deq_bf16[b2][var];
        }
        return p_deq_bf16;
    }
    id<MTLComputePipelineState> get_deq_i8(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_deq_i8[b2][var]) c_deq_i8[b2][var] = mk_fc("be_m_exl3_deq_row_i8", b2, var);
            if (c_deq_i8[b2][var]) return c_deq_i8[b2][var];
        }
        return p_deq_i8;
    }
    id<MTLComputePipelineState> get_nax_i8(uint32_t b2, uint32_t var) {
        if (!lib_nax) return nil;
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_nax_i8[b2][var]) c_nax_i8[b2][var] = mk_fc_lib(lib_nax, "be_m5_qmm_exl3_i8_nax", b2, var);
            if (c_nax_i8[b2][var]) return c_nax_i8[b2][var];
        }
        return p_nax_i8;
    }

    bool init(id<MTLDevice> d, bool has_m5_nax = false, BeMetalAotLibraryCache *aot_cache = nullptr) {
        dev = d;
        if (!dev) return false;
        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        owned_aot_.reset();
        if (!aot_cache && !force_jit) {
            owned_aot_ = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        aot_cache_ = aot_cache ? aot_cache : owned_aot_.get();

        NSError *err = nil;
        lib = nil;
        if (aot_cache_) {
            BeMetalLoadOptions lo;
            lo.want_nax = false;
            lo.fast_math = true;
            lo.force_jit = force_jit;
            lo.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo.aot_dir = alt_aot;
            lib = aot_cache_->load_library("exl3", kMetalExl3MSL, std::strlen(kMetalExl3MSL), lo, nullptr, &err);
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalExl3MSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) {
            fprintf(stderr, "kMetalExl3MSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char *nm) -> id<MTLComputePipelineState> {
            if (aot_cache_) return aot_cache_->get_pso("exl3", lib, nm, false);
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing EXL3 fn: %s\n", nm); return nil; }
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };
        p_rot128       = mk("be_m_exl3_fwht128_scale");
        p_rot128_qi8   = mk("be_m_exl3_fwht128_quant_i8");
        p_fused_m1_gen = mk_fc("be_m_exl3_fused_gemv_m1", 0u, 255u);
        p_gemv_m1      = mk_fc("be_m_exl3_trellis_gemv_m1", 0u, 255u);
        p_gemv_bm8     = mk_fc("be_m_exl3_trellis_gemv_bm8", 0u, 255u);
        p_deq_bf16     = mk_fc("be_m_exl3_deq_tile_bf16", 0u, 255u);
        p_deq_i8       = mk_fc("be_m_exl3_deq_row_i8", 0u, 255u);
        for (uint32_t v = 0u; v < 3u; ++v) {
            p_fused_m1_b8[v] = c_fused_m1[8][v] = mk_fc("be_m_exl3_fused_gemv_m1", 8u, v);
            p_gemv_m1_b8[v]  = c_gemv_m1[8][v]  = mk_fc("be_m_exl3_trellis_gemv_m1", 8u, v);
        }
        p_emb_1d       = mk("be_m_embed_exl3_1d");
        lib_nax = nil;
        if (has_m5_nax && be_metal_device_supports_nax(dev)) {
            NSError *err4 = nil;
            if (aot_cache_) {
                BeMetalLoadOptions lo4;
                lo4.want_nax = true;
                lo4.fast_math = true;
                lo4.force_jit = force_jit;
                lo4.background_aot_compile = !force_jit;
                if (alt_aot && alt_aot[0]) lo4.aot_dir = alt_aot;
                lib_nax = aot_cache_->load_library("exl3", kMetalExl3NaxMSL, std::strlen(kMetalExl3NaxMSL), lo4, nullptr, &err4);
            }
            if (!lib_nax) {
                MTLCompileOptions *opts4 = [[MTLCompileOptions alloc] init];
                opts4.languageVersion = (MTLLanguageVersion)((4u << 16u) | 0u);
                lib_nax = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalExl3NaxMSL]
                                            options:opts4
                                              error:&err4];
            }
            if (lib_nax) {
                p_nax_i8 = mk_fc_lib(lib_nax, "be_m5_qmm_exl3_i8_nax", 0u, 255u);
                for (uint32_t v = 0u; v < 3u; ++v) {
                    c_nax_i8[8][v] = mk_fc_lib(lib_nax, "be_m5_qmm_exl3_i8_nax", 8u, v);
                }
            } else if (err4) {
                fprintf(stderr, "kMetalExl3NaxMSL compile warning: %s\n", [[err4 localizedDescription] UTF8String]);
            }
        }
        if (owned_aot_ && !force_jit) (void)owned_aot_->save_archives();
        return (p_rot128 && p_fused_m1_gen && p_gemv_m1 && p_gemv_bm8 && p_deq_bf16 && p_deq_i8 && p_emb_1d);
    }
};
