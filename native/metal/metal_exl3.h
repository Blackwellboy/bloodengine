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
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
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

/* ============================================================================
 * Wave 19 EXL3 Roofline Kernels (Apple7 M1 - Apple10 M5, Metal 3.2):
 *   1. be_m_exl3_fwht128_batched      : 0-SRAM in-place/out-of-place batched FWHT-128 (>350 GB/s)
 *   2. be_m_exl3_fused_fwht_gemv_m1   : In-register FWHT-128 + EXL3 GEMV + H_128*sv + bias (2 KiB GOLD)
 *   3. be_m_exl3_fused_fwht_gemv_m8   : M=2..8 batched verify fused FWHT-128 + EXL3 GEMV (8 KiB GOLD)
 *   4. be_m_exl3_fused_fgu_gemv_m1    : Fused Gate + Up + SiLU/GELU EXL3 M=1 GEMV (4 KiB GOLD, 1x x read!)
 *   5. be_m3_exl3_qmm_h8x8_32x64      : Direct-register-dequant Metal 3.2 simdgroup_half8x8 GEMM
 * ============================================================================ */

inline float exl3_decode_code_fast(uint state, uint variant) {
    if (variant == 2u) {
        uint p = state * 0x83dcd12du;
        uint s2 = (p & 0x00ff00ffu) + ((p >> 8u) & 0x00ff00ffu);
        uint s = (s2 + (s2 >> 16u)) & 0x3ffu;
        return float(half(fma(float(s), 0.00676727294921875f, -3.453125f)));
    }
    uint p = (variant == 0u) ? (state * 89226354u + 64248484u) : (state * 0xcbac1fedu);
    uint h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h2 = as_type<half2>(h);
    return float(h2.x + h2.y);
}

inline half exl3_decode_code_h(uint state, uint variant) {
    if (variant == 2u) {
        uint p = state * 0x83dcd12du;
        uint s2 = (p & 0x00ff00ffu) + ((p >> 8u) & 0x00ff00ffu);
        uint s = (s2 + (s2 >> 16u)) & 0x3ffu;
        return half(fma(float(s), 0.00676727294921875f, -3.453125f));
    }
    uint p = (variant == 0u) ? (state * 89226354u + 64248484u) : (state * 0xcbac1fedu);
    uint h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h2 = as_type<half2>(h);
    return h2.x + h2.y;
}

inline float4 exl3_fwht128_f4(float4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    float v0 = a0 + a2, v1 = a1 + a3, v2 = a0 - a2, v3 = a1 - a3;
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
    return float4(v0, v1, v2, v3);
}

inline float exl3_sigmoid_f(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float exl3_silu_f(float x) { return x * exl3_sigmoid_f(x); }
inline float exl3_gelu_tanh_f(float x) {
    float inner = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}
inline float exl3_act_mul(float g, float u, uint ak) {
    if (ak == 1u) return exl3_gelu_tanh_f(g) * u;
    if (ak == 2u) return exl3_silu_f(min(g, 10.0f)) * clamp(u, -10.0f, 10.0f);
    if (ak == 3u) return min(exl3_silu_f(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) return exl3_silu_f(min(g, 20.0f)) * clamp(u, -20.0f, 20.0f);
    return exl3_silu_f(g) * u;
}

/* Wave 19-1: 0-SRAM Batched In-Place/Out-of-Place 1D FWHT-128 + Scale (256t = 8 SGs, >350 GB/s!)
 *   - Hoists su/sv/bias into registers once across rows_per_sg rows; 16 B float4 coalesced R/W
 *   - Safe in-place when inp == out and D_in == D_pad (simdgroup-local 7-stage register butterfly) */
struct Exl3RotBatchedP {
    uint M;
    uint D_in;
    uint D_pad;
    uint mode;
    uint has_bias;
    uint rows_per_sg;
    uint rows_per_tg;
    float scale_mult;
};
kernel void be_m_exl3_fwht128_batched(
    device const float *inp [[buffer(0)]],
    device const float *scale_vec [[buffer(1)]],
    device const float *bias_vec [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Exl3RotBatchedP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n_blks = p.D_pad >> 7u;
    uint blk = (p.rows_per_tg == 0u) ? (tgid.x * 8u + sg) : tgid.x;
    if (blk >= n_blks) return;
    uint base = blk * 128u + lane * 4u;
    bool full4 = (base + 3u < p.D_in);

    float4 s4 = float4(0.0f);
    float4 b4 = float4(0.0f);
    if (p.mode == 0u) {
        if (full4) {
            s4 = (*(device const float4 *)(scale_vec + base)) * p.scale_mult;
        } else {
            if (base + 0u < p.D_in) s4.x = scale_vec[base + 0u] * p.scale_mult;
            if (base + 1u < p.D_in) s4.y = scale_vec[base + 1u] * p.scale_mult;
            if (base + 2u < p.D_in) s4.z = scale_vec[base + 2u] * p.scale_mult;
        }
    } else {
        s4 = (*(device const float4 *)(scale_vec + base)) * p.scale_mult;
        if (p.has_bias != 0u) {
            if (full4) {
                b4 = *(device const float4 *)(bias_vec + base);
            } else {
                if (base + 0u < p.D_in) b4.x = bias_vec[base + 0u];
                if (base + 1u < p.D_in) b4.y = bias_vec[base + 1u];
                if (base + 2u < p.D_in) b4.z = bias_vec[base + 2u];
            }
        }
    }

    uint m_start = (p.rows_per_tg == 0u) ? tgid.y : (tgid.y * p.rows_per_tg + sg);
    uint r_cnt   = (p.rows_per_tg == 0u) ? 1u : p.rows_per_sg;

    for (uint r = 0u; r < r_cnt; ++r) {
        uint m = m_start + r * 8u;
        if (m >= p.M) break;
        if (p.mode == 0u) {
            device const float *xr = inp + ulong(m) * p.D_in;
            float4 x4 = float4(0.0f);
            if (full4) {
                x4 = *(device const float4 *)(xr + base);
            } else {
                if (base + 0u < p.D_in) x4.x = xr[base + 0u];
                if (base + 1u < p.D_in) x4.y = xr[base + 1u];
                if (base + 2u < p.D_in) x4.z = xr[base + 2u];
            }
            float4 h4 = exl3_fwht128_f4(x4 * s4, lane);
            *(device float4 *)(out + ulong(m) * p.D_pad + base) = h4;
        } else {
            float4 y4 = *(device const float4 *)(inp + ulong(m) * p.D_pad + base);
            float4 r4 = exl3_fwht128_f4(y4, lane) * s4;
            if (p.has_bias != 0u) r4 += b4;
            device float *dst = out + ulong(m) * p.D_in;
            if (full4) {
                *(device float4 *)(dst + base) = r4;
            } else {
                if (base + 0u < p.D_in) dst[base + 0u] = r4.x;
                if (base + 1u < p.D_in) dst[base + 1u] = r4.y;
                if (base + 2u < p.D_in) dst[base + 2u] = r4.z;
            }
        }
    }
}

/* Wave 19-2: In-Register Fused FWHT-128 + EXL3 M=1 Decode GEMV (+ optional H_128 * sv + bias)
 *   - Grid: (N_pad / 128, M, 1), TG: 256/512/1024 threads (8/16/32 SGs -> 1/2/4 K-slices x 8 tn-tiles)
 *   - TG SRAM: 2,048 B (s_xh[4][64] float2, XOR-swizzled 0-BC, aliased for output reduction/FWHT!)
 *   - Eliminates 100% of separate be_m_exl3_fwht128_scale dispatches & b_xhad/b_yh DRAM roundtrips! */
struct Exl3FusedFwhtP {
    uint M;
    uint K;
    uint N;
    uint N_pad;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint has_su;
    uint apply_sv;
    uint has_bias;
    float sv_scale;
};
kernel void be_m_exl3_fused_fwht_gemv_m1(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *su_vec [[buffer(2)]],
    device const float *sv_vec [[buffer(3)]],
    device const float *bias_vec [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Exl3FusedFwhtP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint blk128 = tgid.x, m = tgid.y;
    if (blk128 * 8u >= p.tn || m >= p.M) return;

    threadgroup float2 s_xh2[4][64]; /* 2,048 B (4 K-slices x 64 float2 pairs, XOR-swizzled 0-BC) */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = max(1u, nsg >> 3u);
    const uint p_w0 = lane * 2u;
    const uint p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;

    uint tile_n = blk128 * 8u + sg_n;
    bool tn_ok = (tile_n < p.tn);
    device const uint *tp = trellis_u32 + ulong(tn_ok ? tile_n : 0u) * ulong(p.tk) * n_u32;
    device const float *xr = x + ulong(m) * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);

    uint n_kb = p.tk >> 3u;
    for (uint kb0 = 0u; kb0 < n_kb; kb0 += k_slices) {
        uint kb = kb0 + sg_k;
        if (sg_n == 0u && kb < n_kb) {
            uint kbase_x = kb * 128u + off4;
            float4 xv = float4(0.0f);
            if (kbase_x + 3u < p.K) {
                xv = *(device const float4 *)(xr + kbase_x);
                if (p.has_su != 0u) xv *= *(device const float4 *)(su_vec + kbase_x);
            } else {
                if (kbase_x + 0u < p.K) xv.x = xr[kbase_x + 0u] * ((p.has_su != 0u) ? su_vec[kbase_x + 0u] : 1.0f);
                if (kbase_x + 1u < p.K) xv.y = xr[kbase_x + 1u] * ((p.has_su != 0u) ? su_vec[kbase_x + 1u] : 1.0f);
                if (kbase_x + 2u < p.K) xv.z = xr[kbase_x + 2u] * ((p.has_su != 0u) ? su_vec[kbase_x + 2u] : 1.0f);
            }
            float4 hv = exl3_fwht128_f4(xv * kInvSqrt128, lane);
            s_xh2[sg_k][p_w0 ^ sw_w] = hv.xy;
            s_xh2[sg_k][p_w1 ^ sw_w] = hv.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tn_ok && kb < n_kb) {
            uint t_base = kb * 8u;
            uint l3 = lane & 3u;
            if (bits2 == 8u) {
                for (uint tk_loc = 0u; tk_loc < 8u; ++tk_loc) {
                    uint pa = tk_loc * 8u + l3;
                    uint sw = (tk_loc >> 1u) & 1u;
                    float2 xa = s_xh2[sg_k][pa ^ sw];
                    float2 xb = s_xh2[sg_k][(pa + 4u) ^ sw];

                    uint wc = tp[ulong(t_base + tk_loc) * 32u + lane];
                    uint wp = simd_shuffle(wc, prev_lane);
                    a0 = fma(exl3_decode_code_fast(((wp << 20u) | (wc >> 12u)) >> 16u, variant), xa.x,
                         fma(exl3_decode_code_fast(((wp << 24u) | (wc >> 8u))  >> 16u, variant), xa.y,
                         fma(exl3_decode_code_fast(((wp << 28u) | (wc >> 4u))  >> 16u, variant), xb.x,
                         fma(exl3_decode_code_fast(wc >> 16u, variant), xb.y, a0))));
                    a1 = fma(exl3_decode_code_fast((wc >> 12u) & 0xFFFFu, variant), xa.x,
                         fma(exl3_decode_code_fast((wc >> 8u)  & 0xFFFFu, variant), xa.y,
                         fma(exl3_decode_code_fast((wc >> 4u)  & 0xFFFFu, variant), xb.x,
                         fma(exl3_decode_code_fast(wc & 0xFFFFu, variant), xb.y, a1))));
                }
            } else {
                for (uint tk_loc = 0u; tk_loc < 8u; ++tk_loc) {
                    uint pa = tk_loc * 8u + l3;
                    uint sw = (tk_loc >> 1u) & 1u;
                    float2 xa = s_xh2[sg_k][pa ^ sw];
                    float2 xb = s_xh2[sg_k][(pa + 4u) ^ sw];

                    device const uint *pk = tp + ulong(t_base + tk_loc) * n_u32;
                    uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
                    uint u3 = (bits2 > 12u) ? pk[_w3] : 0u;
                    a0 = fma(exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant), xa.x,
                         fma(exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant), xa.y,
                         fma(exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant), xb.x,
                         fma(exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant), xb.y, a0))));
                    a1 = fma(exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant), xa.x,
                         fma(exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant), xa.y,
                         fma(exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant), xb.x,
                         fma(exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant), xb.y, a1))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);

    threadgroup float *s_red = (threadgroup float *)s_xh2;
    if ((lane & 3u) == 0u) {
        uint i0 = sg_n * 16u + tc0;
        uint i1 = i0 + 8u;
        s_red[sg_k * 128u + (i0 ^ (i0 >> 5u))] = tn_ok ? a0 : 0.0f;
        s_red[sg_k * 128u + (i1 ^ (i1 >> 5u))] = tn_ok ? a1 : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        float4 yv = float4(s_red[s0], s_red[s1], s_red[s2], s_red[s3]);
        for (uint ks = 1u; ks < k_slices; ++ks) {
            threadgroup const float *sr = s_red + ks * 128u;
            yv += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
        }
        uint base = blk128 * 128u + off4;
        if (p.apply_sv == 0u) {
            *(device float4 *)(y + ulong(m) * p.N_pad + base) = yv * p.sv_scale;
            return;
        }
        float4 hv = exl3_fwht128_f4(yv, lane);
        float4 sv4 = (*(device const float4 *)(sv_vec + base)) * p.sv_scale;
        float4 r4 = hv * sv4;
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

/* Wave 19-3: Batched Verify M=2..8 Fused FWHT-128 + EXL3 Trellis GEMV (+ optional H_128 * sv + bias)
 *   - Grid: (N_pad / 128, (M + 7) / 8, 1), TG: 256/512 threads (8/16 SGs -> 1/2 K-slices x 8 tn-tiles)
 *   - TG SRAM: 8,192 B <= 8 KiB GOLD (s_xh2[2][8][64] float2, XOR-swizzled 0-BC, aliased for output!)
 *   - All 8 SGs per K-slice transform all mc <= 8 M-rows in parallel -> unpack trellis ONCE across 8 rows! */
kernel void be_m_exl3_fused_fwht_gemv_m8(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *su_vec [[buffer(2)]],
    device const float *sv_vec [[buffer(3)]],
    device const float *bias_vec [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Exl3FusedFwhtP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint blk128 = tgid.x, m0 = tgid.y * 8u;
    if (blk128 * 8u >= p.tn || m0 >= p.M) return;

    threadgroup float2 s_xh2[2][8][64]; /* 8,192 B <= 8 KiB GOLD! */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint mc = min(8u, p.M - m0);
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = min(2u, max(1u, nsg >> 3u));
    const uint p_w0 = lane * 2u;
    const uint p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;

    uint tile_n = blk128 * 8u + sg_n;
    bool tn_ok = (tile_n < p.tn);
    device const uint *tp = trellis_u32 + ulong(tn_ok ? tile_n : 0u) * ulong(p.tk) * n_u32;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f, a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f, a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;
    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);

    uint n_kb = p.tk >> 3u;
    for (uint kb0 = 0u; kb0 < n_kb; kb0 += k_slices) {
        uint kb = kb0 + sg_k;
        if (sg_n < mc && kb < n_kb) {
            device const float *xr = x + ulong(m0 + sg_n) * p.K;
            uint kbase_x = kb * 128u + off4;
            float4 xv = float4(0.0f);
            if (kbase_x + 3u < p.K) {
                xv = *(device const float4 *)(xr + kbase_x);
                if (p.has_su != 0u) xv *= *(device const float4 *)(su_vec + kbase_x);
            } else {
                if (kbase_x + 0u < p.K) xv.x = xr[kbase_x + 0u] * ((p.has_su != 0u) ? su_vec[kbase_x + 0u] : 1.0f);
                if (kbase_x + 1u < p.K) xv.y = xr[kbase_x + 1u] * ((p.has_su != 0u) ? su_vec[kbase_x + 1u] : 1.0f);
                if (kbase_x + 2u < p.K) xv.z = xr[kbase_x + 2u] * ((p.has_su != 0u) ? su_vec[kbase_x + 2u] : 1.0f);
            }
            float4 hv = exl3_fwht128_f4(xv * kInvSqrt128, lane);
            s_xh2[sg_k][sg_n][p_w0 ^ sw_w] = hv.xy;
            s_xh2[sg_k][sg_n][p_w1 ^ sw_w] = hv.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tn_ok && kb < n_kb) {
            uint t_base = kb * 8u;
            uint l3 = lane & 3u;
            for (uint tk_loc = 0u; tk_loc < 8u; ++tk_loc) {
                uint t = t_base + tk_loc;
                float w0, w1, w2, w3, w4, w5, w6, w7;
                if (bits2 == 8u) {
                    uint wc = tp[ulong(t) * 32u + lane];
                    uint wp = simd_shuffle(wc, prev_lane);
                    w0 = exl3_decode_code_fast(((wp << 20u) | (wc >> 12u)) >> 16u, variant);
                    w1 = exl3_decode_code_fast(((wp << 24u) | (wc >> 8u))  >> 16u, variant);
                    w2 = exl3_decode_code_fast(((wp << 28u) | (wc >> 4u))  >> 16u, variant);
                    w3 = exl3_decode_code_fast(wc >> 16u, variant);
                    w4 = exl3_decode_code_fast((wc >> 12u) & 0xFFFFu, variant);
                    w5 = exl3_decode_code_fast((wc >> 8u)  & 0xFFFFu, variant);
                    w6 = exl3_decode_code_fast((wc >> 4u)  & 0xFFFFu, variant);
                    w7 = exl3_decode_code_fast(wc & 0xFFFFu, variant);
                } else {
                    device const uint *pk = tp + ulong(t) * n_u32;
                    uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
                    uint u3 = (bits2 > 12u) ? pk[_w3] : 0u;
                    w0 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant);
                    w1 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant);
                    w2 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant);
                    w3 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant);
                    w4 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant);
                    w5 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant);
                    w6 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant);
                    w7 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant);
                }
                uint pa = tk_loc * 8u + l3;
                uint sw = (tk_loc >> 1u) & 1u;
                uint ia = pa ^ sw;
                uint ib = (pa + 4u) ^ sw;
                #define EXL3_M8_MAC_UNCOND(R, A0, A1) do { \
                    float2 xa = s_xh2[sg_k][(R)][ia]; \
                    float2 xb = s_xh2[sg_k][(R)][ib]; \
                    (A0) = fma(w0, xa.x, fma(w1, xa.y, fma(w2, xb.x, fma(w3, xb.y, (A0))))); \
                    (A1) = fma(w4, xa.x, fma(w5, xa.y, fma(w6, xb.x, fma(w7, xb.y, (A1))))); \
                } while (0)
                if (mc == 8u) {
                    EXL3_M8_MAC_UNCOND(0u, a0_0, a1_0); EXL3_M8_MAC_UNCOND(1u, a0_1, a1_1);
                    EXL3_M8_MAC_UNCOND(2u, a0_2, a1_2); EXL3_M8_MAC_UNCOND(3u, a0_3, a1_3);
                    EXL3_M8_MAC_UNCOND(4u, a0_4, a1_4); EXL3_M8_MAC_UNCOND(5u, a0_5, a1_5);
                    EXL3_M8_MAC_UNCOND(6u, a0_6, a1_6); EXL3_M8_MAC_UNCOND(7u, a0_7, a1_7);
                } else {
                    if (0u < mc) EXL3_M8_MAC_UNCOND(0u, a0_0, a1_0);
                    if (1u < mc) EXL3_M8_MAC_UNCOND(1u, a0_1, a1_1);
                    if (2u < mc) EXL3_M8_MAC_UNCOND(2u, a0_2, a1_2);
                    if (3u < mc) EXL3_M8_MAC_UNCOND(3u, a0_3, a1_3);
                    if (4u < mc) EXL3_M8_MAC_UNCOND(4u, a0_4, a1_4);
                    if (5u < mc) EXL3_M8_MAC_UNCOND(5u, a0_5, a1_5);
                    if (6u < mc) EXL3_M8_MAC_UNCOND(6u, a0_6, a1_6);
                }
                #undef EXL3_M8_MAC_UNCOND
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *s_red = (threadgroup float *)s_xh2;
    uint i0 = sg_n * 16u + tc0;
    uint i1 = i0 + 8u;
    uint sw0 = i0 ^ (i0 >> 5u);
    uint sw1 = i1 ^ (i1 >> 5u);
    #define EXL3_M8_ST_ROW(R, A0, A1) do { \
        (A0) += simd_shuffle_xor((A0), 1); (A0) += simd_shuffle_xor((A0), 2); \
        (A1) += simd_shuffle_xor((A1), 1); (A1) += simd_shuffle_xor((A1), 2); \
        if ((R) < mc && (lane & 3u) == 0u) { \
            s_red[(sg_k * 8u + (R)) * 128u + sw0] = tn_ok ? (A0) : 0.0f; \
            s_red[(sg_k * 8u + (R)) * 128u + sw1] = tn_ok ? (A1) : 0.0f; \
        } \
    } while (0)
    EXL3_M8_ST_ROW(0u, a0_0, a1_0); EXL3_M8_ST_ROW(1u, a0_1, a1_1);
    EXL3_M8_ST_ROW(2u, a0_2, a1_2); EXL3_M8_ST_ROW(3u, a0_3, a1_3);
    EXL3_M8_ST_ROW(4u, a0_4, a1_4); EXL3_M8_ST_ROW(5u, a0_5, a1_5);
    EXL3_M8_ST_ROW(6u, a0_6, a1_6); EXL3_M8_ST_ROW(7u, a0_7, a1_7);
    #undef EXL3_M8_ST_ROW
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_k == 0u && sg_n < mc) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        threadgroup const float *sy0 = s_red + sg_n * 128u;
        float4 yv = float4(sy0[s0], sy0[s1], sy0[s2], sy0[s3]);
        if (k_slices > 1u) {
            threadgroup const float *sy1 = s_red + (8u + sg_n) * 128u;
            yv += float4(sy1[s0], sy1[s1], sy1[s2], sy1[s3]);
        }
        uint base = blk128 * 128u + off4;
        if (p.apply_sv == 0u) {
            *(device float4 *)(y + ulong(m0 + sg_n) * p.N_pad + base) = yv * p.sv_scale;
            return;
        }
        float4 hv = exl3_fwht128_f4(yv, lane);
        float4 sv4 = (*(device const float4 *)(sv_vec + base)) * p.sv_scale;
        float4 r4 = hv * sv4;
        device float *dst = y + ulong(m0 + sg_n) * p.N;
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

/* Wave 19-4: Fused Gate + Up + SiLU/GELU EXL3 M=1 Decode GEMV
 *   - Grid: (N_pad / 128, M, 1), TG: 256/512/1024 threads (8/16/32 SGs -> 1/2/4 K-slices x 8 tn-tiles)
 *   - TG SRAM: 4,096 B <= 8 KiB GOLD (s_xh2[4][128] float2, XOR-swizzled 0-BC, 4 float accs/lane!)
 *   - Reads input hidden vector x ONCE -> transforms x*su_gate & x*su_up in registers ->
 *     dots BOTH W_gate and W_up in one launch -> applies H_128*sv + bias + act(g)*u! */
struct Exl3FguP {
    uint M;
    uint K;
    uint N;
    uint N_pad;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint act_kind;     /* 0=SiLU, 1=GELU_tanh, 2..4=clipped SiLU */
    uint same_su;      /* 1 if su_gate == su_up */
    uint has_bias_g;
    uint has_bias_u;
    float sv_scale;
};
kernel void be_m_exl3_fused_fgu_gemv_m1(
    device const uint *gate_u32 [[buffer(0)]],
    device const uint *up_u32 [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *su_gate [[buffer(3)]],
    device const float *su_up [[buffer(4)]],
    device const float *sv_gate [[buffer(5)]],
    device const float *sv_up [[buffer(6)]],
    device const float *bias_gate [[buffer(7)]],
    device const float *bias_up [[buffer(8)]],
    device float *y [[buffer(9)]],
    constant Exl3FguP &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint blk128 = tgid.x, m = tgid.y;
    if (blk128 * 8u >= p.tn || m >= p.M) return;

    threadgroup float2 s_xh2[4][128]; /* 4,096 B: [ks][0..63]=gate xh, [ks][64..127]=up xh */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = max(1u, nsg >> 3u);
    const uint p_w0 = lane * 2u;
    const uint p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;

    uint tile_n = blk128 * 8u + sg_n;
    bool tn_ok = (tile_n < p.tn);
    ulong off_t = ulong(tn_ok ? tile_n : 0u) * ulong(p.tk) * n_u32;
    device const uint *gp = gate_u32 + off_t;
    device const uint *up = up_u32 + off_t;
    device const float *xr = x + ulong(m) * p.K;

    float ga0 = 0.0f, ga1 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f;
    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);

    uint n_kb = p.tk >> 3u;
    for (uint kb0 = 0u; kb0 < n_kb; kb0 += k_slices) {
        uint kb = kb0 + sg_k;
        if (sg_n == 0u && kb < n_kb) {
            uint kbase_x = kb * 128u + off4;
            float4 xv = float4(0.0f);
            float4 sug = float4(0.0f);
            float4 suu = float4(0.0f);
            if (kbase_x + 3u < p.K) {
                xv = *(device const float4 *)(xr + kbase_x);
                sug = *(device const float4 *)(su_gate + kbase_x);
                if (p.same_su == 0u) suu = *(device const float4 *)(su_up + kbase_x);
            } else {
                if (kbase_x + 0u < p.K) { xv.x = xr[kbase_x + 0u]; sug.x = su_gate[kbase_x + 0u]; if (p.same_su == 0u) suu.x = su_up[kbase_x + 0u]; }
                if (kbase_x + 1u < p.K) { xv.y = xr[kbase_x + 1u]; sug.y = su_gate[kbase_x + 1u]; if (p.same_su == 0u) suu.y = su_up[kbase_x + 1u]; }
                if (kbase_x + 2u < p.K) { xv.z = xr[kbase_x + 2u]; sug.z = su_gate[kbase_x + 2u]; if (p.same_su == 0u) suu.z = su_up[kbase_x + 2u]; }
            }
            float4 xvs = xv * kInvSqrt128;
            float4 hg = exl3_fwht128_f4(xvs * sug, lane);
            s_xh2[sg_k][p_w0 ^ sw_w] = hg.xy;
            s_xh2[sg_k][p_w1 ^ sw_w] = hg.zw;
            if (p.same_su == 0u) {
                float4 hu = exl3_fwht128_f4(xvs * suu, lane);
                s_xh2[sg_k][64u + (p_w0 ^ sw_w)] = hu.xy;
                s_xh2[sg_k][64u + (p_w1 ^ sw_w)] = hu.zw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tn_ok && kb < n_kb) {
            uint t_base = kb * 8u;
            uint l3 = lane & 3u;
            uint u_off = (p.same_su != 0u) ? 0u : 64u;
            if (bits2 == 8u) {
                for (uint tk_loc = 0u; tk_loc < 8u; ++tk_loc) {
                    uint pa = tk_loc * 8u + l3;
                    uint sw = (tk_loc >> 1u) & 1u;
                    uint ia = pa ^ sw, ib = (pa + 4u) ^ sw;
                    float2 xga = s_xh2[sg_k][ia], xgb = s_xh2[sg_k][ib];
                    float2 xua = s_xh2[sg_k][u_off + ia], xub = s_xh2[sg_k][u_off + ib];

                    ulong toff = ulong(t_base + tk_loc) * 32u + lane;
                    uint gwc = gp[toff], uwc = up[toff];
                    uint gwp = simd_shuffle(gwc, prev_lane);
                    uint uwp = simd_shuffle(uwc, prev_lane);

                    ga0 = fma(exl3_decode_code_fast(((gwp << 20u) | (gwc >> 12u)) >> 16u, variant), xga.x,
                          fma(exl3_decode_code_fast(((gwp << 24u) | (gwc >> 8u))  >> 16u, variant), xga.y,
                          fma(exl3_decode_code_fast(((gwp << 28u) | (gwc >> 4u))  >> 16u, variant), xgb.x,
                          fma(exl3_decode_code_fast(gwc >> 16u, variant), xgb.y, ga0))));
                    ga1 = fma(exl3_decode_code_fast((gwc >> 12u) & 0xFFFFu, variant), xga.x,
                          fma(exl3_decode_code_fast((gwc >> 8u)  & 0xFFFFu, variant), xga.y,
                          fma(exl3_decode_code_fast((gwc >> 4u)  & 0xFFFFu, variant), xgb.x,
                          fma(exl3_decode_code_fast(gwc & 0xFFFFu, variant), xgb.y, ga1))));

                    ua0 = fma(exl3_decode_code_fast(((uwp << 20u) | (uwc >> 12u)) >> 16u, variant), xua.x,
                          fma(exl3_decode_code_fast(((uwp << 24u) | (uwc >> 8u))  >> 16u, variant), xua.y,
                          fma(exl3_decode_code_fast(((uwp << 28u) | (uwc >> 4u))  >> 16u, variant), xub.x,
                          fma(exl3_decode_code_fast(uwc >> 16u, variant), xub.y, ua0))));
                    ua1 = fma(exl3_decode_code_fast((uwc >> 12u) & 0xFFFFu, variant), xua.x,
                          fma(exl3_decode_code_fast((uwc >> 8u)  & 0xFFFFu, variant), xua.y,
                          fma(exl3_decode_code_fast((uwc >> 4u)  & 0xFFFFu, variant), xub.x,
                          fma(exl3_decode_code_fast(uwc & 0xFFFFu, variant), xub.y, ua1))));
                }
            } else {
                for (uint tk_loc = 0u; tk_loc < 8u; ++tk_loc) {
                    uint pa = tk_loc * 8u + l3;
                    uint sw = (tk_loc >> 1u) & 1u;
                    uint ia = pa ^ sw, ib = (pa + 4u) ^ sw;
                    float2 xga = s_xh2[sg_k][ia], xgb = s_xh2[sg_k][ib];
                    float2 xua = s_xh2[sg_k][u_off + ia], xub = s_xh2[sg_k][u_off + ib];
                    ulong toff = ulong(t_base + tk_loc) * n_u32;

                    #define EXL3_FGU_DOT_WIN(PTR, XA, XB, A0, A1) do { \
                        device const uint *_pk = (PTR) + toff; \
                        uint _u0 = _pk[_w0], _u1 = _pk[_w1], _u2 = _pk[_w2]; \
                        uint _u3 = (bits2 > 12u) ? _pk[_w3] : 0u; \
                        (A0) = fma(exl3_decode_code_fast(exl3_win_state(_u0, _u1, _u2, _u3, _b0 + _d0, bits2), variant), (XA).x, \
                               fma(exl3_decode_code_fast(exl3_win_state(_u0, _u1, _u2, _u3, _b0 + _d1, bits2), variant), (XA).y, \
                               fma(exl3_decode_code_fast(exl3_win_state(_u0, _u1, _u2, _u3, _b0 + _d2, bits2), variant), (XB).x, \
                               fma(exl3_decode_code_fast(exl3_win_state(_u0, _u1, _u2, _u3, _b0 + _d3, bits2), variant), (XB).y, (A0))))); \
                        (A1) = fma(exl3_decode_code_fast(exl3_win_state(_u0, _u1, _u2, _u3, _b0 + _d4, bits2), variant), (XA).x, \
                               fma(exl3_decode_code_fast(exl3_win_state(_u0, _u1, _u2, _u3, _b0 + _d5, bits2), variant), (XA).y, \
                               fma(exl3_decode_code_fast(exl3_win_state(_u0, _u1, _u2, _u3, _b0 + _d6, bits2), variant), (XB).x, \
                               fma(exl3_decode_code_fast(exl3_win_state(_u0, _u1, _u2, _u3, _b0 + _d7, bits2), variant), (XB).y, (A1))))); \
                    } while (0)
                    EXL3_FGU_DOT_WIN(gp, xga, xgb, ga0, ga1);
                    EXL3_FGU_DOT_WIN(up, xua, xub, ua0, ua1);
                    #undef EXL3_FGU_DOT_WIN
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ga0 += simd_shuffle_xor(ga0, 1); ga0 += simd_shuffle_xor(ga0, 2);
    ga1 += simd_shuffle_xor(ga1, 1); ga1 += simd_shuffle_xor(ga1, 2);
    ua0 += simd_shuffle_xor(ua0, 1); ua0 += simd_shuffle_xor(ua0, 2);
    ua1 += simd_shuffle_xor(ua1, 1); ua1 += simd_shuffle_xor(ua1, 2);

    threadgroup float *s_red = (threadgroup float *)s_xh2;
    if ((lane & 3u) == 0u) {
        uint i0 = sg_n * 16u + tc0;
        uint i1 = i0 + 8u;
        uint s0 = i0 ^ (i0 >> 5u), s1 = i1 ^ (i1 >> 5u);
        s_red[sg_k * 256u + s0] = tn_ok ? ga0 : 0.0f;
        s_red[sg_k * 256u + s1] = tn_ok ? ga1 : 0.0f;
        s_red[sg_k * 256u + 128u + s0] = tn_ok ? ua0 : 0.0f;
        s_red[sg_k * 256u + 128u + s1] = tn_ok ? ua1 : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        float4 yg = float4(s_red[s0], s_red[s1], s_red[s2], s_red[s3]);
        float4 yu = float4(s_red[128u + s0], s_red[128u + s1], s_red[128u + s2], s_red[128u + s3]);
        for (uint ks = 1u; ks < k_slices; ++ks) {
            threadgroup const float *sr = s_red + ks * 256u;
            yg += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
            yu += float4(sr[128u + s0], sr[128u + s1], sr[128u + s2], sr[128u + s3]);
        }
        uint base = blk128 * 128u + off4;
        float4 g4 = exl3_fwht128_f4(yg, lane) * ((*(device const float4 *)(sv_gate + base)) * p.sv_scale);
        float4 u4 = exl3_fwht128_f4(yu, lane) * ((*(device const float4 *)(sv_up   + base)) * p.sv_scale);
        if (p.has_bias_g != 0u) {
            if (base + 0u < p.N) g4.x += bias_gate[base + 0u];
            if (base + 1u < p.N) g4.y += bias_gate[base + 1u];
            if (base + 2u < p.N) g4.z += bias_gate[base + 2u];
            if (base + 3u < p.N) g4.w += bias_gate[base + 3u];
        }
        if (p.has_bias_u != 0u) {
            if (base + 0u < p.N) u4.x += bias_up[base + 0u];
            if (base + 1u < p.N) u4.y += bias_up[base + 1u];
            if (base + 2u < p.N) u4.z += bias_up[base + 2u];
            if (base + 3u < p.N) u4.w += bias_up[base + 3u];
        }
        float4 r4 = float4(exl3_act_mul(g4.x, u4.x, p.act_kind),
                           exl3_act_mul(g4.y, u4.y, p.act_kind),
                           exl3_act_mul(g4.z, u4.z, p.act_kind),
                           exl3_act_mul(g4.w, u4.w, p.act_kind));
        device float *dst = y + ulong(m) * p.N;
        if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = r4;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = r4.x;
            if (base + 1u < p.N) dst[base + 1u] = r4.y;
            if (base + 2u < p.N) dst[base + 2u] = r4.z;
        }
    }
}

/* Wave 19-5: Direct-Register-Dequant Metal 3.2 simdgroup_half8x8 EXL3 Prefill GEMM (M1-M5)
 *   - BM=32, BN=64, BK=32, 4 SGs (128t, 2x2 SG grid -> 8 float8x8 accs = 0 B alloca!)
 *   - +8-padded half tiles: sX[32*40] (2,560 B) + transposed sW[32*72] (4,608 B) = 7,168 B <= 8 KiB GOLD!
 *   - Zero-BC half2 SIMD-transpose store into sW -> non-transposed simdgroup_load (eliminates 100% of
 *     be_m_exl3_deq_tile_bf16 DRAM micro-tile roundtrips with exact FP16 codebook precision!) */
struct Exl3M3H8P {
    uint M;
    uint K;
    uint N_pad;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint n0_tile;
    uint tn_loc;
    uint out_ld;
    float x_scale;
    float out_scale;
};
kernel void be_m3_exl3_qmm_h8x8_32x64(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device float *y_h [[buffer(2)]],
    constant Exl3M3H8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 40] __attribute__((aligned(16))); /* 2,560 B (aliased for sEdge) */
    threadgroup half sW[32 * 72] __attribute__((aligned(16))); /* 4,608 B -> Total = 7,168 B <= 8 KiB! */

    uint loc_tn_base = tgid.x * 4u;
    uint m0 = tgid.y * 32u;
    if (loc_tn_base >= p.tn_loc || m0 >= p.M) return;

    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const uint r0 = sg * 16u + tc0;
    const uint r1 = r0 + 8u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;

    uint loc_tn = loc_tn_base + sg;
    uint tn_tile = p.n0_tile + loc_tn;
    bool tn_ok = (loc_tn < p.tn_loc) && (tn_tile < p.tn);
    uint xr0 = sg + (lane >> 3u) * 4u;
    uint xr1 = xr0 + 16u;
    uint xc4 = (lane & 7u) << 2u;
    bool ok_x0 = (m0 + xr0 < p.M);
    bool ok_x1 = (m0 + xr1 < p.M);
    float x_sc = p.x_scale;
    bool unit_xsc = (x_sc == 1.0f);
    ulong tile_stride = ulong(p.tk) * n_u32;
    device const uint *tp = trellis_u32 + ulong(tn_ok ? tn_tile : 0u) * tile_stride;
    device const float *xp0 = x_h + ulong(ok_x0 ? (m0 + xr0) : 0u) * p.K + xc4;
    device const float *xp1 = x_h + ulong(ok_x1 ? (m0 + xr1) : 0u) * p.K + xc4;

    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 vx0 = ok_x0 ? *(device const float4 *)(xp0 + k0) : float4(0.0f);
        float4 vx1 = ok_x1 ? *(device const float4 *)(xp1 + k0) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 40u + xc4) = half4(clamp(unit_xsc ? vx0 : (vx0 * x_sc), -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 40u + xc4) = half4(clamp(unit_xsc ? vx1 : (vx1 * x_sc), -65504.0f, 65504.0f));

        uint tk0 = k0 >> 4u;
        for (uint kt = 0u; kt < 2u; ++kt) {
            uint kbase = kt * 16u + k_off;
            if (tn_ok) {
                device const uint *pk = tp + ulong(tk0 + kt) * n_u32;
                if (bits2 == 8u) {
                    uint wc = pk[lane], wp = simd_shuffle(wc, prev_lane);
                    sW[(kbase + 0u) * 72u + r0] = exl3_decode_code_h(((wp << 20u) | (wc >> 12u)) >> 16u, variant);
                    sW[(kbase + 1u) * 72u + r0] = exl3_decode_code_h(((wp << 24u) | (wc >> 8u))  >> 16u, variant);
                    sW[(kbase + 8u) * 72u + r0] = exl3_decode_code_h(((wp << 28u) | (wc >> 4u))  >> 16u, variant);
                    sW[(kbase + 9u) * 72u + r0] = exl3_decode_code_h(wc >> 16u, variant);
                    sW[(kbase + 0u) * 72u + r1] = exl3_decode_code_h((wc >> 12u) & 0xFFFFu, variant);
                    sW[(kbase + 1u) * 72u + r1] = exl3_decode_code_h((wc >> 8u)  & 0xFFFFu, variant);
                    sW[(kbase + 8u) * 72u + r1] = exl3_decode_code_h((wc >> 4u)  & 0xFFFFu, variant);
                    sW[(kbase + 9u) * 72u + r1] = exl3_decode_code_h(wc & 0xFFFFu, variant);
                } else {
                    uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
                    uint u3 = (bits2 > 12u) ? pk[_w3] : 0u;
                    sW[(kbase + 0u) * 72u + r0] = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant);
                    sW[(kbase + 1u) * 72u + r0] = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant);
                    sW[(kbase + 8u) * 72u + r0] = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant);
                    sW[(kbase + 9u) * 72u + r0] = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant);
                    sW[(kbase + 0u) * 72u + r1] = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant);
                    sW[(kbase + 1u) * 72u + r1] = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant);
                    sW[(kbase + 8u) * 72u + r1] = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant);
                    sW[(kbase + 9u) * 72u + r1] = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant);
                }
            } else {
                sW[(kbase + 0u) * 72u + r0] = 0.0h;
                sW[(kbase + 1u) * 72u + r0] = 0.0h;
                sW[(kbase + 8u) * 72u + r0] = 0.0h;
                sW[(kbase + 9u) * 72u + r0] = 0.0h;
                sW[(kbase + 0u) * 72u + r1] = 0.0h;
                sW[(kbase + 1u) * 72u + r1] = 0.0h;
                sW[(kbase + 8u) * 72u + r1] = 0.0h;
                sW[(kbase + 9u) * 72u + r1] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 40u + ks, 40u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 40u + ks, 40u);
            simdgroup_load(mb0, sW + ks * 72u + sg_n * 32u + 0u, 72u);
            simdgroup_load(mb1, sW + ks * 72u + sg_n * 32u + 8u, 72u);
            simdgroup_load(mb2, sW + ks * 72u + sg_n * 32u + 16u, 72u);
            simdgroup_load(mb3, sW + ks * 72u + sg_n * 32u + 24u, 72u);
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

    uint out_c0 = p.n0_tile * 16u;
    uint n_lim = min(p.tn_loc * 16u, p.N_pad - out_c0);
    uint out_ld = (p.out_ld != 0u) ? p.out_ld : p.N_pad;
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u;
    uint on0 = loc_tn_base * 16u + sg_n * 32u;
    float o_sc = p.out_scale;
    bool unit_sc = (o_sc == 1.0f);

    if (unit_sc && om1 + 8u <= p.M && on0 + 32u <= n_lim) {
        simdgroup_store(c00, y_h + ulong(om0) * out_ld + (out_c0 + on0 +  0u), out_ld);
        simdgroup_store(c01, y_h + ulong(om0) * out_ld + (out_c0 + on0 +  8u), out_ld);
        simdgroup_store(c02, y_h + ulong(om0) * out_ld + (out_c0 + on0 + 16u), out_ld);
        simdgroup_store(c03, y_h + ulong(om0) * out_ld + (out_c0 + on0 + 24u), out_ld);
        simdgroup_store(c10, y_h + ulong(om1) * out_ld + (out_c0 + on0 +  0u), out_ld);
        simdgroup_store(c11, y_h + ulong(om1) * out_ld + (out_c0 + on0 +  8u), out_ld);
        simdgroup_store(c12, y_h + ulong(om1) * out_ld + (out_c0 + on0 + 16u), out_ld);
        simdgroup_store(c13, y_h + ulong(om1) * out_ld + (out_c0 + on0 + 24u), out_ld);
    } else {
        threadgroup float *sEdge = (threadgroup float *)sX;
        #define EXL3_M3_STORE_EDGE(ACC, OM, ON) do { \
            if ((OM) < p.M && (ON) < n_lim) { \
                simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((OM) + er < p.M && (ON) + ec < n_lim) \
                        y_h[ulong((OM) + er) * out_ld + (out_c0 + (ON) + ec)] = sEdge[sg * 64u + e] * o_sc; \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } while (0)
        EXL3_M3_STORE_EDGE(c00, om0, on0 +  0u); EXL3_M3_STORE_EDGE(c01, om0, on0 +  8u);
        EXL3_M3_STORE_EDGE(c02, om0, on0 + 16u); EXL3_M3_STORE_EDGE(c03, om0, on0 + 24u);
        EXL3_M3_STORE_EDGE(c10, om1, on0 +  0u); EXL3_M3_STORE_EDGE(c11, om1, on0 +  8u);
        EXL3_M3_STORE_EDGE(c12, om1, on0 + 16u); EXL3_M3_STORE_EDGE(c13, om1, on0 + 24u);
        #undef EXL3_M3_STORE_EDGE
    }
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
    id<MTLComputePipelineState> p_rot128_batched = nil;
    id<MTLComputePipelineState> p_fused_m1_gen = nil;
    id<MTLComputePipelineState> p_fused_m1_b8[3] = {nil, nil, nil};
    id<MTLComputePipelineState> p_fused_fwht_m1 = nil;
    id<MTLComputePipelineState> p_fused_fwht_m8 = nil;
    id<MTLComputePipelineState> p_fused_fgu_m1 = nil;
    id<MTLComputePipelineState> p_m3_h8x8 = nil;
    id<MTLComputePipelineState> p_gemv_m1 = nil;
    id<MTLComputePipelineState> p_gemv_m1_b8[3] = {nil, nil, nil};
    id<MTLComputePipelineState> p_gemv_bm8 = nil;
    id<MTLComputePipelineState> p_deq_bf16 = nil;
    id<MTLComputePipelineState> p_deq_i8 = nil;
    id<MTLComputePipelineState> p_nax_i8 = nil;
    id<MTLComputePipelineState> p_emb_1d = nil;
    /* Lazy-cached per-(bits2=2..16, variant=0..2) specialized PSOs (0 startup bloat!) */
    id<MTLComputePipelineState> c_fused_m1[17][3]      = {};
    id<MTLComputePipelineState> c_fused_fwht_m1[17][3] = {};
    id<MTLComputePipelineState> c_fused_fwht_m8[17][3] = {};
    id<MTLComputePipelineState> c_fused_fgu_m1[17][3]  = {};
    id<MTLComputePipelineState> c_m3_h8x8[17][3]       = {};
    id<MTLComputePipelineState> c_gemv_m1[17][3]       = {};
    id<MTLComputePipelineState> c_gemv_bm8[17][3]      = {};
    id<MTLComputePipelineState> c_deq_bf16[17][3]      = {};
    id<MTLComputePipelineState> c_deq_i8[17][3]        = {};
    id<MTLComputePipelineState> c_nax_i8[17][3]        = {};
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
    id<MTLComputePipelineState> get_fused_fwht_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_fused_fwht_m1[b2][var]) c_fused_fwht_m1[b2][var] = mk_fc("be_m_exl3_fused_fwht_gemv_m1", b2, var);
            if (c_fused_fwht_m1[b2][var]) return c_fused_fwht_m1[b2][var];
        }
        return p_fused_fwht_m1;
    }
    id<MTLComputePipelineState> get_fused_fwht_m8(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_fused_fwht_m8[b2][var]) c_fused_fwht_m8[b2][var] = mk_fc("be_m_exl3_fused_fwht_gemv_m8", b2, var);
            if (c_fused_fwht_m8[b2][var]) return c_fused_fwht_m8[b2][var];
        }
        return p_fused_fwht_m8;
    }
    id<MTLComputePipelineState> get_fused_fgu_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_fused_fgu_m1[b2][var]) c_fused_fgu_m1[b2][var] = mk_fc("be_m_exl3_fused_fgu_gemv_m1", b2, var);
            if (c_fused_fgu_m1[b2][var]) return c_fused_fgu_m1[b2][var];
        }
        return p_fused_fgu_m1;
    }
    id<MTLComputePipelineState> get_m3_h8x8(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_m3_h8x8[b2][var]) c_m3_h8x8[b2][var] = mk_fc("be_m3_exl3_qmm_h8x8_32x64", b2, var);
            if (c_m3_h8x8[b2][var]) return c_m3_h8x8[b2][var];
        }
        return p_m3_h8x8;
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
        p_rot128         = mk("be_m_exl3_fwht128_scale");
        p_rot128_qi8     = mk("be_m_exl3_fwht128_quant_i8");
        p_rot128_batched = mk("be_m_exl3_fwht128_batched");
        p_fused_m1_gen   = mk_fc("be_m_exl3_fused_gemv_m1", 0u, 255u);
        p_fused_fwht_m1  = mk_fc("be_m_exl3_fused_fwht_gemv_m1", 0u, 255u);
        p_fused_fwht_m8  = mk_fc("be_m_exl3_fused_fwht_gemv_m8", 0u, 255u);
        p_fused_fgu_m1   = mk_fc("be_m_exl3_fused_fgu_gemv_m1", 0u, 255u);
        p_m3_h8x8        = mk_fc("be_m3_exl3_qmm_h8x8_32x64", 0u, 255u);
        p_gemv_m1        = mk_fc("be_m_exl3_trellis_gemv_m1", 0u, 255u);
        p_gemv_bm8       = mk_fc("be_m_exl3_trellis_gemv_bm8", 0u, 255u);
        p_deq_bf16       = mk_fc("be_m_exl3_deq_tile_bf16", 0u, 255u);
        p_deq_i8         = mk_fc("be_m_exl3_deq_row_i8", 0u, 255u);
        for (uint32_t v = 0u; v < 3u; ++v) {
            p_fused_m1_b8[v] = c_fused_m1[8][v] = mk_fc("be_m_exl3_fused_gemv_m1", 8u, v);
            p_gemv_m1_b8[v]  = c_gemv_m1[8][v]  = mk_fc("be_m_exl3_trellis_gemv_m1", 8u, v);
        }
        p_emb_1d         = mk("be_m_embed_exl3_1d");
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
        return (p_rot128 && p_rot128_batched && p_fused_m1_gen && p_fused_fwht_m1 &&
                p_fused_fwht_m8 && p_fused_fgu_m1 && p_m3_h8x8 &&
                p_gemv_m1 && p_gemv_bm8 && p_deq_bf16 && p_deq_i8 && p_emb_1d);
    }

    /* =========================================================================
     * Wave 19 Host Dispatch Helpers (100% compatible with existing callers)
     * ========================================================================= */

    bool encode_fwht128_batched(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> inp, NSUInteger inp_off,
        id<MTLBuffer> scale_vec,
        id<MTLBuffer> bias_vec,
        id<MTLBuffer> out, NSUInteger out_off,
        uint32_t M, uint32_t D_in, uint32_t D_pad,
        uint32_t mode, bool has_bias = false,
        float scale_mult = 1.0f) const
    {
        if (!enc || !p_rot128_batched || !inp || !scale_vec || !out || M == 0u || (D_pad & 127u) != 0u) return false;
        const uint32_t n_blks = D_pad >> 7u;
        uint32_t rows_per_sg = 1u;
        uint32_t rows_per_tg = 0u;
        MTLSize grid;
        if (M < 8u) {
            rows_per_tg = 0u;
            grid = MTLSizeMake((n_blks + 7u) >> 3u, M, 1u);
        } else {
            rows_per_sg = 1u;
            rows_per_tg = 8u;
            grid = MTLSizeMake(n_blks, (M + 7u) >> 3u, 1u);
        }
        struct {
            uint32_t M, D_in, D_pad, mode, has_bias, rows_per_sg, rows_per_tg;
            float scale_mult;
        } rp = { M, D_in, D_pad, mode, has_bias ? 1u : 0u, rows_per_sg, rows_per_tg, scale_mult };
        id<MTLBuffer> b_safe = (has_bias && bias_vec) ? bias_vec : scale_vec;
        [enc setComputePipelineState:p_rot128_batched];
        [enc setBuffer:inp offset:inp_off atIndex:0];
        [enc setBuffer:scale_vec offset:0 atIndex:1];
        [enc setBuffer:b_safe offset:0 atIndex:2];
        [enc setBuffer:out offset:out_off atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_fused_gemv_m8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_u32,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_vec,
        id<MTLBuffer> sv_vec,
        id<MTLBuffer> bias_vec,
        id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        bool apply_sv = true, bool has_bias = false,
        bool sv_prescaled = true)
    {
        if (!enc || !trellis_u32 || !x || !y || M == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_fused_fwht_m8(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, tk, tn, bits2, variant, has_su, apply_sv, has_bias;
            float sv_scale;
        } fp = {
            M, K, N, N_pad, tk, tn, bits2, variant,
            su_vec ? 1u : 0u, apply_sv ? 1u : 0u, (apply_sv && has_bias && bias_vec) ? 1u : 0u,
            sv_sc
        };
        id<MTLBuffer> su_safe = su_vec ? su_vec : x;
        id<MTLBuffer> sv_safe = sv_vec ? sv_vec : y;
        id<MTLBuffer> bi_safe = (apply_sv && has_bias && bias_vec) ? bias_vec : sv_safe;
        const uint32_t n_blks = N_pad >> 7u;
        const uint32_t n_kb = K >> 7u;
        uint32_t tg_threads = (n_blks <= 64u && n_kb >= 2u) ? 512u : 256u;
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_threads > max_t) tg_threads = 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_u32 offset:0 atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:su_safe offset:0 atIndex:2];
        [enc setBuffer:sv_safe offset:0 atIndex:3];
        [enc setBuffer:bi_safe offset:0 atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&fp length:sizeof(fp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, (M + 7u) >> 3u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        return true;
    }

    bool encode_fused_gemv_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_u32,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_vec,
        id<MTLBuffer> sv_vec,
        id<MTLBuffer> bias_vec,
        id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        bool apply_sv = true, bool has_bias = false,
        bool sv_prescaled = true)
    {
        if (M >= 2u) {
            return encode_fused_gemv_m8(enc, trellis_u32, x, x_off, su_vec, sv_vec, bias_vec,
                                        y, y_off, M, K, N, N_pad, bits2, variant,
                                        apply_sv, has_bias, sv_prescaled);
        }
        if (!enc || !trellis_u32 || !x || !y || M == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_fused_fwht_m1(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, tk, tn, bits2, variant, has_su, apply_sv, has_bias;
            float sv_scale;
        } fp = {
            M, K, N, N_pad, tk, tn, bits2, variant,
            su_vec ? 1u : 0u, apply_sv ? 1u : 0u, (apply_sv && has_bias && bias_vec) ? 1u : 0u,
            sv_sc
        };
        id<MTLBuffer> su_safe = su_vec ? su_vec : x;
        id<MTLBuffer> sv_safe = sv_vec ? sv_vec : y;
        id<MTLBuffer> bi_safe = (apply_sv && has_bias && bias_vec) ? bias_vec : sv_safe;
        const uint32_t n_blks = N_pad >> 7u;
        const uint32_t n_kb = K >> 7u;
        uint32_t tg_threads = (n_blks <= 64u && n_kb >= 2u) ? 512u : 256u;
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_threads > max_t) tg_threads = 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_u32 offset:0 atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:su_safe offset:0 atIndex:2];
        [enc setBuffer:sv_safe offset:0 atIndex:3];
        [enc setBuffer:bi_safe offset:0 atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&fp length:sizeof(fp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, M, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        return true;
    }

    bool encode_fused_fgu_gemv_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> gate_u32,
        id<MTLBuffer> up_u32,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_gate,
        id<MTLBuffer> su_up,
        id<MTLBuffer> sv_gate,
        id<MTLBuffer> sv_up,
        id<MTLBuffer> bias_gate,
        id<MTLBuffer> bias_up,
        id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        uint32_t act_kind = 0u,
        bool has_bias_g = false, bool has_bias_u = false,
        bool sv_prescaled = true)
    {
        if (!enc || !gate_u32 || !up_u32 || !x || !su_gate || !sv_gate || !sv_up || !y ||
            M == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_fused_fgu_m1(bits2, variant);
        if (!pso) return false;
        id<MTLBuffer> su_u_safe = su_up ? su_up : su_gate;
        const uint32_t same_su = (su_u_safe == su_gate) ? 1u : 0u;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, tk, tn, bits2, variant, act_kind, same_su, has_bias_g, has_bias_u;
            float sv_scale;
        } fp = {
            M, K, N, N_pad, tk, tn, bits2, variant, act_kind, same_su,
            (has_bias_g && bias_gate) ? 1u : 0u,
            (has_bias_u && bias_up) ? 1u : 0u,
            sv_sc
        };
        id<MTLBuffer> bg_safe = (has_bias_g && bias_gate) ? bias_gate : sv_gate;
        id<MTLBuffer> bu_safe = (has_bias_u && bias_up) ? bias_up : sv_up;
        const uint32_t n_blks = N_pad >> 7u;
        const uint32_t n_kb = K >> 7u;
        uint32_t tg_threads = (n_blks <= 64u && n_kb >= 2u) ? 512u : 256u;
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_threads > max_t) tg_threads = 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:gate_u32 offset:0 atIndex:0];
        [enc setBuffer:up_u32 offset:0 atIndex:1];
        [enc setBuffer:x offset:x_off atIndex:2];
        [enc setBuffer:su_gate offset:0 atIndex:3];
        [enc setBuffer:su_u_safe offset:0 atIndex:4];
        [enc setBuffer:sv_gate offset:0 atIndex:5];
        [enc setBuffer:sv_up offset:0 atIndex:6];
        [enc setBuffer:bg_safe offset:0 atIndex:7];
        [enc setBuffer:bu_safe offset:0 atIndex:8];
        [enc setBuffer:y offset:y_off atIndex:9];
        [enc setBytes:&fp length:sizeof(fp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, M, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        return true;
    }

    bool encode_m3_qmm_h8x8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_u32,
        id<MTLBuffer> x_h, NSUInteger x_off,
        id<MTLBuffer> y_h, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        uint32_t n0_tile = 0u, uint32_t tn_loc = 0u,
        uint32_t out_ld = 0u,
        float x_scale = 1.0f, float out_scale = 1.0f)
    {
        if (!enc || !trellis_u32 || !x_h || !y_h || M == 0u || (K & 31u) != 0u || (N_pad & 15u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_m3_h8x8(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const uint32_t loc = (tn_loc != 0u) ? tn_loc : (tn - n0_tile);
        const uint32_t ld = (out_ld != 0u) ? out_ld : N_pad;
        struct {
            uint32_t M, K, N_pad, tk, tn, bits2, variant, n0_tile, tn_loc, out_ld;
            float x_scale, out_scale;
        } mp = { M, K, N_pad, tk, tn, bits2, variant, n0_tile, loc, ld, x_scale, out_scale };
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_u32 offset:0 atIndex:0];
        [enc setBuffer:x_h offset:x_off atIndex:1];
        [enc setBuffer:y_h offset:y_off atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((loc + 3u) >> 2u, (M + 31u) >> 5u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
};

using MetalExl3Ctx = MetalExl3Engine;

/* ============================================================================
 * Built-in Synthetic Parity + Roofline Micro-Benchmark Self-Test (< 45 MB RAM)
 * ============================================================================ */
static inline int be_exl3_wave19_selftest(id<MTLDevice> dev, bool run_bench = true) {
    if (!dev) {
        fprintf(stderr, "[exl3-w19-selftest] FAIL: nil MTLDevice\n");
        return 1;
    }
    MetalExl3Ctx ctx;
    if (!ctx.init(dev, !be_metal_emulate_no_nax())) {
        fprintf(stderr, "[exl3-w19-selftest] FAIL: MetalExl3Ctx::init() failed\n");
        return 1;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!q) return 1;

    auto rng_next = [](uint64_t &st) -> uint32_t {
        st ^= st >> 12u;
        st ^= st << 25u;
        st ^= st >> 27u;
        return (uint32_t)((st * 0x2545F4914F6CDD1DULL) >> 32u);
    };
    auto rng_f32 = [&](uint64_t &st) -> float {
        return ((float)(rng_next(st) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    };
    auto rel_l2 = [](const float *ref, const float *got, size_t n, float *max_abs_out = nullptr) -> double {
        double num = 0.0, den = 0.0;
        float ma = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            double d = (double)got[i] - (double)ref[i];
            num += d * d;
            den += (double)ref[i] * (double)ref[i];
            float ad = fabsf(got[i] - ref[i]);
            if (ad > ma) ma = ad;
        }
        if (max_abs_out) *max_abs_out = ma;
        return (den > 1e-18) ? std::sqrt(num / den) : std::sqrt(num);
    };
    auto cpu_act = [](float g, float u, uint32_t ak) -> float {
        if (ak == 1u) {
            float inner = std::max(-15.0f, std::min(15.0f, 0.7978845608028654f * (g + 0.044715f * g * g * g)));
            return 0.5f * g * (1.0f + std::tanh(inner)) * u;
        }
        float sig = (g >= 0.0f) ? (1.0f / (1.0f + std::exp(-g))) : (std::exp(g) / (1.0f + std::exp(g)));
        return (g * sig) * u;
    };

    const uint32_t test_bpw_bits2[] = { 4u, 6u, 8u, 12u, 16u }; /* 2, 3, 4, 6, 8 bpw */
    const uint32_t n_rates = (uint32_t)(sizeof(test_bpw_bits2) / sizeof(test_bpw_bits2[0]));
    double worst_m1 = 0.0, worst_m8 = 0.0, worst_fgu = 0.0, worst_rot = 0.0, worst_h8 = 0.0;
    bool all_ok = true;

    @autoreleasepool {
        const uint32_t K = 384u;      /* non-512 multiple (3 * 128) tests tail K-blocks! */
        const uint32_t N = 300u;      /* non-128 multiple tests N tail + bias! */
        const uint32_t N_pad = 384u;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const uint32_t M_max = 11u;   /* non-8 multiple tests M8 tail! */

        uint64_t seed = 0x5EED19E3ULL;
        id<MTLBuffer> b_x    = [dev newBufferWithLength:(size_t)M_max * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xh   = [dev newBufferWithLength:(size_t)M_max * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xh2  = [dev newBufferWithLength:(size_t)M_max * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_su_g = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_su_u = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sv_g = [dev newBufferWithLength:(size_t)N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sv_u = [dev newBufferWithLength:(size_t)N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bi_g = [dev newBufferWithLength:(size_t)N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bi_u = [dev newBufferWithLength:(size_t)N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_yh   = [dev newBufferWithLength:(size_t)M_max * N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_yref = [dev newBufferWithLength:(size_t)M_max * N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_yref2= [dev newBufferWithLength:(size_t)M_max * N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ygot = [dev newBufferWithLength:(size_t)M_max * N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dummy= [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];

        float *px = (float *)[b_x contents];
        for (size_t i = 0; i < (size_t)M_max * K; ++i) px[i] = rng_f32(seed);
        float *psug = (float *)[b_su_g contents], *psuu = (float *)[b_su_u contents];
        for (uint32_t i = 0; i < K; ++i) {
            psug[i] = (rng_next(seed) & 1u) ? -1.0f : 1.0f;
            psuu[i] = (rng_next(seed) & 1u) ? -1.0f : 1.0f;
        }
        float *psvg = (float *)[b_sv_g contents], *psvu = (float *)[b_sv_u contents];
        float *pbig = (float *)[b_bi_g contents], *pbiu = (float *)[b_bi_u contents];
        for (uint32_t i = 0; i < N_pad; ++i) {
            psvg[i] = ((rng_next(seed) & 1u) ? -1.0f : 1.0f) * (1.0f / 128.0f);
            psvu[i] = ((rng_next(seed) & 1u) ? -1.0f : 1.0f) * (1.0f / 128.0f);
            pbig[i] = rng_f32(seed) * 0.25f;
            pbiu[i] = rng_f32(seed) * 0.25f;
        }

        /* (A) Verify be_m_exl3_fwht128_batched (out-of-place + in-place) vs be_m_exl3_fwht128_scale */
        for (uint32_t m_case : { 1u, 5u, 11u }) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { m_case, K, K, 0u, 0u };
            [enc setComputePipelineState:ctx.p_rot128];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_su_g offset:0 atIndex:1];
            [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_xh offset:0 atIndex:3];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, m_case, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            std::memcpy([b_xh2 contents], [b_x contents], (size_t)m_case * K * 4u);
            ctx.encode_fwht128_batched(enc, b_xh2, 0, b_su_g, b_dummy, b_xh2, 0, m_case, K, K, 0u, false, 1.0f);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double er = rel_l2((const float *)[b_xh contents], (const float *)[b_xh2 contents], (size_t)m_case * K);
            if (er > worst_rot) worst_rot = er;
            if (er > 1e-5) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL rot128_batched M=%u err=%.3e\n", m_case, er); }
        }

        /* (B) Sweep bitrates 2, 3, 4, 6, 8 bpw (variants 0, 1, 2 cycling) */
        for (uint32_t ri = 0; ri < n_rates; ++ri) {
            const uint32_t bits2 = test_bpw_bits2[ri];
            const uint32_t variant = ri % 3u;
            const uint32_t n_u32 = bits2 * 4u;
            const size_t wbytes = (size_t)tn * tk * n_u32 * 4u;
            id<MTLBuffer> b_wg = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_wu = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
            uint32_t *pwg = (uint32_t *)[b_wg contents];
            uint32_t *pwu = (uint32_t *)[b_wu contents];
            for (size_t i = 0; i < wbytes / 4u; ++i) {
                pwg[i] = rng_next(seed);
                pwu[i] = rng_next(seed);
            }

            /* (B1) M=1 Fused FWHT+EXL3 GEMV vs Unfused fwht128(0) + trellis_gemv_m1 + fwht128(1) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { 1u, K, K, 0u, 0u };
                [enc setComputePipelineState:ctx.p_rot128];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_su_g offset:0 atIndex:1];
                [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_xh offset:0 atIndex:3];
                [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                    1u, K, N_pad, tk, tn, bits2 * 8u, bits2, variant, 0u, tn
                };
                [enc setComputePipelineState:ctx.get_gemv_m1(bits2, variant)];
                [enc setBuffer:b_wg offset:0 atIndex:0]; [enc setBuffer:b_xh offset:0 atIndex:1];
                [enc setBuffer:b_yh offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tn, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                struct { uint32_t M, D_in, D_pad, mode, hb; } rp1 = { 1u, N, N_pad, 1u, 1u };
                [enc setComputePipelineState:ctx.p_rot128];
                [enc setBuffer:b_yh offset:0 atIndex:0]; [enc setBuffer:b_sv_g offset:0 atIndex:1];
                [enc setBuffer:b_bi_g offset:0 atIndex:2]; [enc setBuffer:b_yref offset:0 atIndex:3];
                [enc setBytes:&rp1 length:sizeof(rp1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N_pad >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                ctx.encode_fused_gemv_m1(enc, b_wg, b_x, 0, b_su_g, b_sv_g, b_bi_g, b_ygot, 0,
                                         1u, K, N, N_pad, bits2, variant, true, true, true);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                double er = rel_l2((const float *)[b_yref contents], (const float *)[b_ygot contents], N);
                if (er > worst_m1) worst_m1 = er;
                if (er > 1e-4) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL fused_m1 bits2=%u var=%u err=%.3e\n", bits2, variant, er); }
            }

            /* (B2) M=11 Batched Verify be_m_exl3_fused_fwht_gemv_m8 vs Unfused bm8 */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { M_max, K, K, 0u, 0u };
                [enc setComputePipelineState:ctx.p_rot128];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_su_g offset:0 atIndex:1];
                [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_xh offset:0 atIndex:3];
                [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, M_max, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                    M_max, K, N_pad, tk, tn, bits2 * 8u, bits2, variant, 0u, tn
                };
                [enc setComputePipelineState:ctx.get_gemv_bm8(bits2, variant)];
                [enc setBuffer:b_wg offset:0 atIndex:0]; [enc setBuffer:b_xh offset:0 atIndex:1];
                [enc setBuffer:b_yh offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tn, (M_max + 7u) >> 3u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                struct { uint32_t M, D_in, D_pad, mode, hb; } rp1 = { M_max, N, N_pad, 1u, 1u };
                [enc setComputePipelineState:ctx.p_rot128];
                [enc setBuffer:b_yh offset:0 atIndex:0]; [enc setBuffer:b_sv_g offset:0 atIndex:1];
                [enc setBuffer:b_bi_g offset:0 atIndex:2]; [enc setBuffer:b_yref offset:0 atIndex:3];
                [enc setBytes:&rp1 length:sizeof(rp1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N_pad >> 7u, M_max, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                ctx.encode_fused_gemv_m8(enc, b_wg, b_x, 0, b_su_g, b_sv_g, b_bi_g, b_ygot, 0,
                                         M_max, K, N, N_pad, bits2, variant, true, true, true);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                double er = rel_l2((const float *)[b_yref contents], (const float *)[b_ygot contents], (size_t)M_max * N);
                if (er > worst_m8) worst_m8 = er;
                if (er > 1e-4) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL fused_m8 bits2=%u var=%u err=%.3e\n", bits2, variant, er); }
            }

            /* (B3) M=1 Fused Gate + Up + SiLU/GELU (distinct su_gate/su_up + bias) */
            for (uint32_t ak = 0u; ak <= 1u; ++ak) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ctx.encode_fused_gemv_m1(enc, b_wg, b_x, 0, b_su_g, b_sv_g, b_bi_g, b_yref, 0,
                                         1u, K, N, N_pad, bits2, variant, true, true, true);
                ctx.encode_fused_gemv_m1(enc, b_wu, b_x, 0, b_su_u, b_sv_u, b_bi_u, b_yref2, 0,
                                         1u, K, N, N_pad, bits2, variant, true, true, true);
                ctx.encode_fused_fgu_gemv_m1(enc, b_wg, b_wu, b_x, 0, b_su_g, b_su_u, b_sv_g, b_sv_u,
                                             b_bi_g, b_bi_u, b_ygot, 0, 1u, K, N, N_pad,
                                             bits2, variant, ak, true, true, true);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::vector<float> ref_fgu(N);
                const float *rg = (const float *)[b_yref contents];
                const float *ru = (const float *)[b_yref2 contents];
                for (uint32_t i = 0; i < N; ++i) ref_fgu[i] = cpu_act(rg[i], ru[i], ak);
                double er = rel_l2(ref_fgu.data(), (const float *)[b_ygot contents], N);
                if (er > worst_fgu) worst_fgu = er;
                if (er > 1e-4) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL fused_fgu bits2=%u ak=%u err=%.3e\n", bits2, ak, er); }
            }

            /* (B4) M3.2 Direct-Register-Dequant be_m3_exl3_qmm_h8x8_32x64 vs FP32 bm8 (exact-half x_h) */
            {
                const uint32_t M_h8 = 37u; /* non-32 multiple tests edge store path! */
                id<MTLBuffer> b_xh_h = [dev newBufferWithLength:(size_t)M_h8 * K * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_yh_ref = [dev newBufferWithLength:(size_t)M_h8 * N_pad * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_yh_got = [dev newBufferWithLength:(size_t)M_h8 * N_pad * 4u options:MTLResourceStorageModeShared];
                float *pxh = (float *)[b_xh_h contents];
                for (size_t i = 0; i < (size_t)M_h8 * K; ++i) {
                    /* Quantize to exact 1/16 grid so half cast is lossless -> isolates kernel arithmetic! */
                    pxh[i] = std::round(rng_f32(seed) * 16.0f) * (1.0f / 16.0f);
                }
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                    M_h8, K, N_pad, tk, tn, bits2 * 8u, bits2, variant, 0u, tn
                };
                [enc setComputePipelineState:ctx.get_gemv_bm8(bits2, variant)];
                [enc setBuffer:b_wg offset:0 atIndex:0]; [enc setBuffer:b_xh_h offset:0 atIndex:1];
                [enc setBuffer:b_yh_ref offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tn, (M_h8 + 7u) >> 3u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                ctx.encode_m3_qmm_h8x8(enc, b_wg, b_xh_h, 0, b_yh_got, 0, M_h8, K, N_pad, bits2, variant);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                double er = rel_l2((const float *)[b_yh_ref contents], (const float *)[b_yh_got contents], (size_t)M_h8 * N_pad);
                if (er > worst_h8) worst_h8 = er;
                if (er > 1e-4) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL m3_h8x8 bits2=%u var=%u err=%.3e\n", bits2, variant, er); }
            }
        }
    }

    printf("EXL3_W19_PARITY status=%s rot128=%.3e fused_m1=%.3e fused_m8=%.3e fused_fgu=%.3e m3_h8x8=%.3e (rates=2,3,4,6,8bpw)\n",
           all_ok ? "PASS" : "FAIL", worst_rot, worst_m1, worst_m8, worst_fgu, worst_h8);

    if (run_bench && all_ok) {
        auto abba_gpu_ms = [&](uint32_t reps_per_cb, uint32_t rounds, auto &&fn_a, auto &&fn_b) -> std::pair<double, double> {
            auto run_one = [&](auto &&fn) -> double {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (uint32_t i = 0; i < reps_per_cb; ++i) fn(enc);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / (double)reps_per_cb;
            };
            for (uint32_t w = 0; w < 3u; ++w) { (void)run_one(fn_a); (void)run_one(fn_b); }
            std::vector<double> ta, tb;
            ta.reserve(rounds * 2u); tb.reserve(rounds * 2u);
            for (uint32_t r = 0; r < rounds; ++r) {
                ta.push_back(run_one(fn_a));
                tb.push_back(run_one(fn_b));
                tb.push_back(run_one(fn_b));
                ta.push_back(run_one(fn_a));
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tb.begin(), tb.end());
            return { ta[ta.size() / 2u], tb[tb.size() / 2u] };
        };

        /* Bench 1: M=1 4096x4096 (4.0 bpw) Fused vs Unfused (~9 MB peak) */
        double m1_4k_unfused = 0.0, m1_4k_fused = 0.0;
        @autoreleasepool {
            const uint32_t K = 4096u, N = 4096u, tk = K >> 4u, tn = N >> 4u, bits2 = 8u, var = 0u;
            id<MTLBuffer> bw  = [dev newBufferWithLength:(size_t)tn * tk * bits2 * 16u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bx  = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxh = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsu = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsv = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> byh = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> by  = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdm = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
            std::memset([bw contents], 0x5A, bw.length);
            auto res = abba_gpu_ms(16u, 5u,
                [&](id<MTLComputeCommandEncoder> enc) {
                    struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { 1u, K, K, 0u, 0u };
                    [enc setComputePipelineState:ctx.p_rot128];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bsu offset:0 atIndex:1];
                    [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:bxh offset:0 atIndex:3];
                    [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                        1u, K, N, tk, tn, bits2 * 8u, bits2, var, 0u, tn
                    };
                    [enc setComputePipelineState:ctx.get_gemv_m1(bits2, var)];
                    [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bxh offset:0 atIndex:1];
                    [enc setBuffer:byh offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(tn, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    struct { uint32_t M, D_in, D_pad, mode, hb; } rp1 = { 1u, N, N, 1u, 0u };
                    [enc setComputePipelineState:ctx.p_rot128];
                    [enc setBuffer:byh offset:0 atIndex:0]; [enc setBuffer:bsv offset:0 atIndex:1];
                    [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:by offset:0 atIndex:3];
                    [enc setBytes:&rp1 length:sizeof(rp1) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                },
                [&](id<MTLComputeCommandEncoder> enc) {
                    ctx.encode_fused_gemv_m1(enc, bw, bx, 0, bsu, bsv, bdm, by, 0, 1u, K, N, N, bits2, var, true, false, true);
                });
            m1_4k_unfused = res.first;
            m1_4k_fused = res.second;
        }

        /* Bench 2: M=1 4096x14336 (4.0 bpw) Fused vs Unfused (~29 MB peak) */
        double m1_14k_unfused = 0.0, m1_14k_fused = 0.0;
        @autoreleasepool {
            const uint32_t K = 4096u, N = 14336u, tk = K >> 4u, tn = N >> 4u, bits2 = 8u, var = 2u;
            id<MTLBuffer> bw  = [dev newBufferWithLength:(size_t)tn * tk * bits2 * 16u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bx  = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxh = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsu = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsv = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> by  = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdm = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
            std::memset([bw contents], 0x5A, bw.length);
            auto res = abba_gpu_ms(12u, 5u,
                [&](id<MTLComputeCommandEncoder> enc) {
                    struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { 1u, K, K, 0u, 0u };
                    [enc setComputePipelineState:ctx.p_rot128];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bsu offset:0 atIndex:1];
                    [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:bxh offset:0 atIndex:3];
                    [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    struct { uint32_t M, K, N, N_pad, tk, tn, words, bits2, var, hb; } fp = {
                        1u, K, N, N, tk, tn, bits2 * 8u, bits2, var, 0u
                    };
                    [enc setComputePipelineState:ctx.get_fused_m1(bits2, var)];
                    [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bxh offset:0 atIndex:1];
                    [enc setBuffer:bsv offset:0 atIndex:2]; [enc setBuffer:bdm offset:0 atIndex:3];
                    [enc setBuffer:by offset:0 atIndex:4]; [enc setBytes:&fp length:sizeof(fp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                },
                [&](id<MTLComputeCommandEncoder> enc) {
                    ctx.encode_fused_gemv_m1(enc, bw, bx, 0, bsu, bsv, bdm, by, 0, 1u, K, N, N, bits2, var, true, false, true);
                });
            m1_14k_unfused = res.first;
            m1_14k_fused = res.second;
        }

        /* Bench 3: M=512 4096x4096 M3.2 Prefill + FWHT-128 Batched BW (~40 MB peak) */
        double m3_h8_ms = 0.0, deq_only_ms = 0.0, rot_old_ms = 0.0, rot_new_ms = 0.0;
        @autoreleasepool {
            const uint32_t M = 512u, K = 4096u, N = 4096u, tk = K >> 4u, tn = N >> 4u, bits2 = 8u, var = 0u;
            id<MTLBuffer> bw   = [dev newBufferWithLength:(size_t)tn * tk * bits2 * 16u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxh  = [dev newBufferWithLength:(size_t)M * K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> byh  = [dev newBufferWithLength:(size_t)M * N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdeq = [dev newBufferWithLength:(size_t)2048u * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsu  = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdm  = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
            std::memset([bw contents], 0x5A, bw.length);
            auto res_m3 = abba_gpu_ms(6u, 5u,
                [&](id<MTLComputeCommandEncoder> enc) {
                    id<MTLComputePipelineState> pd = ctx.get_deq_bf16(bits2, var);
                    for (uint32_t n0 = 0u; n0 < N; n0 += 2048u) {
                        struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                            M, K, N, tk, tn, bits2 * 8u, bits2, var, n0 >> 4u, 2048u >> 4u
                        };
                        [enc setComputePipelineState:pd];
                        [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bdeq offset:0 atIndex:1];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(2048u >> 4u, (tk + 3u) >> 2u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                },
                [&](id<MTLComputeCommandEncoder> enc) {
                    ctx.encode_m3_qmm_h8x8(enc, bw, bxh, 0, byh, 0, M, K, N, bits2, var);
                });
            deq_only_ms = res_m3.first;
            m3_h8_ms = res_m3.second;

            auto res_rot = abba_gpu_ms(20u, 5u,
                [&](id<MTLComputeCommandEncoder> enc) {
                    struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { M, K, K, 0u, 0u };
                    [enc setComputePipelineState:ctx.p_rot128];
                    [enc setBuffer:bxh offset:0 atIndex:0]; [enc setBuffer:bsu offset:0 atIndex:1];
                    [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:byh offset:0 atIndex:3];
                    [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, M, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                },
                [&](id<MTLComputeCommandEncoder> enc) {
                    ctx.encode_fwht128_batched(enc, bxh, 0, bsu, bdm, byh, 0, M, K, K, 0u, false, 1.0f);
                });
            rot_old_ms = res_rot.first;
            rot_new_ms = res_rot.second;
        }
        const double rot_gbps = (2.0 * 512.0 * 4096.0 * 4.0) / (rot_new_ms * 1e6);
        printf("EXL3_W19_BENCH m1_4k=%.4fms->%.4fms(%.2fx) m1_14k=%.4fms->%.4fms(%.2fx) m3_512x4k_h8x8=%.4fms(deq_alone=%.4fms) fwht128_batched=%.4fms->%.4fms(%.1fGB/s)\n",
               m1_4k_unfused, m1_4k_fused, m1_4k_unfused / std::max(m1_4k_fused, 1e-6),
               m1_14k_unfused, m1_14k_fused, m1_14k_unfused / std::max(m1_14k_fused, 1e-6),
               m3_h8_ms, deq_only_ms, rot_old_ms, rot_new_ms, rot_gbps);
    }

    return all_ok ? 0 : 1;
}
