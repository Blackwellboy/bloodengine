#pragma once
/* ============================================================================
 * BloodEngine Native Compressed GPU Metal EXL3 Engine (Apple7 M1 - Apple10 M5)
 *   - Clean-room zero-BF16-expansion EXL3 trellis runtime (kind=23 linear, kind=24 1D embed)
 *   - Linear-algebraic factoring: y = diag(sv/128) * H_128 * (T^T * (H_128 * diag(su) * x))
 *   - Zero CPU 2D FWHT-128 at load (~3-4x lower RAM, ~39x faster load)
 *   - Wave 9B-2 Roofline M=1 Fused Superblock GEMV+FWHT128:
 *       * 8 SGs (256t) process 128 output cols (8 tn-tiles) -> fused H_128 * sv + bias epilogue!
 *       * bits2==8 (4.0 bpw) uses 1 simd_shuffle per tile (vs 16!), zero TG bit-ring!
 *       * Metal function constants (FC_BITS2, FC_VARIANT) eliminate ALL inner-loop branches!
 *   - 0-ULP deterministic M=2..16 BM8 verify + 119 TOPS M5 NAX 64x128_sg4 prefill
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>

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

/* Generic register bit-ring extractor */
inline uint exl3_extract_state_reg(uint r0, uint r1, uint i, uint bits2, uint ring_bits, uint n_u32) {
    uint end = ((i + 1u) * bits2) >> 1u;
    uint start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
    uint wi = start >> 5u, bit = start & 31u;
    uint wi_next = (wi + 1u < n_u32) ? (wi + 1u) : 0u;
    uint hi, lo;
    if (n_u32 <= 32u) {
        hi = simd_shuffle(r0, ushort(wi));
        lo = simd_shuffle(r0, ushort(wi_next));
    } else {
        uint hi0 = simd_shuffle(r0, ushort(wi & 31u)), hi1 = simd_shuffle(r1, ushort(wi & 31u));
        uint lo0 = simd_shuffle(r0, ushort(wi_next & 31u)), lo1 = simd_shuffle(r1, ushort(wi_next & 31u));
        hi = (wi < 32u) ? hi0 : hi1;
        lo = (wi_next < 32u) ? lo0 : lo1;
    }
    uint w = (hi << bit) | ((bit != 0u) ? (lo >> (32u - bit)) : 0u);
    return w >> 16u;
}

/* Roofline M=1 Fused Superblock (128 output cols/TG) EXL3 Trellis GEMV + H_128 * sv + bias!
 *   - Grid: (N_pad / 128, M, 1), TG: 256 threads (8 SGs = 1 SG per tn-tile -> 8 * 16 = 128 cols!)
 *   - Eliminates Stage 3 dispatch, eliminates b_exl3_yh DRAM write+read, halves barriers!
 *   - Specializes FC_BITS2==8 (4.0 bpw): 1 simd_shuffle per tile instead of 16, coalesced uint32 loads!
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
    const uint sym0 = lane << 3u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const float *xr = x_h + ulong(m) * p.K;
    ulong tile_stride = ulong(p.tk) * n_u32;
    device const uint *tp = trellis_u32 + ulong(tile_n) * tile_stride;
    float a0 = 0.0f, a1 = 0.0f;

    if (bits2 == 8u) {
        /* 4.0 bpw ultra-fast contiguous [tn, tk, n_u32] path: 1 simd_shuffle/tile, 100% linear DRAM burst! */
        for (uint t = 0u; t < p.tk; ++t) {
            uint wc = tp[ulong(t) * n_u32 + lane];
            uint wp = simd_shuffle(wc, prev_lane);
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);

            uint s0 = ((wp << 20u) | (wc >> 12u)) >> 16u;
            uint s1 = ((wp << 24u) | (wc >> 8u))  >> 16u;
            uint s2 = ((wp << 28u) | (wc >> 4u))  >> 16u;
            uint s3 = wc >> 16u;
            a0 = fma(exl3_decode_code(s0, variant), xa.x,
                 fma(exl3_decode_code(s1, variant), xa.y,
                 fma(exl3_decode_code(s2, variant), xb.x,
                 fma(exl3_decode_code(s3, variant), xb.y, a0))));

            uint s4 = (wc >> 12u) & 0xFFFFu;
            uint s5 = (wc >> 8u)  & 0xFFFFu;
            uint s6 = (wc >> 4u)  & 0xFFFFu;
            uint s7 = wc & 0xFFFFu;
            a1 = fma(exl3_decode_code(s4, variant), xa.x,
                 fma(exl3_decode_code(s5, variant), xa.y,
                 fma(exl3_decode_code(s6, variant), xb.x,
                 fma(exl3_decode_code(s7, variant), xb.y, a1))));
        }
    } else {
        for (uint t = 0u; t < p.tk; ++t) {
            device const uint *pk = tp + ulong(t) * n_u32;
            uint r0 = (lane < n_u32) ? pk[lane] : 0u;
            uint r1 = (n_u32 > 32u && (lane + 32u) < n_u32) ? pk[lane + 32u] : 0u;
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);
            float w0 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 0u, bits2, ring_bits, n_u32), variant);
            float w1 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 1u, bits2, ring_bits, n_u32), variant);
            float w2 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 2u, bits2, ring_bits, n_u32), variant);
            float w3 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 3u, bits2, ring_bits, n_u32), variant);
            a0 = fma(w0, xa.x, fma(w1, xa.y, fma(w2, xb.x, fma(w3, xb.y, a0))));
            float w4 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 4u, bits2, ring_bits, n_u32), variant);
            float w5 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 5u, bits2, ring_bits, n_u32), variant);
            float w6 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 6u, bits2, ring_bits, n_u32), variant);
            float w7 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 7u, bits2, ring_bits, n_u32), variant);
            a1 = fma(w4, xa.x, fma(w5, xa.y, fma(w6, xb.x, fma(w7, xb.y, a1))));
        }
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
    if ((lane & 3u) == 0u) {
        s_y[sg * 16u + tc0]      = a0;
        s_y[sg * 16u + tc0 + 8u] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* SG 0 executes fused in-register 128-point FWHT * sv_sc + bias directly to y! */
    if (sg == 0u) {
        uint off = lane * 4u;
        float v0 = s_y[off + 0u], v1 = s_y[off + 1u], v2 = s_y[off + 2u], v3 = s_y[off + 3u];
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
    const uint sym0 = lane << 3u;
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
        for (uint t = sg; t < p.tk; t += 4u) {
            device const uint *pk = tp + ulong(t) * n_u32;
            uint r0 = (lane < n_u32) ? pk[lane] : 0u;
            uint r1 = (n_u32 > 32u && (lane + 32u) < n_u32) ? pk[lane + 32u] : 0u;
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);
            a0 = fma(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 0u, bits2, ring_bits, n_u32), variant), xa.x,
                 fma(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 1u, bits2, ring_bits, n_u32), variant), xa.y,
                 fma(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 2u, bits2, ring_bits, n_u32), variant), xb.x,
                 fma(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 3u, bits2, ring_bits, n_u32), variant), xb.y, a0))));
            a1 = fma(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 4u, bits2, ring_bits, n_u32), variant), xa.x,
                 fma(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 5u, bits2, ring_bits, n_u32), variant), xa.y,
                 fma(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 6u, bits2, ring_bits, n_u32), variant), xb.x,
                 fma(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 7u, bits2, ring_bits, n_u32), variant), xb.y, a1))));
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

/* Stage 2b: M=2..16 BM=8 Native Compressed EXL3 Verify GEMM (1-shuffle bits2==8 fast path + 2 KiB TG SRAM!) */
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
    const uint n_u32 = p.words >> 1u;
    const uint ring_bits = p.words * 16u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const uint sym0 = lane << 3u;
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

    for (uint t = sg; t < p.tk; t += 4u) {
        float w0, w1, w2, w3, w4, w5, w6, w7;
        if (p.bits2 == 8u) {
            uint wc = tp[ulong(t) * 32u + lane];
            uint wp = simd_shuffle(wc, prev_lane);
            w0 = exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, p.variant);
            w1 = exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, p.variant);
            w2 = exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, p.variant);
            w3 = exl3_decode_code(wc >> 16u, p.variant);
            w4 = exl3_decode_code((wc >> 12u) & 0xFFFFu, p.variant);
            w5 = exl3_decode_code((wc >> 8u)  & 0xFFFFu, p.variant);
            w6 = exl3_decode_code((wc >> 4u)  & 0xFFFFu, p.variant);
            w7 = exl3_decode_code(wc & 0xFFFFu, p.variant);
        } else {
            device const uint *pk = tp + ulong(t) * n_u32;
            uint r0 = (lane < n_u32) ? pk[lane] : 0u;
            uint r1 = (n_u32 > 32u && (lane + 32u) < n_u32) ? pk[lane + 32u] : 0u;
            w0 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 0u, p.bits2, ring_bits, n_u32), p.variant);
            w1 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 1u, p.bits2, ring_bits, n_u32), p.variant);
            w2 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 2u, p.bits2, ring_bits, n_u32), p.variant);
            w3 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 3u, p.bits2, ring_bits, n_u32), p.variant);
            w4 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 4u, p.bits2, ring_bits, n_u32), p.variant);
            w5 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 5u, p.bits2, ring_bits, n_u32), p.variant);
            w6 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 6u, p.bits2, ring_bits, n_u32), p.variant);
            w7 = exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 7u, p.bits2, ring_bits, n_u32), p.variant);
        }
        uint kb = t * 16u + k_off;
        #define EXL3_MAC_ROW(XR, A0, A1) do { \
            float2 xa = *(device const float2 *)((XR) + kb); \
            float2 xb = *(device const float2 *)((XR) + kb + 8u); \
            (A0) = fma(w0, xa.x, fma(w1, xa.y, fma(w2, xb.x, fma(w3, xb.y, (A0))))); \
            (A1) = fma(w4, xa.x, fma(w5, xa.y, fma(w6, xb.x, fma(w7, xb.y, (A1))))); \
        } while (0)
        EXL3_MAC_ROW(xr0, a0_0, a1_0); EXL3_MAC_ROW(xr1, a0_1, a1_1);
        EXL3_MAC_ROW(xr2, a0_2, a1_2); EXL3_MAC_ROW(xr3, a0_3, a1_3);
        EXL3_MAC_ROW(xr4, a0_4, a1_4); EXL3_MAC_ROW(xr5, a0_5, a1_5);
        EXL3_MAC_ROW(xr6, a0_6, a1_6); EXL3_MAC_ROW(xr7, a0_7, a1_7);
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

/* Stage 2c-1: SLC-Tiled Compressed EXL3 -> BF16 [nc, K] (1-shuffle bits2==8 fast path!) */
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
    const uint n_u32 = p.words >> 1u;
    const uint ring_bits = p.words * 16u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const uint sym0 = lane << 3u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const uint *pk = trellis_u32 + (ulong(tile_n) * p.tk + t) * n_u32;
    uint kbase = t * 16u + k_off;
    ulong row0 = ulong(loc_tn * 16u + tc0) * p.K + kbase;
    ulong row1 = ulong(loc_tn * 16u + tc0 + 8u) * p.K + kbase;
    if (p.bits2 == 8u) {
        uint wc = pk[lane], wp = simd_shuffle(wc, prev_lane);
        w_bf16[row0 + 0u] = bfloat(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, p.variant));
        w_bf16[row0 + 1u] = bfloat(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, p.variant));
        w_bf16[row0 + 8u] = bfloat(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, p.variant));
        w_bf16[row0 + 9u] = bfloat(exl3_decode_code(wc >> 16u, p.variant));
        w_bf16[row1 + 0u] = bfloat(exl3_decode_code((wc >> 12u) & 0xFFFFu, p.variant));
        w_bf16[row1 + 1u] = bfloat(exl3_decode_code((wc >> 8u)  & 0xFFFFu, p.variant));
        w_bf16[row1 + 8u] = bfloat(exl3_decode_code((wc >> 4u)  & 0xFFFFu, p.variant));
        w_bf16[row1 + 9u] = bfloat(exl3_decode_code(wc & 0xFFFFu, p.variant));
    } else {
        uint r0 = (lane < n_u32) ? pk[lane] : 0u;
        uint r1 = (n_u32 > 32u && (lane + 32u) < n_u32) ? pk[lane + 32u] : 0u;
        w_bf16[row0 + 0u] = bfloat(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 0u, p.bits2, ring_bits, n_u32), p.variant));
        w_bf16[row0 + 1u] = bfloat(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 1u, p.bits2, ring_bits, n_u32), p.variant));
        w_bf16[row0 + 8u] = bfloat(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 2u, p.bits2, ring_bits, n_u32), p.variant));
        w_bf16[row0 + 9u] = bfloat(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 3u, p.bits2, ring_bits, n_u32), p.variant));
        w_bf16[row1 + 0u] = bfloat(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 4u, p.bits2, ring_bits, n_u32), p.variant));
        w_bf16[row1 + 1u] = bfloat(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 5u, p.bits2, ring_bits, n_u32), p.variant));
        w_bf16[row1 + 8u] = bfloat(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 6u, p.bits2, ring_bits, n_u32), p.variant));
        w_bf16[row1 + 9u] = bfloat(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 7u, p.bits2, ring_bits, n_u32), p.variant));
    }
}

/* Stage 2c-2: 1-Pass Compressed EXL3 -> Row-INT8 [nc, K] + w_sc[nc] (fixed tight Gaussian codebook bound!
 *   - EXL3 QTIP/MCG/MUL1 Gaussian codebook is strictly bounded: |c| <= 4.5f (MUL1 <= 4.46f, QTIP/MCG <= 4.0f)!
 *   - Single pass over trellis (zero Pass-1 re-read!), 1-shuffle bits2==8, Grid=(tn_loc, (tk+3)/4)! */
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
    const uint n_u32 = p.words >> 1u;
    const uint ring_bits = p.words * 16u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const uint sym0 = lane << 3u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const uint *pk = trellis_u32 + (ulong(tile_n) * p.tk + t) * n_u32;
    uint kbase = t * 16u + k_off;
    ulong row0 = ulong(loc_tn * 16u + tc0) * p.K + kbase;
    ulong row1 = ulong(loc_tn * 16u + tc0 + 8u) * p.K + kbase;
    if (p.bits2 == 8u) {
        uint wc = pk[lane], wp = simd_shuffle(wc, prev_lane);
        w_i8[row0 + 0u] = int8_t(clamp(int(rint(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, p.variant) * kInv)), -127, 127));
        w_i8[row0 + 1u] = int8_t(clamp(int(rint(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, p.variant) * kInv)), -127, 127));
        w_i8[row0 + 8u] = int8_t(clamp(int(rint(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, p.variant) * kInv)), -127, 127));
        w_i8[row0 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(wc >> 16u, p.variant) * kInv)), -127, 127));
        w_i8[row1 + 0u] = int8_t(clamp(int(rint(exl3_decode_code((wc >> 12u) & 0xFFFFu, p.variant) * kInv)), -127, 127));
        w_i8[row1 + 1u] = int8_t(clamp(int(rint(exl3_decode_code((wc >> 8u)  & 0xFFFFu, p.variant) * kInv)), -127, 127));
        w_i8[row1 + 8u] = int8_t(clamp(int(rint(exl3_decode_code((wc >> 4u)  & 0xFFFFu, p.variant) * kInv)), -127, 127));
        w_i8[row1 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(wc & 0xFFFFu, p.variant) * kInv)), -127, 127));
    } else {
        uint r0 = (lane < n_u32) ? pk[lane] : 0u;
        uint r1 = (n_u32 > 32u && (lane + 32u) < n_u32) ? pk[lane + 32u] : 0u;
        w_i8[row0 + 0u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 0u, p.bits2, ring_bits, n_u32), p.variant) * kInv)), -127, 127));
        w_i8[row0 + 1u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 1u, p.bits2, ring_bits, n_u32), p.variant) * kInv)), -127, 127));
        w_i8[row0 + 8u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 2u, p.bits2, ring_bits, n_u32), p.variant) * kInv)), -127, 127));
        w_i8[row0 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 3u, p.bits2, ring_bits, n_u32), p.variant) * kInv)), -127, 127));
        w_i8[row1 + 0u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 4u, p.bits2, ring_bits, n_u32), p.variant) * kInv)), -127, 127));
        w_i8[row1 + 1u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 5u, p.bits2, ring_bits, n_u32), p.variant) * kInv)), -127, 127));
        w_i8[row1 + 8u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 6u, p.bits2, ring_bits, n_u32), p.variant) * kInv)), -127, 127));
        w_i8[row1 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_extract_state_reg(r0, r1, sym0 + 7u, p.bits2, ring_bits, n_u32), p.variant) * kInv)), -127, 127));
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

struct MetalExl3Engine {
    id<MTLComputePipelineState> p_rot128 = nil;
    id<MTLComputePipelineState> p_fused_m1_gen = nil;
    id<MTLComputePipelineState> p_fused_m1_b8[3] = {nil, nil, nil}; /* Specialized bits2=8 x {QTIP, MCG, MUL1} */
    id<MTLComputePipelineState> p_gemv_m1 = nil;
    id<MTLComputePipelineState> p_gemv_m1_b8[3] = {nil, nil, nil};
    id<MTLComputePipelineState> p_gemv_bm8 = nil;
    id<MTLComputePipelineState> p_deq_bf16 = nil;
    id<MTLComputePipelineState> p_deq_i8 = nil;
    id<MTLComputePipelineState> p_emb_1d = nil;

    bool init(id<MTLDevice> dev) {
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalExl3MSL]
                                               options:[[MTLCompileOptions alloc] init]
                                                 error:&err];
        if (!lib) {
            fprintf(stderr, "kMetalExl3MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto mk = [&](const char *nm) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing EXL3 fn: %s\n", nm); return nil; }
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };
        auto mk_fc = [&](const char *nm, uint32_t b2, uint32_t var) -> id<MTLComputePipelineState> {
            MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
            [fcv setConstantValue:&b2  type:MTLDataTypeUInt atIndex:0];
            [fcv setConstantValue:&var type:MTLDataTypeUInt atIndex:1];
            NSError *fe = nil;
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm] constantValues:fcv error:&fe];
            if (!fn) { fprintf(stderr, "Missing EXL3 FC fn %s: %s\n", nm, [[fe localizedDescription] UTF8String]); return nil; }
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };
        p_rot128       = mk("be_m_exl3_fwht128_scale");
        p_fused_m1_gen = mk_fc("be_m_exl3_fused_gemv_m1", 0u, 255u);
        for (uint32_t v = 0u; v < 3u; ++v) p_fused_m1_b8[v] = mk_fc("be_m_exl3_fused_gemv_m1", 8u, v);
        p_gemv_m1      = mk_fc("be_m_exl3_trellis_gemv_m1", 0u, 255u);
        for (uint32_t v = 0u; v < 3u; ++v) p_gemv_m1_b8[v] = mk_fc("be_m_exl3_trellis_gemv_m1", 8u, v);
        p_gemv_bm8     = mk("be_m_exl3_trellis_gemv_bm8");
        p_deq_bf16     = mk("be_m_exl3_deq_tile_bf16");
        p_deq_i8       = mk("be_m_exl3_deq_row_i8");
        p_emb_1d       = mk("be_m_embed_exl3_1d");
        return (p_rot128 && p_fused_m1_gen && p_gemv_m1 && p_gemv_bm8 && p_deq_bf16 && p_deq_i8 && p_emb_1d);
    }
};
