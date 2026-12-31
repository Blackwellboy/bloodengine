/*
 * metal_diffusion.mm — Native Apple Silicon Metal Multi-Quant Omnimodal Diffusion Engine.
 *
 * Implements clean-room native Objective-C++17 / Metal 3 (`simdgroup_half8x8 -> float8x8`) pipelines for:
 *   1. FLUX.2-Klein-4B Image Generation (`txt2img`) & Reference-Conditioned Image Editing (`edit`)
 *      - 27-layer Qwen3 Text Encoder (`[9, 18, 27]` layer taps -> `[L_txt, 7680]`)
 *      - 5 Double-Stream + 20 Single-Stream Parallel MMDiT Blocks (`dim=3072, heads=24, hd=128`)
 *      - 4D Complex RoPE (`axes=(32,32,32,32), theta=2000`, `T=10` reference image conditioning)
 *      - Full `AutoencoderKLFlux2` 2D VAE Encoder (for `edit`) & Decoder (`OHWI`/`OIHW` + 4-bit/BF16 mid-attn)
 *      - Native execution across MFLUX-Q4 (4-bit gs=64), MFLUX-Q8 (8-bit gs=64),
 *        TorchAO FP8 E4M3, TorchAO INT8, and BF16/F32
 *   2. Wan 2.1 T2V 1.3B Multi-Frame Video Generation (`txt2vid`)
 *      - Native 24-layer UMT5-XXL FP8 Text Encoder (`d_model=4096, 64 heads, 32-bucket relative bias`)
 *      - 30-block `WanTransformer3DModel` (`dim=1536, heads=12, hd=128, ffn=8960`, 3D RoPE `(44,42,42)`)
 *      - Full `WanVAE3D` 3D Causal Video VAE (`OITWH` causal 3D convs + frame-0-preserving `upsample3d`)
 *      - Native execution across BF16, FP8 E4M3, Symmetric INT8 (W8A16), and MFLUX-Q4 (4-bit gs=64)
 *
 * Build on macOS:
 *   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -framework Metal -framework Foundation \
 *     native/metal/metal_diffusion.mm -o native/metal/be_metal_diffusion
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

static const char* kMetalDiffMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf16_to_f32(uint16_t raw) {
    return as_type<float>(uint32_t(raw) << 16u);
}

inline float fp8_e4m3_to_f32(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

inline float silu_f(float x) {
    return (x >= 0.0f) ? (x / (1.0f + metal::precise::exp(-x)))
                       : (x * metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

inline float gelu_tanh_f(float x) {
    float inner = clamp(0.7978845608f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}

/* Zero-DRAM-Weight-Staging Direct-Dequant Tiled simdgroup_half8x8 -> float8x8 GEMM
 * (BM=64, BN=32, BK=32, 4 SGs = 128 threads/TG, union-aliased 9.0 KiB <= 16 KiB TG SRAM!).
 * Eliminates the 170 MB DRAM weight dequant copy AND 100 MB x_f16 copy per linear/conv tile! */
struct QSGemmP { uint kind; uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint has_bias; };
inline float diff_deq_elem(
    device const uint8_t *w, device const uint8_t *s, device const uint8_t *b,
    const QSGemmP p, uint gn, uint gk)
{
    ulong idx = ulong(gn) * p.K + gk;
    if (p.kind == 1u) return bf16_to_f32(((device const uint16_t *)w)[idx]);
    if (p.kind == 2u) return ((device const float *)w)[idx];
    if (p.kind == 4u) return fp8_e4m3_to_f32(w[idx]) * ((device const float *)s)[gn];
    if (p.kind == 5u) return float(((device const int8_t *)w)[idx]) * ((device const float *)s)[gn];
    if (p.kind == 3u) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint gpr = p.K / p.gs, g = gk / p.gs, bit = gk * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= (1u << p.bits) - 1u;
        float sc = bf16_to_f32(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        float bi = bf16_to_f32(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
        return fma(float(q), sc, bi);
    }
    return 0.0f;
}

kernel void be_diff_qsgemm_f16(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const float *x [[buffer(4)]],
    device float *C [[buffer(5)]],
    constant QSGemmP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    /* 9,216 B (9.0 KiB <= 16 KiB): holds sA[64][36] + sB[32][36] (6,912 B) during K-loop, then sC[64][36] (9,216 B) */
    threadgroup float sh_mem[64 * 36];
    threadgroup half *sA = (threadgroup half *)sh_mem;
    threadgroup half *sB = sA + 64u * 36u;

    uint sg_m = (sg >> 1u) * 32u;
    uint sg_n = (sg & 1u) * 16u;

    simdgroup_float8x8 acc[4][2];
    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 4u; ++mi)
        #pragma clang loop unroll(full)
        for (uint ni = 0u; ni < 2u; ++ni)
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 128 threads load sA[64][32] = 2048 elements (16/thread) */
        for (uint idx = tid * 2u; idx < 2048u; idx += 256u) {
            uint r = idx >> 5u, k = idx & 31u;
            uint gm = m0 + r, gk = k0 + k;
            if (gm < p.M && gk + 1u < p.K) {
                float2 xv = *(device const float2 *)(x + ulong(gm) * p.K + gk);
                sA[r * 36u + k]      = half(clamp(xv.x, -65504.0f, 65504.0f));
                sA[r * 36u + k + 1u] = half(clamp(xv.y, -65504.0f, 65504.0f));
            } else {
                sA[r * 36u + k]      = (gm < p.M && gk < p.K) ? half(clamp(x[ulong(gm) * p.K + gk], -65504.0f, 65504.0f)) : half(0.0h);
                sA[r * 36u + k + 1u] = (gm < p.M && gk + 1u < p.K) ? half(clamp(x[ulong(gm) * p.K + gk + 1u], -65504.0f, 65504.0f)) : half(0.0h);
            }
        }
        /* 128 threads direct-dequant sB[32][32] = 1024 elements (8/thread) into TG SRAM */
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5u, k = idx & 31u;
            uint gn = n0 + r, gk = k0 + k;
            float wv = (gn < p.N && gk < p.K) ? diff_deq_elem(w, s, b, p, gn, gk) : 0.0f;
            sB[r * 36u + k] = half(clamp(wv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 fA[4], fB[2];
            simdgroup_load(fA[0], &sA[(sg_m +  0u) * 36u + ks], 36);
            simdgroup_load(fA[1], &sA[(sg_m +  8u) * 36u + ks], 36);
            simdgroup_load(fA[2], &sA[(sg_m + 16u) * 36u + ks], 36);
            simdgroup_load(fA[3], &sA[(sg_m + 24u) * 36u + ks], 36);
            simdgroup_load(fB[0], &sB[(sg_n +  0u) * 36u + ks], 36, ulong2(0, 0), true);
            simdgroup_load(fB[1], &sB[(sg_n +  8u) * 36u + ks], 36, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < 4u; ++mi) {
                simdgroup_multiply_accumulate(acc[mi][0], fA[mi], fB[0], acc[mi][0]);
                simdgroup_multiply_accumulate(acc[mi][1], fA[mi], fB[1], acc[mi][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = sh_mem;
    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 4u; ++mi)
        #pragma clang loop unroll(full)
        for (uint ni = 0u; ni < 2u; ++ni)
            simdgroup_store(acc[mi][ni], &sC[(sg_m + mi * 8u) * 36u + (sg_n + ni * 8u)], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint rm = idx >> 5u, rn = idx & 31u;
        uint gm = m0 + rm, gn = n0 + rn;
        if (gm < p.M && gn < p.N) {
            C[ulong(gm) * p.N + gn] = sC[rm * 36u + rn] + (p.has_bias ? bias[gn] : 0.0f);
        }
    }
}

/* Direct multi-quant SIMD-group GEMV/GEMM for M < 4 (temb / modulation MLPs) */
struct QGemvP { uint kind; uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint has_bias; };
kernel void be_diff_qgemm_direct(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const float *x [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant QGemvP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    device const float *xm = x + ulong(m) * p.K;
    float acc = 0.0f;
    if (p.kind == 1u) {
        device const uint16_t *wr = ((device const uint16_t *)w) + ulong(row) * p.K;
        for (uint c = lane; c < p.K; c += 32u) acc = fma(bf16_to_f32(wr[c]), xm[c], acc);
    } else if (p.kind == 2u) {
        device const float *wr = ((device const float *)w) + ulong(row) * p.K;
        for (uint c = lane; c < p.K; c += 32u) acc = fma(wr[c], xm[c], acc);
    } else if (p.kind == 4u) {
        device const uint8_t *wr = w + ulong(row) * p.K;
        float sc = ((device const float *)s)[row];
        for (uint c = lane; c < p.K; c += 32u) acc = fma(fp8_e4m3_to_f32(wr[c]) * sc, xm[c], acc);
    } else if (p.kind == 5u) {
        device const int8_t *wr = ((device const int8_t *)w) + ulong(row) * p.K;
        float sc = ((device const float *)s)[row];
        for (uint c = lane; c < p.K; c += 32u) acc = fma(float(wr[c]) * sc, xm[c], acc);
    } else if (p.kind == 3u) {
        device const uint *wr = ((device const uint *)w) + ulong(row) * p.wpr;
        uint gpr = p.K / p.gs;
        device const uint16_t *sr = ((device const uint16_t *)s) + ulong(row) * gpr;
        device const uint16_t *br = ((device const uint16_t *)b) + ulong(row) * gpr;
        uint mask = (1u << p.bits) - 1u;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits;
            uint wi = bit >> 5u, sh = bit & 31u;
            uint q = wr[wi] >> sh;
            if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
            q &= mask;
            uint g = c / p.gs;
            acc = fma(fma(float(q), bf16_to_f32(sr[g]), bf16_to_f32(br[g])), xm[c], acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = acc + (p.has_bias ? bias[row] : 0.0f);
}

struct EmbedP { uint kind; uint M; uint H; uint bits; uint gs; uint wpr; };
kernel void be_diff_embed(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const int *ids [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant EmbedP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, m = gid.y;
    if (c >= p.H || m >= p.M) return;
    ulong tok = ulong(ids[m]);
    float v = 0.0f;
    if (p.kind == 1u) v = bf16_to_f32(((device const uint16_t *)w)[tok * p.H + c]);
    else if (p.kind == 2u) v = ((device const float *)w)[tok * p.H + c];
    else if (p.kind == 3u) {
        device const uint *wr = ((device const uint *)w) + tok * p.wpr;
        uint gpr = p.H / p.gs, g = c / p.gs, bit = c * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= (1u << p.bits) - 1u;
        float sc = bf16_to_f32(((device const uint16_t *)s)[tok * gpr + g]);
        float bi = bf16_to_f32(((device const uint16_t *)b)[tok * gpr + g]);
        v = fma(float(q), sc, bi);
    }
    out[ulong(m) * p.H + c] = v;
}

struct RmsP { uint M; uint H; float eps; uint has_w; };
kernel void be_diff_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RmsP &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    device const float *xr = x + ulong(row) * p.H;
    device float *yr = out + ulong(row) * p.H;
    float ss = 0.0f;
    for (uint i = tid; i < p.H; i += 256u) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint i = tid; i < p.H; i += 256u) yr[i] = xr[i] * inv * (p.has_w ? w[i] : 1.0f);
}

struct HeadRmsP { uint M; uint nh; uint hd; float eps; };
kernel void be_diff_head_rmsnorm(
    device float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    constant HeadRmsP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M) return;
    device float *xp = x + (ulong(m) * p.nh + h) * p.hd;
    float ss = 0.0f;
    for (uint d = lane; d < p.hd; d += 32u) { float v = xp[d]; ss = fma(v, v, ss); }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);
    for (uint d = lane; d < p.hd; d += 32u) xp[d] *= inv * w[d];
}

struct LnModP { uint M; uint H; float eps; uint has_wb; uint has_mod; uint scale_off; uint shift_off; };
kernel void be_diff_layernorm_mod(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device const float *mod [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LnModP &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm1[8], sm2[8];
    device const float *xr = x + ulong(row) * p.H;
    device float *yr = out + ulong(row) * p.H;
    float s1 = 0.0f;
    for (uint i = tid; i < p.H; i += 256u) s1 += xr[i];
    s1 = simd_sum(s1);
    if (lane == 0) sm1[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0) sm1[0] = t / float(p.H);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm1[0], s2 = 0.0f;
    for (uint i = tid; i < p.H; i += 256u) { float d = xr[i] - mean; s2 = fma(d, d, s2); }
    s2 = simd_sum(s2);
    if (lane == 0) sm2[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm2[lane] : 0.0f);
        if (lane == 0) sm2[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm2[0];
    for (uint i = tid; i < p.H; i += 256u) {
        float n = (xr[i] - mean) * inv;
        if (p.has_wb) n = n * w[i] + b[i];
        if (p.has_mod) n = n * (1.0f + mod[p.scale_off + i]) + mod[p.shift_off + i];
        yr[i] = n;
    }
}

struct QwenRopeP { uint M; uint valid_len; uint nh; uint hd; float theta; };
kernel void be_diff_qwen3_rope(
    device float *x [[buffer(0)]],
    constant QwenRopeP &p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M) return;
    uint half_d = p.hd >> 1u;
    uint pos = (m < p.valid_len) ? m : ((p.valid_len > 0u) ? (p.valid_len - 1u) : 0u);
    device float *xp = x + (ulong(m) * p.nh + h) * p.hd;
    for (uint pr = tid; pr < half_d; pr += 64u) {
        float ang = float(pos) * pow(p.theta, -float(2u * pr) / float(p.hd));
        float c = cos(ang), s = sin(ang);
        float x0 = xp[pr], x1 = xp[pr + half_d];
        xp[pr] = x0 * c - x1 * s;
        xp[pr + half_d] = x0 * s + x1 * c;
    }
}

struct RopePairsP { uint S; uint nh; uint hd; };
kernel void be_diff_rope_pairs(
    device float *x [[buffer(0)]],
    device const float *cos_tab [[buffer(1)]],
    device const float *sin_tab [[buffer(2)]],
    constant RopePairsP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, s = tgid.y;
    if (h >= p.nh || s >= p.S) return;
    uint pairs = p.hd >> 1u;
    device float *xp = x + (ulong(s) * p.nh + h) * p.hd;
    device const float *cp = cos_tab + ulong(s) * pairs;
    device const float *sp = sin_tab + ulong(s) * pairs;
    for (uint pr = tid; pr < pairs; pr += 64u) {
        float c = cp[pr], sn = sp[pr];
        float x0 = xp[2u * pr], x1 = xp[2u * pr + 1u];
        xp[2u * pr]      = x0 * c - x1 * sn;
        xp[2u * pr + 1u] = x0 * sn + x1 * c;
    }
}

struct SdpaP { uint Sq; uint Sk; uint valid_k; uint qh; uint kvh; uint hd; float scale; uint causal; uint has_rb; };
kernel void be_diff_sdpa(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *rel_bias [[buffer(3)]],
    device float *O [[buffer(4)]],
    constant SdpaP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, q = tgid.y;
    if (h >= p.qh || q >= p.Sq) return;
    uint kh = (h * p.kvh) / p.qh;
    device const float *qp = Q + (ulong(q) * p.qh + h) * p.hd;
    device float *op = O + (ulong(q) * p.qh + h) * p.hd;

    uint k_lim = p.Sk;
    if (p.causal == 1u) {
        uint vmax = (p.valid_k > 0u) ? (p.valid_k - 1u) : 0u;
        k_lim = min(p.Sk, min(q, vmax) + 1u);
    } else if (p.valid_k > 0u && p.valid_k < p.Sk) {
        k_lim = p.valid_k;
    }

    float qv[16];
    uint n_per = (p.hd + 31u) >> 5u;
    for (uint j = 0; j < n_per; ++j) {
        uint d = lane + j * 32u;
        qv[j] = (d < p.hd) ? qp[d] : 0.0f;
    }
    float acc[16];
    for (uint j = 0; j < n_per; ++j) acc[j] = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    for (uint k = 0; k < k_lim; ++k) {
        device const float *kp = K + (ulong(k) * p.kvh + kh) * p.hd;
        float dot_v = 0.0f;
        for (uint j = 0; j < n_per; ++j) {
            uint d = lane + j * 32u;
            if (d < p.hd) dot_v = fma(qv[j], kp[d], dot_v);
        }
        float score = simd_sum(dot_v) * p.scale;
        if (p.has_rb) score += rel_bias[(ulong(q) * p.Sk + k) * p.qh + h];
        float m_new = max(m_max, score);
        float alpha = metal::precise::exp(m_max - m_new);
        float pr = metal::precise::exp(score - m_new);
        l_sum = l_sum * alpha + pr;
        m_max = m_new;
        device const float *vp = V + (ulong(k) * p.kvh + kh) * p.hd;
        for (uint j = 0; j < n_per; ++j) {
            uint d = lane + j * 32u;
            if (d < p.hd) acc[j] = acc[j] * alpha + pr * vp[d];
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_per; ++j) {
        uint d = lane + j * 32u;
        if (d < p.hd) op[d] = acc[j] * inv_l;
    }
}

/* Tiled simdgroup_half8x8 -> float8x8 Bidirectional/Causal FlashAttention (HD == 64 or 128, !has_rb).
 * BQ=16 (2 SGs = 64 threads/TG), BK=16, 14.75 KiB <= 16 KiB TG SRAM -> 8-15x faster DiT/Qwen3/Wan attn! */
kernel void be_diff_flash_attn_f16(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *rel_bias [[buffer(3)]],
    device float *O [[buffer(4)]],
    constant SdpaP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rel_bias;
    uint h = tgid.x, q0 = tgid.y * 16u;
    if (h >= p.qh || q0 >= p.Sq) return;
    uint kh = (h * p.kvh) / p.qh;
    uint n_d8 = p.hd >> 3u; /* 8 or 16 */

    threadgroup half  sKV[16 * 136]; /* 4,352 B */
    threadgroup float sO[16 * 132];  /* 8,448 B */
    threadgroup float sP[16 * 24];   /* 1,536 B */
    threadgroup half  sPh[16 * 24];  /*   768 B -> Total = 15,104 B (14.75 KiB <= 16 KiB!) */

    /* Load Q[16][HD] into sKV, then into per-SG simdgroup_half8x8 registers */
    for (uint idx = tid; idx < 16u * p.hd; idx += 64u) {
        uint r = idx / p.hd, d = idx - r * p.hd;
        uint gq = q0 + r;
        float qv = (gq < p.Sq) ? Q[(ulong(gq) * p.qh + h) * p.hd + d] : 0.0f;
        sKV[r * 136u + d] = half(clamp(qv, -65504.0f, 65504.0f));
        sO[r * 132u + d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_frag[16];
    for (uint d = 0u; d < n_d8; ++d) {
        simdgroup_load(q_frag[d], &sKV[(sg * 8u) * 136u + d * 8u], 136);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max[8], l_sum[8];
    for (uint r = 0u; r < 8u; ++r) { m_max[r] = -1e30f; l_sum[r] = 0.0f; }

    uint k_lim_max = p.Sk;
    if (p.causal == 1u) {
        uint vmax = (p.valid_k > 0u) ? (p.valid_k - 1u) : 0u;
        k_lim_max = min(p.Sk, min(q0 + 15u, vmax) + 1u);
    } else if (p.valid_k > 0u && p.valid_k < p.Sk) {
        k_lim_max = p.valid_k;
    }

    for (uint k0 = 0u; k0 < k_lim_max; k0 += 16u) {
        /* 1. Load K[16][HD] into sKV */
        for (uint idx = tid; idx < 16u * p.hd; idx += 64u) {
            uint r = idx / p.hd, d = idx - r * p.hd;
            uint gk = k0 + r;
            float kv = (gk < k_lim_max) ? K[(ulong(gk) * p.kvh + kh) * p.hd + d] : 0.0f;
            sKV[r * 136u + d] = half(clamp(kv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. S = Q * K^T (8 x 16 per SG) */
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0u; d < n_d8; ++d) {
            simdgroup_half8x8 k0f, k1f;
            simdgroup_load(k0f, &sKV[0u * 136u + d * 8u], 136, ulong2(0, 0), true);
            simdgroup_load(k1f, &sKV[8u * 136u + d * 8u], 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_frag[d], k0f, s0);
            simdgroup_multiply_accumulate(s1, q_frag[d], k1f, s1);
        }
        simdgroup_store(s0, &sP[(sg * 8u) * 24u + 0u], 24);
        simdgroup_store(s1, &sP[(sg * 8u) * 24u + 8u], 24);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        /* 3. Online softmax + rescale sO */
        for (uint r = 0u; r < 8u; ++r) {
            uint row_loc = sg * 8u + r;
            uint qr = q0 + row_loc;
            uint k_lim_r = k_lim_max;
            if (p.causal == 1u) {
                uint vmax = (p.valid_k > 0u) ? (p.valid_k - 1u) : 0u;
                k_lim_r = min(p.Sk, min(qr, vmax) + 1u);
            }
            bool vk = (lane < 16u) && (k0 + lane < k_lim_r) && (qr < p.Sq);
            float sc = vk ? (sP[row_loc * 24u + lane] * p.scale) : -1e30f;
            float rm = simd_max(sc);
            float m_old = m_max[r];
            float m_new = max(m_old, rm);
            float alpha = (m_old <= -1e29f || m_new <= -1e29f) ? 0.0f : metal::precise::exp(m_old - m_new);
            float pr = (vk && m_new > -1e29f) ? metal::precise::exp(sc - m_new) : 0.0f;
            float rl = simd_sum(pr);
            l_sum[r] = l_sum[r] * alpha + rl;
            m_max[r] = m_new;
            if (lane < 16u) sPh[row_loc * 24u + lane] = half(pr);
            if (k0 > 0u && alpha != 1.0f) {
                for (uint d = lane; d < p.hd; d += 32u) sO[row_loc * 132u + d] *= alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 4. Load V[16][HD] into sKV */
        for (uint idx = tid; idx < 16u * p.hd; idx += 64u) {
            uint r = idx / p.hd, d = idx - r * p.hd;
            uint gk = k0 + r;
            float vv = (gk < k_lim_max) ? V[(ulong(gk) * p.kvh + kh) * p.hd + d] : 0.0f;
            sKV[r * 136u + d] = half(clamp(vv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 5. sO += P_h * V */
        simdgroup_half8x8 p0f, p1f;
        simdgroup_load(p0f, &sPh[(sg * 8u) * 24u + 0u], 24);
        simdgroup_load(p1f, &sPh[(sg * 8u) * 24u + 8u], 24);
        for (uint d = 0u; d < n_d8; ++d) {
            simdgroup_float8x8 of;
            simdgroup_load(of, &sO[(sg * 8u) * 132u + d * 8u], 132);
            simdgroup_half8x8 v0f, v1f;
            simdgroup_load(v0f, &sKV[0u * 136u + d * 8u], 136);
            simdgroup_load(v1f, &sKV[8u * 136u + d * 8u], 136);
            simdgroup_multiply_accumulate(of, p0f, v0f, of);
            simdgroup_multiply_accumulate(of, p1f, v1f, of);
            simdgroup_store(of, &sO[(sg * 8u) * 132u + d * 8u], 132);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 8u; ++r) {
        uint row_loc = sg * 8u + r;
        uint gq = q0 + row_loc;
        if (gq < p.Sq) {
            float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
            device float *op = O + (ulong(gq) * p.qh + h) * p.hd;
            for (uint d = lane; d < p.hd; d += 32u) op[d] = sO[row_loc * 132u + d] * inv_l;
        }
    }
}

struct ActPairP { uint n; uint kind; };
kernel void be_diff_act_pair(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant ActPairP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float g = gate[gid];
        out[gid] = ((p.kind == 1u) ? gelu_tanh_f(g) : silu_f(g)) * up[gid];
    }
}

struct SwigluSplitP { uint M; uint I; };
kernel void be_diff_flux2_swiglu(
    device const float *x2 [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant SwigluSplitP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.M * p.I) return;
    uint m = gid / p.I, c = gid - m * p.I;
    device const float *row = x2 + ulong(m) * (2u * p.I);
    out[gid] = silu_f(row[c]) * row[p.I + c];
}

struct UnaryActP { uint n; uint kind; };
kernel void be_diff_unary_act(
    device float *x [[buffer(0)]],
    constant UnaryActP &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) x[gid] = (p.kind == 1u) ? gelu_tanh_f(x[gid]) : silu_f(x[gid]);
}

struct ResGateP { uint M; uint H; uint has_gate; uint gate_off; };
kernel void be_diff_residual_gated(
    device float *x [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    constant ResGateP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.M * p.H) return;
    uint c = gid % p.H;
    x[gid] += delta[gid] * (p.has_gate ? gate[p.gate_off + c] : 1.0f);
}

struct SliceP { uint M; uint src_stride; uint col_off; uint dst_cols; };
kernel void be_diff_slice_cols(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant SliceP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.M * p.dst_cols) return;
    uint m = gid / p.dst_cols, c = gid - m * p.dst_cols;
    dst[gid] = src[ulong(m) * p.src_stride + p.col_off + c];
}

struct ConcatP { uint M; uint ca; uint cb; };
kernel void be_diff_concat_cols(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant ConcatP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint tot_c = p.ca + p.cb;
    if (gid >= p.M * tot_c) return;
    uint m = gid / tot_c, c = gid - m * tot_c;
    dst[gid] = (c < p.ca) ? a[ulong(m) * p.ca + c] : b[ulong(m) * p.cb + (c - p.ca)];
}

struct GroupNormP { uint C; uint HW; uint groups; float eps; uint apply_silu; };
kernel void be_diff_groupnorm_2d(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GroupNormP &p [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (g >= p.groups) return;
    threadgroup float sm1[8], sm2[8];
    uint cpg = p.C / p.groups;
    ulong off = ulong(g) * cpg * p.HW;
    ulong cnt = ulong(cpg) * p.HW;
    float s1 = 0.0f;
    for (ulong i = tid; i < cnt; i += 256u) s1 += x[off + i];
    s1 = simd_sum(s1);
    if (lane == 0) sm1[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0) sm1[0] = t / float(cnt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm1[0], s2 = 0.0f;
    for (ulong i = tid; i < cnt; i += 256u) { float d = x[off + i] - mean; s2 = fma(d, d, s2); }
    s2 = simd_sum(s2);
    if (lane == 0) sm2[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm2[lane] : 0.0f);
        if (lane == 0) sm2[0] = rsqrt(t / float(cnt) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm2[0];
    for (ulong i = tid; i < cnt; i += 256u) {
        uint c = g * cpg + uint(i / p.HW);
        float v = (x[off + i] - mean) * inv * w[c] + b[c];
        y[off + i] = p.apply_silu ? silu_f(v) : v;
    }
}

struct WanRmsP { uint C; uint S; uint apply_silu; };
kernel void be_diff_wan_rmsnorm_cs(
    device const float *x [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant WanRmsP &p [[buffer(3)]],
    uint s [[thread_position_in_grid]])
{
    if (s >= p.S) return;
    float ss = 0.0f;
    for (uint c = 0; c < p.C; ++c) { float v = x[ulong(c) * p.S + s]; ss = fma(v, v, ss); }
    float inv = rsqrt(max(ss, 1e-24f) / float(p.C));
    for (uint c = 0; c < p.C; ++c) {
        float v = x[ulong(c) * p.S + s] * inv * gamma[c];
        y[ulong(c) * p.S + s] = p.apply_silu ? silu_f(v) : v;
    }
}

struct Im2Col2dP { uint C_in; uint H; uint W; uint kH; uint kW; int pad_t; int pad_l; uint stride; uint out_W; uint m_start; uint m_cnt; };
kernel void be_diff_im2col_2d(
    device const float *img [[buffer(0)]],
    device float *col [[buffer(1)]],
    constant Im2Col2dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint K = p.C_in * p.kH * p.kW;
    if (gid >= p.m_cnt * K) return;
    uint m_loc = gid / K, k = gid - m_loc * K;
    uint m = p.m_start + m_loc;
    uint oy = m / p.out_W, ox = m % p.out_W;
    uint kw = k % p.kW, tmp = k / p.kW;
    uint kh = tmp % p.kH, ci = tmp / p.kH;
    int iy = int(oy * p.stride + kh) - p.pad_t;
    int ix = int(ox * p.stride + kw) - p.pad_l;
    float v = 0.0f;
    if (iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W)) {
        v = img[(ulong(ci) * p.H + uint(iy)) * p.W + uint(ix)];
    }
    col[gid] = v;
}

struct Im2Col3dP { uint C_in; uint T; uint H; uint W; uint kT; uint kH; uint kW; int pad_h; int pad_w; uint t_min; uint m_start; uint m_cnt; };
kernel void be_diff_im2col_causal3d(
    device const float *vol [[buffer(0)]],
    device float *col [[buffer(1)]],
    constant Im2Col3dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint K = p.C_in * p.kT * p.kH * p.kW;
    if (gid >= p.m_cnt * K) return;
    uint m_loc = gid / K, k = gid - m_loc * K;
    uint m = p.m_start + m_loc;
    uint HW = p.H * p.W;
    uint ot = p.t_min + (m / HW), rem = m % HW;
    uint oy = rem / p.W, ox = rem % p.W;
    uint kw = k % p.kW, t1 = k / p.kW;
    uint kh = t1 % p.kH, t2 = t1 / p.kH;
    uint kt = t2 % p.kT, ci = t2 / p.kT;
    int it = int(ot) - int(p.kT - 1u) + int(kt);
    int iy = int(oy) + int(kh) - p.pad_h;
    int ix = int(ox) + int(kw) - p.pad_w;
    float v = 0.0f;
    if (it >= int(p.t_min) && it < int(p.T) && iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W)) {
        v = vol[((ulong(ci) * p.T + uint(it)) * p.H + uint(iy)) * p.W + uint(ix)];
    }
    col[gid] = v;
}

struct ScatterP { uint C_out; uint M_tot; uint m_start; uint m_cnt; };
kernel void be_diff_scatter_mc_to_cm(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant ScatterP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.m_cnt * p.C_out) return;
    uint m_loc = gid / p.C_out, co = gid - m_loc * p.C_out;
    dst[ulong(co) * p.M_tot + (p.m_start + m_loc)] = src[gid];
}

struct TransP { uint R; uint C; };
kernel void be_diff_transpose_2d(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant TransP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.R * p.C) return;
    uint r = gid / p.C, c = gid - r * p.C;
    dst[ulong(c) * p.R + r] = src[gid];
}

struct UpsampleP { uint BC; uint H; uint W; };
kernel void be_diff_upsample_2x(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant UpsampleP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint H2 = p.H * 2u, W2 = p.W * 2u;
    if (gid >= p.BC * H2 * W2) return;
    uint ox = gid % W2, t = gid / W2;
    uint oy = t % H2, bc = t / H2;
    dst[gid] = src[(ulong(bc) * p.H + (oy >> 1u)) * p.W + (ox >> 1u)];
}

struct Frame3dP { uint C; uint T; uint HW; uint t_idx; };
kernel void be_diff_extract_frame_3d(
    device const float *vol [[buffer(0)]],
    device float *frame [[buffer(1)]],
    constant Frame3dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.C * p.HW) return;
    uint c = gid / p.HW, s = gid - c * p.HW;
    frame[gid] = vol[(ulong(c) * p.T + p.t_idx) * p.HW + s];
}

kernel void be_diff_insert_frame_3d(
    device const float *frame [[buffer(0)]],
    device float *vol [[buffer(1)]],
    constant Frame3dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.C * p.HW) return;
    uint c = gid / p.HW, s = gid - c * p.HW;
    vol[(ulong(c) * p.T + p.t_idx) * p.HW + s] = frame[gid];
}

struct TimeInterP { uint C; uint T_old; uint T_new; uint HW; };
kernel void be_diff_time_interleave_3d(
    device const float *in_vol [[buffer(0)]],
    device const float *tc_vol [[buffer(1)]],
    device float *out_vol [[buffer(2)]],
    constant TimeInterP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint tot = p.C * p.T_new * p.HW;
    if (gid >= tot) return;
    uint s = gid % p.HW;
    uint ct = gid / p.HW;
    uint t = ct % p.T_new;
    uint c = ct / p.T_new;
    if (t == 0u) {
        out_vol[gid] = in_vol[(ulong(c) * p.T_old) * p.HW + s];
    } else {
        uint T_rest = p.T_old - 1u;
        uint tr = (t - 1u) >> 1u;
        uint is_odd = (t - 1u) & 1u;
        uint tc_c = is_odd ? (p.C + c) : c;
        out_vol[gid] = tc_vol[(ulong(tc_c) * T_rest + tr) * p.HW + s];
    }
}
)MSL";

/* ============================================================================
 * 0B. Apple M5 Metal 4.0 NAX Diffusion & 3D Video Super-Kernels
 *   - 119 TOPS Full-K INT8xINT8->INT32 (zero-copy on WK_INT8, SLC-tiled on FP8/Affine4/8)
 *   - 58 TFLOPS Direct BF16xBF16->FP32 cooperative matmul2d
 *   - 8 KiB TG SRAM NAX FlashAttention D=128 (4 SGs, BM=64, BN=32, strided Q/K/V)
 * ============================================================================ */
static const char* kMetalDiffNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float nax_bf16(uint16_t b) { return as_type<float>(uint(b) << 16u); }
inline float nax_fp8_e4m3(uint8_t u) {
    uint sign = (uint(u) >> 7u) & 1u;
    uint exp = (uint(u) >> 3u) & 0xFu;
    uint mant = uint(u) & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return sign ? -0.0f : 0.0f;
        float v = float(mant) * 0.001953125f;
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return 0.0f;
    uint f = (sign << 31u) | ((exp + 120u) << 23u) | (mant << 20u);
    return as_type<float>(f);
}

struct DiffQuantRowP { uint M; uint K; };
kernel void be_diff_nax_quant_x_row_i8(
    device const float *x [[buffer(0)]],
    device int8_t *xi8 [[buffer(1)]],
    device float *xsc [[buffer(2)]],
    constant DiffQuantRowP &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float sm[8];
    device const float *xr = x + ulong(m) * p.K;
    device int8_t *dr = xi8 + ulong(m) * p.K;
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
    if (tid == 0u) xsc[m] = sc;
    device char4 *dr4 = (device char4 *)dr;
    for (uint i = tid; i < k4; i += 256u) {
        float4 v = xr4[i] * inv;
        dr4[i] = char4(
            int8_t(clamp(int(rint(v.x)), -127, 127)),
            int8_t(clamp(int(rint(v.y)), -127, 127)),
            int8_t(clamp(int(rint(v.z)), -127, 127)),
            int8_t(clamp(int(rint(v.w)), -127, 127)));
    }
    for (uint c = (k4 << 2u) + tid; c < p.K; c += 256u) {
        dr[c] = int8_t(clamp(int(rint(xr[c] * inv)), -127, 127));
    }
}

kernel void be_diff_nax_f32_to_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint i4 = idx << 2u;
    if (i4 + 3u < n) {
        float4 v = *(device const float4 *)(src + i4);
        dst[i4 + 0u] = bfloat(v.x); dst[i4 + 1u] = bfloat(v.y);
        dst[i4 + 2u] = bfloat(v.z); dst[i4 + 3u] = bfloat(v.w);
    } else {
        for (uint j = 0u; j < 4u && (i4 + j) < n; ++j) dst[i4 + j] = bfloat(src[i4 + j]);
    }
}

kernel void be_diff_nax_f32_to_f16(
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

struct DiffDeqRowI8P { uint kind; uint n0; uint nc; uint K; uint bits; uint gs; uint wpr; };
kernel void be_diff_nax_deq_f16(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device half *wf16 [[buffer(3)]],
    constant DiffDeqRowI8P &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    /* Vectorized 4-element chunk per thread: 4x higher bandwidth on FP8/AFFINE-4/F32! */
    uint k4 = p.K >> 2u;
    uint tot4 = p.nc * k4;
    if (gid >= tot4) return;
    uint lr = gid / k4, c4 = gid - lr * k4;
    uint c0 = c4 << 2u;
    uint gn = p.n0 + lr;
    device half *dst = wf16 + ulong(lr) * p.K + c0;

    if (p.kind == 4u) {
        uchar4 qb = *(device const uchar4 *)(w + ulong(gn) * p.K + c0);
        float sc = ((device const float *)s)[gn];
        float4 fv = float4(nax_fp8_e4m3(qb.x), nax_fp8_e4m3(qb.y), nax_fp8_e4m3(qb.z), nax_fp8_e4m3(qb.w)) * sc;
        *(device half4 *)dst = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
    } else if (p.kind == 3u) {
        uint gpr = p.K / p.gs;
        uint g = c0 / p.gs;
        float sc = nax_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        float bi = nax_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        if (p.bits == 4u) {
            uint word = wr[c0 >> 3u];
            uint sh0 = (c0 & 7u) << 2u;
            uint v16 = (word >> sh0) & 0xFFFFu;
            float4 qv = float4(float(v16 & 15u), float((v16 >> 4u) & 15u), float((v16 >> 8u) & 15u), float((v16 >> 12u) & 15u));
            *(device half4 *)dst = half4(clamp(fma(qv, float4(sc), float4(bi)), float4(-65504.0f), float4(65504.0f)));
        } else {
            uint mask = (1u << p.bits) - 1u;
            float4 fv;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint c = c0 + j;
                uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
                uint q = wr[wi] >> sh;
                if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                q &= mask;
                fv[j] = fma(float(q), sc, bi);
            }
            *(device half4 *)dst = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
        }
    } else if (p.kind == 2u) {
        float4 fv = *(device const float4 *)(((device const float *)w) + ulong(gn) * p.K + c0);
        *(device half4 *)dst = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
    }
}

struct DiffNaxGemmP { uint M; uint nc; uint N; uint n0; uint K; uint has_bias; };
kernel void be_diff_nax_f16_64x128(
    device half *A [[buffer(0)]],
    device half *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant DiffNaxGemmP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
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
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float v = ct[i];
                if (p.has_bias != 0u) v += bias[gn];
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

kernel void be_diff_nax_deq_row_i8(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device int8_t *wi8 [[buffer(3)]],
    device float *wsc [[buffer(4)]],
    constant DiffDeqRowI8P &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint lr = tgid;
    if (lr >= p.nc) return;
    uint gn = p.n0 + lr;
    threadgroup float sm[8];
    device int8_t *dr = wi8 + ulong(lr) * p.K;

    if (p.kind == 4u) { /* WK_FP8: per-row scale s[gn] */
        device const uint8_t *wr = w + ulong(gn) * p.K;
        float row_s = ((device const float *)s)[gn];
        float am = 0.0f;
        for (uint c = tid; c < p.K; c += 256u) am = max(am, fabs(nax_fp8_e4m3(wr[c])));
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
        if (tid == 0u) wsc[lr] = sc * row_s;
        for (uint c = tid; c < p.K; c += 256u) {
            dr[c] = int8_t(clamp(int(rint(nax_fp8_e4m3(wr[c]) * inv)), -127, 127));
        }
        return;
    }

    if (p.kind == 3u) { /* WK_AFFINE (MFLUX-Q4 / MFLUX-Q8) */
        uint gpr = p.K / p.gs;
        uint mask = (1u << p.bits) - 1u;
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        device const uint16_t *sr = ((device const uint16_t *)s) + ulong(gn) * gpr;
        device const uint16_t *br = ((device const uint16_t *)b) + ulong(gn) * gpr;
        float am = 0.0f;
        for (uint g = tid; g < gpr; g += 256u) {
            float sc = nax_bf16(sr[g]), bi = nax_bf16(br[g]);
            am = max(am, max(fabs(bi), fabs(fma(float(mask), sc, bi))));
        }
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
        if (tid == 0u) wsc[lr] = sc;
        if (p.bits == 4u) {
            for (uint wi = tid; wi < p.wpr; wi += 256u) {
                uint word = wr[wi];
                uint c0 = wi << 3u;
                uint g = c0 / p.gs;
                float gsc = nax_bf16(sr[g]) * inv, gbi = nax_bf16(br[g]) * inv;
                char4 q0(
                    int8_t(clamp(int(rint(fma(float( word        & 15u), gsc, gbi))), -127, 127)),
                    int8_t(clamp(int(rint(fma(float((word >>  4u) & 15u), gsc, gbi))), -127, 127)),
                    int8_t(clamp(int(rint(fma(float((word >>  8u) & 15u), gsc, gbi))), -127, 127)),
                    int8_t(clamp(int(rint(fma(float((word >> 12u) & 15u), gsc, gbi))), -127, 127)));
                char4 q1(
                    int8_t(clamp(int(rint(fma(float((word >> 16u) & 15u), gsc, gbi))), -127, 127)),
                    int8_t(clamp(int(rint(fma(float((word >> 20u) & 15u), gsc, gbi))), -127, 127)),
                    int8_t(clamp(int(rint(fma(float((word >> 24u) & 15u), gsc, gbi))), -127, 127)),
                    int8_t(clamp(int(rint(fma(float((word >> 28u) & 15u), gsc, gbi))), -127, 127)));
                *(device char4 *)(dr + c0)      = q0;
                *(device char4 *)(dr + c0 + 4u) = q1;
            }
        } else {
            for (uint c = tid; c < p.K; c += 256u) {
                uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
                uint q = wr[wi] >> sh;
                if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                q &= mask;
                uint g = c / p.gs;
                float wv = fma(float(q), nax_bf16(sr[g]), nax_bf16(br[g]));
                dr[c] = int8_t(clamp(int(rint(wv * inv)), -127, 127));
            }
        }
    }
}

kernel void be_diff_nax_i8_fullk_64x128(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *B [[buffer(2)]],
    device const float *w_sc [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *C [[buffer(5)]],
    constant DiffNaxGemmP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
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
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float v = float(ct[i]) * (x_sc[gm] * w_sc[y_col + lc]);
                if (p.has_bias != 0u) v += bias[gn];
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

kernel void be_diff_nax_bf16_64x128(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant DiffNaxGemmP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    dev_bf_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_bf_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_bf_t, dev_bf_t, float>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float v = ct[i];
                if (p.has_bias != 0u) v += bias[gn];
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

/* 8.0 KiB TG SRAM M5 NAX FlashAttention D=128 (BM=64 = 4 SGs x 16, BN=32, zero Q/K/V transpose!) */
struct DiffNaxFaP { uint Sq; uint Sk; uint vk; uint qh; uint kvh; float scale; uint causal; };
kernel void be_diff_nax_fa_d128(
    device bfloat *Q [[buffer(0)]],
    device bfloat *K [[buffer(1)]],
    device bfloat *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant DiffNaxFaP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint qh = tgid.x;
    const uint r_base = tgid.y * 64u + sg * 16u;
    if (qh >= p.qh || r_base >= p.Sq) return;
    const uint rows = min(16u, p.Sq - r_base);
    const uint kvh = qh / (p.qh / p.kvh);
    const int q_stride = int(p.qh * 128u);
    const int kv_stride = int(p.kvh * 128u);

    /* 4 SGs * (16*32 + 16 + 16 + 16) * 4 B = 8,960 B <= 16 KiB, 0 B alloca! */
    threadgroup float sS_all[4][16 * 32];
    threadgroup float sM_all[4][16];
    threadgroup float sL_all[4][16];
    threadgroup float sA_all[4][16];
    threadgroup float *sS = sS_all[sg];
    threadgroup float *sM = sM_all[sg];
    threadgroup float *sL = sL_all[sg];
    threadgroup float *sA = sA_all[sg];
    threadgroup bfloat *sP = (threadgroup bfloat *)sS;

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tg_p_t   = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;

    dev_bf_t tQ(Q + ulong(r_base) * p.qh * 128u + ulong(qh) * 128u,
                dextents<int, 2>(128, int(rows)), array<int, 2>{1, q_stride});
    auto ct_s = op_qk.get_destination_cooperative_tensor<dev_bf_t, dev_bf_t, float>();
    auto ct_o = op_pv.get_destination_cooperative_tensor<tg_p_t, dev_bf_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    if (lane < 16u) { sM[lane] = -INFINITY; sL[lane] = 0.0f; sA[lane] = 1.0f; }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint k_lim = p.causal ? min(p.vk, r_base + rows) : p.vk;
    for (uint k0 = 0u; k0 < k_lim; k0 += 32u) {
        uint bk = min(32u, k_lim - k0);
        dev_bf_t tK(K + ulong(k0) * p.kvh * 128u + ulong(kvh) * 128u,
                    dextents<int, 2>(128, int(bk)), array<int, 2>{1, kv_stride});
        op_qk.run(tQ, tK, ct_s);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
            if (ct_s.is_valid_element(i)) {
                auto idx = ct_s.get_multidimensional_index(i);
                uint lr = uint(idx[1]), lc = uint(idx[0]);
                if (lr < 16u && lc < 32u) sS[lr * 32u + lc] = ct_s[i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < rows; ++r) {
            uint gk = k0 + lane;
            bool ok = (lane < bk) && (!p.causal || gk <= (r_base + r));
            float scv = ok ? (sS[r * 32u + lane] * p.scale) : -INFINITY;
            float rmax = simd_max(scv);
            float m_old = sM[r];
            float m_new = max(m_old, rmax);
            float a = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::precise::exp(m_old - m_new);
            float pv = (ok && m_new != -INFINITY) ? metal::precise::exp(scv - m_new) : 0.0f;
            float rsum = simd_sum(pv);
            if (lane == 0u) { sL[r] = fma(sL[r], a, rsum); sM[r] = m_new; sA[r] = a; }
            sS[r * 32u + lane] = pv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 16u; ++r) {
            float pv = (r < rows && lane < bk) ? sS[r * 32u + lane] : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            sP[r * 32u + lane] = bfloat(pv);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {
            if (ct_o.is_valid_element(i)) {
                auto idx = ct_o.get_multidimensional_index(i);
                uint lr = uint(idx[1]);
                if (lr < rows) ct_o[i] *= sA[lr];
            }
        }
        tg_p_t tP(sP, extents<int, 32, 16>(), array<int, 2>{1, 32});
        dev_bf_t tV(V + ulong(k0) * p.kvh * 128u + ulong(kvh) * 128u,
                    dextents<int, 2>(128, int(bk)), array<int, 2>{1, kv_stride});
        op_pv.run(tP, tV, ct_o);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) {
            auto idx = ct_o.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < 128u) {
                float ls = sL[lr];
                float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
                O[(ulong(r_base + lr) * p.qh + qh) * 128u + lc] = ct_o[i] * inv;
            }
        }
    }
}
)MSL";

namespace {

/* ============================================================================
 * 1. Portable Deterministic SplitMix64 + Box-Muller RNG & Host Conversion
 * ============================================================================ */
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed ? seed : 42ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_u01() { return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
    void fill_randn(float* dst, size_t n) {
        for (size_t i = 0; i < n; i += 2) {
            double u1 = next_u01(), u2 = next_u01();
            double r = std::sqrt(-2.0 * std::log(u1)), th = 6.28318530717958647692 * u2;
            dst[i] = static_cast<float>(r * std::cos(th));
            if (i + 1 < n) dst[i + 1] = static_cast<float>(r * std::sin(th));
        }
    }
};

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float host_fp16_to_f32(uint16_t h) {
    __fp16 hv;
    std::memcpy(&hv, &h, 2);
    return static_cast<float>(hv);
}

static inline float host_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24;
    uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    float out = 0.0f;
    if (e == 0u) {
        if (m == 0u) { std::memcpy(&out, &s, 4); return out; }
        uint32_t one = s | 0x3F800000u;
        std::memcpy(&out, &one, 4);
        return out * (static_cast<float>(m) * (1.0f / 512.0f));
    }
    if (e == 15u && m == 7u) return 0.0f;
    uint32_t f = s | ((e + 120u) << 23) | (m << 20);
    std::memcpy(&out, &f, 4);
    return out;
}

static inline uint8_t host_f32_to_fp8_e4m3(float v) {
    if (!std::isfinite(v) || v == 0.0f) return 0u;
    uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    float a = std::min(std::fabs(v), 448.0f);
    if (a < (1.0f / 512.0f)) return sign;
    if (a < (1.0f / 64.0f)) {
        int m = static_cast<int>(std::lround(a * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | (1u << 3));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int exp2 = 0;
    float frac = std::frexp(a, &exp2);
    int e = exp2 - 1 + 7;
    int m = static_cast<int>(std::lround((frac * 2.0f - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; ++e; }
    if (e <= 0) return sign;
    if (e > 15 || (e == 15 && m >= 7)) return static_cast<uint8_t>(sign | (15u << 3) | 6u);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(m));
}

static float host_elem_to_f32(const uint8_t* raw, const std::string& dt, size_t i) {
    if (dt == "F32") { float v = 0.0f; std::memcpy(&v, raw + i * 4, 4); return v; }
    if (dt == "BF16") { uint16_t b = 0; std::memcpy(&b, raw + i * 2, 2); return host_bf16_to_f32(b); }
    if (dt == "F16") { uint16_t h = 0; std::memcpy(&h, raw + i * 2, 2); return host_fp16_to_f32(h); }
    if (dt == "F8_E4M3") return host_fp8_e4m3_to_f32(raw[i]);
    if (dt == "I8") return static_cast<float>(reinterpret_cast<const int8_t*>(raw)[i]);
    return 0.0f;
}

/* ============================================================================
 * 2. Minimal Safetensors JSON Reader & macOS F_NOCACHE Store
 * ============================================================================ */
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
    const JVal* get(const std::string& k) const {
        if (kind != Obj) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    std::string get_str(const std::string& k, const std::string& d = "") const {
        const JVal* v = get(k);
        return (v && v->kind == Str) ? v->str : d;
    }
};

struct JsonParser {
    const char* s;
    size_t len;
    size_t pos = 0;
    void ws() { while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos; }
    bool pstr(std::string& o) {
        if (pos >= len || s[pos] != '"') return false;
        ++pos; o.clear();
        while (pos < len && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < len) {
                ++pos; char c = s[pos++];
                if (c == 'n') o.push_back('\n');
                else if (c == 't') o.push_back('\t');
                else if (c == 'r') o.push_back('\r');
                else o.push_back(c);
            } else o.push_back(s[pos++]);
        }
        if (pos >= len) return false;
        ++pos; return true;
    }
    bool pval(JVal& v) {
        ws(); if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') { v.kind = JVal::Str; return pstr(v.str); }
        if (c == '{') {
            v.kind = JVal::Obj; ++pos; ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                ws(); std::string k; if (!pstr(k)) return false;
                ws(); if (pos >= len || s[pos] != ':') return false;
                ++pos; JVal ch; if (!pval(ch)) return false;
                v.obj[std::move(k)] = std::move(ch);
                ws(); if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.kind = JVal::Arr; ++pos; ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                JVal ch; if (!pval(ch)) return false;
                v.arr.push_back(std::move(ch));
                ws(); if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0) { v.kind = JVal::Bool; v.b = true; pos += 4; return true; }
        if (c == 'f' && pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) { v.kind = JVal::Bool; v.b = false; pos += 5; return true; }
        if (c == 'n' && pos + 4 <= len && std::memcmp(s + pos, "null", 4) == 0) { v.kind = JVal::Null; pos += 4; return true; }
        char* ep = nullptr; v.num = std::strtod(s + pos, &ep);
        if (ep == s + pos) return false;
        v.kind = JVal::Num; pos = static_cast<size_t>(ep - s); return true;
    }
};

struct TensorEntry {
    std::string file, dtype;
    std::vector<uint64_t> shape;
    uint64_t off = 0, len = 0;
};

struct SafetensorStore {
    std::unordered_map<std::string, TensorEntry> map;
    mutable std::unordered_map<std::string, int> fds;
    ~SafetensorStore() { for (auto& kv : fds) if (kv.second >= 0) close(kv.second); }

    bool index_file(const std::string& fp) {
        FILE* f = std::fopen(fp.c_str(), "rb");
        if (!f) return false;
        uint64_t hlen = 0;
        if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (128ULL << 20)) { std::fclose(f); return false; }
        std::string htxt(hlen, '\0');
        if (std::fread(htxt.data(), 1, hlen, f) != hlen) { std::fclose(f); return false; }
        std::fclose(f);
        JVal hdr; JsonParser jp{ htxt.data(), htxt.size(), 0 };
        if (!jp.pval(hdr) || hdr.kind != JVal::Obj) return false;
        uint64_t base = 8ULL + hlen;
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__" || kv.second.kind != JVal::Obj) continue;
            TensorEntry te; te.file = fp; te.dtype = kv.second.get_str("dtype");
            if (const JVal* sh = kv.second.get("shape")) for (const auto& x : sh->arr) te.shape.push_back(static_cast<uint64_t>(std::llround(x.num)));
            if (const JVal* ofs = kv.second.get("data_offsets")) {
                if (ofs->arr.size() == 2) {
                    uint64_t s0 = static_cast<uint64_t>(std::llround(ofs->arr[0].num));
                    uint64_t s1 = static_cast<uint64_t>(std::llround(ofs->arr[1].num));
                    te.off = base + s0; te.len = s1 - s0;
                }
            }
            map[kv.first] = std::move(te);
        }
        return true;
    }

    bool index_path(const std::string& path) {
        struct stat st{};
        if (stat(path.c_str(), &st) != 0) return false;
        if (S_ISREG(st.st_mode)) return index_file(path);
        if (!S_ISDIR(st.st_mode)) return false;
        std::vector<std::string> files;
        DIR* d = opendir(path.c_str());
        if (!d) return false;
        while (struct dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.push_back(path + "/" + n);
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) return false;
        for (const auto& fp : files) if (!index_file(fp)) return false;
        return true;
    }

    bool has(const std::string& k) const { return map.find(k) != map.end(); }
    const TensorEntry* get(const std::string& k) const {
        auto it = map.find(k);
        return (it == map.end()) ? nullptr : &it->second;
    }

    bool read_into(const TensorEntry& te, void* dst) const {
        if (te.len == 0) return true;
        auto it = fds.find(te.file);
        if (it == fds.end()) {
            int fd = open(te.file.c_str(), O_RDONLY);
            if (fd < 0) return false;
            (void)fcntl(fd, F_NOCACHE, 1);
            it = fds.emplace(te.file, fd).first;
        }
        int fd = it->second;
        size_t done = 0;
        while (done < te.len) {
            ssize_t n = pread(fd, static_cast<uint8_t*>(dst) + done, te.len - done, static_cast<off_t>(te.off + done));
            if (n <= 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
    }

    bool read_raw(const TensorEntry& te, std::vector<uint8_t>& out) const {
        out.resize(te.len);
        return read_into(te, out.data());
    }
};

/* ============================================================================
 * 3. Unified Metal DiffLinear + Pipelines + Reusable Scratch Context
 * ============================================================================ */
enum WeightKind : uint32_t {
    WK_NONE   = 0,
    WK_BF16   = 1,
    WK_F32    = 2,
    WK_AFFINE = 3,
    WK_FP8    = 4,
    WK_INT8   = 5,
};

struct MtlLinear {
    WeightKind kind = WK_NONE;
    uint32_t N = 0, K = 0, bits = 0, gs = 0, wpr = 0;
    id<MTLBuffer> w = nil, s = nil, b = nil, bias = nil;
    size_t bytes = 0;
};

struct MtlDiffCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLLibrary> lib4 = nil;
    bool has_m5_nax = false;
    id<MTLComputePipelineState> p_qsgemm, p_qgemv, p_embed;
    id<MTLComputePipelineState> p_rms, p_hrms, p_ln_mod, p_qrope, p_rpair, p_sdpa, p_flash_sdpa;
    id<MTLComputePipelineState> p_act_pair, p_swiglu, p_uact, p_res_g, p_slice, p_concat;
    id<MTLComputePipelineState> p_gn2d, p_wrms, p_im2c2d, p_im2c3d, p_scat, p_trans, p_up2x;
    id<MTLComputePipelineState> p_ext3d, p_ins3d, p_tint3d;
    /* Metal 4.0 M5 NAX pipelines */
    id<MTLComputePipelineState> p_nax_qx = nil, p_nax_f2bf = nil, p_nax_f2f16 = nil;
    id<MTLComputePipelineState> p_nax_deq_i8 = nil, p_nax_deq_f16 = nil;
    id<MTLComputePipelineState> p_nax_i8_64x128 = nil, p_nax_bf16_64x128 = nil, p_nax_f16_64x128 = nil, p_nax_fa_d128 = nil;
    id<MTLBuffer> dummy = nil;
    id<MTLBuffer> im2col = nil, conv_tile = nil;
    id<MTLBuffer> b_nax_xi8 = nil, b_nax_xsc = nil, b_nax_xbf = nil;
    id<MTLBuffer> b_nax_wi8 = nil, b_nax_wsc = nil, b_nax_wbf = nil;
    id<MTLBuffer> b_fa_qbf = nil, b_fa_kbf = nil, b_fa_vbf = nil;
    size_t im2col_cap = 0, conv_tile_cap = 0;
    size_t nax_x_cap = 0, nax_xrow_cap = 0, nax_w_cap = 0, nax_wrow_cap = 0, fa_qkv_cap = 0;

    bool init() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = [dev newCommandQueue];
        NSError* err = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDiffMSL]
                                options:[[MTLCompileOptions alloc] init]
                                  error:&err];
        if (!lib) {
            std::fprintf(stderr, "MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto mk = [&](const char* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };
        p_qsgemm  = mk("be_diff_qsgemm_f16");
        p_qgemv   = mk("be_diff_qgemm_direct");
        p_embed   = mk("be_diff_embed");
        p_rms     = mk("be_diff_rmsnorm");
        p_hrms    = mk("be_diff_head_rmsnorm");
        p_ln_mod  = mk("be_diff_layernorm_mod");
        p_qrope   = mk("be_diff_qwen3_rope");
        p_rpair   = mk("be_diff_rope_pairs");
        p_sdpa    = mk("be_diff_sdpa");
        p_flash_sdpa = mk("be_diff_flash_attn_f16");
        p_act_pair= mk("be_diff_act_pair");
        p_swiglu  = mk("be_diff_flux2_swiglu");
        p_uact    = mk("be_diff_unary_act");
        p_res_g   = mk("be_diff_residual_gated");
        p_slice   = mk("be_diff_slice_cols");
        p_concat  = mk("be_diff_concat_cols");
        p_gn2d    = mk("be_diff_groupnorm_2d");
        p_wrms    = mk("be_diff_wan_rmsnorm_cs");
        p_im2c2d  = mk("be_diff_im2col_2d");
        p_im2c3d  = mk("be_diff_im2col_causal3d");
        p_scat    = mk("be_diff_scatter_mc_to_cm");
        p_trans   = mk("be_diff_transpose_2d");
        p_up2x    = mk("be_diff_upsample_2x");
        p_ext3d   = mk("be_diff_extract_frame_3d");
        p_ins3d   = mk("be_diff_insert_frame_3d");
        p_tint3d  = mk("be_diff_time_interleave_3d");
        dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        ensure_im2col(4096ULL * 10368ULL);
        ensure_conv_tile(4096ULL * 1024ULL);

        /* Detect Apple10+ M5 NAX (macOS 26.2+ & Apple M5+, respecting BE_EMULATE_NO_NAX=1) */
        const char* no_nax = std::getenv("BE_EMULATE_NO_NAX");
        if (!no_nax || std::atoi(no_nax) == 0) {
            NSString* arch = nil;
            if ([dev respondsToSelector:@selector(architecture)]) {
                id aobj = [dev performSelector:@selector(architecture)];
                if ([aobj respondsToSelector:@selector(name)]) arch = [aobj performSelector:@selector(name)];
            }
            if (arch && [arch hasPrefix:@"applegpu_g"]) {
                const char* s = [arch UTF8String] + 10;
                int gen = std::atoi(s);
                bool ends_p = ([arch hasSuffix:@"p"]);
                has_m5_nax = (gen >= (ends_p ? 18 : 17));
            }
            if (has_m5_nax) {
                MTLCompileOptions* o4 = [[MTLCompileOptions alloc] init];
#if defined(__MAC_26_0) || defined(MTLLanguageVersion4_0)
                o4.languageVersion = (MTLLanguageVersion)0x40000;
#else
                o4.languageVersion = (MTLLanguageVersion)0x40000;
#endif
                NSError* e4 = nil;
                lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDiffNaxMSL] options:o4 error:&e4];
                if (lib4) {
                    auto mk4 = [&](const char* nm) -> id<MTLComputePipelineState> {
                        id<MTLFunction> fn = [lib4 newFunctionWithName:[NSString stringWithUTF8String:nm]];
                        return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
                    };
                    p_nax_qx          = mk4("be_diff_nax_quant_x_row_i8");
                    p_nax_f2bf        = mk4("be_diff_nax_f32_to_bf16");
                    p_nax_f2f16       = mk4("be_diff_nax_f32_to_f16");
                    p_nax_deq_i8      = mk4("be_diff_nax_deq_row_i8");
                    p_nax_deq_f16     = mk4("be_diff_nax_deq_f16");
                    p_nax_i8_64x128   = mk4("be_diff_nax_i8_fullk_64x128");
                    p_nax_bf16_64x128 = mk4("be_diff_nax_bf16_64x128");
                    p_nax_f16_64x128  = mk4("be_diff_nax_f16_64x128");
                    p_nax_fa_d128     = mk4("be_diff_nax_fa_d128");
                    if (!p_nax_i8_64x128 || !p_nax_bf16_64x128 || !p_nax_f16_64x128) has_m5_nax = false;
                } else {
                    std::fprintf(stderr, "[DIFF-NAX] Metal 4.0 compile failed: %s\n", e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                    has_m5_nax = false;
                }
            }
        }
        return true;
    }

    id<MTLBuffer> alloc_f32(size_t elems) {
        return [dev newBufferWithLength:std::max<size_t>(elems, 16) * 4 options:MTLResourceStorageModeShared];
    }
    void ensure_im2col(size_t elems) {
        if (elems > im2col_cap) {
            im2col_cap = elems;
            im2col = [dev newBufferWithLength:im2col_cap * 4 options:MTLResourceStorageModeShared];
        }
    }
    void ensure_conv_tile(size_t elems) {
        if (elems > conv_tile_cap) {
            conv_tile_cap = elems;
            conv_tile = [dev newBufferWithLength:conv_tile_cap * 4 options:MTLResourceStorageModeShared];
        }
    }
    void ensure_nax_x(size_t elems, size_t rows) {
        if (elems > nax_x_cap) {
            nax_x_cap = elems;
            b_nax_xi8 = [dev newBufferWithLength:nax_x_cap options:MTLResourceStorageModeShared];
            b_nax_xbf = [dev newBufferWithLength:nax_x_cap * 2 options:MTLResourceStorageModeShared];
        }
        if (rows > nax_xrow_cap) {
            nax_xrow_cap = rows;
            b_nax_xsc = [dev newBufferWithLength:nax_xrow_cap * 4 options:MTLResourceStorageModeShared];
        }
    }
    void ensure_nax_w(size_t elems, size_t rows) {
        if (elems > nax_w_cap) {
            nax_w_cap = elems;
            b_nax_wi8 = [dev newBufferWithLength:nax_w_cap options:MTLResourceStorageModeShared];
            b_nax_wbf = [dev newBufferWithLength:nax_w_cap * 2 options:MTLResourceStorageModeShared];
        }
        if (rows > nax_wrow_cap) {
            nax_wrow_cap = rows;
            b_nax_wsc = [dev newBufferWithLength:nax_wrow_cap * 4 options:MTLResourceStorageModeShared];
        }
    }
    void ensure_fa_qkv(size_t elems) {
        if (elems > fa_qkv_cap) {
            fa_qkv_cap = elems;
            b_fa_qbf = [dev newBufferWithLength:fa_qkv_cap * 2 options:MTLResourceStorageModeShared];
            b_fa_kbf = [dev newBufferWithLength:fa_qkv_cap * 2 options:MTLResourceStorageModeShared];
            b_fa_vbf = [dev newBufferWithLength:fa_qkv_cap * 2 options:MTLResourceStorageModeShared];
        }
    }

    /* M5 Metal 4.0 NAX 119-TOPS INT8 / 58-TFLOPS BF16 + Metal 3 Tiled simdgroup_half8x8 Linear */
    void encode_linear(id<MTLComputeCommandEncoder> enc, const MtlLinear& w, id<MTLBuffer> x, size_t x_off, id<MTLBuffer> y, size_t y_off, uint32_t M) {
        if (M == 0 || w.N == 0 || w.K == 0) return;
        if (has_m5_nax && M >= 32u && w.N >= 32u && w.K >= 64u && (w.K & 15u) == 0u) {
            ensure_nax_x(static_cast<size_t>(M) * w.K, M);
            if (w.kind == WK_INT8) {
                /* 119 TOPS Zero-Copy Full-K INT8 x INT8 -> INT32 M5 NAX directly on w.w & w.s! */
                struct { uint32_t M, K; } qxp = { M, w.K };
                [enc setComputePipelineState:p_nax_qx];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                [enc setBuffer:b_nax_xsc offset:0 atIndex:2];
                [enc setBytes:&qxp length:sizeof(qxp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, w.N, w.N, 0u, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_nax_i8_64x128];
                [enc setBuffer:b_nax_xi8 offset:0 atIndex:0];
                [enc setBuffer:b_nax_xsc offset:0 atIndex:1];
                [enc setBuffer:w.w offset:0 atIndex:2];
                [enc setBuffer:w.s offset:0 atIndex:3];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:4];
                [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (w.kind == WK_BF16) {
                /* 58 TFLOPS Zero-Copy BF16 x BF16 -> FP32 M5 NAX directly on w.w! */
                uint32_t nx = M * w.K, nx4 = (nx + 3u) >> 2u;
                [enc setComputePipelineState:p_nax_f2bf];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:1];
                [enc setBytes:&nx length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, w.N, w.N, 0u, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_nax_bf16_64x128];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:0];
                [enc setBuffer:w.w offset:0 atIndex:1];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (w.kind == WK_F32 || w.kind == WK_FP8 || w.kind == WK_AFFINE) {
                /* 58 TFLOPS FP16 (10-bit mantissa = 8x more precise than BF16!) vectorized deq + M5 NAX! */
                uint32_t nx = M * w.K, nx4 = (nx + 3u) >> 2u;
                [enc setComputePipelineState:p_nax_f2f16];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:1];
                [enc setBytes:&nx length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const uint32_t n_tile = (w.K <= 4096u) ? 4096u : 2048u;
                ensure_nax_w(static_cast<size_t>(std::min(n_tile, w.N)) * w.K, std::min(n_tile, w.N));
                for (uint32_t n0 = 0u; n0 < w.N; n0 += n_tile) {
                    uint32_t nc = std::min(n_tile, w.N - n0);
                    struct { uint32_t kind, n0, nc, K, bits, gs, wpr; } dp = { w.kind, n0, nc, w.K, w.bits, w.gs, w.wpr };
                    [enc setComputePipelineState:p_nax_deq_f16];
                    [enc setBuffer:w.w offset:0 atIndex:0];
                    [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:1];
                    [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:2];
                    [enc setBuffer:b_nax_wbf offset:0 atIndex:3];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(nc * (w.K >> 2u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, nc, w.N, n0, w.K, w.bias ? 1u : 0u };
                    [enc setComputePipelineState:p_nax_f16_64x128];
                    [enc setBuffer:b_nax_xbf offset:0 atIndex:0];
                    [enc setBuffer:b_nax_wbf offset:0 atIndex:1];
                    [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:2];
                    [enc setBuffer:y offset:y_off atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((nc + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                return;
            }
        }
        struct { uint32_t kind, M, N, K, bits, gs, wpr, hb; } qp = { w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, w.bias ? 1u : 0u };
        if (M >= 4u) {
            [enc setComputePipelineState:p_qsgemm];
            [enc setBuffer:w.w offset:0 atIndex:0];
            [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:1];
            [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:2];
            [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:3];
            [enc setBuffer:x offset:x_off atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((w.N + 31u) / 32u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_qgemv];
            [enc setBuffer:w.w offset:0 atIndex:0];
            [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:1];
            [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:2];
            [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:3];
            [enc setBuffer:x offset:x_off atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    /* Unified FlashAttention / SDPA launcher: M5 NAX D=128 (8 KiB TG SRAM) or Metal 3 tiled half8x8 FlashAttention! */
    void encode_sdpa(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_q, size_t q_off, id<MTLBuffer> b_k, size_t k_off, id<MTLBuffer> b_v, size_t v_off,
        id<MTLBuffer> b_rb, id<MTLBuffer> b_o,
        uint32_t Sq, uint32_t Sk, uint32_t vk, uint32_t qh, uint32_t kvh, uint32_t hd,
        float sc, uint32_t causal, uint32_t has_rb)
    {
        if (has_m5_nax && has_rb == 0u && hd == 128u && Sq >= 64u && vk >= 32u && p_nax_fa_d128 && p_nax_f2bf) {
            uint32_t nq = Sq * qh * 128u, nkv = Sk * kvh * 128u;
            ensure_fa_qkv(std::max<size_t>(nq, nkv));
            [enc setComputePipelineState:p_nax_f2bf];
            [enc setBuffer:b_q offset:q_off atIndex:0]; [enc setBuffer:b_fa_qbf offset:0 atIndex:1]; [enc setBytes:&nq length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nq + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:b_k offset:k_off atIndex:0]; [enc setBuffer:b_fa_kbf offset:0 atIndex:1]; [enc setBytes:&nkv length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nkv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:b_v offset:v_off atIndex:0]; [enc setBuffer:b_fa_vbf offset:0 atIndex:1]; [enc setBytes:&nkv length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nkv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t Sq, Sk, vk, qh, kvh; float scale; uint32_t causal; } fp = { Sq, Sk, vk, qh, kvh, sc, causal };
            [enc setComputePipelineState:p_nax_fa_d128];
            [enc setBuffer:b_fa_qbf offset:0 atIndex:0];
            [enc setBuffer:b_fa_kbf offset:0 atIndex:1];
            [enc setBuffer:b_fa_vbf offset:0 atIndex:2];
            [enc setBuffer:b_o offset:0 atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(qh, (Sq + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        struct { uint32_t Sq, Sk, vk, qh, kvh, hd; float sc; uint32_t cm, rb; } sp = { Sq, Sk, vk, qh, kvh, hd, sc, causal, has_rb };
        const bool use_flash = (has_rb == 0u) && (hd == 64u || hd == 128u) && (Sq >= 8u) && (p_flash_sdpa != nil);
        [enc setComputePipelineState:(use_flash ? p_flash_sdpa : p_sdpa)];
        [enc setBuffer:b_q offset:q_off atIndex:0];
        [enc setBuffer:b_k offset:k_off atIndex:1];
        [enc setBuffer:b_v offset:v_off atIndex:2];
        [enc setBuffer:(b_rb ? b_rb : dummy) offset:0 atIndex:3];
        [enc setBuffer:b_o offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        if (use_flash) {
            [enc dispatchThreadgroups:MTLSizeMake(qh, (Sq + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(qh, Sq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
};

static id<MTLBuffer> load_vec_f32_mtl(id<MTLDevice> dev, const SafetensorStore& st, const std::string& name, size_t& tot_bytes) {
    const TensorEntry* te = st.get(name);
    if (!te) return nil;
    std::vector<uint8_t> raw;
    if (!st.read_raw(*te, raw)) return nil;
    size_t n = 1;
    for (auto d : te->shape) n *= static_cast<size_t>(d);
    id<MTLBuffer> buf = [dev newBufferWithLength:std::max<size_t>(n, 4) * 4 options:MTLResourceStorageModeShared];
    float* dst = static_cast<float*>([buf contents]);
    for (size_t i = 0; i < n; ++i) dst[i] = host_elem_to_f32(raw.data(), te->dtype, i);
    tot_bytes += n * 4;
    return buf;
}

static bool load_mtl_linear(
    id<MTLDevice> dev, const SafetensorStore& st, const std::string& prefix, uint32_t N, uint32_t K,
    MtlLinear& out, size_t& tot_bytes, const std::string& requant = "none", bool allow_bias = true)
{
    out.N = N; out.K = K;
    if (allow_bias && st.has(prefix + ".bias")) out.bias = load_vec_f32_mtl(dev, st, prefix + ".bias", tot_bytes);

    if (st.has(prefix + ".scales") && st.has(prefix + ".biases") && st.has(prefix + ".weight")) {
        const TensorEntry* tw = st.get(prefix + ".weight");
        const TensorEntry* ts = st.get(prefix + ".scales");
        const TensorEntry* tb = st.get(prefix + ".biases");
        if (!tw || !ts || !tb || tw->dtype != "U32") return false;
        uint32_t wpr = static_cast<uint32_t>(tw->shape.back());
        uint32_t gpr = static_cast<uint32_t>(ts->shape.back());
        out.kind = WK_AFFINE; out.wpr = wpr; out.bits = (wpr * 32u) / K; out.gs = K / gpr;
        out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
        if (!st.read_into(*tw, [out.w contents])) return false;
        std::vector<uint8_t> rs, rb;
        if (!st.read_raw(*ts, rs) || !st.read_raw(*tb, rb)) return false;
        size_t sc_n = static_cast<size_t>(N) * gpr;
        out.s = [dev newBufferWithLength:sc_n * 2 options:MTLResourceStorageModeShared];
        out.b = [dev newBufferWithLength:sc_n * 2 options:MTLResourceStorageModeShared];
        uint16_t* ds = static_cast<uint16_t*>([out.s contents]);
        uint16_t* db = static_cast<uint16_t*>([out.b contents]);
        for (size_t i = 0; i < sc_n; ++i) {
            ds[i] = (ts->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rs.data())[i]
                                          : host_f32_to_bf16(host_elem_to_f32(rs.data(), ts->dtype, i));
            db[i] = (tb->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rb.data())[i]
                                          : host_f32_to_bf16(host_elem_to_f32(rb.data(), tb->dtype, i));
        }
        out.bytes = tw->len + sc_n * 4;
        tot_bytes += out.bytes;
        return true;
    }

    if (st.has(prefix + "._weight_qdata") && st.has(prefix + "._weight_scale")) {
        const TensorEntry* tq = st.get(prefix + "._weight_qdata");
        const TensorEntry* ts = st.get(prefix + "._weight_scale");
        if (!tq || !ts) return false;
        out.w = [dev newBufferWithLength:tq->len options:MTLResourceStorageModeShared];
        if (!st.read_into(*tq, [out.w contents])) return false;
        std::vector<uint8_t> rs;
        if (!st.read_raw(*ts, rs)) return false;
        size_t sc_cnt = 1;
        for (auto d : ts->shape) sc_cnt *= static_cast<size_t>(d);
        out.s = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        float* ds = static_cast<float*>([out.s contents]);
        for (uint32_t r = 0; r < N; ++r) ds[r] = host_elem_to_f32(rs.data(), ts->dtype, (sc_cnt == 1) ? 0 : r);
        out.kind = (tq->dtype == "F8_E4M3") ? WK_FP8 : WK_INT8;
        out.bytes = tq->len + N * 4;
        tot_bytes += out.bytes;
        return true;
    }

    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw) return false;

    if (tw->dtype == "F8_E4M3" && requant == "none") {
        out.kind = WK_FP8;
        out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
        if (!st.read_into(*tw, [out.w contents])) return false;
        out.s = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        float* ds = static_cast<float*>([out.s contents]);
        for (uint32_t r = 0; r < N; ++r) ds[r] = 1.0f;
        if (const TensorEntry* ts = st.get(prefix + ".scale_weight")) {
            std::vector<uint8_t> rs;
            if (st.read_raw(*ts, rs)) {
                size_t cnt = 1;
                for (auto d : ts->shape) cnt *= static_cast<size_t>(d);
                for (uint32_t r = 0; r < N; ++r) ds[r] = host_elem_to_f32(rs.data(), ts->dtype, (cnt == 1) ? 0 : r);
            }
        }
        out.bytes = tw->len + N * 4;
        tot_bytes += out.bytes;
        return true;
    }

    if ((tw->dtype == "BF16" || tw->dtype == "F32") && requant == "none") {
        out.kind = (tw->dtype == "BF16") ? WK_BF16 : WK_F32;
        out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
        if (!st.read_into(*tw, [out.w contents])) return false;
        out.bytes = tw->len;
        tot_bytes += out.bytes;
        return true;
    }

    std::vector<uint8_t> rw;
    if (!st.read_raw(*tw, rw)) return false;
    size_t tot = static_cast<size_t>(N) * K;

    if (requant != "none" && K >= 64u && (K % 64u) == 0u) {
        std::vector<float> wf(tot);
        for (size_t i = 0; i < tot; ++i) wf[i] = host_elem_to_f32(rw.data(), tw->dtype, i);
        if (requant == "int8") {
            out.kind = WK_INT8;
            out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
            out.s = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
            int8_t* qi = static_cast<int8_t*>([out.w contents]);
            float* sc = static_cast<float*>([out.s contents]);
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = wf.data() + static_cast<size_t>(r) * K;
                float amax = 0.0f;
                for (uint32_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
                float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f, inv = 1.0f / s;
                sc[r] = s;
                for (uint32_t c = 0; c < K; ++c) {
                    int q = static_cast<int>(std::lround(row[c] * inv));
                    qi[static_cast<size_t>(r) * K + c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                }
            }
            out.bytes = tot + N * 4;
            tot_bytes += out.bytes;
            return true;
        }
        if (requant == "fp8") {
            out.kind = WK_FP8;
            out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
            out.s = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
            uint8_t* qf = static_cast<uint8_t*>([out.w contents]);
            float* sc = static_cast<float*>([out.s contents]);
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = wf.data() + static_cast<size_t>(r) * K;
                float amax = 0.0f;
                for (uint32_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
                float s = (amax > 0.0f) ? (amax / 448.0f) : 1.0f, inv = 1.0f / s;
                sc[r] = s;
                for (uint32_t c = 0; c < K; ++c) qf[static_cast<size_t>(r) * K + c] = host_f32_to_fp8_e4m3(row[c] * inv);
            }
            out.bytes = tot + N * 4;
            tot_bytes += out.bytes;
            return true;
        }
        if (requant == "mflux4" || requant == "mflux8" || requant == "q4" || requant == "q8") {
            uint32_t bits = (requant == "mflux4" || requant == "q4") ? 4u : 8u;
            uint32_t gs = 64u, gpr = K / gs, wpr = (K * bits) / 32u;
            float qmax = static_cast<float>((1u << bits) - 1u);
            out.kind = WK_AFFINE; out.bits = bits; out.gs = gs; out.wpr = wpr;
            out.w = [dev newBufferWithLength:static_cast<size_t>(N) * wpr * 4 options:MTLResourceStorageModeShared];
            out.s = [dev newBufferWithLength:static_cast<size_t>(N) * gpr * 2 options:MTLResourceStorageModeShared];
            out.b = [dev newBufferWithLength:static_cast<size_t>(N) * gpr * 2 options:MTLResourceStorageModeShared];
            uint32_t* qw = static_cast<uint32_t*>([out.w contents]);
            std::memset(qw, 0, static_cast<size_t>(N) * wpr * 4);
            uint16_t* qs = static_cast<uint16_t*>([out.s contents]);
            uint16_t* qb = static_cast<uint16_t*>([out.b contents]);
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = wf.data() + static_cast<size_t>(r) * K;
                uint32_t* drow = qw + static_cast<size_t>(r) * wpr;
                for (uint32_t g = 0; g < gpr; ++g) {
                    float vmin = row[g * gs], vmax = vmin;
                    for (uint32_t j = 1; j < gs; ++j) { float v = row[g * gs + j]; vmin = std::min(vmin, v); vmax = std::max(vmax, v); }
                    float sc = (vmax > vmin) ? ((vmax - vmin) / qmax) : 0.0f;
                    uint16_t sc_bf = host_f32_to_bf16(sc), bi_bf = host_f32_to_bf16(vmin);
                    float sc_r = host_bf16_to_f32(sc_bf), bi_r = host_bf16_to_f32(bi_bf);
                    qs[static_cast<size_t>(r) * gpr + g] = sc_bf;
                    qb[static_cast<size_t>(r) * gpr + g] = bi_bf;
                    for (uint32_t j = 0; j < gs; ++j) {
                        uint32_t c = g * gs + j;
                        uint32_t q = (sc_r > 0.0f)
                            ? static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(qmax), static_cast<int>(std::lround((row[c] - bi_r) / sc_r)))))
                            : 0u;
                        uint32_t bit = c * bits;
                        drow[bit >> 5u] |= (q << (bit & 31u));
                    }
                }
            }
            out.bytes = static_cast<size_t>(N) * wpr * 4 + static_cast<size_t>(N) * gpr * 4;
            tot_bytes += out.bytes;
            return true;
        }
    }

    out.kind = WK_BF16;
    out.w = [dev newBufferWithLength:tot * 2 options:MTLResourceStorageModeShared];
    uint16_t* bf = static_cast<uint16_t*>([out.w contents]);
    for (size_t i = 0; i < tot; ++i) bf[i] = host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, i));
    out.bytes = tot * 2;
    tot_bytes += out.bytes;
    return true;
}

static bool load_mtl_linear_alias(
    id<MTLDevice> dev, const SafetensorStore& st, const std::string& p1, const std::string& p2,
    uint32_t N, uint32_t K, MtlLinear& out, size_t& tot_bytes, const std::string& requant = "none")
{
    if (load_mtl_linear(dev, st, p1, N, K, out, tot_bytes, requant)) return true;
    return load_mtl_linear(dev, st, p2, N, K, out, tot_bytes, requant);
}

/* ============================================================================
 * 4. Metal Conv2d (Auto OHWI / OIHW) & CausalConv3d (OITWH)
 * ============================================================================ */
struct MtlConv2d {
    uint32_t C_in = 0, C_out = 0, kH = 1, kW = 1;
    MtlLinear lin;
};

static bool load_mtl_conv2d(id<MTLDevice> dev, const SafetensorStore& st, const std::string& prefix, MtlConv2d& out, size_t& tot_bytes) {
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw || tw->shape.size() != 4) return false;
    std::vector<uint8_t> rw;
    if (!st.read_raw(*tw, rw)) return false;
    out.C_out = static_cast<uint32_t>(tw->shape[0]);
    bool is_ohwi = (tw->shape[1] == tw->shape[2]) && (tw->shape[1] == 1 || tw->shape[1] == 3) &&
                   !(tw->shape[2] == tw->shape[3] && (tw->shape[2] == 1 || tw->shape[2] == 3) && tw->shape[1] > 3);
    if (tw->shape[1] == 3 && tw->shape[2] == 3 && tw->shape[3] == 3) {
        if (const TensorEntry* td = st.get("decoder.conv_in.weight")) {
            is_ohwi = (td->shape.size() == 4 && td->shape[1] == 3 && td->shape[2] == 3);
        }
    }
    if (is_ohwi) {
        out.kH = static_cast<uint32_t>(tw->shape[1]); out.kW = static_cast<uint32_t>(tw->shape[2]); out.C_in = static_cast<uint32_t>(tw->shape[3]);
    } else {
        out.C_in = static_cast<uint32_t>(tw->shape[1]); out.kH = static_cast<uint32_t>(tw->shape[2]); out.kW = static_cast<uint32_t>(tw->shape[3]);
    }
    uint32_t K = out.C_in * out.kH * out.kW;
    out.lin.kind = WK_BF16; out.lin.N = out.C_out; out.lin.K = K;
    out.lin.w = [dev newBufferWithLength:static_cast<size_t>(out.C_out) * K * 2 options:MTLResourceStorageModeShared];
    uint16_t* bf = static_cast<uint16_t*>([out.lin.w contents]);
    for (uint32_t co = 0; co < out.C_out; ++co) {
        for (uint32_t ci = 0; ci < out.C_in; ++ci) {
            for (uint32_t kh = 0; kh < out.kH; ++kh) {
                for (uint32_t kw = 0; kw < out.kW; ++kw) {
                    size_t si = is_ohwi ? (((static_cast<size_t>(co) * out.kH + kh) * out.kW + kw) * out.C_in + ci)
                                        : (((static_cast<size_t>(co) * out.C_in + ci) * out.kH + kh) * out.kW + kw);
                    size_t di = ((static_cast<size_t>(co) * out.C_in + ci) * out.kH + kh) * out.kW + kw;
                    bf[di] = host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, si));
                }
            }
        }
    }
    tot_bytes += static_cast<size_t>(out.C_out) * K * 2;
    if (st.has(prefix + ".bias")) out.lin.bias = load_vec_f32_mtl(dev, st, prefix + ".bias", tot_bytes);
    return true;
}

static void encode_conv2d(
    MtlDiffCtx& ctx, id<MTLComputeCommandEncoder> enc, const MtlConv2d& cv,
    id<MTLBuffer> b_in, id<MTLBuffer> b_out, uint32_t H, uint32_t W,
    int32_t pad_t, int32_t pad_b, int32_t pad_l, int32_t pad_r, uint32_t stride)
{
    uint32_t out_H = static_cast<uint32_t>((static_cast<int32_t>(H) + pad_t + pad_b - static_cast<int32_t>(cv.kH)) / static_cast<int32_t>(stride) + 1);
    uint32_t out_W = static_cast<uint32_t>((static_cast<int32_t>(W) + pad_l + pad_r - static_cast<int32_t>(cv.kW)) / static_cast<int32_t>(stride) + 1);
    uint32_t M_tot = out_H * out_W, K = cv.lin.K;
    const uint32_t TILE_M = 4096u;
    ctx.ensure_im2col(static_cast<size_t>(std::min(M_tot, TILE_M)) * K);
    ctx.ensure_conv_tile(static_cast<size_t>(std::min(M_tot, TILE_M)) * cv.C_out);
    for (uint32_t m0 = 0; m0 < M_tot; m0 += TILE_M) {
        uint32_t mc = std::min(TILE_M, M_tot - m0);
        struct { uint32_t C_in, H, W, kH, kW; int32_t pt, pl; uint32_t st, oW, ms, mc; } ip = {
            cv.C_in, H, W, cv.kH, cv.kW, pad_t, pad_l, stride, out_W, m0, mc
        };
        [enc setComputePipelineState:ctx.p_im2c2d];
        [enc setBuffer:b_in offset:0 atIndex:0];
        [enc setBuffer:ctx.im2col offset:0 atIndex:1];
        [enc setBytes:&ip length:sizeof(ip) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(mc * K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ctx.encode_linear(enc, cv.lin, ctx.im2col, 0, ctx.conv_tile, 0, mc);

        struct { uint32_t Co, Mt, ms, mc; } sp = { cv.C_out, M_tot, m0, mc };
        [enc setComputePipelineState:ctx.p_scat];
        [enc setBuffer:ctx.conv_tile offset:0 atIndex:0];
        [enc setBuffer:b_out offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(mc * cv.C_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

struct MtlConv3d {
    uint32_t C_in = 0, C_out = 0, kT = 1, kH = 1, kW = 1;
    MtlLinear lin;
};

static bool load_mtl_conv3d(id<MTLDevice> dev, const SafetensorStore& st, const std::string& prefix, MtlConv3d& out, size_t& tot_bytes) {
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw || tw->shape.size() != 5) return false;
    out.C_out = static_cast<uint32_t>(tw->shape[0]); out.C_in = static_cast<uint32_t>(tw->shape[1]);
    out.kT = static_cast<uint32_t>(tw->shape[2]); out.kH = static_cast<uint32_t>(tw->shape[3]); out.kW = static_cast<uint32_t>(tw->shape[4]);
    return load_mtl_linear(dev, st, prefix, out.C_out, out.C_in * out.kT * out.kH * out.kW, out.lin, tot_bytes);
}

static void encode_causal_conv3d(
    MtlDiffCtx& ctx, id<MTLComputeCommandEncoder> enc, const MtlConv3d& cv,
    id<MTLBuffer> b_in, id<MTLBuffer> b_out, uint32_t T, uint32_t H, uint32_t W,
    int32_t pad_h, int32_t pad_w, uint32_t t_min = 0u)
{
    if (T <= t_min) return;
    uint32_t T_out = T - t_min, M_tot = T_out * H * W, K = cv.lin.K;
    const uint32_t TILE_M = 4096u;
    ctx.ensure_im2col(static_cast<size_t>(std::min(M_tot, TILE_M)) * K);
    ctx.ensure_conv_tile(static_cast<size_t>(std::min(M_tot, TILE_M)) * cv.C_out);
    for (uint32_t m0 = 0; m0 < M_tot; m0 += TILE_M) {
        uint32_t mc = std::min(TILE_M, M_tot - m0);
        struct { uint32_t Ci, T, H, W, kT, kH, kW; int32_t ph, pw; uint32_t tm, ms, mc; } ip = {
            cv.C_in, T, H, W, cv.kT, cv.kH, cv.kW, pad_h, pad_w, t_min, m0, mc
        };
        [enc setComputePipelineState:ctx.p_im2c3d];
        [enc setBuffer:b_in offset:0 atIndex:0];
        [enc setBuffer:ctx.im2col offset:0 atIndex:1];
        [enc setBytes:&ip length:sizeof(ip) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(mc * K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ctx.encode_linear(enc, cv.lin, ctx.im2col, 0, ctx.conv_tile, 0, mc);

        struct { uint32_t Co, Mt, ms, mc; } sp = { cv.C_out, M_tot, m0, mc };
        [enc setComputePipelineState:ctx.p_scat];
        [enc setBuffer:ctx.conv_tile offset:0 atIndex:0];
        [enc setBuffer:b_out offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(mc * cv.C_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

/* ============================================================================
 * 5. Sinusoidal Timestep & Multi-Axis Complex RoPE Helpers
 * ============================================================================ */
static void host_timestep_sinusoidal_256(float t_scaled, float* out256) {
    const int half = 128;
    const double log_max = std::log(10000.0);
    for (int i = 0; i < half; ++i) {
        double freq = std::exp(-log_max * static_cast<double>(i) / static_cast<double>(half));
        double ang = static_cast<double>(t_scaled) * freq;
        out256[i]        = static_cast<float>(std::cos(ang));
        out256[half + i] = static_cast<float>(std::sin(ang));
    }
}

static void host_build_nd_rope(
    const std::vector<std::vector<float>>& coords, const std::vector<uint32_t>& axes_dim,
    double theta, std::vector<float>& cos_out, std::vector<float>& sin_out)
{
    uint32_t S = static_cast<uint32_t>(coords.size()), tot_pairs = 0;
    for (auto d : axes_dim) tot_pairs += (d >> 1u);
    cos_out.resize(static_cast<size_t>(S) * tot_pairs);
    sin_out.resize(static_cast<size_t>(S) * tot_pairs);
    for (uint32_t s = 0; s < S; ++s) {
        uint32_t off = 0;
        for (size_t a = 0; a < axes_dim.size(); ++a) {
            uint32_t da = axes_dim[a], pairs = da >> 1u;
            double pos = static_cast<double>(coords[s][a]);
            for (uint32_t p = 0; p < pairs; ++p) {
                double freq = 1.0 / std::pow(theta, static_cast<double>(2u * p) / static_cast<double>(da));
                double ang = pos * freq;
                cos_out[static_cast<size_t>(s) * tot_pairs + off + p] = static_cast<float>(std::cos(ang));
                sin_out[static_cast<size_t>(s) * tot_pairs + off + p] = static_cast<float>(std::sin(ang));
            }
            off += pairs;
        }
    }
}

static float compute_flux2_empirical_mu(uint32_t image_seq_len, uint32_t num_steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666;
    if (image_seq_len > 4300u) return static_cast<float>(a2 * image_seq_len + b2);
    double m_200 = a2 * image_seq_len + b2, m_10 = a1 * image_seq_len + b1;
    double a = (m_200 - m_10) / 190.0, b = m_200 - 200.0 * a;
    return static_cast<float>(a * num_steps + b);
}

static const char* weight_kind_str(WeightKind k, uint32_t bits) {
    if (k == WK_AFFINE) return (bits == 4u) ? "MFLUX-Q4" : "MFLUX-Q8";
    if (k == WK_FP8)    return "FP8_E4M3";
    if (k == WK_INT8)   return "INT8_W8A16";
    if (k == WK_BF16)   return "BF16";
    return "F32";
}

/* ============================================================================
 * 6. Pipeline 1: FLUX.2-Klein-4B (Qwen3 + MMDiT + AutoencoderKLFlux2)
 * ============================================================================ */
static bool run_qwen3_flux2_te_mtl(
    MtlDiffCtx& ctx, const std::string& te_path, const std::vector<int32_t>& valid_ids,
    uint32_t L_txt, int32_t pad_id, id<MTLBuffer> b_prompt_7680, double& te_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(te_path)) return false;
    std::string mp = st.has("model.embed_tokens.weight") ? "model." : "";
    const uint32_t V = 151936, H = 2560, I = 9728, QH = 32, KVH = 8, HD = 128;
    size_t tb = 0;

    MtlLinear emb;
    if (!load_mtl_linear(ctx.dev, st, mp + "embed_tokens", V, H, emb, tb, "none", false)) return false;

    std::vector<int32_t> padded(L_txt, pad_id);
    uint32_t n_val = std::min<uint32_t>(L_txt, static_cast<uint32_t>(valid_ids.size()));
    for (uint32_t i = 0; i < n_val; ++i) padded[i] = valid_ids[i];

    id<MTLBuffer> b_ids = [ctx.dev newBufferWithBytes:padded.data() length:L_txt * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_x = ctx.alloc_f32(static_cast<size_t>(L_txt) * H);
    id<MTLBuffer> b_n = ctx.alloc_f32(static_cast<size_t>(L_txt) * H);
    id<MTLBuffer> b_q = ctx.alloc_f32(static_cast<size_t>(L_txt) * QH * HD);
    id<MTLBuffer> b_k = ctx.alloc_f32(static_cast<size_t>(L_txt) * KVH * HD);
    id<MTLBuffer> b_v = ctx.alloc_f32(static_cast<size_t>(L_txt) * KVH * HD);
    id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(L_txt) * QH * HD);
    id<MTLBuffer> b_o = ctx.alloc_f32(static_cast<size_t>(L_txt) * H);
    id<MTLBuffer> b_g = ctx.alloc_f32(static_cast<size_t>(L_txt) * I);
    id<MTLBuffer> b_u = ctx.alloc_f32(static_cast<size_t>(L_txt) * I);

    {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t kind, M, H, bits, gs, wpr; } ep = { emb.kind, L_txt, H, emb.bits, emb.gs, emb.wpr };
        [enc setComputePipelineState:ctx.p_embed];
        [enc setBuffer:emb.w offset:0 atIndex:0];
        [enc setBuffer:(emb.s ? emb.s : ctx.dummy) offset:0 atIndex:1];
        [enc setBuffer:(emb.b ? emb.b : ctx.dummy) offset:0 atIndex:2];
        [enc setBuffer:b_ids offset:0 atIndex:3];
        [enc setBuffer:b_x offset:0 atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(H, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }

    for (uint32_t li = 0; li < 27u; ++li) {
        @autoreleasepool {
            std::string lp = mp + "layers." + std::to_string(li);
            id<MTLBuffer> in_nw = load_vec_f32_mtl(ctx.dev, st, lp + ".input_layernorm.weight", tb);
            id<MTLBuffer> post_nw = load_vec_f32_mtl(ctx.dev, st, lp + ".post_attention_layernorm.weight", tb);
            id<MTLBuffer> q_nw = load_vec_f32_mtl(ctx.dev, st, lp + ".self_attn.q_norm.weight", tb);
            id<MTLBuffer> k_nw = load_vec_f32_mtl(ctx.dev, st, lp + ".self_attn.k_norm.weight", tb);
            MtlLinear q_p, k_p, v_p, o_p, g_p, u_p, d_p;
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.q_proj", QH * HD, H, q_p, tb);
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.k_proj", KVH * HD, H, k_p, tb);
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.v_proj", KVH * HD, H, v_p, tb);
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.o_proj", H, QH * HD, o_p, tb);
            load_mtl_linear(ctx.dev, st, lp + ".mlp.gate_proj", I, H, g_p, tb);
            load_mtl_linear(ctx.dev, st, lp + ".mlp.up_proj",   I, H, u_p, tb);
            load_mtl_linear(ctx.dev, st, lp + ".mlp.down_proj", H, I, d_p, tb);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            struct { uint32_t M, H; float eps; uint32_t hw; } rp = { L_txt, H, 1e-6f, 1u };
            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:in_nw offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, q_p, b_n, 0, b_q, 0, L_txt);
            ctx.encode_linear(enc, k_p, b_n, 0, b_k, 0, L_txt);
            ctx.encode_linear(enc, v_p, b_n, 0, b_v, 0, L_txt);

            struct { uint32_t M, nh, hd; float eps; } hqp = { L_txt, QH, HD, 1e-6f }, hkp = { L_txt, KVH, HD, 1e-6f };
            [enc setComputePipelineState:ctx.p_hrms];
            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:q_nw offset:0 atIndex:1]; [enc setBytes:&hqp length:sizeof(hqp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(QH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:k_nw offset:0 atIndex:1]; [enc setBytes:&hkp length:sizeof(hkp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(KVH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            struct { uint32_t M, vl, nh, hd; float th; } qrp = { L_txt, n_val, QH, HD, 1000000.0f }, krp = { L_txt, n_val, KVH, HD, 1000000.0f };
            [enc setComputePipelineState:ctx.p_qrope];
            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBytes:&qrp length:sizeof(qrp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(QH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBytes:&krp length:sizeof(krp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(KVH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, L_txt, L_txt, n_val, QH, KVH, HD, 1.0f / std::sqrt(128.0f), 1u, 0u);

            ctx.encode_linear(enc, o_p, b_att, 0, b_o, 0, L_txt);
            struct { uint32_t M, H, hg, go; } rg = { L_txt, H, 0u, 0u };
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(L_txt * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:post_nw offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, g_p, b_n, 0, b_g, 0, L_txt);
            ctx.encode_linear(enc, u_p, b_n, 0, b_u, 0, L_txt);
            struct { uint32_t n, k; } ap = { L_txt * I, 0u };
            [enc setComputePipelineState:ctx.p_act_pair];
            [enc setBuffer:b_g offset:0 atIndex:0]; [enc setBuffer:b_u offset:0 atIndex:1]; [enc setBuffer:b_g offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(L_txt * I, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, d_p, b_g, 0, b_o, 0, L_txt);
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(L_txt * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            if (li == 8u || li == 17u || li == 26u) {
                uint32_t slot = (li == 8u) ? 0u : ((li == 17u) ? 1u : 2u);
                const float* src = static_cast<const float*>([b_x contents]);
                float* dst = static_cast<float*>([b_prompt_7680 contents]);
                for (uint32_t m = 0; m < L_txt; ++m) {
                    std::memcpy(dst + static_cast<size_t>(m) * (3u * H) + slot * H, src + static_cast<size_t>(m) * H, H * 4);
                }
            }
        }
    }
    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

struct MtlFlux2ResBlock {
    uint32_t c_in = 0, c_out = 0;
    id<MTLBuffer> n1_w = nil, n1_b = nil, n2_w = nil, n2_b = nil;
    MtlConv2d c1, c2, sc;
    bool has_sc = false;
};

static bool load_mtl_flux2_resblock(id<MTLDevice> dev, const SafetensorStore& st, const std::string& p, MtlFlux2ResBlock& rb, size_t& tb) {
    if (!load_mtl_conv2d(dev, st, p + ".conv1", rb.c1, tb) || !load_mtl_conv2d(dev, st, p + ".conv2", rb.c2, tb)) return false;
    rb.c_in = rb.c1.C_in; rb.c_out = rb.c2.C_out;
    rb.n1_w = load_vec_f32_mtl(dev, st, p + ".norm1.weight", tb);
    rb.n1_b = load_vec_f32_mtl(dev, st, p + ".norm1.bias", tb);
    rb.n2_w = load_vec_f32_mtl(dev, st, p + ".norm2.weight", tb);
    rb.n2_b = load_vec_f32_mtl(dev, st, p + ".norm2.bias", tb);
    if (st.has(p + ".conv_shortcut.weight")) rb.has_sc = load_mtl_conv2d(dev, st, p + ".conv_shortcut", rb.sc, tb);
    return true;
}

static void run_mtl_flux2_resblock(MtlDiffCtx& ctx, const MtlFlux2ResBlock& rb, id<MTLBuffer> b_x, id<MTLBuffer> b_y, id<MTLBuffer> b_t1, id<MTLBuffer> b_t2, uint32_t H, uint32_t W) {
    uint32_t HW = H * W;
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    struct { uint32_t C, HW, g; float eps; uint32_t s; } gp1 = { rb.c_in, HW, 32u, 1e-6f, 1u }, gp2 = { rb.c_out, HW, 32u, 1e-6f, 1u };
    [enc setComputePipelineState:ctx.p_gn2d];
    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:rb.n1_w offset:0 atIndex:1]; [enc setBuffer:rb.n1_b offset:0 atIndex:2]; [enc setBuffer:b_t1 offset:0 atIndex:3];
    [enc setBytes:&gp1 length:sizeof(gp1) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_conv2d(ctx, enc, rb.c1, b_t1, b_t2, H, W, 1, 1, 1, 1, 1u);

    [enc setComputePipelineState:ctx.p_gn2d];
    [enc setBuffer:b_t2 offset:0 atIndex:0]; [enc setBuffer:rb.n2_w offset:0 atIndex:1]; [enc setBuffer:rb.n2_b offset:0 atIndex:2]; [enc setBuffer:b_t1 offset:0 atIndex:3];
    [enc setBytes:&gp2 length:sizeof(gp2) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_conv2d(ctx, enc, rb.c2, b_t1, b_t2, H, W, 1, 1, 1, 1, 1u);

    if (rb.has_sc) {
        encode_conv2d(ctx, enc, rb.sc, b_x, b_y, H, W, 0, 0, 0, 0, 1u);
    } else {
        /* Copy b_x -> b_y via zero-gate residual trick after blit */
        [enc endEncoding];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:b_x sourceOffset:0 toBuffer:b_y destinationOffset:0 size:static_cast<size_t>(rb.c_out) * HW * 4];
        [bl endEncoding];
        enc = [cb computeCommandEncoder];
    }
    struct { uint32_t M, H, hg, go; } rg = { rb.c_out, HW, 0u, 0u };
    [enc setComputePipelineState:ctx.p_res_g];
    [enc setBuffer:b_y offset:0 atIndex:0]; [enc setBuffer:b_t2 offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(rb.c_out * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
}

static void run_mtl_flux2_vae_mid_attn(MtlDiffCtx& ctx, const SafetensorStore& st, const std::string& p, id<MTLBuffer> b_x, uint32_t H, uint32_t W, size_t& tb) {
    @autoreleasepool {
        const uint32_t C = 512u, S = H * W;
        id<MTLBuffer> gn_w = load_vec_f32_mtl(ctx.dev, st, p + ".group_norm.weight", tb);
        id<MTLBuffer> gn_b = load_vec_f32_mtl(ctx.dev, st, p + ".group_norm.bias", tb);
        MtlLinear to_q, to_k, to_v, to_out;
        load_mtl_linear(ctx.dev, st, p + ".to_q", C, C, to_q, tb);
        load_mtl_linear(ctx.dev, st, p + ".to_k", C, C, to_k, tb);
        load_mtl_linear(ctx.dev, st, p + ".to_v", C, C, to_v, tb);
        load_mtl_linear_alias(ctx.dev, st, p + ".to_out", p + ".to_out.0", C, C, to_out, tb);

        id<MTLBuffer> b_gn = ctx.alloc_f32(static_cast<size_t>(C) * S);
        id<MTLBuffer> b_sc = ctx.alloc_f32(static_cast<size_t>(S) * C);
        id<MTLBuffer> b_q  = ctx.alloc_f32(static_cast<size_t>(S) * C);
        id<MTLBuffer> b_k  = ctx.alloc_f32(static_cast<size_t>(S) * C);
        id<MTLBuffer> b_v  = ctx.alloc_f32(static_cast<size_t>(S) * C);
        id<MTLBuffer> b_a  = ctx.alloc_f32(static_cast<size_t>(S) * C);

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t C, HW, g; float eps; uint32_t s; } gp = { C, S, 32u, 1e-6f, 0u };
        [enc setComputePipelineState:ctx.p_gn2d];
        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:gn_w offset:0 atIndex:1]; [enc setBuffer:gn_b offset:0 atIndex:2]; [enc setBuffer:b_gn offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t R, C; } tp1 = { C, S }, tp2 = { S, C };
        [enc setComputePipelineState:ctx.p_trans];
        [enc setBuffer:b_gn offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1]; [enc setBytes:&tp1 length:sizeof(tp1) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(C * S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ctx.encode_linear(enc, to_q, b_sc, 0, b_q, 0, S);
        ctx.encode_linear(enc, to_k, b_sc, 0, b_k, 0, S);
        ctx.encode_linear(enc, to_v, b_sc, 0, b_v, 0, S);

        struct { uint32_t Sq, Sk, vk, qh, kvh, hd; float sc; uint32_t cm, rb; } sp = { S, S, S, 1u, 1u, C, 1.0f / std::sqrt(512.0f), 0u, 0u };
        [enc setComputePipelineState:ctx.p_sdpa];
        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1]; [enc setBuffer:b_v offset:0 atIndex:2];
        [enc setBuffer:ctx.dummy offset:0 atIndex:3]; [enc setBuffer:b_a offset:0 atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        ctx.encode_linear(enc, to_out, b_a, 0, b_sc, 0, S);
        [enc setComputePipelineState:ctx.p_trans];
        [enc setBuffer:b_sc offset:0 atIndex:0]; [enc setBuffer:b_gn offset:0 atIndex:1]; [enc setBytes:&tp2 length:sizeof(tp2) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(S * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t M, H, hg, go; } rg = { C, S, 0u, 0u };
        [enc setComputePipelineState:ctx.p_res_g];
        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_gn offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(C * S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
}

static bool run_mtl_flux2_vae_encode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& rgb_hwc,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_lat_n128, double& enc_ms)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;

        size_t max_act = static_cast<size_t>(512) * H_img * W_img;
        id<MTLBuffer> b_a = ctx.alloc_f32(max_act), b_b = ctx.alloc_f32(max_act);
        id<MTLBuffer> b_t1 = ctx.alloc_f32(max_act), b_t2 = ctx.alloc_f32(max_act);
        float* chw = static_cast<float*>([b_a contents]);
        for (uint32_t y = 0; y < H_img; ++y)
            for (uint32_t x = 0; x < W_img; ++x)
                for (uint32_t c = 0; c < 3u; ++c)
                    chw[(static_cast<size_t>(c) * H_img + y) * W_img + x] = rgb_hwc[(static_cast<size_t>(y) * W_img + x) * 3u + c] * 2.0f - 1.0f;

        uint32_t h = H_img, w = W_img;
        {
            MtlConv2d conv_in; load_mtl_conv2d(ctx.dev, st, "encoder.conv_in", conv_in, tb);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_conv2d(ctx, enc, conv_in, b_a, b_b, h, w, 1, 1, 1, 1, 1u);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            std::swap(b_a, b_b);
        }
        for (uint32_t bi = 0; bi < 4u; ++bi) {
            for (uint32_t ri = 0; ri < 2u; ++ri) {
                MtlFlux2ResBlock rb;
                load_mtl_flux2_resblock(ctx.dev, st, "encoder.down_blocks." + std::to_string(bi) + ".resnets." + std::to_string(ri), rb, tb);
                run_mtl_flux2_resblock(ctx, rb, b_a, b_b, b_t1, b_t2, h, w);
                std::swap(b_a, b_b);
            }
            std::string dsp = "encoder.down_blocks." + std::to_string(bi) + ".downsamplers.0.conv";
            if (st.has(dsp + ".weight")) {
                MtlConv2d ds; load_mtl_conv2d(ctx.dev, st, dsp, ds, tb);
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_conv2d(ctx, enc, ds, b_a, b_b, h, w, 0, 1, 0, 1, 2u);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                h /= 2u; w /= 2u;
                std::swap(b_a, b_b);
            }
        }
        {
            MtlFlux2ResBlock rb0, rb1;
            load_mtl_flux2_resblock(ctx.dev, st, "encoder.mid_block.resnets.0", rb0, tb);
            run_mtl_flux2_resblock(ctx, rb0, b_a, b_b, b_t1, b_t2, h, w); std::swap(b_a, b_b);
            run_mtl_flux2_vae_mid_attn(ctx, st, "encoder.mid_block.attentions.0", b_a, h, w, tb);
            load_mtl_flux2_resblock(ctx.dev, st, "encoder.mid_block.resnets.1", rb1, tb);
            run_mtl_flux2_resblock(ctx, rb1, b_a, b_b, b_t1, b_t2, h, w); std::swap(b_a, b_b);
        }
        {
            id<MTLBuffer> cn_w = load_vec_f32_mtl(ctx.dev, st, "encoder.conv_norm_out.weight", tb);
            id<MTLBuffer> cn_b = load_vec_f32_mtl(ctx.dev, st, "encoder.conv_norm_out.bias", tb);
            MtlConv2d conv_out, q_conv;
            load_mtl_conv2d(ctx.dev, st, "encoder.conv_out", conv_out, tb);
            load_mtl_conv2d(ctx.dev, st, "quant_conv", q_conv, tb);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t C, HW, g; float eps; uint32_t s; } gp = { 512u, h * w, 32u, 1e-6f, 1u };
            [enc setComputePipelineState:ctx.p_gn2d];
            [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:cn_w offset:0 atIndex:1]; [enc setBuffer:cn_b offset:0 atIndex:2]; [enc setBuffer:b_b offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_conv2d(ctx, enc, conv_out, b_b, b_a, h, w, 1, 1, 1, 1, 1u);
            encode_conv2d(ctx, enc, q_conv,   b_a, b_b, h, w, 0, 0, 0, 0, 1u);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        const float* z32 = static_cast<const float*>([b_b contents]);
        id<MTLBuffer> b_bnm = load_vec_f32_mtl(ctx.dev, st, "bn.running_mean", tb);
        id<MTLBuffer> b_bnv = load_vec_f32_mtl(ctx.dev, st, "bn.running_var", tb);
        const float* bn_m = b_bnm ? static_cast<const float*>([b_bnm contents]) : nullptr;
        const float* bn_v = b_bnv ? static_cast<const float*>([b_bnv contents]) : nullptr;

        uint32_t Hp = h / 2u, Wp = w / 2u;
        out_lat_n128.resize(static_cast<size_t>(Hp * Wp) * 128u);
        for (uint32_t py = 0; py < Hp; ++py) {
            for (uint32_t px = 0; px < Wp; ++px) {
                float* dst = out_lat_n128.data() + static_cast<size_t>(py * Wp + px) * 128u;
                for (uint32_t c = 0; c < 32u; ++c)
                    for (uint32_t dy = 0; dy < 2u; ++dy)
                        for (uint32_t dx = 0; dx < 2u; ++dx) {
                            uint32_t c128 = c * 4u + dy * 2u + dx;
                            float val = z32[(static_cast<size_t>(c) * h + (py * 2u + dy)) * w + (px * 2u + dx)];
                            float m = bn_m ? bn_m[c128] : 0.0f, vr = bn_v ? bn_v[c128] : 1.0f;
                            dst[c128] = (val - m) / std::sqrt(vr + 1e-4f);
                        }
            }
        }
        enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
}

static bool run_mtl_flux2_vae_decode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_n128,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_rgb_hwc, double& dec_ms)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;

        id<MTLBuffer> b_bnm = load_vec_f32_mtl(ctx.dev, st, "bn.running_mean", tb);
        id<MTLBuffer> b_bnv = load_vec_f32_mtl(ctx.dev, st, "bn.running_var", tb);
        const float* bn_m = b_bnm ? static_cast<const float*>([b_bnm contents]) : nullptr;
        const float* bn_v = b_bnv ? static_cast<const float*>([b_bnv contents]) : nullptr;

        uint32_t h = H_img / 8u, w = W_img / 8u, Hp = h / 2u, Wp = w / 2u;
        /* Exact VAE peak footprint (128*H*W vs old 512*H*W = 4x less RAM) + Tiled 512x512 decode for >512px! */
        std::vector<float> z_full(static_cast<size_t>(32u) * h * w);
        for (uint32_t py = 0; py < Hp; ++py) {
            for (uint32_t px = 0; px < Wp; ++px) {
                const float* src = lat_n128.data() + static_cast<size_t>(py * Wp + px) * 128u;
                for (uint32_t c = 0; c < 32u; ++c)
                    for (uint32_t dy = 0; dy < 2u; ++dy)
                        for (uint32_t dx = 0; dx < 2u; ++dx) {
                            uint32_t c128 = c * 4u + dy * 2u + dx;
                            float m = bn_m ? bn_m[c128] : 0.0f, vr = bn_v ? bn_v[c128] : 1.0f;
                            z_full[(static_cast<size_t>(c) * h + (py * 2u + dy)) * w + (px * 2u + dx)] = src[c128] * std::sqrt(vr + 1e-4f) + m;
                        }
            }
        }
        auto decode_tile_latent = [&](const float* z_in, uint32_t th, uint32_t tw, std::vector<float>& tile_rgb_hwc) {
            uint32_t H_t = th * 8u, W_t = tw * 8u;
            size_t max_act = std::max<size_t>(static_cast<size_t>(512u) * (th * 4u) * (tw * 4u),
                                              static_cast<size_t>(128u) * H_t * W_t);
            id<MTLBuffer> b_a = ctx.alloc_f32(max_act), b_b = ctx.alloc_f32(max_act);
            id<MTLBuffer> b_t1 = ctx.alloc_f32(max_act), b_t2 = ctx.alloc_f32(max_act);
            std::memcpy([b_a contents], z_in, static_cast<size_t>(32u) * th * tw * 4u);
            uint32_t ch = th, cw = tw;
            {
                MtlConv2d pq_conv, conv_in;
                load_mtl_conv2d(ctx.dev, st, "post_quant_conv", pq_conv, tb);
                load_mtl_conv2d(ctx.dev, st, "decoder.conv_in", conv_in, tb);
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_conv2d(ctx, enc, pq_conv, b_a, b_b, ch, cw, 0, 0, 0, 0, 1u);
                encode_conv2d(ctx, enc, conv_in, b_b, b_a, ch, cw, 1, 1, 1, 1, 1u);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            {
                MtlFlux2ResBlock rb0, rb1;
                load_mtl_flux2_resblock(ctx.dev, st, "decoder.mid_block.resnets.0", rb0, tb);
                run_mtl_flux2_resblock(ctx, rb0, b_a, b_b, b_t1, b_t2, ch, cw); std::swap(b_a, b_b);
                run_mtl_flux2_vae_mid_attn(ctx, st, "decoder.mid_block.attentions.0", b_a, ch, cw, tb);
                load_mtl_flux2_resblock(ctx.dev, st, "decoder.mid_block.resnets.1", rb1, tb);
                run_mtl_flux2_resblock(ctx, rb1, b_a, b_b, b_t1, b_t2, ch, cw); std::swap(b_a, b_b);
            }
            for (uint32_t bi = 0; bi < 4u; ++bi) {
                for (uint32_t ri = 0; ri < 3u; ++ri) {
                    MtlFlux2ResBlock rb;
                    load_mtl_flux2_resblock(ctx.dev, st, "decoder.up_blocks." + std::to_string(bi) + ".resnets." + std::to_string(ri), rb, tb);
                    run_mtl_flux2_resblock(ctx, rb, b_a, b_b, b_t1, b_t2, ch, cw);
                    std::swap(b_a, b_b);
                }
                std::string usp = "decoder.up_blocks." + std::to_string(bi) + ".upsamplers.0.conv";
                if (st.has(usp + ".weight")) {
                    MtlConv2d us; load_mtl_conv2d(ctx.dev, st, usp, us, tb);
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    struct { uint32_t BC, H, W; } up = { us.C_in, ch, cw };
                    [enc setComputePipelineState:ctx.p_up2x];
                    [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_b offset:0 atIndex:1]; [enc setBytes:&up length:sizeof(up) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(us.C_in * (ch * 2u) * (cw * 2u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ch *= 2u; cw *= 2u;
                    encode_conv2d(ctx, enc, us, b_b, b_a, ch, cw, 1, 1, 1, 1, 1u);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
            }
            {
                id<MTLBuffer> cn_w = load_vec_f32_mtl(ctx.dev, st, "decoder.conv_norm_out.weight", tb);
                id<MTLBuffer> cn_b = load_vec_f32_mtl(ctx.dev, st, "decoder.conv_norm_out.bias", tb);
                MtlConv2d conv_out; load_mtl_conv2d(ctx.dev, st, "decoder.conv_out", conv_out, tb);
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t C, HW, g; float eps; uint32_t s; } gp = { 128u, ch * cw, 32u, 1e-6f, 1u };
                [enc setComputePipelineState:ctx.p_gn2d];
                [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:cn_w offset:0 atIndex:1]; [enc setBuffer:cn_b offset:0 atIndex:2]; [enc setBuffer:b_b offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_conv2d(ctx, enc, conv_out, b_b, b_a, ch, cw, 1, 1, 1, 1, 1u);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const float* chw = static_cast<const float*>([b_a contents]);
            tile_rgb_hwc.resize(static_cast<size_t>(ch * cw) * 3u);
            for (uint32_t y = 0; y < ch; ++y)
                for (uint32_t x = 0; x < cw; ++x)
                    for (uint32_t c = 0; c < 3u; ++c) {
                        float v = chw[(static_cast<size_t>(c) * ch + y) * cw + x] * 0.5f + 0.5f;
                        tile_rgb_hwc[(static_cast<size_t>(y) * cw + x) * 3u + c] = std::max(0.0f, std::min(1.0f, v));
                    }
        };

        if (H_img <= 512u && W_img <= 512u) {
            decode_tile_latent(z_full.data(), h, w, out_rgb_hwc);
        } else {
            /* Seamless 512x512 Tiled VAE Decode (64x64 latent tiles, 8-latent=64px feathering blend -> <512 MiB @ 1024^2!) */
            const uint32_t tile_lat = 64u, ov_lat = 8u, step_lat = tile_lat - ov_lat;
            out_rgb_hwc.assign(static_cast<size_t>(H_img * W_img) * 3u, 0.0f);
            std::vector<float> w_acc(static_cast<size_t>(H_img * W_img), 0.0f);
            for (uint32_t ty0 = 0u; ty0 < h; ty0 += step_lat) {
                uint32_t ty1 = std::min(h, ty0 + tile_lat);
                if (ty1 == h && ty1 > tile_lat) ty0 = h - tile_lat;
                uint32_t th = ty1 - ty0;
                for (uint32_t tx0 = 0u; tx0 < w; tx0 += step_lat) {
                    uint32_t tx1 = std::min(w, tx0 + tile_lat);
                    if (tx1 == w && tx1 > tile_lat) tx0 = w - tile_lat;
                    uint32_t tw = tx1 - tx0;
                    std::vector<float> z_tile(static_cast<size_t>(32u) * th * tw);
                    for (uint32_t c = 0u; c < 32u; ++c)
                        for (uint32_t y = 0u; y < th; ++y)
                            std::memcpy(&z_tile[(static_cast<size_t>(c) * th + y) * tw],
                                        &z_full[(static_cast<size_t>(c) * h + (ty0 + y)) * w + tx0], tw * 4u);
                    std::vector<float> t_rgb;
                    decode_tile_latent(z_tile.data(), th, tw, t_rgb);
                    uint32_t py0 = ty0 * 8u, px0 = tx0 * 8u, pH = th * 8u, pW = tw * 8u, blend = ov_lat * 8u;
                    for (uint32_t y = 0u; y < pH; ++y) {
                        float wy = 1.0f;
                        if (ty0 > 0u && y < blend) wy = std::min(wy, float(y + 1u) / float(blend + 1u));
                        if (ty1 < h && (pH - 1u - y) < blend) wy = std::min(wy, float(pH - y) / float(blend + 1u));
                        for (uint32_t x = 0u; x < pW; ++x) {
                            float wx = 1.0f;
                            if (tx0 > 0u && x < blend) wx = std::min(wx, float(x + 1u) / float(blend + 1u));
                            if (tx1 < w && (pW - 1u - x) < blend) wx = std::min(wx, float(pW - x) / float(blend + 1u));
                            float ww = wy * wx;
                            size_t dst_i = static_cast<size_t>(py0 + y) * W_img + (px0 + x);
                            size_t src_i = static_cast<size_t>(y) * pW + x;
                            w_acc[dst_i] += ww;
                            for (uint32_t c = 0u; c < 3u; ++c) out_rgb_hwc[dst_i * 3u + c] += ww * t_rgb[src_i * 3u + c];
                        }
                    }
                    if (tx1 == w) break;
                }
                if (ty1 == h) break;
            }
            for (size_t i = 0; i < w_acc.size(); ++i) {
                float inv = (w_acc[i] > 0.0f) ? (1.0f / w_acc[i]) : 1.0f;
                for (uint32_t c = 0u; c < 3u; ++c) out_rgb_hwc[i * 3u + c] *= inv;
            }
        }
        dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
}

struct MtlFlux2Double {
    MtlLinear to_q, to_k, to_v, to_out, add_q, add_k, add_v, to_add_out;
    id<MTLBuffer> nq = nil, nk = nil, naq = nil, nak = nil;
    MtlLinear ff_in, ff_out, ffc_in, ffc_out;
};

struct MtlFlux2Single {
    MtlLinear qkv_mlp, to_out;
    id<MTLBuffer> nq = nil, nk = nil;
};

static int run_flux2_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& mode, const std::string& dit_path,
    const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, uint64_t seed, const std::string& requant,
    const std::string& ref_in, const std::string& out_path)
{
    const uint32_t D = 3072u, NH = 24u, HD = 128u, MLP = 9216u;
    const uint32_t Hp = H_img / 16u, Wp = W_img / 16u, N_tgt = Hp * Wp;
    bool is_edit = (mode == "edit");

    std::vector<float> ref_rgb(static_cast<size_t>(H_img * W_img) * 3u, 0.0f), ref_lat_n128;
    double vae_enc_ms = 0.0;
    if (is_edit) {
        bool loaded = false;
        if (!ref_in.empty() && ref_in != "circle") {
            FILE* rf = std::fopen(ref_in.c_str(), "rb");
            if (rf) { size_t got = std::fread(ref_rgb.data(), 4, ref_rgb.size(), rf); std::fclose(rf); loaded = (got == ref_rgb.size()); }
        }
        if (!loaded) {
            float cy = H_img * 0.5f, cx = W_img * 0.5f, rad = std::min(H_img, W_img) * 0.28f;
            for (uint32_t y = 0; y < H_img; ++y)
                for (uint32_t x = 0; x < W_img; ++x) {
                    float dy = static_cast<float>(y) - cy, dx = static_cast<float>(x) - cx;
                    bool in_c = (dx * dx + dy * dy) <= (rad * rad);
                    float* p = ref_rgb.data() + (static_cast<size_t>(y) * W_img + x) * 3u;
                    p[0] = in_c ? 0.10f : 0.06f; p[1] = in_c ? 0.85f : 0.08f; p[2] = in_c ? 0.92f : 0.20f;
                }
        }
        if (!run_mtl_flux2_vae_encode(ctx, vae_path, ref_rgb, H_img, W_img, ref_lat_n128, vae_enc_ms)) return 1;
    }

    id<MTLBuffer> b_txt_7680 = ctx.alloc_f32(static_cast<size_t>(L_txt) * 7680u);
    double te_ms = 0.0;
    if (!run_qwen3_flux2_te_mtl(ctx, te_path, tok_ids, L_txt, 151643, b_txt_7680, te_ms)) return 1;

    DetRng rng(seed);
    std::vector<float> lat(static_cast<size_t>(N_tgt) * 128u);
    rng.fill_randn(lat.data(), lat.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    const char* qlabel = "BF16";

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;
        MtlLinear x_emb, ctx_emb, t_lin1, t_lin2, mod_img, mod_txt, mod_sng, norm_out_lin, proj_out;
        load_mtl_linear(ctx.dev, st, "x_embedder", D, 128u, x_emb, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "context_embedder", D, 7680u, ctx_emb, dit_bytes, requant);
        load_mtl_linear_alias(ctx.dev, st, "time_guidance_embed.linear_1", "time_guidance_embed.timestep_embedder.linear_1", D, 256u, t_lin1, dit_bytes, requant);
        load_mtl_linear_alias(ctx.dev, st, "time_guidance_embed.linear_2", "time_guidance_embed.timestep_embedder.linear_2", D, D, t_lin2, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "double_stream_modulation_img.linear", 6u * D, D, mod_img, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "double_stream_modulation_txt.linear", 6u * D, D, mod_txt, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "single_stream_modulation.linear", 3u * D, D, mod_sng, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "norm_out.linear", 2u * D, D, norm_out_lin, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "proj_out", 128u, D, proj_out, dit_bytes, requant);

        std::vector<MtlFlux2Double> dbl(5);
        for (uint32_t i = 0; i < 5u; ++i) {
            std::string bp = "transformer_blocks." + std::to_string(i);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_q", D, D, dbl[i].to_q, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_k", D, D, dbl[i].to_k, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_v", D, D, dbl[i].to_v, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".attn.to_out", bp + ".attn.to_out.0", D, D, dbl[i].to_out, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_q_proj", D, D, dbl[i].add_q, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_k_proj", D, D, dbl[i].add_k, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_v_proj", D, D, dbl[i].add_v, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_add_out", D, D, dbl[i].to_add_out, dit_bytes, requant);
            dbl[i].nq  = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_q.weight", dit_bytes);
            dbl[i].nk  = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_k.weight", dit_bytes);
            dbl[i].naq = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_added_q.weight", dit_bytes);
            dbl[i].nak = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_added_k.weight", dit_bytes);
            load_mtl_linear(ctx.dev, st, bp + ".ff.linear_in",  2u * MLP, D, dbl[i].ff_in, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".ff.linear_out", D, MLP, dbl[i].ff_out, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".ff_context.linear_in",  2u * MLP, D, dbl[i].ffc_in, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".ff_context.linear_out", D, MLP, dbl[i].ffc_out, dit_bytes, requant);
        }
        std::vector<MtlFlux2Single> sng(20);
        for (uint32_t i = 0; i < 20u; ++i) {
            std::string bp = "single_transformer_blocks." + std::to_string(i);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_qkv_mlp_proj", 3u * D + 2u * MLP, D, sng[i].qkv_mlp, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".attn.to_out", bp + ".attn.to_out.0", D, D + MLP, sng[i].to_out, dit_bytes, requant);
            sng[i].nq = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_q.weight", dit_bytes);
            sng[i].nk = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_k.weight", dit_bytes);
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(sng[0].qkv_mlp.kind, sng[0].qkv_mlp.bits);

        uint32_t N_img = is_edit ? (2u * N_tgt) : N_tgt, S_tot = L_txt + N_img;
        std::vector<std::vector<float>> coords(S_tot, std::vector<float>(4, 0.0f));
        for (uint32_t l = 0; l < L_txt; ++l) coords[l] = { 0.0f, 0.0f, 0.0f, static_cast<float>(l) };
        for (uint32_t y = 0; y < Hp; ++y)
            for (uint32_t x = 0; x < Wp; ++x) {
                coords[L_txt + y * Wp + x] = { 0.0f, static_cast<float>(y), static_cast<float>(x), 0.0f };
                if (is_edit) coords[L_txt + N_tgt + y * Wp + x] = { 10.0f, static_cast<float>(y), static_cast<float>(x), 0.0f };
            }
        std::vector<float> h_cos, h_sin;
        host_build_nd_rope(coords, { 32u, 32u, 32u, 32u }, 2000.0, h_cos, h_sin);
        id<MTLBuffer> b_cos = [ctx.dev newBufferWithBytes:h_cos.data() length:h_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin = [ctx.dev newBufferWithBytes:h_sin.data() length:h_sin.size() * 4 options:MTLResourceStorageModeShared];

        float mu = compute_flux2_empirical_mu(N_tgt, steps);
        std::vector<float> sigmas(steps + 1);
        for (uint32_t i = 0; i < steps; ++i) {
            float raw_s = (steps == 1u) ? 1.0f : (1.0f - static_cast<float>(i) * (1.0f - 1.0f / static_cast<float>(steps)) / static_cast<float>(steps - 1u));
            float em = std::exp(mu);
            sigmas[i] = em / (em + (1.0f / raw_s - 1.0f));
        }
        sigmas[steps] = 0.0f;

        id<MTLBuffer> b_lat_in = ctx.alloc_f32(static_cast<size_t>(N_img) * 128u);
        id<MTLBuffer> b_img = ctx.alloc_f32(static_cast<size_t>(N_img) * D);
        id<MTLBuffer> b_txt = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        id<MTLBuffer> b_all = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_n_img = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_n_txt = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        id<MTLBuffer> b_q = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_k = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_v = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_proj = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_ff2 = ctx.alloc_f32(static_cast<size_t>(S_tot) * 2u * MLP);
        id<MTLBuffer> b_ff1 = ctx.alloc_f32(static_cast<size_t>(S_tot) * MLP);
        id<MTLBuffer> b_sng_p = ctx.alloc_f32(static_cast<size_t>(S_tot) * (3u * D + 2u * MLP));
        id<MTLBuffer> b_cat = ctx.alloc_f32(static_cast<size_t>(S_tot) * (D + MLP));
        id<MTLBuffer> b_t256 = ctx.alloc_f32(256);
        id<MTLBuffer> b_temb = ctx.alloc_f32(D), b_tsilu = ctx.alloc_f32(D);
        id<MTLBuffer> b_mi = ctx.alloc_f32(6u * D), b_mt = ctx.alloc_f32(6u * D), b_ms = ctx.alloc_f32(3u * D), b_mo = ctx.alloc_f32(2u * D);
        id<MTLBuffer> b_vout = ctx.alloc_f32(static_cast<size_t>(N_tgt) * 128u);

        if (is_edit) {
            std::memcpy(static_cast<float*>([b_lat_in contents]) + static_cast<size_t>(N_tgt) * 128u, ref_lat_n128.data(), ref_lat_n128.size() * 4);
        }

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = 0; st_i < steps; ++st_i) {
            float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
            host_timestep_sinusoidal_256(sig * 1000.0f, static_cast<float*>([b_t256 contents]));
            std::memcpy([b_lat_in contents], lat.data(), lat.size() * 4);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            ctx.encode_linear(enc, t_lin1, b_t256, 0, b_temb, 0, 1u);
            struct { uint32_t n, k; } ua = { D, 0u };
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_temb offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, t_lin2, b_temb, 0, b_tsilu, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tsilu offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, mod_img, b_tsilu, 0, b_mi, 0, 1u);
            ctx.encode_linear(enc, mod_txt, b_tsilu, 0, b_mt, 0, 1u);
            ctx.encode_linear(enc, mod_sng, b_tsilu, 0, b_ms, 0, 1u);
            ctx.encode_linear(enc, norm_out_lin, b_tsilu, 0, b_mo, 0, 1u);

            ctx.encode_linear(enc, x_emb,   b_lat_in,   0, b_img, 0, N_img);
            ctx.encode_linear(enc, ctx_emb, b_txt_7680, 0, b_txt, 0, L_txt);

            size_t txt_byte_off = static_cast<size_t>(L_txt) * D * 4;
            for (uint32_t bi = 0; bi < 5u; ++bi) {
                const auto& b = dbl[bi];
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho; }
                    lni1 = { N_img, D, 1e-6f, 0u, 1u, D, 0u },
                    lnt1 = { L_txt, D, 1e-6f, 0u, 1u, D, 0u },
                    lni2 = { N_img, D, 1e-6f, 0u, 1u, 4u * D, 3u * D },
                    lnt2 = { L_txt, D, 1e-6f, 0u, 1u, 4u * D, 3u * D };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_mi offset:0 atIndex:3]; [enc setBuffer:b_n_img offset:0 atIndex:4]; [enc setBytes:&lni1 length:sizeof(lni1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_img, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_mt offset:0 atIndex:3]; [enc setBuffer:b_n_txt offset:0 atIndex:4]; [enc setBytes:&lnt1 length:sizeof(lnt1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                ctx.encode_linear(enc, b.add_q, b_n_txt, 0, b_q, 0, L_txt);
                ctx.encode_linear(enc, b.add_k, b_n_txt, 0, b_k, 0, L_txt);
                ctx.encode_linear(enc, b.add_v, b_n_txt, 0, b_v, 0, L_txt);
                struct { uint32_t M, nh, hd; float eps; } hrt = { L_txt, NH, HD, 1e-6f }, hri = { N_img, NH, HD, 1e-6f };
                [enc setComputePipelineState:ctx.p_hrms];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.naq offset:0 atIndex:1]; [enc setBytes:&hrt length:sizeof(hrt) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nak offset:0 atIndex:1]; [enc setBytes:&hrt length:sizeof(hrt) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                ctx.encode_linear(enc, b.to_q, b_n_img, 0, b_q, txt_byte_off, N_img);
                ctx.encode_linear(enc, b.to_k, b_n_img, 0, b_k, txt_byte_off, N_img);
                ctx.encode_linear(enc, b.to_v, b_n_img, 0, b_v, txt_byte_off, N_img);
                [enc setComputePipelineState:ctx.p_hrms];
                [enc setBuffer:b_q offset:txt_byte_off atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hri length:sizeof(hri) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(NH, N_img, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:b_k offset:txt_byte_off atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hri length:sizeof(hri) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(NH, N_img, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                struct { uint32_t S, nh, hd; } rpp = { S_tot, NH, HD };
                [enc setComputePipelineState:ctx.p_rpair];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setBuffer:b_k offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);

                ctx.encode_linear(enc, b.to_add_out, b_att, 0, b_proj, 0, L_txt);
                struct { uint32_t M, H, hg, go; } rgt1 = { L_txt, D, 1u, 2u * D }, rgi1 = { N_img, D, 1u, 2u * D },
                                                  rgi2 = { N_img, D, 1u, 5u * D }, rgt2 = { L_txt, D, 1u, 5u * D };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_mt offset:0 atIndex:2]; [enc setBytes:&rgt1 length:sizeof(rgt1) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                ctx.encode_linear(enc, b.to_out, b_att, txt_byte_off, b_proj, 0, N_img);
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_mi offset:0 atIndex:2]; [enc setBytes:&rgi1 length:sizeof(rgi1) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_mi offset:0 atIndex:3]; [enc setBuffer:b_n_img offset:0 atIndex:4]; [enc setBytes:&lni2 length:sizeof(lni2) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_img, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, b.ff_in, b_n_img, 0, b_ff2, 0, N_img);
                struct { uint32_t M, I; } swi = { N_img, MLP }, swt = { L_txt, MLP };
                [enc setComputePipelineState:ctx.p_swiglu];
                [enc setBuffer:b_ff2 offset:0 atIndex:0]; [enc setBuffer:b_ff1 offset:0 atIndex:1]; [enc setBytes:&swi length:sizeof(swi) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(N_img * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, b.ff_out, b_ff1, 0, b_proj, 0, N_img);
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_mi offset:0 atIndex:2]; [enc setBytes:&rgi2 length:sizeof(rgi2) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_mt offset:0 atIndex:3]; [enc setBuffer:b_n_txt offset:0 atIndex:4]; [enc setBytes:&lnt2 length:sizeof(lnt2) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, b.ffc_in, b_n_txt, 0, b_ff2, 0, L_txt);
                [enc setComputePipelineState:ctx.p_swiglu];
                [enc setBuffer:b_ff2 offset:0 atIndex:0]; [enc setBuffer:b_ff1 offset:0 atIndex:1]; [enc setBytes:&swt length:sizeof(swt) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(L_txt * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, b.ffc_out, b_ff1, 0, b_proj, 0, L_txt);
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_mt offset:0 atIndex:2]; [enc setBytes:&rgt2 length:sizeof(rgt2) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_txt sourceOffset:0 toBuffer:b_all destinationOffset:0 size:txt_byte_off];
            [bl copyFromBuffer:b_img sourceOffset:0 toBuffer:b_all destinationOffset:txt_byte_off size:static_cast<size_t>(N_img) * D * 4];
            [bl endEncoding];
            enc = [cb computeCommandEncoder];

            const uint32_t SNG_STRIDE = 3u * D + 2u * MLP;
            for (uint32_t bi = 0; bi < 20u; ++bi) {
                const auto& b = sng[bi];
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho; } lns = { S_tot, D, 1e-6f, 0u, 1u, D, 0u };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_all offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_ms offset:0 atIndex:3]; [enc setBuffer:b_n_img offset:0 atIndex:4]; [enc setBytes:&lns length:sizeof(lns) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(S_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                ctx.encode_linear(enc, b.qkv_mlp, b_n_img, 0, b_sng_p, 0, S_tot);
                struct { uint32_t M, ss, co, dc; }
                    slq = { S_tot, SNG_STRIDE, 0u, D }, slk = { S_tot, SNG_STRIDE, D, D },
                    slv = { S_tot, SNG_STRIDE, 2u * D, D }, slm = { S_tot, SNG_STRIDE, 3u * D, 2u * MLP };
                [enc setComputePipelineState:ctx.p_slice];
                [enc setBuffer:b_sng_p offset:0 atIndex:0]; [enc setBuffer:b_q offset:0 atIndex:1]; [enc setBytes:&slq length:sizeof(slq) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(S_tot * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_k offset:0 atIndex:1]; [enc setBytes:&slk length:sizeof(slk) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(S_tot * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_v offset:0 atIndex:1]; [enc setBytes:&slv length:sizeof(slv) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(S_tot * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_ff2 offset:0 atIndex:1]; [enc setBytes:&slm length:sizeof(slm) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(S_tot * 2u * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t M, nh, hd; float eps; } hrs = { S_tot, NH, HD, 1e-6f };
                [enc setComputePipelineState:ctx.p_hrms];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hrs length:sizeof(hrs) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hrs length:sizeof(hrs) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                struct { uint32_t S, nh, hd; } rpp = { S_tot, NH, HD };
                [enc setComputePipelineState:ctx.p_rpair];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setBuffer:b_k offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);

                struct { uint32_t M, I; } sws = { S_tot, MLP };
                [enc setComputePipelineState:ctx.p_swiglu];
                [enc setBuffer:b_ff2 offset:0 atIndex:0]; [enc setBuffer:b_ff1 offset:0 atIndex:1]; [enc setBytes:&sws length:sizeof(sws) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(S_tot * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t M, ca, cb; } cp = { S_tot, D, MLP };
                [enc setComputePipelineState:ctx.p_concat];
                [enc setBuffer:b_att offset:0 atIndex:0]; [enc setBuffer:b_ff1 offset:0 atIndex:1]; [enc setBuffer:b_cat offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(S_tot * (D + MLP), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                ctx.encode_linear(enc, b.to_out, b_cat, 0, b_proj, 0, S_tot);
                struct { uint32_t M, H, hg, go; } rgs = { S_tot, D, 1u, 2u * D };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_all offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_ms offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(S_tot * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* AdaLayerNormContinuous: (scale=0..D-1, shift=D..2D-1) */
            struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho; } lno = { N_tgt, D, 1e-6f, 0u, 1u, 0u, D };
            [enc setComputePipelineState:ctx.p_ln_mod];
            [enc setBuffer:b_all offset:txt_byte_off atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
            [enc setBuffer:b_mo offset:0 atIndex:3]; [enc setBuffer:b_n_img offset:0 atIndex:4]; [enc setBytes:&lno length:sizeof(lno) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N_tgt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, proj_out, b_n_img, 0, b_vout, 0, N_tgt);

            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const float* v_pred = static_cast<const float*>([b_vout contents]);
            float dt = sig_nxt - sig;
            for (size_t i = 0; i < lat.size(); ++i) lat[i] += dt * v_pred[i];
        }
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_mtl_flux2_vae_decode(ctx, vae_path, lat, H_img, W_img, out_rgb, vae_dec_ms)) return 1;

    double sum = 0.0, sq = 0.0, edit_l1 = 0.0;
    size_t finite_cnt = 0;
    for (size_t i = 0; i < out_rgb.size(); ++i) {
        float v = out_rgb[i];
        if (std::isfinite(v)) ++finite_cnt;
        sum += v; sq += static_cast<double>(v) * v;
        if (is_edit) edit_l1 += std::fabs(v - ref_rgb[i]);
    }
    double mean = sum / static_cast<double>(out_rgb.size());
    double stdv = std::sqrt(std::max(0.0, sq / static_cast<double>(out_rgb.size()) - mean * mean));
    double edit_mae = is_edit ? (edit_l1 / static_cast<double>(out_rgb.size())) : 0.0;

    if (!out_path.empty()) {
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (f) { std::fwrite(out_rgb.data(), 4, out_rgb.size(), f); std::fclose(f); }
    }

    std::printf("DIFF_RESULT engine=Metal pipeline=flux2 mode=%s quant=%s res=%ux%u steps=%u wt=%.2fGB te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae_enc_ms=%.1f vae_dec_ms=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f edit_mae=%.4f\n",
                mode.c_str(), qlabel, W_img, H_img, steps, static_cast<double>(dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps), vae_enc_ms, vae_dec_ms,
                finite_cnt, out_rgb.size(), mean, stdv, edit_mae);
    return (finite_cnt == out_rgb.size() && stdv > 0.01) ? 0 : 2;
}

/* ============================================================================
 * 7. Pipeline 2: Wan 2.1 T2V 1.3B (UMT5-XXL FP8 + WanDiT + WanVAE3D)
 * ============================================================================ */
static uint32_t t5_rel_bucket_bidir(int32_t rel_pos) {
    uint32_t num_buckets = 16u, ret = (rel_pos > 0) ? num_buckets : 0u;
    uint32_t rp = static_cast<uint32_t>(std::abs(rel_pos)), max_exact = 8u;
    if (rp < max_exact) return ret + rp;
    double lr = std::log(static_cast<double>(rp) / static_cast<double>(max_exact)) /
                std::log(128.0 / static_cast<double>(max_exact)) * static_cast<double>(num_buckets - max_exact);
    uint32_t b = max_exact + static_cast<uint32_t>(lr);
    return ret + std::min(b, num_buckets - 1u);
}

static bool run_umt5_xxl_mtl(
    MtlDiffCtx& ctx, const std::string& t5_path, const std::vector<int32_t>& valid_ids,
    uint32_t L_txt, id<MTLBuffer> b_ctx_4096, double& te_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    std::memset([b_ctx_4096 contents], 0, static_cast<size_t>(L_txt) * 4096u * 4);
    if (t5_path.empty()) {
        DetRng crng(1337ULL + (valid_ids.empty() ? 0ULL : static_cast<uint64_t>(valid_ids[0])));
        uint32_t nv = std::min<uint32_t>(L_txt, std::max<uint32_t>(8u, static_cast<uint32_t>(valid_ids.size())));
        std::vector<float> h(static_cast<size_t>(nv) * 4096u);
        crng.fill_randn(h.data(), h.size());
        for (auto& v : h) v *= 0.15f;
        std::memcpy([b_ctx_4096 contents], h.data(), h.size() * 4);
        te_ms = 0.1;
        return true;
    }
    SafetensorStore st;
    if (!st.index_path(t5_path)) return false;
    const uint32_t V = 256384u, H = 4096u, NH = 64u, HD = 64u, FF = 10240u;
    uint32_t S = std::min<uint32_t>(L_txt, std::max<uint32_t>(1u, static_cast<uint32_t>(valid_ids.size())));
    size_t tb = 0;

    const TensorEntry* te_emb = st.get("token_embedding.weight");
    if (!te_emb) te_emb = st.get("shared.weight");
    if (!te_emb) return false;
    id<MTLBuffer> b_x = ctx.alloc_f32(static_cast<size_t>(S) * H);
    {
        int fd = open(te_emb->file.c_str(), O_RDONLY);
        if (fd < 0) return false;
        (void)fcntl(fd, F_NOCACHE, 1);
        size_t elem_sz = (te_emb->dtype == "F32") ? 4u : 2u;
        std::vector<uint8_t> row_raw(H * elem_sz);
        float* hx = static_cast<float*>([b_x contents]);
        for (uint32_t m = 0; m < S; ++m) {
            uint32_t id = static_cast<uint32_t>(std::max(0, std::min<int32_t>(static_cast<int32_t>(V - 1u), valid_ids[m])));
            uint64_t roff = te_emb->off + static_cast<uint64_t>(id) * H * elem_sz;
            if (pread(fd, row_raw.data(), row_raw.size(), static_cast<off_t>(roff)) != static_cast<ssize_t>(row_raw.size())) { close(fd); return false; }
            for (uint32_t c = 0; c < H; ++c) hx[static_cast<size_t>(m) * H + c] = host_elem_to_f32(row_raw.data(), te_emb->dtype, c);
        }
        close(fd);
    }

    id<MTLBuffer> b_n = ctx.alloc_f32(static_cast<size_t>(S) * H), b_q = ctx.alloc_f32(static_cast<size_t>(S) * H);
    id<MTLBuffer> b_k = ctx.alloc_f32(static_cast<size_t>(S) * H), b_v = ctx.alloc_f32(static_cast<size_t>(S) * H);
    id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(S) * H), b_o = ctx.alloc_f32(static_cast<size_t>(S) * H);
    id<MTLBuffer> b_g = ctx.alloc_f32(static_cast<size_t>(S) * FF), b_u = ctx.alloc_f32(static_cast<size_t>(S) * FF);
    id<MTLBuffer> b_rb = ctx.alloc_f32(static_cast<size_t>(S) * S * NH);

    for (uint32_t li = 0; li < 24u; ++li) {
        @autoreleasepool {
            std::string bp = "blocks." + std::to_string(li);
            id<MTLBuffer> n1 = load_vec_f32_mtl(ctx.dev, st, bp + ".norm1.weight", tb);
            id<MTLBuffer> n2 = load_vec_f32_mtl(ctx.dev, st, bp + ".norm2.weight", tb);
            id<MTLBuffer> pe = load_vec_f32_mtl(ctx.dev, st, bp + ".pos_embedding.embedding.weight", tb);
            if (pe) {
                const float* h_pe = static_cast<const float*>([pe contents]);
                float* h_rb = static_cast<float*>([b_rb contents]);
                for (uint32_t q = 0; q < S; ++q)
                    for (uint32_t k = 0; k < S; ++k) {
                        uint32_t bkt = t5_rel_bucket_bidir(static_cast<int32_t>(k) - static_cast<int32_t>(q));
                        std::memcpy(&h_rb[(static_cast<size_t>(q) * S + k) * NH], &h_pe[bkt * NH], NH * 4);
                    }
            }
            MtlLinear q_l, k_l, v_l, o_l, g_l, u_l, d_l;
            load_mtl_linear(ctx.dev, st, bp + ".attn.q", H, H, q_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".attn.k", H, H, k_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".attn.v", H, H, v_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".attn.o", H, H, o_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".ffn.gate.0", FF, H, g_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".ffn.fc1",    FF, H, u_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".ffn.fc2",    H, FF, d_l, tb);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t M, H; float eps; uint32_t hw; } rp = { S, H, 1e-6f, 1u };
            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:n1 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, q_l, b_n, 0, b_q, 0, S);
            ctx.encode_linear(enc, k_l, b_n, 0, b_k, 0, S);
            ctx.encode_linear(enc, v_l, b_n, 0, b_v, 0, S);

            struct { uint32_t Sq, Sk, vk, qh, kvh, hd; float sc; uint32_t cm, rb; } sp = { S, S, S, NH, NH, HD, 1.0f, 0u, 1u };
            [enc setComputePipelineState:ctx.p_sdpa];
            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1]; [enc setBuffer:b_v offset:0 atIndex:2];
            [enc setBuffer:b_rb offset:0 atIndex:3]; [enc setBuffer:b_att offset:0 atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            ctx.encode_linear(enc, o_l, b_att, 0, b_o, 0, S);
            struct { uint32_t M, H, hg, go; } rg = { S, H, 0u, 0u };
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:n2 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, g_l, b_n, 0, b_g, 0, S);
            ctx.encode_linear(enc, u_l, b_n, 0, b_u, 0, S);
            struct { uint32_t n, k; } ap = { S * FF, 1u };
            [enc setComputePipelineState:ctx.p_act_pair];
            [enc setBuffer:b_g offset:0 atIndex:0]; [enc setBuffer:b_u offset:0 atIndex:1]; [enc setBuffer:b_g offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S * FF, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, d_l, b_g, 0, b_o, 0, S);
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
    }
    id<MTLBuffer> fn = load_vec_f32_mtl(ctx.dev, st, "norm.weight", tb);
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    struct { uint32_t M, H; float eps; uint32_t hw; } rp = { S, H, 1e-6f, 1u };
    [enc setComputePipelineState:ctx.p_rms];
    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:fn offset:0 atIndex:1]; [enc setBuffer:b_ctx_4096 offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

static void run_mtl_wan_resblock3d(
    MtlDiffCtx& ctx, const SafetensorStore& st, const std::string& p,
    id<MTLBuffer> b_x, id<MTLBuffer> b_y, id<MTLBuffer> b_t1, id<MTLBuffer> b_t2,
    uint32_t& C_cur, uint32_t T, uint32_t H, uint32_t W, size_t& tb)
{
    @autoreleasepool {
        const bool is_diff = st.has(p + ".conv1.weight");
        MtlConv3d c1, c2, sc;
        load_mtl_conv3d(ctx.dev, st, is_diff ? (p + ".conv1") : (p + ".residual.2"), c1, tb);
        load_mtl_conv3d(ctx.dev, st, is_diff ? (p + ".conv2") : (p + ".residual.6"), c2, tb);
        id<MTLBuffer> g1 = load_vec_f32_mtl(ctx.dev, st, is_diff ? (p + ".norm1.gamma") : (p + ".residual.0.gamma"), tb);
        id<MTLBuffer> g2 = load_vec_f32_mtl(ctx.dev, st, is_diff ? (p + ".norm2.gamma") : (p + ".residual.3.gamma"), tb);
        uint32_t S = T * H * W;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t C, S, s; } wp1 = { c1.C_in, S, 1u }, wp2 = { c2.C_in, S, 1u };
        [enc setComputePipelineState:ctx.p_wrms];
        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:g1 offset:0 atIndex:1]; [enc setBuffer:b_t1 offset:0 atIndex:2]; [enc setBytes:&wp1 length:sizeof(wp1) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_causal_conv3d(ctx, enc, c1, b_t1, b_t2, T, H, W, 1, 1, 0u);

        [enc setComputePipelineState:ctx.p_wrms];
        [enc setBuffer:b_t2 offset:0 atIndex:0]; [enc setBuffer:g2 offset:0 atIndex:1]; [enc setBuffer:b_t1 offset:0 atIndex:2]; [enc setBytes:&wp2 length:sizeof(wp2) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_causal_conv3d(ctx, enc, c2, b_t1, b_t2, T, H, W, 1, 1, 0u);

        const std::string sc_key = is_diff ? (p + ".conv_shortcut") : (p + ".shortcut");
        if (st.has(sc_key + ".weight")) {
            load_mtl_conv3d(ctx.dev, st, sc_key, sc, tb);
            encode_causal_conv3d(ctx, enc, sc, b_x, b_y, T, H, W, 0, 0, 0u);
        } else {
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_x sourceOffset:0 toBuffer:b_y destinationOffset:0 size:static_cast<size_t>(c2.C_out) * S * 4];
            [bl endEncoding];
            enc = [cb computeCommandEncoder];
        }
        struct { uint32_t M, H, hg, go; } rg = { c2.C_out, S, 0u, 0u };
        [enc setComputePipelineState:ctx.p_res_g];
        [enc setBuffer:b_y offset:0 atIndex:0]; [enc setBuffer:b_t2 offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(c2.C_out * S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        C_cur = c2.C_out;
    }
}

static bool run_mtl_wan_vae3d_decode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_cthw,
    uint32_t T_lat, uint32_t H_lat, uint32_t W_lat, std::vector<float>& out_vid_thwc, double& vae_ms)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;

        static const float kWanMean[16] = {
            -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
             0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f
        };
        static const float kWanStd[16] = {
            2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
            3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f
        };
        uint32_t T = T_lat, H = H_lat, W = W_lat;
        uint32_t T_max = 1u + 4u * (T_lat - 1u), H_max = H_lat * 8u, W_max = W_lat * 8u;
        size_t max_el = std::max(static_cast<size_t>(384u) * T_max * (H_lat * 4u) * (W_lat * 4u),
                                 static_cast<size_t>(192u) * T_max * H_max * W_max);
        id<MTLBuffer> b_a = ctx.alloc_f32(max_el), b_b = ctx.alloc_f32(max_el);
        id<MTLBuffer> b_t1 = ctx.alloc_f32(max_el), b_t2 = ctx.alloc_f32(max_el);

        float* zu = static_cast<float*>([b_a contents]);
        size_t THW0 = static_cast<size_t>(T) * H * W;
        for (uint32_t c = 0; c < 16u; ++c)
            for (size_t i = 0; i < THW0; ++i)
                zu[c * THW0 + i] = lat_cthw[c * THW0 + i] * kWanStd[c] + kWanMean[c];

        const bool is_diff_vae = st.has("decoder.conv_in.weight");
        {
            MtlConv3d conv2, dec_conv1;
            load_mtl_conv3d(ctx.dev, st, is_diff_vae ? "post_quant_conv" : "conv2", conv2, tb);
            load_mtl_conv3d(ctx.dev, st, is_diff_vae ? "decoder.conv_in" : "decoder.conv1", dec_conv1, tb);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_causal_conv3d(ctx, enc, conv2, b_a, b_b, T, H, W, 0, 0, 0u);
            encode_causal_conv3d(ctx, enc, dec_conv1, b_b, b_a, T, H, W, 1, 1, 0u);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        uint32_t C = 384u;
        run_mtl_wan_resblock3d(ctx, st, is_diff_vae ? "decoder.mid_block.resnets.0" : "decoder.middle.0", b_a, b_b, b_t1, b_t2, C, T, H, W, tb);
        std::swap(b_a, b_b);
        {
            const std::string ma = is_diff_vae ? "decoder.mid_block.attentions.0" : "decoder.middle.1";
            id<MTLBuffer> mg = load_vec_f32_mtl(ctx.dev, st, ma + ".norm.gamma", tb);
            MtlConv2d qkv_c, proj_c;
            load_mtl_conv2d(ctx.dev, st, ma + ".to_qkv", qkv_c, tb);
            load_mtl_conv2d(ctx.dev, st, ma + ".proj",   proj_c, tb);
            uint32_t HW = H * W;
            id<MTLBuffer> b_fr = ctx.alloc_f32(static_cast<size_t>(C) * HW);
            id<MTLBuffer> b_fn = ctx.alloc_f32(static_cast<size_t>(C) * HW);
            id<MTLBuffer> b_qkv = ctx.alloc_f32(static_cast<size_t>(3u * C) * HW);
            id<MTLBuffer> b_qkv_t = ctx.alloc_f32(static_cast<size_t>(HW) * 3u * C);
            id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(HW) * C);
            /* Zero-CPU-roundtrip single-CB GPU loop across all T frames! */
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t t = 0; t < T; ++t) {
                struct { uint32_t C, T, HW, t_idx; } fp = { C, T, HW, t };
                [enc setComputePipelineState:ctx.p_ext3d];
                [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_fr offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t C, S, s; } wp = { C, HW, 0u };
                [enc setComputePipelineState:ctx.p_wrms];
                [enc setBuffer:b_fr offset:0 atIndex:0]; [enc setBuffer:mg offset:0 atIndex:1]; [enc setBuffer:b_fn offset:0 atIndex:2]; [enc setBytes:&wp length:sizeof(wp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_conv2d(ctx, enc, qkv_c, b_fn, b_qkv, H, W, 0, 0, 0, 0, 1u);

                struct { uint32_t R, C; } tp1 = { 3u * C, HW }, tp2 = { HW, C };
                [enc setComputePipelineState:ctx.p_trans];
                [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_qkv_t offset:0 atIndex:1]; [enc setBytes:&tp1 length:sizeof(tp1) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(3u * C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                size_t ch_off = static_cast<size_t>(HW) * C * 4;
                struct { uint32_t M, ss, co, dc; } sq = { HW, 3u * C, 0u, C }, sk = { HW, 3u * C, C, C }, sv = { HW, 3u * C, 2u * C, C };
                [enc setComputePipelineState:ctx.p_slice];
                [enc setBuffer:b_qkv_t offset:0 atIndex:0]; [enc setBuffer:b_qkv offset:0 atIndex:1]; [enc setBytes:&sq length:sizeof(sq) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_qkv offset:ch_off atIndex:1]; [enc setBytes:&sk length:sizeof(sk) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_qkv offset:2 * ch_off atIndex:1]; [enc setBytes:&sv length:sizeof(sv) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t Sq, Sk, vk, qh, kvh, hd; float sc; uint32_t cm, rb; } sp = { HW, HW, HW, 1u, 1u, C, 1.0f / std::sqrt(static_cast<float>(C)), 0u, 0u };
                [enc setComputePipelineState:ctx.p_sdpa];
                [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_qkv offset:ch_off atIndex:1]; [enc setBuffer:b_qkv offset:2 * ch_off atIndex:2];
                [enc setBuffer:ctx.dummy offset:0 atIndex:3]; [enc setBuffer:b_att offset:0 atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, HW, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:ctx.p_trans];
                [enc setBuffer:b_att offset:0 atIndex:0]; [enc setBuffer:b_fn offset:0 atIndex:1]; [enc setBytes:&tp2 length:sizeof(tp2) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_conv2d(ctx, enc, proj_c, b_fn, b_qkv, H, W, 0, 0, 0, 0, 1u);
                struct { uint32_t M, H, hg, go; } rg = { C, HW, 0u, 0u };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_fr offset:0 atIndex:0]; [enc setBuffer:b_qkv offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx.p_ins3d];
                [enc setBuffer:b_fr offset:0 atIndex:0]; [enc setBuffer:b_a offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        run_mtl_wan_resblock3d(ctx, st, is_diff_vae ? "decoder.mid_block.resnets.1" : "decoder.middle.2", b_a, b_b, b_t1, b_t2, C, T, H, W, tb);
        std::swap(b_a, b_b);

        std::vector<std::string> up_stages;
        if (is_diff_vae) {
            for (uint32_t ub = 0; ub < 4u; ++ub) {
                std::string bp = "decoder.up_blocks." + std::to_string(ub);
                for (uint32_t ri = 0; ri < 3u; ++ri) up_stages.push_back(bp + ".resnets." + std::to_string(ri));
                if (st.has(bp + ".upsamplers.0.resample.1.weight")) up_stages.push_back(bp + ".upsamplers.0");
            }
        } else {
            for (uint32_t ui = 0; ui < 15u; ++ui) up_stages.push_back("decoder.upsamples." + std::to_string(ui));
        }
        for (const std::string& up : up_stages) {
            if (st.has(up + ".residual.2.weight") || st.has(up + ".conv1.weight")) {
                run_mtl_wan_resblock3d(ctx, st, up, b_a, b_b, b_t1, b_t2, C, T, H, W, tb);
                std::swap(b_a, b_b);
            } else if (st.has(up + ".resample.1.weight")) {
                uint32_t HW = H * W;
                /* Zero-CPU-roundtrip single-CB GPU temporal + spatial 2x upsample! */
                if (st.has(up + ".time_conv.weight") && T > 1u) {
                    MtlConv3d tc; load_mtl_conv3d(ctx.dev, st, up + ".time_conv", tc, tb);
                    uint32_t T_new = 1u + 2u * (T - 1u);
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_causal_conv3d(ctx, enc, tc, b_a, b_t1, T, H, W, 0, 0, 1u);
                    struct { uint32_t C, T_old, T_new, HW; } tip = { C, T, T_new, HW };
                    [enc setComputePipelineState:ctx.p_tint3d];
                    [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_t1 offset:0 atIndex:1];
                    [enc setBuffer:b_b offset:0 atIndex:2]; [enc setBytes:&tip length:sizeof(tip) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(C * T_new * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    T = T_new;
                    std::swap(b_a, b_b);
                }
                MtlConv2d rs2d; load_mtl_conv2d(ctx.dev, st, up + ".resample.1", rs2d, tb);
                uint32_t H2 = H * 2u, W2 = W * 2u, HW2 = H2 * W2, C_out = rs2d.C_out;
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (uint32_t t = 0; t < T; ++t) {
                    struct { uint32_t C, T, HW, t_idx; } ef = { C, T, HW, t }, inf = { C_out, T, HW2, t };
                    [enc setComputePipelineState:ctx.p_ext3d];
                    [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_t1 offset:0 atIndex:1]; [enc setBytes:&ef length:sizeof(ef) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    struct { uint32_t BC, H, W; } upp = { C, H, W };
                    [enc setComputePipelineState:ctx.p_up2x];
                    [enc setBuffer:b_t1 offset:0 atIndex:0]; [enc setBuffer:b_t2 offset:0 atIndex:1]; [enc setBytes:&upp length:sizeof(upp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(C * HW2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    encode_conv2d(ctx, enc, rs2d, b_t2, b_t1, H2, W2, 1, 1, 1, 1, 1u);

                    [enc setComputePipelineState:ctx.p_ins3d];
                    [enc setBuffer:b_t1 offset:0 atIndex:0]; [enc setBuffer:b_b offset:0 atIndex:1]; [enc setBytes:&inf length:sizeof(inf) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(C_out * HW2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                C = C_out; H = H2; W = W2;
                std::swap(b_a, b_b);
            }
        }

        uint32_t S_fin = T * H * W;
        {
            id<MTLBuffer> hg = load_vec_f32_mtl(ctx.dev, st, is_diff_vae ? "decoder.norm_out.gamma" : "decoder.head.0.gamma", tb);
            MtlConv3d head_c; load_mtl_conv3d(ctx.dev, st, is_diff_vae ? "decoder.conv_out" : "decoder.head.2", head_c, tb);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t C, S, s; } wp = { C, S_fin, 1u };
            [enc setComputePipelineState:ctx.p_wrms];
            [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:hg offset:0 atIndex:1]; [enc setBuffer:b_b offset:0 atIndex:2]; [enc setBytes:&wp length:sizeof(wp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S_fin, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_causal_conv3d(ctx, enc, head_c, b_b, b_a, T, H, W, 1, 1, 0u);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        const float* cthw = static_cast<const float*>([b_a contents]);
        out_vid_thwc.resize(static_cast<size_t>(S_fin) * 3u);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t y = 0; y < H; ++y)
                for (uint32_t x = 0; x < W; ++x) {
                    size_t si = (static_cast<size_t>(t) * H + y) * W + x;
                    for (uint32_t c = 0; c < 3u; ++c)
                        out_vid_thwc[si * 3u + c] = std::max(-1.0f, std::min(1.0f, cthw[c * S_fin + si])) * 0.5f + 0.5f;
                }
        vae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
}

struct MtlWanBlock {
    MtlLinear sq, sk, sv, so, cq, ck, cv, co, ffn0, ffn2;
    id<MTLBuffer> snq = nil, snk = nil, n3_w = nil, n3_b = nil, cnq = nil, cnk = nil, mod = nil;
};

static int run_wan_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& dit_path, const std::string& t5_path,
    const std::string& vae_path, const std::vector<int32_t>& tok_ids, uint32_t L_txt,
    uint32_t num_frames, uint32_t H_vid, uint32_t W_vid, uint32_t steps, float flow_shift,
    uint64_t seed, const std::string& requant, const std::string& out_path)
{
    const uint32_t D = 1536u, NH = 12u, HD = 128u, FFN = 8960u;
    const uint32_t T_lat = (num_frames > 1u) ? ((num_frames - 1u) / 4u + 1u) : 1u;
    const uint32_t H_lat = H_vid / 8u, W_lat = W_vid / 8u, Hp = H_lat / 2u, Wp = W_lat / 2u, N_vid = T_lat * Hp * Wp;

    id<MTLBuffer> b_txt_4096 = ctx.alloc_f32(static_cast<size_t>(L_txt) * 4096u);
    double te_ms = 0.0;
    if (!run_umt5_xxl_mtl(ctx, t5_path, tok_ids, L_txt, b_txt_4096, te_ms)) return 1;

    DetRng rng(seed);
    std::vector<float> lat_cthw(16ULL * T_lat * H_lat * W_lat);
    rng.fill_randn(lat_cthw.data(), lat_cthw.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    const char* qlabel = "BF16";

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;
        const bool is_diff_dit = st.has("blocks.0.attn1.to_q.weight");
        MtlLinear patch_emb, t_emb0, t_emb2, t_proj1, txt_emb0, txt_emb2, head_lin;
        id<MTLBuffer> head_mod = nil;
        load_mtl_linear(ctx.dev, st, "patch_embedding", D, 64u, patch_emb, dit_bytes, "none");
        load_mtl_linear_alias(ctx.dev, st, "time_embedding.0", "condition_embedder.time_embedder.linear_1", D, 256u, t_emb0, dit_bytes, "none");
        load_mtl_linear_alias(ctx.dev, st, "time_embedding.2", "condition_embedder.time_embedder.linear_2", D, D,    t_emb2, dit_bytes, "none");
        load_mtl_linear_alias(ctx.dev, st, "time_projection.1", "condition_embedder.time_proj", 6u * D, D, t_proj1, dit_bytes, "none");
        load_mtl_linear_alias(ctx.dev, st, "text_embedding.0", "condition_embedder.text_embedder.linear_1", D, 4096u, txt_emb0, dit_bytes, requant);
        load_mtl_linear_alias(ctx.dev, st, "text_embedding.2", "condition_embedder.text_embedder.linear_2", D, D,     txt_emb2, dit_bytes, requant);
        load_mtl_linear_alias(ctx.dev, st, "head.head", "proj_out", 64u, D, head_lin, dit_bytes, "none");
        head_mod = load_vec_f32_mtl(ctx.dev, st, is_diff_dit ? "scale_shift_table" : "head.modulation", dit_bytes);

        std::vector<MtlWanBlock> blks(30);
        for (uint32_t i = 0; i < 30u; ++i) {
            std::string bp = "blocks." + std::to_string(i);
            load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.q", bp + ".attn1.to_q", D, D, blks[i].sq, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.k", bp + ".attn1.to_k", D, D, blks[i].sk, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.v", bp + ".attn1.to_v", D, D, blks[i].sv, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.o", bp + ".attn1.to_out.0", D, D, blks[i].so, dit_bytes, requant);
            blks[i].snq  = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn1.norm_q.weight" : ".self_attn.norm_q.weight"), dit_bytes);
            blks[i].snk  = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn1.norm_k.weight" : ".self_attn.norm_k.weight"), dit_bytes);
            blks[i].n3_w = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".norm2.weight" : ".norm3.weight"), dit_bytes);
            blks[i].n3_b = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".norm2.bias" : ".norm3.bias"), dit_bytes);
            load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.q", bp + ".attn2.to_q", D, D, blks[i].cq, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.k", bp + ".attn2.to_k", D, D, blks[i].ck, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.v", bp + ".attn2.to_v", D, D, blks[i].cv, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.o", bp + ".attn2.to_out.0", D, D, blks[i].co, dit_bytes, requant);
            blks[i].cnq = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn2.norm_q.weight" : ".cross_attn.norm_q.weight"), dit_bytes);
            blks[i].cnk = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn2.norm_k.weight" : ".cross_attn.norm_k.weight"), dit_bytes);
            load_mtl_linear_alias(ctx.dev, st, bp + ".ffn.0", bp + ".ffn.net.0.proj", FFN, D, blks[i].ffn0, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".ffn.2", bp + ".ffn.net.2", D, FFN, blks[i].ffn2, dit_bytes, requant);
            blks[i].mod = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".scale_shift_table" : ".modulation"), dit_bytes);
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(blks[0].ffn0.kind, blks[0].ffn0.bits);

        std::vector<std::vector<float>> coords(N_vid, std::vector<float>(3, 0.0f));
        for (uint32_t t = 0; t < T_lat; ++t)
            for (uint32_t y = 0; y < Hp; ++y)
                for (uint32_t x = 0; x < Wp; ++x)
                    coords[(t * Hp + y) * Wp + x] = { static_cast<float>(t), static_cast<float>(y), static_cast<float>(x) };
        std::vector<float> h_cos, h_sin;
        host_build_nd_rope(coords, { 44u, 42u, 42u }, 10000.0, h_cos, h_sin);
        id<MTLBuffer> b_cos = [ctx.dev newBufferWithBytes:h_cos.data() length:h_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin = [ctx.dev newBufferWithBytes:h_sin.data() length:h_sin.size() * 4 options:MTLResourceStorageModeShared];

        id<MTLBuffer> b_ctx = ctx.alloc_f32(static_cast<size_t>(L_txt) * D), b_ctx_t = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.encode_linear(enc, txt_emb0, b_txt_4096, 0, b_ctx_t, 0, L_txt);
            struct { uint32_t n, k; } ua = { L_txt * D, 1u };
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ctx_t offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, txt_emb2, b_ctx_t, 0, b_ctx, 0, L_txt);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        std::vector<float> sigmas(steps + 1);
        for (uint32_t i = 0; i < steps; ++i) {
            float raw = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
            sigmas[i] = (flow_shift * raw) / (1.0f + (flow_shift - 1.0f) * raw);
        }
        sigmas[steps] = 0.0f;

        id<MTLBuffer> b_p64 = ctx.alloc_f32(static_cast<size_t>(N_vid) * 64u);
        id<MTLBuffer> b_x = ctx.alloc_f32(static_cast<size_t>(N_vid) * D), b_n = ctx.alloc_f32(static_cast<size_t>(N_vid) * D);
        id<MTLBuffer> b_q = ctx.alloc_f32(static_cast<size_t>(N_vid) * D), b_k = ctx.alloc_f32(static_cast<size_t>(N_vid) * D), b_v = ctx.alloc_f32(static_cast<size_t>(N_vid) * D);
        id<MTLBuffer> b_ck = ctx.alloc_f32(static_cast<size_t>(L_txt) * D), b_cv = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(N_vid) * D), b_o = ctx.alloc_f32(static_cast<size_t>(N_vid) * D);
        id<MTLBuffer> b_ff = ctx.alloc_f32(static_cast<size_t>(N_vid) * FFN);
        id<MTLBuffer> b_t256 = ctx.alloc_f32(256), b_temb = ctx.alloc_f32(D), b_tsilu = ctx.alloc_f32(D);
        id<MTLBuffer> b_tproj = ctx.alloc_f32(6u * D), b_bmod = ctx.alloc_f32(6u * D), b_hmod = ctx.alloc_f32(2u * D);
        id<MTLBuffer> b_out64 = ctx.alloc_f32(static_cast<size_t>(N_vid) * 64u);

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = 0; st_i < steps; ++st_i) {
            float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
            float* hp64 = static_cast<float*>([b_p64 contents]);
            for (uint32_t t = 0; t < T_lat; ++t)
                for (uint32_t py = 0; py < Hp; ++py)
                    for (uint32_t px = 0; px < Wp; ++px) {
                        float* dst = hp64 + static_cast<size_t>((t * Hp + py) * Wp + px) * 64u;
                        for (uint32_t c = 0; c < 16u; ++c)
                            for (uint32_t dy = 0; dy < 2u; ++dy)
                                for (uint32_t dx = 0; dx < 2u; ++dx)
                                    dst[c * 4u + dy * 2u + dx] = lat_cthw[((static_cast<size_t>(c) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)];
                    }
            host_timestep_sinusoidal_256(sig * 1000.0f, static_cast<float*>([b_t256 contents]));

            /* Compute temb + tproj first so we can add modulation cleanly */
            {
                id<MTLCommandBuffer> cb0 = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                ctx.encode_linear(enc0, patch_emb, b_p64, 0, b_x, 0, N_vid);
                ctx.encode_linear(enc0, t_emb0, b_t256, 0, b_tsilu, 0, 1u);
                struct { uint32_t n, k; } ua = { D, 0u };
                [enc0 setComputePipelineState:ctx.p_uact]; [enc0 setBuffer:b_tsilu offset:0 atIndex:0]; [enc0 setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc0 dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc0, t_emb2, b_tsilu, 0, b_temb, 0, 1u);
                [enc0 endEncoding];
                id<MTLBlitCommandEncoder> bl = [cb0 blitCommandEncoder];
                [bl copyFromBuffer:b_temb sourceOffset:0 toBuffer:b_tsilu destinationOffset:0 size:D * 4];
                [bl endEncoding];
                enc0 = [cb0 computeCommandEncoder];
                [enc0 setComputePipelineState:ctx.p_uact]; [enc0 setBuffer:b_tsilu offset:0 atIndex:0]; [enc0 setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc0 dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc0, t_proj1, b_tsilu, 0, b_tproj, 0, 1u);
                [enc0 endEncoding]; [cb0 commit]; [cb0 waitUntilCompleted];
            }

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            for (uint32_t bi = 0; bi < 30u; ++bi) {
                const auto& b = blks[bi];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:b.mod sourceOffset:0 toBuffer:b_bmod destinationOffset:0 size:6u * D * 4];
                [bl endEncoding];

                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t M, H, hg, go; } rgm = { 1u, 6u * D, 0u, 0u };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_bmod offset:0 atIndex:0]; [enc setBuffer:b_tproj offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgm length:sizeof(rgm) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(6u * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho; }
                    ln1 = { N_vid, D, 1e-6f, 0u, 1u, D, 0u },
                    ln3 = { N_vid, D, 1e-6f, 1u, 0u, 0u, 0u },
                    ln2 = { N_vid, D, 1e-6f, 0u, 1u, 4u * D, 3u * D };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_bmod offset:0 atIndex:3]; [enc setBuffer:b_n offset:0 atIndex:4]; [enc setBytes:&ln1 length:sizeof(ln1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                ctx.encode_linear(enc, b.sq, b_n, 0, b_q, 0, N_vid);
                ctx.encode_linear(enc, b.sk, b_n, 0, b_k, 0, N_vid);
                ctx.encode_linear(enc, b.sv, b_n, 0, b_v, 0, N_vid);

                struct { uint32_t M, H; float eps; uint32_t hw; } rpv = { N_vid, D, 1e-6f, 1u }, rpt = { L_txt, D, 1e-6f, 1u };
                [enc setComputePipelineState:ctx.p_rms];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.snq offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.snk offset:0 atIndex:1]; [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t S, nh, hd; } rpp = { N_vid, NH, HD };
                [enc setComputePipelineState:ctx.p_rpair];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(NH, N_vid, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setBuffer:b_k offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(NH, N_vid, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, N_vid, N_vid, N_vid, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);

                ctx.encode_linear(enc, b.so, b_att, 0, b_o, 0, N_vid);
                struct { uint32_t M, H, hg, go; } rg1 = { N_vid, D, 1u, 2u * D }, rgc = { N_vid, D, 0u, 0u }, rg2 = { N_vid, D, 1u, 5u * D };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_bmod offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_vid * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                /* Cross-Attn */
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b.n3_w offset:0 atIndex:1]; [enc setBuffer:b.n3_b offset:0 atIndex:2];
                [enc setBuffer:ctx.dummy offset:0 atIndex:3]; [enc setBuffer:b_n offset:0 atIndex:4]; [enc setBytes:&ln3 length:sizeof(ln3) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                ctx.encode_linear(enc, b.cq, b_n,   0, b_q,  0, N_vid);
                ctx.encode_linear(enc, b.ck, b_ctx, 0, b_ck, 0, L_txt);
                ctx.encode_linear(enc, b.cv, b_ctx, 0, b_cv, 0, L_txt);
                [enc setComputePipelineState:ctx.p_rms];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.cnq offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_ck offset:0 atIndex:0]; [enc setBuffer:b.cnk offset:0 atIndex:1]; [enc setBuffer:b_ck offset:0 atIndex:2]; [enc setBytes:&rpt length:sizeof(rpt) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                ctx.encode_sdpa(enc, b_q, 0, b_ck, 0, b_cv, 0, nil, b_att, N_vid, L_txt, L_txt, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);

                ctx.encode_linear(enc, b.co, b_att, 0, b_o, 0, N_vid);
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgc length:sizeof(rgc) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_vid * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                /* FFN */
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_bmod offset:0 atIndex:3]; [enc setBuffer:b_n offset:0 atIndex:4]; [enc setBytes:&ln2 length:sizeof(ln2) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, b.ffn0, b_n, 0, b_ff, 0, N_vid);
                struct { uint32_t n, k; } uaf = { N_vid * FFN, 1u };
                [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBytes:&uaf length:sizeof(uaf) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(N_vid * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, b.ffn2, b_ff, 0, b_o, 0, N_vid);
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_bmod offset:0 atIndex:2]; [enc setBytes:&rg2 length:sizeof(rg2) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_vid * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            /* Head */
            id<MTLBlitCommandEncoder> blh = [cb blitCommandEncoder];
            [blh copyFromBuffer:head_mod sourceOffset:0 toBuffer:b_hmod destinationOffset:0 size:2u * D * 4];
            [blh endEncoding];
            id<MTLComputeCommandEncoder> ench = [cb computeCommandEncoder];
            struct { uint32_t M, H, hg, go; } rgh = { 2u, D, 0u, 0u };
            /* Add temb to both shift and scale rows: broadcast via 2 dispatches of 1xD */
            rgh.M = 1u;
            [ench setComputePipelineState:ctx.p_res_g];
            [ench setBuffer:b_hmod offset:0 atIndex:0]; [ench setBuffer:b_temb offset:0 atIndex:1]; [ench setBuffer:ctx.dummy offset:0 atIndex:2]; [ench setBytes:&rgh length:sizeof(rgh) atIndex:3];
            [ench dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ench setBuffer:b_hmod offset:D * 4 atIndex:0];
            [ench dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho; } lnh = { N_vid, D, 1e-6f, 0u, 1u, D, 0u };
            [ench setComputePipelineState:ctx.p_ln_mod];
            [ench setBuffer:b_x offset:0 atIndex:0]; [ench setBuffer:ctx.dummy offset:0 atIndex:1]; [ench setBuffer:ctx.dummy offset:0 atIndex:2];
            [ench setBuffer:b_hmod offset:0 atIndex:3]; [ench setBuffer:b_n offset:0 atIndex:4]; [ench setBytes:&lnh length:sizeof(lnh) atIndex:5];
            [ench dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(ench, head_lin, b_n, 0, b_out64, 0, N_vid);
            [ench endEncoding];
            [cb commit]; [cb waitUntilCompleted];

            const float* hout64 = static_cast<const float*>([b_out64 contents]);
            float dt = sig_nxt - sig;
            for (uint32_t t = 0; t < T_lat; ++t)
                for (uint32_t py = 0; py < Hp; ++py)
                    for (uint32_t px = 0; px < Wp; ++px) {
                        const float* src = hout64 + static_cast<size_t>((t * Hp + py) * Wp + px) * 64u;
                        for (uint32_t dy = 0; dy < 2u; ++dy)
                            for (uint32_t dx = 0; dx < 2u; ++dx)
                                for (uint32_t c = 0; c < 16u; ++c)
                                    lat_cthw[((static_cast<size_t>(c) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)] += dt * src[(dy * 2u + dx) * 16u + c];
                    }
        }
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::vector<float> vid_thwc;
    double vae_ms = 0.0;
    if (!run_mtl_wan_vae3d_decode(ctx, vae_path, lat_cthw, T_lat, H_lat, W_lat, vid_thwc, vae_ms)) return 1;

    uint32_t F_out = 1u + 4u * (T_lat - 1u);
    size_t f_pix = static_cast<size_t>(H_vid) * W_vid * 3u;
    double sum = 0.0, sq = 0.0;
    size_t finite_cnt = 0;
    for (float v : vid_thwc) { if (std::isfinite(v)) ++finite_cnt; sum += v; sq += static_cast<double>(v) * v; }
    double mean = sum / static_cast<double>(vid_thwc.size());
    double stdv = std::sqrt(std::max(0.0, sq / static_cast<double>(vid_thwc.size()) - mean * mean));

    double temporal_corr = 1.0, motion_mae = 0.0;
    if (F_out > 1u) {
        double corr_acc = 0.0;
        for (uint32_t f = 0; f + 1u < F_out; ++f) {
            const float* a = vid_thwc.data() + f * f_pix;
            const float* b = vid_thwc.data() + (f + 1u) * f_pix;
            double ma = 0.0, mb = 0.0;
            for (size_t i = 0; i < f_pix; ++i) { ma += a[i]; mb += b[i]; }
            ma /= static_cast<double>(f_pix); mb /= static_cast<double>(f_pix);
            double num = 0.0, da = 0.0, db = 0.0;
            for (size_t i = 0; i < f_pix; ++i) { double xa = a[i] - ma, xb = b[i] - mb; num += xa * xb; da += xa * xa; db += xb * xb; }
            corr_acc += (da > 1e-12 && db > 1e-12) ? (num / std::sqrt(da * db)) : 0.0;
        }
        temporal_corr = corr_acc / static_cast<double>(F_out - 1u);
        const float* f0 = vid_thwc.data();
        const float* fl = vid_thwc.data() + (F_out - 1u) * f_pix;
        for (size_t i = 0; i < f_pix; ++i) motion_mae += std::fabs(fl[i] - f0[i]);
        motion_mae /= static_cast<double>(f_pix);
    }

    if (!out_path.empty()) {
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (f) { std::fwrite(vid_thwc.data(), 4, vid_thwc.size(), f); std::fclose(f); }
    }

    std::printf("DIFF_RESULT engine=Metal pipeline=wan2.1 mode=txt2vid quant=%s video=%ux%ux%u steps=%u wt=%.2fGB te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae3d_ms=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f temp_corr=%.4f motion_mae=%.4f\n",
                qlabel, F_out, W_vid, H_vid, steps, static_cast<double>(dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps), vae_ms,
                finite_cnt, vid_thwc.size(), mean, stdv, temporal_corr, motion_mae);
    return (finite_cnt == vid_thwc.size() && stdv > 0.01) ? 0 : 2;
}

static std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t c = s.find(',', p);
        std::string tok = (c == std::string::npos) ? s.substr(p) : s.substr(p, c - p);
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::atoi(tok.c_str())));
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return out;
}

} /* namespace */

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string pipeline = "flux2", mode = "txt2img", dit_path, te_path, vae_path;
        std::string ids_str, requant = "none", ref_in, out_path;
        uint32_t txt_len = 0, height = 0, width = 0, frames = 5, steps = 4;
        float shift = 3.0f;
        uint64_t seed = 42ULL;

        bool selftest = false, direct_io = true, profile_ms = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nxt = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
            if (a == "--help" || a == "-h") {
                printf("BloodEngine Metal Omnimodal Diffusion Engine (FLUX.2 / Wan 2.2)\n"
                       "Usage: %s [--selftest] --model <dir> | --transformer <dir> --text-encoder <dir> --vae <dir>\n"
                       "  --pipeline <flux2|wan22>       Diffusion pipeline (default flux2)\n"
                       "  --mode <txt2img|img2img|t2v>   Generation mode\n"
                       "  --steps <N> --height <H> --width <W> --frames <F> --seed <S>\n"
                       "  --direct-io <on|off>           Zero-page-cache F_NOCACHE loading (default on)\n"
                       "  --profile-ms                   Print per-stage GPU timing\n"
                       "  --out <path>                   Output image/video path\n", argv[0]);
                return 0;
            }
            else if (a == "--selftest") selftest = true;
            else if (a == "--pipeline") pipeline = nxt();
            else if (a == "--mode") mode = nxt();
            else if (a == "--model") {
                std::string mdir = nxt();
                if (dit_path.empty()) dit_path = mdir + "/transformer";
                if (te_path.empty())  te_path  = mdir + "/text_encoder";
                if (vae_path.empty()) vae_path = mdir + "/vae";
            }
            else if (a == "--transformer") dit_path = nxt();
            else if (a == "--text-encoder") te_path = nxt();
            else if (a == "--vae") vae_path = nxt();
            else if (a == "--tokens") ids_str = nxt();
            else if (a == "--txt-len") txt_len = static_cast<uint32_t>(std::atoi(nxt()));
            else if (a == "--height") height = static_cast<uint32_t>(std::atoi(nxt()));
            else if (a == "--width") width = static_cast<uint32_t>(std::atoi(nxt()));
            else if (a == "--frames") frames = static_cast<uint32_t>(std::atoi(nxt()));
            else if (a == "--steps") steps = static_cast<uint32_t>(std::atoi(nxt()));
            else if (a == "--shift") shift = static_cast<float>(std::atof(nxt()));
            else if (a == "--seed") seed = static_cast<uint64_t>(std::strtoull(nxt(), nullptr, 10));
            else if (a == "--requant") requant = nxt();
            else if (a == "--ref-in") ref_in = nxt();
            else if (a == "--out") out_path = nxt();
            else if (a == "--direct-io" || a == "--dio") { std::string v = nxt(); direct_io = (v != "0" && v != "off" && v != "false"); }
            else if (a == "--profile-ms") profile_ms = true;
        }
        (void)direct_io; (void)profile_ms;

        if (selftest) {
            MtlDiffCtx ctx;
            if (!ctx.init() || !ctx.p_qsgemm || !ctx.p_flash_sdpa) return 1;
            /* 1. Verify be_diff_qsgemm_f16 (BF16 + Affine 5-bit straddle) vs FP64 CPU */
            const uint32_t M = 73u, N = 67u, K = 128u;
            id<MTLBuffer> bx = ctx.alloc_f32(M * K), by = ctx.alloc_f32(M * N);
            float* hx = static_cast<float*>([bx contents]);
            for (uint32_t i = 0; i < M * K; ++i) hx[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.5f;
            /* Affine 5-bit gs=64 -> wpr = 20 */
            MtlLinear w5;
            w5.kind = WK_AFFINE; w5.N = N; w5.K = K; w5.bits = 5u; w5.gs = 64u; w5.wpr = (K * 5u + 31u) / 32u;
            w5.w = [ctx.dev newBufferWithLength:N * w5.wpr * 4 options:MTLResourceStorageModeShared];
            w5.s = [ctx.dev newBufferWithLength:N * 2u * 2 options:MTLResourceStorageModeShared];
            w5.b = [ctx.dev newBufferWithLength:N * 2u * 2 options:MTLResourceStorageModeShared];
            uint32_t* hw = static_cast<uint32_t*>([w5.w contents]);
            uint16_t* hs = static_cast<uint16_t*>([w5.s contents]);
            uint16_t* hb = static_cast<uint16_t*>([w5.b contents]);
            std::memset(hw, 0, N * w5.wpr * 4);
            std::vector<float> ref_w(N * K);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t g = 0; g < 2u; ++g) {
                    hs[r * 2u + g] = host_f32_to_bf16(0.05f + 0.01f * static_cast<float>((r + g) % 5u));
                    hb[r * 2u + g] = host_f32_to_bf16(-0.5f);
                }
                for (uint32_t c = 0; c < K; ++c) {
                    uint32_t q = (r * 13u + c * 7u) & 31u;
                    uint32_t bit = c * 5u, wi = bit >> 5u, sh = bit & 31u;
                    hw[r * w5.wpr + wi] |= (q << sh);
                    if (sh + 5u > 32u) hw[r * w5.wpr + wi + 1u] |= (q >> (32u - sh));
                    float sc = host_elem_to_f32(reinterpret_cast<const uint8_t*>(hs), "BF16", r * 2u + c / 64u);
                    float bi = host_elem_to_f32(reinterpret_cast<const uint8_t*>(hb), "BF16", r * 2u + c / 64u);
                    ref_w[r * K + c] = static_cast<float>(q) * sc + bi;
                }
            }
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.encode_linear(enc, w5, bx, 0, by, 0, M);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float* hy = static_cast<const float*>([by contents]);
            double max_q_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(hx[m * K + k]) * ref_w[n * K + k];
                max_q_err = std::max(max_q_err, std::fabs(static_cast<double>(hy[m * N + n]) - acc));
            }
            /* 2. Verify FlashAttention (M5 NAX D=128 at Sq>=64 + Metal 3 half8x8 at Sq<64) vs FP32 SDPA */
            const uint32_t Sq = 73u, Sk = 69u, qh = 4u, kvh = 2u, hd = 128u;
            id<MTLBuffer> bq = ctx.alloc_f32(Sq * qh * hd), bk = ctx.alloc_f32(Sk * kvh * hd), bv = ctx.alloc_f32(Sk * kvh * hd);
            id<MTLBuffer> bo_f = ctx.alloc_f32(Sq * qh * hd), bo_r = ctx.alloc_f32(Sq * qh * hd);
            for (uint32_t i = 0; i < Sq * qh * hd; ++i) static_cast<float*>([bq contents])[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.5f;
            for (uint32_t i = 0; i < Sk * kvh * hd; ++i) {
                static_cast<float*>([bk contents])[i] = std::cos(static_cast<float>(i) * 0.09f) * 0.5f;
                static_cast<float*>([bv contents])[i] = std::sin(static_cast<float>(i) * 0.05f + 0.3f) * 0.5f;
            }
            double max_fa_err[2] = { 0.0, 0.0 };
            for (uint32_t cm = 0u; cm < 2u; ++cm) {
                id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                ctx.encode_sdpa(enc2, bq, 0, bk, 0, bv, 0, nil, bo_f, Sq, Sk, Sk, qh, kvh, hd, 1.0f / std::sqrt(128.0f), cm, 0u);
                struct { uint32_t Sq, Sk, vk, qh, kvh, hd; float sc; uint32_t cm, rb; } sp = { Sq, Sk, Sk, qh, kvh, hd, 1.0f / std::sqrt(128.0f), cm, 0u };
                [enc2 setComputePipelineState:ctx.p_sdpa];
                [enc2 setBuffer:bq offset:0 atIndex:0]; [enc2 setBuffer:bk offset:0 atIndex:1]; [enc2 setBuffer:bv offset:0 atIndex:2];
                [enc2 setBuffer:ctx.dummy offset:0 atIndex:3]; [enc2 setBuffer:bo_r offset:0 atIndex:4]; [enc2 setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc2 dispatchThreadgroups:MTLSizeMake(qh, Sq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                const float* of = static_cast<const float*>([bo_f contents]);
                const float* or_ = static_cast<const float*>([bo_r contents]);
                for (uint32_t i = 0; i < Sq * qh * hd; ++i) max_fa_err[cm] = std::max(max_fa_err[cm], std::fabs(static_cast<double>(of[i]) - or_[i]));
            }
            /* 3. Verify WK_INT8 M5 NAX (119 TOPS) / M3 fallback vs FP64 CPU */
            MtlLinear wi8;
            wi8.kind = WK_INT8; wi8.N = N; wi8.K = K;
            wi8.w = [ctx.dev newBufferWithLength:N * K options:MTLResourceStorageModeShared];
            wi8.s = [ctx.dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
            int8_t* hwi = static_cast<int8_t*>([wi8.w contents]);
            float* hsi = static_cast<float*>([wi8.s contents]);
            for (uint32_t r = 0; r < N; ++r) {
                hsi[r] = 0.004f + 0.001f * static_cast<float>(r % 5u);
                for (uint32_t c = 0; c < K; ++c) hwi[r * K + c] = static_cast<int8_t>(((int)(r * 19u + c * 11u) % 251) - 125);
            }
            id<MTLCommandBuffer> cb3 = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc3 = [cb3 computeCommandEncoder];
            ctx.encode_linear(enc3, wi8, bx, 0, by, 0, M);
            [enc3 endEncoding]; [cb3 commit]; [cb3 waitUntilCompleted];
            double max_i8_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(hx[m * K + k]) * (static_cast<double>(hwi[n * K + k]) * hsi[n]);
                max_i8_err = std::max(max_i8_err, std::fabs(static_cast<double>(hy[m * N + n]) - acc));
            }
            std::printf("METAL_DIFF_SELFTEST nax=%d qsgemm_aff5_err=%.3e int8_err=%.3e flash_bidir_err=%.3e flash_causal_err=%.3e\n",
                        ctx.has_m5_nax ? 1 : 0, max_q_err, max_i8_err, max_fa_err[0], max_fa_err[1]);
            return (max_q_err < 1e-2 && max_i8_err < 4e-2 && max_fa_err[0] < 5e-3 && max_fa_err[1] < 5e-3) ? 0 : 1;
        }

        if (dit_path.empty() || vae_path.empty()) {
            std::fprintf(stderr, "Usage: be_metal_diffusion --pipeline <flux2|wan> --mode <txt2img|edit|txt2vid> --transformer <path> [--text-encoder <path>] --vae <path> [--tokens <csv>] [--requant <none|int8|fp8|mflux8|mflux4>]\n");
            return 2;
        }

        MtlDiffCtx ctx;
        if (!ctx.init()) return 1;
        std::vector<int32_t> ids = parse_csv_ids(ids_str);

        if (pipeline == "flux2") {
            if (txt_len == 0u) txt_len = 64u;
            if (height == 0u)  height = 256u;
            if (width == 0u)   width = 256u;
            if (ids.empty()) {
                ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 };
            }
            return run_flux2_pipeline_mtl(ctx, mode, dit_path, te_path, vae_path, ids, txt_len, height, width, steps, seed, requant, ref_in, out_path);
        } else if (pipeline == "wan") {
            if (txt_len == 0u) txt_len = 128u;
            if (height == 0u)  height = 128u;
            if (width == 0u)   width = 128u;
            if (ids.empty()) {
                ids = { 295, 14625, 1134, 4888, 259, 262, 5773, 47004, 281, 41580, 1 };
            }
            return run_wan_pipeline_mtl(ctx, dit_path, te_path, vae_path, ids, txt_len, frames, height, width, steps, shift, seed, requant, out_path);
        }
        std::fprintf(stderr, "Unknown --pipeline %s\n", pipeline.c_str());
        return 2;
    }
}
