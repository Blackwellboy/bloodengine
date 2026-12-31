/*
 * spark_ds41.cuh — Standalone, Zero-Spill NVIDIA DGX Spark (sm_121a / 4x Switchless RoCEv2 Ring)
 *                  Specialized GPU Kernel & Engram Suite for DeepSeek-V4.1-1214
 *                  (`deepseek_v41`: JANGHT3.0, JANGHT1.4, CyberSeek-1214).
 *
 * Strictly zero warnings under `-O3 -Xptxas=-v -Werror=all-warnings` (NO `--use_fast_math`),
 * 0 bytes stack frame, 0 bytes spill stores, and 0 bytes spill loads across EVERY kernel.
 *
 * Architecture & Kernel Coverage:
 *   - Exact DeepSeek-V4.1-1214 geometry constants & TP=1/2/4 asymmetric H128 MoE sharding:
 *       L=40 (20 Encoder L0..19 + 20 Decoder L20..39), D=5120, V=129280, rms_eps=1e-20,
 *       hc_mult=4, hc_eps=1e-6, sinkhorn_iters=20; 64H single-latent K=V head_dim=512,
 *       trailing-64 interleaved RoPE (L0..1 std theta=10000; L2..39 YaRN theta=160000, f=16),
 *       q_lora=1280, o_lora=1024, o_groups=8 (8 x 4096->1024), SWA-128, sm_scale=1/sqrt(512);
 *       KV Compressor sources {2,8,14,20} (ratio=2 on L2,8,14; ratio=1 on L20),
 *       CSA2 Indexer sources {2,8,14,20,24,28,32,36} (top_k=512, L20 block-of-8 pre-filter >16384);
 *       MoE E=384 top_k=6 I=2304 (TP=4 widths {640,640,512,512}, offsets {0,640,1280,1792}),
 *       sqrt(max(softplus(z),0))+bias, scale=1.5, pre-SiLU clamp 10.0;
 *       Engram (L=1,14) 3 orders x 8 heads = 24x256=6144, wkv [25600,6144], pad=2, img=129264.
 *   1. 4-Stream 20-Iter Sinkhorn-Knopp mHC (Delayed-`pre_mix` Recurrence & Transpose Combine):
 *       - `k_ds41_init_4stream`
 *       - `k_ds41_mhc_collapse_norm`
 *       - `k_ds41_mhc_compute_sinkhorn20` (+ Split-K decode pair `k_ds41_mhc_fn_splitk` +
 *         `k_ds41_mhc_sinkhorn20_from_dots`)
 *       - `k_ds41_mhc_post_combine`
 *   2. Single-Latent K=V MLA + SWA-128 + CSA2 Compressor + DSA Top-512 Indexer + InvRoPE + Wo_a:
 *       - `ds41_build_std_inv_freq`, `ds41_build_yarn_inv_freq` (+ F64 overloads)
 *       - `k_ds41_rope_tail64` (forward +sin & inverse -sin)
 *       - `k_ds41_kv_compress_ratio2`, `k_ds41_kv_compress_ratio1`, `k_ds41_kv_save_ratio2_carry`
 *         (BF16 & compact 288B FP4 E2M1+E4M3 KV + 68B FP4 E2M1+UE8M0 / BF16 indexer keys)
 *       - `k_ds41_csa2_l20_cand_blocks`, `k_ds41_csa2_score_topk512`
 *       - `k_ds41_kv_commit_swa_ring`, `k_ds41_kv_joint_swa_comp_sdpa` (joint SWA-128 + Top-512
 *         compressed + virtual zero-V `attn_sink` + fused inverse trailing-64 RoPE)
 *       - `k_ds41_grouped_wo_a` (BF16 & MXFP8 `wo_a`, TP=1/2/4 local groups)
 *   3. DeepSeek-V4.1 Engram (L=1, 14) & MoE Router / Clamped-10 SwiGLU:
 *       - `ds41_engram_compute_rows` (2/3/4-gram x 8 heads = 24 rows, pad=2, img=129264 stop,
 *         exact Euclidean remainder `rem_euclid(rolling, prime) + off`)
 *       - `k_ds41_engram_gate_add_4stream`
 *       - `k_ds41_moe_router_topk`, `k_ds41_swiglu_clamp10`
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bloodengine::spark::ds41 {

/* ============================================================================
 * 0. Exact DeepSeek-V4.1-1214 Architecture Constants & Helpers
 * ============================================================================ */

inline constexpr int   kNumLayers            = 40;
inline constexpr int   kNumEncoderLayers     = 20;     /* L0..19 */
inline constexpr int   kNumDecoderLayers     = 20;     /* L20..39 */
inline constexpr int   kHiddenSize           = 5120;
inline constexpr int   kVocabSize            = 129280;
inline constexpr float kRmsEps               = 1e-20f;

/* 4-Stream mHC Hyper-Connections */
inline constexpr int   kHcMult               = 4;
inline constexpr int   kHcFlatDim            = kHcMult * kHiddenSize; /* 20480 */
inline constexpr int   kHcFnRows             = 24;                    /* 4 pre + 4 post + 16 comb */
inline constexpr float kHcEps                = 1e-6f;
inline constexpr int   kSinkhornIters        = 20;

/* Single-Latent K=V MLA + SWA-128 + Grouped Wo_a */
inline constexpr int   kNumHeads             = 64;
inline constexpr int   kHeadDim              = 512;
inline constexpr int   kQkRopeHeadDim        = 64;
inline constexpr int   kRopeHalfDim          = kQkRopeHeadDim / 2;    /* 32 */
inline constexpr int   kQLoraRank            = 1280;
inline constexpr int   kOLoraRank            = 1024;
inline constexpr int   kOGroups              = 8;
inline constexpr int   kOGroupHeads          = 8;
inline constexpr int   kOGroupInDim          = kOGroupHeads * kHeadDim; /* 4096 */
inline constexpr int   kSwaWindow            = 128;
inline constexpr float kSmScale              = 0.044194173824159216f; /* 1 / sqrt(512) */

/* RoPE (L0..1 ordinary theta=10000; L2..39 YaRN theta=160000, factor=16) */
inline constexpr double kRopeThetaStd        = 10000.0;
inline constexpr double kRopeThetaYarn       = 160000.0;
inline constexpr double kYarnFactor          = 16.0;
inline constexpr double kYarnBetaFast        = 32.0;
inline constexpr double kYarnBetaSlow        = 1.0;
inline constexpr int    kYarnOrigMaxPos      = 65536;

/* KV Compressor & CSA2/DSA Top-512 Indexer */
inline constexpr int   kNumKvSources         = 4;
inline constexpr int   kKvSourceLayers[4]    = {2, 8, 14, 20};
inline constexpr int   kKvCompressRatios[4]  = {2, 2, 2, 1};
inline constexpr int   kLayerCompressRatio[kNumLayers] = {
    0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};
inline constexpr int   kNumIndexSources      = 8;
inline constexpr int   kIndexSourceLayers[8] = {2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr int   kIndexHeads           = 32;
inline constexpr int   kIndexHeadDim         = 128;
inline constexpr int   kIndexTopK            = 512;
inline constexpr float kIndexWeightScale     = 1.0f / 64.0f;
inline constexpr int   kCandidateSourceLayer = 20;
inline constexpr int   kCandidateBlockSize   = 8;
inline constexpr int   kCandidateTopKBlocks  = 2048;
inline constexpr int   kCandidateThreshold   = kCandidateTopKBlocks * kCandidateBlockSize; /* 16384 */
inline constexpr int   kKvEntryBytes         = 288; /* 256B FP4 E2M1 + 32B FP8 E4M3 (g16) */
inline constexpr int   kIndexKeyBytes        = 68;  /*  64B FP4 E2M1 +  4B UE8M0    (g32) */

/* MoE (L0..39) & Asymmetric H128 TP=4 Sharding */
inline constexpr int   kNumRoutedExperts     = 384;
inline constexpr int   kMoeTopK              = 6;
inline constexpr int   kMoeInterSize         = 2304;
inline constexpr float kRoutedScale          = 1.5f;
inline constexpr float kSwiGluClamp          = 10.0f;
inline constexpr int   kMoeTp4Widths[4]      = {640, 640, 512, 512};
inline constexpr int   kMoeTp4Offsets[4]     = {0, 640, 1280, 1792};

/* Engram (L=1, 14) */
inline constexpr int   kNumEngramLayers      = 2;
inline constexpr int   kEngramLayers[2]      = {1, 14};
inline constexpr int   kEngramOrders         = 3;     /* 2, 3, 4-gram */
inline constexpr int   kEngramHeads          = 8;
inline constexpr int   kEngramRowsPerTok     = kEngramOrders * kEngramHeads; /* 24 */
inline constexpr int   kEngramHeadDim        = 256;
inline constexpr int   kEngramInDim          = kEngramRowsPerTok * kEngramHeadDim; /* 6144 */
inline constexpr int   kEngramKvOutDim       = 5 * kHiddenSize;                    /* 25600 */
inline constexpr int   kEngramPadTokenId     = 2;
inline constexpr int   kEngramImgTokenId     = 129264;

/* Layer Topology & Asymmetric H128 MoE TP Sharding Helpers */
__host__ __device__ __forceinline__ constexpr int ds41_kv_source_idx(int layer_id) noexcept {
    if (layer_id < 2 || layer_id >= kNumLayers) return -1;
    if (layer_id < 8)  return 0; /* L2  */
    if (layer_id < 14) return 1; /* L8  */
    if (layer_id < 20) return 2; /* L14 */
    return 3;                    /* L20 */
}

__host__ __device__ __forceinline__ constexpr bool ds41_is_kv_source(int layer_id) noexcept {
    return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20;
}

__host__ __device__ __forceinline__ constexpr bool ds41_is_index_source(int layer_id) noexcept {
    return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20 ||
           layer_id == 24 || layer_id == 28 || layer_id == 32 || layer_id == 36;
}

__host__ __device__ __forceinline__ constexpr bool ds41_layer_uses_yarn(int layer_id) noexcept {
    return layer_id >= 2;
}

__host__ __device__ __forceinline__ constexpr void ds41_moe_inter_slice(
    int rank, int world_size, int& out_offset, int& out_width) noexcept
{
    if (world_size == 1) {
        out_offset = 0;
        out_width  = kMoeInterSize;
    } else if (world_size == 2 && rank >= 0 && rank < 2) {
        out_width  = kMoeInterSize / 2;
        out_offset = rank * out_width;
    } else if (world_size == 4 && rank >= 0 && rank < 4) {
        out_offset = (rank == 0) ? 0   : (rank == 1) ? 640 : (rank == 2) ? 1280 : 1792;
        out_width  = (rank <  2) ? 640 : 512;
    } else {
        out_offset = 0;
        out_width  = 0;
    }
}

/* ============================================================================
 * 0b. Zero-Stack, Zero-LUT Device & Host Math Primitives
 * ============================================================================ */

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DS41_PDL_ENTRY() do { asm volatile("griddepcontrol.wait;" ::: "memory"); } while (0)
#define DS41_PDL_TAIL()  do { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)
#else
#define DS41_PDL_ENTRY() do {} while (0)
#define DS41_PDL_TAIL()  do {} while (0)
#endif

__device__ __forceinline__ float ds41_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float ds41_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float ds41_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ uint32_t ds41_pack_bf16x2(__nv_bfloat16 a, __nv_bfloat16 b) {
    const uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    const uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ uint4 ds41_ld_stream_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    r = __ldg(reinterpret_cast<const uint4*>(p));
#endif
    return r;
}

__device__ __forceinline__ float4 ds41_ld_stream_f4(const float* p) {
    float4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];\n"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
#else
    r = __ldg(reinterpret_cast<const float4*>(p));
#endif
    return r;
}

__device__ __forceinline__ uint32_t ds41_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ds41_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
    (void)smem_addr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ds41_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
#else
    (void)smem_addr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void ds41_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
#else
    (void)smem_addr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void ds41_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* Bank-conflict-free 16B-chunk XOR swizzle for 512-BF16 (64-chunk) SMEM rows */
__device__ __forceinline__ int ds41_swz512_c8(int row, int c8) {
    return c8 ^ (row & 7);
}

/* Zero-stack exact FP64 Cody-Waite + degree-13/12 minimax sincos (0B stack frame, 0 spills,
 * avoids libdevice's 40B __internal_trig_reduction_slowpathd across |x| <= 1e7). */
__device__ __forceinline__ void ds41_sincos_exact_nostack(
    double x, double* __restrict__ s_out, double* __restrict__ c_out)
{
    constexpr double kInvPio2 =  0x1.45f306dc9c883p-1;
    constexpr double kPio2Hi  =  0x1.921fb54400000p+0;
    constexpr double kPio2Mid =  0x1.0b4611a600000p-34;
    constexpr double kPio2Lo  =  0x1.3198a2e037073p-69;
    const double kd = rint(x * kInvPio2);
    double r = fma(-kd, kPio2Hi, x);
    r = fma(-kd, kPio2Mid, r);
    r = fma(-kd, kPio2Lo, r);
    const double r2 = r * r;
    const double sp = fma(
        r * r2,
        fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
            1.0 / 6227020800.0, -1.0 / 39916800.0),
            1.0 / 362880.0), -1.0 / 5040.0),
            1.0 / 120.0), -1.0 / 6.0),
        r);
    const double cp = fma(
        r2,
        fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
            1.0 / 479001600.0, -1.0 / 3628800.0),
            1.0 / 40320.0), -1.0 / 720.0),
            1.0 / 24.0), -0.5),
        1.0);
    const int q = static_cast<int>(static_cast<int64_t>(kd)) & 3;
    const double sv = (q & 1) ? cp : sp;
    const double cv = (q & 1) ? sp : cp;
    *s_out = (q & 2) ? -sv : sv;
    *c_out = ((q == 1) || (q == 2)) ? -cv : cv;
}

/* Pure bitwise IEEE-754 E2M1 decode/encode (0 LUT, 0 local memory across host & GPU) */
__host__ __device__ __forceinline__ float ds41_e2m1_decode(uint32_t nib) {
    const uint32_t q   = nib & 0x0Fu;
    const uint32_t sgn = (q & 8u) << 28u;
    const uint32_t mag = q & 7u;
    const uint32_t e   = mag >> 1u;
    const uint32_t m   = mag & 1u;
    uint32_t bits = 0u;
    if (mag == 0u) {
        bits = sgn;
    } else if (e == 0u) {
        bits = sgn | 0x3F000000u; /* +/- 0.5f */
    } else {
        bits = sgn | ((126u + e) << 23u) | (m << 22u);
    }
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

__host__ __device__ __forceinline__ uint32_t ds41_e2m1_encode(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float mag = fabsf(v);
    const uint32_t code =
        static_cast<uint32_t>(mag >  0.25f) +
        static_cast<uint32_t>(mag >= 0.75f) +
        static_cast<uint32_t>(mag >  1.25f) +
        static_cast<uint32_t>(mag >= 1.75f) +
        static_cast<uint32_t>(mag >  2.50f) +
        static_cast<uint32_t>(mag >= 3.50f) +
        static_cast<uint32_t>(mag >  5.00f);
    return sign | code;
}

__device__ __forceinline__ float ds41_fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    const uint16_t b16 = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b16));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
#else
    __nv_fp8_e4m3 f8;
    std::memcpy(&f8, &b, 1);
    return static_cast<float>(f8);
#endif
}

__device__ __forceinline__ float2 ds41_fp8x2_e4m3_to_f32x2(uint16_t raw16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(
        ds41_fp8_e4m3_to_f32(static_cast<uint8_t>(raw16 & 0xFFu)),
        ds41_fp8_e4m3_to_f32(static_cast<uint8_t>(raw16 >> 8)));
#endif
}

__device__ __forceinline__ uint8_t ds41_f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(r & 0xFFu);
#else
    __nv_fp8_e4m3 f8(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&f8);
#endif
}

__host__ __device__ __forceinline__ float ds41_ue8m0_to_f32(uint8_t s) {
    if (s == 255u) return 0.0f;
    const uint32_t bits = (s == 0u) ? 0x00400000u : (static_cast<uint32_t>(s) << 23u);
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

__device__ __forceinline__ uint8_t ds41_ceil_pow2_u8(float val) {
    if (!(val > 0.0f)) return 1u;
    const uint32_t bits = __float_as_uint(val);
    const int exp  = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int b = exp + ((mant != 0) ? 1 : 0) + 127;
    if (b < 1)   b = 1;
    if (b > 254) b = 254;
    return static_cast<uint8_t>(b);
}

/* ============================================================================
 * 1. 4-Stream 20-Iter Sinkhorn-Knopp mHC (Delayed-`pre_mix` Recurrence)
 * ============================================================================ */

/* Initialize 4-stream hidden tensor `H[m, 0..3, d] = emb[m, d]` and initial carried
 * `prev_pre[m, 0..3] = {1, 0, 0, 0}`. Grid: dim3((D+255)/256, M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_init_4stream(
    const __nv_bfloat16* __restrict__ emb,       /* [M, D] */
    __nv_bfloat16*       __restrict__ h4,        /* [M, 4, D] */
    float*               __restrict__ prev_pre,  /* [M, 4] */
    int M, int D = kHiddenSize)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    if (d < D) {
        const __nv_bfloat16 v = emb[static_cast<size_t>(m) * D + d];
        __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (kHcMult * D);
        #pragma unroll
        for (int s = 0; s < kHcMult; ++s) {
            hm[static_cast<size_t>(s) * D + d] = v;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < kHcMult) {
        prev_pre[static_cast<size_t>(m) * kHcMult + threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
    }
    DS41_PDL_TAIL();
}

/* Collapse 4-stream `H` with carried `prev_pre` and apply RMSNorm(1e-20):
 *   x_col  = sum_{s=0..3} prev_pre[m, s] * H[m, s]
 *   x_norm = RMSNorm(x_col, norm_w, eps)
 * Also used for the final collapse after L39.ffn with L39.hc_ffn's `next_pre` + `norm.weight`.
 * Grid: dim3(M), Block: 256. Works for any D (including odd/unaligned). */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_collapse_norm(
    const __nv_bfloat16* __restrict__ h4,         /* [M, 4, D] */
    const float*         __restrict__ prev_pre,   /* [M, 4] */
    const __nv_bfloat16* __restrict__ norm_w,     /* [D] */
    __nv_bfloat16*       __restrict__ out_x_norm, /* [M, D] */
    __nv_bfloat16*       __restrict__ out_x_col,  /* optional [M, D], nullable */
    int M, int D = kHiddenSize, float eps = kRmsEps)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (kHcMult * D);
    const float p0 = prev_pre[static_cast<size_t>(m) * 4 + 0];
    const float p1 = prev_pre[static_cast<size_t>(m) * 4 + 1];
    const float p2 = prev_pre[static_cast<size_t>(m) * 4 + 2];
    const float p3 = prev_pre[static_cast<size_t>(m) * 4 + 3];

    __shared__ float s_w[8];
    float sq = 0.0f;
    __nv_bfloat16* xcm = out_x_col ? (out_x_col + static_cast<size_t>(m) * D) : nullptr;
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        const uint4* s0 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(0) * D);
        const uint4* s1 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(1) * D);
        const uint4* s2 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(2) * D);
        const uint4* s3 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(3) * D);
        uint4* xcm4 = xcm ? reinterpret_cast<uint4*>(xcm) : nullptr;
        for (int i = tid; i < D8; i += 256) {
            const uint4 v0 = ds41_ld_stream_u4(s0 + i);
            const uint4 v1 = ds41_ld_stream_u4(s1 + i);
            const uint4 v2 = ds41_ld_stream_u4(s2 + i);
            const uint4 v3 = ds41_ld_stream_u4(s3 + i);
            const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
            uint32_t oc[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = fmaf(p3, __uint_as_float(u3[q] << 16),
                                 fmaf(p2, __uint_as_float(u2[q] << 16),
                                 fmaf(p1, __uint_as_float(u1[q] << 16),
                                      p0 * __uint_as_float(u0[q] << 16))));
                const float hi = fmaf(p3, __uint_as_float(u3[q] & 0xffff0000u),
                                 fmaf(p2, __uint_as_float(u2[q] & 0xffff0000u),
                                 fmaf(p1, __uint_as_float(u1[q] & 0xffff0000u),
                                      p0 * __uint_as_float(u0[q] & 0xffff0000u))));
                const __nv_bfloat16 blo = __float2bfloat16(lo);
                const __nv_bfloat16 bhi = __float2bfloat16(hi);
                oc[q] = ds41_pack_bf16x2(blo, bhi);
                const float flo = __bfloat162float(blo);
                const float fhi = __bfloat162float(bhi);
                sq = fmaf(flo, flo, fmaf(fhi, fhi, sq));
            }
            if (xcm4) xcm4[i] = make_uint4(oc[0], oc[1], oc[2], oc[3]);
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const float sum_f =
                p0 * __bfloat162float(hm[static_cast<size_t>(0) * D + d]) +
                p1 * __bfloat162float(hm[static_cast<size_t>(1) * D + d]) +
                p2 * __bfloat162float(hm[static_cast<size_t>(2) * D + d]) +
                p3 * __bfloat162float(hm[static_cast<size_t>(3) * D + d]);
            const __nv_bfloat16 cb = __float2bfloat16(sum_f);
            if (xcm) xcm[d] = cb;
            const float cf = __bfloat162float(cb);
            sq = fmaf(cf, cf, sq);
        }
    }
    sq = ds41_warp_sum_f32(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) {
            s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();

    const float rsq = s_w[0];
    __nv_bfloat16* om = out_x_norm + static_cast<size_t>(m) * D;
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* om4 = reinterpret_cast<uint4*>(om);
        if (xcm != nullptr) {
            const uint4* xcm4 = reinterpret_cast<const uint4*>(xcm);
            for (int i = tid; i < D8; i += 256) {
                const uint4 xv = xcm4[i];
                const uint4 wv = __ldg(nw4 + i);
                const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
                const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
                uint32_t ou[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float lo = __uint_as_float(xu[q] << 16)         * rsq * __uint_as_float(wu[q] << 16);
                    const float hi = __uint_as_float(xu[q] & 0xffff0000u) * rsq * __uint_as_float(wu[q] & 0xffff0000u);
                    ou[q] = ds41_pack_bf16x2(__float2bfloat16(lo), __float2bfloat16(hi));
                }
                om4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
            }
        } else {
            const uint4* s0 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(0) * D);
            const uint4* s1 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(1) * D);
            const uint4* s2 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(2) * D);
            const uint4* s3 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(3) * D);
            for (int i = tid; i < D8; i += 256) {
                const uint4 v0 = ds41_ld_stream_u4(s0 + i);
                const uint4 v1 = ds41_ld_stream_u4(s1 + i);
                const uint4 v2 = ds41_ld_stream_u4(s2 + i);
                const uint4 v3 = ds41_ld_stream_u4(s3 + i);
                const uint4 wv = __ldg(nw4 + i);
                const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
                const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
                uint32_t ou[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float lo = __bfloat162float(__float2bfloat16(
                        fmaf(p3, __uint_as_float(u3[q] << 16),
                        fmaf(p2, __uint_as_float(u2[q] << 16),
                        fmaf(p1, __uint_as_float(u1[q] << 16),
                             p0 * __uint_as_float(u0[q] << 16))))));
                    const float hi = __bfloat162float(__float2bfloat16(
                        fmaf(p3, __uint_as_float(u3[q] & 0xffff0000u),
                        fmaf(p2, __uint_as_float(u2[q] & 0xffff0000u),
                        fmaf(p1, __uint_as_float(u1[q] & 0xffff0000u),
                             p0 * __uint_as_float(u0[q] & 0xffff0000u))))));
                    ou[q] = ds41_pack_bf16x2(
                        __float2bfloat16(lo * rsq * __uint_as_float(wu[q] << 16)),
                        __float2bfloat16(hi * rsq * __uint_as_float(wu[q] & 0xffff0000u)));
                }
                om4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
            }
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const float sum_f =
                p0 * __bfloat162float(hm[static_cast<size_t>(0) * D + d]) +
                p1 * __bfloat162float(hm[static_cast<size_t>(1) * D + d]) +
                p2 * __bfloat162float(hm[static_cast<size_t>(2) * D + d]) +
                p3 * __bfloat162float(hm[static_cast<size_t>(3) * D + d]);
            const float cf = __bfloat162float(__float2bfloat16(sum_f));
            om[d] = __float2bfloat16(cf * rsq * __bfloat162float(__ldg(norm_w + d)));
        }
    }
    DS41_PDL_TAIL();
}

/* Warp-parallel 16-lane exact 20-iter Sinkhorn-Knopp on one token row `m` (lanes 0..31). */
__device__ __forceinline__ void ds41_warp_sinkhorn20(
    float smix, float sc0, float sc1, float sc2,
    const float* __restrict__ hc_base,
    float* __restrict__ out_next_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int m, int lane)
{
    if (lane < 4) {
        out_next_pre[static_cast<size_t>(m) * 4 + lane] =
            ds41_sigmoid_f32(fmaf(smix, sc0, hc_base[lane])) + kHcEps;
    } else if (lane < 8) {
        /* NOTE: post[s] has NO +kHcEps! */
        out_post[static_cast<size_t>(m) * 4 + (lane - 4)] =
            2.0f * ds41_sigmoid_f32(fmaf(smix, sc1, hc_base[lane]));
    }

    /* Shift lanes 8..23 -> lanes 0..15 to hold 4x4 M[r, c] in parallel */
    float cv = __shfl_sync(0xffffffffu, smix, (lane + 8) & 31);
    if (lane < 16) {
        const int r = lane >> 2;
        const int c = lane & 3;
        cv = fmaf(cv, sc2, hc_base[8 + lane]);

        /* Iter 0: row-softmax (exp(M-max)/sum + 1e-6f), then col-norm (/ (sum_j + 1e-6f)) */
        const float v0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
        const float v1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
        const float v2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
        const float v3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
        const float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        cv = expf(cv - mx);

        const float e0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
        const float e1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
        const float e2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
        const float e3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
        cv = cv / (((e0 + e1) + e2) + e3) + kHcEps;

        const float c0 = __shfl_sync(0xFFFFu, cv, 0 * 4 + c);
        const float c1 = __shfl_sync(0xFFFFu, cv, 1 * 4 + c);
        const float c2 = __shfl_sync(0xFFFFu, cv, 2 * 4 + c);
        const float c3 = __shfl_sync(0xFFFFu, cv, 3 * 4 + c);
        cv /= (((c0 + c1) + c2) + c3 + kHcEps);

        /* Iters 1..19 (19 more -> 20 total): row-norm then col-norm */
        #pragma unroll
        for (int it = 1; it < kSinkhornIters; ++it) {
            const float r0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
            const float r1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
            const float r2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
            const float r3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
            cv /= (((r0 + r1) + r2) + r3 + kHcEps);

            const float k0 = __shfl_sync(0xFFFFu, cv, 0 * 4 + c);
            const float k1 = __shfl_sync(0xFFFFu, cv, 1 * 4 + c);
            const float k2 = __shfl_sync(0xFFFFu, cv, 2 * 4 + c);
            const float k3 = __shfl_sync(0xFFFFu, cv, 3 * 4 + c);
            cv /= (((k0 + k1) + k2) + k3 + kHcEps);
        }
        out_comb[static_cast<size_t>(m) * 16 + lane] = cv;
    }
}

/* Single-launch 4-stream 20-iter Sinkhorn-Knopp mHC kernel:
 *   rh       = rsqrtf(mean(H_flat^2) + 1e-20f)
 *   smix     = (H_flat @ hc_fn^T) * rh
 *   next_pre = sigmoid(smix[0..3] * sc[0] + base[0..3]) + 1e-6f
 *   post     = 2 * sigmoid(smix[4..7] * sc[1] + base[4..7])
 *   comb     = Sinkhorn20(smix[8..23] * sc[2] + base[8..23])
 * Grid: dim3(M), Block: 256 (8 warps; each warp computes 3 rows of hc_fn -> 24 rows total).
 * Works for any D_flat (default 20480, including odd/unaligned). */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_compute_sinkhorn20(
    const __nv_bfloat16* __restrict__ h_flat,       /* [M, D_flat] (D_flat=20480) */
    const float*         __restrict__ hc_fn,        /* [24, D_flat] F32 */
    const float*         __restrict__ hc_scale,     /* [3] F32 */
    const float*         __restrict__ hc_base,      /* [24] F32 */
    float*               __restrict__ out_next_pre, /* [M, 4] */
    float*               __restrict__ out_post,     /* [M, 4] */
    float*               __restrict__ out_comb,     /* [M, 16] (comb[r*4+c] = M[r,c]) */
    int M, int D_flat = kHcFlatDim)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* hm = h_flat + static_cast<size_t>(m) * D_flat;

    __shared__ float s_w[8];
    __shared__ float s_dot[24];

    /* 1. Compute rh = rsqrtf(mean(H_flat^2) + 1e-20f) */
    float sq_h = 0.0f;
    if ((D_flat & 7) == 0) {
        const int D8 = D_flat >> 3;
        const uint4* h4p = reinterpret_cast<const uint4*>(hm);
        for (int i = tid; i < D8; i += 256) {
            const uint4 v = ds41_ld_stream_u4(h4p + i);
            const float a0 = __uint_as_float(v.x << 16), a1 = __uint_as_float(v.x & 0xffff0000u);
            const float b0 = __uint_as_float(v.y << 16), b1 = __uint_as_float(v.y & 0xffff0000u);
            const float c0 = __uint_as_float(v.z << 16), c1 = __uint_as_float(v.z & 0xffff0000u);
            const float d0 = __uint_as_float(v.w << 16), d1 = __uint_as_float(v.w & 0xffff0000u);
            sq_h = fmaf(a0, a0, fmaf(a1, a1, sq_h));
            sq_h = fmaf(b0, b0, fmaf(b1, b1, sq_h));
            sq_h = fmaf(c0, c0, fmaf(c1, c1, sq_h));
            sq_h = fmaf(d0, d0, fmaf(d1, d1, sq_h));
        }
    } else {
        for (int i = tid; i < D_flat; i += 256) {
            const float v = __bfloat162float(__ldg(hm + i));
            sq_h = fmaf(v, v, sq_h);
        }
    }
    sq_h = ds41_warp_sum_f32(sq_h);
    if (lane == 0) s_w[warp] = sq_h;
    __syncthreads();
    if (warp == 0) {
        const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) {
            s_w[0] = rsqrtf(tot / static_cast<float>(D_flat) + kRmsEps);
        }
    }

    /* 2. Compute 24 dot products: each of 8 warps handles 3 rows r0, r1, r2 (single base ptr -> 0 spills!) */
    const int r0 = warp * 3;
    const size_t d_stride = static_cast<size_t>(D_flat);
    const float* fn0 = hc_fn + static_cast<size_t>(r0) * d_stride;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    if ((D_flat & 7) == 0) {
        const int D8 = D_flat >> 3;
        const uint4* h4p = reinterpret_cast<const uint4*>(hm);
        for (int i = lane; i < D8; i += 32) {
            const uint4 hv = ds41_ld_stream_u4(h4p + i);
            const size_t k = static_cast<size_t>(i) << 3;
            {
                const float x0 = __uint_as_float(hv.x << 16), x1 = __uint_as_float(hv.x & 0xffff0000u);
                const float x2 = __uint_as_float(hv.y << 16), x3 = __uint_as_float(hv.y & 0xffff0000u);
                const float4 f0 = ds41_ld_stream_f4(fn0 + k);
                acc0 = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, acc0))));
                const float4 f1 = ds41_ld_stream_f4(fn0 + d_stride + k);
                acc1 = fmaf(x0, f1.x, fmaf(x1, f1.y, fmaf(x2, f1.z, fmaf(x3, f1.w, acc1))));
                const float4 f2 = ds41_ld_stream_f4(fn0 + d_stride * 2u + k);
                acc2 = fmaf(x0, f2.x, fmaf(x1, f2.y, fmaf(x2, f2.z, fmaf(x3, f2.w, acc2))));
            }
            {
                const float x4 = __uint_as_float(hv.z << 16), x5 = __uint_as_float(hv.z & 0xffff0000u);
                const float x6 = __uint_as_float(hv.w << 16), x7 = __uint_as_float(hv.w & 0xffff0000u);
                const float4 f0 = ds41_ld_stream_f4(fn0 + k + 4u);
                acc0 = fmaf(x4, f0.x, fmaf(x5, f0.y, fmaf(x6, f0.z, fmaf(x7, f0.w, acc0))));
                const float4 f1 = ds41_ld_stream_f4(fn0 + d_stride + k + 4u);
                acc1 = fmaf(x4, f1.x, fmaf(x5, f1.y, fmaf(x6, f1.z, fmaf(x7, f1.w, acc1))));
                const float4 f2 = ds41_ld_stream_f4(fn0 + d_stride * 2u + k + 4u);
                acc2 = fmaf(x4, f2.x, fmaf(x5, f2.y, fmaf(x6, f2.z, fmaf(x7, f2.w, acc2))));
            }
        }
    } else if ((D_flat & 3) == 0) {
        const int D4 = D_flat >> 2;
        const uint2* h2p = reinterpret_cast<const uint2*>(hm);
        for (int i = lane; i < D4; i += 32) {
            const uint2 hv = __ldg(h2p + i);
            const float x0 = __uint_as_float(hv.x << 16), x1 = __uint_as_float(hv.x & 0xffff0000u);
            const float x2 = __uint_as_float(hv.y << 16), x3 = __uint_as_float(hv.y & 0xffff0000u);
            const size_t k = static_cast<size_t>(i) << 2;
            const float4 f0 = ds41_ld_stream_f4(fn0 + k);
            acc0 = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, acc0))));
            const float4 f1 = ds41_ld_stream_f4(fn0 + d_stride + k);
            acc1 = fmaf(x0, f1.x, fmaf(x1, f1.y, fmaf(x2, f1.z, fmaf(x3, f1.w, acc1))));
            const float4 f2 = ds41_ld_stream_f4(fn0 + d_stride * 2u + k);
            acc2 = fmaf(x0, f2.x, fmaf(x1, f2.y, fmaf(x2, f2.z, fmaf(x3, f2.w, acc2))));
        }
    } else {
        for (int k = lane; k < D_flat; k += 32) {
            const float xv = __bfloat162float(__ldg(hm + k));
            acc0 = fmaf(xv, __ldg(fn0 + k), acc0);
            acc1 = fmaf(xv, __ldg(fn0 + d_stride + k), acc1);
            acc2 = fmaf(xv, __ldg(fn0 + d_stride * 2u + k), acc2);
        }
    }
    acc0 = ds41_warp_sum_f32(acc0);
    acc1 = ds41_warp_sum_f32(acc1);
    acc2 = ds41_warp_sum_f32(acc2);
    if (lane == 0) {
        s_dot[r0 + 0] = acc0;
        s_dot[r0 + 1] = acc1;
        s_dot[r0 + 2] = acc2;
    }
    __syncthreads();

    /* 3. Warp 0 runs exact 16-lane warp-parallel 20-iter Sinkhorn-Knopp */
    if (warp == 0) {
        const float rh   = s_w[0];
        const float smix = (lane < 24) ? (s_dot[lane] * rh) : 0.0f;
        ds41_warp_sinkhorn20(
            smix, hc_scale[0], hc_scale[1], hc_scale[2], hc_base,
            out_next_pre, out_post, out_comb, m, lane);
    }
    DS41_PDL_TAIL();
}

/* High-occupancy Split-K M=1 decode companion for 48-SM GB10:
 *   Part 1: `k_ds41_mhc_fn_splitk` (grid: dim3(24, KS, M), block: 256) writes `part_dots [M, 24, KS]`
 *           and `part_sq [M, KS]` (on r==0).
 *   Part 2: `k_ds41_mhc_sinkhorn20_from_dots` (grid: dim3((M+7)/8), block: 256) reduces + runs Sinkhorn20. */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_fn_splitk(
    const __nv_bfloat16* __restrict__ h_flat,   /* [M, D_flat] */
    const float*         __restrict__ hc_fn,    /* [24, D_flat] */
    float*               __restrict__ part_dot, /* [M, 24, KS] */
    float*               __restrict__ part_sq,  /* [M, KS] (written by r==0) */
    int M, int D_flat, int KS)
{
    DS41_PDL_ENTRY();
    const int r  = static_cast<int>(blockIdx.x);
    const int ks = static_cast<int>(blockIdx.y);
    const int m  = static_cast<int>(blockIdx.z);
    if (r >= 24 || ks >= KS || m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = ((D_flat & 7) == 0)
        ? ((((D_flat + KS - 1) / KS) + 7) & ~7)
        : ((D_flat + KS - 1) / KS);
    const int k_lo  = ks * chunk;
    const int k_hi  = min(D_flat, k_lo + chunk);

    const __nv_bfloat16* hm  = h_flat + static_cast<size_t>(m) * D_flat;
    const float*         fnr = hc_fn  + static_cast<size_t>(r) * D_flat;

    float acc = 0.0f;
    float sq  = 0.0f;
    if ((D_flat & 7) == 0 && (k_lo & 7) == 0 && (k_hi & 7) == 0) {
        const int i_lo = k_lo >> 3;
        const int i_hi = k_hi >> 3;
        const uint4* h4p = reinterpret_cast<const uint4*>(hm);
        for (int i = i_lo + tid; i < i_hi; i += 256) {
            const uint4 hv = ds41_ld_stream_u4(h4p + i);
            const int k = i << 3;
            const float4 f0 = ds41_ld_stream_f4(fnr + k);
            const float4 f1 = ds41_ld_stream_f4(fnr + k + 4);
            const float x0 = __uint_as_float(hv.x << 16), x1 = __uint_as_float(hv.x & 0xffff0000u);
            const float x2 = __uint_as_float(hv.y << 16), x3 = __uint_as_float(hv.y & 0xffff0000u);
            const float x4 = __uint_as_float(hv.z << 16), x5 = __uint_as_float(hv.z & 0xffff0000u);
            const float x6 = __uint_as_float(hv.w << 16), x7 = __uint_as_float(hv.w & 0xffff0000u);
            acc = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, acc))));
            acc = fmaf(x4, f1.x, fmaf(x5, f1.y, fmaf(x6, f1.z, fmaf(x7, f1.w, acc))));
            if (r == 0) {
                sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq))));
                sq = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, sq))));
            }
        }
    } else {
        for (int k = k_lo + tid; k < k_hi; k += 256) {
            const float xv = __bfloat162float(__ldg(hm + k));
            const float fv = __ldg(fnr + k);
            acc = fmaf(xv, fv, acc);
            if (r == 0) sq = fmaf(xv, xv, sq);
        }
    }
    acc = ds41_warp_sum_f32(acc);
    if (r == 0) sq = ds41_warp_sum_f32(sq);

    __shared__ float s_acc[8];
    __shared__ float s_sq[8];
    if (lane == 0) {
        s_acc[warp] = acc;
        if (r == 0) s_sq[warp] = sq;
    }
    __syncthreads();
    if (warp == 0) {
        const float tot_a = ds41_warp_sum_f32((lane < 8) ? s_acc[lane] : 0.0f);
        if (lane == 0) {
            part_dot[(static_cast<size_t>(m) * 24 + r) * KS + ks] = tot_a;
        }
        if (r == 0) {
            const float tot_s = ds41_warp_sum_f32((lane < 8) ? s_sq[lane] : 0.0f);
            if (lane == 0) {
                part_sq[static_cast<size_t>(m) * KS + ks] = tot_s;
            }
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_mhc_sinkhorn20_from_dots(
    const float* __restrict__ part_dot,     /* [M, 24, KS] */
    const float* __restrict__ part_sq,      /* [M, KS] */
    const float* __restrict__ hc_scale,     /* [3] */
    const float* __restrict__ hc_base,      /* [24] */
    float*       __restrict__ out_next_pre, /* [M, 4] */
    float*       __restrict__ out_post,     /* [M, 4] */
    float*       __restrict__ out_comb,     /* [M, 16] */
    int M, int D_flat, int KS)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (m >= M) return;

    float sq = 0.0f;
    for (int ks = lane; ks < KS; ks += 32) {
        sq += part_sq[static_cast<size_t>(m) * KS + ks];
    }
    sq = ds41_warp_sum_f32(sq);
    const float rh = rsqrtf(sq / static_cast<float>(D_flat) + kRmsEps);

    float smix = 0.0f;
    if (lane < 24) {
        const float* pr = part_dot + (static_cast<size_t>(m) * 24 + lane) * KS;
        float acc = 0.0f;
        for (int ks = 0; ks < KS; ++ks) acc += pr[ks];
        smix = acc * rh;
    }
    ds41_warp_sinkhorn20(
        smix, hc_scale[0], hc_scale[1], hc_scale[2], hc_base,
        out_next_pre, out_post, out_comb, m, lane);
    DS41_PDL_TAIL();
}

/* 4-stream mHC post-combine with TRANSPOSED `comb[j, s]`:
 *   H_out[m, s, d] = post[m, s] * branch[m, d] + sum_{j=0..3} comb[m, j*4 + s] * H_in[m, j, d]
 * Safe for in-place `h4_out == h4_in`! Optional `branch_add` (nullable) fuses shared+routed or
 * RoCEv2 peer sum before scaling by `post`. Grid: dim3((D+255)/256, M) [scalar] or
 * dim3(((D/8)+255)/256, M) [vec8] — this kernel automatically handles arbitrary D with 1 thread per
 * element (or 8 elements/thread when `D % 8 == 0` via launch helper). Here we use 1 thread per
 * `d` chunk when `D % 8 == 0` or scalar fallback, keeping Grid: dim3((D+255)/256, M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_post_combine(
    const __nv_bfloat16* __restrict__ h4_in,      /* [M, 4, D] */
    const __nv_bfloat16* __restrict__ branch,     /* [M, D] */
    const float*         __restrict__ post,       /* [M, 4] */
    const float*         __restrict__ comb,       /* [M, 16] (row-major M[r,c]; applied transposed!) */
    __nv_bfloat16*       __restrict__ h4_out,     /* [M, 4, D] (may alias h4_in) */
    int M, int D = kHiddenSize,
    const __nv_bfloat16* __restrict__ branch_add = nullptr)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= D) return;

    const __nv_bfloat16* hi = h4_in  + static_cast<size_t>(m) * (kHcMult * D);
    __nv_bfloat16*       ho = h4_out + static_cast<size_t>(m) * (kHcMult * D);

    float br = __bfloat162float(__ldg(branch + static_cast<size_t>(m) * D + d));
    if (branch_add != nullptr) {
        br = __bfloat162float(__float2bfloat16(
            br + __bfloat162float(__ldg(branch_add + static_cast<size_t>(m) * D + d))));
    }

    const float a0 = __bfloat162float(__ldg(hi + static_cast<size_t>(0) * D + d));
    const float a1 = __bfloat162float(__ldg(hi + static_cast<size_t>(1) * D + d));
    const float a2 = __bfloat162float(__ldg(hi + static_cast<size_t>(2) * D + d));
    const float a3 = __bfloat162float(__ldg(hi + static_cast<size_t>(3) * D + d));

    const float pm0 = post[static_cast<size_t>(m) * 4 + 0];
    const float pm1 = post[static_cast<size_t>(m) * 4 + 1];
    const float pm2 = post[static_cast<size_t>(m) * 4 + 2];
    const float pm3 = post[static_cast<size_t>(m) * 4 + 3];
    const float* cm = comb + static_cast<size_t>(m) * 16;

    /* TRANSPOSE comb[j, s] = cm[j*4 + s] */
    ho[static_cast<size_t>(0) * D + d] = __float2bfloat16(
        pm0 * br + cm[0] * a0 + cm[4] * a1 + cm[8]  * a2 + cm[12] * a3);
    ho[static_cast<size_t>(1) * D + d] = __float2bfloat16(
        pm1 * br + cm[1] * a0 + cm[5] * a1 + cm[9]  * a2 + cm[13] * a3);
    ho[static_cast<size_t>(2) * D + d] = __float2bfloat16(
        pm2 * br + cm[2] * a0 + cm[6] * a1 + cm[10] * a2 + cm[14] * a3);
    ho[static_cast<size_t>(3) * D + d] = __float2bfloat16(
        pm3 * br + cm[3] * a0 + cm[7] * a1 + cm[11] * a2 + cm[15] * a3);
    DS41_PDL_TAIL();
}

/* Vectorized 128-bit streaming 4-stream mHC post-combine (8 BF16s/thread, safe in-place).
 * Dispatched when (D & 7) == 0. Grid: dim3(((D >> 3) + 255) / 256, M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_post_combine_u4(
    const __nv_bfloat16* __restrict__ h4_in,
    const __nv_bfloat16* __restrict__ branch,
    const float*         __restrict__ post,
    const float*         __restrict__ comb,
    __nv_bfloat16*       __restrict__ h4_out,
    int M, int D = kHiddenSize,
    const __nv_bfloat16* __restrict__ branch_add = nullptr)
{
    DS41_PDL_ENTRY();
    const int m  = static_cast<int>(blockIdx.y);
    const int i8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int D8 = D >> 3;
    if (m >= M || i8 >= D8) return;

    const __nv_bfloat16* hi = h4_in  + static_cast<size_t>(m) * (kHcMult * D);
    __nv_bfloat16*       ho = h4_out + static_cast<size_t>(m) * (kHcMult * D);

    const uint4 bv = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(branch + static_cast<size_t>(m) * D) + i8);
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if (branch_add != nullptr) {
        av = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(branch_add + static_cast<size_t>(m) * D) + i8);
    }
    const uint4 h0 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hi + static_cast<size_t>(0) * D) + i8);
    const uint4 h1 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hi + static_cast<size_t>(1) * D) + i8);
    const uint4 h2 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hi + static_cast<size_t>(2) * D) + i8);
    const uint4 h3 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hi + static_cast<size_t>(3) * D) + i8);

    const float pm0 = post[static_cast<size_t>(m) * 4 + 0];
    const float pm1 = post[static_cast<size_t>(m) * 4 + 1];
    const float pm2 = post[static_cast<size_t>(m) * 4 + 2];
    const float pm3 = post[static_cast<size_t>(m) * 4 + 3];
    const float* cm = comb + static_cast<size_t>(m) * 16;
    const float c00 = cm[0],  c10 = cm[4],  c20 = cm[8],  c30 = cm[12];
    const float c01 = cm[1],  c11 = cm[5],  c21 = cm[9],  c31 = cm[13];
    const float c02 = cm[2],  c12 = cm[6],  c22 = cm[10], c32 = cm[14];
    const float c03 = cm[3],  c13 = cm[7],  c23 = cm[11], c33 = cm[15];

    const uint32_t bu[4] = {bv.x, bv.y, bv.z, bv.w};
    const uint32_t au[4] = {av.x, av.y, av.z, av.w};
    const uint32_t s0[4] = {h0.x, h0.y, h0.z, h0.w};
    const uint32_t s1[4] = {h1.x, h1.y, h1.z, h1.w};
    const uint32_t s2[4] = {h2.x, h2.y, h2.z, h2.w};
    const uint32_t s3[4] = {h3.x, h3.y, h3.z, h3.w};
    uint32_t o0[4], o1[4], o2[4], o3[4];

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float br0 = __uint_as_float(bu[q] << 16);
        float br1 = __uint_as_float(bu[q] & 0xffff0000u);
        if (branch_add != nullptr) {
            br0 = __bfloat162float(__float2bfloat16(br0 + __uint_as_float(au[q] << 16)));
            br1 = __bfloat162float(__float2bfloat16(br1 + __uint_as_float(au[q] & 0xffff0000u)));
        }
        const float a00 = __uint_as_float(s0[q] << 16), a01 = __uint_as_float(s0[q] & 0xffff0000u);
        const float a10 = __uint_as_float(s1[q] << 16), a11 = __uint_as_float(s1[q] & 0xffff0000u);
        const float a20 = __uint_as_float(s2[q] << 16), a21 = __uint_as_float(s2[q] & 0xffff0000u);
        const float a30 = __uint_as_float(s3[q] << 16), a31 = __uint_as_float(s3[q] & 0xffff0000u);

        o0[q] = ds41_pack_bf16x2(
            __float2bfloat16(fmaf(c30, a30, fmaf(c20, a20, fmaf(c10, a10, fmaf(c00, a00, pm0 * br0))))),
            __float2bfloat16(fmaf(c30, a31, fmaf(c20, a21, fmaf(c10, a11, fmaf(c00, a01, pm0 * br1))))));
        o1[q] = ds41_pack_bf16x2(
            __float2bfloat16(fmaf(c31, a30, fmaf(c21, a20, fmaf(c11, a10, fmaf(c01, a00, pm1 * br0))))),
            __float2bfloat16(fmaf(c31, a31, fmaf(c21, a21, fmaf(c11, a11, fmaf(c01, a01, pm1 * br1))))));
        o2[q] = ds41_pack_bf16x2(
            __float2bfloat16(fmaf(c32, a30, fmaf(c22, a20, fmaf(c12, a10, fmaf(c02, a00, pm2 * br0))))),
            __float2bfloat16(fmaf(c32, a31, fmaf(c22, a21, fmaf(c12, a11, fmaf(c02, a01, pm2 * br1))))));
        o3[q] = ds41_pack_bf16x2(
            __float2bfloat16(fmaf(c33, a30, fmaf(c23, a20, fmaf(c13, a10, fmaf(c03, a00, pm3 * br0))))),
            __float2bfloat16(fmaf(c33, a31, fmaf(c23, a21, fmaf(c13, a11, fmaf(c03, a01, pm3 * br1))))));
    }

    reinterpret_cast<uint4*>(ho + static_cast<size_t>(0) * D)[i8] = make_uint4(o0[0], o0[1], o0[2], o0[3]);
    reinterpret_cast<uint4*>(ho + static_cast<size_t>(1) * D)[i8] = make_uint4(o1[0], o1[1], o1[2], o1[3]);
    reinterpret_cast<uint4*>(ho + static_cast<size_t>(2) * D)[i8] = make_uint4(o2[0], o2[1], o2[2], o2[3]);
    reinterpret_cast<uint4*>(ho + static_cast<size_t>(3) * D)[i8] = make_uint4(o3[0], o3[1], o3[2], o3[3]);
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2. Single-Latent K=V MLA + SWA-128 + CSA2 Compressor + DSA Top-512 + InvRoPE
 * ============================================================================ */

/* Host RoPE inverse-frequency builders (32 frequencies for trailing-64 interleaved RoPE):
 *   - L0..1:  ordinary theta=10000
 *   - L2..39: YaRN theta=160000, factor=16, beta_fast=32, beta_slow=1, orig_max_pos=65536 */
inline void ds41_build_std_inv_freq_f64(double out[kRopeHalfDim]) noexcept {
    for (int i = 0; i < kRopeHalfDim; ++i) {
        out[i] = 1.0 / std::pow(kRopeThetaStd, (2.0 * static_cast<double>(i)) / static_cast<double>(kQkRopeHeadDim));
    }
}

inline void ds41_build_std_inv_freq(float out[kRopeHalfDim]) noexcept {
    double tmp[kRopeHalfDim];
    ds41_build_std_inv_freq_f64(tmp);
    for (int i = 0; i < kRopeHalfDim; ++i) out[i] = static_cast<float>(tmp[i]);
}

inline void ds41_build_yarn_inv_freq_f64(double out[kRopeHalfDim]) noexcept {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double low = std::floor(
        (static_cast<double>(kQkRopeHeadDim) *
         std::log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaFast * kTwoPi))) /
        (2.0 * std::log(kRopeThetaYarn)));
    const double high = std::ceil(
        (static_cast<double>(kQkRopeHeadDim) *
         std::log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaSlow * kTwoPi))) /
        (2.0 * std::log(kRopeThetaYarn)));
    const double lo   = std::max(low, 0.0);
    const double hi   = std::min(high, static_cast<double>(kQkRopeHeadDim - 1));
    const double span = std::max(hi - lo, 0.001);

    for (int i = 0; i < kRopeHalfDim; ++i) {
        const double base_f = 1.0 / std::pow(kRopeThetaYarn, (2.0 * static_cast<double>(i)) / static_cast<double>(kQkRopeHeadDim));
        const double smooth = 1.0 - std::min(std::max((static_cast<double>(i) - lo) / span, 0.0), 1.0);
        out[i] = (base_f / kYarnFactor) * (1.0 - smooth) + base_f * smooth;
    }
}

inline void ds41_build_yarn_inv_freq(float out[kRopeHalfDim]) noexcept {
    double tmp[kRopeHalfDim];
    ds41_build_yarn_inv_freq_f64(tmp);
    for (int i = 0; i < kRopeHalfDim; ++i) out[i] = static_cast<float>(tmp[i]);
}

/* Forward (`inv=0`, +sin) and Inverse (`inv=1`, -sin) trailing-64 interleaved RoPE in-place
 * on `[M, H, head_dim]` BF16 (e.g. `[M, 64, 512]`, `[M, 1, 512]`, `[M, 32, 128]`, `[M, 1, 128]`).
 * Uses exact zero-stack FP64 Cody-Waite sincos (0B stack frame, 0 spills).
 * Grid: dim3(M, (H + 7) / 8), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_rope_tail64(
    __nv_bfloat16* __restrict__ x,          /* [M, H, head_dim] */
    const float*   __restrict__ inv_freq,   /* [32] F32 */
    const int32_t* __restrict__ d_pos,      /* optional [M]; if null uses start_pos + m */
    int start_pos, int M, int H, int head_dim, int inv)
{
    DS41_PDL_ENTRY();
    const int m      = static_cast<int>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * 8;
    if (m >= M || head_dim < kQkRopeHeadDim) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_cos[kRopeHalfDim];
    __shared__ float s_sin[kRopeHalfDim];
    if (tid < kRopeHalfDim) {
        const int pos = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);
        const double ang = static_cast<double>(pos) * static_cast<double>(inv_freq[tid]);
        double sd = 0.0, cd = 0.0;
        ds41_sincos_exact_nostack(ang, &sd, &cd);
        s_cos[tid] = static_cast<float>(cd);
        const float sv = static_cast<float>(sd);
        s_sin[tid] = (inv != 0) ? -sv : sv;
    }
    __syncthreads();

    const int h = h_base + warp;
    if (h >= H) return;
    __nv_bfloat16* ptr = x + (static_cast<size_t>(m) * H + h) * head_dim +
                         (head_dim - kQkRopeHeadDim) + lane * 2;
    const float c  = s_cos[lane];
    const float s  = s_sin[lane];
    const float x0 = __bfloat162float(ptr[0]);
    const float x1 = __bfloat162float(ptr[1]);
    ptr[0] = __float2bfloat16(x0 * c - x1 * s);
    ptr[1] = __float2bfloat16(x0 * s + x1 * c);
    DS41_PDL_TAIL();
}

/* Save trailing odd carry token `(ckv[M-1], cgate[M-1])` after ratio=2 compression when
 * `(has_carry + M)` is odd. Grid: dim3(1), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_save_ratio2_carry(
    const __nv_bfloat16* __restrict__ ckv_in,       /* [M, 512] */
    const __nv_bfloat16* __restrict__ cgate_in,     /* [M, 512] */
    float*               __restrict__ carry_ckv,    /* [512] */
    float*               __restrict__ carry_cgate,  /* [512] */
    int32_t*             __restrict__ carry_pos,    /* [1] (nullable) */
    int start_pos, int M)
{
    DS41_PDL_ENTRY();
    if (M <= 0) return;
    const int tid    = static_cast<int>(threadIdx.x);
    const int last_m = M - 1;
    for (int d = tid; d < kHeadDim; d += 256) {
        carry_ckv[d]   = __bfloat162float(ckv_in[static_cast<size_t>(last_m) * kHeadDim + d]);
        carry_cgate[d] = __bfloat162float(cgate_in[static_cast<size_t>(last_m) * kHeadDim + d]);
    }
    if (tid == 0 && carry_pos != nullptr) {
        carry_pos[0] = start_pos + last_m;
    }
    DS41_PDL_TAIL();
}

/* Internal shared helper: RMSNorm `s_kv[512]` with `comp_norm`, optionally project `idx_wk [128,512]`
 * + `idx_k_norm [128]`, apply trailing-64 YaRN RoPE at `rope_pos`, and emit BF16 and/or FP4
 * (288B KV E2M1+E4M3 / 68B IK E2M1+UE8M0). Called by both ratio=2 and ratio=1 compressors. */
__device__ __forceinline__ void ds41_kv_compress_finalize_cta(
    float*               s_kv,          /* [512] pre-norm latent in SMEM */
    float*               s_ik,          /* [128] scratch in SMEM */
    float*               s_w,           /* [8] warp scratch in SMEM */
    float                sq_kv,         /* per-thread partial sum of s_kv^2 */
    const __nv_bfloat16* __restrict__ comp_norm,
    const __nv_bfloat16* __restrict__ idx_wk,       /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,   /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,/* [32] */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* nullable [n_out, 512] */
    uint8_t*             __restrict__ out_kv_fp4,   /* nullable [n_out, 288] */
    __nv_bfloat16*       __restrict__ out_ik_bf16,  /* nullable [n_out, 128] */
    uint8_t*             __restrict__ out_ik_fp4,   /* nullable [n_out, 68] */
    int o, int rope_pos, int tid, int warp, int lane)
{
    /* 1. RMSNorm compressed KV latent with comp_norm (eps=1e-20f) */
    sq_kv = ds41_warp_sum_f32(sq_kv);
    if (lane == 0) s_w[warp] = sq_kv;
    __syncthreads();
    if (warp == 0) {
        const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + kRmsEps);
    }
    __syncthreads();
    const float rsq_kv = s_w[0];
    for (int d = tid; d < kHeadDim; d += 256) {
        const float v = __bfloat162float(__float2bfloat16(
            s_kv[d] * rsq_kv * __bfloat162float(__ldg(comp_norm + d))));
        s_kv[d] = v;
    }
    __syncthreads();

    /* 2. Optional fused Indexer Key projection from PRE-RoPE comp_latent:
     *    ik = RMSNorm(comp_latent @ idx_wk^T, idx_k_norm, 1e-20f) */
    const bool do_ik = (idx_wk != nullptr) && (out_ik_bf16 != nullptr || out_ik_fp4 != nullptr);
    if (do_ik) {
        /* 8 warps x 16 rows = 128 rows; 32 lanes x 16 dims = 512 dims */
        const int h_base = warp * 16;
        for (int r = 0; r < 16; ++r) {
            const int h = h_base + r;
            const uint4* wp = reinterpret_cast<const uint4*>(
                idx_wk + static_cast<size_t>(h) * kHeadDim) + lane * 2;
            const uint4 w0 = __ldg(wp + 0);
            const uint4 w1 = __ldg(wp + 1);
            const int d0 = lane * 16;
            float acc = 0.0f;
            acc = fmaf(s_kv[d0 +  0], __uint_as_float(w0.x << 16),         acc);
            acc = fmaf(s_kv[d0 +  1], __uint_as_float(w0.x & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 +  2], __uint_as_float(w0.y << 16),         acc);
            acc = fmaf(s_kv[d0 +  3], __uint_as_float(w0.y & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 +  4], __uint_as_float(w0.z << 16),         acc);
            acc = fmaf(s_kv[d0 +  5], __uint_as_float(w0.z & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 +  6], __uint_as_float(w0.w << 16),         acc);
            acc = fmaf(s_kv[d0 +  7], __uint_as_float(w0.w & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 +  8], __uint_as_float(w1.x << 16),         acc);
            acc = fmaf(s_kv[d0 +  9], __uint_as_float(w1.x & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 + 10], __uint_as_float(w1.y << 16),         acc);
            acc = fmaf(s_kv[d0 + 11], __uint_as_float(w1.y & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 + 12], __uint_as_float(w1.z << 16),         acc);
            acc = fmaf(s_kv[d0 + 13], __uint_as_float(w1.z & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 + 14], __uint_as_float(w1.w << 16),         acc);
            acc = fmaf(s_kv[d0 + 15], __uint_as_float(w1.w & 0xffff0000u), acc);
            acc = ds41_warp_sum_f32(acc);
            if (lane == 0) {
                s_ik[h] = __bfloat162float(__float2bfloat16(acc));
            }
        }
        __syncthreads();

        if (idx_k_norm != nullptr) {
            float sq_ik = (tid < kIndexHeadDim) ? (s_ik[tid] * s_ik[tid]) : 0.0f;
            sq_ik = ds41_warp_sum_f32(sq_ik);
            if (lane == 0) s_w[warp] = sq_ik;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41_warp_sum_f32((lane < 4) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kIndexHeadDim) + kRmsEps);
            }
            __syncthreads();
            if (tid < kIndexHeadDim) {
                s_ik[tid] = __bfloat162float(__float2bfloat16(
                    s_ik[tid] * s_w[0] * __bfloat162float(__ldg(idx_k_norm + tid))));
            }
            __syncthreads();
        }
    }

    /* 3. Trailing-64 YaRN RoPE at `rope_pos = comp_idx * ratio` on BOTH KV and IK */
    if (tid < kRopeHalfDim) {
        const double ang = static_cast<double>(rope_pos) * static_cast<double>(yarn_inv_freq[tid]);
        double sd = 0.0, cd = 0.0;
        ds41_sincos_exact_nostack(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = static_cast<float>(sd);
        {
            const int j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
            const float a = s_kv[j], b = s_kv[j + 1];
            s_kv[j]     = a * c - b * s;
            s_kv[j + 1] = a * s + b * c;
        }
        if (do_ik) {
            const int j = (kIndexHeadDim - kQkRopeHeadDim) + tid * 2;
            const float a = s_ik[j], b = s_ik[j + 1];
            s_ik[j]     = a * c - b * s;
            s_ik[j + 1] = a * s + b * c;
        }
    }
    __syncthreads();

    /* 4. Emit compressed KV (BF16 and/or compact 288B FP4 E2M1 + FP8 E4M3 g16) */
    if (out_kv_bf16 != nullptr) {
        __nv_bfloat16* dst = out_kv_bf16 + static_cast<size_t>(o) * kHeadDim;
        for (int d = tid; d < kHeadDim; d += 256) {
            dst[d] = __float2bfloat16(s_kv[d]);
        }
    }
    if (out_kv_fp4 != nullptr && tid < 32) {
        uint8_t* kv_dst = out_kv_fp4 + static_cast<size_t>(o) * kKvEntryBytes;
        const int g = tid;
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(s_kv[g * 16 + i]));
        amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        const uint8_t sc_u8 = ds41_f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
        const float   sc    = ds41_fp8_e4m3_to_f32(sc_u8);
        const float   inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        kv_dst[256 + g] = sc_u8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo = ds41_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 0] * inv_s, -6.0f), 6.0f));
            const uint32_t hi = ds41_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 1] * inv_s, -6.0f), 6.0f));
            kv_dst[g * 8 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    /* 5. Emit indexer keys IK (BF16 and/or compact 68B FP4 E2M1 + UE8M0 g32) */
    if (do_ik) {
        if (out_ik_bf16 != nullptr && tid < kIndexHeadDim) {
            out_ik_bf16[static_cast<size_t>(o) * kIndexHeadDim + tid] = __float2bfloat16(s_ik[tid]);
        }
        if (out_ik_fp4 != nullptr && tid >= 32 && tid < 36) {
            uint8_t* ik_dst = out_ik_fp4 + static_cast<size_t>(o) * kIndexKeyBytes;
            const int g = tid - 32;
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s_ik[g * 32 + i]));
            const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 6e-38f) * (1.0f / 6.0f));
            const float   inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            ik_dst[64 + g] = sc_u8;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t lo = ds41_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 0] * inv_s, -6.0f), 6.0f));
                const uint32_t hi = ds41_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 1] * inv_s, -6.0f), 6.0f));
                ik_dst[g * 16 + i] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

/* Ratio=2 KV Compressor (L2, L8, L14):
 * Pairs consecutive tokens `(2o, 2o+1)` (or `(carry, 0)` for `o==0` when `has_carry != 0`)
 * from pre-projected `ckv_in = x_norm @ comp_wkv^T` & `cgate_in = x_norm @ comp_wgate^T` via
 * per-dim 2-way softmax, applies `RMSNorm(..., comp_norm, 1e-20f)`, optionally projects
 * indexer keys `ik = RMSNorm(latent @ idx_wk^T, idx_k_norm, 1e-20f)`, applies trailing-64
 * YaRN RoPE at `pos = (comp_start + o) * 2`, and writes BF16 and/or compact FP4 KV & IK.
 * Grid: dim3(n_out), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_compress_ratio2(
    const __nv_bfloat16* __restrict__ ckv_in,       /* [M, 512] */
    const __nv_bfloat16* __restrict__ cgate_in,     /* [M, 512] */
    const float*         __restrict__ carry_ckv,    /* nullable [512] F32 (if has_carry != 0) */
    const float*         __restrict__ carry_cgate,  /* nullable [512] F32 (if has_carry != 0) */
    const __nv_bfloat16* __restrict__ comp_norm,    /* [512] */
    const __nv_bfloat16* __restrict__ idx_wk,       /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,   /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,/* [32] */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* nullable [n_out, 512] */
    uint8_t*             __restrict__ out_kv_fp4,   /* nullable [n_out, 288] */
    __nv_bfloat16*       __restrict__ out_ik_bf16,  /* nullable [n_out, 128] */
    uint8_t*             __restrict__ out_ik_fp4,   /* nullable [n_out, 68] */
    int comp_start, int has_carry, int n_out)
{
    DS41_PDL_ENTRY();
    const int o = static_cast<int>(blockIdx.x);
    if (o >= n_out) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_kv[kHeadDim];
    __shared__ float s_ik[kIndexHeadDim];
    __shared__ float s_w[8];

    float sq = 0.0f;
    for (int d = tid; d < kHeadDim; d += 256) {
        float ka, sa, kb, sb;
        if (has_carry != 0 && o == 0) {
            ka = carry_ckv[d];
            sa = carry_cgate[d];
            kb = __bfloat162float(ckv_in[d]);
            sb = __bfloat162float(cgate_in[d]);
        } else {
            const int ma = (has_carry != 0) ? (2 * o - 1) : (2 * o);
            const int mb = ma + 1;
            ka = __bfloat162float(ckv_in[static_cast<size_t>(ma) * kHeadDim + d]);
            sa = __bfloat162float(cgate_in[static_cast<size_t>(ma) * kHeadDim + d]);
            kb = __bfloat162float(ckv_in[static_cast<size_t>(mb) * kHeadDim + d]);
            sb = __bfloat162float(cgate_in[static_cast<size_t>(mb) * kHeadDim + d]);
        }
        const float mx  = fmaxf(sa, sb);
        const float ea  = expf(sa - mx);
        const float eb  = expf(sb - mx);
        const float inv = 1.0f / (ea + eb);
        const float pooled = __bfloat162float(__float2bfloat16((ka * ea + kb * eb) * inv));
        s_kv[d] = pooled;
        sq = fmaf(pooled, pooled, sq);
    }

    const int rope_pos = (comp_start + o) * 2;
    ds41_kv_compress_finalize_cta(
        s_kv, s_ik, s_w, sq, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
        out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4,
        o, rope_pos, tid, warp, lane);
    DS41_PDL_TAIL();
}

/* Ratio=1 KV Compressor (L20):
 * Applies `RMSNorm(ckv_in, comp_norm, 1e-20f)`, optionally projects indexer keys
 * `ik = RMSNorm(latent @ idx_wk^T, idx_k_norm, 1e-20f)`, applies trailing-64 YaRN RoPE
 * at `pos = comp_start + o`, and writes BF16 and/or compact FP4 KV & IK.
 * Grid: dim3(n_out), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_compress_ratio1(
    const __nv_bfloat16* __restrict__ ckv_in,       /* [n_out, 512] */
    const __nv_bfloat16* __restrict__ comp_norm,    /* [512] */
    const __nv_bfloat16* __restrict__ idx_wk,       /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,   /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,/* [32] */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* nullable [n_out, 512] */
    uint8_t*             __restrict__ out_kv_fp4,   /* nullable [n_out, 288] */
    __nv_bfloat16*       __restrict__ out_ik_bf16,  /* nullable [n_out, 128] */
    uint8_t*             __restrict__ out_ik_fp4,   /* nullable [n_out, 68] */
    int comp_start, int n_out)
{
    DS41_PDL_ENTRY();
    const int o = static_cast<int>(blockIdx.x);
    if (o >= n_out) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_kv[kHeadDim];
    __shared__ float s_ik[kIndexHeadDim];
    __shared__ float s_w[8];

    const __nv_bfloat16* src = ckv_in + static_cast<size_t>(o) * kHeadDim;
    float sq = 0.0f;
    for (int d = tid; d < kHeadDim; d += 256) {
        const float v = __bfloat162float(src[d]);
        s_kv[d] = v;
        sq = fmaf(v, v, sq);
    }

    const int rope_pos = comp_start + o;
    ds41_kv_compress_finalize_cta(
        s_kv, s_ik, s_w, sq, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
        out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4,
        o, rope_pos, tid, warp, lane);
    DS41_PDL_TAIL();
}

/* Lightweight BF16 projection helper `Y [M, N] = X [M, K] @ W [N, K]^T` for small control
 * projections (`comp_wkv [512,5120]`, `comp_wgate [512,5120]`, `idx_weights_proj [32,5120]`).
 * Grid: dim3((N + 7) / 8, M), Block: 256 (1 warp per output row). */
__global__ __launch_bounds__(256, 4) void k_ds41_bf16_proj(
    const __nv_bfloat16* __restrict__ x, /* [M, K] */
    const __nv_bfloat16* __restrict__ w, /* [N, K] */
    __nv_bfloat16*       __restrict__ y, /* [M, N] */
    int M, int N, int K)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (m >= M || r >= N) return;

    const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K;
    const __nv_bfloat16* wr = w + static_cast<size_t>(r) * K;
    float acc = 0.0f;
    if ((K & 7) == 0) {
        const int K8 = K >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xm);
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        for (int i = lane; i < K8; i += 32) {
            const uint4 xv = __ldg(x4 + i);
            const uint4 wv = ds41_ld_stream_u4(w4 + i);
            acc = fmaf(__uint_as_float(xv.x << 16),         __uint_as_float(wv.x << 16),         acc);
            acc = fmaf(__uint_as_float(xv.x & 0xffff0000u), __uint_as_float(wv.x & 0xffff0000u), acc);
            acc = fmaf(__uint_as_float(xv.y << 16),         __uint_as_float(wv.y << 16),         acc);
            acc = fmaf(__uint_as_float(xv.y & 0xffff0000u), __uint_as_float(wv.y & 0xffff0000u), acc);
            acc = fmaf(__uint_as_float(xv.z << 16),         __uint_as_float(wv.z << 16),         acc);
            acc = fmaf(__uint_as_float(xv.z & 0xffff0000u), __uint_as_float(wv.z & 0xffff0000u), acc);
            acc = fmaf(__uint_as_float(xv.w << 16),         __uint_as_float(wv.w << 16),         acc);
            acc = fmaf(__uint_as_float(xv.w & 0xffff0000u), __uint_as_float(wv.w & 0xffff0000u), acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__bfloat162float(__ldg(xm + k)), __bfloat162float(__ldg(wr + k)), acc);
        }
    }
    acc = ds41_warp_sum_f32(acc);
    if (lane == 0) {
        y[static_cast<size_t>(m) * N + r] = __float2bfloat16(acc);
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2b. CSA2 / DSA Sparse Indexer: Top-512 + Optional L20 8-Entry Block Pre-Filter
 * ============================================================================ */

__device__ __forceinline__ bool ds41_score_better(float sa, int32_t ia, float sb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (sa > sb) || (sa == sb && ia < ib);
}

/* Parallel in-SMEM descending bitonic sort on `(s_sc, s_id)` of length `N_POW2` */
template <int N_POW2, int NTHREADS>
__device__ __forceinline__ void ds41_smem_bitonic_sort_desc(
    float* s_sc, int32_t* s_id, int tid)
{
    constexpr int PAIRS_PER_T = (N_POW2 / 2) / NTHREADS;
    for (int k = 2; k <= N_POW2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int p = 0; p < PAIRS_PER_T; ++p) {
                const int idx = tid + p * NTHREADS;
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) + lo;
                const int ixj = i + j;
                const bool desc = ((i & k) == 0);
                const float   sa = s_sc[i],   sb = s_sc[ixj];
                const int32_t ia = s_id[i],   ib = s_id[ixj];
                const bool a_better = ds41_score_better(sa, ia, sb, ib);
                if (desc ? (!a_better) : a_better) {
                    s_sc[i]   = sb; s_id[i]   = ib;
                    s_sc[ixj] = sa; s_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

/* Parallel in-SMEM ascending index bitonic sort (maps -1 sentinel -> UINT32_MAX at tail) */
template <int N_POW2, int NTHREADS>
__device__ __forceinline__ void ds41_smem_bitonic_sort_idx_asc(int32_t* s_id, int tid) {
    constexpr int PAIRS_PER_T = (N_POW2 / 2) / NTHREADS;
    for (int k = 2; k <= N_POW2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int p = 0; p < PAIRS_PER_T; ++p) {
                const int idx = tid + p * NTHREADS;
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) + lo;
                const int ixj = i + j;
                const bool asc = ((i & k) == 0);
                const int32_t  ia = s_id[i], ib = s_id[ixj];
                const uint32_t ua = (ia < 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(ia);
                const uint32_t ub = (ib < 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(ib);
                if (asc ? (ua > ub) : (ua < ub)) {
                    s_id[i]   = ib;
                    s_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

/* Warp-cooperative score of ONE compressed indexer key `c`:
 *   score(q, c) = sum_{h=0..31} ReLU(dot(iq[h, 0..127], ik[c, 0..127])) * (iw[h] / 64.0f)
 * Supports BOTH BF16 `ik_bf16 [c_len, 128]` and compact FP4 `ik_fp4 [c_len, 68]`.
 * 32 lanes = 4 head-groups (`hg = lane >> 3`) x 8 dim-lanes (`t8 = lane & 7`, 16 dims/lane).
 * Returns exact score on lane 0 (all lanes hold valid sum on `t8 == 0` after head-group reduce). */
__device__ __forceinline__ float ds41_warp_score_one_ik(
    const __nv_bfloat16 (*s_iq)[136],   /* [32][136] padded BF16 in SMEM */
    const float*         s_iw,          /* [32] pre-scaled by 1/64 in SMEM */
    const __nv_bfloat16* __restrict__ ik_bf16,
    const uint8_t*       __restrict__ ik_fp4,
    int c, int lane)
{
    const int hg = lane >> 3;           /* 0..3 (4 heads in parallel) */
    const int t8 = lane & 7;            /* 0..7 (16 dims each = 128 dims) */

    /* Load 16 key elements for this lane's slice [t8*16 .. t8*16+15] */
    uint4 k_u0, k_u1;
    if (ik_bf16 != nullptr) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            ik_bf16 + static_cast<size_t>(c) * kIndexHeadDim) + t8 * 2;
        k_u0 = __ldg(kp + 0);
        k_u1 = __ldg(kp + 1);
    } else {
        const uint8_t* ep = ik_fp4 + static_cast<size_t>(c) * kIndexKeyBytes;
        const int grp32 = t8 >> 1;      /* 0..3 (block of 32 dims) */
        const float sc  = ds41_ue8m0_to_f32(__ldg(ep + 64 + grp32));
        const uint32_t* ep32 = reinterpret_cast<const uint32_t*>(ep + t8 * 8);
        const uint32_t w0 = __ldg(ep32 + 0);
        const uint32_t w1 = __ldg(ep32 + 1);
        k_u0.x = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode( w0        & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w0 >>  4) & 0xFu) * sc));
        k_u0.y = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w0 >>  8) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w0 >> 12) & 0xFu) * sc));
        k_u0.z = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w0 >> 16) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w0 >> 20) & 0xFu) * sc));
        k_u0.w = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w0 >> 24) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w0 >> 28) & 0xFu) * sc));
        k_u1.x = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode( w1        & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w1 >>  4) & 0xFu) * sc));
        k_u1.y = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w1 >>  8) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w1 >> 12) & 0xFu) * sc));
        k_u1.z = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w1 >> 16) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w1 >> 20) & 0xFu) * sc));
        k_u1.w = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w1 >> 24) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w1 >> 28) & 0xFu) * sc));
    }

    float total = 0.0f;
    #pragma unroll
    for (int hb = 0; hb < kIndexHeads; hb += 4) {
        const int h = hb + hg;
        const uint4* qp = reinterpret_cast<const uint4*>(&s_iq[h][t8 * 16]);
        const uint4 q0 = qp[0];
        const uint4 q1 = qp[1];

        float d = 0.0f;
        d = fmaf(__uint_as_float(q0.x << 16),         __uint_as_float(k_u0.x << 16),         d);
        d = fmaf(__uint_as_float(q0.x & 0xffff0000u), __uint_as_float(k_u0.x & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q0.y << 16),         __uint_as_float(k_u0.y << 16),         d);
        d = fmaf(__uint_as_float(q0.y & 0xffff0000u), __uint_as_float(k_u0.y & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q0.z << 16),         __uint_as_float(k_u0.z << 16),         d);
        d = fmaf(__uint_as_float(q0.z & 0xffff0000u), __uint_as_float(k_u0.z & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q0.w << 16),         __uint_as_float(k_u0.w << 16),         d);
        d = fmaf(__uint_as_float(q0.w & 0xffff0000u), __uint_as_float(k_u0.w & 0xffff0000u), d);

        d = fmaf(__uint_as_float(q1.x << 16),         __uint_as_float(k_u1.x << 16),         d);
        d = fmaf(__uint_as_float(q1.x & 0xffff0000u), __uint_as_float(k_u1.x & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q1.y << 16),         __uint_as_float(k_u1.y << 16),         d);
        d = fmaf(__uint_as_float(q1.y & 0xffff0000u), __uint_as_float(k_u1.y & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q1.z << 16),         __uint_as_float(k_u1.z << 16),         d);
        d = fmaf(__uint_as_float(q1.z & 0xffff0000u), __uint_as_float(k_u1.z & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q1.w << 16),         __uint_as_float(k_u1.w << 16),         d);
        d = fmaf(__uint_as_float(q1.w & 0xffff0000u), __uint_as_float(k_u1.w & 0xffff0000u), d);

        /* Reduce dot across 8 lanes (t8 = 0..7) */
        d += __shfl_xor_sync(0xffffffffu, d, 4);
        d += __shfl_xor_sync(0xffffffffu, d, 2);
        d += __shfl_xor_sync(0xffffffffu, d, 1);

        if (t8 == 0) {
            total = fmaf(fmaxf(d, 0.0f), s_iw[h], total);
        }
    }

    /* Sum across 4 head-groups (lanes 0, 8, 16, 24) */
    total += __shfl_xor_sync(0xffffffffu, total, 16);
    total += __shfl_xor_sync(0xffffffffu, total, 8);
    return total;
}

/* Layer-20 8-entry block candidate pre-filter (used when `c_len > 16384`):
 * Scores each 8-entry block `b` by `max_{k in 0..7, 8b+k < valid_len} score(q, 8b+k)`
 * and writes the exact Top-2048 block IDs (ascending) to `out_cand_blocks [M, 2048]`
 * and valid count to `out_cand_counts [M]`. Grid: dim3(M), Block: 256. */
__global__ __launch_bounds__(256, 2) void k_ds41_csa2_l20_cand_blocks(
    const __nv_bfloat16* __restrict__ iq,              /* [M, 32, 128] */
    const __nv_bfloat16* __restrict__ iw,              /* [M, 32] */
    const __nv_bfloat16* __restrict__ ik_bf16,         /* nullable [c_len_max, 128] */
    const uint8_t*       __restrict__ ik_fp4,          /* nullable [c_len_max, 68] */
    const int32_t*       __restrict__ d_pos,           /* nullable [M] */
    int32_t*             __restrict__ out_cand_blocks, /* [M, 2048] */
    int32_t*             __restrict__ out_cand_counts, /* [M] */
    int start_pos, int M, int c_len_max)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_pos     = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);
    const int valid_len = min(c_len_max, max(0, q_pos + 1));
    const int n_blocks  = (valid_len + kCandidateBlockSize - 1) / kCandidateBlockSize;

    int32_t* dst_blk = out_cand_blocks + static_cast<size_t>(m) * kCandidateTopKBlocks;
    if (n_blocks <= kCandidateTopKBlocks) {
        for (int i = tid; i < kCandidateTopKBlocks; i += 256) {
            dst_blk[i] = (i < n_blocks) ? i : -1;
        }
        if (tid == 0 && out_cand_counts != nullptr) out_cand_counts[m] = n_blocks;
        DS41_PDL_TAIL();
        return;
    }

    __shared__ alignas(16) __nv_bfloat16 s_iq[kIndexHeads][136];       /*  8,704 B */
    __shared__ float                     s_iw[kIndexHeads];            /*    128 B */
    __shared__ float                     s_cand_sc[4096];              /* 16,384 B */
    __shared__ int32_t                   s_cand_id[4096];              /* 16,384 B */
    __shared__ float                     s_tile_sc[32];                /*    128 B */
    __shared__ int32_t                   s_tile_id[32];                /*    128 B */
    __shared__ int                       s_cnt;
    __shared__ float                     s_tau;
    __shared__ int32_t                   s_tau_id;

    /* Load iq[m] & iw[m] * (1/64) into SMEM */
    const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIndexHeads * kIndexHeadDim);
    for (int idx = tid; idx < kIndexHeads * 16; idx += 256) {
        const int h  = idx >> 4;
        const int c8 = idx & 15;
        *reinterpret_cast<uint4*>(&s_iq[h][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(iq_m + h * kIndexHeadDim) + c8);
    }
    if (tid < kIndexHeads) {
        s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIndexHeads + tid)) * kIndexWeightScale;
    }
    if (tid == 0) {
        s_cnt    = 0;
        s_tau    = -3.4e38f;
        s_tau_id = -1;
    }
    __syncthreads();

    auto compact_4096 = [&]() {
        const int cur = s_cnt;
        for (int i = tid; i < 4096; i += 256) {
            if (i >= cur) {
                s_cand_sc[i] = -3.4e38f;
                s_cand_id[i] = -1;
            }
        }
        __syncthreads();
        ds41_smem_bitonic_sort_desc<4096, 256>(s_cand_sc, s_cand_id, tid);
        if (tid == 0) {
            s_cnt = min(cur, kCandidateTopKBlocks);
            if (s_cnt >= kCandidateTopKBlocks) {
                s_tau    = s_cand_sc[kCandidateTopKBlocks - 1];
                s_tau_id = s_cand_id[kCandidateTopKBlocks - 1];
            }
        }
        __syncthreads();
    };

    /* Process 32 blocks per outer tile (8 warps x 4 blocks/warp) */
    for (int b0 = 0; b0 < n_blocks; b0 += 32) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int slot = st * 8 + warp;
            const int b    = b0 + slot;
            if (b < n_blocks) {
                const int c_base = b * kCandidateBlockSize;
                float bmax = -3.4e38f;
                for (int k = 0; k < kCandidateBlockSize; ++k) {
                    const int c = c_base + k;
                    if (c >= valid_len) break;
                    const float sc = ds41_warp_score_one_ik(s_iq, s_iw, ik_bf16, ik_fp4, c, lane);
                    if (lane == 0) bmax = fmaxf(bmax, sc);
                }
                if (lane == 0) {
                    s_tile_sc[slot] = bmax;
                    s_tile_id[slot] = b;
                }
            } else if (lane == 0) {
                s_tile_sc[slot] = -3.4e38f;
                s_tile_id[slot] = -1;
            }
        }
        __syncthreads();

        if (warp == 0) {
            const int32_t bid = s_tile_id[lane];
            const float   bsc = s_tile_sc[lane];
            const bool cold = (s_tau_id < 0);
            const bool take = (bid >= 0) && (cold || ds41_score_better(bsc, bid, s_tau, s_tau_id));
            const uint32_t mask = __ballot_sync(0xffffffffu, take);
            const int base = s_cnt;
            if (take) {
                const int pos = base + __popc(mask & ((1u << lane) - 1u));
                if (pos < 4096) {
                    s_cand_sc[pos] = bsc;
                    s_cand_id[pos] = bid;
                }
            }
            if (lane == 0) s_cnt = min(base + __popc(mask), 4096);
        }
        __syncthreads();

        if (s_cnt >= 4064 || (s_tau_id < 0 && s_cnt >= kCandidateTopKBlocks)) {
            compact_4096();
        }
    }

    compact_4096();
    const int final_cnt = s_cnt;
    for (int i = tid; i < kCandidateTopKBlocks; i += 256) {
        if (i >= final_cnt) s_cand_id[i] = -1;
    }
    __syncthreads();
    ds41_smem_bitonic_sort_idx_asc<kCandidateTopKBlocks, 256>(s_cand_id, tid);
    for (int i = tid; i < kCandidateTopKBlocks; i += 256) {
        dst_blk[i] = s_cand_id[i];
    }
    if (tid == 0 && out_cand_counts != nullptr) {
        out_cand_counts[m] = final_cnt;
    }
    DS41_PDL_TAIL();
}

/* CSA2 / DSA Sparse Indexer Top-512 Selector:
 * Scores compressed entries `c < min(c_len_max, (pos + 1) / ratio)` via:
 *   score(q, c) = sum_{h=0..31} ReLU(dot(iq[h], ik[c])) * (iw[h] * (1.0f / 64.0f))
 * Supports:
 *   - Both BF16 `ik_bf16 [c_len_max, 128]` and compact FP4 `ik_fp4 [c_len_max, 68]`
 *   - Optional L20 8-entry block candidate pre-filter (`cand_blocks [M, cand_stride]`,
 *     `cand_counts [M]`) when `valid_len > 16384` (or whenever `cand_blocks != nullptr`)
 *   - Canonical ascending Top-512 output `topk_idx [M, 512]` (with `-1` padding if `valid_len < 512`).
 * Grid: dim3(M), Block: 256. */
__global__ __launch_bounds__(256, 2) void k_ds41_csa2_score_topk512(
    const __nv_bfloat16* __restrict__ iq,           /* [M, 32, 128] */
    const __nv_bfloat16* __restrict__ iw,           /* [M, 32] */
    const __nv_bfloat16* __restrict__ ik_bf16,      /* nullable [c_len_max, 128] */
    const uint8_t*       __restrict__ ik_fp4,       /* nullable [c_len_max, 68] */
    const int32_t*       __restrict__ d_pos,        /* nullable [M]; if null uses start_pos + m */
    const int32_t*       __restrict__ cand_blocks,  /* nullable [M, cand_stride] L20 block IDs */
    const int32_t*       __restrict__ cand_counts,  /* nullable [M] valid candidate blocks */
    int32_t*             __restrict__ topk_idx,     /* [M, 512] output */
    int start_pos, int M, int ratio, int c_len_max,
    int cand_stride = kCandidateTopKBlocks)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_pos     = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);
    const int safe_rat  = (ratio > 0) ? ratio : 1;
    const int valid_len = min(c_len_max, max(0, (q_pos + 1) / safe_rat));
    int32_t* dst = topk_idx + static_cast<size_t>(m) * kIndexTopK;

    /* Fast path: every valid compressed entry enters Top-512 unconditionally */
    if (valid_len <= kIndexTopK) {
        for (int i = tid; i < kIndexTopK; i += 256) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        DS41_PDL_TAIL();
        return;
    }

    __shared__ alignas(16) __nv_bfloat16 s_iq[kIndexHeads][136]; /* 8,704 B */
    __shared__ float                     s_iw[kIndexHeads];      /*   128 B */
    __shared__ float                     s_cand_sc[1024];        /* 4,096 B */
    __shared__ int32_t                   s_cand_id[1024];        /* 4,096 B */
    __shared__ float                     s_tile_sc[64];          /*   256 B */
    __shared__ int32_t                   s_tile_id[64];          /*   256 B */
    __shared__ int                       s_cnt;
    __shared__ float                     s_tau;
    __shared__ int32_t                   s_tau_id;

    const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIndexHeads * kIndexHeadDim);
    for (int idx = tid; idx < kIndexHeads * 16; idx += 256) {
        const int h  = idx >> 4;
        const int c8 = idx & 15;
        *reinterpret_cast<uint4*>(&s_iq[h][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(iq_m + h * kIndexHeadDim) + c8);
    }
    if (tid < kIndexHeads) {
        s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIndexHeads + tid)) * kIndexWeightScale;
    }
    if (tid == 0) {
        s_cnt    = 0;
        s_tau    = -3.4e38f;
        s_tau_id = -1;
    }
    __syncthreads();

    auto compact_1024 = [&]() {
        const int cur = s_cnt;
        for (int i = tid; i < 1024; i += 256) {
            if (i >= cur) {
                s_cand_sc[i] = -3.4e38f;
                s_cand_id[i] = -1;
            }
        }
        __syncthreads();
        ds41_smem_bitonic_sort_desc<1024, 256>(s_cand_sc, s_cand_id, tid);
        if (tid == 0) {
            s_cnt = min(cur, kIndexTopK);
            if (s_cnt >= kIndexTopK) {
                s_tau    = s_cand_sc[kIndexTopK - 1];
                s_tau_id = s_cand_id[kIndexTopK - 1];
            }
        }
        __syncthreads();
    };

    auto absorb_tile64 = [&]() {
        if (warp == 0) {
            int base = s_cnt;
            const bool cold = (s_tau_id < 0);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int     slot = half * 32 + lane;
                const int32_t cid  = s_tile_id[slot];
                const float   csc  = s_tile_sc[slot];
                const bool    take = (cid >= 0) && (cold || ds41_score_better(csc, cid, s_tau, s_tau_id));
                const uint32_t msk = __ballot_sync(0xffffffffu, take);
                if (take) {
                    const int pos = base + __popc(msk & ((1u << lane) - 1u));
                    if (pos < 1024) {
                        s_cand_sc[pos] = csc;
                        s_cand_id[pos] = cid;
                    }
                }
                base += __popc(msk);
            }
            if (lane == 0) s_cnt = min(base, 1024);
        }
        __syncthreads();
        if (s_cnt >= 960 || (s_tau_id < 0 && s_cnt >= kIndexTopK)) {
            compact_1024();
        }
    };

    const bool use_cands = (cand_blocks != nullptr && cand_counts != nullptr && valid_len > kCandidateThreshold);
    const int n_cb = use_cands ? cand_counts[m] : 0;
    const int32_t* cb_m = use_cands ? (cand_blocks + static_cast<size_t>(m) * cand_stride) : nullptr;
    const int n_tiles = use_cands ? ((n_cb + 7) >> 3) : ((valid_len + 63) >> 6);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int32_t blk = use_cands
            ? ((tile * 8 + warp < n_cb) ? __ldg(cb_m + tile * 8 + warp) : -1)
            : -1;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int slot = use_cands ? (warp * 8 + k) : (k * 8 + warp);
            const int c    = use_cands
                ? ((blk >= 0) ? (blk * kCandidateBlockSize + k) : -1)
                : (tile * 64 + slot);
            if (c >= 0 && c < valid_len) {
                const float sc = ds41_warp_score_one_ik(s_iq, s_iw, ik_bf16, ik_fp4, c, lane);
                if (lane == 0) {
                    s_tile_sc[slot] = sc;
                    s_tile_id[slot] = c;
                }
            } else if (lane == 0) {
                s_tile_sc[slot] = -3.4e38f;
                s_tile_id[slot] = -1;
            }
        }
        __syncthreads();
        absorb_tile64();
    }

    /* Final Top-512 compaction + canonical ascending ID sort */
    compact_1024();
    const int final_cnt = s_cnt;
    for (int i = tid; i < kIndexTopK; i += 256) {
        if (i >= final_cnt) s_cand_id[i] = -1;
    }
    __syncthreads();
    ds41_smem_bitonic_sort_idx_asc<kIndexTopK, 256>(s_cand_id, tid);
    for (int i = tid; i < kIndexTopK; i += 256) {
        dst[i] = s_cand_id[i];
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2c. SWA-128 Ring Commit & Single-Latent K=V Joint SWA-128 + Top-512 SDPA + InvRoPE
 * ============================================================================ */

/* Commit `kv_win [M, 512]` into circular SWA-128 ring buffer `swa_ring [128, 512]`.
 * Grid: dim3(M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_commit_swa_ring(
    const __nv_bfloat16* __restrict__ kv_win,   /* [M, 512] */
    __nv_bfloat16*       __restrict__ swa_ring, /* [128, 512] */
    const int32_t*       __restrict__ d_pos,    /* nullable [M] */
    int start_pos, int M)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    /* When committing >128 sequential tokens into a 128-slot ring, only the final 128 survive (0 race!). */
    if (d_pos == nullptr && m < M - kSwaWindow) {
        DS41_PDL_TAIL();
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int pos  = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);
    const int slot = pos & (kSwaWindow - 1);
    const __nv_bfloat16* src = kv_win   + static_cast<size_t>(m)    * kHeadDim;
    __nv_bfloat16*       dst = swa_ring + static_cast<size_t>(slot) * kHeadDim;
    dst[tid]       = src[tid];
    dst[tid + 256] = src[tid + 256];
    DS41_PDL_TAIL();
}

/* Single-latent K=V Joint SWA-128 + Compressed Top-512 Attention with virtual zero-V sink
 * and fused inverse trailing-64 RoPE (-sin) on `o[h, 448..511]`:
 *   - `sm_scale = rsqrtf(512.0f)`
 *   - Online softmax initialized with `m_max = attn_sink[h], l_sum = 1.0f, o_acc = 0`
 *   - Attends over SWA-128 window `[max(0, q_pos - 127) .. q_pos]` (linear or ring-128)
 *     AND up to 512 compressed entries `topk_idx[m, 0..511]` (BF16 or compact 288B FP4)
 *   - Applies inverse trailing-64 RoPE (`-sin`) at `q_pos` when `inv_freq != nullptr`.
 * Grid: dim3(H_loc, M), Block: 256 (1 CTA per (m, h); each thread owns 2 output dims -> 0 spills). */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_joint_swa_comp_sdpa(
    const __nv_bfloat16* __restrict__ q,            /* [M, H_loc, 512] */
    const __nv_bfloat16* __restrict__ kv_swa,       /* [seq_len, 512] or [128, 512] if swa_is_ring */
    const __nv_bfloat16* __restrict__ comp_kv_bf16, /* nullable [c_len_max, 512] BF16 */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [c_len_max, 288] FP4 E2M1+E4M3 */
    const int32_t*       __restrict__ topk_idx,     /* nullable [M, 512] */
    const float*         __restrict__ attn_sink,    /* [H_loc] F32 */
    const float*         __restrict__ inv_freq,     /* nullable [32] F32 (non-null => fused InvRoPE!) */
    const int32_t*       __restrict__ d_pos,        /* nullable [M]; if null uses start_pos + m */
    __nv_bfloat16*       __restrict__ out,          /* [M, H_loc, 512] */
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0,
    const __nv_bfloat16* __restrict__ kv_swa_cur = nullptr)
{
    DS41_PDL_ENTRY();
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (h >= H_loc || m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_pos = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);
    const float sm_scale = rsqrtf(static_cast<float>(kHeadDim));

    constexpr int BK = 16;
    __shared__ alignas(16) __nv_bfloat16 s_k[BK][kHeadDim]; /* 16,384 B */
    __shared__ float                     s_wsum[BK][8];     /*    512 B */
    __shared__ float                     s_w[BK];           /*     64 B */
    __shared__ uint8_t                   s_valid[BK];       /*     16 B */
    __shared__ float                     s_alpha;
    __shared__ float                     s_mmax;
    __shared__ float                     s_lsum;

    /* Load Q[m, h] permanently into 2 registers per thread */
    const __nv_bfloat16* q_mh = q + (static_cast<size_t>(m) * H_loc + h) * kHeadDim;
    const float q0 = __bfloat162float(__ldg(q_mh + tid));
    const float q1 = __bfloat162float(__ldg(q_mh + tid + 256));

    /* Initialize virtual zero-V attention sink */
    float o0 = 0.0f;
    float o1 = 0.0f;
    if (tid == 0) {
        s_mmax = attn_sink[h];
        s_lsum = 1.0f;
    }
    __syncthreads();

    /* Process one tile of BK=16 keys staged in `s_k[0..15][0..511]` */
    auto process_tile16 = [&]() {
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            if (s_valid[k] != 0u) {
                const float k0 = __bfloat162float(s_k[k][tid]);
                const float k1 = __bfloat162float(s_k[k][tid + 256]);
                const float p  = ds41_warp_sum_f32(fmaf(q0, k0, q1 * k1));
                if (lane == 0) s_wsum[k][warp] = p;
            }
        }
        __syncthreads();

        /* Warp 0 reduces 8 warps/key + computes 16-key online softmax in parallel */
        if (warp == 0) {
            float sc = -3.4e38f;
            const bool vld = (lane < BK) && (s_valid[lane] != 0u);
            if (vld) {
                const float dot =
                    ((s_wsum[lane][0] + s_wsum[lane][1]) + (s_wsum[lane][2] + s_wsum[lane][3])) +
                    ((s_wsum[lane][4] + s_wsum[lane][5]) + (s_wsum[lane][6] + s_wsum[lane][7]));
                sc = dot * sm_scale;
            }
            const float prev_max = s_mmax;
            float nm = fmaxf(prev_max, sc);
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 8));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));

            const float w = vld ? expf(sc - nm) : 0.0f;
            if (lane < BK) s_w[lane] = w;
            float se = (lane < BK) ? w : 0.0f;
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            se += __shfl_xor_sync(0xffffffffu, se, 2);
            se += __shfl_xor_sync(0xffffffffu, se, 1);
            if (lane == 0) {
                const float al = expf(prev_max - nm);
                s_alpha = al;
                s_mmax  = nm;
                s_lsum  = fmaf(s_lsum, al, se);
            }
        }
        __syncthreads();

        const float al = s_alpha;
        o0 *= al;
        o1 *= al;
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            if (s_valid[k] != 0u) {
                const float wk = s_w[k];
                o0 = fmaf(wk, __bfloat162float(s_k[k][tid]),       o0);
                o1 = fmaf(wk, __bfloat162float(s_k[k][tid + 256]), o1);
            }
        }
        __syncthreads();
    };

    /* 1. SWA-128 window [max(0, q_pos - 127) .. q_pos] */
    if (kv_swa != nullptr && q_pos >= 0) {
        const int win_lo  = max(0, q_pos - kSwaWindow + 1);
        const int win_cnt = q_pos - win_lo + 1;
        for (int wb = 0; wb < win_cnt; wb += BK) {
            if (tid < BK) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                if (wb + k < win_cnt) {
                    const int kp  = win_lo + wb + k;
                    const __nv_bfloat16* src =
                        (kv_swa_cur != nullptr && kp >= start_pos && kp < start_pos + M)
                            ? (kv_swa_cur + static_cast<size_t>(kp - start_pos) * kHeadDim)
                            : (kv_swa + static_cast<size_t>((swa_is_ring != 0) ? (kp & (kSwaWindow - 1)) : kp) * kHeadDim);
                    s_k[k][tid]       = __ldg(src + tid);
                    s_k[k][tid + 256] = __ldg(src + tid + 256);
                }
            }
            __syncthreads();
            process_tile16();
        }
    }

    /* 2. Top-512 compressed entries (BF16 or compact 288B FP4 E2M1 + FP8 E4M3) */
    const bool has_comp = (ratio > 0 && topk_idx != nullptr &&
                           (comp_kv_bf16 != nullptr || comp_kv_fp4 != nullptr));
    if (has_comp) {
        const int valid_comp = min(c_len_max, max(0, (q_pos + 1) / ratio));
        const int32_t* tlist = topk_idx + static_cast<size_t>(m) * kIndexTopK;
        if (valid_comp > 0) {
            for (int tb = 0; tb < kIndexTopK; tb += BK) {
                bool any_v = false;
                if (comp_kv_bf16 != nullptr) {
                    #pragma unroll
                    for (int k = 0; k < BK; ++k) {
                        const int32_t cidx = __ldg(tlist + tb + k);
                        const bool ok = (cidx >= 0 && cidx < valid_comp);
                        if (tid == 0) s_valid[k] = ok ? 1u : 0u;
                        any_v = any_v || ok;
                        if (ok) {
                            const __nv_bfloat16* src = comp_kv_bf16 + static_cast<size_t>(cidx) * kHeadDim;
                            s_k[k][tid]       = __ldg(src + tid);
                            s_k[k][tid + 256] = __ldg(src + tid + 256);
                        }
                    }
                } else {
                    /* Each of 8 warps unpacks 2 FP4-288B keys; 32 lanes = 32 groups x 16 elems */
                    #pragma unroll
                    for (int ki = 0; ki < 2; ++ki) {
                        const int k = warp * 2 + ki;
                        const int32_t cidx = __ldg(tlist + tb + k);
                        const bool ok = (cidx >= 0 && cidx < valid_comp);
                        if (lane == 0) s_valid[k] = ok ? 1u : 0u;
                        if (ok) {
                            const uint8_t* ep = comp_kv_fp4 + static_cast<size_t>(cidx) * kKvEntryBytes;
                            const float sc = ds41_fp8_e4m3_to_f32(__ldg(ep + 256 + lane));
                            const uint2 pk = __ldg(reinterpret_cast<const uint2*>(ep + lane * 8));
                            const uint32_t p0 = pk.x, p1 = pk.y;
                            const int d0 = lane * 16;
                            s_k[k][d0 +  0] = __float2bfloat16(ds41_e2m1_decode( p0        & 0xFu) * sc);
                            s_k[k][d0 +  1] = __float2bfloat16(ds41_e2m1_decode((p0 >>  4) & 0xFu) * sc);
                            s_k[k][d0 +  2] = __float2bfloat16(ds41_e2m1_decode((p0 >>  8) & 0xFu) * sc);
                            s_k[k][d0 +  3] = __float2bfloat16(ds41_e2m1_decode((p0 >> 12) & 0xFu) * sc);
                            s_k[k][d0 +  4] = __float2bfloat16(ds41_e2m1_decode((p0 >> 16) & 0xFu) * sc);
                            s_k[k][d0 +  5] = __float2bfloat16(ds41_e2m1_decode((p0 >> 20) & 0xFu) * sc);
                            s_k[k][d0 +  6] = __float2bfloat16(ds41_e2m1_decode((p0 >> 24) & 0xFu) * sc);
                            s_k[k][d0 +  7] = __float2bfloat16(ds41_e2m1_decode((p0 >> 28) & 0xFu) * sc);
                            s_k[k][d0 +  8] = __float2bfloat16(ds41_e2m1_decode( p1        & 0xFu) * sc);
                            s_k[k][d0 +  9] = __float2bfloat16(ds41_e2m1_decode((p1 >>  4) & 0xFu) * sc);
                            s_k[k][d0 + 10] = __float2bfloat16(ds41_e2m1_decode((p1 >>  8) & 0xFu) * sc);
                            s_k[k][d0 + 11] = __float2bfloat16(ds41_e2m1_decode((p1 >> 12) & 0xFu) * sc);
                            s_k[k][d0 + 12] = __float2bfloat16(ds41_e2m1_decode((p1 >> 16) & 0xFu) * sc);
                            s_k[k][d0 + 13] = __float2bfloat16(ds41_e2m1_decode((p1 >> 20) & 0xFu) * sc);
                            s_k[k][d0 + 14] = __float2bfloat16(ds41_e2m1_decode((p1 >> 24) & 0xFu) * sc);
                            s_k[k][d0 + 15] = __float2bfloat16(ds41_e2m1_decode((p1 >> 28) & 0xFu) * sc);
                        }
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int k = 0; k < BK; ++k) any_v = any_v || (s_valid[k] != 0u);
                }
                __syncthreads();
                if (any_v) {
                    process_tile16();
                }
            }
        }
    }

    /* 3. Normalize & apply fused INVERSE trailing-64 RoPE (-sin) on o[h, 448..511] */
    const float inv_sum = 1.0f / s_lsum;
    float* s_out = reinterpret_cast<float*>(&s_k[0][0]); /* reuse 2048 B of s_k */
    s_out[tid]       = o0 * inv_sum;
    s_out[tid + 256] = o1 * inv_sum;
    __syncthreads();

    if (inv_freq != nullptr && tid < kRopeHalfDim) {
        const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[tid]);
        double sd = 0.0, cd = 0.0;
        ds41_sincos_exact_nostack(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = -static_cast<float>(sd); /* inverse RoPE (-sin) */
        const int   j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
        const float a = s_out[j];
        const float b = s_out[j + 1];
        s_out[j]     = a * c - b * s;
        s_out[j + 1] = a * s + b * c;
    }
    __syncthreads();

    __nv_bfloat16* omh = out + (static_cast<size_t>(m) * H_loc + h) * kHeadDim;
    omh[tid]       = __float2bfloat16(s_out[tid]);
    omh[tid + 256] = __float2bfloat16(s_out[tid + 256]);
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2c-TC. BF16 Tensor Core (`mma.sync.aligned.m16n8k16`) FlashAttention MLA Prefill
 *        & Multi-CTA TC Split-KV MLA Decode (TP=1/2/4, SWA-128 + Top-512 BF16/FP4,
 *        Virtual Sink, Fused Exact InvRoPE, 0 Spills, 0 Stack, 40.75 KiB SMEM)
 * ============================================================================ */

static constexpr int kDs41SplitKvMax = 40;

__device__ __forceinline__ void ds41_tc_unpack_fp4_tile16_swz(
    const uint8_t* __restrict__ comp_kv_fp4,
    const int32_t* __restrict__ tlist,
    int tb, int valid_comp, int warp, int lane,
    __nv_bfloat16 s_kv[16][kHeadDim],
    uint8_t s_valid[16])
{
    /* Each of 8 warps unpacks 2 FP4-288B keys into XOR-swizzled s_kv[16][512] via STS.128! */
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int k = warp * 2 + ki;
        const int32_t cidx = __ldg(tlist + tb + k);
        const bool ok = (cidx >= 0 && cidx < valid_comp);
        if (lane == 0) s_valid[k] = ok ? 1u : 0u;
        if (ok) {
            const uint8_t* ep = comp_kv_fp4 + static_cast<size_t>(cidx) * kKvEntryBytes;
            const float sc = ds41_fp8_e4m3_to_f32(__ldg(ep + 256 + lane));
            const uint2 pk = __ldg(reinterpret_cast<const uint2*>(ep + lane * 8));
            const uint32_t p0 = pk.x, p1 = pk.y;
            const uint32_t w0 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode( p0        & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p0 >>  4) & 0xFu) * sc));
            const uint32_t w1 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p0 >>  8) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p0 >> 12) & 0xFu) * sc));
            const uint32_t w2 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p0 >> 16) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p0 >> 20) & 0xFu) * sc));
            const uint32_t w3 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p0 >> 24) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p0 >> 28) & 0xFu) * sc));
            const uint32_t w4 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode( p1        & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p1 >>  4) & 0xFu) * sc));
            const uint32_t w5 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p1 >>  8) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p1 >> 12) & 0xFu) * sc));
            const uint32_t w6 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p1 >> 16) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p1 >> 20) & 0xFu) * sc));
            const uint32_t w7 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p1 >> 24) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p1 >> 28) & 0xFu) * sc));
            const int c8_0 = ds41_swz512_c8(k, lane * 2 + 0);
            const int c8_1 = ds41_swz512_c8(k, lane * 2 + 1);
            *reinterpret_cast<uint4*>(&s_kv[k][c8_0 * 8]) = make_uint4(w0, w1, w2, w3);
            *reinterpret_cast<uint4*>(&s_kv[k][c8_1 * 8]) = make_uint4(w4, w5, w6, w7);
        }
    }
}

/* Shared TC tile step for BM=16 heads x BN=16 keys x D=512 across 8 warps (256 threads):
 *   Phase A: S[16,16] = Q[16,512] @ K[16,512]^T (each warp handles 64 K-dims = 4 MMA steps)
 *   Phase B: 16-head online softmax (1 half-warp per head, exact NaN-safe guard)
 *   Phase C: O[16,512] = alpha * O + P[16,16] @ V[16,512] (each warp owns 64 output cols = 8 MMA tiles) */
__device__ __forceinline__ void ds41_tc_sdpa_step16(
    const __nv_bfloat16 s_q[16][kHeadDim],
    const __nv_bfloat16 s_kv[16][kHeadDim],
    float               s_s_part[8][16][16],
    __nv_bfloat16       s_p[16][16],
    float               s_m[16],
    float               s_l[16],
    float               s_alpha[16],
    const uint8_t       s_valid[16],
    float               o_acc[8][4],
    float               sm_scale,
    int tid, int warp, int lane)
{
    /* Phase A: Q[16,64] @ K[16,64]^T per warp -> s_s_part[warp][16][16] */
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const int q_row  = lane & 15;
    const int k_row0 = lane & 7;
    const int k_row1 = 8 + k_row0;
    const int c8_base = warp * 8;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int c8_lo = c8_base + ks * 2;
        const int c8_hi = c8_lo + 1;
        const int q_c8  = (lane < 16) ? c8_lo : c8_hi;
        const int k_c8  = (lane & 8)  ? c8_hi : c8_lo;
        uint32_t a0, a1, a2, a3, b0, b1;
        ds41_ldmatrix_x4(a0, a1, a2, a3, ds41_smem_u32(&s_q[q_row][ds41_swz512_c8(q_row, q_c8) * 8]));
        ds41_ldmatrix_x2(b0, b1, ds41_smem_u32(&s_kv[k_row0][ds41_swz512_c8(k_row0, k_c8) * 8]));
        ds41_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        ds41_ldmatrix_x2(b0, b1, ds41_smem_u32(&s_kv[k_row1][ds41_swz512_c8(k_row1, k_c8) * 8]));
        ds41_mma_m16n8k16_bf16(s4, s5, s6, s7, a0, a1, a2, a3, b0, b1);
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;
    s_s_part[warp][r0][c0 + 0] = s0;
    s_s_part[warp][r0][c0 + 1] = s1;
    s_s_part[warp][r1][c0 + 0] = s2;
    s_s_part[warp][r1][c0 + 1] = s3;
    s_s_part[warp][r0][c0 + 8] = s4;
    s_s_part[warp][r0][c0 + 9] = s5;
    s_s_part[warp][r1][c0 + 8] = s6;
    s_s_part[warp][r1][c0 + 9] = s7;
    __syncthreads();

    /* Phase B: 16 half-warps (1 half-warp/head, 16 lanes = 16 keys) online softmax */
    const int r   = tid >> 4;
    const int col = tid & 15;
    const bool vld = (s_valid[col] != 0u);
    float sc = -3.4e38f;
    if (vld) {
        const float dot =
            ((s_s_part[0][r][col] + s_s_part[1][r][col]) + (s_s_part[2][r][col] + s_s_part[3][r][col])) +
            ((s_s_part[4][r][col] + s_s_part[5][r][col]) + (s_s_part[6][r][col] + s_s_part[7][r][col]));
        sc = dot * sm_scale;
    }
    float tmax = sc;
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));

    const float prev_m = s_m[r];
    const float nm     = fmaxf(prev_m, tmax);
    const float al     = (prev_m > -1.0e30f && nm > -1.0e30f) ? expf(prev_m - nm) : 0.0f;
    const float w_rc   = (vld && nm > -1.0e30f) ? expf(sc - nm) : 0.0f;
    s_p[r][col] = __float2bfloat16(w_rc);

    float tsum = w_rc;
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 8);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 4);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
    if (col == 0) {
        s_alpha[r] = al;
        s_m[r]     = nm;
        s_l[r]     = fmaf(s_l[r], al, tsum);
    }
    __syncthreads();

    /* Phase C: Rescale o_acc + P[16,16] @ V[16,64] per warp */
    const float al0 = s_alpha[r0];
    const float al1 = s_alpha[r1];
    uint32_t p0, p1, p2, p3;
    const int p_c8 = (lane < 16) ? 0 : 1;
    ds41_ldmatrix_x4(p0, p1, p2, p3, ds41_smem_u32(&s_p[q_row][p_c8 * 8]));

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] *= al0;
        o_acc[nt][1] *= al0;
        o_acc[nt][2] *= al1;
        o_acc[nt][3] *= al1;
        uint32_t v0, v1;
        const int v_c8 = ds41_swz512_c8(q_row, c8_base + nt);
        ds41_ldmatrix_x2_trans(v0, v1, ds41_smem_u32(&s_kv[q_row][v_c8 * 8]));
        ds41_mma_m16n8k16_bf16(
            o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
            p0, p1, p2, p3, v0, v1);
    }
    __syncthreads();
}

/* BF16 Tensor Core FlashAttention MLA Prefill (requires H_loc % 16 == 0):
 * Grid: dim3(M, H_loc / 16), Block: 256 (8 warps, 40.75 KiB SMEM -> 2 CTAs/SM, 0 spills, 0 stack).
 * Loads each SWA-128 & Top-512 key once per 16 heads (16x less KV traffic!) and runs Q@K^T + P@V
 * on `mma.sync.aligned.m16n8k16` BF16 Tensor Cores with virtual sink and fused exact InvRoPE. */
__global__ __launch_bounds__(256, 2) void k_ds41_kv_joint_swa_comp_sdpa_tc(
    const __nv_bfloat16* __restrict__ q,            /* [M, H_loc, 512] */
    const __nv_bfloat16* __restrict__ kv_swa,       /* [seq_len, 512] or [128, 512] if swa_is_ring */
    const __nv_bfloat16* __restrict__ comp_kv_bf16, /* nullable [c_len_max, 512] BF16 */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [c_len_max, 288] FP4 E2M1+E4M3 */
    const int32_t*       __restrict__ topk_idx,     /* nullable [M, 512] */
    const float*         __restrict__ attn_sink,    /* [H_loc] F32 */
    const float*         __restrict__ inv_freq,     /* nullable [32] F32 (fused InvRoPE) */
    const int32_t*       __restrict__ d_pos,        /* nullable [M] */
    __nv_bfloat16*       __restrict__ out,          /* [M, H_loc, 512] */
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0,
    const __nv_bfloat16* __restrict__ kv_swa_cur = nullptr)
{
    DS41_PDL_ENTRY();
    const int m      = static_cast<int>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * 16;
    if (m >= M || h_base + 16 > H_loc) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_pos = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);
    const float sm_scale = rsqrtf(static_cast<float>(kHeadDim));

    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 q[16][kHeadDim];
            alignas(16) __nv_bfloat16 kv[16][kHeadDim];
        } bf16;
        alignas(16) float out_f32[16][kHeadDim];
    } sm; /* 32,768 B */
    __shared__ float                     s_s_part[8][16][16]; /* 8,192 B */
    __shared__ alignas(16) __nv_bfloat16 s_p[16][16];         /*   512 B */
    __shared__ float                     s_m[16];
    __shared__ float                     s_l[16];
    __shared__ float                     s_alpha[16];
    __shared__ uint8_t                   s_valid[16];

    /* Load Q[m, h_base..h_base+15, 0..511] into XOR-swizzled sm.bf16.q */
    const __nv_bfloat16* q_base = q + (static_cast<size_t>(m) * H_loc + h_base) * kHeadDim;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int hr  = idx >> 6;
        const int c8  = idx & 63;
        *reinterpret_cast<uint4*>(&sm.bf16.q[hr][ds41_swz512_c8(hr, c8) * 8]) =
            __ldg(reinterpret_cast<const uint4*>(q_base + static_cast<size_t>(hr) * kHeadDim) + c8);
    }
    if (tid < 16) {
        s_m[tid] = attn_sink[h_base + tid];
        s_l[tid] = 1.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    /* 1. SWA-128 window [max(0, q_pos - 127) .. q_pos] */
    if (kv_swa != nullptr && q_pos >= 0) {
        const int win_lo  = max(0, q_pos - kSwaWindow + 1);
        const int win_cnt = q_pos - win_lo + 1;
        for (int wb = 0; wb < win_cnt; wb += 16) {
            if (tid < 16) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int kr  = idx >> 6;
                const int c8  = idx & 63;
                if (wb + kr < win_cnt) {
                    const int kp = win_lo + wb + kr;
                    const __nv_bfloat16* src =
                        (kv_swa_cur != nullptr && kp >= start_pos && kp < start_pos + M)
                            ? (kv_swa_cur + static_cast<size_t>(kp - start_pos) * kHeadDim)
                            : (kv_swa + static_cast<size_t>((swa_is_ring != 0) ? (kp & (kSwaWindow - 1)) : kp) * kHeadDim);
                    *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                        __ldg(reinterpret_cast<const uint4*>(src) + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            ds41_tc_sdpa_step16(sm.bf16.q, sm.bf16.kv, s_s_part, s_p, s_m, s_l, s_alpha, s_valid,
                                o_acc, sm_scale, tid, warp, lane);
        }
    }

    /* 2. Top-512 compressed entries (BF16 or compact FP4-288B) */
    const bool has_comp = (ratio > 0 && topk_idx != nullptr &&
                           (comp_kv_bf16 != nullptr || comp_kv_fp4 != nullptr));
    if (has_comp) {
        const int valid_comp = min(c_len_max, max(0, (q_pos + 1) / ratio));
        const int32_t* tlist = topk_idx + static_cast<size_t>(m) * kIndexTopK;
        if (valid_comp > 0) {
            for (int tb = 0; tb < kIndexTopK; tb += 16) {
                if (comp_kv_bf16 != nullptr) {
                    if (tid < 16) {
                        const int32_t cidx = __ldg(tlist + tb + tid);
                        s_valid[tid] = (cidx >= 0 && cidx < valid_comp) ? 1u : 0u;
                    }
                    __syncthreads();
                    bool any_v = false;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) any_v = any_v || (s_valid[k] != 0u);
                    if (!any_v) { __syncthreads(); continue; }
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int idx = it * 256 + tid;
                        const int kr  = idx >> 6;
                        const int c8  = idx & 63;
                        if (s_valid[kr] != 0u) {
                            const int32_t cidx = __ldg(tlist + tb + kr);
                            const __nv_bfloat16* src = comp_kv_bf16 + static_cast<size_t>(cidx) * kHeadDim;
                            *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                                ds41_ld_stream_u4(reinterpret_cast<const uint4*>(src) + c8);
                        } else {
                            *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                                make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                } else {
                    ds41_tc_unpack_fp4_tile16_swz(comp_kv_fp4, tlist, tb, valid_comp, warp, lane,
                                                  sm.bf16.kv, s_valid);
                    __syncthreads();
                    bool any_v = false;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) any_v = any_v || (s_valid[k] != 0u);
                    if (!any_v) { __syncthreads(); continue; }
                    /* Zero invalid rows so BF16 NaNs cannot leak into MMA */
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int idx = it * 256 + tid;
                        const int kr  = idx >> 6;
                        const int c8  = idx & 63;
                        if (s_valid[kr] == 0u) {
                            *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                                make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                __syncthreads();
                ds41_tc_sdpa_step16(sm.bf16.q, sm.bf16.kv, s_s_part, s_p, s_m, s_l, s_alpha, s_valid,
                                    o_acc, sm_scale, tid, warp, lane);
            }
        }
    }

    /* 3. Epilogue: Normalize into sm.out_f32[16][512], apply fused exact InvRoPE, STG.128 BF16 */
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;
    const float inv_l0 = 1.0f / s_l[r0];
    const float inv_l1 = 1.0f / s_l[r1];
    const int d_base = warp * 64;
    __syncthreads();

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = d_base + nt * 8 + c0;
        sm.out_f32[r0][d + 0] = o_acc[nt][0] * inv_l0;
        sm.out_f32[r0][d + 1] = o_acc[nt][1] * inv_l0;
        sm.out_f32[r1][d + 0] = o_acc[nt][2] * inv_l1;
        sm.out_f32[r1][d + 1] = o_acc[nt][3] * inv_l1;
    }

    /* Compute 32 exact InvRoPE (cos, -sin) values ONCE for all 16 heads (reuse s_s_part[0][0..3]) */
    float* s_rcos = &s_s_part[0][0][0];
    float* s_rsin = &s_s_part[0][2][0];
    if (inv_freq != nullptr && tid < kRopeHalfDim) {
        const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[tid]);
        double sd = 0.0, cd = 0.0;
        ds41_sincos_exact_nostack(ang, &sd, &cd);
        s_rcos[tid] = static_cast<float>(cd);
        s_rsin[tid] = -static_cast<float>(sd);
    }
    __syncthreads();

    if (inv_freq != nullptr) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid; /* 0..511 = 16 heads x 32 freqs */
            const int hr  = idx >> 5;
            const int fi  = idx & 31;
            const int j   = (kHeadDim - kQkRopeHeadDim) + fi * 2;
            const float c = s_rcos[fi];
            const float s = s_rsin[fi];
            const float a = sm.out_f32[hr][j];
            const float b = sm.out_f32[hr][j + 1];
            sm.out_f32[hr][j]     = a * c - b * s;
            sm.out_f32[hr][j + 1] = a * s + b * c;
        }
        __syncthreads();
    }

    __nv_bfloat16* o_base = out + (static_cast<size_t>(m) * H_loc + h_base) * kHeadDim;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int hr  = idx >> 6;
        const int c8  = idx & 63;
        const float* sp = &sm.out_f32[hr][c8 * 8];
        const uint4 pv = make_uint4(
            ds41_pack_bf16x2(__float2bfloat16(sp[0]), __float2bfloat16(sp[1])),
            ds41_pack_bf16x2(__float2bfloat16(sp[2]), __float2bfloat16(sp[3])),
            ds41_pack_bf16x2(__float2bfloat16(sp[4]), __float2bfloat16(sp[5])),
            ds41_pack_bf16x2(__float2bfloat16(sp[6]), __float2bfloat16(sp[7])));
        reinterpret_cast<uint4*>(o_base + static_cast<size_t>(hr) * kHeadDim)[c8] = pv;
    }
    DS41_PDL_TAIL();
}

/* Multi-CTA TC Split-KV MLA Decode Part 1 (saturates all 48 SMs on TP=1/2/4; constant splits per H_loc -> 0-ULP M=1==M>1):
 * Grid: dim3(H_loc / 16, n_splits, M), Block: 256 (8 warps, 40.75 KiB SMEM -> 2 CTAs/SM, 0 spills, 0 stack).
 * Splits [0 .. swa_splits-1] cover SWA-128; splits [swa_splits .. swa_splits+comp_splits-1] cover Top-512.
 * Virtual attn_sink is injected exclusively on sp == 0. */
__global__ __launch_bounds__(256, 2) void k_ds41_kv_joint_swa_comp_sdpa_splitk_part(
    const __nv_bfloat16* __restrict__ q,            /* [M, H_loc, 512] */
    const __nv_bfloat16* __restrict__ kv_swa,       /* [seq_len, 512] or [128, 512] if swa_is_ring */
    const __nv_bfloat16* __restrict__ comp_kv_bf16, /* nullable [c_len_max, 512] */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [c_len_max, 288] */
    const int32_t*       __restrict__ topk_idx,     /* nullable [M, 512] */
    const float*         __restrict__ attn_sink,    /* [H_loc] */
    const int32_t*       __restrict__ d_pos,        /* nullable [M] */
    float*               __restrict__ part_o,       /* [M, H_loc, n_splits, 512] */
    float*               __restrict__ part_m,       /* [M, H_loc, n_splits] */
    float*               __restrict__ part_l,       /* [M, H_loc, n_splits] */
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_splits, int comp_splits, int swa_is_ring = 0,
    const __nv_bfloat16* __restrict__ kv_swa_cur = nullptr)
{
    DS41_PDL_ENTRY();
    const int h_base   = static_cast<int>(blockIdx.x) * 16;
    const int sp       = static_cast<int>(blockIdx.y);
    const int m        = static_cast<int>(blockIdx.z);
    const int n_splits = swa_splits + comp_splits;
    if (h_base + 16 > H_loc || sp >= n_splits || m >= M) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int q_pos = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);

    /* Fast empty-split early exit for non-sink splits (eliminates wasted Q loads & DRAM writes!) */
    const bool is_swa_sp = (sp < swa_splits);
    int tile_lo = 0, tile_hi = 0;
    int win_lo = 0, win_cnt = 0, valid_comp = 0;
    const bool has_comp = (ratio > 0 && topk_idx != nullptr &&
                           (comp_kv_bf16 != nullptr || comp_kv_fp4 != nullptr));
    if (is_swa_sp) {
        if (kv_swa != nullptr && q_pos >= 0) {
            win_lo  = max(0, q_pos - kSwaWindow + 1);
            win_cnt = q_pos - win_lo + 1;
            const int n_tiles = (win_cnt + 15) >> 4;
            const int tps     = (kSwaWindow / 16 + swa_splits - 1) / swa_splits;
            tile_lo = sp * tps;
            tile_hi = min(n_tiles, tile_lo + tps);
        }
    } else if (has_comp) {
        valid_comp = min(c_len_max, max(0, (q_pos + 1) / ratio));
        if (valid_comp > 0) {
            const int csp = sp - swa_splits;
            const int tps = (kIndexTopK / 16 + comp_splits - 1) / comp_splits;
            tile_lo = csp * tps;
            tile_hi = min(kIndexTopK / 16, tile_lo + tps);
        }
    }
    if (tile_lo >= tile_hi && sp != 0) {
        if (tid < 16) {
            const size_t idx = (static_cast<size_t>(m) * H_loc + (h_base + tid)) * n_splits + sp;
            part_m[idx] = -3.4e38f;
            part_l[idx] = 0.0f;
        }
        DS41_PDL_TAIL();
        return;
    }

    const float sm_scale = rsqrtf(static_cast<float>(kHeadDim));
    __shared__ alignas(16) __nv_bfloat16 s_q[16][kHeadDim];   /* 16,384 B */
    __shared__ alignas(16) __nv_bfloat16 s_kv[16][kHeadDim];  /* 16,384 B */
    __shared__ float                     s_s_part[8][16][16]; /*  8,192 B */
    __shared__ alignas(16) __nv_bfloat16 s_p[16][16];         /*    512 B */
    __shared__ float                     s_m[16];
    __shared__ float                     s_l[16];
    __shared__ float                     s_alpha[16];
    __shared__ uint8_t                   s_valid[16];

    const __nv_bfloat16* q_base = q + (static_cast<size_t>(m) * H_loc + h_base) * kHeadDim;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int hr  = idx >> 6;
        const int c8  = idx & 63;
        *reinterpret_cast<uint4*>(&s_q[hr][ds41_swz512_c8(hr, c8) * 8]) =
            __ldg(reinterpret_cast<const uint4*>(q_base + static_cast<size_t>(hr) * kHeadDim) + c8);
    }
    if (tid < 16) {
        s_m[tid] = (sp == 0) ? attn_sink[h_base + tid] : -3.4e38f;
        s_l[tid] = (sp == 0) ? 1.0f : 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    if (is_swa_sp) {
        for (int tl = tile_lo; tl < tile_hi; ++tl) {
            const int wb = tl * 16;
            if (tid < 16) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int kr  = idx >> 6;
                const int c8  = idx & 63;
                if (wb + kr < win_cnt) {
                    const int kp = win_lo + wb + kr;
                    const __nv_bfloat16* src =
                        (kv_swa_cur != nullptr && kp >= start_pos && kp < start_pos + M)
                            ? (kv_swa_cur + static_cast<size_t>(kp - start_pos) * kHeadDim)
                            : (kv_swa + static_cast<size_t>((swa_is_ring != 0) ? (kp & (kSwaWindow - 1)) : kp) * kHeadDim);
                    *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                        __ldg(reinterpret_cast<const uint4*>(src) + c8);
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            ds41_tc_sdpa_step16(s_q, s_kv, s_s_part, s_p, s_m, s_l, s_alpha, s_valid,
                                o_acc, sm_scale, tid, warp, lane);
        }
    } else if (has_comp && valid_comp > 0) {
        const int32_t* tlist = topk_idx + static_cast<size_t>(m) * kIndexTopK;
        for (int tl = tile_lo; tl < tile_hi; ++tl) {
            const int tb = tl * 16;
            if (comp_kv_bf16 != nullptr) {
                if (tid < 16) {
                    const int32_t cidx = __ldg(tlist + tb + tid);
                    s_valid[tid] = (cidx >= 0 && cidx < valid_comp) ? 1u : 0u;
                }
                __syncthreads();
                bool any_v = false;
                #pragma unroll
                for (int k = 0; k < 16; ++k) any_v = any_v || (s_valid[k] != 0u);
                if (!any_v) { __syncthreads(); continue; }
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 256 + tid;
                    const int kr  = idx >> 6;
                    const int c8  = idx & 63;
                    if (s_valid[kr] != 0u) {
                        const int32_t cidx = __ldg(tlist + tb + kr);
                        const __nv_bfloat16* src = comp_kv_bf16 + static_cast<size_t>(cidx) * kHeadDim;
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                            ds41_ld_stream_u4(reinterpret_cast<const uint4*>(src) + c8);
                    } else {
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                            make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                ds41_tc_unpack_fp4_tile16_swz(comp_kv_fp4, tlist, tb, valid_comp, warp, lane,
                                              s_kv, s_valid);
                __syncthreads();
                bool any_v = false;
                #pragma unroll
                for (int k = 0; k < 16; ++k) any_v = any_v || (s_valid[k] != 0u);
                if (!any_v) { __syncthreads(); continue; }
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 256 + tid;
                    const int kr  = idx >> 6;
                    const int c8  = idx & 63;
                    if (s_valid[kr] == 0u) {
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                            make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();
            ds41_tc_sdpa_step16(s_q, s_kv, s_s_part, s_p, s_m, s_l, s_alpha, s_valid,
                                o_acc, sm_scale, tid, warp, lane);
        }
    }

    if (tid < 16) {
        const size_t idx = (static_cast<size_t>(m) * H_loc + (h_base + tid)) * n_splits + sp;
        part_m[idx] = s_m[tid];
        part_l[idx] = s_l[tid];
    }
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;
    const int d_base = warp * 64;
    const size_t po_r0 = ((static_cast<size_t>(m) * H_loc + (h_base + r0)) * n_splits + sp) * kHeadDim + d_base;
    const size_t po_r1 = ((static_cast<size_t>(m) * H_loc + (h_base + r1)) * n_splits + sp) * kHeadDim + d_base;
    if (s_l[r0] > 0.0f) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            part_o[po_r0 + nt * 8 + c0 + 0] = o_acc[nt][0];
            part_o[po_r0 + nt * 8 + c0 + 1] = o_acc[nt][1];
        }
    }
    if (s_l[r1] > 0.0f) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            part_o[po_r1 + nt * 8 + c0 + 0] = o_acc[nt][2];
            part_o[po_r1 + nt * 8 + c0 + 1] = o_acc[nt][3];
        }
    }
    DS41_PDL_TAIL();
}

/* Multi-CTA TC Split-KV MLA Decode Part 2 (Log-Sum-Exp merge + fused exact InvRoPE):
 * Grid: dim3(H_loc, M), Block: 256 (0 spills, 0 stack). */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_joint_swa_comp_sdpa_splitk_merge(
    const float*   __restrict__ part_o,   /* [M, H_loc, n_splits, 512] */
    const float*   __restrict__ part_m,   /* [M, H_loc, n_splits] */
    const float*   __restrict__ part_l,   /* [M, H_loc, n_splits] */
    const float*   __restrict__ inv_freq, /* nullable [32] F32 */
    const int32_t* __restrict__ d_pos,    /* nullable [M] */
    __nv_bfloat16* __restrict__ out,      /* [M, H_loc, 512] */
    int start_pos, int M, int H_loc, int n_splits)
{
    DS41_PDL_ENTRY();
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (h >= H_loc || m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int q_pos = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);

    __shared__ float s_sc[kDs41SplitKvMax];
    __shared__ float s_inv_sum;
    __shared__ float s_out[kHeadDim];

    const size_t mh_base = (static_cast<size_t>(m) * H_loc + h) * n_splits;
    if (tid == 0) {
        float gmax = -3.4e38f;
        for (int sp = 0; sp < n_splits; ++sp) {
            if (part_l[mh_base + sp] > 0.0f) {
                gmax = fmaxf(gmax, part_m[mh_base + sp]);
            }
        }
        float gsum = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float ls = part_l[mh_base + sp];
            if (ls > 0.0f) {
                const float sc = expf(part_m[mh_base + sp] - gmax);
                s_sc[sp] = sc;
                gsum = fmaf(ls, sc, gsum);
            } else {
                s_sc[sp] = 0.0f;
            }
        }
        s_inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    }
    __syncthreads();

    float o0 = 0.0f, o1 = 0.0f;
    const float* po_base = part_o + mh_base * kHeadDim;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float sc = s_sc[sp];
        if (sc > 0.0f) {
            const float* pr = po_base + static_cast<size_t>(sp) * kHeadDim;
            o0 = fmaf(sc, pr[tid],       o0);
            o1 = fmaf(sc, pr[tid + 256], o1);
        }
    }
    const float inv_s = s_inv_sum;
    s_out[tid]       = o0 * inv_s;
    s_out[tid + 256] = o1 * inv_s;
    __syncthreads();

    if (inv_freq != nullptr && tid < kRopeHalfDim) {
        const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[tid]);
        double sd = 0.0, cd = 0.0;
        ds41_sincos_exact_nostack(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = -static_cast<float>(sd);
        const int   j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
        const float a = s_out[j];
        const float b = s_out[j + 1];
        s_out[j]     = a * c - b * s;
        s_out[j + 1] = a * s + b * c;
    }
    __syncthreads();

    __nv_bfloat16* omh = out + (static_cast<size_t>(m) * H_loc + h) * kHeadDim;
    omh[tid]       = __float2bfloat16(s_out[tid]);
    omh[tid + 256] = __float2bfloat16(s_out[tid + 256]);
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2d-Fast. 128-bit Streaming Multi-Projection MXFP8 GEMV (M=1..16, 4 CTAs/SM)
 *          Fuses 1..6 MXFP8 projections sharing x into 1 launch at ~240 GB/s!
 * ============================================================================ */

struct Ds41Mxfp8MultiParams {
    int            n_proj = 0;
    const uint8_t* w[6]{};
    const uint8_t* sc[6]{};
    const float*   bias[6]{};
    float*         y[6]{};
    int            N[6]{};
    int            row_off[7]{};
};

template <int MB>
__global__ __launch_bounds__(256, (MB >= 8 ? 2 : 4)) void k_ds41_mxfp8_multi_gemv(
    Ds41Mxfp8MultiParams P,
    const float* __restrict__ x, /* [M, K] F32 */
    int M, int K)
{
    DS41_PDL_ENTRY();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0   = static_cast<int>(blockIdx.y) * MB;
    if (m0 >= M) return;

    const int g_row = static_cast<int>(blockIdx.x) * 8 + warp;
    int pid = -1;
    int r   = 0;
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        if (p < P.n_proj && g_row >= P.row_off[p] && g_row < P.row_off[p + 1]) {
            pid = p;
            r   = g_row - P.row_off[p];
        }
    }

    constexpr int kTileK = (MB == 1) ? 2048 : ((MB == 2) ? 1024 : ((MB == 4) ? 512 : 256));
    __shared__ alignas(16) float s_x[MB][kTileK]; /* exact 8,192 B -> 4 CTAs/SM */

    const uint8_t* wr  = (pid >= 0) ? (P.w[pid]  + static_cast<size_t>(r) * K) : nullptr;
    const uint8_t* scr = (pid >= 0) ? (P.sc[pid] + static_cast<size_t>(r) * (K >> 5)) : nullptr;
    const int m_cnt    = min(MB, M - m0);

    float acc[MB];
    #pragma unroll
    for (int b = 0; b < MB; ++b) acc[b] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kTileK) {
        const int cur_k  = min(kTileK, K - k0);
        const int cur_k4 = cur_k >> 2;
        for (int b = 0; b < m_cnt; ++b) {
            const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + b) * K + k0);
            float4*       dst4 = reinterpret_cast<float4*>(s_x[b]);
            for (int i = tid; i < cur_k4; i += 256) {
                dst4[i] = __ldg(src4 + i);
            }
        }
        __syncthreads();

        if (pid >= 0) {
            const int n_u4 = cur_k >> 4; /* 16 FP8 bytes/uint4 = half of a UE8M0 group-32 */
            const uint4*   w16 = reinterpret_cast<const uint4*>(wr + k0);
            const uint8_t* s8  = scr + (k0 >> 5);
            #pragma unroll 2
            for (int i = lane; i < n_u4; i += 32) {
                const uint4 wv = ds41_ld_stream_u4(w16 + i);
                const float sc = ds41_ue8m0_to_f32(__ldg(s8 + (i >> 1)));

                float bd[MB];
                #pragma unroll
                for (int b = 0; b < MB; ++b) bd[b] = 0.0f;

                const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f0 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(words[q] & 0xFFFFu));
                    const float2 f1 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(words[q] >> 16));
                    const int xoff = (i << 4) + (q << 2);
                    #pragma unroll
                    for (int b = 0; b < MB; ++b) {
                        const float4 xv = *reinterpret_cast<const float4*>(&s_x[b][xoff]);
                        bd[b] = fmaf(xv.x, f0.x, fmaf(xv.y, f0.y, fmaf(xv.z, f1.x, fmaf(xv.w, f1.y, bd[b]))));
                    }
                }
                #pragma unroll
                for (int b = 0; b < MB; ++b) acc[b] = fmaf(bd[b], sc, acc[b]);
            }
        }
        __syncthreads();
    }

    if (pid >= 0) {
        const float bv = (P.bias[pid] != nullptr) ? __ldg(P.bias[pid] + r) : 0.0f;
        #pragma unroll
        for (int b = 0; b < MB; ++b) {
            const float sum = ds41_warp_sum_f32(acc[b]);
            if (lane == 0 && b < m_cnt) {
                P.y[pid][static_cast<size_t>(m0 + b) * P.N[pid] + r] = sum + bv;
            }
        }
    }
    DS41_PDL_TAIL();
}

inline void launch_ds41_mxfp8_multi_gemv(
    const Ds41Mxfp8MultiParams& P, const float* x, int M, int K, cudaStream_t stream = nullptr)
{
    if (P.n_proj <= 0 || M <= 0 || K <= 0) return;
    const int tot_rows = P.row_off[P.n_proj];
    if (tot_rows <= 0) return;
    const unsigned gx = static_cast<unsigned>((tot_rows + 7) / 8);
    if (M == 1) {
        k_ds41_mxfp8_multi_gemv<1><<<dim3(gx, 1u), 256, 0, stream>>>(P, x, M, K);
    } else if (M <= 2) {
        k_ds41_mxfp8_multi_gemv<2><<<dim3(gx, 1u), 256, 0, stream>>>(P, x, M, K);
    } else if (M <= 4) {
        k_ds41_mxfp8_multi_gemv<4><<<dim3(gx, 1u), 256, 0, stream>>>(P, x, M, K);
    } else {
        const unsigned gy = static_cast<unsigned>((M + 7) / 8);
        k_ds41_mxfp8_multi_gemv<8><<<dim3(gx, gy), 256, 0, stream>>>(P, x, M, K);
    }
}

/* ============================================================================
 * 2d. Grouped `wo_a` Projection (BF16 & MXFP8 UE8M0 g32, TP=1/2/4 Local Groups)
 * ============================================================================ */

/* Computes `o_mid[m, g, r] = dot(o[m, g, 0..K-1], wo_a[g, r, 0..K-1])` for `g in [0..G-1]`,
 * `r in [0..R-1]` (standard: `K = 4096` = 8 heads x 512, `R = 1024`, `G = 8` on TP=1,
 * `G = 4` on TP=2, `G = 2` on TP=4 -> 2048 cols/rank for `wo_b`).
 * Supports BOTH BF16 (`wo_a_bf16 != nullptr`) AND MXFP8 (`wo_a_fp8 != nullptr && wo_a_sc != nullptr`,
 * FP8 E4M3 weights + UE8M0 block-32 scales).
 * Grid: dim3((R + 7) / 8, G, M), Block: 256 (8 warps = 8 output rows sharing SMEM-staged `o`). */
__global__ __launch_bounds__(256, 4) void k_ds41_grouped_wo_a(
    const __nv_bfloat16* __restrict__ o,         /* [M, G, K] BF16 */
    const __nv_bfloat16* __restrict__ wo_a_bf16, /* nullable [G, R, K] BF16 */
    const uint8_t*       __restrict__ wo_a_fp8,  /* nullable [G, R, K] FP8 E4M3 */
    const uint8_t*       __restrict__ wo_a_sc,   /* nullable [G, R, (K+31)/32] UE8M0 */
    __nv_bfloat16*       __restrict__ o_mid,     /* nullable [M, G, R] BF16 */
    int M, int G, int R = kOLoraRank, int K = kOGroupInDim,
    float*               __restrict__ o_mid_f32 = nullptr, /* optional direct F32 output */
    const float*         __restrict__ bias      = nullptr) /* optional [G * R] F32 bias */
{
    DS41_PDL_ENTRY();
    const int g    = static_cast<int>(blockIdx.y);
    const int m    = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (g >= G || m >= M) return;

    constexpr int kTileK = 4096;
    __shared__ alignas(16) __nv_bfloat16 s_o[kTileK]; /* 8,192 B */

    const __nv_bfloat16* o_mg = o + (static_cast<size_t>(m) * G + g) * K;
    const int K_blk = (K + 31) >> 5;
    const size_t row_id = static_cast<size_t>(g) * R + r;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTileK) {
        const int cur_k = min(kTileK, K - k0);
        if ((cur_k & 7) == 0 && (k0 & 7) == 0) {
            const int cur_k8 = cur_k >> 3;
            const uint4* src4 = reinterpret_cast<const uint4*>(o_mg + k0);
            uint4*       dst4 = reinterpret_cast<uint4*>(s_o);
            for (int i = tid; i < cur_k8; i += 256) {
                dst4[i] = __ldg(src4 + i);
            }
        } else {
            for (int i = tid; i < cur_k; i += 256) {
                s_o[i] = __ldg(o_mg + k0 + i);
            }
        }
        __syncthreads();

        if (r < R) {
            if (wo_a_bf16 != nullptr) {
                const __nv_bfloat16* wr = wo_a_bf16 + row_id * K + k0;
                if ((cur_k & 7) == 0 && (k0 & 7) == 0) {
                    const int cur_k8 = cur_k >> 3;
                    const uint4* s4 = reinterpret_cast<const uint4*>(s_o);
                    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
                    #pragma unroll 2
                    for (int i = lane; i < cur_k8; i += 32) {
                        const uint4 xv = s4[i];
                        const uint4 wv = ds41_ld_stream_u4(w4 + i);
                        acc = fmaf(__uint_as_float(xv.x << 16),         __uint_as_float(wv.x << 16),         acc);
                        acc = fmaf(__uint_as_float(xv.x & 0xffff0000u), __uint_as_float(wv.x & 0xffff0000u), acc);
                        acc = fmaf(__uint_as_float(xv.y << 16),         __uint_as_float(wv.y << 16),         acc);
                        acc = fmaf(__uint_as_float(xv.y & 0xffff0000u), __uint_as_float(wv.y & 0xffff0000u), acc);
                        acc = fmaf(__uint_as_float(xv.z << 16),         __uint_as_float(wv.z << 16),         acc);
                        acc = fmaf(__uint_as_float(xv.z & 0xffff0000u), __uint_as_float(wv.z & 0xffff0000u), acc);
                        acc = fmaf(__uint_as_float(xv.w << 16),         __uint_as_float(wv.w << 16),         acc);
                        acc = fmaf(__uint_as_float(xv.w & 0xffff0000u), __uint_as_float(wv.w & 0xffff0000u), acc);
                    }
                } else {
                    for (int i = lane; i < cur_k; i += 32) {
                        acc = fmaf(__bfloat162float(s_o[i]), __bfloat162float(__ldg(wr + i)), acc);
                    }
                }
            } else if (wo_a_fp8 != nullptr && wo_a_sc != nullptr) {
                const uint8_t* wr  = wo_a_fp8 + row_id * K + k0;
                const uint8_t* scr = wo_a_sc  + row_id * K_blk + (k0 >> 5);
                if ((cur_k & 31) == 0 && (k0 & 31) == 0) {
                    /* 16 FP8 bytes/lane = half a block-32; 32 lanes = 512 cols/step */
                    const int n_u4 = cur_k >> 4;
                    const uint4* w16 = reinterpret_cast<const uint4*>(wr);
                    const uint4* s8  = reinterpret_cast<const uint4*>(s_o);
                    #pragma unroll 2
                    for (int i = lane; i < n_u4; i += 32) {
                        const uint4 wv = ds41_ld_stream_u4(w16 + i);
                        const uint4 x0 = s8[i * 2 + 0];
                        const uint4 x1 = s8[i * 2 + 1];
                        const float sc = ds41_ue8m0_to_f32(__ldg(scr + (i >> 1)));

                        float bdot = 0.0f;
                        const float2 f0 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.x & 0xFFFFu));
                        const float2 f1 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.x >> 16));
                        const float2 f2 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.y & 0xFFFFu));
                        const float2 f3 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.y >> 16));
                        bdot = fmaf(__uint_as_float(x0.x << 16),         f0.x, bdot);
                        bdot = fmaf(__uint_as_float(x0.x & 0xffff0000u), f0.y, bdot);
                        bdot = fmaf(__uint_as_float(x0.y << 16),         f1.x, bdot);
                        bdot = fmaf(__uint_as_float(x0.y & 0xffff0000u), f1.y, bdot);
                        bdot = fmaf(__uint_as_float(x0.z << 16),         f2.x, bdot);
                        bdot = fmaf(__uint_as_float(x0.z & 0xffff0000u), f2.y, bdot);
                        bdot = fmaf(__uint_as_float(x0.w << 16),         f3.x, bdot);
                        bdot = fmaf(__uint_as_float(x0.w & 0xffff0000u), f3.y, bdot);

                        const float2 f4 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.z & 0xFFFFu));
                        const float2 f5 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.z >> 16));
                        const float2 f6 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.w & 0xFFFFu));
                        const float2 f7 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.w >> 16));
                        bdot = fmaf(__uint_as_float(x1.x << 16),         f4.x, bdot);
                        bdot = fmaf(__uint_as_float(x1.x & 0xffff0000u), f4.y, bdot);
                        bdot = fmaf(__uint_as_float(x1.y << 16),         f5.x, bdot);
                        bdot = fmaf(__uint_as_float(x1.y & 0xffff0000u), f5.y, bdot);
                        bdot = fmaf(__uint_as_float(x1.z << 16),         f6.x, bdot);
                        bdot = fmaf(__uint_as_float(x1.z & 0xffff0000u), f6.y, bdot);
                        bdot = fmaf(__uint_as_float(x1.w << 16),         f7.x, bdot);
                        bdot = fmaf(__uint_as_float(x1.w & 0xffff0000u), f7.y, bdot);

                        acc = fmaf(bdot, sc, acc);
                    }
                } else {
                    for (int i = lane; i < cur_k; i += 32) {
                        const float sc = ds41_ue8m0_to_f32(__ldg(scr + (i >> 5)));
                        acc = fmaf(__bfloat162float(s_o[i]), ds41_fp8_e4m3_to_f32(__ldg(wr + i)) * sc, acc);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r < R) {
        acc = ds41_warp_sum_f32(acc);
        if (lane == 0) {
            const float bv = (bias != nullptr) ? __ldg(bias + row_id) : 0.0f;
            const size_t dst_idx = (static_cast<size_t>(m) * G + g) * R + r;
            if (o_mid_f32 != nullptr) o_mid_f32[dst_idx] = acc + bv;
            if (o_mid     != nullptr) o_mid[dst_idx]     = __float2bfloat16(acc + bv);
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 3. DeepSeek-V4.1 Engram (L=1, 14) Host Row Hasher & 4-Stream Gate-Add Kernel
 * ============================================================================ */

/* Exact signed Euclidean remainder `rem_euclid(x, prime)` in `[0, prime - 1]` (zero UB even for INT64_MIN) */
inline int64_t ds41_rem_euclid_i64(int64_t x, int64_t prime) noexcept {
    if (prime <= 1) return 0;
    const uint64_t p  = static_cast<uint64_t>(prime);
    const uint64_t ax = (x < 0) ? (0ULL - static_cast<uint64_t>(x)) : static_cast<uint64_t>(x);
    uint64_t r = ax % p;
    if (x < 0 && r != 0ULL) r = p - r;
    return static_cast<int64_t>(r);
}

/* Host helper: compute 24 Engram embedding table row IDs per token (3 orders: 2/3/4-gram x 8 heads)
 * for one Engram layer (L1 or L14).
 *   - `token_map`: optional compressed-vocab LUT `[vocab_size]`; if nullptr, raw token IDs are used.
 *   - `prev3_raw`: optional 3 preceding raw token IDs `{tok[start-3], tok[start-2], tok[start-1]}`
 *                  (chronological order; missing history padded with `pad_id`).
 *   - Image barrier: an n-gram NEVER crosses `img_token_id` (`129264`); stops at first image token
 *     (inclusive) and pads remaining positions in the 4-tuple with `pad_id`.
 *   - Rolling hash: `rolling = t0 * mult[0]`; for `ngr = 1..3`: `rolling ^= t_ngr * mult[ngr]`;
 *     `row[(ngr-1)*8 + h] = rem_euclid(rolling, primes[slot]) + offsets[slot]`.
 *   - `sibling_local_start`: `-1` for sequential tokens; `>= 0` for sibling draft trees where all
 *     tokens at `pos >= sibling_local_start` share history `[sibling_local_start - 1, -2, -3]`. */
inline void ds41_engram_compute_rows(
    const int32_t* token_map,
    int            vocab_size,
    int64_t        pad_id,
    const int64_t  multipliers[4],
    const int64_t  primes[kEngramRowsPerTok],
    const int64_t  offsets[kEngramRowsPerTok],
    const int32_t* prev3_raw,
    const int32_t* tokens,
    int            n_tokens,
    int64_t*       out_rows,
    int            img_token_id = kEngramImgTokenId,
    int            sibling_local_start = -1) noexcept
{
    if (n_tokens <= 0 || tokens == nullptr || out_rows == nullptr) return;
    constexpr int64_t kStop = -1;

    auto map_tok = [&](int32_t t) -> int64_t {
        if (t == img_token_id) return kStop;
        if (token_map != nullptr) {
            if (t < 0 || t >= vocab_size) return pad_id;
            return static_cast<int64_t>(token_map[static_cast<size_t>(t)]);
        }
        return (t < 0) ? pad_id : static_cast<int64_t>(t);
    };

    int64_t prev[3] = {pad_id, pad_id, pad_id};
    if (prev3_raw != nullptr) {
        prev[0] = map_tok(prev3_raw[0]);
        prev[1] = map_tok(prev3_raw[1]);
        prev[2] = map_tok(prev3_raw[2]);
    }

    auto get_hist = [&](int idx) -> int64_t {
        if (idx >= 0) return map_tok(tokens[idx]);
        const int pi = 3 + idx;
        return (pi >= 0 && pi < 3) ? prev[pi] : pad_id;
    };

    const uint64_t m0 = static_cast<uint64_t>(multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(multipliers[2]);
    const uint64_t m3 = static_cast<uint64_t>(multipliers[3]);
    const uint64_t mults[4] = {m0, m1, m2, m3};

    for (int pos = 0; pos < n_tokens; ++pos) {
        const int base = (sibling_local_start >= 0 && pos >= sibling_local_start)
                         ? sibling_local_start : pos;
        int64_t tks[4] = {
            map_tok(tokens[pos]),
            get_hist(base - 1),
            get_hist(base - 2),
            get_hist(base - 3)
        };
        for (int j = 0; j < 4; ++j) {
            if (tks[j] == kStop) {
                for (int k = j; k < 4; ++k) tks[k] = pad_id;
                break;
            }
        }

        int64_t* dst = out_rows + static_cast<size_t>(pos) * kEngramRowsPerTok;
        uint64_t rolling = static_cast<uint64_t>(tks[0]) * mults[0];
        for (int ngr = 1; ngr < 4; ++ngr) {
            rolling ^= (static_cast<uint64_t>(tks[ngr]) * mults[ngr]);
            const int64_t signed_roll = static_cast<int64_t>(rolling);
            for (int h = 0; h < kEngramHeads; ++h) {
                const int slot = (ngr - 1) * kEngramHeads + h;
                dst[slot] = ds41_rem_euclid_i64(signed_roll, primes[slot]) + offsets[slot];
            }
        }
    }
}

/* DeepSeek-V4.1 4-Stream Engram Gate + Residual Add (L=1, 14):
 * Given `kv_proj [M, 5, D]` (`k0..k3, val`), `H [M, 4, D]`, `q_w [4, D]`, `k_w [4, D]`,
 * and optional `is_img [M]`:
 *   For s=0..3 (skipped if `is_img && is_img[m] != 0`):
 *     d_sc = dot(H[s]*q_w[s], k[s]*k_w[s]) / (rms(H[s], 1e-20f) * rms(k[s], 1e-20f) * sqrt(D))
 *     gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(d_sc), 1e-6f)), d_sc))
 *     H[s] += gate * val
 * Grid: dim3(4, M), Block: 256. Works for any D (including odd/unaligned). */
__global__ __launch_bounds__(256, 4) void k_ds41_engram_gate_add_4stream(
    const __nv_bfloat16* __restrict__ kv_proj, /* [M, 5, D] (k0..k3, val) */
    __nv_bfloat16*       __restrict__ h4,      /* [M, 4, D] updated in-place */
    const __nv_bfloat16* __restrict__ q_w,     /* [4, D] */
    const __nv_bfloat16* __restrict__ k_w,     /* [4, D] */
    const uint8_t*       __restrict__ is_img,  /* nullable [M]: nonzero => skip token */
    int M, int D = kHiddenSize)
{
    DS41_PDL_ENTRY();
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (s >= kHcMult || m >= M) return;
    if (is_img != nullptr && is_img[m] != 0u) {
        DS41_PDL_TAIL();
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __nv_bfloat16*       hs  = h4      + (static_cast<size_t>(m) * kHcMult + s) * D;
    const __nv_bfloat16* ks  = kv_proj + (static_cast<size_t>(m) * 5 + s) * D;
    const __nv_bfloat16* val = kv_proj + (static_cast<size_t>(m) * 5 + 4) * D;
    const __nv_bfloat16* qw  = q_w     + static_cast<size_t>(s) * D;
    const __nv_bfloat16* kw  = k_w     + static_cast<size_t>(s) * D;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        const uint4* hs4 = reinterpret_cast<const uint4*>(hs);
        const uint4* ks4 = reinterpret_cast<const uint4*>(ks);
        const uint4* qw4 = reinterpret_cast<const uint4*>(qw);
        const uint4* kw4 = reinterpret_cast<const uint4*>(kw);
        for (int i = tid; i < D8; i += 256) {
            const uint4 hv = __ldg(hs4 + i);
            const uint4 kv = __ldg(ks4 + i);
            const uint4 qv = __ldg(qw4 + i);
            const uint4 wv = __ldg(kw4 + i);
            const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
            const uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
            const uint32_t qu[4] = {qv.x, qv.y, qv.z, qv.w};
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float h0 = __uint_as_float(hu[q] << 16), h1 = __uint_as_float(hu[q] & 0xffff0000u);
                const float k0 = __uint_as_float(ku[q] << 16), k1 = __uint_as_float(ku[q] & 0xffff0000u);
                const float w0 = __uint_as_float(qu[q] << 16) * __uint_as_float(wu[q] << 16);
                const float w1 = __uint_as_float(qu[q] & 0xffff0000u) * __uint_as_float(wu[q] & 0xffff0000u);
                h_sq = fmaf(h0, h0, fmaf(h1, h1, h_sq));
                k_sq = fmaf(k0, k0, fmaf(k1, k1, k_sq));
                dot  = fmaf(h0 * w0, k0, fmaf(h1 * w1, k1, dot));
            }
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const float hv = __bfloat162float(__ldg(hs + d));
            const float kv = __bfloat162float(__ldg(ks + d));
            const float qv = __bfloat162float(__ldg(qw + d));
            const float wv = __bfloat162float(__ldg(kw + d));
            h_sq = fmaf(hv, hv, h_sq);
            k_sq = fmaf(kv, kv, k_sq);
            dot  = fmaf(hv * qv, kv * wv, dot);
        }
    }

    h_sq = ds41_warp_sum_f32(h_sq);
    k_sq = ds41_warp_sum_f32(k_sq);
    dot  = ds41_warp_sum_f32(dot);

    __shared__ float s_w[3][8];
    if (lane == 0) {
        s_w[0][warp] = h_sq;
        s_w[1][warp] = k_sq;
        s_w[2][warp] = dot;
    }
    __syncthreads();

    if (warp == 0) {
        const float th = ds41_warp_sum_f32((lane < 8) ? s_w[0][lane] : 0.0f);
        const float tk = ds41_warp_sum_f32((lane < 8) ? s_w[1][lane] : 0.0f);
        const float td = ds41_warp_sum_f32((lane < 8) ? s_w[2][lane] : 0.0f);
        if (lane == 0) {
            const double inv_rms_h = 1.0 / sqrt(static_cast<double>(th) / static_cast<double>(D) + static_cast<double>(kRmsEps));
            const double inv_rms_k = 1.0 / sqrt(static_cast<double>(tk) / static_cast<double>(D) + static_cast<double>(kRmsEps));
            const double d_sc_d    = static_cast<double>(td) * (inv_rms_h * inv_rms_k) / sqrt(static_cast<double>(D));
            float d_sc = static_cast<float>(d_sc_d);
            if (d_sc == 0.0f) d_sc = 0.0f; /* canonicalize -0.0f -> +0.0f */
            const float signed_mag = copysignf(sqrtf(fmaxf(fabsf(d_sc), 1e-6f)), d_sc);
            s_w[0][0] = ds41_sigmoid_f32(signed_mag);
        }
    }
    __syncthreads();

    const float gate = s_w[0][0];
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        uint4*       hs4  = reinterpret_cast<uint4*>(hs);
        const uint4* val4 = reinterpret_cast<const uint4*>(val);
        for (int i = tid; i < D8; i += 256) {
            const uint4 hv = hs4[i];
            const uint4 vv = __ldg(val4 + i);
            const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
            const uint32_t vu[4] = {vv.x, vv.y, vv.z, vv.w};
            uint32_t ou[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float h0 = __uint_as_float(hu[q] << 16), h1 = __uint_as_float(hu[q] & 0xffff0000u);
                const float v0 = __uint_as_float(vu[q] << 16), v1 = __uint_as_float(vu[q] & 0xffff0000u);
                ou[q] = ds41_pack_bf16x2(
                    __float2bfloat16(fmaf(gate, v0, h0)),
                    __float2bfloat16(fmaf(gate, v1, h1)));
            }
            hs4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const float hv = __bfloat162float(hs[d]);
            const float vv = __bfloat162float(__ldg(val + d));
            hs[d] = __float2bfloat16(fmaf(gate, vv, hv));
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 4. DeepSeek-V4.1 MoE Router (`sqrt(max(softplus(z),0)) + bias`, scale=1.5)
 *    & Pre-SiLU Clamped-10.0 SwiGLU
 * ============================================================================ */

__device__ __forceinline__ float ds41_sqrt_softplus_f32(float z) {
    /* Numerically stable softplus without overflow: log(1 + exp(z)) */
    const float sp = (z > 20.0f) ? z : ((z < -20.0f) ? expf(z) : logf(1.0f + expf(z)));
    return sqrtf(fmaxf(sp, 0.0f));
}

/* Exact DeepSeek-V4.1-1214 MoE Top-K Router (E=384, top_k=6, scale=1.5):
 *   s[e]   = sqrt(max(softplus(logits[m, e]), 0))
 *   sel[e] = s[e] + (is_img[m] ? bias_vl[e] : bias[e])
 *   Select top_k experts by `(sel[a] > sel[b]) || (sel[a] == sel[b] && a < b)`
 *   w[k]   = (s[id[k]] / sum_j s[id[j]]) * routed_scale
 * Grid: dim3(M), Block: 128 (4 warps; zero local arrays -> 0 spills, 0 stack). */
__global__ __launch_bounds__(128, 8) void k_ds41_moe_router_topk(
    const float*   __restrict__ logits,      /* [M, E] F32 */
    const float*   __restrict__ bias,        /* [E] F32 (nullable) */
    const float*   __restrict__ bias_vl,     /* [E] F32 (nullable) */
    const uint8_t* __restrict__ is_img,      /* [M] (nullable) */
    int32_t*       __restrict__ out_ids,     /* [M, top_k] */
    float*         __restrict__ out_wts,     /* [M, top_k] */
    int M, int E = kNumRoutedExperts, int top_k = kMoeTopK,
    float routed_scale = kRoutedScale)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row = logits + static_cast<size_t>(m) * E;
    const bool use_vl = (is_img != nullptr && is_img[m] != 0u && bias_vl != nullptr);
    const float* bptr = use_vl ? bias_vl : bias;

    __shared__ float   s_w_sel[4];
    __shared__ float   s_w_wt[4];
    __shared__ int32_t s_w_id[4];
    __shared__ int32_t s_picked[16];
    __shared__ float   s_picked_w[16];

    const int K_eff = min(top_k, min(E, 16));
    for (int step = 0; step < K_eff; ++step) {
        float   best_sel = -3.4e38f;
        float   best_wt  = 0.0f;
        int32_t best_id  = -1;

        for (int e = tid; e < E; e += 128) {
            bool already = false;
            for (int p = 0; p < step; ++p) {
                if (s_picked[p] == e) { already = true; break; }
            }
            if (already) continue;
            const float z = __ldg(row + e);
            const float s = ds41_sqrt_softplus_f32(z);
            const float b = (bptr != nullptr) ? __ldg(bptr + e) : 0.0f;
            const float v = (isfinite(z) && isfinite(s + b)) ? (s + b) : -3.4e38f;
            if (best_id < 0 || v > best_sel || (v == best_sel && e < best_id)) {
                best_sel = v;
                best_wt  = s;
                best_id  = e;
            }
        }

        /* Warp reduce best (sel, wt, id) */
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   o_sel = __shfl_xor_sync(0xffffffffu, best_sel, off);
            const float   o_wt  = __shfl_xor_sync(0xffffffffu, best_wt,  off);
            const int32_t o_id  = __shfl_xor_sync(0xffffffffu, best_id,  off);
            if (o_id >= 0 && (best_id < 0 || o_sel > best_sel || (o_sel == best_sel && o_id < best_id))) {
                best_sel = o_sel;
                best_wt  = o_wt;
                best_id  = o_id;
            }
        }
        if (lane == 0) {
            s_w_sel[warp] = best_sel;
            s_w_wt[warp]  = best_wt;
            s_w_id[warp]  = best_id;
        }
        __syncthreads();

        if (tid == 0) {
            float   g_sel = s_w_sel[0];
            float   g_wt  = s_w_wt[0];
            int32_t g_id  = s_w_id[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_w_id[w] >= 0 && (g_id < 0 || s_w_sel[w] > g_sel ||
                    (s_w_sel[w] == g_sel && s_w_id[w] < g_id))) {
                    g_sel = s_w_sel[w];
                    g_wt  = s_w_wt[w];
                    g_id  = s_w_id[w];
                }
            }
            s_picked[step]   = g_id;
            s_picked_w[step] = g_wt;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_eff; ++k) wsum += s_picked_w[k];
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        int32_t* id_dst = out_ids + static_cast<size_t>(m) * top_k;
        float*   wt_dst = out_wts + static_cast<size_t>(m) * top_k;
        for (int k = 0; k < top_k; ++k) {
            if (k < K_eff) {
                id_dst[k] = s_picked[k];
                wt_dst[k] = s_picked_w[k] * inv;
            } else {
                id_dst[k] = -1;
                wt_dst[k] = 0.0f;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Pre-SiLU Clamped-10.0 SwiGLU: `out = silu(min(g, limit)) * clamp(u, -limit, limit)`.
 * Grid: dim3((M * I + 255) / 256), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_swiglu_clamp10(
    const __nv_bfloat16* __restrict__ gate, /* [M, I] */
    const __nv_bfloat16* __restrict__ up,   /* [M, I] */
    __nv_bfloat16*       __restrict__ out,  /* [M, I] */
    size_t n_elems, float limit = kSwiGluClamp)
{
    DS41_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    out[i] = __float2bfloat16((g * ds41_sigmoid_f32(g)) * u);
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 5. Inline Host Launch Wrappers (Zero Overhead, Clean Type Safety)
 * ============================================================================ */

inline void launch_ds41_init_4stream(
    const __nv_bfloat16* emb, __nv_bfloat16* h4, float* prev_pre,
    int M, int D = kHiddenSize, cudaStream_t stream = nullptr)
{
    if (M <= 0 || D <= 0) return;
    const dim3 grid(static_cast<unsigned int>((D + 255) / 256), static_cast<unsigned int>(M));
    k_ds41_init_4stream<<<grid, 256, 0, stream>>>(emb, h4, prev_pre, M, D);
}

inline void launch_ds41_mhc_collapse_norm(
    const __nv_bfloat16* h4, const float* prev_pre, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_x_norm, __nv_bfloat16* out_x_col,
    int M, int D = kHiddenSize, float eps = kRmsEps, cudaStream_t stream = nullptr)
{
    if (M <= 0 || D <= 0) return;
    k_ds41_mhc_collapse_norm<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        h4, prev_pre, norm_w, out_x_norm, out_x_col, M, D, eps);
}

inline void launch_ds41_mhc_compute_sinkhorn20(
    const __nv_bfloat16* h_flat, const float* hc_fn, const float* hc_scale, const float* hc_base,
    float* out_next_pre, float* out_post, float* out_comb,
    int M, int D_flat = kHcFlatDim, cudaStream_t stream = nullptr)
{
    if (M <= 0 || D_flat <= 0) return;
    k_ds41_mhc_compute_sinkhorn20<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        h_flat, hc_fn, hc_scale, hc_base, out_next_pre, out_post, out_comb, M, D_flat);
}

inline void launch_ds41_mhc_post_combine(
    const __nv_bfloat16* h4_in, const __nv_bfloat16* branch,
    const float* post, const float* comb, __nv_bfloat16* h4_out,
    int M, int D = kHiddenSize, const __nv_bfloat16* branch_add = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || D <= 0) return;
    if ((D & 7) == 0) {
        const dim3 grid(static_cast<unsigned int>(((D >> 3) + 255) / 256), static_cast<unsigned int>(M));
        k_ds41_mhc_post_combine_u4<<<grid, 256, 0, stream>>>(
            h4_in, branch, post, comb, h4_out, M, D, branch_add);
    } else {
        const dim3 grid(static_cast<unsigned int>((D + 255) / 256), static_cast<unsigned int>(M));
        k_ds41_mhc_post_combine<<<grid, 256, 0, stream>>>(
            h4_in, branch, post, comb, h4_out, M, D, branch_add);
    }
}

inline void launch_ds41_rope_tail64(
    __nv_bfloat16* x, const float* inv_freq, const int32_t* d_pos,
    int start_pos, int M, int H, int head_dim, int inv, cudaStream_t stream = nullptr)
{
    if (M <= 0 || H <= 0) return;
    const dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>((H + 7) / 8));
    k_ds41_rope_tail64<<<grid, 256, 0, stream>>>(x, inv_freq, d_pos, start_pos, M, H, head_dim, inv);
}

inline void launch_ds41_kv_compress_ratio2(
    const __nv_bfloat16* ckv_in, const __nv_bfloat16* cgate_in,
    const float* carry_ckv, const float* carry_cgate,
    const __nv_bfloat16* comp_norm, const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_k_norm,
    const float* yarn_inv_freq,
    __nv_bfloat16* out_kv_bf16, uint8_t* out_kv_fp4,
    __nv_bfloat16* out_ik_bf16, uint8_t* out_ik_fp4,
    int comp_start, int has_carry, int n_out, cudaStream_t stream = nullptr)
{
    if (n_out <= 0) return;
    k_ds41_kv_compress_ratio2<<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
        ckv_in, cgate_in, carry_ckv, carry_cgate, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
        out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4, comp_start, has_carry, n_out);
}

inline void launch_ds41_kv_compress_ratio1(
    const __nv_bfloat16* ckv_in, const __nv_bfloat16* comp_norm,
    const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_k_norm,
    const float* yarn_inv_freq,
    __nv_bfloat16* out_kv_bf16, uint8_t* out_kv_fp4,
    __nv_bfloat16* out_ik_bf16, uint8_t* out_ik_fp4,
    int comp_start, int n_out, cudaStream_t stream = nullptr)
{
    if (n_out <= 0) return;
    k_ds41_kv_compress_ratio1<<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
        ckv_in, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
        out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4, comp_start, n_out);
}

inline void launch_ds41_csa2_l20_cand_blocks(
    const __nv_bfloat16* iq, const __nv_bfloat16* iw,
    const __nv_bfloat16* ik_bf16, const uint8_t* ik_fp4,
    const int32_t* d_pos, int32_t* out_cand_blocks, int32_t* out_cand_counts,
    int start_pos, int M, int c_len_max, cudaStream_t stream = nullptr)
{
    if (M <= 0) return;
    k_ds41_csa2_l20_cand_blocks<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        iq, iw, ik_bf16, ik_fp4, d_pos, out_cand_blocks, out_cand_counts,
        start_pos, M, c_len_max);
}

inline void launch_ds41_csa2_score_topk512(
    const __nv_bfloat16* iq, const __nv_bfloat16* iw,
    const __nv_bfloat16* ik_bf16, const uint8_t* ik_fp4,
    const int32_t* d_pos, const int32_t* cand_blocks, const int32_t* cand_counts,
    int32_t* topk_idx, int start_pos, int M, int ratio, int c_len_max,
    int cand_stride = kCandidateTopKBlocks, cudaStream_t stream = nullptr)
{
    if (M <= 0) return;
    k_ds41_csa2_score_topk512<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        iq, iw, ik_bf16, ik_fp4, d_pos, cand_blocks, cand_counts, topk_idx,
        start_pos, M, ratio, c_len_max, cand_stride);
}

inline void launch_ds41_kv_joint_swa_comp_sdpa(
    const __nv_bfloat16* q, const __nv_bfloat16* kv_swa,
    const __nv_bfloat16* comp_kv_bf16, const uint8_t* comp_kv_fp4,
    const int32_t* topk_idx, const float* attn_sink, const float* inv_freq,
    const int32_t* d_pos, __nv_bfloat16* out,
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0, const __nv_bfloat16* kv_swa_cur = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || H_loc <= 0) return;
    const dim3 grid(static_cast<unsigned int>(H_loc), static_cast<unsigned int>(M));
    k_ds41_kv_joint_swa_comp_sdpa<<<grid, 256, 0, stream>>>(
        q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, inv_freq, d_pos, out,
        start_pos, M, H_loc, ratio, c_len_max, swa_is_ring, kv_swa_cur);
}

inline void launch_ds41_kv_joint_swa_comp_sdpa_tc(
    const __nv_bfloat16* q, const __nv_bfloat16* kv_swa,
    const __nv_bfloat16* comp_kv_bf16, const uint8_t* comp_kv_fp4,
    const int32_t* topk_idx, const float* attn_sink, const float* inv_freq,
    const int32_t* d_pos, __nv_bfloat16* out,
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0, const __nv_bfloat16* kv_swa_cur = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || H_loc <= 0) return;
    if ((H_loc & 15) != 0) {
        launch_ds41_kv_joint_swa_comp_sdpa(
            q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, inv_freq, d_pos, out,
            start_pos, M, H_loc, ratio, c_len_max, swa_is_ring, kv_swa_cur, stream);
        return;
    }
    const dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(H_loc >> 4));
    k_ds41_kv_joint_swa_comp_sdpa_tc<<<grid, 256, 0, stream>>>(
        q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, inv_freq, d_pos, out,
        start_pos, M, H_loc, ratio, c_len_max, swa_is_ring, kv_swa_cur);
}

/* Constant Split-KV partition per H_loc (independent of M -> strict 0-ULP parity M=1 == M>1):
 *   - H_loc == 16 (TP=4): swa_splits=8, comp_splits=32 -> 40 CTAs (saturates 48 SMs!)
 *   - H_loc >= 32 (TP=1/2): swa_splits=4, comp_splits=16 -> 40-80 CTAs (saturates 48 SMs!) */
inline void ds41_splitk_counts(int H_loc, int& out_swa_sp, int& out_comp_sp) noexcept {
    if (H_loc <= 16) {
        out_swa_sp  = 8;
        out_comp_sp = 32;
    } else {
        out_swa_sp  = 4;
        out_comp_sp = 16;
    }
}

inline void launch_ds41_kv_joint_swa_comp_sdpa_splitk(
    const __nv_bfloat16* q, const __nv_bfloat16* kv_swa,
    const __nv_bfloat16* comp_kv_bf16, const uint8_t* comp_kv_fp4,
    const int32_t* topk_idx, const float* attn_sink, const float* inv_freq,
    const int32_t* d_pos,
    float* part_o, float* part_m, float* part_l,
    __nv_bfloat16* out,
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0, const __nv_bfloat16* kv_swa_cur = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || H_loc <= 0) return;
    if ((H_loc & 15) != 0 || part_o == nullptr || part_m == nullptr || part_l == nullptr) {
        launch_ds41_kv_joint_swa_comp_sdpa(
            q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, inv_freq, d_pos, out,
            start_pos, M, H_loc, ratio, c_len_max, swa_is_ring, kv_swa_cur, stream);
        return;
    }
    int swa_sp = 4, comp_sp = 16;
    ds41_splitk_counts(H_loc, swa_sp, comp_sp);
    const int n_splits = swa_sp + comp_sp;
    const dim3 g1(static_cast<unsigned int>(H_loc >> 4),
                  static_cast<unsigned int>(n_splits),
                  static_cast<unsigned int>(M));
    k_ds41_kv_joint_swa_comp_sdpa_splitk_part<<<g1, 256, 0, stream>>>(
        q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, d_pos,
        part_o, part_m, part_l,
        start_pos, M, H_loc, ratio, c_len_max, swa_sp, comp_sp, swa_is_ring, kv_swa_cur);
    const dim3 g2(static_cast<unsigned int>(H_loc), static_cast<unsigned int>(M));
    k_ds41_kv_joint_swa_comp_sdpa_splitk_merge<<<g2, 256, 0, stream>>>(
        part_o, part_m, part_l, inv_freq, d_pos, out,
        start_pos, M, H_loc, n_splits);
}

inline void launch_ds41_grouped_wo_a(
    const __nv_bfloat16* o, const __nv_bfloat16* wo_a_bf16,
    const uint8_t* wo_a_fp8, const uint8_t* wo_a_sc, __nv_bfloat16* o_mid,
    int M, int G, int R = kOLoraRank, int K = kOGroupInDim, cudaStream_t stream = nullptr,
    float* o_mid_f32 = nullptr, const float* bias = nullptr)
{
    if (M <= 0 || G <= 0 || R <= 0 || K <= 0) return;
    const dim3 grid(static_cast<unsigned int>((R + 7) / 8),
                    static_cast<unsigned int>(G),
                    static_cast<unsigned int>(M));
    k_ds41_grouped_wo_a<<<grid, 256, 0, stream>>>(
        o, wo_a_bf16, wo_a_fp8, wo_a_sc, o_mid, M, G, R, K, o_mid_f32, bias);
}

inline void launch_ds41_engram_gate_add_4stream(
    const __nv_bfloat16* kv_proj, __nv_bfloat16* h4,
    const __nv_bfloat16* q_w, const __nv_bfloat16* k_w, const uint8_t* is_img,
    int M, int D = kHiddenSize, cudaStream_t stream = nullptr)
{
    if (M <= 0 || D <= 0) return;
    const dim3 grid(static_cast<unsigned int>(kHcMult), static_cast<unsigned int>(M));
    k_ds41_engram_gate_add_4stream<<<grid, 256, 0, stream>>>(
        kv_proj, h4, q_w, k_w, is_img, M, D);
}

inline void launch_ds41_moe_router_topk(
    const float* logits, const float* bias, const float* bias_vl, const uint8_t* is_img,
    int32_t* out_ids, float* out_wts, int M,
    int E = kNumRoutedExperts, int top_k = kMoeTopK, float routed_scale = kRoutedScale,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || E <= 0 || top_k <= 0) return;
    k_ds41_moe_router_topk<<<static_cast<unsigned int>(M), 128, 0, stream>>>(
        logits, bias, bias_vl, is_img, out_ids, out_wts, M, E, top_k, routed_scale);
}

inline void launch_ds41_swiglu_clamp10(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    size_t n_elems, float limit = kSwiGluClamp, cudaStream_t stream = nullptr)
{
    if (n_elems == 0) return;
    const unsigned int grid = static_cast<unsigned int>((n_elems + 255ULL) / 256ULL);
    k_ds41_swiglu_clamp10<<<grid, 256, 0, stream>>>(gate, up, out, n_elems, limit);
}

} // namespace bloodengine::spark::ds41
