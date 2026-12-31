/*
 * spark_hy41.cuh — Standalone Zero-Spill Blackwell (sm_121a) CUDA Kernel Suite &
 *                  Engram / DFly2.1 Helpers for Hy4.1-Flash (`hy_v4_flash`:
 *                  JANGH2, JANG_4M, NVFP4, GGUF) on NVIDIA DGX Spark.
 *
 * 100% grounded in Hy4.1-Flash architecture (L=42, D=3072, V=120832, 4-stream iHC):
 *   1. 4-Stream Super-iHC (`M=1..max_m`, strict Law-7 0-ULP `M=1 == M=2..16`):
 *      - `k_hy41_init_4stream`        : broadcast `emb [M, D]` -> `H [M, 4, D]`
 *      - `k_hy41_ihc_pre_norm`        : 4-stream RMS -> 8-gate sigmoid -> pre-collapse + RMSNorm
 *      - `k_hy41_ihc_post_expand`     : `H[m, c, d] += post[m, c] * branch[m, d]`
 *      - `k_hy41_ihc_super_fused`     : 1-launch `post_expand` + next `pre_norm` (0-ULP exact match!)
 *      - `k_hy41_hc_head_collapse`    : 4-gate `hc_head` collapse + final `RMSNorm`
 *   2. Absorbed Gated Sandwich MLA + SWA-512 + DSA + Compressed Indexer:
 *      - `k_hy41_rope_interleaved_tail64` : trailing-64 interleaved RoPE (zero-stack FP64 Cody-Waite)
 *      - `k_hy41_kv_norm_rope_cache`      : `RMSNorm(c_kv) + RoPE(k_pe)` -> FP8-g32 / BF16 KV cache
 *      - `k_hy41_mla_q_absorb`            : `q_nope [M,H,192] @ W_UK [H,512,192]^T` (+ copy/RoPE `q_pe`)
 *        (+ `k_hy41_mla_q_absorb_m8`, `k_hy41_mla_q_absorb_prefill` HMMA TC, & `_f32` variants)
 *      - `k_hy41_mla_sdpa_sink`           : absorbed MLA over FP8-g32 or BF16 latent cache with
 *        virtual zero-V `learnable_sink_param` (SWA-512, DSA Dense, & DSA Sparse top-2048)
 *      - `k_hy41_mla_v_unembed_gate`      : `(out_lat @ W_UV^T) * sigmoid(gate)` (+ `m8` & HMMA TC prefill)
 *      - `k_hy41_dsa_pool_group4`         : 4-token gated softmax IndexPool + RMSNorm + tail-64 RoPE (`1e7`)
 *      - `k_hy41_dsa_score_topk512`       : ReLU-MQA scoring (`*0.0220970869f`) + exact 3-pass radix
 *        top-511 historical groups (smaller-`g` tie-break) + own group `q_pos/4` (+ optional token expand)
 *      - `k_hy41_dsa_expand_groups_to_tokens` : expand `[M, 512]` groups -> `[M, 2048]` causal token IDs
 *      - `k_hy41_clamped_swiglu` & `k_hy41_moe_router_topk16` : LatentMoE clamped SwiGLU (10.0) & Top-16 router
 *   3. Hy4.1 Engram (`L = 1, 11, 21, 31`) — 119 GiB NVMe O_DIRECT / VRAM Integration:
 *      - Exact layer multipliers (`L1, L11, L21, L31`), Barrett `Hy41FastModPrime`, `hy41_engram_compute_rows`
 *      - `Hy41EngramShardReader` / `Hy41EngramStore` (`O_DIRECT` for `engram_L*.bin` & `.safetensors`)
 *      - `k_hy41_engram_vram_gather`, `k_hy41_engram_per_head_norm`, `k_hy41_engram_vram_gather_norm`
 *      - `k_hy41_engram_gate_add_4stream` : signed-sqrt 4-stream gated residual add (`eps = FLT_EPSILON`)
 *   4. Hy4.1 Native DFly2.1 Drafter Helpers:
 *      - `k_hy41_dfly_fuse_eh`            : `[RMSNorm(h[r], enorm), RMSNorm(h_target, hnorm)]` (`[3, 6144]`)
 *      - `k_hy41_dfly_add_gates`          : `h[r] += gate_r * eh[r]` (`r = 0, 1, 2`)
 *      - `k_hy41_dfly_lc_concat_norm`     : `[RMSNorm(h[s], hidden_norm), RMSNorm(embed[prev_s], embed_norm)]`
 *      - `k_hy41_dfly_lc_add_scaled_logits` : `logits[v] = base_logits[v] + slot_scale[s] * delta_logits[v]`
 *      - `k_hy41_dfly_confidence_head`    : `sigmoid(dot([h[s], lc_feat], conf_w) + conf_b)`
 *      - `k_hy41_dfly_gather_kv_and_ids`  : share target DSA FP8/BF16 KV + topk with draft block `W <= 8`
 *
 * Compilation guarantees (NO --use_fast_math):
 *   - Zero warnings under `-Werror=all-warnings`
 *   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads across EVERY kernel on sm_121a.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <poll.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#if defined(__has_include) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define BE_HY41_HAS_RAW_URING 1
#ifndef IORING_ASYNC_CANCEL_ALL
#define IORING_ASYNC_CANCEL_ALL (1U << 0)
#endif
#endif
#endif

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                              \
    do {                                                            \
        asm volatile("griddepcontrol.wait;" ::: "memory");          \
    } while (0)
#define BE_PDL_TAIL()                                               \
    do {                                                            \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define BE_PDL_ENTRY() do {} while (0)
#define BE_PDL_TAIL()  do {} while (0)
#endif
#endif

namespace bloodengine::spark::hy41 {

/* ============================================================================
 * 0. Exact Hy4.1-Flash Architectural Constants & Self-Contained Device Math
 * ============================================================================ */

inline constexpr uint32_t kNumLayers             = 42u;
inline constexpr uint32_t kHidden                = 3072u;
inline constexpr uint32_t kVocab                 = 120832u;
inline constexpr float    kRmsEps                = 1e-5f;
inline constexpr uint32_t kHcMult                = 4u;
inline constexpr float    kHcEps                 = 1e-6f;
inline constexpr float    kHcMagnitude           = 2.0f;

/* Hybrid MLA Attention (12 DSA + 30 SWA) */
inline constexpr uint32_t kNumDsaLayers          = 12u;
inline constexpr uint32_t kNumSwaLayers          = 30u;
inline constexpr uint32_t kDsaHeads              = 32u;
inline constexpr uint32_t kSwaHeads              = 64u;
inline constexpr uint32_t kQLoraRank             = 1024u;
inline constexpr uint32_t kKvLoraRank            = 512u;
inline constexpr uint32_t kQkNopeDim             = 192u;
inline constexpr uint32_t kQkRopeDim             = 64u;
inline constexpr uint32_t kQkHeadDim             = kQkNopeDim + kQkRopeDim; /* 256 */
inline constexpr uint32_t kVHeadDim              = 256u;
inline constexpr uint32_t kKvADim                = kKvLoraRank + kQkRopeDim; /* 576 */
inline constexpr uint32_t kSlidingWindow         = 512u;
inline constexpr float    kRopeThetaDsa          = 10000000.0f; /* 1e7 */
inline constexpr float    kRopeThetaSwa          = 10000.0f;    /* 1e4 */
inline constexpr float    kMlaScale              = 0.0625f;     /* 1 / sqrt(256) */

/* Compressed Indexer (DSA layers only) */
inline constexpr uint32_t kIdxHeads              = 16u;
inline constexpr uint32_t kIdxHeadDim            = 128u;
inline constexpr uint32_t kIdxCompress           = 4u;
inline constexpr uint32_t kIdxHistTopK           = 511u;
inline constexpr uint32_t kIdxGroupTopK          = 512u;  /* 511 hist + own group */
inline constexpr uint32_t kIdxTopK               = 2048u; /* 512 * 4 */
inline constexpr float    kIdxWeightScale        = 0.0220970869f; /* 1 / sqrt(16 * 128) */

/* Dense L0 + 41 LatentMoE Layers (L1..41) */
inline constexpr uint32_t kDenseInter            = 13824u;
inline constexpr uint32_t kNumExperts            = 512u;
inline constexpr uint32_t kTopK                  = 16u;
inline constexpr uint32_t kLatentDim             = 1536u;
inline constexpr uint32_t kMoeInter              = 1536u;
inline constexpr uint32_t kSharedInter           = 1536u;
inline constexpr float    kRoutedScale           = 3.998f;
inline constexpr float    kSwigluLimit           = 10.0f;

/* Engram Conditional Memory (0-based layers {1, 11, 21, 31}) */
inline constexpr uint32_t kNumEngramLayers       = 4u;
inline constexpr uint32_t kEngramLayerIds[4]     = {1u, 11u, 21u, 31u};
inline constexpr uint32_t kEngramHeads           = 16u; /* 8 bigram + 8 trigram */
inline constexpr uint32_t kEngramHeadDim         = 96u;
inline constexpr uint32_t kEngramDim             = kEngramHeads * kEngramHeadDim; /* 1536 */
inline constexpr uint32_t kEngramRowBytes        = kEngramHeadDim * 2u; /* 192 B (96 BF16) */
inline constexpr int32_t  kEngramPadId           = 120002;
inline constexpr int32_t  kImageTokId            = 120120;
inline constexpr int32_t  kVideoTokId            = 120124;
inline constexpr int32_t  kBosTokId              = 120000;
inline constexpr int32_t  kEosTokId              = 120025;
inline constexpr uint32_t kEngramCompressedVocab = 92620u;

/* Exact Hy4.1 Engram n-gram multipliers (from hy41_engram.cpp:49-54) */
inline constexpr int64_t kEngramMultipliers[4][3] = {
    {81853575799317LL, 39690085502883LL, 24229915018165LL}, /* slot 0: L1  (1-based 2)  */
    {19457948045719LL, 44729556510419LL, 84779352922315LL}, /* slot 1: L11 (1-based 12) */
    {72974230057307LL, 21530602121221LL, 55998057243097LL}, /* slot 2: L21 (1-based 22) */
    {29128509562787LL, 16745155128523LL, 22474588302733LL}, /* slot 3: L31 (1-based 32) */
};

/* Inline Zero-KV DFly2.1 Speculative Drafter */
inline constexpr uint32_t kDflyNumLayers         = 5u;
inline constexpr uint32_t kDflyTargetLayers[5]   = {25u, 29u, 33u, 37u, 41u};
inline constexpr uint32_t kDflyHeads             = 32u;
inline constexpr uint32_t kDflyInter             = 9216u;
inline constexpr uint32_t kDflyBlockSize         = 8u; /* <= 8 (1 anchor + up to 7 draft) */
inline constexpr uint32_t kDflyMaxDraft          = 7u;
inline constexpr int32_t  kDflyMaskTokId         = 120009;
inline constexpr uint32_t kDflyLcRank            = 128u;
inline constexpr uint32_t kDflyLcInter           = 3072u;

/* Latent KV Cache storage modes matching BloodEngine Spark be_kv_mode_t */
inline constexpr uint32_t kKvModeFp8G32          = 0u; /* FP8 E4M3 per-32 block + F32 scales */
inline constexpr uint32_t kKvModeBf16            = 1u; /* Lossless BF16 */

/* Layer geometry helpers (DSA layers: 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41) */
inline constexpr bool is_dsa_layer(uint32_t layer) noexcept {
    return (layer == 0u) || (layer == 1u) || ((layer >= 5u) && (((layer - 1u) & 3u) == 0u));
}

inline constexpr uint32_t num_heads_for_layer(uint32_t layer) noexcept {
    return is_dsa_layer(layer) ? kDsaHeads : kSwaHeads;
}

inline constexpr float rope_theta_for_layer(uint32_t layer) noexcept {
    return is_dsa_layer(layer) ? kRopeThetaDsa : kRopeThetaSwa;
}

inline constexpr int dsa_index_of_layer(uint32_t layer) noexcept {
    if (layer == 0u) return 0;
    if (layer == 1u) return 1;
    if (layer >= 5u && (((layer - 1u) & 3u) == 0u)) return static_cast<int>(1u + (layer - 1u) / 4u);
    return -1;
}

inline constexpr int engram_slot_of_layer(uint32_t layer) noexcept {
    if (layer == 1u)  return 0;
    if (layer == 11u) return 1;
    if (layer == 21u) return 2;
    if (layer == 31u) return 3;
    return -1;
}

/* Host helper: build exact FP64-computed inv_freq[32] for trailing-64 RoPE */
inline void hy41_build_inv_freq(float theta, float out_inv_freq[32]) noexcept {
    const double log_t = std::log(static_cast<double>(theta));
    for (int i = 0; i < 32; ++i) {
        out_inv_freq[i] = static_cast<float>(std::exp(-static_cast<double>(2 * i) / 64.0 * log_t));
    }
}

/* -------- Self-Contained Zero-Spill Device Math Primitives -------- */

static __device__ __forceinline__ float hy41_warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    }
    return v;
}

static __device__ __forceinline__ float hy41_warp_max(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    }
    return v;
}

static __device__ __forceinline__ void hy41_warp_argmax(float& val, int32_t& idx) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, m);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, m);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

static __device__ __forceinline__ float hy41_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

/* Zero-stack Cody-Waite FP64 range reduction + degree-11/10 minimax (<0.5 ULP vs FP64, 0 stack frame) */
static __device__ __forceinline__ void hy41_sincos_zerostack(double theta, float& s_out, float& c_out) {
    constexpr double kInvHalfPi = 0.636619772367581343075535053490057448;
    constexpr double kHalfPiHi  = 1.570796326734125614166259765625;
    constexpr double kHalfPiLo  = 6.077100506506192249321226681078772e-11;
    const double qd = rint(theta * kInvHalfPi);
    const int q     = static_cast<int>(static_cast<long long>(qd)) & 3;
    const double r  = fma(-qd, kHalfPiLo, fma(-qd, kHalfPiHi, theta));
    const double r2 = r * r;
    const double s0 = r * fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
                          -2.5052108385441719e-8, 2.7557319223985891e-6),
                          -1.9841269841269841e-4), 8.3333333333333332e-3),
                          -1.6666666666666666e-1), 1.0);
    const double c0 = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
                          -2.7557319223985891e-7, 2.4801587301587302e-5),
                          -1.3888888888888889e-3), 4.1666666666666664e-2),
                          -0.5), 1.0);
    s_out = static_cast<float>((q == 0) ? s0 : (q == 1) ? c0 : (q == 2) ? -s0 : -c0);
    c_out = static_cast<float>((q == 0) ? c0 : (q == 1) ? -s0 : (q == 2) ? -c0 : s0);
}

/* Zero-stack inv_freq lookup or runtime FP64 compute for trailing-64 RoPE pair in [0..31] */
static __device__ __forceinline__ double hy41_rope_inv_freq(
    const float* __restrict__ inv_freq, float theta, uint32_t pair)
{
    if (inv_freq) return static_cast<double>(__ldg(&inv_freq[pair]));
    return exp(-static_cast<double>(pair) * 0.03125 * log(static_cast<double>(theta)));
}

/* Hardware PTX FP8 E4M3FN encode/decode (zero stack, zero spill on sm_89+/sm_121a) */
static __device__ __forceinline__ uint8_t hy41_f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(r & 0xFFu);
#else
    __nv_fp8_e4m3 q = __nv_fp8_e4m3(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
#endif
}

static __device__ __forceinline__ float hy41_fp8_e4m3_to_f32(uint8_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    uint16_t b16 = static_cast<uint16_t>(raw);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b16));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
#else
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = raw;
    return static_cast<float>(q);
#endif
}

static __device__ __forceinline__ float hy41_hw16_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

static __device__ __forceinline__ uint32_t hy41_pack2_bf16(__nv_bfloat16 a, __nv_bfloat16 b) {
    const uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    const uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16u);
}

/* Convert 4 packed FP8 E4M3 bytes * scale -> 4 packed BF16 values (uint2) via hardware PTX */
static __device__ __forceinline__ uint2 hy41_fp8x4_to_bf16x4(uint32_t b4, float sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h0, h1;
    const uint16_t lo = static_cast<uint16_t>(b4 & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(b4 >> 16u);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                      *reinterpret_cast<const uint32_t*>(&p1));
#else
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(
        hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b4)) * sc,
        hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b4 >> 8u)) * sc);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(
        hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b4 >> 16u)) * sc,
        hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b4 >> 24u)) * sc);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                      *reinterpret_cast<const uint32_t*>(&p1));
#endif
}

/* Hardware PTX dot product of 16 packed E4M3 weights (uint4) with 16 FP32 activations (4x float4) */
static __device__ __forceinline__ float hy41_dot16_e4m3_f32(
    uint4 w_u4, const float4& x0, const float4& x1, const float4& x2, const float4& x3)
{
    auto dot4 = [](uint32_t b4, const float4& x) -> float {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t h0, h1;
        const uint16_t lo = static_cast<uint16_t>(b4 & 0xFFFFu);
        const uint16_t hi = static_cast<uint16_t>(b4 >> 16u);
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        return fmaf(x.x, f0.x, fmaf(x.y, f0.y, fmaf(x.z, f1.x, x.w * f1.y)));
#else
        float a = x.x * hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b4));
        a = fmaf(x.y, hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b4 >> 8u)), a);
        a = fmaf(x.z, hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b4 >> 16u)), a);
        return fmaf(x.w, hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b4 >> 24u)), a);
#endif
    };
    return (dot4(w_u4.x, x0) + dot4(w_u4.y, x1)) + (dot4(w_u4.z, x2) + dot4(w_u4.w, x3));
}

static __device__ __forceinline__ void hy41_unpack8_bf16(uint4 v, float (&o)[8]) {
    o[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    o[1] = __uint_as_float(v.x & 0xFFFF0000u);
    o[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    o[3] = __uint_as_float(v.y & 0xFFFF0000u);
    o[4] = __uint_as_float((v.z & 0xFFFFu) << 16);
    o[5] = __uint_as_float(v.z & 0xFFFF0000u);
    o[6] = __uint_as_float((v.w & 0xFFFFu) << 16);
    o[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

/* Non-volatile streaming L1::no_allocate 128-bit loads (allows ptxas multi-load hoisting / MLP!) */
static __device__ __forceinline__ uint4 hy41_ld_na_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ float4 hy41_ld_na_f4(const float4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float4 v;
    asm("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ uint4 hy41_ld_cs_u4(const uint4* p) {
    return hy41_ld_na_u4(p);
}

static __device__ __forceinline__ float4 hy41_ld_cs_f4(const float4* p) {
    return hy41_ld_na_f4(p);
}

/* Order-preserving IEEE-754 float -> uint32 (canonicalizes -0.0f -> +0.0f for exact tie-breaking) */
static __device__ __forceinline__ uint32_t hy41_f2ord(float v) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = __float_as_uint(v);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void hy41_mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void hy41_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p)
{
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void hy41_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* p)
{
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

static __device__ __forceinline__ void hy41_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* p)
{
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
static __device__ __forceinline__ void hy41_mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

static __device__ __forceinline__ uint32_t hy41_pack_e4m3x4(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(lo) : "f"(f0), "f"(f1));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(hi) : "f"(f2), "f"(f3));
    return lo | (hi << 16u);
#else
    __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(f0, -448.0f), 448.0f), fminf(fmaxf(f1, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(f2, -448.0f), 448.0f), fminf(fmaxf(f3, -448.0f), 448.0f)));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16u);
#endif
}

static __device__ __forceinline__ uint32_t hy41_swz_kv(uint32_t row, uint32_t c16) {
    return (c16 < 32u) ? (c16 ^ (row & 7u)) : (32u + ((c16 - 32u) ^ (row & 3u)));
}

static __device__ __forceinline__ uint32_t hy41_swz_vt32(uint32_t d, uint32_t c16) {
    return c16 ^ ((d >> 2u) & 1u);
}

/* ============================================================================
 * 1. 4-Stream Super-iHC (`M = 1..max_m`, Strict Law-7 0-ULP `M=1 == M=2..16`)
 * ============================================================================ */

/* Broadcast `emb [M, D]` -> `H [M, 4, D]` */
__global__ __launch_bounds__(256, 4) void k_hy41_init_4stream(
    const float* __restrict__ emb, /* [M, D] */
    float*       __restrict__ H,   /* [M, 4, D] */
    uint32_t M, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m >= M) { BE_PDL_TAIL(); return; }
    if ((D & 3u) == 0u) {
        const uint32_t d4   = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t dim4 = D >> 2u;
        if (d4 < dim4) {
            const float4 v = reinterpret_cast<const float4*>(emb)[static_cast<size_t>(m) * dim4 + d4];
            float4* dst = reinterpret_cast<float4*>(H) + static_cast<size_t>(m) * 4u * dim4;
            dst[0u * dim4 + d4] = v;
            dst[1u * dim4 + d4] = v;
            dst[2u * dim4 + d4] = v;
            dst[3u * dim4 + d4] = v;
        }
    } else {
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d < D) {
            const float v = emb[static_cast<size_t>(m) * D + d];
            float* dst = H + static_cast<size_t>(m) * 4u * D;
            dst[0u * D + d] = v;
            dst[1u * D + d] = v;
            dst[2u * D + d] = v;
            dst[3u * D + d] = v;
        }
    }
    BE_PDL_TAIL();
}

/* Standalone iHC Post-Expand: `H_out[m, c, d] = H_in[m, c, d] + post[m, c] * branch[m, d]`
 * Supports in-place (`H_out == H_in`). */
__global__ __launch_bounds__(256, 4) void k_hy41_ihc_post_expand(
    const float* __restrict__ H_in,   /* [M, 4, D] */
    const float* __restrict__ branch, /* [M, D] */
    const float* __restrict__ post,   /* [M, 4] */
    float*       __restrict__ H_out,  /* [M, 4, D] (may alias H_in) */
    uint32_t M, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m >= M) { BE_PDL_TAIL(); return; }
    const float4 pg = reinterpret_cast<const float4*>(post)[m];
    const float g[4] = {pg.x, pg.y, pg.z, pg.w};
    if ((D & 3u) == 0u) {
        const uint32_t d4   = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t dim4 = D >> 2u;
        if (d4 < dim4) {
            const float4 b = reinterpret_cast<const float4*>(branch)[static_cast<size_t>(m) * dim4 + d4];
            const float4* src = reinterpret_cast<const float4*>(H_in) + static_cast<size_t>(m) * 4u * dim4;
            float4*       dst = reinterpret_cast<float4*>(H_out) + static_cast<size_t>(m) * 4u * dim4;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float4 h = src[c * dim4 + d4];
                dst[c * dim4 + d4] = make_float4(
                    fmaf(g[c], b.x, h.x),
                    fmaf(g[c], b.y, h.y),
                    fmaf(g[c], b.z, h.z),
                    fmaf(g[c], b.w, h.w));
            }
        }
    } else {
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d < D) {
            const float b = branch[static_cast<size_t>(m) * D + d];
            const float* src = H_in + static_cast<size_t>(m) * 4u * D;
            float*       dst = H_out + static_cast<size_t>(m) * 4u * D;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                dst[c * D + d] = fmaf(g[c], b, src[c * D + d]);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Core device body shared by `k_hy41_ihc_pre_norm`, `k_hy41_ihc_super_fused`, and
 * `k_hy41_hc_head_collapse`.
 * Identical per-row reduction order for every M >= 1 -> strict Law-7 0-ULP `M=1 == M=2..16`,
 * AND 0-ULP bit-identical between `super_fused` and `post_expand` + `pre_norm`! */
template <bool DO_POST, uint32_t GATES>
static __device__ __forceinline__ void hy41_ihc_row_body(
    const float* __restrict__ H_in,        /* [M, 4, D] */
    const float* __restrict__ prev_branch, /* [M, D] (used if DO_POST) */
    const float* __restrict__ prev_post,   /* [M, 4] (used if DO_POST) */
    const float* __restrict__ hc_fn,       /* [GATES, 4*D] F32 */
    const float* __restrict__ hc_base,     /* [GATES] F32 */
    const float* __restrict__ hc_scale,    /* [GATES == 8 ? 2 : 1] F32 */
    const float* __restrict__ norm_w,      /* [D] F32 */
    float*       __restrict__ H_out,       /* [M, 4, D] (used if DO_POST; may alias H_in) */
    float*       __restrict__ x_norm_out,  /* [M, D] */
    float*       __restrict__ post_out,    /* [M, 4] (nullable; written if GATES == 8) */
    uint32_t m, uint32_t D, float rms_eps, float hc_eps)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t warp  = tid >> 5u; /* 0..7 */
    const uint32_t width = 4u * D;

    __shared__ float s_red[9][8];
    __shared__ float s_gate[8];
    __shared__ float s_u[4096]; /* holds collapsed u[D] in SMEM for D <= 4096 (Hy4.1 D=3072) */

    float sq = 0.0f;
    float dp[GATES];
    #pragma unroll
    for (uint32_t g = 0u; g < GATES; ++g) dp[g] = 0.0f;

    const float* h_in_row = H_in + static_cast<size_t>(m) * width;
    float* h_out_row = DO_POST ? (H_out + static_cast<size_t>(m) * width) : nullptr;

    if ((D & 3u) == 0u) {
        const uint32_t dim4   = D >> 2u;
        const uint32_t width4 = D; /* (4 * D) / 4 == D */
        const float4* hp_in  = reinterpret_cast<const float4*>(h_in_row);
        float4*       hp_out = DO_POST ? reinterpret_cast<float4*>(h_out_row) : nullptr;
        const float4* bp     = DO_POST ? (reinterpret_cast<const float4*>(prev_branch) + static_cast<size_t>(m) * dim4) : nullptr;
        const float4* fp     = reinterpret_cast<const float4*>(hc_fn);

        float pg_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (DO_POST) {
            const float4 pg4 = reinterpret_cast<const float4*>(prev_post)[m];
            pg_arr[0] = pg4.x; pg_arr[1] = pg4.y; pg_arr[2] = pg4.z; pg_arr[3] = pg4.w;
        }

        for (uint32_t k4 = tid; k4 < width4; k4 += 256u) {
            float4 xv = hp_in[k4];
            if constexpr (DO_POST) {
                const uint32_t c  = k4 / dim4;
                const uint32_t d4 = k4 - c * dim4;
                const float4 bv   = __ldg(&bp[d4]);
                const float pg    = pg_arr[c];
                xv = make_float4(
                    fmaf(pg, bv.x, xv.x),
                    fmaf(pg, bv.y, xv.y),
                    fmaf(pg, bv.z, xv.z),
                    fmaf(pg, bv.w, xv.w));
                hp_out[k4] = xv;
            }
            sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
            #pragma unroll
            for (uint32_t g = 0u; g < GATES; ++g) {
                const float4 fv = hy41_ld_cs_f4(&fp[static_cast<size_t>(g) * width4 + k4]);
                dp[g] = fmaf(xv.x, fv.x, fmaf(xv.y, fv.y, fmaf(xv.z, fv.z, fmaf(xv.w, fv.w, dp[g]))));
            }
        }
    } else {
        const float* bp = DO_POST ? (prev_branch + static_cast<size_t>(m) * D) : nullptr;
        float pg_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (DO_POST) {
            pg_arr[0] = prev_post[m * 4u + 0u];
            pg_arr[1] = prev_post[m * 4u + 1u];
            pg_arr[2] = prev_post[m * 4u + 2u];
            pg_arr[3] = prev_post[m * 4u + 3u];
        }
        for (uint32_t k = tid; k < width; k += 256u) {
            float xv = h_in_row[k];
            if constexpr (DO_POST) {
                const uint32_t c = k / D;
                const uint32_t d = k - c * D;
                xv = fmaf(pg_arr[c], bp[d], xv);
                h_out_row[k] = xv;
            }
            sq = fmaf(xv, xv, sq);
            #pragma unroll
            for (uint32_t g = 0u; g < GATES; ++g) {
                dp[g] = fmaf(xv, __ldg(&hc_fn[static_cast<size_t>(g) * width + k]), dp[g]);
            }
        }
    }

    sq = hy41_warp_sum(sq);
    if (lane == 0u) s_red[8][warp] = sq;
    #pragma unroll
    for (uint32_t g = 0u; g < GATES; ++g) {
        const float dg = hy41_warp_sum(dp[g]);
        if (lane == 0u) s_red[g][warp] = dg;
    }
    __syncthreads();

    if (warp == 0u) {
        float s_tot = (lane < 8u) ? s_red[8][lane] : 0.0f;
        s_tot = hy41_warp_sum(s_tot);
        const float inv = rsqrtf(s_tot / static_cast<float>(width) + rms_eps);
        #pragma unroll
        for (uint32_t g = 0u; g < GATES; ++g) {
            float d_tot = (lane < 8u) ? s_red[g][lane] : 0.0f;
            d_tot = hy41_warp_sum(d_tot);
            if (lane == 0u) {
                const float v  = hy41_sigmoid((d_tot * inv) * hc_scale[g >> 2u] + hc_base[g]);
                const float gv = ((g >= 4u) ? kHcMagnitude : 1.0f) * v + hc_eps;
                s_gate[g] = gv;
                if constexpr (GATES == 8u) {
                    if (g >= 4u && post_out) post_out[static_cast<size_t>(m) * 4u + (g - 4u)] = gv;
                }
            }
        }
    }
    __syncthreads();

    const float p0 = s_gate[0], p1 = s_gate[1], p2 = s_gate[2], p3 = s_gate[3];
    const float* h_src = DO_POST ? h_out_row : h_in_row;
    float* x_out = x_norm_out + static_cast<size_t>(m) * D;

    /* Pass 2: Collapse 4 streams -> u[d] = sum_c pre[c] * H[c, d] and accumulate mean(u^2) */
    float usq = 0.0f;
    if ((D & 3u) == 0u && D <= 4096u) {
        const uint32_t dim4 = D >> 2u;
        const float4* hs4 = reinterpret_cast<const float4*>(h_src);
        float4* su4 = reinterpret_cast<float4*>(s_u);
        for (uint32_t d4 = tid; d4 < dim4; d4 += 256u) {
            const float4 h0 = hs4[0u * dim4 + d4];
            const float4 h1 = hs4[1u * dim4 + d4];
            const float4 h2 = hs4[2u * dim4 + d4];
            const float4 h3 = hs4[3u * dim4 + d4];
            const float4 uv = make_float4(
                fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
                fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
                fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
            su4[d4] = uv;
            usq = fmaf(uv.x, uv.x, fmaf(uv.y, uv.y, fmaf(uv.z, uv.z, fmaf(uv.w, uv.w, usq))));
        }
    } else {
        for (uint32_t d = tid; d < D; d += 256u) {
            const float u = fmaf(p0, h_src[0u * D + d],
                            fmaf(p1, h_src[1u * D + d],
                            fmaf(p2, h_src[2u * D + d], p3 * h_src[3u * D + d])));
            if (D <= 4096u) s_u[d] = u;
            usq = fmaf(u, u, usq);
        }
    }
    usq = hy41_warp_sum(usq);
    if (lane == 0u) s_red[0][warp] = usq;
    __syncthreads();
    if (tid == 0u) {
        const float tot = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                          s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
        s_red[0][0] = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float ninv = s_red[0][0];

    /* Pass 3: RMSNorm(u, norm_w) -> x_norm_out */
    if ((D & 3u) == 0u && D <= 4096u) {
        const uint32_t dim4 = D >> 2u;
        const float4* su4 = reinterpret_cast<const float4*>(s_u);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        float4* xo4       = reinterpret_cast<float4*>(x_out);
        for (uint32_t d4 = tid; d4 < dim4; d4 += 256u) {
            const float4 uv = su4[d4];
            const float4 wv = __ldg(&nw4[d4]);
            xo4[d4] = make_float4(
                uv.x * ninv * wv.x,
                uv.y * ninv * wv.y,
                uv.z * ninv * wv.z,
                uv.w * ninv * wv.w);
        }
    } else if (D <= 4096u) {
        for (uint32_t d = tid; d < D; d += 256u) {
            x_out[d] = s_u[d] * ninv * __ldg(&norm_w[d]);
        }
    } else {
        for (uint32_t d = tid; d < D; d += 256u) {
            const float u = fmaf(p0, h_src[0u * D + d],
                            fmaf(p1, h_src[1u * D + d],
                            fmaf(p2, h_src[2u * D + d], p3 * h_src[3u * D + d])));
            x_out[d] = u * ninv * __ldg(&norm_w[d]);
        }
    }
}

/* iHC Pre-Norm: `H [M, 4, D]` -> `post [M, 4]` + `x_norm [M, D]` */
__global__ __launch_bounds__(256, 2) void k_hy41_ihc_pre_norm(
    const float* __restrict__ H,          /* [M, 4, D] */
    const float* __restrict__ hc_fn,      /* [8, 4*D] F32 */
    const float* __restrict__ hc_base,    /* [8] F32 */
    const float* __restrict__ hc_scale,   /* [2] F32 */
    const float* __restrict__ norm_w,     /* [D] F32 */
    float*       __restrict__ x_norm_out, /* [M, D] */
    float*       __restrict__ post_out,   /* [M, 4] */
    uint32_t M, uint32_t D, float rms_eps, float hc_eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }
    hy41_ihc_row_body<false, 8u>(
        H, nullptr, nullptr, hc_fn, hc_base, hc_scale, norm_w,
        nullptr, x_norm_out, post_out, m, D, rms_eps, hc_eps);
    BE_PDL_TAIL();
}

/* Super-iHC Fused: `post_expand(prev_branch, prev_post)` -> updated `H_out` +
 * next sublayer `pre_norm(next_fn, next_base, next_scale, next_norm_w)` -> `next_post` + `x_norm`
 * in ONE launch (eliminates 1 full `H [M, 4, 3072]` DRAM round-trip per sublayer!).
 * Supports in-place (`H_out == H_in`) and matches `post_expand + pre_norm` bit-for-bit! */
__global__ __launch_bounds__(256, 2) void k_hy41_ihc_super_fused(
    const float* __restrict__ H_in,        /* [M, 4, D] */
    const float* __restrict__ prev_branch, /* [M, D] */
    const float* __restrict__ prev_post,   /* [M, 4] */
    const float* __restrict__ next_fn,     /* [8, 4*D] F32 */
    const float* __restrict__ next_base,   /* [8] F32 */
    const float* __restrict__ next_scale,  /* [2] F32 */
    const float* __restrict__ next_norm_w, /* [D] F32 */
    float*       __restrict__ H_out,       /* [M, 4, D] (may alias H_in) */
    float*       __restrict__ x_norm_out,  /* [M, D] */
    float*       __restrict__ next_post,   /* [M, 4] */
    uint32_t M, uint32_t D, float rms_eps, float hc_eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }
    hy41_ihc_row_body<true, 8u>(
        H_in, prev_branch, prev_post, next_fn, next_base, next_scale, next_norm_w,
        H_out, x_norm_out, next_post, m, D, rms_eps, hc_eps);
    BE_PDL_TAIL();
}

/* Final `hc_head` 4-gate collapse + final `RMSNorm(u, model.norm.weight, 1e-5f)` -> `x_final [M, D]` */
__global__ __launch_bounds__(256, 2) void k_hy41_hc_head_collapse(
    const float* __restrict__ H,            /* [M, 4, D] */
    const float* __restrict__ hc_head_fn,   /* [4, 4*D] F32 */
    const float* __restrict__ hc_head_base, /* [4] F32 */
    const float* __restrict__ hc_head_scale,/* [1] F32 */
    const float* __restrict__ final_norm_w, /* [D] F32 */
    float*       __restrict__ x_final_out,  /* [M, D] */
    uint32_t M, uint32_t D, float rms_eps, float hc_eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }
    hy41_ihc_row_body<false, 4u>(
        H, nullptr, nullptr, hc_head_fn, hc_head_base, hc_head_scale, final_norm_w,
        nullptr, x_final_out, nullptr, m, D, rms_eps, hc_eps);
    BE_PDL_TAIL();
}

/* Bonus fused last-layer post_expand + hc_head_collapse -> `x_final [M, D]` in ONE launch */
__global__ __launch_bounds__(256, 2) void k_hy41_ihc_super_fused_head(
    const float* __restrict__ H_in,         /* [M, 4, D] */
    const float* __restrict__ prev_branch,  /* [M, D] */
    const float* __restrict__ prev_post,    /* [M, 4] */
    const float* __restrict__ hc_head_fn,   /* [4, 4*D] F32 */
    const float* __restrict__ hc_head_base, /* [4] F32 */
    const float* __restrict__ hc_head_scale,/* [1] F32 */
    const float* __restrict__ final_norm_w, /* [D] F32 */
    float*       __restrict__ H_out,        /* [M, 4, D] (may alias H_in) */
    float*       __restrict__ x_final_out,  /* [M, D] */
    uint32_t M, uint32_t D, float rms_eps, float hc_eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }
    hy41_ihc_row_body<true, 4u>(
        H_in, prev_branch, prev_post, hc_head_fn, hc_head_base, hc_head_scale, final_norm_w,
        H_out, x_final_out, nullptr, m, D, rms_eps, hc_eps);
    BE_PDL_TAIL();
}

/* ============================================================================
 * 2. Absorbed Gated Sandwich MLA + SWA-512 + DSA + Compressed Indexer
 * ============================================================================ */

/* Trailing-64 Interleaved RoPE on `[M, H, head_dim]` (offset `head_dim - 64`)
 * `(xe, xo) -> (xe*c - xo*s, xo*c + xe*s)` at `pos = (d_start_pos ? *d_start_pos : start_pos) + m`. */
__global__ __launch_bounds__(256, 4) void k_hy41_rope_interleaved_tail64(
    float*       __restrict__ x,           /* [M, H, head_dim] in-place */
    const float* __restrict__ inv_freq,    /* [32] F32 (nullable -> computes from theta) */
    uint32_t M, uint32_t H, uint32_t head_dim,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float theta)
{
    BE_PDL_ENTRY();
    const uint32_t total = M * H * 32u;
    const uint32_t idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total || head_dim < 64u) { BE_PDL_TAIL(); return; }

    const uint32_t pair = idx & 31u;
    const uint32_t mh   = idx >> 5u;
    const uint32_t m    = mh / H;
    const uint32_t h    = mh - m * H;
    const uint32_t base_pos = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
    const double ang = static_cast<double>(base_pos + m) * hy41_rope_inv_freq(inv_freq, theta, pair);
    float s, c;
    hy41_sincos_zerostack(ang, s, c);

    float* p = x + (static_cast<size_t>(m) * H + h) * head_dim + (head_dim - 64u) + pair * 2u;
    const float xe = p[0];
    const float xo = p[1];
    p[0] = xe * c - xo * s;
    p[1] = xo * c + xe * s;
    BE_PDL_TAIL();
}

/* Fused `kv_a_out [M, 576]` (`c_kv_raw[512] | k_pe_raw[64]`) ->
 * `RMSNorm(c_kv_raw, kv_a_norm, 1e-5f)` + trailing-64 interleaved RoPE on `k_pe_raw` ->
 * write compressed latent into FP8-g32 (`kv_mode == 0`) or BF16 (`kv_mode == 1`) KV cache
 * (and optional F32 outputs `d_ckv_out` / `d_kpe_out`).
 * Grid: `M`, Block: `256` (8 warps; warp w owns c_kv blocks w and w+8 for exact 32-elem FP8 scales!). */
__global__ __launch_bounds__(256, 4) void k_hy41_kv_norm_rope_cache(
    const float*   __restrict__ kv_a_out,    /* [M, kv_a_stride] (`>= 576`) */
    const float*   __restrict__ kv_a_norm,   /* [512] F32 */
    const float*   __restrict__ inv_freq,    /* [32] F32 (nullable -> theta) */
    void*          __restrict__ d_ckv_cache, /* FP8: u8[cap,512], BF16: bf16[cap,512] */
    float*         __restrict__ d_ckv_scale, /* FP8: f32[cap,16], BF16: nullptr */
    void*          __restrict__ d_kpe_cache, /* FP8: u8[cap,64],  BF16: bf16[cap,64] */
    float*         __restrict__ d_kpe_scale, /* FP8: f32[cap,2],  BF16: nullptr */
    float*         __restrict__ d_ckv_out,   /* optional [M, 512] F32 (nullable) */
    float*         __restrict__ d_kpe_out,   /* optional [M, 64]  F32 (nullable) */
    uint32_t M, uint32_t kv_a_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t ring_cap, uint32_t slot,
    uint32_t kv_mode, float theta, float rms_eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }
    const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    if (ring_cap == 0u && pos >= max_seq) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u; /* 0..7 */
    const uint32_t stride = (kv_a_stride >= kKvADim) ? kv_a_stride : kKvADim;
    const float* src = kv_a_out + static_cast<size_t>(m) * stride;

    __shared__ float s_sq[8];
    __shared__ float s_kpe[64];

    /* 1. Load c_kv_raw[512]: warp w handles block w (w*32+lane) and block w+8 ((w+8)*32+lane) */
    const uint32_t idx0 = warp * 32u + lane;
    const uint32_t idx1 = (warp + 8u) * 32u + lane;
    const float v0 = src[idx0];
    const float v1 = src[idx1];
    const float wsq = hy41_warp_sum(fmaf(v0, v0, v1 * v1));
    if (lane == 0u) s_sq[warp] = wsq;

    /* Overlap k_pe interleaved RoPE on warp 0 before the single barrier */
    if (warp == 0u) {
        const float* kp_src = src + kKvLoraRank;
        const double ang = static_cast<double>(pos) * hy41_rope_inv_freq(inv_freq, theta, lane);
        float s, c;
        hy41_sincos_zerostack(ang, s, c);
        const float xe = kp_src[lane * 2u];
        const float xo = kp_src[lane * 2u + 1u];
        s_kpe[lane * 2u]      = xe * c - xo * s;
        s_kpe[lane * 2u + 1u] = xo * c + xe * s;
    }
    __syncthreads();

    const float tot_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(kKvLoraRank) + rms_eps);
    const float n0 = v0 * inv_rms * __ldg(&kv_a_norm[idx0]);
    const float n1 = v1 * inv_rms * __ldg(&kv_a_norm[idx1]);

    if (d_ckv_out) {
        d_ckv_out[static_cast<size_t>(m) * kKvLoraRank + idx0] = n0;
        d_ckv_out[static_cast<size_t>(m) * kKvLoraRank + idx1] = n1;
    }

    const uint32_t row_cap   = (ring_cap > 0u) ? ring_cap : max_seq;
    const uint32_t cache_pos = (ring_cap > 0u) ? (pos % ring_cap) : pos;
    const size_t   cache_row = static_cast<size_t>(slot) * row_cap + cache_pos;

    if (kv_mode == kKvModeFp8G32) {
        uint8_t* dst_ckv = reinterpret_cast<uint8_t*>(d_ckv_cache) + cache_row * kKvLoraRank;
        float*   dst_csc = d_ckv_scale + cache_row * 16u;

        const float amax0 = hy41_warp_max(fabsf(n0));
        const float sc0   = (amax0 > 0.0f) ? (amax0 / 448.0f) : 1.0f;
        const float inv0  = (amax0 > 0.0f) ? (448.0f / amax0) : 0.0f;
        dst_ckv[idx0] = hy41_f32_to_fp8_e4m3(n0 * inv0);
        if (lane == 0u) dst_csc[warp] = sc0;

        const float amax1 = hy41_warp_max(fabsf(n1));
        const float sc1   = (amax1 > 0.0f) ? (amax1 / 448.0f) : 1.0f;
        const float inv1  = (amax1 > 0.0f) ? (448.0f / amax1) : 0.0f;
        dst_ckv[idx1] = hy41_f32_to_fp8_e4m3(n1 * inv1);
        if (lane == 0u) dst_csc[warp + 8u] = sc1;

        if (warp < 2u) {
            const uint32_t kidx = warp * 32u + lane;
            const float kv = s_kpe[kidx];
            if (d_kpe_out) d_kpe_out[static_cast<size_t>(m) * kQkRopeDim + kidx] = kv;
            const float kamax = hy41_warp_max(fabsf(kv));
            const float ksc   = (kamax > 0.0f) ? (kamax / 448.0f) : 1.0f;
            const float kinv  = (kamax > 0.0f) ? (448.0f / kamax) : 0.0f;
            reinterpret_cast<uint8_t*>(d_kpe_cache)[cache_row * kQkRopeDim + kidx] =
                hy41_f32_to_fp8_e4m3(kv * kinv);
            if (lane == 0u) d_kpe_scale[cache_row * 2u + warp] = ksc;
        }
    } else {
        __nv_bfloat16* dst_ckv = reinterpret_cast<__nv_bfloat16*>(d_ckv_cache) + cache_row * kKvLoraRank;
        dst_ckv[idx0] = __float2bfloat16_rn(n0);
        dst_ckv[idx1] = __float2bfloat16_rn(n1);
        if (warp < 2u) {
            const uint32_t kidx = warp * 32u + lane;
            const float kv = s_kpe[kidx];
            if (d_kpe_out) d_kpe_out[static_cast<size_t>(m) * kQkRopeDim + kidx] = kv;
            reinterpret_cast<__nv_bfloat16*>(d_kpe_cache)[cache_row * kQkRopeDim + kidx] =
                __float2bfloat16_rn(kv);
        }
    }
    BE_PDL_TAIL();
}

/* Absorbed MLA Query Transform:
 *   `q_abs[m, h, r] = dot(q_nope[m, h, 0..191], W_UK[h, r, 0..191])`  (r in 0..511)
 *   Optional `q_pe_out [M, H_loc, 64]`: copies (or applies trailing-64 interleaved RoPE to)
 *   `q_in[m, h, 192..255]` when `q_pe_out != nullptr && q_stride >= 256`.
 * Fast M=1 kernel (`grid = (32, H_loc, 1)`, `block = 128`, 4 warps x 4 ranks = 16 ranks/CTA).
 * Non-volatile L1::no_allocate 128-bit streaming loads (`hy41_ld_na_u4`) for full Blackwell MLP!
 * Exact 24-lane x 8-elem reduction tree matches `k_hy41_mla_q_absorb_m8` 0-ULP! */
__global__ __launch_bounds__(128, 6) void k_hy41_mla_q_absorb(
    const float*         __restrict__ q_in,        /* [M, H_loc, q_stride] (256 or 192) */
    const __nv_bfloat16* __restrict__ w_uk,        /* [H_loc, 512, 192] BF16 */
    const float*         __restrict__ inv_freq,    /* [32] F32 (nullable) */
    float*               __restrict__ q_abs_out,   /* [M, H_loc, 512] F32 */
    float*               __restrict__ q_pe_out,    /* [M, H_loc, 64] F32 (nullable) */
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float theta, uint32_t apply_rope)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = blockIdx.x * 16u + warp * 4u;
    const uint32_t h    = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    if (h >= H_loc || m >= M) { BE_PDL_TAIL(); return; }

    const uint32_t qst = (q_stride >= kQkNopeDim) ? q_stride : kQkHeadDim;
    const float* q_row = q_in + (static_cast<size_t>(m) * H_loc + h) * qst;

    if (blockIdx.x == 0u && threadIdx.x < 32u && q_pe_out != nullptr && qst >= kQkHeadDim) {
        const uint32_t pair = threadIdx.x;
        const float xe = q_row[kQkNopeDim + pair * 2u];
        const float xo = q_row[kQkNopeDim + pair * 2u + 1u];
        float* dst_pe = q_pe_out + (static_cast<size_t>(m) * H_loc + h) * kQkRopeDim;
        if (apply_rope != 0u) {
            const uint32_t base_pos = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
            const double ang = static_cast<double>(base_pos + m) * hy41_rope_inv_freq(inv_freq, theta, pair);
            float s, c;
            hy41_sincos_zerostack(ang, s, c);
            dst_pe[pair * 2u]      = xe * c - xo * s;
            dst_pe[pair * 2u + 1u] = xo * c + xe * s;
        } else {
            dst_pe[pair * 2u]      = xe;
            dst_pe[pair * 2u + 1u] = xo;
        }
    }

    if (r0 >= kKvLoraRank) { BE_PDL_TAIL(); return; }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (lane < 24u) {
        const float4* q4 = reinterpret_cast<const float4*>(q_row);
        const float4 qv0 = __ldg(&q4[lane * 2u]);
        const float4 qv1 = __ldg(&q4[lane * 2u + 1u]);
        const uint4* wbase = reinterpret_cast<const uint4*>(w_uk) +
                             (static_cast<size_t>(h) * kKvLoraRank + r0) * 24u;
        const uint4 raw0 = hy41_ld_na_u4(&wbase[ 0u + lane]);
        const uint4 raw1 = hy41_ld_na_u4(&wbase[24u + lane]);
        const uint4 raw2 = hy41_ld_na_u4(&wbase[48u + lane]);
        const uint4 raw3 = hy41_ld_na_u4(&wbase[72u + lane]);
        float wf[8];
        hy41_unpack8_bf16(raw0, wf);
        acc0 = fmaf(qv0.x, wf[0], fmaf(qv0.y, wf[1], fmaf(qv0.z, wf[2], fmaf(qv0.w, wf[3],
               fmaf(qv1.x, wf[4], fmaf(qv1.y, wf[5], fmaf(qv1.z, wf[6], qv1.w * wf[7])))))));
        hy41_unpack8_bf16(raw1, wf);
        acc1 = fmaf(qv0.x, wf[0], fmaf(qv0.y, wf[1], fmaf(qv0.z, wf[2], fmaf(qv0.w, wf[3],
               fmaf(qv1.x, wf[4], fmaf(qv1.y, wf[5], fmaf(qv1.z, wf[6], qv1.w * wf[7])))))));
        hy41_unpack8_bf16(raw2, wf);
        acc2 = fmaf(qv0.x, wf[0], fmaf(qv0.y, wf[1], fmaf(qv0.z, wf[2], fmaf(qv0.w, wf[3],
               fmaf(qv1.x, wf[4], fmaf(qv1.y, wf[5], fmaf(qv1.z, wf[6], qv1.w * wf[7])))))));
        hy41_unpack8_bf16(raw3, wf);
        acc3 = fmaf(qv0.x, wf[0], fmaf(qv0.y, wf[1], fmaf(qv0.z, wf[2], fmaf(qv0.w, wf[3],
               fmaf(qv1.x, wf[4], fmaf(qv1.y, wf[5], fmaf(qv1.z, wf[6], qv1.w * wf[7])))))));
    }
    acc0 = hy41_warp_sum(acc0);
    acc1 = hy41_warp_sum(acc1);
    acc2 = hy41_warp_sum(acc2);
    acc3 = hy41_warp_sum(acc3);
    if (lane == 0u) {
        const size_t o = (static_cast<size_t>(m) * H_loc + h) * kKvLoraRank + r0;
        q_abs_out[o + 0u] = acc0;
        q_abs_out[o + 1u] = acc1;
        q_abs_out[o + 2u] = acc2;
        q_abs_out[o + 3u] = acc3;
    }
    BE_PDL_TAIL();
}

/* Weight-reusing BM=8 Absorbed MLA Query Transform for M = 2..16 (reads W_UK 1.0x per 8 tokens!)
 * Produces LITERAL 0-ULP bit-identical output to `k_hy41_mla_q_absorb` (Law-7!).
 * Grid: `dim3(512 / 4 = 128, H_loc, (M + 7) / 8)`, Block: `128` (4 warps = 4 ranks/CTA). */
__global__ __launch_bounds__(128, 4) void k_hy41_mla_q_absorb_m8(
    const float*         __restrict__ q_in,
    const __nv_bfloat16* __restrict__ w_uk,
    const float*         __restrict__ inv_freq,
    float*               __restrict__ q_abs_out,
    float*               __restrict__ q_pe_out,
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float theta, uint32_t apply_rope)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 8u;
    if (h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t qst = (q_stride >= kQkNopeDim) ? q_stride : kQkHeadDim;
    const uint32_t mn  = min(8u, M - m0);

    if (blockIdx.x == 0u && q_pe_out != nullptr && qst >= kQkHeadDim) {
        const uint32_t base_pos = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
        for (uint32_t mi = warp; mi < mn; mi += 4u) {
            const uint32_t m = m0 + mi;
            const float* q_row = q_in + (static_cast<size_t>(m) * H_loc + h) * qst;
            const float xe = q_row[kQkNopeDim + lane * 2u];
            const float xo = q_row[kQkNopeDim + lane * 2u + 1u];
            float* dst_pe = q_pe_out + (static_cast<size_t>(m) * H_loc + h) * kQkRopeDim;
            if (apply_rope != 0u) {
                const double ang = static_cast<double>(base_pos + m) * hy41_rope_inv_freq(inv_freq, theta, lane);
                float s, c;
                hy41_sincos_zerostack(ang, s, c);
                dst_pe[lane * 2u]      = xe * c - xo * s;
                dst_pe[lane * 2u + 1u] = xo * c + xe * s;
            } else {
                dst_pe[lane * 2u]      = xe;
                dst_pe[lane * 2u + 1u] = xo;
            }
        }
    }

    if (r >= kKvLoraRank) { BE_PDL_TAIL(); return; }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < 24u) {
        const uint4* wbase = reinterpret_cast<const uint4*>(w_uk) +
                             (static_cast<size_t>(h) * kKvLoraRank + r) * 24u;
        float wf[8];
        hy41_unpack8_bf16(hy41_ld_cs_u4(&wbase[lane]), wf);
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            if (mi < mn) {
                const float* q_row = q_in + (static_cast<size_t>(m0 + mi) * H_loc + h) * qst;
                const float4* q4 = reinterpret_cast<const float4*>(q_row);
                const float4 qv0 = __ldg(&q4[lane * 2u]);
                const float4 qv1 = __ldg(&q4[lane * 2u + 1u]);
                acc[mi] = fmaf(qv0.x, wf[0], fmaf(qv0.y, wf[1], fmaf(qv0.z, wf[2], fmaf(qv0.w, wf[3],
                          fmaf(qv1.x, wf[4], fmaf(qv1.y, wf[5], fmaf(qv1.z, wf[6], qv1.w * wf[7])))))));
            }
        }
    }
    #pragma unroll
    for (uint32_t mi = 0u; mi < 8u; ++mi) {
        const float s = hy41_warp_sum(acc[mi]);
        if (lane == 0u && mi < mn) {
            q_abs_out[(static_cast<size_t>(m0 + mi) * H_loc + h) * kKvLoraRank + r] = s;
        }
    }
    BE_PDL_TAIL();
}

/* F32-weight variant of `k_hy41_mla_q_absorb` (for callers storing W_UK in FP32) */
__global__ __launch_bounds__(128, 6) void k_hy41_mla_q_absorb_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ w_uk_f32, /* [H_loc, 512, 192] F32 */
    const float* __restrict__ inv_freq,
    float*       __restrict__ q_abs_out,
    float*       __restrict__ q_pe_out,
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float theta, uint32_t apply_rope)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = blockIdx.x * 8u + warp * 2u;
    const uint32_t h    = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    if (h >= H_loc || m >= M) { BE_PDL_TAIL(); return; }

    const uint32_t qst = (q_stride >= kQkNopeDim) ? q_stride : kQkHeadDim;
    const float* q_row = q_in + (static_cast<size_t>(m) * H_loc + h) * qst;

    if (blockIdx.x == 0u && threadIdx.x < 32u && q_pe_out != nullptr && qst >= kQkHeadDim) {
        const uint32_t pair = threadIdx.x;
        const float xe = q_row[kQkNopeDim + pair * 2u];
        const float xo = q_row[kQkNopeDim + pair * 2u + 1u];
        float* dst_pe = q_pe_out + (static_cast<size_t>(m) * H_loc + h) * kQkRopeDim;
        if (apply_rope != 0u) {
            const uint32_t base_pos = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
            const double ang = static_cast<double>(base_pos + m) * hy41_rope_inv_freq(inv_freq, theta, pair);
            float s, c;
            hy41_sincos_zerostack(ang, s, c);
            dst_pe[pair * 2u]      = xe * c - xo * s;
            dst_pe[pair * 2u + 1u] = xo * c + xe * s;
        } else {
            dst_pe[pair * 2u]      = xe;
            dst_pe[pair * 2u + 1u] = xo;
        }
    }

    if (r0 >= kKvLoraRank) { BE_PDL_TAIL(); return; }
    float acc0 = 0.0f, acc1 = 0.0f;
    if (lane < 24u) {
        const float4* q4 = reinterpret_cast<const float4*>(q_row);
        const float4 qv0 = __ldg(&q4[lane * 2u]);
        const float4 qv1 = __ldg(&q4[lane * 2u + 1u]);
        const float4* w4_0 = reinterpret_cast<const float4*>(w_uk_f32 + (static_cast<size_t>(h) * kKvLoraRank + r0) * kQkNopeDim);
        const float4* w4_1 = w4_0 + 48u;
        const float4 wa0 = hy41_ld_cs_f4(&w4_0[lane * 2u]);
        const float4 wa1 = hy41_ld_cs_f4(&w4_0[lane * 2u + 1u]);
        const float4 wb0 = hy41_ld_cs_f4(&w4_1[lane * 2u]);
        const float4 wb1 = hy41_ld_cs_f4(&w4_1[lane * 2u + 1u]);
        acc0 = fmaf(qv0.x, wa0.x, fmaf(qv0.y, wa0.y, fmaf(qv0.z, wa0.z, fmaf(qv0.w, wa0.w,
               fmaf(qv1.x, wa1.x, fmaf(qv1.y, wa1.y, fmaf(qv1.z, wa1.z, qv1.w * wa1.w)))))));
        acc1 = fmaf(qv0.x, wb0.x, fmaf(qv0.y, wb0.y, fmaf(qv0.z, wb0.z, fmaf(qv0.w, wb0.w,
               fmaf(qv1.x, wb1.x, fmaf(qv1.y, wb1.y, fmaf(qv1.z, wb1.z, qv1.w * wb1.w)))))));
    }
    acc0 = hy41_warp_sum(acc0);
    acc1 = hy41_warp_sum(acc1);
    if (lane == 0u) {
        const size_t o = (static_cast<size_t>(m) * H_loc + h) * kKvLoraRank + r0;
        q_abs_out[o]      = acc0;
        q_abs_out[o + 1u] = acc1;
    }
    BE_PDL_TAIL();
}

/* Batched Blackwell BF16 HMMA Tensor Core Prefill `q_absorb` (M > 16, zero cuBLAS dep!).
 * Tiles BM=32 x BN=64 x K=192 per CTA (37.5 KiB SMEM -> 2 CTAs/SM, 16 FP32 accs/thread, 0 spills!).
 * Grid: `dim3(512 / 64 = 8, H_loc, (M + 31) / 32)`, Block: `128`. */
__global__ __launch_bounds__(128, 2) void k_hy41_mla_q_absorb_prefill(
    const float*         __restrict__ q_in,
    const __nv_bfloat16* __restrict__ w_uk,
    const float*         __restrict__ inv_freq,
    float*               __restrict__ q_abs_out,
    float*               __restrict__ q_pe_out,
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float theta, uint32_t apply_rope)
{
    BE_PDL_ENTRY();
    const uint32_t n0   = blockIdx.x * 64u;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 32u;
    if (n0 >= kKvLoraRank || h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5u;   /* 0..3 */
    const uint32_t m_wid = wid >> 1u;   /* 0..1 -> 16 rows */
    const uint32_t n_wid = wid & 1u;    /* 0..1 -> 32 cols (4 n8 tiles) */
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;  /* 0..7 */
    const uint32_t t     = lane & 3u;   /* 0..3 */
    const uint32_t qst   = (q_stride >= kQkNopeDim) ? q_stride : kQkHeadDim;
    const uint32_t mn    = min(32u, M - m0);

    if (blockIdx.x == 0u && q_pe_out != nullptr && qst >= kQkHeadDim) {
        const uint32_t base_pos = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
        for (uint32_t mi = wid; mi < mn; mi += 4u) {
            const uint32_t m = m0 + mi;
            const float* q_row = q_in + (static_cast<size_t>(m) * H_loc + h) * qst;
            const float xe = q_row[kQkNopeDim + lane * 2u];
            const float xo = q_row[kQkNopeDim + lane * 2u + 1u];
            float* dst_pe = q_pe_out + (static_cast<size_t>(m) * H_loc + h) * kQkRopeDim;
            if (apply_rope != 0u) {
                const double ang = static_cast<double>(base_pos + m) * hy41_rope_inv_freq(inv_freq, theta, lane);
                float s, c;
                hy41_sincos_zerostack(ang, s, c);
                dst_pe[lane * 2u]      = xe * c - xo * s;
                dst_pe[lane * 2u + 1u] = xo * c + xe * s;
            } else {
                dst_pe[lane * 2u]      = xe;
                dst_pe[lane * 2u + 1u] = xo;
            }
        }
    }

    __shared__ __nv_bfloat16 sm_q[32][200]; /* 12.8 KiB */
    __shared__ __nv_bfloat16 sm_w[64][200]; /* 25.6 KiB -> 38.4 KiB total */

    /* Load Q_nope[m0..m0+31, h, 192] F32 -> BF16 SMEM (32 * 48 float4s = 1536 -> 12/thread) */
    for (uint32_t i = tid; i < 32u * 48u; i += 128u) {
        const uint32_t r  = i / 48u;
        const uint32_t c4 = i - r * 48u;
        uint2 pk = make_uint2(0u, 0u);
        if (r < mn) {
            const float4 qv = reinterpret_cast<const float4*>(
                q_in + (static_cast<size_t>(m0 + r) * H_loc + h) * qst)[c4];
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(qv.x, qv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(qv.z, qv.w);
            pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                            *reinterpret_cast<const uint32_t*>(&p1));
        }
        reinterpret_cast<uint2*>(&sm_q[r][0])[c4] = pk;
    }

    /* Load W_UK[h, n0..n0+63, 192] BF16 -> SMEM (64 * 24 uint4s = 1536 -> 12/thread) */
    for (uint32_t i = tid; i < 64u * 24u; i += 128u) {
        const uint32_t r  = i / 24u;
        const uint32_t c8 = i - r * 24u;
        reinterpret_cast<uint4*>(&sm_w[r][0])[c8] =
            hy41_ld_cs_u4(&reinterpret_cast<const uint4*>(
                w_uk + (static_cast<size_t>(h) * kKvLoraRank + n0 + r) * kQkNopeDim)[c8]);
    }
    __syncthreads();

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll 4
    for (uint32_t ks = 0u; ks < 12u; ++ks) {
        const uint32_t kcol = ks * 16u;
        uint32_t a0, a1, a2, a3;
        hy41_ldmatrix_x4(a0, a1, a2, a3, &sm_q[m_wid * 16u + (lane & 15u)][kcol + ((lane >> 4u) << 3u)]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            uint32_t b0, b1;
            hy41_ldmatrix_x2(b0, b1, &sm_w[n_wid * 32u + nt * 8u + (lane & 7u)][kcol + (((lane >> 3u) & 1u) << 3u)]);
            hy41_mma_bf16_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
        }
    }
#endif

    const uint32_t rm0 = m0 + m_wid * 16u + g;
    const uint32_t rm8 = rm0 + 8u;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col0 = n0 + n_wid * 32u + nt * 8u + t * 2u;
        if (rm0 < M) {
            float* dst0 = q_abs_out + (static_cast<size_t>(rm0) * H_loc + h) * kKvLoraRank + col0;
            dst0[0] = d0[nt];
            dst0[1] = d1[nt];
        }
        if (rm8 < M) {
            float* dst8 = q_abs_out + (static_cast<size_t>(rm8) * H_loc + h) * kKvLoraRank + col0;
            dst8[0] = d2[nt];
            dst8[1] = d3[nt];
        }
    }
    BE_PDL_TAIL();
}

/* Load-time BF16 -> FP8-g32 (E4M3 + per-32 BF16 scale) quantizer for W_UK / W_UV (1.88x less DRAM!).
 * Grid: `(total_blocks + 7) / 8` (8 warps = 8 blocks of 32 elems per CTA), Block: `256`. */
__global__ __launch_bounds__(256, 4) void k_hy41_quant_bf16_to_fp8_g32(
    const __nv_bfloat16* __restrict__ src,    /* [rows, K] BF16 (K % 32 == 0) */
    uint8_t*             __restrict__ dst_q,  /* [rows, K] FP8 E4M3 */
    __nv_bfloat16*       __restrict__ dst_sc, /* [rows, K / 32] BF16 */
    size_t total_blocks)
{
    const size_t blk = static_cast<size_t>(blockIdx.x) * 8ULL + (threadIdx.x >> 5u);
    if (blk >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const size_t idx = blk * 32ULL + lane;
    const float v = __bfloat162float(src[idx]);
    const float amax = hy41_warp_max(fabsf(v));
    const float sc   = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv  = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    dst_q[idx] = hy41_f32_to_fp8_e4m3(v * inv);
    if (lane == 0u) dst_sc[blk] = __float2bfloat16_rn(sc);
}

/* FP8-g32 Absorbed MLA Query Transform (M=1, 1.88x less DRAM than BF16, 100% 0-ULP == `_fp8_m8`!).
 * 8 half-warps x 2 ranks = 16 ranks/CTA; each half-warp's lanes 0..11 hold 16 E4M3 bytes = 192 elems!
 * Grid: `dim3(512 / 16 = 32, H_loc, 1)`, Block: `128`. */
__global__ __launch_bounds__(128, 6) void k_hy41_mla_q_absorb_fp8(
    const float*         __restrict__ q_in,      /* [M, H_loc, q_stride] */
    const uint8_t*       __restrict__ w_uk_fp8,  /* [H_loc, 512, 192] E4M3 */
    const __nv_bfloat16* __restrict__ w_uk_sc,   /* [H_loc, 512, 6] BF16 */
    const float*         __restrict__ inv_freq,  /* [32] F32 (nullable) */
    float*               __restrict__ q_abs_out, /* [M, H_loc, 512] F32 */
    float*               __restrict__ q_pe_out,  /* [M, H_loc, 64] F32 (nullable) */
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float theta, uint32_t apply_rope)
{
    BE_PDL_ENTRY();
    const uint32_t hw    = threadIdx.x >> 4u; /* 0..7 */
    const uint32_t hlane = threadIdx.x & 15u; /* 0..15 (lanes 0..11 active) */
    const uint32_t r0    = blockIdx.x * 16u + hw * 2u;
    const uint32_t h     = blockIdx.y;
    const uint32_t m     = blockIdx.z;
    if (h >= H_loc || m >= M) { BE_PDL_TAIL(); return; }

    const uint32_t qst = (q_stride >= kQkNopeDim) ? q_stride : kQkHeadDim;
    const float* q_row = q_in + (static_cast<size_t>(m) * H_loc + h) * qst;

    if (blockIdx.x == 0u && threadIdx.x < 32u && q_pe_out != nullptr && qst >= kQkHeadDim) {
        const uint32_t pair = threadIdx.x;
        const float xe = q_row[kQkNopeDim + pair * 2u];
        const float xo = q_row[kQkNopeDim + pair * 2u + 1u];
        float* dst_pe = q_pe_out + (static_cast<size_t>(m) * H_loc + h) * kQkRopeDim;
        if (apply_rope != 0u) {
            const uint32_t base_pos = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
            const double ang = static_cast<double>(base_pos + m) * hy41_rope_inv_freq(inv_freq, theta, pair);
            float s, c;
            hy41_sincos_zerostack(ang, s, c);
            dst_pe[pair * 2u]      = xe * c - xo * s;
            dst_pe[pair * 2u + 1u] = xo * c + xe * s;
        } else {
            dst_pe[pair * 2u]      = xe;
            dst_pe[pair * 2u + 1u] = xo;
        }
    }

    if (r0 >= kKvLoraRank) { BE_PDL_TAIL(); return; }
    float acc0 = 0.0f, acc1 = 0.0f;
    if (hlane < 12u) {
        const float4* q4 = reinterpret_cast<const float4*>(q_row);
        const float4 q0 = __ldg(&q4[hlane * 4u + 0u]);
        const float4 q1 = __ldg(&q4[hlane * 4u + 1u]);
        const float4 q2 = __ldg(&q4[hlane * 4u + 2u]);
        const float4 q3 = __ldg(&q4[hlane * 4u + 3u]);
        const uint4* wb = reinterpret_cast<const uint4*>(w_uk_fp8) +
                          (static_cast<size_t>(h) * kKvLoraRank + r0) * 12u;
        const size_t sc_base = (static_cast<size_t>(h) * kKvLoraRank + r0) * 6u + (hlane >> 1u);
        const uint4 w0 = hy41_ld_na_u4(&wb[ 0u + hlane]);
        const uint4 w1 = hy41_ld_na_u4(&wb[12u + hlane]);
        const float s0 = __bfloat162float(__ldg(&w_uk_sc[sc_base]));
        const float s1 = __bfloat162float(__ldg(&w_uk_sc[sc_base + 6u]));
        acc0 = hy41_dot16_e4m3_f32(w0, q0, q1, q2, q3) * s0;
        acc1 = hy41_dot16_e4m3_f32(w1, q0, q1, q2, q3) * s1;
    }
    acc0 = hy41_hw16_sum(acc0);
    acc1 = hy41_hw16_sum(acc1);
    if (hlane == 0u) {
        const size_t o = (static_cast<size_t>(m) * H_loc + h) * kKvLoraRank + r0;
        q_abs_out[o + 0u] = acc0;
        q_abs_out[o + 1u] = acc1;
    }
    BE_PDL_TAIL();
}

/* Weight-reusing BM=8 FP8-g32 Absorbed MLA Query Transform (M = 2..16, 0-ULP == `_fp8`!).
 * Grid: `dim3(512 / 8 = 64, H_loc, (M + 7) / 8)`, Block: `128` (8 half-warps = 8 ranks/CTA). */
__global__ __launch_bounds__(128, 4) void k_hy41_mla_q_absorb_fp8_m8(
    const float*         __restrict__ q_in,
    const uint8_t*       __restrict__ w_uk_fp8,
    const __nv_bfloat16* __restrict__ w_uk_sc,
    const float*         __restrict__ inv_freq,
    float*               __restrict__ q_abs_out,
    float*               __restrict__ q_pe_out,
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float theta, uint32_t apply_rope)
{
    BE_PDL_ENTRY();
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t hw    = threadIdx.x >> 4u;
    const uint32_t hlane = threadIdx.x & 15u;
    const uint32_t r     = blockIdx.x * 8u + hw;
    const uint32_t h     = blockIdx.y;
    const uint32_t m0    = blockIdx.z * 8u;
    if (h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t qst = (q_stride >= kQkNopeDim) ? q_stride : kQkHeadDim;
    const uint32_t mn  = min(8u, M - m0);

    if (blockIdx.x == 0u && q_pe_out != nullptr && qst >= kQkHeadDim) {
        const uint32_t base_pos = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
        for (uint32_t mi = warp; mi < mn; mi += 4u) {
            const uint32_t m = m0 + mi;
            const float* q_row = q_in + (static_cast<size_t>(m) * H_loc + h) * qst;
            const float xe = q_row[kQkNopeDim + lane * 2u];
            const float xo = q_row[kQkNopeDim + lane * 2u + 1u];
            float* dst_pe = q_pe_out + (static_cast<size_t>(m) * H_loc + h) * kQkRopeDim;
            if (apply_rope != 0u) {
                const double ang = static_cast<double>(base_pos + m) * hy41_rope_inv_freq(inv_freq, theta, lane);
                float s, c;
                hy41_sincos_zerostack(ang, s, c);
                dst_pe[lane * 2u]      = xe * c - xo * s;
                dst_pe[lane * 2u + 1u] = xo * c + xe * s;
            } else {
                dst_pe[lane * 2u]      = xe;
                dst_pe[lane * 2u + 1u] = xo;
            }
        }
    }

    if (r >= kKvLoraRank) { BE_PDL_TAIL(); return; }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (hlane < 12u) {
        const uint4* wb = reinterpret_cast<const uint4*>(w_uk_fp8) +
                          (static_cast<size_t>(h) * kKvLoraRank + r) * 12u;
        const uint4 wv = hy41_ld_na_u4(&wb[hlane]);
        const float sc = __bfloat162float(__ldg(&w_uk_sc[(static_cast<size_t>(h) * kKvLoraRank + r) * 6u + (hlane >> 1u)]));
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            if (mi < mn) {
                const float4* q4 = reinterpret_cast<const float4*>(
                    q_in + (static_cast<size_t>(m0 + mi) * H_loc + h) * qst);
                const float4 q0 = __ldg(&q4[hlane * 4u + 0u]);
                const float4 q1 = __ldg(&q4[hlane * 4u + 1u]);
                const float4 q2 = __ldg(&q4[hlane * 4u + 2u]);
                const float4 q3 = __ldg(&q4[hlane * 4u + 3u]);
                acc[mi] = hy41_dot16_e4m3_f32(wv, q0, q1, q2, q3) * sc;
            }
        }
    }
    #pragma unroll
    for (uint32_t mi = 0u; mi < 8u; ++mi) {
        const float s = hy41_hw16_sum(acc[mi]);
        if (hlane == 0u && mi < mn) {
            q_abs_out[(static_cast<size_t>(m0 + mi) * H_loc + h) * kKvLoraRank + r] = s;
        }
    }
    BE_PDL_TAIL();
}

/* Batched Blackwell HMMA TC Prefill `q_absorb` for FP8-g32 W_UK (M > 16).
 * Grid: `dim3(512 / 64 = 8, H_loc, (M + 31) / 32)`, Block: `128`. */
__global__ __launch_bounds__(128, 2) void k_hy41_mla_q_absorb_fp8_prefill(
    const float*         __restrict__ q_in,
    const uint8_t*       __restrict__ w_uk_fp8,
    const __nv_bfloat16* __restrict__ w_uk_sc,
    const float*         __restrict__ inv_freq,
    float*               __restrict__ q_abs_out,
    float*               __restrict__ q_pe_out,
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float theta, uint32_t apply_rope)
{
    BE_PDL_ENTRY();
    const uint32_t n0   = blockIdx.x * 64u;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 32u;
    if (n0 >= kKvLoraRank || h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5u;
    const uint32_t m_wid = wid >> 1u;
    const uint32_t n_wid = wid & 1u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t qst   = (q_stride >= kQkNopeDim) ? q_stride : kQkHeadDim;
    const uint32_t mn    = min(32u, M - m0);

    if (blockIdx.x == 0u && q_pe_out != nullptr && qst >= kQkHeadDim) {
        const uint32_t base_pos = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
        for (uint32_t mi = wid; mi < mn; mi += 4u) {
            const uint32_t m = m0 + mi;
            const float* q_row = q_in + (static_cast<size_t>(m) * H_loc + h) * qst;
            const float xe = q_row[kQkNopeDim + lane * 2u];
            const float xo = q_row[kQkNopeDim + lane * 2u + 1u];
            float* dst_pe = q_pe_out + (static_cast<size_t>(m) * H_loc + h) * kQkRopeDim;
            if (apply_rope != 0u) {
                const double ang = static_cast<double>(base_pos + m) * hy41_rope_inv_freq(inv_freq, theta, lane);
                float s, c;
                hy41_sincos_zerostack(ang, s, c);
                dst_pe[lane * 2u]      = xe * c - xo * s;
                dst_pe[lane * 2u + 1u] = xo * c + xe * s;
            } else {
                dst_pe[lane * 2u]      = xe;
                dst_pe[lane * 2u + 1u] = xo;
            }
        }
    }

    __shared__ __nv_bfloat16 sm_q[32][200]; /* 12.8 KiB */
    __shared__ __nv_bfloat16 sm_w[64][200]; /* 25.6 KiB */

    for (uint32_t i = tid; i < 32u * 48u; i += 128u) {
        const uint32_t r  = i / 48u;
        const uint32_t c4 = i - r * 48u;
        uint2 pk = make_uint2(0u, 0u);
        if (r < mn) {
            const float4 qv = reinterpret_cast<const float4*>(
                q_in + (static_cast<size_t>(m0 + r) * H_loc + h) * qst)[c4];
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(qv.x, qv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(qv.z, qv.w);
            pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                            *reinterpret_cast<const uint32_t*>(&p1));
        }
        reinterpret_cast<uint2*>(&sm_q[r][0])[c4] = pk;
    }

    /* Dequant 64 x 192 FP8-g32 -> BF16 SMEM (64 * 12 uint4s = 768 -> 6/thread!) */
    for (uint32_t i = tid; i < 64u * 12u; i += 128u) {
        const uint32_t r   = i / 12u;
        const uint32_t c16 = i - r * 12u;
        const size_t wrow  = static_cast<size_t>(h) * kKvLoraRank + n0 + r;
        const uint4 raw = hy41_ld_na_u4(&reinterpret_cast<const uint4*>(w_uk_fp8 + wrow * kQkNopeDim)[c16]);
        const float sc  = __bfloat162float(__ldg(&w_uk_sc[wrow * 6u + (c16 >> 1u)]));
        uint2* dst2 = reinterpret_cast<uint2*>(&sm_w[r][c16 * 16u]);
        dst2[0] = hy41_fp8x4_to_bf16x4(raw.x, sc);
        dst2[1] = hy41_fp8x4_to_bf16x4(raw.y, sc);
        dst2[2] = hy41_fp8x4_to_bf16x4(raw.z, sc);
        dst2[3] = hy41_fp8x4_to_bf16x4(raw.w, sc);
    }
    __syncthreads();

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll 4
    for (uint32_t ks = 0u; ks < 12u; ++ks) {
        const uint32_t kcol = ks * 16u;
        uint32_t a0, a1, a2, a3;
        hy41_ldmatrix_x4(a0, a1, a2, a3, &sm_q[m_wid * 16u + (lane & 15u)][kcol + ((lane >> 4u) << 3u)]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            uint32_t b0, b1;
            hy41_ldmatrix_x2(b0, b1, &sm_w[n_wid * 32u + nt * 8u + (lane & 7u)][kcol + (((lane >> 3u) & 1u) << 3u)]);
            hy41_mma_bf16_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
        }
    }
#endif

    const uint32_t rm0 = m0 + m_wid * 16u + g;
    const uint32_t rm8 = rm0 + 8u;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col0 = n0 + n_wid * 32u + nt * 8u + t * 2u;
        if (rm0 < M) {
            float* dst0 = q_abs_out + (static_cast<size_t>(rm0) * H_loc + h) * kKvLoraRank + col0;
            dst0[0] = d0[nt];
            dst0[1] = d1[nt];
        }
        if (rm8 < M) {
            float* dst8 = q_abs_out + (static_cast<size_t>(rm8) * H_loc + h) * kKvLoraRank + col0;
            dst8[0] = d2[nt];
            dst8[1] = d3[nt];
        }
    }
    BE_PDL_TAIL();
}

/* Absorbed MLA Attention with Virtual Zero-V Learnable Sink (`learnable_sink_param[h]`):
 *   - `score = (dot(q_abs, c_kv[t]) + dot(q_pe, k_pe[t])) * scale` (`scale = 0.0625f`)
 *   - Online softmax initialized at `(m = sinks[h], l = 1.0f)` (virtual zero-V key)
 *   - Supports:
 *       * SWA-512 (`topk_tokens == nullptr, window = 512`, optional `ring_cap`)
 *       * DSA Dense (`topk_tokens == nullptr, window = 0`)
 *       * DSA Sparse (`topk_tokens != nullptr, topk_count <= 2048`, skips `< 0` entries)
 *   - Supports BOTH `kv_mode == 0` (FP8 E4M3 per-32 block) AND `kv_mode == 1` (BF16).
 * Grid: `dim3(H_loc, M)`, Block: `256` (8 warps; warp w owns c_kv blocks w and w+8!).
 * Strict Law-7 0-ULP `M=1 == M=2..16 == M=4096`! */
__global__ __launch_bounds__(256, 3) void k_hy41_mla_sdpa_sink(
    const float*   __restrict__ q_abs,       /* [M, H_loc, 512] F32 */
    const float*   __restrict__ q_pe,        /* [M, H_loc, 64]  F32 */
    const void*    __restrict__ c_kv_cache,  /* FP8: u8[cap,512], BF16: bf16[cap,512] */
    const float*   __restrict__ c_kv_scale,  /* FP8: f32[cap,16], BF16: nullptr */
    const void*    __restrict__ k_pe_cache,  /* FP8: u8[cap,64],  BF16: bf16[cap,64] */
    const float*   __restrict__ k_pe_scale,  /* FP8: f32[cap,2],  BF16: nullptr */
    const float*   __restrict__ sinks,       /* [H_loc] F32 (nullable -> no sink) */
    const int32_t* __restrict__ topk_tokens, /* [M, topk_stride] (nullable -> Dense/SWA) */
    float*         __restrict__ out_lat,     /* [M, H_loc, 512] F32 */
    uint32_t M, uint32_t H_loc,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t ring_cap, uint32_t slot,
    uint32_t window, uint32_t topk_count, uint32_t topk_stride,
    uint32_t kv_mode, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h >= H_loc || m >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u; /* 0..7 */
    const uint32_t d0   = warp * 32u + lane;
    const uint32_t d1   = (warp + 8u) * 32u + lane;

    const size_t q_base = static_cast<size_t>(m) * H_loc + h;
    const float* qa_ptr = q_abs + q_base * kKvLoraRank;
    const float* qp_ptr = q_pe  + q_base * kQkRopeDim;
    const float q0 = qa_ptr[d0];
    const float q1 = qa_ptr[d1];
    const float qp_val = (warp < 2u) ? qp_ptr[warp * 32u + lane] : 0.0f;

    const uint32_t q_pos    = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t row_cap  = (ring_cap > 0u) ? ring_cap : max_seq;
    const size_t   slot_off = static_cast<size_t>(slot) * row_cap;
    const bool     use_sp   = (topk_tokens != nullptr) && (topk_count > 0u);
    const uint32_t sp_str   = (topk_stride >= topk_count) ? topk_stride : topk_count;
    const uint32_t k_start  = use_sp ? 0u : ((window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u);
    const uint32_t k_end    = use_sp ? topk_count : (q_pos + 1u);

    __shared__ float sm_red[2][8];
    float m_max = sinks ? __ldg(&sinks[h]) : -INFINITY;
    float l_sum = sinks ? 1.0f : 0.0f;
    float acc0  = 0.0f;
    float acc1  = 0.0f;
    int ping    = 0;

    if (kv_mode == kKvModeFp8G32) {
        const uint8_t* ckv_u8 = reinterpret_cast<const uint8_t*>(c_kv_cache);
        const uint8_t* kpe_u8 = reinterpret_cast<const uint8_t*>(k_pe_cache);
        for (uint32_t ki = k_start; ki < k_end; ++ki) {
            uint32_t t_pos;
            if (use_sp) {
                const int32_t raw = topk_tokens[static_cast<size_t>(m) * sp_str + ki];
                if (raw < 0) continue;
                t_pos = static_cast<uint32_t>(raw);
            } else {
                t_pos = ki;
            }
            const uint32_t cpos = (ring_cap > 0u) ? (t_pos % ring_cap) : t_pos;
            const size_t   row  = slot_off + cpos;

            const float sc0 = __ldg(&c_kv_scale[row * 16u + warp]);
            const float sc1 = __ldg(&c_kv_scale[row * 16u + warp + 8u]);
            const float k0  = hy41_fp8_e4m3_to_f32(__ldg(&ckv_u8[row * kKvLoraRank + d0])) * sc0;
            const float k1  = hy41_fp8_e4m3_to_f32(__ldg(&ckv_u8[row * kKvLoraRank + d1])) * sc1;
            float dot = fmaf(q0, k0, q1 * k1);
            if (warp < 2u) {
                const float ksc = __ldg(&k_pe_scale[row * 2u + warp]);
                const float kp  = hy41_fp8_e4m3_to_f32(__ldg(&kpe_u8[row * kQkRopeDim + warp * 32u + lane])) * ksc;
                dot = fmaf(qp_val, kp, dot);
            }
            dot = hy41_warp_sum(dot);
            if (lane == 0u) sm_red[ping][warp] = dot;
            __syncthreads();
            const float score = (sm_red[ping][0] + sm_red[ping][1] + sm_red[ping][2] + sm_red[ping][3] +
                                 sm_red[ping][4] + sm_red[ping][5] + sm_red[ping][6] + sm_red[ping][7]) * scale;
            ping ^= 1;

            const float m_new = fmaxf(m_max, score);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float p     = expf(score - m_new);
            acc0  = fmaf(acc0, alpha, p * k0);
            acc1  = fmaf(acc1, alpha, p * k1);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = m_new;
        }
    } else {
        const __nv_bfloat16* ckv_bf = reinterpret_cast<const __nv_bfloat16*>(c_kv_cache);
        const __nv_bfloat16* kpe_bf = reinterpret_cast<const __nv_bfloat16*>(k_pe_cache);
        for (uint32_t ki = k_start; ki < k_end; ++ki) {
            uint32_t t_pos;
            if (use_sp) {
                const int32_t raw = topk_tokens[static_cast<size_t>(m) * sp_str + ki];
                if (raw < 0) continue;
                t_pos = static_cast<uint32_t>(raw);
            } else {
                t_pos = ki;
            }
            const uint32_t cpos = (ring_cap > 0u) ? (t_pos % ring_cap) : t_pos;
            const size_t   row  = slot_off + cpos;

            const float k0 = __bfloat162float(__ldg(&ckv_bf[row * kKvLoraRank + d0]));
            const float k1 = __bfloat162float(__ldg(&ckv_bf[row * kKvLoraRank + d1]));
            float dot = fmaf(q0, k0, q1 * k1);
            if (warp < 2u) {
                const float kp = __bfloat162float(__ldg(&kpe_bf[row * kQkRopeDim + warp * 32u + lane]));
                dot = fmaf(qp_val, kp, dot);
            }
            dot = hy41_warp_sum(dot);
            if (lane == 0u) sm_red[ping][warp] = dot;
            __syncthreads();
            const float score = (sm_red[ping][0] + sm_red[ping][1] + sm_red[ping][2] + sm_red[ping][3] +
                                 sm_red[ping][4] + sm_red[ping][5] + sm_red[ping][6] + sm_red[ping][7]) * scale;
            ping ^= 1;

            const float m_new = fmaxf(m_max, score);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float p     = expf(score - m_new);
            acc0  = fmaf(acc0, alpha, p * k0);
            acc1  = fmaf(acc1, alpha, p * k1);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = m_new;
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* dst = out_lat + q_base * kKvLoraRank;
    dst[d0] = acc0 * inv_l;
    dst[d1] = acc1 * inv_l;
    BE_PDL_TAIL();
}

static __device__ __forceinline__ float2 hy41_fp8x2_to_f2(uint16_t b2, float sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b2));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    return make_float2(f.x * sc, f.y * sc);
#else
    return make_float2(
        hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b2 & 0xFFu)) * sc,
        hy41_fp8_e4m3_to_f32(static_cast<uint8_t>(b2 >> 8u)) * sc);
#endif
}

inline constexpr uint32_t kHy41SplitKStride = 516u; /* 512 latent + m_max + l_sum + 2 pad (16B aligned!) */

/* Zero-Barrier 1-Warp-Per-Split 128-bit LDG.E.128 Multi-CTA Split-KV Absorbed MLA Decode (M = 1..16):
 *   - 128 threads = 4 warps/CTA; EACH warp independently owns all 512 latent dims (32 lanes x 16 dims!)
 *     -> ZERO `__syncthreads()`, ZERO shared memory, 100% 512B coalesced LDG.E.128 bursts!
 *   - All 4 warps in a CTA process `4 * HG` consecutive heads (`8` heads when `HG=2`) over the SAME KV slice
 *     -> 8x L1/L2 KV cache reuse with zero inter-warp synchronization!
 *   - Fixed per-query split bounds independent of M -> LITERAL 0-ULP `M=1 == M=2..16` (Law-7)!
 *   - Supports BOTH FP8-g32 (`kv_mode == 0`) & BF16 (`kv_mode == 1`), SWA ring, DSA dense, & DSA sparse.
 * Grid: `dim3(num_splits, (H_loc + 4*HG - 1) / (4*HG), M)`, Block: `128`. */
template <uint32_t HG>
__global__ __launch_bounds__(128, 4) void k_hy41_mla_splitk_pass1(
    const float*   __restrict__ q_abs,       /* [M, H_loc, 512] F32 */
    const float*   __restrict__ q_pe,        /* [M, H_loc, 64]  F32 */
    const void*    __restrict__ c_kv_cache,  /* FP8: u8[cap,512], BF16: bf16[cap,512] */
    const float*   __restrict__ c_kv_scale,  /* FP8: f32[cap,16], BF16: nullptr */
    const void*    __restrict__ k_pe_cache,  /* FP8: u8[cap,64],  BF16: bf16[cap,64] */
    const float*   __restrict__ k_pe_scale,  /* FP8: f32[cap,2],  BF16: nullptr */
    const int32_t* __restrict__ topk_tokens, /* [M, topk_stride] (nullable) */
    float*         __restrict__ split_acc,   /* [M, H_loc, num_splits, kHy41SplitKStride] F32 */
    uint32_t M, uint32_t H_loc,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t ring_cap, uint32_t slot,
    uint32_t window, uint32_t topk_count, uint32_t topk_stride,
    uint32_t num_splits, uint32_t kv_mode, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t split = blockIdx.x;
    const uint32_t warp  = threadIdx.x >> 5u; /* 0..3 */
    const uint32_t lane  = threadIdx.x & 31u; /* 0..31 -> dims [lane*16 .. lane*16+15] */
    const uint32_t h0    = (blockIdx.y * 4u + warp) * HG;
    const uint32_t m     = blockIdx.z;
    if (split >= num_splits || h0 >= H_loc || m >= M) { BE_PDL_TAIL(); return; }

    const uint32_t q_pos    = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t row_cap  = (ring_cap > 0u) ? ring_cap : max_seq;
    const size_t   slot_off = static_cast<size_t>(slot) * row_cap;
    const bool     use_sp   = (topk_tokens != nullptr) && (topk_count > 0u);
    const uint32_t sp_str   = (topk_stride >= topk_count) ? topk_stride : topk_count;
    const uint32_t k_start  = use_sp ? 0u : ((window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u);
    const uint32_t k_end    = use_sp ? topk_count : (q_pos + 1u);
    const uint32_t total_k  = (k_end > k_start) ? (k_end - k_start) : 0u;

    /* Deterministic per-query split chunk (independent of M -> strict 0-ULP Law-7!) */
    const uint32_t chunk = (total_k <= 32u)
        ? 32u
        : ((total_k + num_splits - 1u) / num_splits);
    const uint32_t s0 = k_start + split * chunk;
    const uint32_t s1 = min(k_end, s0 + chunk);

    if (s0 >= s1) {
        if (lane < HG) {
            const uint32_t h = h0 + lane;
            if (h < H_loc) {
                float* os = split_acc + ((static_cast<size_t>(m) * H_loc + h) * num_splits + split) * kHy41SplitKStride;
                os[512] = -INFINITY;
                os[513] = 0.0f;
            }
        }
        BE_PDL_TAIL();
        return;
    }

    float4 qa0[HG], qa1[HG], qa2[HG], qa3[HG];
    float2 qpe_r[HG];
    float4 ac0[HG], ac1[HG], ac2[HG], ac3[HG];
    float  m_max[HG], l_sum[HG];
    #pragma unroll
    for (uint32_t g = 0u; g < HG; ++g) {
        const uint32_t h = (h0 + g < H_loc) ? (h0 + g) : (H_loc - 1u);
        const size_t qb  = static_cast<size_t>(m) * H_loc + h;
        const float4* q4 = reinterpret_cast<const float4*>(q_abs + qb * kKvLoraRank);
        qa0[g]   = __ldg(&q4[lane * 4u + 0u]);
        qa1[g]   = __ldg(&q4[lane * 4u + 1u]);
        qa2[g]   = __ldg(&q4[lane * 4u + 2u]);
        qa3[g]   = __ldg(&q4[lane * 4u + 3u]);
        qpe_r[g] = __ldg(&reinterpret_cast<const float2*>(q_pe + qb * kQkRopeDim)[lane]);
        ac0[g]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        ac1[g]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        ac2[g]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        ac3[g]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_max[g] = -INFINITY;
        l_sum[g] = 0.0f;
    }

    auto unpack_fp8x4_f4 = [](uint32_t b4, float sc) -> float4 {
        const float2 f0 = hy41_fp8x2_to_f2(static_cast<uint16_t>(b4 & 0xFFFFu), sc);
        const float2 f1 = hy41_fp8x2_to_f2(static_cast<uint16_t>(b4 >> 16u), sc);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    if (kv_mode == kKvModeFp8G32) {
        const uint8_t* ckv_u8 = reinterpret_cast<const uint8_t*>(c_kv_cache);
        const uint8_t* kpe_u8 = reinterpret_cast<const uint8_t*>(k_pe_cache);
        const uint32_t blk    = lane >> 1u; /* 0..15 */
        const uint32_t kblk   = lane >> 4u; /* 0..1  */
        for (uint32_t ki = s0; ki < s1; ++ki) {
            uint32_t t_pos;
            if (use_sp) {
                const int32_t raw = __ldg(&topk_tokens[static_cast<size_t>(m) * sp_str + ki]);
                if (raw < 0) continue;
                t_pos = static_cast<uint32_t>(raw);
            } else {
                t_pos = ki;
            }
            const size_t row = slot_off + ((ring_cap > 0u) ? (t_pos % ring_cap) : t_pos);

            const uint4 raw    = hy41_ld_na_u4(&reinterpret_cast<const uint4*>(ckv_u8 + row * kKvLoraRank)[lane]);
            const float sc     = __ldg(&c_kv_scale[row * 16u + blk]);
            const uint16_t kb2 = __ldg(&reinterpret_cast<const uint16_t*>(kpe_u8 + row * kQkRopeDim)[lane]);
            const float ksc    = __ldg(&k_pe_scale[row * 2u + kblk]);

            const float4 k0 = unpack_fp8x4_f4(raw.x, sc);
            const float4 k1 = unpack_fp8x4_f4(raw.y, sc);
            const float4 k2 = unpack_fp8x4_f4(raw.z, sc);
            const float4 k3 = unpack_fp8x4_f4(raw.w, sc);
            const float2 kp = hy41_fp8x2_to_f2(kb2, ksc);

            #pragma unroll
            for (uint32_t g = 0u; g < HG; ++g) {
                float dot = fmaf(qa0[g].x, k0.x, fmaf(qa0[g].y, k0.y, fmaf(qa0[g].z, k0.z, qa0[g].w * k0.w)));
                dot = fmaf(qa1[g].x, k1.x, fmaf(qa1[g].y, k1.y, fmaf(qa1[g].z, k1.z, fmaf(qa1[g].w, k1.w, dot))));
                dot = fmaf(qa2[g].x, k2.x, fmaf(qa2[g].y, k2.y, fmaf(qa2[g].z, k2.z, fmaf(qa2[g].w, k2.w, dot))));
                dot = fmaf(qa3[g].x, k3.x, fmaf(qa3[g].y, k3.y, fmaf(qa3[g].z, k3.z, fmaf(qa3[g].w, k3.w, dot))));
                dot = fmaf(qpe_r[g].x, kp.x, fmaf(qpe_r[g].y, kp.y, dot));
                const float score = hy41_warp_sum(dot) * scale;

                const float m_new = fmaxf(m_max[g], score);
                const float alpha = (m_max[g] == -INFINITY) ? 0.0f : expf(m_max[g] - m_new);
                const float p     = expf(score - m_new);
                ac0[g] = make_float4(fmaf(ac0[g].x, alpha, p * k0.x), fmaf(ac0[g].y, alpha, p * k0.y),
                                     fmaf(ac0[g].z, alpha, p * k0.z), fmaf(ac0[g].w, alpha, p * k0.w));
                ac1[g] = make_float4(fmaf(ac1[g].x, alpha, p * k1.x), fmaf(ac1[g].y, alpha, p * k1.y),
                                     fmaf(ac1[g].z, alpha, p * k1.z), fmaf(ac1[g].w, alpha, p * k1.w));
                ac2[g] = make_float4(fmaf(ac2[g].x, alpha, p * k2.x), fmaf(ac2[g].y, alpha, p * k2.y),
                                     fmaf(ac2[g].z, alpha, p * k2.z), fmaf(ac2[g].w, alpha, p * k2.w));
                ac3[g] = make_float4(fmaf(ac3[g].x, alpha, p * k3.x), fmaf(ac3[g].y, alpha, p * k3.y),
                                     fmaf(ac3[g].z, alpha, p * k3.z), fmaf(ac3[g].w, alpha, p * k3.w));
                l_sum[g] = fmaf(l_sum[g], alpha, p);
                m_max[g] = m_new;
            }
        }
    } else {
        const __nv_bfloat16* ckv_bf = reinterpret_cast<const __nv_bfloat16*>(c_kv_cache);
        const __nv_bfloat16* kpe_bf = reinterpret_cast<const __nv_bfloat16*>(k_pe_cache);
        for (uint32_t ki = s0; ki < s1; ++ki) {
            uint32_t t_pos;
            if (use_sp) {
                const int32_t raw = __ldg(&topk_tokens[static_cast<size_t>(m) * sp_str + ki]);
                if (raw < 0) continue;
                t_pos = static_cast<uint32_t>(raw);
            } else {
                t_pos = ki;
            }
            const size_t row = slot_off + ((ring_cap > 0u) ? (t_pos % ring_cap) : t_pos);

            const uint4* kr4 = reinterpret_cast<const uint4*>(ckv_bf + row * kKvLoraRank);
            const uint4 r0   = hy41_ld_na_u4(&kr4[lane * 2u]);
            const uint4 r1   = hy41_ld_na_u4(&kr4[lane * 2u + 1u]);
            float kf0[8], kf1[8];
            hy41_unpack8_bf16(r0, kf0);
            hy41_unpack8_bf16(r1, kf1);
            const float4 k0 = make_float4(kf0[0], kf0[1], kf0[2], kf0[3]);
            const float4 k1 = make_float4(kf0[4], kf0[5], kf0[6], kf0[7]);
            const float4 k2 = make_float4(kf1[0], kf1[1], kf1[2], kf1[3]);
            const float4 k3 = make_float4(kf1[4], kf1[5], kf1[6], kf1[7]);
            const float2 kp = __bfloat1622float2(__ldg(&reinterpret_cast<const __nv_bfloat162*>(kpe_bf + row * kQkRopeDim)[lane]));

            #pragma unroll
            for (uint32_t g = 0u; g < HG; ++g) {
                float dot = fmaf(qa0[g].x, k0.x, fmaf(qa0[g].y, k0.y, fmaf(qa0[g].z, k0.z, qa0[g].w * k0.w)));
                dot = fmaf(qa1[g].x, k1.x, fmaf(qa1[g].y, k1.y, fmaf(qa1[g].z, k1.z, fmaf(qa1[g].w, k1.w, dot))));
                dot = fmaf(qa2[g].x, k2.x, fmaf(qa2[g].y, k2.y, fmaf(qa2[g].z, k2.z, fmaf(qa2[g].w, k2.w, dot))));
                dot = fmaf(qa3[g].x, k3.x, fmaf(qa3[g].y, k3.y, fmaf(qa3[g].z, k3.z, fmaf(qa3[g].w, k3.w, dot))));
                dot = fmaf(qpe_r[g].x, kp.x, fmaf(qpe_r[g].y, kp.y, dot));
                const float score = hy41_warp_sum(dot) * scale;

                const float m_new = fmaxf(m_max[g], score);
                const float alpha = (m_max[g] == -INFINITY) ? 0.0f : expf(m_max[g] - m_new);
                const float p     = expf(score - m_new);
                ac0[g] = make_float4(fmaf(ac0[g].x, alpha, p * k0.x), fmaf(ac0[g].y, alpha, p * k0.y),
                                     fmaf(ac0[g].z, alpha, p * k0.z), fmaf(ac0[g].w, alpha, p * k0.w));
                ac1[g] = make_float4(fmaf(ac1[g].x, alpha, p * k1.x), fmaf(ac1[g].y, alpha, p * k1.y),
                                     fmaf(ac1[g].z, alpha, p * k1.z), fmaf(ac1[g].w, alpha, p * k1.w));
                ac2[g] = make_float4(fmaf(ac2[g].x, alpha, p * k2.x), fmaf(ac2[g].y, alpha, p * k2.y),
                                     fmaf(ac2[g].z, alpha, p * k2.z), fmaf(ac2[g].w, alpha, p * k2.w));
                ac3[g] = make_float4(fmaf(ac3[g].x, alpha, p * k3.x), fmaf(ac3[g].y, alpha, p * k3.y),
                                     fmaf(ac3[g].z, alpha, p * k3.z), fmaf(ac3[g].w, alpha, p * k3.w));
                l_sum[g] = fmaf(l_sum[g], alpha, p);
                m_max[g] = m_new;
            }
        }
    }

    #pragma unroll
    for (uint32_t g = 0u; g < HG; ++g) {
        const uint32_t h = h0 + g;
        if (h < H_loc) {
            float* os = split_acc + ((static_cast<size_t>(m) * H_loc + h) * num_splits + split) * kHy41SplitKStride;
            float4* os4 = reinterpret_cast<float4*>(os);
            os4[lane * 4u + 0u] = ac0[g];
            os4[lane * 4u + 1u] = ac1[g];
            os4[lane * 4u + 2u] = ac2[g];
            os4[lane * 4u + 3u] = ac3[g];
            if (lane == 0u) {
                os[512] = m_max[g];
                os[513] = l_sum[g];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Split-KV Merge with exact Virtual Zero-V Learnable Sink (`sinks[h]`, nullable).
 * Grid: `dim3(H_loc, M)`, Block: `256`. */
__global__ __launch_bounds__(256, 4) void k_hy41_mla_splitk_merge(
    const float* __restrict__ split_acc, /* [M, H_loc, num_splits, kHy41SplitKStride] */
    const float* __restrict__ sinks,     /* [H_loc] F32 (nullable) */
    float*       __restrict__ out_lat,   /* [M, H_loc, 512] F32 */
    uint32_t M, uint32_t H_loc, uint32_t num_splits)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h >= H_loc || m >= M) { BE_PDL_TAIL(); return; }

    const float* base = split_acc + (static_cast<size_t>(m) * H_loc + h) * num_splits * kHy41SplitKStride;
    const float sink_v = sinks ? __ldg(&sinks[h]) : -INFINITY;
    float m_max = sink_v;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        m_max = fmaxf(m_max, base[s * kHy41SplitKStride + 512u]);
    }
    float l_tot = (sinks != nullptr) ? expf(sink_v - m_max) : 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        const float ms = base[s * kHy41SplitKStride + 512u];
        const float ls = base[s * kHy41SplitKStride + 513u];
        if (ls > 0.0f) {
            const float w = expf(ms - m_max);
            l_tot = fmaf(ls, w, l_tot);
            a0    = fmaf(base[s * kHy41SplitKStride + tid * 2u],      w, a0);
            a1    = fmaf(base[s * kHy41SplitKStride + tid * 2u + 1u], w, a1);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* dst = out_lat + (static_cast<size_t>(m) * H_loc + h) * kKvLoraRank;
    dst[tid * 2u]      = a0 * inv_l;
    dst[tid * 2u + 1u] = a1 * inv_l;
    BE_PDL_TAIL();
}

/* Blackwell `mma.sync.aligned.m16n8k16` + `ldmatrix` 4-Warp BK=32 Register-Q FlashMLA Prefill:
 *   - 4 warps (128 thr), `BM = 16, BK = 32`, `128` dims/warp, `47.5 KiB` static SMEM -> **2 CTAs/SM** (up to 255 regs/thr, 0 spills!)
 *   - ZERO `sm_qa`/`sm_qp` in SMEM: `Q_abs` (32 regs) & `Q_pe` (4 regs, 16 dims/warp 100% balanced!) live in registers!
 *   - **68 back-to-back HMMA.16816 per tile** (4.25x higher HMMA/barrier density than BK=16!) + 2x fewer softmaxes & rescalings!
 *   - Native support for BOTH FP8-g32 (`kv_mode == 0`) & BF16 (`kv_mode == 1`) KV caches + exact `sinks[h]`! */
inline constexpr size_t kHy41DenseMlaSmemBytes = 47680ULL;

__global__ __launch_bounds__(128, 2) void k_hy41_mla_prefill_dense_tc(
    const float* __restrict__ q_abs,       /* [M, H_loc, 512] F32 */
    const float* __restrict__ q_pe,        /* [M, H_loc, 64]  F32 */
    const void*  __restrict__ c_kv_cache,  /* FP8: u8[cap,512], BF16: bf16[cap,512] */
    const float* __restrict__ c_kv_scale,  /* FP8: f32[cap,16], BF16: nullptr */
    const void*  __restrict__ k_pe_cache,  /* FP8: u8[cap,64],  BF16: bf16[cap,64] */
    const float* __restrict__ k_pe_scale,  /* FP8: f32[cap,2],  BF16: nullptr */
    const float* __restrict__ sinks,       /* [H_loc] F32 (nullable) */
    float*       __restrict__ out_lat,     /* [M, H_loc, 512] F32 */
    uint32_t M, uint32_t H_loc,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t ring_cap, uint32_t slot,
    uint32_t window, uint32_t kv_mode, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t h  = blockIdx.x;
    const uint32_t m0 = blockIdx.y * 16u;
    if (h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u; /* 0..3 -> dims [wid*128 .. wid*128+127] & q_pe [wid*16 .. wid*16+15] */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u; /* 0..7 */
    const uint32_t t    = lane & 3u;  /* 0..3 */

    const uint32_t base_pos  = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
    const uint32_t q_pos_min = base_pos + m0;
    const uint32_t q_pos_max = base_pos + min(M - 1u, m0 + 15u);
    const uint32_t k_begin   = (window > 0u && q_pos_min + 1u > window) ? (q_pos_min + 1u - window) : 0u;
    const uint32_t k_end     = q_pos_max + 1u;
    const uint32_t row_cap   = (ring_cap > 0u) ? ring_cap : max_seq;
    const size_t   slot_off  = static_cast<size_t>(slot) * row_cap;
    const uint32_t d_base    = wid * 128u;

    __shared__ __nv_bfloat16 sm_kv[32][520]; /* 33280 B (also temporary Q_abs staging!) */
    __shared__ __nv_bfloat16 sm_kp[32][72];  /*  4608 B (also temporary Q_pe staging!) */
    __shared__ float         sm_s[4][16][33];/*  8448 B */
    __shared__ __nv_bfloat16 sm_p[16][32];   /*  1024 B */
    __shared__ float         sm_m[16];
    __shared__ float         sm_l[16];
    __shared__ float         sm_alpha[16];

    /* 1. Stage Q_abs[16, 512] & Q_pe[16, 64] ONCE via sm_kv/sm_kp into warp registers! */
    for (uint32_t i = tid; i < 16u * 128u; i += 128u) {
        const uint32_t r  = i >> 7u;
        const uint32_t c4 = i & 127u;
        const uint32_t rm = m0 + r;
        uint2 pk = make_uint2(0u, 0u);
        if (rm < M) {
            const float4 qv = reinterpret_cast<const float4*>(
                q_abs + (static_cast<size_t>(rm) * H_loc + h) * kKvLoraRank)[c4];
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(qv.x, qv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(qv.z, qv.w);
            pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                            *reinterpret_cast<const uint32_t*>(&p1));
        }
        reinterpret_cast<uint2*>(&sm_kv[r][0])[c4] = pk;
    }
    for (uint32_t i = tid; i < 16u * 16u; i += 128u) {
        const uint32_t r  = i >> 4u;
        const uint32_t c4 = i & 15u;
        const uint32_t rm = m0 + r;
        uint2 pk = make_uint2(0u, 0u);
        if (rm < M) {
            const float4 qv = reinterpret_cast<const float4*>(
                q_pe + (static_cast<size_t>(rm) * H_loc + h) * kQkRopeDim)[c4];
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(qv.x, qv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(qv.z, qv.w);
            pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                            *reinterpret_cast<const uint32_t*>(&p1));
        }
        reinterpret_cast<uint2*>(&sm_kp[r][0])[c4] = pk;
    }
    if (tid < 16u) {
        sm_m[tid] = sinks ? __ldg(&sinks[h]) : -INFINITY;
        sm_l[tid] = sinks ? 1.0f : 0.0f;
    }
    __syncthreads();

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    uint32_t qp0, qp1, qp2, qp3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        hy41_ldmatrix_x4(qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                         &sm_kv[lane & 15u][d_base + ks * 16u + ((lane >> 4u) << 3u)]);
    }
    hy41_ldmatrix_x4(qp0, qp1, qp2, qp3,
                     &sm_kp[lane & 15u][wid * 16u + ((lane >> 4u) << 3u)]);
#else
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) qa0[ks] = qa1[ks] = qa2[ks] = qa3[ks] = 0u;
    qp0 = qp1 = qp2 = qp3 = 0u;
#endif
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dn = 0u; dn < 16u; ++dn) {
        o0[dn] = 0.0f; o1[dn] = 0.0f; o2[dn] = 0.0f; o3[dn] = 0.0f;
    }

    const uint32_t n_tiles = (k_end > k_begin) ? ((k_end - k_begin + 31u) >> 5u) : 0u;

    for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
        const uint32_t kt = k_begin + tile * 32u;
        const uint32_t kn = min(32u, k_end - kt);

        /* Load 32 latent KV rows into BF16 SMEM (512B coalesced bursts!) */
        if (kv_mode == kKvModeFp8G32) {
            const uint8_t* ckv_u8 = reinterpret_cast<const uint8_t*>(c_kv_cache);
            const uint8_t* kpe_u8 = reinterpret_cast<const uint8_t*>(k_pe_cache);
            #pragma unroll
            for (uint32_t i = tid; i < 32u * 32u; i += 128u) {
                const uint32_t j   = i >> 5u;
                const uint32_t c16 = i & 31u;
                uint2* dst2 = reinterpret_cast<uint2*>(&sm_kv[j][c16 * 16u]);
                if (j < kn) {
                    const uint32_t pos = kt + j;
                    const size_t   row = slot_off + ((ring_cap > 0u) ? (pos % ring_cap) : pos);
                    const uint4 raw = hy41_ld_na_u4(&reinterpret_cast<const uint4*>(ckv_u8 + row * kKvLoraRank)[c16]);
                    const float sc  = __ldg(&c_kv_scale[row * 16u + (c16 >> 1u)]);
                    dst2[0] = hy41_fp8x4_to_bf16x4(raw.x, sc);
                    dst2[1] = hy41_fp8x4_to_bf16x4(raw.y, sc);
                    dst2[2] = hy41_fp8x4_to_bf16x4(raw.z, sc);
                    dst2[3] = hy41_fp8x4_to_bf16x4(raw.w, sc);
                } else {
                    const uint2 z2 = make_uint2(0u, 0u);
                    dst2[0] = z2; dst2[1] = z2; dst2[2] = z2; dst2[3] = z2;
                }
            }
            {
                const uint32_t j   = tid >> 2u;
                const uint32_t c16 = tid & 3u;
                uint2* dst2 = reinterpret_cast<uint2*>(&sm_kp[j][c16 * 16u]);
                if (j < kn) {
                    const uint32_t pos = kt + j;
                    const size_t   row = slot_off + ((ring_cap > 0u) ? (pos % ring_cap) : pos);
                    const uint4 raw = hy41_ld_na_u4(&reinterpret_cast<const uint4*>(kpe_u8 + row * kQkRopeDim)[c16]);
                    const float sc  = __ldg(&k_pe_scale[row * 2u + (c16 >> 1u)]);
                    dst2[0] = hy41_fp8x4_to_bf16x4(raw.x, sc);
                    dst2[1] = hy41_fp8x4_to_bf16x4(raw.y, sc);
                    dst2[2] = hy41_fp8x4_to_bf16x4(raw.z, sc);
                    dst2[3] = hy41_fp8x4_to_bf16x4(raw.w, sc);
                } else {
                    const uint2 z2 = make_uint2(0u, 0u);
                    dst2[0] = z2; dst2[1] = z2; dst2[2] = z2; dst2[3] = z2;
                }
            }
        } else {
            const uint4* ckv_u4 = reinterpret_cast<const uint4*>(c_kv_cache);
            const uint4* kpe_u4 = reinterpret_cast<const uint4*>(k_pe_cache);
            #pragma unroll
            for (uint32_t i = tid; i < 32u * 64u; i += 128u) {
                const uint32_t j  = i >> 6u;
                const uint32_t c8 = i & 63u;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (j < kn) {
                    const uint32_t pos = kt + j;
                    const size_t   row = slot_off + ((ring_cap > 0u) ? (pos % ring_cap) : pos);
                    v = hy41_ld_na_u4(&ckv_u4[row * 64u + c8]);
                }
                reinterpret_cast<uint4*>(&sm_kv[j][0])[c8] = v;
            }
            #pragma unroll
            for (uint32_t i = tid; i < 32u * 8u; i += 128u) {
                const uint32_t j  = i >> 3u;
                const uint32_t c8 = i & 7u;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (j < kn) {
                    const uint32_t pos = kt + j;
                    const size_t   row = slot_off + ((ring_cap > 0u) ? (pos % ring_cap) : pos);
                    v = hy41_ld_na_u4(&kpe_u4[row * 8u + c8]);
                }
                reinterpret_cast<uint4*>(&sm_kp[j][0])[c8] = v;
            }
        }
        __syncthreads();

        /* Stage 1: Register-Q[16, 128] @ K[32, 128]^T + balanced Q_pe[16, 16] @ K_pe[32, 16]^T (36 HMMAs!) */
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t kcol = d_base + ks * 16u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0, b1;
                hy41_ldmatrix_x2(b0, b1, &sm_kv[nt * 8u + (lane & 7u)][kcol + (((lane >> 3u) & 1u) << 3u)]);
                hy41_mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                       qa0[ks], qa1[ks], qa2[ks], qa3[ks], b0, b1);
            }
        }
        {
            const uint32_t kcol = wid * 16u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0, b1;
                hy41_ldmatrix_x2(b0, b1, &sm_kp[nt * 8u + (lane & 7u)][kcol + (((lane >> 3u) & 1u) << 3u)]);
                hy41_mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                       qp0, qp1, qp2, qp3, b0, b1);
            }
        }
#endif
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            sm_s[wid][g][nt * 8u + t * 2u]           = s0[nt];
            sm_s[wid][g][nt * 8u + t * 2u + 1u]      = s1[nt];
            sm_s[wid][g + 8u][nt * 8u + t * 2u]      = s2[nt];
            sm_s[wid][g + 8u][nt * 8u + t * 2u + 1u] = s3[nt];
        }
        __syncthreads();

        /* Stage 2: Full-Warp 16x32 Online Softmax (each warp handles 4 rows x 32 cols!) */
        {
            const uint32_t c     = lane;
            const uint32_t k_pos = kt + c;
            #pragma unroll
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                const uint32_t r        = wid * 4u + ri;
                const uint32_t rm       = m0 + r;
                const uint32_t q_pos    = base_pos + rm;
                const uint32_t my_k_min = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
                float val = -INFINITY;
                if (rm < M && c < kn && k_pos >= my_k_min && k_pos <= q_pos) {
                    const float sum = (sm_s[0][r][c] + sm_s[1][r][c]) + (sm_s[2][r][c] + sm_s[3][r][c]);
                    val = sum * scale;
                }
                const float rmax  = hy41_warp_max(val);
                const float m_old = sm_m[r];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == -INFINITY) ? 1.0f : expf(m_old - m_new));
                const float p     = (val == -INFINITY) ? 0.0f : expf(val - m_new);
                const float psum  = hy41_warp_sum(p);
                sm_p[r][c] = __float2bfloat16_rn(p);
                if (c == 0u) {
                    sm_m[r]     = m_new;
                    sm_l[r]     = fmaf(sm_l[r], alpha, psum);
                    sm_alpha[r] = alpha;
                }
            }
        }
        __syncthreads();

        /* Stage 3: O = alpha * O + P[16, 32] @ V[32, 128] (1 rescale + 32 HMMAs!) */
        const float a_r0 = sm_alpha[g];
        const float a_r8 = sm_alpha[g + 8u];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (uint32_t dn = 0u; dn < 16u; ++dn) {
            o0[dn] *= a_r0; o1[dn] *= a_r0;
            o2[dn] *= a_r8; o3[dn] *= a_r8;
        }
        #pragma unroll
        for (uint32_t kp = 0u; kp < 2u; ++kp) {
            uint32_t pa0, pa1, pa2, pa3;
            hy41_ldmatrix_x4(pa0, pa1, pa2, pa3, &sm_p[lane & 15u][kp * 16u + ((lane >> 4u) << 3u)]);
            #pragma unroll
            for (uint32_t dn = 0u; dn < 16u; ++dn) {
                uint32_t vb0, vb1;
                hy41_ldmatrix_x2_trans(vb0, vb1, &sm_kv[kp * 16u + (lane & 15u)][d_base + dn * 8u]);
                hy41_mma_bf16_m16n8k16(o0[dn], o1[dn], o2[dn], o3[dn], pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
#else
        (void)a_r0; (void)a_r8;
#endif
        __syncthreads();
    }

    /* Epilogue: normalize by l[r] and store F32 to [M, H_loc, 512] */
    const float l0   = sm_l[g];
    const float l8   = sm_l[g + 8u];
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv8 = (l8 > 0.0f) ? (1.0f / l8) : 0.0f;
    const uint32_t rm0 = m0 + g;
    const uint32_t rm8 = m0 + g + 8u;
    #pragma unroll
    for (uint32_t dn = 0u; dn < 16u; ++dn) {
        const uint32_t col0 = d_base + dn * 8u + t * 2u;
        if (rm0 < M) {
            float* dst0 = out_lat + (static_cast<size_t>(rm0) * H_loc + h) * kKvLoraRank + col0;
            dst0[0] = o0[dn] * inv0;
            dst0[1] = o1[dn] * inv0;
        }
        if (rm8 < M) {
            float* dst8 = out_lat + (static_cast<size_t>(rm8) * H_loc + h) * kKvLoraRank + col0;
            dst8[0] = o2[dn] * inv8;
            dst8[1] = o3[dn] * inv8;
        }
    }
    BE_PDL_TAIL();
}

/* Blackwell `mma.sync.aligned.m16n8k16` + `ldmatrix` 4-Warp BK=32 Register-Q Sparse DSA Prefill FlashMLA:
 *   - 4 warps (128 thr), 16 heads/CTA, `BK = 32`, `47.7 KiB` static SMEM -> **2 CTAs/SM**, 0 spills!
 *   - Instant skip of all-`-1` 32-key tiles + supports BOTH FP8-g32 & BF16 KV + exact `sinks[h]`! */
__global__ __launch_bounds__(128, 2) void k_hy41_mla_prefill_sparse_tc(
    const float*   __restrict__ q_abs,       /* [M, H_loc, 512] F32 */
    const float*   __restrict__ q_pe,        /* [M, H_loc, 64]  F32 */
    const void*    __restrict__ c_kv_cache,  /* FP8: u8[cap,512], BF16: bf16[cap,512] */
    const float*   __restrict__ c_kv_scale,  /* FP8: f32[cap,16], BF16: nullptr */
    const void*    __restrict__ k_pe_cache,  /* FP8: u8[cap,64],  BF16: bf16[cap,64] */
    const float*   __restrict__ k_pe_scale,  /* FP8: f32[cap,2],  BF16: nullptr */
    const float*   __restrict__ sinks,       /* [H_loc] F32 (nullable) */
    const int32_t* __restrict__ topk_tokens, /* [M, topk_stride] */
    float*         __restrict__ out_lat,     /* [M, H_loc, 512] F32 */
    uint32_t M, uint32_t H_loc,
    uint32_t max_seq, uint32_t ring_cap, uint32_t slot,
    uint32_t topk_count, uint32_t topk_stride, uint32_t kv_mode, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t m  = blockIdx.x;
    const uint32_t h0 = blockIdx.y * 16u;
    if (m >= M || h0 >= H_loc) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;
    const uint32_t row_cap  = (ring_cap > 0u) ? ring_cap : max_seq;
    const size_t   slot_off = static_cast<size_t>(slot) * row_cap;
    const uint32_t sp_str   = (topk_stride >= topk_count) ? topk_stride : topk_count;
    const uint32_t d_base   = wid * 128u;

    __shared__ __nv_bfloat16 sm_kv[32][520];
    __shared__ __nv_bfloat16 sm_kp[32][72];
    __shared__ float         sm_s[4][16][33];
    __shared__ __nv_bfloat16 sm_p[16][32];
    __shared__ float         sm_m[16];
    __shared__ float         sm_l[16];
    __shared__ float         sm_alpha[16];
    __shared__ int32_t       sm_slot[32];

    for (uint32_t i = tid; i < 16u * 128u; i += 128u) {
        const uint32_t r  = i >> 7u;
        const uint32_t c4 = i & 127u;
        const uint32_t hh = h0 + r;
        uint2 pk = make_uint2(0u, 0u);
        if (hh < H_loc) {
            const float4 qv = reinterpret_cast<const float4*>(
                q_abs + (static_cast<size_t>(m) * H_loc + hh) * kKvLoraRank)[c4];
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(qv.x, qv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(qv.z, qv.w);
            pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                            *reinterpret_cast<const uint32_t*>(&p1));
        }
        reinterpret_cast<uint2*>(&sm_kv[r][0])[c4] = pk;
    }
    for (uint32_t i = tid; i < 16u * 16u; i += 128u) {
        const uint32_t r  = i >> 4u;
        const uint32_t c4 = i & 15u;
        const uint32_t hh = h0 + r;
        uint2 pk = make_uint2(0u, 0u);
        if (hh < H_loc) {
            const float4 qv = reinterpret_cast<const float4*>(
                q_pe + (static_cast<size_t>(m) * H_loc + hh) * kQkRopeDim)[c4];
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(qv.x, qv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(qv.z, qv.w);
            pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                            *reinterpret_cast<const uint32_t*>(&p1));
        }
        reinterpret_cast<uint2*>(&sm_kp[r][0])[c4] = pk;
    }
    if (tid < 16u) {
        const uint32_t hh = h0 + tid;
        sm_m[tid] = (hh < H_loc && sinks != nullptr) ? __ldg(&sinks[hh]) : -INFINITY;
        sm_l[tid] = (hh < H_loc && sinks != nullptr) ? 1.0f : 0.0f;
    }
    __syncthreads();

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    uint32_t qp0, qp1, qp2, qp3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        hy41_ldmatrix_x4(qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                         &sm_kv[lane & 15u][d_base + ks * 16u + ((lane >> 4u) << 3u)]);
    }
    hy41_ldmatrix_x4(qp0, qp1, qp2, qp3,
                     &sm_kp[lane & 15u][wid * 16u + ((lane >> 4u) << 3u)]);
#else
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) qa0[ks] = qa1[ks] = qa2[ks] = qa3[ks] = 0u;
    qp0 = qp1 = qp2 = qp3 = 0u;
#endif
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dn = 0u; dn < 16u; ++dn) {
        o0[dn] = 0.0f; o1[dn] = 0.0f; o2[dn] = 0.0f; o3[dn] = 0.0f;
    }
    const int32_t* srow = topk_tokens + static_cast<size_t>(m) * sp_str;

    for (uint32_t kt = 0u; kt < topk_count; kt += 32u) {
        const uint32_t kn = min(32u, topk_count - kt);
        if (tid < 32u) sm_slot[tid] = (tid < kn) ? __ldg(&srow[kt + tid]) : -1;
        __syncthreads();

        if (__all_sync(0xFFFFFFFFu, sm_slot[lane] < 0)) { __syncthreads(); continue; }

        if (kv_mode == kKvModeFp8G32) {
            const uint8_t* ckv_u8 = reinterpret_cast<const uint8_t*>(c_kv_cache);
            const uint8_t* kpe_u8 = reinterpret_cast<const uint8_t*>(k_pe_cache);
            #pragma unroll
            for (uint32_t i = tid; i < 32u * 32u; i += 128u) {
                const uint32_t j   = i >> 5u;
                const uint32_t c16 = i & 31u;
                const int32_t  sl  = sm_slot[j];
                uint2* dst2 = reinterpret_cast<uint2*>(&sm_kv[j][c16 * 16u]);
                if (sl >= 0) {
                    const uint32_t pos = static_cast<uint32_t>(sl);
                    const size_t   row = slot_off + ((ring_cap > 0u) ? (pos % ring_cap) : pos);
                    const uint4 raw = hy41_ld_na_u4(&reinterpret_cast<const uint4*>(ckv_u8 + row * kKvLoraRank)[c16]);
                    const float sc  = __ldg(&c_kv_scale[row * 16u + (c16 >> 1u)]);
                    dst2[0] = hy41_fp8x4_to_bf16x4(raw.x, sc);
                    dst2[1] = hy41_fp8x4_to_bf16x4(raw.y, sc);
                    dst2[2] = hy41_fp8x4_to_bf16x4(raw.z, sc);
                    dst2[3] = hy41_fp8x4_to_bf16x4(raw.w, sc);
                } else {
                    const uint2 z2 = make_uint2(0u, 0u);
                    dst2[0] = z2; dst2[1] = z2; dst2[2] = z2; dst2[3] = z2;
                }
            }
            {
                const uint32_t j   = tid >> 2u;
                const uint32_t c16 = tid & 3u;
                const int32_t  sl  = sm_slot[j];
                uint2* dst2 = reinterpret_cast<uint2*>(&sm_kp[j][c16 * 16u]);
                if (sl >= 0) {
                    const uint32_t pos = static_cast<uint32_t>(sl);
                    const size_t   row = slot_off + ((ring_cap > 0u) ? (pos % ring_cap) : pos);
                    const uint4 raw = hy41_ld_na_u4(&reinterpret_cast<const uint4*>(kpe_u8 + row * kQkRopeDim)[c16]);
                    const float sc  = __ldg(&k_pe_scale[row * 2u + (c16 >> 1u)]);
                    dst2[0] = hy41_fp8x4_to_bf16x4(raw.x, sc);
                    dst2[1] = hy41_fp8x4_to_bf16x4(raw.y, sc);
                    dst2[2] = hy41_fp8x4_to_bf16x4(raw.z, sc);
                    dst2[3] = hy41_fp8x4_to_bf16x4(raw.w, sc);
                } else {
                    const uint2 z2 = make_uint2(0u, 0u);
                    dst2[0] = z2; dst2[1] = z2; dst2[2] = z2; dst2[3] = z2;
                }
            }
        } else {
            const uint4* ckv_u4 = reinterpret_cast<const uint4*>(c_kv_cache);
            const uint4* kpe_u4 = reinterpret_cast<const uint4*>(k_pe_cache);
            #pragma unroll
            for (uint32_t i = tid; i < 32u * 64u; i += 128u) {
                const uint32_t j  = i >> 6u;
                const uint32_t c8 = i & 63u;
                const int32_t  sl = sm_slot[j];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (sl >= 0) {
                    const uint32_t pos = static_cast<uint32_t>(sl);
                    const size_t   row = slot_off + ((ring_cap > 0u) ? (pos % ring_cap) : pos);
                    v = hy41_ld_na_u4(&ckv_u4[row * 64u + c8]);
                }
                reinterpret_cast<uint4*>(&sm_kv[j][0])[c8] = v;
            }
            #pragma unroll
            for (uint32_t i = tid; i < 32u * 8u; i += 128u) {
                const uint32_t j  = i >> 3u;
                const uint32_t c8 = i & 7u;
                const int32_t  sl = sm_slot[j];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (sl >= 0) {
                    const uint32_t pos = static_cast<uint32_t>(sl);
                    const size_t   row = slot_off + ((ring_cap > 0u) ? (pos % ring_cap) : pos);
                    v = hy41_ld_na_u4(&kpe_u4[row * 8u + c8]);
                }
                reinterpret_cast<uint4*>(&sm_kp[j][0])[c8] = v;
            }
        }
        __syncthreads();

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t kcol = d_base + ks * 16u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0, b1;
                hy41_ldmatrix_x2(b0, b1, &sm_kv[nt * 8u + (lane & 7u)][kcol + (((lane >> 3u) & 1u) << 3u)]);
                hy41_mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                       qa0[ks], qa1[ks], qa2[ks], qa3[ks], b0, b1);
            }
        }
        {
            const uint32_t kcol = wid * 16u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0, b1;
                hy41_ldmatrix_x2(b0, b1, &sm_kp[nt * 8u + (lane & 7u)][kcol + (((lane >> 3u) & 1u) << 3u)]);
                hy41_mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                       qp0, qp1, qp2, qp3, b0, b1);
            }
        }
#endif
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            sm_s[wid][g][nt * 8u + t * 2u]           = s0[nt];
            sm_s[wid][g][nt * 8u + t * 2u + 1u]      = s1[nt];
            sm_s[wid][g + 8u][nt * 8u + t * 2u]      = s2[nt];
            sm_s[wid][g + 8u][nt * 8u + t * 2u + 1u] = s3[nt];
        }
        __syncthreads();

        {
            const uint32_t c       = lane;
            const bool     valid_k = (sm_slot[c] >= 0);
            #pragma unroll
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                const uint32_t r  = wid * 4u + ri;
                const uint32_t hh = h0 + r;
                float val = -INFINITY;
                if (hh < H_loc && valid_k) {
                    const float sum = (sm_s[0][r][c] + sm_s[1][r][c]) + (sm_s[2][r][c] + sm_s[3][r][c]);
                    val = sum * scale;
                }
                const float rmax  = hy41_warp_max(val);
                const float m_old = sm_m[r];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == -INFINITY) ? 1.0f : expf(m_old - m_new));
                const float p     = (val == -INFINITY) ? 0.0f : expf(val - m_new);
                const float psum  = hy41_warp_sum(p);
                sm_p[r][c] = __float2bfloat16_rn(p);
                if (c == 0u) {
                    sm_m[r]     = m_new;
                    sm_l[r]     = fmaf(sm_l[r], alpha, psum);
                    sm_alpha[r] = alpha;
                }
            }
        }
        __syncthreads();

        const float a_r0 = sm_alpha[g];
        const float a_r8 = sm_alpha[g + 8u];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (uint32_t dn = 0u; dn < 16u; ++dn) {
            o0[dn] *= a_r0; o1[dn] *= a_r0;
            o2[dn] *= a_r8; o3[dn] *= a_r8;
        }
        #pragma unroll
        for (uint32_t kp = 0u; kp < 2u; ++kp) {
            uint32_t pa0, pa1, pa2, pa3;
            hy41_ldmatrix_x4(pa0, pa1, pa2, pa3, &sm_p[lane & 15u][kp * 16u + ((lane >> 4u) << 3u)]);
            #pragma unroll
            for (uint32_t dn = 0u; dn < 16u; ++dn) {
                uint32_t vb0, vb1;
                hy41_ldmatrix_x2_trans(vb0, vb1, &sm_kv[kp * 16u + (lane & 15u)][d_base + dn * 8u]);
                hy41_mma_bf16_m16n8k16(o0[dn], o1[dn], o2[dn], o3[dn], pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
#else
        (void)a_r0; (void)a_r8;
#endif
        __syncthreads();
    }

    const float l0   = sm_l[g];
    const float l8   = sm_l[g + 8u];
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv8 = (l8 > 0.0f) ? (1.0f / l8) : 0.0f;
    const uint32_t hh0 = h0 + g;
    const uint32_t hh8 = h0 + g + 8u;
    #pragma unroll
    for (uint32_t dn = 0u; dn < 16u; ++dn) {
        const uint32_t col0 = d_base + dn * 8u + t * 2u;
        if (hh0 < H_loc) {
            float* dst0 = out_lat + (static_cast<size_t>(m) * H_loc + hh0) * kKvLoraRank + col0;
            dst0[0] = o0[dn] * inv0;
            dst0[1] = o1[dn] * inv0;
        }
        if (hh8 < H_loc) {
            float* dst8 = out_lat + (static_cast<size_t>(m) * H_loc + hh8) * kKvLoraRank + col0;
            dst8[0] = o2[dn] * inv8;
            dst8[1] = o3[dn] * inv8;
        }
    }
    BE_PDL_TAIL();
}

/* Linearize & Dual-Scale Quantize KV Cache [k_begin .. k_begin+kv_rows) -> Packed E4M3 [kv_rows, 576] + float2[kv_rows].
 * Supports BOTH `kv_mode == kKvModeFp8G32` and `kv_mode == kKvModeBf16`, ring wraparound, and batch slot offset.
 * ~10 us for 2048 rows; unlocks 2x-throughput Blackwell `mma.sync.aligned.m16n8k32` FP8 FlashMLA!
 * Grid: `(kv_rows + 7) / 8`, Block: `256` (8 warps = 8 rows/CTA). */
__global__ __launch_bounds__(256, 4) void k_hy41_pack_kv_to_fp8_576(
    const void*  __restrict__ c_kv_cache,
    const float* __restrict__ c_kv_scale,
    const void*  __restrict__ k_pe_cache,
    const float* __restrict__ k_pe_scale,
    uint8_t*     __restrict__ kv_f8_out,  /* [kv_rows, 576] E4M3 */
    float2*      __restrict__ kv_sc_out,  /* [kv_rows] (nope_sc, rope_sc) */
    uint32_t kv_rows, uint32_t k_begin, uint32_t max_seq, uint32_t ring_cap,
    uint32_t slot, uint32_t kv_mode)
{
    BE_PDL_ENTRY();
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 8u + wid;
    if (r >= kv_rows) { BE_PDL_TAIL(); return; }

    const uint32_t pos      = k_begin + r;
    const uint32_t row_cap  = (ring_cap > 0u) ? ring_cap : max_seq;
    const size_t   src_row  = static_cast<size_t>(slot) * row_cap + ((ring_cap > 0u) ? (pos % ring_cap) : pos);

    float nf[16];
    float2 rf;
    if (kv_mode == kKvModeFp8G32) {
        const uint8_t* ckv_u8 = reinterpret_cast<const uint8_t*>(c_kv_cache);
        const uint8_t* kpe_u8 = reinterpret_cast<const uint8_t*>(k_pe_cache);
        const uint4 raw = hy41_ld_na_u4(&reinterpret_cast<const uint4*>(ckv_u8 + src_row * kKvLoraRank)[lane]);
        const float sc  = __ldg(&c_kv_scale[src_row * 16u + (lane >> 1u)]);
        auto u32_to_4f = [](uint32_t b4, float s, float* o) {
            const float2 a = hy41_fp8x2_to_f2(static_cast<uint16_t>(b4 & 0xFFFFu), s);
            const float2 b = hy41_fp8x2_to_f2(static_cast<uint16_t>(b4 >> 16u), s);
            o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
        };
        u32_to_4f(raw.x, sc, &nf[0]);
        u32_to_4f(raw.y, sc, &nf[4]);
        u32_to_4f(raw.z, sc, &nf[8]);
        u32_to_4f(raw.w, sc, &nf[12]);

        const uint16_t kb2 = __ldg(&reinterpret_cast<const uint16_t*>(kpe_u8 + src_row * kQkRopeDim)[lane]);
        const float    ksc = __ldg(&k_pe_scale[src_row * 2u + (lane >> 4u)]);
        rf = hy41_fp8x2_to_f2(kb2, ksc);
    } else {
        const uint4* kr4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(c_kv_cache) + src_row * kKvLoraRank);
        const uint4 r0 = hy41_ld_na_u4(&kr4[lane * 2u]);
        const uint4 r1 = hy41_ld_na_u4(&kr4[lane * 2u + 1u]);
        float kf0[8], kf1[8];
        hy41_unpack8_bf16(r0, kf0);
        hy41_unpack8_bf16(r1, kf1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { nf[j] = kf0[j]; nf[8 + j] = kf1[j]; }
        const __nv_bfloat162 kp2 = __ldg(&reinterpret_cast<const __nv_bfloat162*>(
            reinterpret_cast<const __nv_bfloat16*>(k_pe_cache) + src_row * kQkRopeDim)[lane]);
        rf = __bfloat1622float2(kp2);
    }

    float nmx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) nmx = fmaxf(nmx, fabsf(nf[j]));
    nmx = hy41_warp_max(nmx);
    const float nsc  = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f);
    const float ninv = 1.0f / nsc;

    const float rmx  = hy41_warp_max(fmaxf(fabsf(rf.x), fabsf(rf.y)));
    const float rsc  = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f);
    const float rinv = 1.0f / rsc;

    uint8_t* dst = kv_f8_out + static_cast<size_t>(r) * 576u;
    const uint4 pk_n = make_uint4(
        hy41_pack_e4m3x4(nf[0] * ninv, nf[1] * ninv, nf[2] * ninv, nf[3] * ninv),
        hy41_pack_e4m3x4(nf[4] * ninv, nf[5] * ninv, nf[6] * ninv, nf[7] * ninv),
        hy41_pack_e4m3x4(nf[8] * ninv, nf[9] * ninv, nf[10] * ninv, nf[11] * ninv),
        hy41_pack_e4m3x4(nf[12] * ninv, nf[13] * ninv, nf[14] * ninv, nf[15] * ninv));
    reinterpret_cast<uint4*>(dst)[lane] = pk_n;

    const uint32_t pk_r = hy41_pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
    reinterpret_cast<uint16_t*>(dst + 512u)[lane] = static_cast<uint16_t>(pk_r & 0xFFFFu);
    if (lane == 0u) kv_sc_out[r] = make_float2(nsc, rsc);
    BE_PDL_TAIL();
}

/* Blackwell `mma.sync.aligned.m16n8k32` FP8 TC Absorbed FlashMLA Prefill (Dense & SWA-512, M > 16):
 *   - `BM = 32, BN = 32`, 8 warps (`2 x 4`), ZERO inter-warp score reduction, hardware `exp2f`!
 *   - **47,104 B STATIC SMEM -> GUARANTEED 2 CTAs/SM (16 warps/SM), 0 spills, 0 LDGSTS!**
 *   - 2-half in-place 4x4 byte transpose `s_kv -> kOffSc [256, 32]` + XOR-swizzled `ldmatrix`!
 *   - Grid: `dim3(H_loc, (M + 31) / 32)`, Block: `256`. */
__global__ __launch_bounds__(256, 2) void k_hy41_mla_prefill_dense_fp8_tc(
    const float*   __restrict__ q_abs,     /* [M, H_loc, 512] F32 */
    const float*   __restrict__ q_pe,      /* [M, H_loc, 64]  F32 */
    const uint8_t* __restrict__ kv_f8,     /* [kv_rows, 576] E4M3 */
    const float2*  __restrict__ kv_sc,     /* [kv_rows] */
    const float*   __restrict__ sinks,     /* [H_loc] F32 (nullable) */
    float*         __restrict__ out_lat,   /* [M, H_loc, 512] F32 */
    uint32_t M, uint32_t H_loc,
    uint32_t start_pos, uint32_t kv_base_pos, uint32_t kv_rows,
    uint32_t window, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t h  = blockIdx.x;
    const uint32_t m0 = blockIdx.y * 32u;
    if (h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }
    const uint32_t bm_cur = min(32u, M - m0);

    alignas(16) __shared__ uint8_t sm[47104];
    constexpr size_t kOffQ    = 0ULL;                    /* [32][576]   = 18,432 B */
    constexpr size_t kOffKv   = 32ULL * 576ULL;          /* [32][576]   = 18,432 B */
    constexpr size_t kOffSc   = kOffKv + 32ULL * 576ULL; /* [8,192 B]: s_scores[32][32] then s_vt[256][32]! */
    constexpr size_t kOffP    = kOffSc + 8192ULL;        /* [32][32]    =  1,024 B */
    constexpr size_t kOffMeta = kOffP  + 1024ULL;        /* 256 f32     =  1,024 B -> 47,104 B! */
    #define DN32_F(off) (reinterpret_cast<float*>(sm + kOffMeta) + (off))
    constexpr float kLog2E = 1.44269504088896340736f;

    {
        const uint32_t tid  = threadIdx.x;
        const uint32_t wid  = tid >> 5u;
        const uint32_t lane = tid & 31u;
        if (tid < 32u) {
            DN32_F(64)[tid] = sinks ? (__ldg(&sinks[h]) * kLog2E) : -INFINITY;
            DN32_F(96)[tid] = sinks ? 1.0f : 0.0f;
        }
        /* Load & dual-scale quantize Q[m0..m0+31, h, 576] F32 -> XOR-swizzled s_q[32][576] E4M3 */
        #pragma unroll 1
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            const uint32_t qr = wid * 4u + rr;
            if (qr < bm_cur) {
                const size_t qbase = static_cast<size_t>(m0 + qr) * H_loc + h;
                const float4* q4 = reinterpret_cast<const float4*>(q_abs + qbase * kKvLoraRank);
                const float4 v0 = __ldg(&q4[lane * 4u + 0u]);
                const float4 v1 = __ldg(&q4[lane * 4u + 1u]);
                const float4 v2 = __ldg(&q4[lane * 4u + 2u]);
                const float4 v3 = __ldg(&q4[lane * 4u + 3u]);
                auto f4_max = [](const float4& v) -> float {
                    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                };
                const float nmx  = hy41_warp_max(fmaxf(fmaxf(f4_max(v0), f4_max(v1)), fmaxf(f4_max(v2), f4_max(v3))));
                const float nsc  = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f);
                const float ninv = 1.0f / nsc;
                const uint4 pk_n = make_uint4(
                    hy41_pack_e4m3x4(v0.x * ninv, v0.y * ninv, v0.z * ninv, v0.w * ninv),
                    hy41_pack_e4m3x4(v1.x * ninv, v1.y * ninv, v1.z * ninv, v1.w * ninv),
                    hy41_pack_e4m3x4(v2.x * ninv, v2.y * ninv, v2.z * ninv, v2.w * ninv),
                    hy41_pack_e4m3x4(v3.x * ninv, v3.y * ninv, v3.z * ninv, v3.w * ninv));
                *reinterpret_cast<uint4*>(sm + kOffQ + qr * 576u + hy41_swz_kv(qr, lane) * 16u) = pk_n;

                const float2 rf = __ldg(&reinterpret_cast<const float2*>(q_pe + qbase * kQkRopeDim)[lane]);
                const float rmx  = hy41_warp_max(fmaxf(fabsf(rf.x), fabsf(rf.y)));
                const float rsc  = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f);
                const float rinv = 1.0f / rsc;
                const uint32_t rp = hy41_pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
                *reinterpret_cast<uint16_t*>(
                    sm + kOffQ + qr * 576u + hy41_swz_kv(qr, 32u + (lane >> 3u)) * 16u + (lane & 7u) * 2u) =
                    static_cast<uint16_t>(rp & 0xFFFFu);
                if (lane == 0u) {
                    DN32_F(0)[qr]  = nsc * scale * kLog2E;
                    DN32_F(32)[qr] = rsc * scale * kLog2E;
                }
            } else {
                *reinterpret_cast<uint4*>(sm + kOffQ + qr * 576u + hy41_swz_kv(qr, lane) * 16u) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint16_t*>(
                    sm + kOffQ + qr * 576u + hy41_swz_kv(qr, 32u + (lane >> 3u)) * 16u + (lane & 7u) * 2u) = 0u;
                if (lane == 0u) { DN32_F(0)[qr] = 0.0f; DN32_F(32)[qr] = 0.0f; }
            }
        }
    }
    __syncthreads();

    const uint32_t q_pos_min = start_pos + m0;
    const uint32_t q_pos_max = start_pos + m0 + bm_cur - 1u;
    const uint32_t k_pos_lo  = (window > 0u && q_pos_min + 1u > window) ? (q_pos_min + 1u - window) : 0u;
    const uint32_t kb_begin  = (k_pos_lo > kv_base_pos) ? (k_pos_lo - kv_base_pos) : 0u;
    const uint32_t kb_end    = min(kv_rows, (q_pos_max + 1u > kv_base_pos) ? (q_pos_max + 1u - kv_base_pos) : 0u);

    float o0[2][8] = {{}}, o1[2][8] = {{}}, o2[2][8] = {{}}, o3[2][8] = {{}};

    #pragma unroll 1
    for (uint32_t kb = kb_begin; kb < kb_end; kb += 32u) {
        const uint32_t tid    = threadIdx.x;
        const uint32_t wid    = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const uint32_t bn_cur = min(32u, kb_end - kb);

        /* Load 32 pre-quantized E4M3 KV rows -> XOR-swizzled s_kv[32][576] (0 LDGSTS!) */
        {
            float* ksn = DN32_F(192);
            float* ksr = DN32_F(224);
            #pragma unroll 1
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t r = wid * 4u + rr;
                const bool ok = (r < bn_cur);
                if (lane == 0u) {
                    const float2 sc = ok ? __ldg(&kv_sc[kb + r]) : make_float2(0.0f, 0.0f);
                    ksn[r] = sc.x;
                    ksr[r] = sc.y;
                }
                const uint8_t* src_row = ok ? (kv_f8 + static_cast<size_t>(kb + r) * 576u) : kv_f8;
                *reinterpret_cast<uint4*>(sm + kOffKv + r * 576u + hy41_swz_kv(r, lane) * 16u) =
                    ok ? hy41_ld_na_u4(&reinterpret_cast<const uint4*>(src_row)[lane]) : make_uint4(0u, 0u, 0u, 0u);
                if (lane < 4u) {
                    *reinterpret_cast<uint4*>(sm + kOffKv + r * 576u + hy41_swz_kv(r, 32u + lane) * 16u) =
                        ok ? hy41_ld_na_u4(&reinterpret_cast<const uint4*>(src_row)[32u + lane]) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        /* Phase A: Q[32, 576] @ K[32, 576]^T via 18 FP8 m16n8k32 MMAs (ZERO inter-warp score reduction!) */
        {
            const uint32_t qk_col   = wid & 3u;
            const uint32_t qk_hg    = wid >> 2u;
            const uint32_t ld_q_row = qk_hg * 16u + (lane & 15u);
            const uint32_t ld_q_h   = lane >> 4u;
            const uint32_t kr       = qk_col * 8u + (lane & 7u);
            const uint32_t ld_k_h   = (lane >> 3u) & 1u;
            const uint32_t col0     = qk_col * 8u + t * 2u;
            const uint32_t col1     = col0 + 1u;
            const uint32_t r0       = qk_hg * 16u + g;
            const uint32_t r8       = r0 + 8u;
            float* sp = reinterpret_cast<float*>(sm + kOffSc);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 16u; ++ks) {
                uint32_t b0, b1, a0, a1, a2, a3;
                hy41_ldmatrix_x2(b0, b1, sm + kOffKv + kr * 576u + hy41_swz_kv(kr, ks * 2u + ld_k_h) * 16u);
                hy41_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ + ld_q_row * 576u + hy41_swz_kv(ld_q_row, ks * 2u + ld_q_h) * 16u);
                hy41_mma_fp8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
#endif
            float r0a = 0.0f, r1a = 0.0f, r2a = 0.0f, r3a = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            #pragma unroll 1
            for (uint32_t ks = 16u; ks < 18u; ++ks) {
                uint32_t b0, b1, a0, a1, a2, a3;
                hy41_ldmatrix_x2(b0, b1, sm + kOffKv + kr * 576u + hy41_swz_kv(kr, ks * 2u + ld_k_h) * 16u);
                hy41_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ + ld_q_row * 576u + hy41_swz_kv(ld_q_row, ks * 2u + ld_q_h) * 16u);
                hy41_mma_fp8_m16n8k32(r0a, r1a, r2a, r3a, a0, a1, a2, a3, b0, b1);
            }
#endif
            const float qsn0 = DN32_F(0)[r0],    qsn8 = DN32_F(0)[r8];
            const float qsr0 = DN32_F(32)[r0],   qsr8 = DN32_F(32)[r8];
            const float ksn0 = DN32_F(192)[col0], ksn1 = DN32_F(192)[col1];
            const float ksr0 = DN32_F(224)[col0], ksr1 = DN32_F(224)[col1];
            const uint32_t kpos0 = kv_base_pos + kb + col0;
            const uint32_t kpos1 = kv_base_pos + kb + col1;
            const uint32_t qpos0 = start_pos + m0 + r0;
            const uint32_t qpos8 = start_pos + m0 + r8;
            auto valid_qk = [&](uint32_t qr, uint32_t qp, uint32_t col, uint32_t kp) -> bool {
                if (qr >= bm_cur || col >= bn_cur || kp > qp) return false;
                if (window > 0u && qp + 1u > window && kp < qp + 1u - window) return false;
                return true;
            };
            sp[r0 * 32u + col0] = valid_qk(r0, qpos0, col0, kpos0) ? fmaf(r0a, qsr0 * ksr0, s0 * (qsn0 * ksn0)) : -1e38f;
            sp[r0 * 32u + col1] = valid_qk(r0, qpos0, col1, kpos1) ? fmaf(r1a, qsr0 * ksr1, s1 * (qsn0 * ksn1)) : -1e38f;
            sp[r8 * 32u + col0] = valid_qk(r8, qpos8, col0, kpos0) ? fmaf(r2a, qsr8 * ksr0, s2 * (qsn8 * ksn0)) : -1e38f;
            sp[r8 * 32u + col1] = valid_qk(r8, qpos8, col1, kpos1) ? fmaf(r3a, qsr8 * ksr1, s3 * (qsn8 * ksn1)) : -1e38f;
        }
        __syncthreads();

        /* Phase B1: Exact FP32 Online Softmax + P_scaled -> E4M3 (frees kOffSc [8,192 B] for VT!) */
        {
            const float* sp0 = reinterpret_cast<const float*>(sm + kOffSc);
            const float  ksn = DN32_F(192)[lane];
            #pragma unroll 1
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t qr = wid * 4u + rr;
                const float sc    = sp0[qr * 32u + lane];
                const float tmax  = hy41_warp_max(sc);
                const float old_m = DN32_F(64)[qr];
                const float new_m = (tmax > -1e37f) ? fmaxf(old_m, tmax) : old_m;
                const float al    = (old_m == -INFINITY) ? 0.0f : ((new_m == -INFINITY) ? 1.0f : exp2f(old_m - new_m));
                float p           = (sc > -1e37f && new_m > -1e37f) ? exp2f(sc - new_m) : 0.0f;
                const float tsum  = hy41_warp_sum(p);
                if (lane == 0u) {
                    DN32_F(128)[qr] = al;
                    DN32_F(64)[qr]  = new_m;
                    DN32_F(96)[qr]  = fmaf(DN32_F(96)[qr], al, tsum);
                }
                p *= ksn;
                const float psc = fmaxf(hy41_warp_max(p), 1e-12f) * (1.0f / 448.0f);
                sm[kOffP + qr * 32u + lane] = static_cast<uint8_t>(hy41_pack_e4m3x4(p * (1.0f / psc), 0.0f, 0.0f, 0.0f) & 0xFFu);
                if (lane == 0u) DN32_F(160)[qr] = psc;
            }
        }
        __syncthreads();

        /* Phase B2 + C: 2-half zero-spill transpose s_kv -> kOffSc + FP8 P@V (16 m16n8k32 MMAs!) */
        {
            auto transpose_half = [&](uint32_t rep_base, uint32_t d_sub) {
                #pragma unroll 1
                for (uint32_t rep = 0u; rep < 2u; ++rep) {
                    const uint32_t tile = tid + (rep_base + rep) * 256u;
                    const uint32_t d0   = (tile >> 3u) << 2u;
                    const uint32_t r0   = (tile & 7u)  << 2u;
                    const uint32_t c16  = d0 >> 4u;
                    const uint32_t c_in = d0 & 15u;
                    const uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 0u) * 576u + hy41_swz_kv(r0 + 0u, c16) * 16u + c_in);
                    const uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 1u) * 576u + hy41_swz_kv(r0 + 1u, c16) * 16u + c_in);
                    const uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 2u) * 576u + hy41_swz_kv(r0 + 2u, c16) * 16u + c_in);
                    const uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 3u) * 576u + hy41_swz_kv(r0 + 3u, c16) * 16u + c_in);
                    const uint32_t t01_lo = __byte_perm(v0, v1, 0x5140u);
                    const uint32_t t23_lo = __byte_perm(v2, v3, 0x5140u);
                    const uint32_t t01_hi = __byte_perm(v0, v1, 0x7362u);
                    const uint32_t t23_hi = __byte_perm(v2, v3, 0x7362u);
                    const uint32_t dl   = d0 - d_sub;
                    const uint32_t vc16 = r0 >> 4u;
                    const uint32_t vcin = r0 & 15u;
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 0u) * 32u + hy41_swz_vt32(dl + 0u, vc16) * 16u + vcin) = __byte_perm(t01_lo, t23_lo, 0x5410u);
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 1u) * 32u + hy41_swz_vt32(dl + 1u, vc16) * 16u + vcin) = __byte_perm(t01_lo, t23_lo, 0x7632u);
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 2u) * 32u + hy41_swz_vt32(dl + 2u, vc16) * 16u + vcin) = __byte_perm(t01_hi, t23_hi, 0x5410u);
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 3u) * 32u + hy41_swz_vt32(dl + 3u, vc16) * 16u + vcin) = __byte_perm(t01_hi, t23_hi, 0x7632u);
                }
            };
            const uint32_t p_hg       = wid >> 2u;
            const uint32_t d_loc_base = (wid & 3u) * 64u;
            const uint32_t lkh        = (lane >> 3u) & 1u;
            const float al0           = DN32_F(128)[p_hg * 16u + g];
            const float al8           = DN32_F(128)[p_hg * 16u + g + 8u];
            const float ps0           = DN32_F(160)[p_hg * 16u + g];
            const float ps8           = DN32_F(160)[p_hg * 16u + g + 8u];

            transpose_half(0u, 0u);
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t pa0, pa1, pa2, pa3;
                hy41_ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (p_hg * 16u + (lane & 15u)) * 32u + (lane >> 4u) * 16u);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const uint32_t d_row = d_loc_base + nt * 8u + (lane & 7u);
                    uint32_t b0, b1;
                    hy41_ldmatrix_x2(b0, b1, sm + kOffSc + d_row * 32u + hy41_swz_vt32(d_row, lkh) * 16u);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    hy41_mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[0][nt] = fmaf(t0, ps0, o0[0][nt] * al0);
                    o1[0][nt] = fmaf(t1, ps0, o1[0][nt] * al0);
                    o2[0][nt] = fmaf(t2, ps8, o2[0][nt] * al8);
                    o3[0][nt] = fmaf(t3, ps8, o3[0][nt] * al8);
                }
            }
#else
            (void)al0; (void)al8; (void)ps0; (void)ps8; (void)d_loc_base; (void)lkh;
#endif
            __syncthreads();
            transpose_half(2u, 256u);
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t pa0, pa1, pa2, pa3;
                hy41_ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (p_hg * 16u + (lane & 15u)) * 32u + (lane >> 4u) * 16u);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const uint32_t d_row = d_loc_base + nt * 8u + (lane & 7u);
                    uint32_t b0, b1;
                    hy41_ldmatrix_x2(b0, b1, sm + kOffSc + d_row * 32u + hy41_swz_vt32(d_row, lkh) * 16u);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    hy41_mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[1][nt] = fmaf(t0, ps0, o0[1][nt] * al0);
                    o1[1][nt] = fmaf(t1, ps0, o1[1][nt] * al0);
                    o2[1][nt] = fmaf(t2, ps8, o2[1][nt] * al8);
                    o3[1][nt] = fmaf(t3, ps8, o3[1][nt] * al8);
                }
            }
#endif
            __syncthreads();
        }
    }

    const uint32_t wid    = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t g      = lane >> 2u;
    const uint32_t t      = lane & 3u;
    const uint32_t p_hg   = wid >> 2u;
    const uint32_t d_base = (wid & 3u) * 64u;
    const uint32_t r0     = p_hg * 16u + g;
    const uint32_t r8     = r0 + 8u;
    const float inv0 = (r0 < bm_cur && DN32_F(96)[r0] > 0.0f) ? (1.0f / DN32_F(96)[r0]) : 0.0f;
    const float inv8 = (r8 < bm_cur && DN32_F(96)[r8] > 0.0f) ? (1.0f / DN32_F(96)[r8]) : 0.0f;
    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            const uint32_t col0 = half * 256u + d_base + nt * 8u + t * 2u;
            if (r0 < bm_cur) {
                float* dst0 = out_lat + (static_cast<size_t>(m0 + r0) * H_loc + h) * kKvLoraRank + col0;
                dst0[0] = o0[half][nt] * inv0;
                dst0[1] = o1[half][nt] * inv0;
            }
            if (r8 < bm_cur) {
                float* dst8 = out_lat + (static_cast<size_t>(m0 + r8) * H_loc + h) * kKvLoraRank + col0;
                dst8[0] = o2[half][nt] * inv8;
                dst8[1] = o3[half][nt] * inv8;
            }
        }
    }
    #undef DN32_F
    BE_PDL_TAIL();
}

/* Single-CTA 32-Head Sparse DSA Blackwell FP8 `mma.sync.aligned.m16n8k32` FlashMLA (M > 16):
 *   - ALL 32 DSA heads for query `m` share ONE sparse KV gather + transpose -> 2x fewer KV gathers!
 *   - **47,232 B STATIC SMEM -> GUARANTEED 2 CTAs/SM, 0 spills, 0 LDGSTS!**
 *   - Instant active-tile bitmask compaction skips all-`-1` padded tiles!
 *   - Grid: `dim3(M, (H_loc + 31) / 32)`, Block: `256`. */
__global__ __launch_bounds__(256, 2) void k_hy41_mla_prefill_sparse_fp8_h32_tc(
    const float*   __restrict__ q_abs,       /* [M, H_loc, 512] F32 */
    const float*   __restrict__ q_pe,        /* [M, H_loc, 64]  F32 */
    const uint8_t* __restrict__ kv_f8,       /* [kv_rows, 576] E4M3 */
    const float2*  __restrict__ kv_sc,       /* [kv_rows] */
    const float*   __restrict__ sinks,       /* [H_loc] F32 (nullable) */
    const int32_t* __restrict__ topk_tokens, /* [M, topk_stride] */
    float*         __restrict__ out_lat,     /* [M, H_loc, 512] F32 */
    uint32_t M, uint32_t H_loc, uint32_t kv_rows,
    uint32_t topk_count, uint32_t topk_stride, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t m  = blockIdx.x;
    const uint32_t h0 = blockIdx.y * 32u;
    if (m >= M || h0 >= H_loc) { BE_PDL_TAIL(); return; }
    const uint32_t n_tiles = (topk_count + 31u) >> 5u;
    if (n_tiles == 0u) { BE_PDL_TAIL(); return; }
    const uint32_t sp_str = (topk_stride >= topk_count) ? topk_stride : topk_count;

    alignas(16) __shared__ uint8_t sm[47232];
    constexpr size_t kOffQ    = 0ULL;                    /* [32][576]   = 18,432 B */
    constexpr size_t kOffKv   = 32ULL * 576ULL;          /* [32][576]   = 18,432 B */
    constexpr size_t kOffSc   = kOffKv + 32ULL * 576ULL; /* [8,192 B]: s_scores[32][32] then s_vt[256][32]! */
    constexpr size_t kOffP    = kOffSc + 8192ULL;        /* [32][32]    =  1,024 B */
    constexpr size_t kOffMeta = kOffP  + 1024ULL;        /* 256 f32 (1024B) + 32 i32 (128B) -> 47,232 B! */
    #define SP32_F(off) (reinterpret_cast<float*>(sm + kOffMeta) + (off))
    #define SP32_V      (reinterpret_cast<int32_t*>(sm + kOffMeta + 1024ULL))
    constexpr float kLog2E = 1.44269504088896340736f;

    __shared__ uint32_t s_tile_mask[4];
    __shared__ int32_t  s_active_tiles[128];
    __shared__ int32_t  s_num_active;

    {
        const uint32_t tid  = threadIdx.x;
        const uint32_t wid  = tid >> 5u;
        const uint32_t lane = tid & 31u;
        if (tid < 32u) {
            const uint32_t hh = h0 + tid;
            SP32_F(64)[tid] = (hh < H_loc && sinks != nullptr) ? (__ldg(&sinks[hh]) * kLog2E) : -INFINITY;
            SP32_F(96)[tid] = (hh < H_loc && sinks != nullptr) ? 1.0f : 0.0f;
        }
        #pragma unroll 1
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            const uint32_t hh = wid * 4u + rr;
            const uint32_t h  = h0 + hh;
            if (h < H_loc) {
                const size_t qbase = static_cast<size_t>(m) * H_loc + h;
                const float4* q4 = reinterpret_cast<const float4*>(q_abs + qbase * kKvLoraRank);
                const float4 v0 = __ldg(&q4[lane * 4u + 0u]);
                const float4 v1 = __ldg(&q4[lane * 4u + 1u]);
                const float4 v2 = __ldg(&q4[lane * 4u + 2u]);
                const float4 v3 = __ldg(&q4[lane * 4u + 3u]);
                auto f4_max = [](const float4& v) -> float {
                    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                };
                const float nmx  = hy41_warp_max(fmaxf(fmaxf(f4_max(v0), f4_max(v1)), fmaxf(f4_max(v2), f4_max(v3))));
                const float nsc  = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f);
                const float ninv = 1.0f / nsc;
                const uint4 pk_n = make_uint4(
                    hy41_pack_e4m3x4(v0.x * ninv, v0.y * ninv, v0.z * ninv, v0.w * ninv),
                    hy41_pack_e4m3x4(v1.x * ninv, v1.y * ninv, v1.z * ninv, v1.w * ninv),
                    hy41_pack_e4m3x4(v2.x * ninv, v2.y * ninv, v2.z * ninv, v2.w * ninv),
                    hy41_pack_e4m3x4(v3.x * ninv, v3.y * ninv, v3.z * ninv, v3.w * ninv));
                *reinterpret_cast<uint4*>(sm + kOffQ + hh * 576u + hy41_swz_kv(hh, lane) * 16u) = pk_n;

                const float2 rf = __ldg(&reinterpret_cast<const float2*>(q_pe + qbase * kQkRopeDim)[lane]);
                const float rmx  = hy41_warp_max(fmaxf(fabsf(rf.x), fabsf(rf.y)));
                const float rsc  = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f);
                const float rinv = 1.0f / rsc;
                const uint32_t rp = hy41_pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
                *reinterpret_cast<uint16_t*>(
                    sm + kOffQ + hh * 576u + hy41_swz_kv(hh, 32u + (lane >> 3u)) * 16u + (lane & 7u) * 2u) =
                    static_cast<uint16_t>(rp & 0xFFFFu);
                if (lane == 0u) {
                    SP32_F(0)[hh]  = nsc * scale * kLog2E;
                    SP32_F(32)[hh] = rsc * scale * kLog2E;
                }
            } else {
                *reinterpret_cast<uint4*>(sm + kOffQ + hh * 576u + hy41_swz_kv(hh, lane) * 16u) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint16_t*>(
                    sm + kOffQ + hh * 576u + hy41_swz_kv(hh, 32u + (lane >> 3u)) * 16u + (lane & 7u) * 2u) = 0u;
                if (lane == 0u) { SP32_F(0)[hh] = 0.0f; SP32_F(32)[hh] = 0.0f; }
            }
        }

        if (tid < 4u) s_tile_mask[tid] = 0u;
        __syncthreads();
        const int32_t* tk_row = topk_tokens + static_cast<size_t>(m) * sp_str;
        const uint32_t max_t  = min(n_tiles, 128u);
        for (uint32_t ti = wid; ti < max_t; ti += 8u) {
            const uint32_t idx = ti * 32u + lane;
            const int32_t cand = (idx < topk_count) ? __ldg(&tk_row[idx]) : -1;
            if (__any_sync(0xFFFFFFFFu, cand >= 0 && static_cast<uint32_t>(cand) < kv_rows)) {
                if (lane == 0u) atomicOr(&s_tile_mask[ti >> 5u], 1u << (ti & 31u));
            }
        }
        __syncthreads();
        if (tid == 0u) {
            int32_t cnt = 0;
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t msk = s_tile_mask[w];
                while (msk) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(msk)) - 1);
                    s_active_tiles[cnt++] = static_cast<int32_t>((w << 5u) + bit);
                    msk &= (msk - 1u);
                }
            }
            s_num_active = cnt;
        }
    }
    __syncthreads();
    const int32_t n_act = s_num_active;

    float o0[2][8] = {{}}, o1[2][8] = {{}}, o2[2][8] = {{}}, o3[2][8] = {{}};

    #pragma unroll 1
    for (int32_t ai = 0; ai < n_act; ++ai) {
        const uint32_t tid      = threadIdx.x;
        const uint32_t wid      = tid >> 5u;
        const uint32_t lane     = tid & 31u;
        const uint32_t g        = lane >> 2u;
        const uint32_t t        = lane & 3u;
        const uint32_t tile_idx = static_cast<uint32_t>(s_active_tiles[ai]);
        const uint32_t ib       = tile_idx * 32u;
        const uint32_t bn_cur   = min(32u, topk_count - ib);
        const int32_t* tk_row   = topk_tokens + static_cast<size_t>(m) * sp_str;

        {
            int32_t* sv  = SP32_V;
            float*   ksn = SP32_F(192);
            float*   ksr = SP32_F(224);
            #pragma unroll 1
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t r = wid * 4u + rr;
                int32_t sl = -1;
                if (r < bn_cur) {
                    const int32_t cand = __ldg(&tk_row[ib + r]);
                    if (cand >= 0 && static_cast<uint32_t>(cand) < kv_rows) sl = cand;
                }
                const bool ok = (sl >= 0);
                if (lane == 0u) {
                    sv[r] = ok ? 1 : 0;
                    const float2 sc = ok ? __ldg(&kv_sc[sl]) : make_float2(0.0f, 0.0f);
                    ksn[r] = sc.x;
                    ksr[r] = sc.y;
                }
                const uint8_t* src_row = ok ? (kv_f8 + static_cast<size_t>(sl) * 576u) : kv_f8;
                *reinterpret_cast<uint4*>(sm + kOffKv + r * 576u + hy41_swz_kv(r, lane) * 16u) =
                    ok ? hy41_ld_na_u4(&reinterpret_cast<const uint4*>(src_row)[lane]) : make_uint4(0u, 0u, 0u, 0u);
                if (lane < 4u) {
                    *reinterpret_cast<uint4*>(sm + kOffKv + r * 576u + hy41_swz_kv(r, 32u + lane) * 16u) =
                        ok ? hy41_ld_na_u4(&reinterpret_cast<const uint4*>(src_row)[32u + lane]) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        {
            const uint32_t qk_col   = wid & 3u;
            const uint32_t qk_hg    = wid >> 2u;
            const uint32_t ld_q_row = qk_hg * 16u + (lane & 15u);
            const uint32_t ld_q_h   = lane >> 4u;
            const uint32_t kr       = qk_col * 8u + (lane & 7u);
            const uint32_t ld_k_h   = (lane >> 3u) & 1u;
            const uint32_t col0     = qk_col * 8u + t * 2u;
            const uint32_t col1     = col0 + 1u;
            const uint32_t r0       = qk_hg * 16u + g;
            const uint32_t r8       = r0 + 8u;
            float* sp = reinterpret_cast<float*>(sm + kOffSc);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 16u; ++ks) {
                uint32_t b0, b1, a0, a1, a2, a3;
                hy41_ldmatrix_x2(b0, b1, sm + kOffKv + kr * 576u + hy41_swz_kv(kr, ks * 2u + ld_k_h) * 16u);
                hy41_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ + ld_q_row * 576u + hy41_swz_kv(ld_q_row, ks * 2u + ld_q_h) * 16u);
                hy41_mma_fp8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
#endif
            float r0a = 0.0f, r1a = 0.0f, r2a = 0.0f, r3a = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            #pragma unroll 1
            for (uint32_t ks = 16u; ks < 18u; ++ks) {
                uint32_t b0, b1, a0, a1, a2, a3;
                hy41_ldmatrix_x2(b0, b1, sm + kOffKv + kr * 576u + hy41_swz_kv(kr, ks * 2u + ld_k_h) * 16u);
                hy41_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ + ld_q_row * 576u + hy41_swz_kv(ld_q_row, ks * 2u + ld_q_h) * 16u);
                hy41_mma_fp8_m16n8k32(r0a, r1a, r2a, r3a, a0, a1, a2, a3, b0, b1);
            }
#endif
            const float qsn0 = SP32_F(0)[r0],    qsn8 = SP32_F(0)[r8];
            const float qsr0 = SP32_F(32)[r0],   qsr8 = SP32_F(32)[r8];
            const float ksn0 = SP32_F(192)[col0], ksn1 = SP32_F(192)[col1];
            const float ksr0 = SP32_F(224)[col0], ksr1 = SP32_F(224)[col1];
            sp[r0 * 32u + col0] = fmaf(r0a, qsr0 * ksr0, s0 * (qsn0 * ksn0));
            sp[r0 * 32u + col1] = fmaf(r1a, qsr0 * ksr1, s1 * (qsn0 * ksn1));
            sp[r8 * 32u + col0] = fmaf(r2a, qsr8 * ksr0, s2 * (qsn8 * ksn0));
            sp[r8 * 32u + col1] = fmaf(r3a, qsr8 * ksr1, s3 * (qsn8 * ksn1));
        }
        __syncthreads();

        {
            const float* sp0 = reinterpret_cast<const float*>(sm + kOffSc);
            const bool k_ok  = (SP32_V[lane] != 0);
            const float ksn  = SP32_F(192)[lane];
            #pragma unroll 1
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t hh = wid * 4u + rr;
                const float sc    = (k_ok && (h0 + hh < H_loc)) ? sp0[hh * 32u + lane] : -1e38f;
                const float tmax  = hy41_warp_max(sc);
                const float old_m = SP32_F(64)[hh];
                const float new_m = (tmax > -1e37f) ? fmaxf(old_m, tmax) : old_m;
                const float al    = (old_m == -INFINITY) ? 0.0f : ((new_m == -INFINITY) ? 1.0f : exp2f(old_m - new_m));
                float p           = (sc > -1e37f && new_m > -1e37f) ? exp2f(sc - new_m) : 0.0f;
                const float tsum  = hy41_warp_sum(p);
                if (lane == 0u) {
                    SP32_F(128)[hh] = al;
                    SP32_F(64)[hh]  = new_m;
                    SP32_F(96)[hh]  = fmaf(SP32_F(96)[hh], al, tsum);
                }
                p *= ksn;
                const float psc = fmaxf(hy41_warp_max(p), 1e-12f) * (1.0f / 448.0f);
                sm[kOffP + hh * 32u + lane] = static_cast<uint8_t>(hy41_pack_e4m3x4(p * (1.0f / psc), 0.0f, 0.0f, 0.0f) & 0xFFu);
                if (lane == 0u) SP32_F(160)[hh] = psc;
            }
        }
        __syncthreads();

        {
            auto transpose_half = [&](uint32_t rep_base, uint32_t d_sub) {
                #pragma unroll 1
                for (uint32_t rep = 0u; rep < 2u; ++rep) {
                    const uint32_t tile = tid + (rep_base + rep) * 256u;
                    const uint32_t d0   = (tile >> 3u) << 2u;
                    const uint32_t r0   = (tile & 7u)  << 2u;
                    const uint32_t c16  = d0 >> 4u;
                    const uint32_t c_in = d0 & 15u;
                    const uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 0u) * 576u + hy41_swz_kv(r0 + 0u, c16) * 16u + c_in);
                    const uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 1u) * 576u + hy41_swz_kv(r0 + 1u, c16) * 16u + c_in);
                    const uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 2u) * 576u + hy41_swz_kv(r0 + 2u, c16) * 16u + c_in);
                    const uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 3u) * 576u + hy41_swz_kv(r0 + 3u, c16) * 16u + c_in);
                    const uint32_t t01_lo = __byte_perm(v0, v1, 0x5140u);
                    const uint32_t t23_lo = __byte_perm(v2, v3, 0x5140u);
                    const uint32_t t01_hi = __byte_perm(v0, v1, 0x7362u);
                    const uint32_t t23_hi = __byte_perm(v2, v3, 0x7362u);
                    const uint32_t dl   = d0 - d_sub;
                    const uint32_t vc16 = r0 >> 4u;
                    const uint32_t vcin = r0 & 15u;
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 0u) * 32u + hy41_swz_vt32(dl + 0u, vc16) * 16u + vcin) = __byte_perm(t01_lo, t23_lo, 0x5410u);
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 1u) * 32u + hy41_swz_vt32(dl + 1u, vc16) * 16u + vcin) = __byte_perm(t01_lo, t23_lo, 0x7632u);
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 2u) * 32u + hy41_swz_vt32(dl + 2u, vc16) * 16u + vcin) = __byte_perm(t01_hi, t23_hi, 0x5410u);
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 3u) * 32u + hy41_swz_vt32(dl + 3u, vc16) * 16u + vcin) = __byte_perm(t01_hi, t23_hi, 0x7632u);
                }
            };
            const uint32_t p_hg       = wid >> 2u;
            const uint32_t d_loc_base = (wid & 3u) * 64u;
            const uint32_t lkh        = (lane >> 3u) & 1u;
            const float al0           = SP32_F(128)[p_hg * 16u + g];
            const float al8           = SP32_F(128)[p_hg * 16u + g + 8u];
            const float ps0           = SP32_F(160)[p_hg * 16u + g];
            const float ps8           = SP32_F(160)[p_hg * 16u + g + 8u];

            transpose_half(0u, 0u);
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t pa0, pa1, pa2, pa3;
                hy41_ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (p_hg * 16u + (lane & 15u)) * 32u + (lane >> 4u) * 16u);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const uint32_t d_row = d_loc_base + nt * 8u + (lane & 7u);
                    uint32_t b0, b1;
                    hy41_ldmatrix_x2(b0, b1, sm + kOffSc + d_row * 32u + hy41_swz_vt32(d_row, lkh) * 16u);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    hy41_mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[0][nt] = fmaf(t0, ps0, o0[0][nt] * al0);
                    o1[0][nt] = fmaf(t1, ps0, o1[0][nt] * al0);
                    o2[0][nt] = fmaf(t2, ps8, o2[0][nt] * al8);
                    o3[0][nt] = fmaf(t3, ps8, o3[0][nt] * al8);
                }
            }
#else
            (void)al0; (void)al8; (void)ps0; (void)ps8; (void)d_loc_base; (void)lkh;
#endif
            __syncthreads();
            transpose_half(2u, 256u);
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t pa0, pa1, pa2, pa3;
                hy41_ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (p_hg * 16u + (lane & 15u)) * 32u + (lane >> 4u) * 16u);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const uint32_t d_row = d_loc_base + nt * 8u + (lane & 7u);
                    uint32_t b0, b1;
                    hy41_ldmatrix_x2(b0, b1, sm + kOffSc + d_row * 32u + hy41_swz_vt32(d_row, lkh) * 16u);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    hy41_mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[1][nt] = fmaf(t0, ps0, o0[1][nt] * al0);
                    o1[1][nt] = fmaf(t1, ps0, o1[1][nt] * al0);
                    o2[1][nt] = fmaf(t2, ps8, o2[1][nt] * al8);
                    o3[1][nt] = fmaf(t3, ps8, o3[1][nt] * al8);
                }
            }
#endif
            __syncthreads();
        }
    }

    const uint32_t wid    = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t g      = lane >> 2u;
    const uint32_t t      = lane & 3u;
    const uint32_t p_hg   = wid >> 2u;
    const uint32_t d_base = (wid & 3u) * 64u;
    const uint32_t r0     = p_hg * 16u + g;
    const uint32_t r8     = r0 + 8u;
    const uint32_t hh0    = h0 + r0;
    const uint32_t hh8    = h0 + r8;
    const float inv0 = (hh0 < H_loc && SP32_F(96)[r0] > 0.0f) ? (1.0f / SP32_F(96)[r0]) : 0.0f;
    const float inv8 = (hh8 < H_loc && SP32_F(96)[r8] > 0.0f) ? (1.0f / SP32_F(96)[r8]) : 0.0f;
    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            const uint32_t col0 = half * 256u + d_base + nt * 8u + t * 2u;
            if (hh0 < H_loc) {
                float* dst0 = out_lat + (static_cast<size_t>(m) * H_loc + hh0) * kKvLoraRank + col0;
                dst0[0] = o0[half][nt] * inv0;
                dst0[1] = o1[half][nt] * inv0;
            }
            if (hh8 < H_loc) {
                float* dst8 = out_lat + (static_cast<size_t>(m) * H_loc + hh8) * kKvLoraRank + col0;
                dst8[0] = o2[half][nt] * inv8;
                dst8[1] = o3[half][nt] * inv8;
            }
        }
    }
    #undef SP32_F
    #undef SP32_V
    BE_PDL_TAIL();
}

/* Absorbed MLA V-Unembed + Sigmoid Gate:
 *   `attn_out[m, h, d] = dot(out_lat[m, h, :], W_UV[h, d, :]) * sigmoid(gate[m, h, d])` (`[M, H_loc, 256]`)
 * Fast M=1 kernel (`grid = (16, H_loc, 1)`, `block = 128`, 4 warps x 4 dims = 16 dims/CTA).
 * Non-volatile L1::no_allocate 128-bit streaming loads (`hy41_ld_na_u4`) for full Blackwell MLP! */
__global__ __launch_bounds__(128, 6) void k_hy41_mla_v_unembed_gate(
    const float*         __restrict__ out_lat,  /* [M, H_loc, 512] F32 */
    const __nv_bfloat16* __restrict__ w_uv,     /* [H_loc, 256, 512] BF16 */
    const float*         __restrict__ gate,     /* [M, gate_stride] F32 (nullable) */
    float*               __restrict__ attn_out, /* [M, H_loc, 256] F32 */
    uint32_t M, uint32_t H_loc, uint32_t gate_stride)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = blockIdx.x * 16u + warp * 4u;
    const uint32_t h    = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    if (d0 >= kVHeadDim || h >= H_loc || m >= M) { BE_PDL_TAIL(); return; }

    const float4* lp  = reinterpret_cast<const float4*>(out_lat + (static_cast<size_t>(m) * H_loc + h) * kKvLoraRank);
    const uint4* wp   = reinterpret_cast<const uint4*>(w_uv) + (static_cast<size_t>(h) * kVHeadDim + d0) * 64u;

    const float4 l0a = __ldg(&lp[lane * 2u]);
    const float4 l0b = __ldg(&lp[lane * 2u + 1u]);
    const float4 l1a = __ldg(&lp[(lane + 32u) * 2u]);
    const float4 l1b = __ldg(&lp[(lane + 32u) * 2u + 1u]);

    float acc[4];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint4 raw0 = hy41_ld_na_u4(&wp[r * 64u + lane]);
        const uint4 raw1 = hy41_ld_na_u4(&wp[r * 64u + lane + 32u]);
        float wf[8];
        hy41_unpack8_bf16(raw0, wf);
        float a = fmaf(l0a.x, wf[0], fmaf(l0a.y, wf[1], fmaf(l0a.z, wf[2], fmaf(l0a.w, wf[3],
                  fmaf(l0b.x, wf[4], fmaf(l0b.y, wf[5], fmaf(l0b.z, wf[6], l0b.w * wf[7])))))));
        hy41_unpack8_bf16(raw1, wf);
        a = fmaf(l1a.x, wf[0], fmaf(l1a.y, wf[1], fmaf(l1a.z, wf[2], fmaf(l1a.w, wf[3],
            fmaf(l1b.x, wf[4], fmaf(l1b.y, wf[5], fmaf(l1b.z, wf[6], fmaf(l1b.w, wf[7], a))))))));
        acc[r] = hy41_warp_sum(a);
    }

    if (lane == 0u) {
        const uint32_t gs  = (gate_stride > 0u) ? gate_stride : (H_loc * kVHeadDim);
        const size_t oidx  = (static_cast<size_t>(m) * H_loc + h) * kVHeadDim + d0;
        const size_t gidx  = static_cast<size_t>(m) * gs + static_cast<size_t>(h) * kVHeadDim + d0;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            float v = acc[r];
            if (gate) v *= hy41_sigmoid(gate[gidx + r]);
            attn_out[oidx + r] = v;
        }
    }
    BE_PDL_TAIL();
}

/* Weight-reusing BM=8 V-Unembed + Gate for M = 2..16 (0-ULP bit-identical to `k_hy41_mla_v_unembed_gate`!)
 * Grid: `dim3(256 / 4 = 64, H_loc, (M + 7) / 8)`, Block: `128`. */
__global__ __launch_bounds__(128, 4) void k_hy41_mla_v_unembed_gate_m8(
    const float*         __restrict__ out_lat,
    const __nv_bfloat16* __restrict__ w_uv,
    const float*         __restrict__ gate,
    float*               __restrict__ attn_out,
    uint32_t M, uint32_t H_loc, uint32_t gate_stride)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d    = blockIdx.x * 4u + warp;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 8u;
    if (d >= kVHeadDim || h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t mn = min(8u, M - m0);
    const uint4* wp = reinterpret_cast<const uint4*>(w_uv) + (static_cast<size_t>(h) * kVHeadDim + d) * 64u;
    float w0[8], w1[8];
    hy41_unpack8_bf16(hy41_ld_cs_u4(&wp[lane]), w0);
    hy41_unpack8_bf16(hy41_ld_cs_u4(&wp[lane + 32u]), w1);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t mi = 0u; mi < 8u; ++mi) {
        if (mi < mn) {
            const float4* lp = reinterpret_cast<const float4*>(
                out_lat + (static_cast<size_t>(m0 + mi) * H_loc + h) * kKvLoraRank);
            const float4 l0a = __ldg(&lp[lane * 2u]);
            const float4 l0b = __ldg(&lp[lane * 2u + 1u]);
            const float4 l1a = __ldg(&lp[(lane + 32u) * 2u]);
            const float4 l1b = __ldg(&lp[(lane + 32u) * 2u + 1u]);
            float a = fmaf(l0a.x, w0[0], fmaf(l0a.y, w0[1], fmaf(l0a.z, w0[2], fmaf(l0a.w, w0[3],
                      fmaf(l0b.x, w0[4], fmaf(l0b.y, w0[5], fmaf(l0b.z, w0[6], l0b.w * w0[7])))))));
            a = fmaf(l1a.x, w1[0], fmaf(l1a.y, w1[1], fmaf(l1a.z, w1[2], fmaf(l1a.w, w1[3],
                fmaf(l1b.x, w1[4], fmaf(l1b.y, w1[5], fmaf(l1b.z, w1[6], fmaf(l1b.w, w1[7], a))))))));
            acc[mi] = a;
        }
    }

    const uint32_t gs = (gate_stride > 0u) ? gate_stride : (H_loc * kVHeadDim);
    #pragma unroll
    for (uint32_t mi = 0u; mi < 8u; ++mi) {
        float s = hy41_warp_sum(acc[mi]);
        if (lane == 0u && mi < mn) {
            const uint32_t m = m0 + mi;
            if (gate) {
                s *= hy41_sigmoid(gate[static_cast<size_t>(m) * gs + static_cast<size_t>(h) * kVHeadDim + d]);
            }
            attn_out[(static_cast<size_t>(m) * H_loc + h) * kVHeadDim + d] = s;
        }
    }
    BE_PDL_TAIL();
}

/* F32-weight variant of `k_hy41_mla_v_unembed_gate` */
__global__ __launch_bounds__(128, 6) void k_hy41_mla_v_unembed_gate_f32(
    const float* __restrict__ out_lat,
    const float* __restrict__ w_uv_f32, /* [H_loc, 256, 512] F32 */
    const float* __restrict__ gate,
    float*       __restrict__ attn_out,
    uint32_t M, uint32_t H_loc, uint32_t gate_stride)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = blockIdx.x * 8u + warp * 2u;
    const uint32_t h    = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    if (d0 >= kVHeadDim || h >= H_loc || m >= M) { BE_PDL_TAIL(); return; }

    const float4* lp  = reinterpret_cast<const float4*>(out_lat + (static_cast<size_t>(m) * H_loc + h) * kKvLoraRank);
    const float4* wp0 = reinterpret_cast<const float4*>(w_uv_f32 + (static_cast<size_t>(h) * kVHeadDim + d0) * kKvLoraRank);
    const float4* wp1 = wp0 + 128u;
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t i  = s * 32u + lane;
        const float4 lv   = __ldg(&lp[i]);
        const float4 wv0  = hy41_ld_cs_f4(&wp0[i]);
        const float4 wv1  = hy41_ld_cs_f4(&wp1[i]);
        acc0 = fmaf(lv.x, wv0.x, fmaf(lv.y, wv0.y, fmaf(lv.z, wv0.z, fmaf(lv.w, wv0.w, acc0))));
        acc1 = fmaf(lv.x, wv1.x, fmaf(lv.y, wv1.y, fmaf(lv.z, wv1.z, fmaf(lv.w, wv1.w, acc1))));
    }
    acc0 = hy41_warp_sum(acc0);
    acc1 = hy41_warp_sum(acc1);
    if (lane == 0u) {
        const uint32_t gs = (gate_stride > 0u) ? gate_stride : (H_loc * kVHeadDim);
        const size_t oidx = (static_cast<size_t>(m) * H_loc + h) * kVHeadDim + d0;
        if (gate) {
            const size_t gidx = static_cast<size_t>(m) * gs + static_cast<size_t>(h) * kVHeadDim + d0;
            acc0 *= hy41_sigmoid(gate[gidx]);
            acc1 *= hy41_sigmoid(gate[gidx + 1u]);
        }
        attn_out[oidx]      = acc0;
        attn_out[oidx + 1u] = acc1;
    }
    BE_PDL_TAIL();
}

/* Batched Blackwell BF16 HMMA Tensor Core Prefill `v_unembed_gate` (M > 16, zero cuBLAS dep!).
 * Tiles BM=32 x BN=64 x K_TILE=64 (8 k-tiles over K=512, 13.5 KiB SMEM, 0 spills!).
 * Grid: `dim3(256 / 64 = 4, H_loc, (M + 31) / 32)`, Block: `128`. */
__global__ __launch_bounds__(128, 3) void k_hy41_mla_v_unembed_gate_prefill(
    const float*         __restrict__ out_lat,
    const __nv_bfloat16* __restrict__ w_uv,
    const float*         __restrict__ gate,
    float*               __restrict__ attn_out,
    uint32_t M, uint32_t H_loc, uint32_t gate_stride)
{
    BE_PDL_ENTRY();
    const uint32_t n0   = blockIdx.x * 64u;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 32u;
    if (n0 >= kVHeadDim || h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5u;
    const uint32_t m_wid = wid >> 1u;
    const uint32_t n_wid = wid & 1u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t mn    = min(32u, M - m0);

    __shared__ __nv_bfloat16 sm_a[32][72]; /* 4.6 KiB */
    __shared__ __nv_bfloat16 sm_b[64][72]; /* 9.2 KiB -> 13.8 KiB total */

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < kKvLoraRank; k0 += 64u) {
        /* 32 rows x 16 float4s = 512 -> 4/thread */
        for (uint32_t i = tid; i < 32u * 16u; i += 128u) {
            const uint32_t r  = i >> 4u;
            const uint32_t c4 = i & 15u;
            uint2 pk = make_uint2(0u, 0u);
            if (r < mn) {
                const float4 av = reinterpret_cast<const float4*>(
                    out_lat + (static_cast<size_t>(m0 + r) * H_loc + h) * kKvLoraRank + k0)[c4];
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(av.x, av.y);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(av.z, av.w);
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                *reinterpret_cast<const uint32_t*>(&p1));
            }
            reinterpret_cast<uint2*>(&sm_a[r][0])[c4] = pk;
        }
        /* 64 rows x 8 uint4s = 512 -> 4/thread */
        for (uint32_t i = tid; i < 64u * 8u; i += 128u) {
            const uint32_t r  = i >> 3u;
            const uint32_t c8 = i & 7u;
            reinterpret_cast<uint4*>(&sm_b[r][0])[c8] =
                hy41_ld_cs_u4(&reinterpret_cast<const uint4*>(
                    w_uv + (static_cast<size_t>(h) * kVHeadDim + n0 + r) * kKvLoraRank + k0)[c8]);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kcol = ks * 16u;
            uint32_t a0, a1, a2, a3;
            hy41_ldmatrix_x4(a0, a1, a2, a3, &sm_a[m_wid * 16u + (lane & 15u)][kcol + ((lane >> 4u) << 3u)]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0, b1;
                hy41_ldmatrix_x2(b0, b1, &sm_b[n_wid * 32u + nt * 8u + (lane & 7u)][kcol + (((lane >> 3u) & 1u) << 3u)]);
                hy41_mma_bf16_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#endif
        __syncthreads();
    }

    const uint32_t gs  = (gate_stride > 0u) ? gate_stride : (H_loc * kVHeadDim);
    const uint32_t rm0 = m0 + m_wid * 16u + g;
    const uint32_t rm8 = rm0 + 8u;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col0 = n0 + n_wid * 32u + nt * 8u + t * 2u;
        if (rm0 < M) {
            float v0 = d0[nt], v1 = d1[nt];
            if (gate) {
                const size_t gi = static_cast<size_t>(rm0) * gs + static_cast<size_t>(h) * kVHeadDim + col0;
                v0 *= hy41_sigmoid(gate[gi]);
                v1 *= hy41_sigmoid(gate[gi + 1u]);
            }
            float* dst0 = attn_out + (static_cast<size_t>(rm0) * H_loc + h) * kVHeadDim + col0;
            dst0[0] = v0;
            dst0[1] = v1;
        }
        if (rm8 < M) {
            float v2 = d2[nt], v3 = d3[nt];
            if (gate) {
                const size_t gi = static_cast<size_t>(rm8) * gs + static_cast<size_t>(h) * kVHeadDim + col0;
                v2 *= hy41_sigmoid(gate[gi]);
                v3 *= hy41_sigmoid(gate[gi + 1u]);
            }
            float* dst8 = attn_out + (static_cast<size_t>(rm8) * H_loc + h) * kVHeadDim + col0;
            dst8[0] = v2;
            dst8[1] = v3;
        }
    }
    BE_PDL_TAIL();
}

/* FP8-g32 Absorbed MLA V-Unembed + Sigmoid Gate (M=1, 1.88x less DRAM, 100% 0-ULP == `_fp8_m8`!).
 * 32 lanes x 16 E4M3 bytes = 512 elems exact (1 uint4 per dim per lane!); 4 warps x 4 dims = 16 dims/CTA.
 * Grid: `dim3(256 / 16 = 16, H_loc, 1)`, Block: `128`. */
__global__ __launch_bounds__(128, 6) void k_hy41_mla_v_unembed_gate_fp8(
    const float*         __restrict__ out_lat,  /* [M, H_loc, 512] F32 */
    const uint8_t*       __restrict__ w_uv_fp8, /* [H_loc, 256, 512] E4M3 */
    const __nv_bfloat16* __restrict__ w_uv_sc,  /* [H_loc, 256, 16] BF16 */
    const float*         __restrict__ gate,     /* [M, gate_stride] F32 (nullable) */
    float*               __restrict__ attn_out, /* [M, H_loc, 256] F32 */
    uint32_t M, uint32_t H_loc, uint32_t gate_stride)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = blockIdx.x * 16u + warp * 4u;
    const uint32_t h    = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    if (d0 >= kVHeadDim || h >= H_loc || m >= M) { BE_PDL_TAIL(); return; }

    const float4* lp = reinterpret_cast<const float4*>(out_lat + (static_cast<size_t>(m) * H_loc + h) * kKvLoraRank);
    const float4 l0 = __ldg(&lp[lane * 4u + 0u]);
    const float4 l1 = __ldg(&lp[lane * 4u + 1u]);
    const float4 l2 = __ldg(&lp[lane * 4u + 2u]);
    const float4 l3 = __ldg(&lp[lane * 4u + 3u]);

    const uint4* wp = reinterpret_cast<const uint4*>(w_uv_fp8) + (static_cast<size_t>(h) * kVHeadDim + d0) * 32u;
    const size_t sb = (static_cast<size_t>(h) * kVHeadDim + d0) * 16u + (lane >> 1u);

    const uint4 w0 = hy41_ld_na_u4(&wp[ 0u + lane]);
    const uint4 w1 = hy41_ld_na_u4(&wp[32u + lane]);
    const uint4 w2 = hy41_ld_na_u4(&wp[64u + lane]);
    const uint4 w3 = hy41_ld_na_u4(&wp[96u + lane]);

    const float s0 = __bfloat162float(__ldg(&w_uv_sc[sb +  0u]));
    const float s1 = __bfloat162float(__ldg(&w_uv_sc[sb + 16u]));
    const float s2 = __bfloat162float(__ldg(&w_uv_sc[sb + 32u]));
    const float s3 = __bfloat162float(__ldg(&w_uv_sc[sb + 48u]));

    float a0 = hy41_warp_sum(hy41_dot16_e4m3_f32(w0, l0, l1, l2, l3) * s0);
    float a1 = hy41_warp_sum(hy41_dot16_e4m3_f32(w1, l0, l1, l2, l3) * s1);
    float a2 = hy41_warp_sum(hy41_dot16_e4m3_f32(w2, l0, l1, l2, l3) * s2);
    float a3 = hy41_warp_sum(hy41_dot16_e4m3_f32(w3, l0, l1, l2, l3) * s3);

    if (lane == 0u) {
        const uint32_t gs = (gate_stride > 0u) ? gate_stride : (H_loc * kVHeadDim);
        const size_t oidx = (static_cast<size_t>(m) * H_loc + h) * kVHeadDim + d0;
        if (gate) {
            const size_t gidx = static_cast<size_t>(m) * gs + static_cast<size_t>(h) * kVHeadDim + d0;
            a0 *= hy41_sigmoid(gate[gidx + 0u]);
            a1 *= hy41_sigmoid(gate[gidx + 1u]);
            a2 *= hy41_sigmoid(gate[gidx + 2u]);
            a3 *= hy41_sigmoid(gate[gidx + 3u]);
        }
        attn_out[oidx + 0u] = a0;
        attn_out[oidx + 1u] = a1;
        attn_out[oidx + 2u] = a2;
        attn_out[oidx + 3u] = a3;
    }
    BE_PDL_TAIL();
}

/* Weight-reusing BM=8 FP8-g32 V-Unembed + Gate (M = 2..16, LITERAL 0-ULP == `_fp8`!).
 * Grid: `dim3(256 / 4 = 64, H_loc, (M + 7) / 8)`, Block: `128`. */
__global__ __launch_bounds__(128, 4) void k_hy41_mla_v_unembed_gate_fp8_m8(
    const float*         __restrict__ out_lat,
    const uint8_t*       __restrict__ w_uv_fp8,
    const __nv_bfloat16* __restrict__ w_uv_sc,
    const float*         __restrict__ gate,
    float*               __restrict__ attn_out,
    uint32_t M, uint32_t H_loc, uint32_t gate_stride)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d    = blockIdx.x * 4u + warp;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 8u;
    if (d >= kVHeadDim || h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t mn = min(8u, M - m0);
    const size_t wrow = static_cast<size_t>(h) * kVHeadDim + d;
    const uint4 wv    = hy41_ld_na_u4(&reinterpret_cast<const uint4*>(w_uv_fp8 + wrow * kKvLoraRank)[lane]);
    const float sc    = __bfloat162float(__ldg(&w_uv_sc[wrow * 16u + (lane >> 1u)]));

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t mi = 0u; mi < 8u; ++mi) {
        if (mi < mn) {
            const float4* lp = reinterpret_cast<const float4*>(
                out_lat + (static_cast<size_t>(m0 + mi) * H_loc + h) * kKvLoraRank);
            const float4 l0 = __ldg(&lp[lane * 4u + 0u]);
            const float4 l1 = __ldg(&lp[lane * 4u + 1u]);
            const float4 l2 = __ldg(&lp[lane * 4u + 2u]);
            const float4 l3 = __ldg(&lp[lane * 4u + 3u]);
            acc[mi] = hy41_dot16_e4m3_f32(wv, l0, l1, l2, l3) * sc;
        }
    }

    const uint32_t gs = (gate_stride > 0u) ? gate_stride : (H_loc * kVHeadDim);
    #pragma unroll
    for (uint32_t mi = 0u; mi < 8u; ++mi) {
        float s = hy41_warp_sum(acc[mi]);
        if (lane == 0u && mi < mn) {
            const uint32_t m = m0 + mi;
            if (gate) {
                s *= hy41_sigmoid(gate[static_cast<size_t>(m) * gs + static_cast<size_t>(h) * kVHeadDim + d]);
            }
            attn_out[(static_cast<size_t>(m) * H_loc + h) * kVHeadDim + d] = s;
        }
    }
    BE_PDL_TAIL();
}

/* Batched Blackwell HMMA TC Prefill `v_unembed_gate` for FP8-g32 W_UV (M > 16).
 * Grid: `dim3(256 / 64 = 4, H_loc, (M + 31) / 32)`, Block: `128`. */
__global__ __launch_bounds__(128, 3) void k_hy41_mla_v_unembed_gate_fp8_prefill(
    const float*         __restrict__ out_lat,
    const uint8_t*       __restrict__ w_uv_fp8,
    const __nv_bfloat16* __restrict__ w_uv_sc,
    const float*         __restrict__ gate,
    float*               __restrict__ attn_out,
    uint32_t M, uint32_t H_loc, uint32_t gate_stride)
{
    BE_PDL_ENTRY();
    const uint32_t n0   = blockIdx.x * 64u;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 32u;
    if (n0 >= kVHeadDim || h >= H_loc || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5u;
    const uint32_t m_wid = wid >> 1u;
    const uint32_t n_wid = wid & 1u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t mn    = min(32u, M - m0);

    __shared__ __nv_bfloat16 sm_a[32][72];
    __shared__ __nv_bfloat16 sm_b[64][72];

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < kKvLoraRank; k0 += 64u) {
        for (uint32_t i = tid; i < 32u * 16u; i += 128u) {
            const uint32_t r  = i >> 4u;
            const uint32_t c4 = i & 15u;
            uint2 pk = make_uint2(0u, 0u);
            if (r < mn) {
                const float4 av = reinterpret_cast<const float4*>(
                    out_lat + (static_cast<size_t>(m0 + r) * H_loc + h) * kKvLoraRank + k0)[c4];
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(av.x, av.y);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(av.z, av.w);
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                *reinterpret_cast<const uint32_t*>(&p1));
            }
            reinterpret_cast<uint2*>(&sm_a[r][0])[c4] = pk;
        }
        /* 64 rows x 4 uint4s (64 FP8 bytes) = 256 -> 2/thread */
        for (uint32_t i = tid; i < 64u * 4u; i += 128u) {
            const uint32_t r   = i >> 2u;
            const uint32_t c16 = i & 3u;
            const size_t wrow  = static_cast<size_t>(h) * kVHeadDim + n0 + r;
            const uint4 raw = hy41_ld_na_u4(&reinterpret_cast<const uint4*>(w_uv_fp8 + wrow * kKvLoraRank + k0)[c16]);
            const float sc  = __bfloat162float(__ldg(&w_uv_sc[wrow * 16u + ((k0 + c16 * 16u) >> 5u)]));
            uint2* dst2 = reinterpret_cast<uint2*>(&sm_b[r][c16 * 16u]);
            dst2[0] = hy41_fp8x4_to_bf16x4(raw.x, sc);
            dst2[1] = hy41_fp8x4_to_bf16x4(raw.y, sc);
            dst2[2] = hy41_fp8x4_to_bf16x4(raw.z, sc);
            dst2[3] = hy41_fp8x4_to_bf16x4(raw.w, sc);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kcol = ks * 16u;
            uint32_t a0, a1, a2, a3;
            hy41_ldmatrix_x4(a0, a1, a2, a3, &sm_a[m_wid * 16u + (lane & 15u)][kcol + ((lane >> 4u) << 3u)]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0, b1;
                hy41_ldmatrix_x2(b0, b1, &sm_b[n_wid * 32u + nt * 8u + (lane & 7u)][kcol + (((lane >> 3u) & 1u) << 3u)]);
                hy41_mma_bf16_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#endif
        __syncthreads();
    }

    const uint32_t gs  = (gate_stride > 0u) ? gate_stride : (H_loc * kVHeadDim);
    const uint32_t rm0 = m0 + m_wid * 16u + g;
    const uint32_t rm8 = rm0 + 8u;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col0 = n0 + n_wid * 32u + nt * 8u + t * 2u;
        if (rm0 < M) {
            float v0 = d0[nt], v1 = d1[nt];
            if (gate) {
                const size_t gi = static_cast<size_t>(rm0) * gs + static_cast<size_t>(h) * kVHeadDim + col0;
                v0 *= hy41_sigmoid(gate[gi]);
                v1 *= hy41_sigmoid(gate[gi + 1u]);
            }
            float* dst0 = attn_out + (static_cast<size_t>(rm0) * H_loc + h) * kVHeadDim + col0;
            dst0[0] = v0;
            dst0[1] = v1;
        }
        if (rm8 < M) {
            float v2 = d2[nt], v3 = d3[nt];
            if (gate) {
                const size_t gi = static_cast<size_t>(rm8) * gs + static_cast<size_t>(h) * kVHeadDim + col0;
                v2 *= hy41_sigmoid(gate[gi]);
                v3 *= hy41_sigmoid(gate[gi + 1u]);
            }
            float* dst8 = attn_out + (static_cast<size_t>(rm8) * H_loc + h) * kVHeadDim + col0;
            dst8[0] = v2;
            dst8[1] = v3;
        }
    }
    BE_PDL_TAIL();
}

/* -------- Compressed Indexer (DSA layers only) -------- */

/* 4-Token Gated Softmax IndexPool + RMSNorm + Trailing-64 Interleaved RoPE (`theta = 1e7`):
 *   For each completed 4-token group `g` (`0..num_groups-1`, global group `dst_group + g`,
 *   token base position `base_pos + g*4`):
 *     v_j = k_tok[4g+j] @ W_kv^T
 *     g_j = k_tok[4g+j] @ W_kg^T + intra_ape[j]
 *     w_j[d] = softmax_j(g_j[d])
 *     pooled[d] = sum_j w_j[d] * v_j[d]
 *     normed = RMSNorm(pooled, key_norm, rms_eps)
 *     K_grp[dst_group + g, :] = Tail64InterleavedRoPE(normed, pos = base_pos + g*4, theta = 1e7)
 * Grid: `(num_groups + 3) / 4`, Block: `256` (4 groups/CTA, coalesced [128][33] SMEM weight tiles). */
__global__ __launch_bounds__(256, 2) void k_hy41_dsa_pool_group4(
    const float* __restrict__ k_tok,     /* [num_groups * 4, 128] F32 */
    const float* __restrict__ W_kv,      /* [128, 128] F32 (row-major [d_out, k_in]) */
    const float* __restrict__ W_kg,      /* [128, 128] F32 (row-major [d_out, k_in]) */
    const float* __restrict__ intra_ape, /* [4, 128] F32 */
    const float* __restrict__ key_norm,  /* [128] F32 */
    const float* __restrict__ inv_freq,  /* [32] F32 (nullable -> computes from theta=1e7) */
    float*       __restrict__ K_grp_out, /* [max_groups, 128] F32 */
    uint32_t num_groups, uint32_t dst_group_offset, uint32_t base_pos,
    float theta, float rms_eps)
{
    BE_PDL_ENTRY();
    const uint32_t g0 = blockIdx.x * 4u;
    if (g0 >= num_groups) { BE_PDL_TAIL(); return; }
    const uint32_t ng      = min(4u, num_groups - g0);
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t warp    = tid >> 5u;
    const uint32_t half_id = tid >> 7u; /* 0 or 1 */
    const uint32_t d       = tid & 127u;

    __shared__ float tok_sh[4][4][128]; /* 8 KiB */
    __shared__ float vw_sh[128][33];    /* 16.5 KiB */
    __shared__ float gw_sh[128][33];    /* 16.5 KiB */
    __shared__ float pooled_sh[4][128]; /* 2 KiB */
    __shared__ float sg_sq[4][4];
    __shared__ float inv_rms_sh[4];

    for (uint32_t e = tid; e < 16u * 128u; e += 256u) {
        const uint32_t t   = e >> 7u;
        const uint32_t col = e & 127u;
        const uint32_t gl  = t >> 2u;
        const uint32_t j   = t & 3u;
        tok_sh[gl][j][col] = (gl < ng)
            ? k_tok[(static_cast<size_t>(g0 + gl) * 4u + j) * 128u + col]
            : 0.0f;
    }
    __syncthreads();

    const uint32_t gA = half_id;
    const uint32_t gB = half_id + 2u;
    float vA0 = 0.0f, vA1 = 0.0f, vA2 = 0.0f, vA3 = 0.0f;
    float gA0 = __ldg(&intra_ape[0u * 128u + d]);
    float gA1 = __ldg(&intra_ape[1u * 128u + d]);
    float gA2 = __ldg(&intra_ape[2u * 128u + d]);
    float gA3 = __ldg(&intra_ape[3u * 128u + d]);
    float vB0 = 0.0f, vB1 = 0.0f, vB2 = 0.0f, vB3 = 0.0f;
    float gB0 = gA0, gB1 = gA1, gB2 = gA2, gB3 = gA3;

    for (uint32_t k0 = 0u; k0 < 128u; k0 += 32u) {
        const uint32_t c  = tid & 31u;
        const uint32_t r0 = tid >> 5u;
        #pragma unroll
        for (uint32_t rs = 0u; rs < 128u; rs += 8u) {
            const uint32_t r = rs + r0;
            vw_sh[r][c] = __ldg(&W_kv[r * 128u + k0 + c]);
            gw_sh[r][c] = __ldg(&W_kg[r * 128u + k0 + c]);
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            const float wv = vw_sh[d][kk];
            const float wg = gw_sh[d][kk];
            const uint32_t k = k0 + kk;
            if (gA < ng) {
                const float t0 = tok_sh[gA][0][k], t1 = tok_sh[gA][1][k];
                const float t2 = tok_sh[gA][2][k], t3 = tok_sh[gA][3][k];
                vA0 = fmaf(t0, wv, vA0); gA0 = fmaf(t0, wg, gA0);
                vA1 = fmaf(t1, wv, vA1); gA1 = fmaf(t1, wg, gA1);
                vA2 = fmaf(t2, wv, vA2); gA2 = fmaf(t2, wg, gA2);
                vA3 = fmaf(t3, wv, vA3); gA3 = fmaf(t3, wg, gA3);
            }
            if (gB < ng) {
                const float t0 = tok_sh[gB][0][k], t1 = tok_sh[gB][1][k];
                const float t2 = tok_sh[gB][2][k], t3 = tok_sh[gB][3][k];
                vB0 = fmaf(t0, wv, vB0); gB0 = fmaf(t0, wg, gB0);
                vB1 = fmaf(t1, wv, vB1); gB1 = fmaf(t1, wg, gB1);
                vB2 = fmaf(t2, wv, vB2); gB2 = fmaf(t2, wg, gB2);
                vB3 = fmaf(t3, wv, vB3); gB3 = fmaf(t3, wg, gB3);
            }
        }
        __syncthreads();
    }

    float accA = 0.0f, accB = 0.0f;
    if (gA < ng) {
        const float mx  = fmaxf(fmaxf(gA0, gA1), fmaxf(gA2, gA3));
        const float e0  = expf(gA0 - mx), e1 = expf(gA1 - mx), e2 = expf(gA2 - mx), e3 = expf(gA3 - mx);
        const float inv = 1.0f / (e0 + e1 + e2 + e3);
        accA = (e0 * vA0 + e1 * vA1 + e2 * vA2 + e3 * vA3) * inv;
        pooled_sh[gA][d] = accA;
    }
    if (gB < ng) {
        const float mx  = fmaxf(fmaxf(gB0, gB1), fmaxf(gB2, gB3));
        const float e0  = expf(gB0 - mx), e1 = expf(gB1 - mx), e2 = expf(gB2 - mx), e3 = expf(gB3 - mx);
        const float inv = 1.0f / (e0 + e1 + e2 + e3);
        accB = (e0 * vB0 + e1 * vB1 + e2 * vB2 + e3 * vB3) * inv;
        pooled_sh[gB][d] = accB;
    }

    const float sqA = hy41_warp_sum((gA < ng) ? (accA * accA) : 0.0f);
    const float sqB = hy41_warp_sum((gB < ng) ? (accB * accB) : 0.0f);
    if (lane == 0u) {
        sg_sq[gA][warp & 3u] = sqA;
        sg_sq[gB][warp & 3u] = sqB;
    }
    __syncthreads();
    if (tid < ng) {
        const float tot = sg_sq[tid][0] + sg_sq[tid][1] + sg_sq[tid][2] + sg_sq[tid][3];
        inv_rms_sh[tid] = rsqrtf(tot / 128.0f + rms_eps);
    }
    __syncthreads();

    const float nw = __ldg(&key_norm[d]);
    if (gA < ng) pooled_sh[gA][d] = pooled_sh[gA][d] * inv_rms_sh[gA] * nw;
    if (gB < ng) pooled_sh[gB][d] = pooled_sh[gB][d] * inv_rms_sh[gB] * nw;
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t gl = (pass == 0) ? gA : gB;
        if (gl < ng) {
            const uint32_t grp   = g0 + gl;
            const size_t   obase = static_cast<size_t>(dst_group_offset + grp) * 128u;
            if (d < 64u) {
                K_grp_out[obase + d] = pooled_sh[gl][d];
            } else {
                const uint32_t rd   = d - 64u;
                const uint32_t pair = rd >> 1u;
                const double ang = static_cast<double>(base_pos + grp * 4u) *
                                   hy41_rope_inv_freq(inv_freq, theta, pair);
                float s, c;
                hy41_sincos_zerostack(ang, s, c);
                const float xe = pooled_sh[gl][64u + (pair << 1u)];
                const float xo = pooled_sh[gl][64u + (pair << 1u) + 1u];
                K_grp_out[obase + d] = ((rd & 1u) == 0u) ? (xe * c - xo * s) : (xo * c + xe * s);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Compressed Indexer ReLU-MQA Scoring + Exact Top-511 Historical Group Selection (smaller-g tie-break)
 * + Own Group (`q_pos / 4`) -> `topk_groups [M, 512]` (and optional `topk_tokens [M, 2048]`!).
 *   `score(g) = sum_{h=0..15} ReLU(dot(Q_ix[m, h], K_grp[g])) * (w_ix[m, h] * 0.0220970869f)`
 *   for `g < min(q_pos / 4, g_total)`.
 * Zero scratch required up to 6144 groups (24,576 tokens) via SMEM key cache; for longer context
 * pass `d_scores_scratch [M, score_stride]` (or nullptr for exact scratch-free recompute).
 * Grid: `M`, Block: `256`. */
__global__ __launch_bounds__(256, 1) void k_hy41_dsa_score_topk512(
    const float*   __restrict__ Q_ix,            /* [M, 16, 128] F32 (post tail-64 RoPE) */
    const float*   __restrict__ w_ix,            /* [M, 16] F32 (raw head weights; scaled by 0.0220970869f) */
    const float*   __restrict__ K_grp,           /* [g_total, 128] F32 */
    int32_t*       __restrict__ topk_groups,     /* [M, 512] I32 (511 hist + own group at [511]) */
    int32_t*       __restrict__ topk_tokens,     /* optional [M, 2048] I32 (nullable) */
    float*         __restrict__ d_scores_scratch,/* optional [M, score_stride] F32 (nullable) */
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t g_total, uint32_t score_stride)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5u;  /* 0..7 */
    const uint32_t lane  = tid & 31u;
    const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t own_grp   = q_pos >> 2u;
    const uint32_t valid_end = min(own_grp, g_total);

    constexpr uint32_t kSmemOrdCap = 6144u; /* 24 KiB -> zero scratch up to 24,576 tokens! */
    __shared__ float    s_q[16][128];       /*  8 KiB */
    __shared__ float    s_w[16];            /* 64 B   */
    __shared__ uint32_t s_ord[kSmemOrdCap]; /* 24 KiB */
    __shared__ uint32_t s_hist[2048];       /*  8 KiB */
    __shared__ int32_t  s_sel[512];         /*  2 KiB -> ~42.1 KiB total */
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_eq_limit;
    __shared__ uint32_t s_b_idx;
    __shared__ uint32_t s_rem_k;

    if (valid_end <= kIdxHistTopK) {
        for (uint32_t g = tid; g < kIdxHistTopK; g += 256u) {
            s_sel[g] = (g < valid_end) ? static_cast<int32_t>(g) : -1;
        }
        __syncthreads();
    } else {
        /* Load Q_ix[m, 16, 128] (512 float4s = 2 per thread) & scaled w_ix[m, 16] */
        const float4* q_src = reinterpret_cast<const float4*>(Q_ix + static_cast<size_t>(m) * 16u * 128u);
        float4*       q_dst = reinterpret_cast<float4*>(&s_q[0][0]);
        q_dst[tid]        = q_src[tid];
        q_dst[tid + 256u] = q_src[tid + 256u];
        if (tid < 16u) {
            s_w[tid] = w_ix[static_cast<size_t>(m) * 16u + tid] * kIdxWeightScale;
        }
        __syncthreads();

        const bool use_smem    = (valid_end <= kSmemOrdCap);
        const bool use_scratch = (!use_smem && d_scores_scratch != nullptr && score_stride >= valid_end);
        float* srow = use_scratch ? (d_scores_scratch + static_cast<size_t>(m) * score_stride) : nullptr;

        /* Helper: score a single group `g` across all 32 lanes of a warp */
        auto warp_score_group = [&](uint32_t g) -> float {
            const float4 kv = reinterpret_cast<const float4*>(K_grp + static_cast<size_t>(g) * 128u)[lane];
            float total = 0.0f;
            #pragma unroll 4
            for (uint32_t h = 0u; h < 16u; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(&s_q[h][0])[lane];
                float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                dot = hy41_warp_sum(dot);
                if (dot > 0.0f) total = fmaf(dot, s_w[h], total);
            }
            return total;
        };

        /* Parallel 256-thread descending prefix scan over s_hist[0..B-1] */
        auto find_bucket_desc = [&](uint32_t B, uint32_t target) {
            const uint32_t chunk   = B >> 8u; /* 8 for B=2048, 4 for B=1024 */
            const uint32_t top_idx = (B - 1u) - tid * chunk;
            uint32_t my_sum = 0u;
            for (uint32_t j = 0u; j < chunk; ++j) my_sum += s_hist[top_idx - j];
            uint32_t wp = my_sum;
            #pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const uint32_t u = __shfl_up_sync(0xFFFFFFFFu, wp, off);
                if (lane >= off) wp += u;
            }
            if (lane == 31u) s_warp_cnt[wid] = wp;
            __syncthreads();
            uint32_t w_before = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) w_before += s_warp_cnt[w];
            }
            const uint32_t before = w_before + (wp - my_sum);
            if (before < target && before + my_sum >= target) {
                uint32_t acc = before;
                for (uint32_t j = 0u; j < chunk; ++j) {
                    const uint32_t idx = top_idx - j;
                    const uint32_t c   = s_hist[idx];
                    if (acc + c >= target) {
                        s_b_idx = idx;
                        s_rem_k = target - acc;
                        break;
                    }
                    acc += c;
                }
            }
            __syncthreads();
        };

        /* Pass 1: Score all groups [0..valid_end) + 11-bit coarse histogram (bits 31..21) */
        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
        __syncthreads();

        for (uint32_t g0 = 0u; g0 < valid_end; g0 += 8u) {
            const uint32_t g = g0 + wid;
            if (g < valid_end) {
                const float sc = warp_score_group(g);
                if (lane == 0u) {
                    const uint32_t ord = hy41_f2ord(sc);
                    if (use_smem) s_ord[g] = ord;
                    else if (srow) srow[g] = sc;
                    atomicAdd(&s_hist[ord >> 21u], 1u);
                }
            }
        }
        __syncthreads();
        find_bucket_desc(2048u, kIdxHistTopK);
        const uint32_t b1     = s_b_idx;
        const uint32_t rem_k1 = s_rem_k;

        /* Pass 2: 11-bit medium histogram (bits 20..10) within bucket b1 */
        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
        __syncthreads();
        if (use_smem || srow) {
            for (uint32_t g = tid; g < valid_end; g += 256u) {
                const uint32_t ord = use_smem ? s_ord[g] : hy41_f2ord(srow[g]);
                if ((ord >> 21u) == b1) atomicAdd(&s_hist[(ord >> 10u) & 2047u], 1u);
            }
        } else {
            for (uint32_t g0 = 0u; g0 < valid_end; g0 += 8u) {
                const uint32_t g = g0 + wid;
                if (g < valid_end) {
                    const float sc = warp_score_group(g);
                    if (lane == 0u) {
                        const uint32_t ord = hy41_f2ord(sc);
                        if ((ord >> 21u) == b1) atomicAdd(&s_hist[(ord >> 10u) & 2047u], 1u);
                    }
                }
            }
        }
        __syncthreads();
        find_bucket_desc(2048u, rem_k1);
        const uint32_t b2     = s_b_idx;
        const uint32_t rem_k2 = s_rem_k;

        /* Pass 3: 10-bit exact histogram (bits 9..0) within (b1, b2) */
        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix22 = (b1 << 11u) | b2;
        if (use_smem || srow) {
            for (uint32_t g = tid; g < valid_end; g += 256u) {
                const uint32_t ord = use_smem ? s_ord[g] : hy41_f2ord(srow[g]);
                if ((ord >> 10u) == prefix22) atomicAdd(&s_hist[ord & 1023u], 1u);
            }
        } else {
            for (uint32_t g0 = 0u; g0 < valid_end; g0 += 8u) {
                const uint32_t g = g0 + wid;
                if (g < valid_end) {
                    const float sc = warp_score_group(g);
                    if (lane == 0u) {
                        const uint32_t ord = hy41_f2ord(sc);
                        if ((ord >> 10u) == prefix22) atomicAdd(&s_hist[ord & 1023u], 1u);
                    }
                }
            }
        }
        __syncthreads();
        find_bucket_desc(1024u, rem_k2);
        if (tid == 0u) {
            s_thresh   = (prefix22 << 10u) | s_b_idx;
            s_eq_limit = s_rem_k;
        }
        __syncthreads();

        /* Collect top-511 historical groups in ascending g order (ties broken by smaller g!) */
        const uint32_t tk = s_thresh;
        for (uint32_t i = tid; i < 512u; i += 256u) s_sel[i] = -1;
        __syncthreads();

        auto rank_in_chunk = [&](bool v, uint32_t& total) -> uint32_t {
            const uint32_t b = __ballot_sync(0xFFFFFFFFu, v);
            if (lane == 0u) s_warp_cnt[wid] = static_cast<uint32_t>(__popc(b));
            __syncthreads();
            uint32_t before = static_cast<uint32_t>(__popc(b & ((1u << lane) - 1u)));
            total = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t c = s_warp_cnt[w];
                if (w < wid) before += c;
                total += c;
            }
            __syncthreads();
            return before;
        };

        uint32_t ties_left = s_eq_limit;
        uint32_t base_out  = 0u;
        if (use_smem || srow) {
            for (uint32_t base = 0u; base < valid_end; base += 256u) {
                const uint32_t g = base + tid;
                const uint32_t ord = (g < valid_end)
                    ? (use_smem ? s_ord[g] : hy41_f2ord(srow[g]))
                    : 0u;
                const bool is_eq = (g < valid_end) && (ord == tk);
                uint32_t n_eq = 0u, n_take = 0u;
                const uint32_t eq_rank = rank_in_chunk(is_eq, n_eq);
                const bool take = ((g < valid_end) && (ord > tk)) || (is_eq && eq_rank < ties_left);
                const uint32_t pos = base_out + rank_in_chunk(take, n_take);
                if (take && pos < kIdxHistTopK) s_sel[pos] = static_cast<int32_t>(g);
                ties_left -= min(ties_left, n_eq);
                base_out  += n_take;
            }
        } else {
            /* Scratch-free >24K context collect in 256-group chunks buffered through s_ord[0..255] */
            for (uint32_t base = 0u; base < valid_end; base += 256u) {
                const uint32_t chunk_end = min(valid_end, base + 256u);
                for (uint32_t g0 = base; g0 < chunk_end; g0 += 8u) {
                    const uint32_t g = g0 + wid;
                    if (g < chunk_end) {
                        const float sc = warp_score_group(g);
                        if (lane == 0u) s_ord[g - base] = hy41_f2ord(sc);
                    }
                }
                __syncthreads();
                const uint32_t g = base + tid;
                const uint32_t ord = (g < chunk_end) ? s_ord[tid] : 0u;
                const bool is_eq = (g < chunk_end) && (ord == tk);
                uint32_t n_eq = 0u, n_take = 0u;
                const uint32_t eq_rank = rank_in_chunk(is_eq, n_eq);
                const bool take = ((g < chunk_end) && (ord > tk)) || (is_eq && eq_rank < ties_left);
                const uint32_t pos = base_out + rank_in_chunk(take, n_take);
                if (take && pos < kIdxHistTopK) s_sel[pos] = static_cast<int32_t>(g);
                ties_left -= min(ties_left, n_eq);
                base_out  += n_take;
                __syncthreads();
            }
        }
        __syncthreads();
    }

    /* Write topk_groups [M, 512]: 511 historical groups + own_grp at slot 511 */
    if (tid == 0u) s_sel[kIdxHistTopK] = static_cast<int32_t>(own_grp);
    __syncthreads();

    if (topk_groups) {
        int32_t* gdst = topk_groups + static_cast<size_t>(m) * kIdxGroupTopK;
        gdst[tid]        = s_sel[tid];
        gdst[tid + 256u] = s_sel[tid + 256u];
    }

    /* Optional direct expansion to causal topk_tokens [M, 2048] */
    if (topk_tokens) {
        int32_t* tdst = topk_tokens + static_cast<size_t>(m) * kIdxTopK;
        for (uint32_t col = tid; col < kIdxTopK; col += 256u) {
            const uint32_t gi  = col >> 2u;
            const uint32_t r   = col & 3u;
            const int32_t  grp = s_sel[gi];
            int32_t tok = -1;
            if (grp >= 0) {
                const uint32_t cand = static_cast<uint32_t>(grp) * 4u + r;
                if (cand <= q_pos) tok = static_cast<int32_t>(cand);
            }
            tdst[col] = tok;
        }
    }
    BE_PDL_TAIL();
}

/* Blackwell BF16 Tensor Core Compressed Indexer Scoring (`M > 16`, `BM = 16, BN = 128`):
 *   - Bank-free `+8` padded `sm_k[128][136]` + `sm_q[16][136]` (`39.25 KiB` -> 2 CTAs/SM!)
 *   - Instantly skips tiles where `max_valid <= 511` (no score needed when all historical groups fit!)
 *   - Grid: `dim3((g_total + 127) / 128, (M + 15) / 16)`, Block: `128`. */
__global__ __launch_bounds__(128, 2) void k_hy41_dsa_scores_tc(
    const float* __restrict__ Q_ix,    /* [M, 16, 128] F32 */
    const float* __restrict__ w_ix,    /* [M, 16] F32 */
    const float* __restrict__ K_grp,   /* [g_total, 128] F32 */
    float*       __restrict__ scores,  /* [M, score_stride] F32 */
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t g_total, uint32_t score_stride)
{
    BE_PDL_ENTRY();
    const uint32_t g0 = blockIdx.x * 128u;
    const uint32_t m0 = blockIdx.y * 16u;
    if (g0 >= g_total || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t base_pos  = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
    const uint32_t max_valid = min((base_pos + min(M - 1u, m0 + 15u)) >> 2u, g_total);
    if (max_valid <= kIdxHistTopK) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;   /* 0..3 -> 32 groups */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;  /* 0..7 */
    const uint32_t t    = lane & 3u;   /* 0..3 */

    if (g0 >= max_valid) {
        for (uint32_t idx = tid; idx < 16u * 128u; idx += 128u) {
            const uint32_t rm = m0 + (idx >> 7u);
            const uint32_t cg = g0 + (idx & 127u);
            if (rm < M && cg < g_total) scores[static_cast<size_t>(rm) * score_stride + cg] = -INFINITY;
        }
        BE_PDL_TAIL();
        return;
    }

    __shared__ __nv_bfloat16 sm_k[128][136]; /* 34.0 KiB */
    __shared__ __nv_bfloat16 sm_q[16][136];  /*  4.25 KiB */
    __shared__ float         sm_w[16][16];   /*  1.0 KiB -> 39.25 KiB total */

    /* Load K_grp[g0..g0+127, 128] F32 -> BF16 SMEM (128 * 32 float4s = 4096 -> 32/thread) */
    for (uint32_t i = tid; i < 128u * 32u; i += 128u) {
        const uint32_t r  = i >> 5u;
        const uint32_t c4 = i & 31u;
        const uint32_t gg = g0 + r;
        uint2 pk = make_uint2(0u, 0u);
        if (gg < g_total) {
            const float4 kv = hy41_ld_na_f4(&reinterpret_cast<const float4*>(K_grp + static_cast<size_t>(gg) * 128u)[c4]);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(kv.x, kv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(kv.z, kv.w);
            pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                            *reinterpret_cast<const uint32_t*>(&p1));
        }
        reinterpret_cast<uint2*>(&sm_k[r][0])[c4] = pk;
    }
    for (uint32_t i = tid; i < 256u; i += 128u) {
        const uint32_t r  = i >> 4u;
        const uint32_t h  = i & 15u;
        const uint32_t rm = m0 + r;
        sm_w[r][h] = (rm < M) ? (w_ix[static_cast<size_t>(rm) * 16u + h] * kIdxWeightScale) : 0.0f;
    }
    __syncthreads();

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t h = 0u; h < 16u; ++h) {
        for (uint32_t i = tid; i < 16u * 32u; i += 128u) {
            const uint32_t r  = i >> 5u;
            const uint32_t c4 = i & 31u;
            const uint32_t rm = m0 + r;
            uint2 pk = make_uint2(0u, 0u);
            if (rm < M) {
                const float4 qv = reinterpret_cast<const float4*>(Q_ix + (static_cast<size_t>(rm) * 16u + h) * 128u)[c4];
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(qv.x, qv.y);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(qv.z, qv.w);
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                *reinterpret_cast<const uint32_t*>(&p1));
            }
            reinterpret_cast<uint2*>(&sm_q[r][0])[c4] = pk;
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const uint32_t* qa0 = reinterpret_cast<const uint32_t*>(&sm_q[g][0]);
        const uint32_t* qa8 = reinterpret_cast<const uint32_t*>(&sm_q[g + 8u][0]);
        const float w_r0 = sm_w[g][h];
        const float w_r8 = sm_w[g + 8u][h];

        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t* kb = reinterpret_cast<const uint32_t*>(&sm_k[wid * 32u + nt * 8u + g][0]);
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t ko = ks * 8u;
                hy41_mma_bf16_m16n8k16(d0, d1, d2, d3,
                                       qa0[ko + t], qa8[ko + t], qa0[ko + 4u + t], qa8[ko + 4u + t],
                                       kb[ko + t], kb[ko + 4u + t]);
            }
            if (d0 > 0.0f) acc0[nt] = fmaf(d0, w_r0, acc0[nt]);
            if (d1 > 0.0f) acc1[nt] = fmaf(d1, w_r0, acc1[nt]);
            if (d2 > 0.0f) acc2[nt] = fmaf(d2, w_r8, acc2[nt]);
            if (d3 > 0.0f) acc3[nt] = fmaf(d3, w_r8, acc3[nt]);
        }
#endif
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        auto store_sc = [&](uint32_t r_off, uint32_t c_off, float val) {
            const uint32_t rm = m0 + r_off;
            const uint32_t cg = g0 + wid * 32u + nt * 8u + c_off;
            if (rm < M && cg < g_total) {
                const uint32_t vend = min((base_pos + rm) >> 2u, g_total);
                scores[static_cast<size_t>(rm) * score_stride + cg] = (cg < vend) ? val : -INFINITY;
            }
        };
        store_sc(g,      t * 2u,      acc0[nt]);
        store_sc(g,      t * 2u + 1u, acc1[nt]);
        store_sc(g + 8u, t * 2u,      acc2[nt]);
        store_sc(g + 8u, t * 2u + 1u, acc3[nt]);
    }
    BE_PDL_TAIL();
}

/* Multi-CTA Vectorized FP32 Compressed Indexer Scoring (`M <= 16`, exact 0-ULP Law-7!):
 *   - 8 warps = 8 groups/CTA, loads `Q_ix[m, 16, 128]` ONCE into 8 KiB SMEM -> saturates all 48 SMs on M=1!
 *   - Exact same FP32 reduction order as `k_hy41_dsa_score_topk512` (0-ULP bit-identical!).
 *   - Grid: `dim3((g_total + 7) / 8, M)`, Block: `256`. */
__global__ __launch_bounds__(256, 3) void k_hy41_dsa_scores_vec(
    const float* __restrict__ Q_ix,    /* [M, 16, 128] F32 */
    const float* __restrict__ w_ix,    /* [M, 16] F32 */
    const float* __restrict__ K_grp,   /* [g_total, 128] F32 */
    float*       __restrict__ scores,  /* [M, score_stride] F32 */
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t g_total, uint32_t score_stride)
{
    BE_PDL_ENTRY();
    const uint32_t m  = blockIdx.y;
    const uint32_t g0 = blockIdx.x * 8u;
    if (m >= M || g0 >= g_total) { BE_PDL_TAIL(); return; }

    const uint32_t base_pos  = d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos;
    const uint32_t valid_end = min((base_pos + m) >> 2u, g_total);
    if (valid_end <= kIdxHistTopK) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (g0 >= valid_end) {
        if (tid < 8u && g0 + tid < g_total) {
            scores[static_cast<size_t>(m) * score_stride + g0 + tid] = -INFINITY;
        }
        BE_PDL_TAIL();
        return;
    }

    __shared__ float s_q[16][128]; /* 8 KiB */
    __shared__ float s_w[16];
    const float4* q_src = reinterpret_cast<const float4*>(Q_ix + static_cast<size_t>(m) * 16u * 128u);
    float4*       q_dst = reinterpret_cast<float4*>(&s_q[0][0]);
    q_dst[tid]        = q_src[tid];
    q_dst[tid + 256u] = q_src[tid + 256u];
    if (tid < 16u) s_w[tid] = w_ix[static_cast<size_t>(m) * 16u + tid] * kIdxWeightScale;
    __syncthreads();

    const uint32_t grp = g0 + warp;
    if (grp >= g_total) { BE_PDL_TAIL(); return; }
    if (grp >= valid_end) {
        if (lane == 0u) scores[static_cast<size_t>(m) * score_stride + grp] = -INFINITY;
        BE_PDL_TAIL();
        return;
    }

    const float4 kv = hy41_ld_na_f4(&reinterpret_cast<const float4*>(K_grp + static_cast<size_t>(grp) * 128u)[lane]);
    float total = 0.0f;
    #pragma unroll 4
    for (uint32_t h = 0u; h < 16u; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(&s_q[h][0])[lane];
        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        dot = hy41_warp_sum(dot);
        if (dot > 0.0f) total = fmaf(dot, s_w[h], total);
    }
    if (lane == 0u) {
        scores[static_cast<size_t>(m) * score_stride + grp] = total;
    }
    BE_PDL_TAIL();
}

/* Fast Exact 3-Pass Radix Top-511 Selection from precomputed `scores[M, score_stride]`
 * with `8192`-group (32K-token) SMEM score-order cache (1.0x DRAM up to 32K ctx, 2 CTAs/SM!).
 * Grid: `M`, Block: `256`. */
__global__ __launch_bounds__(256, 2) void k_hy41_dsa_topk512_from_scores(
    const float*   __restrict__ scores,      /* [M, score_stride] F32 */
    int32_t*       __restrict__ topk_groups, /* optional [M, 512] I32 */
    int32_t*       __restrict__ topk_tokens, /* optional [M, 2048] I32 */
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t g_total, uint32_t score_stride)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t own_grp   = q_pos >> 2u;
    const uint32_t valid_end = min(own_grp, g_total);

    constexpr uint32_t kSmemOrdCap = 8192u; /* 32 KiB -> 1.0x DRAM up to 32K ctx! */
    __shared__ uint32_t s_ord[kSmemOrdCap];
    __shared__ uint32_t s_hist[2048];
    __shared__ int32_t  s_sel[512];
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_eq_limit;
    __shared__ uint32_t s_b_idx;
    __shared__ uint32_t s_rem_k;

    if (valid_end <= kIdxHistTopK) {
        for (uint32_t g = tid; g < kIdxHistTopK; g += 256u) {
            s_sel[g] = (g < valid_end) ? static_cast<int32_t>(g) : -1;
        }
        __syncthreads();
    } else {
        const float* srow   = scores + static_cast<size_t>(m) * score_stride;
        const bool use_smem = (valid_end <= kSmemOrdCap);

        auto find_bucket_desc = [&](uint32_t B, uint32_t target) {
            const uint32_t chunk   = B >> 8u;
            const uint32_t top_idx = (B - 1u) - tid * chunk;
            uint32_t my_sum = 0u;
            for (uint32_t j = 0u; j < chunk; ++j) my_sum += s_hist[top_idx - j];
            uint32_t wp = my_sum;
            #pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const uint32_t u = __shfl_up_sync(0xFFFFFFFFu, wp, off);
                if (lane >= off) wp += u;
            }
            if (lane == 31u) s_warp_cnt[wid] = wp;
            __syncthreads();
            uint32_t w_before = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) w_before += s_warp_cnt[w];
            }
            const uint32_t before = w_before + (wp - my_sum);
            if (before < target && before + my_sum >= target) {
                uint32_t acc = before;
                for (uint32_t j = 0u; j < chunk; ++j) {
                    const uint32_t idx = top_idx - j;
                    const uint32_t c   = s_hist[idx];
                    if (acc + c >= target) {
                        s_b_idx = idx;
                        s_rem_k = target - acc;
                        break;
                    }
                    acc += c;
                }
            }
            __syncthreads();
        };

        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
        __syncthreads();
        for (uint32_t g = tid; g < valid_end; g += 256u) {
            const uint32_t ord = hy41_f2ord(srow[g]);
            if (use_smem) s_ord[g] = ord;
            atomicAdd(&s_hist[ord >> 21u], 1u);
        }
        __syncthreads();
        find_bucket_desc(2048u, kIdxHistTopK);
        const uint32_t b1     = s_b_idx;
        const uint32_t rem_k1 = s_rem_k;

        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
        __syncthreads();
        for (uint32_t g = tid; g < valid_end; g += 256u) {
            const uint32_t ord = use_smem ? s_ord[g] : hy41_f2ord(srow[g]);
            if ((ord >> 21u) == b1) atomicAdd(&s_hist[(ord >> 10u) & 2047u], 1u);
        }
        __syncthreads();
        find_bucket_desc(2048u, rem_k1);
        const uint32_t b2     = s_b_idx;
        const uint32_t rem_k2 = s_rem_k;

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix22 = (b1 << 11u) | b2;
        for (uint32_t g = tid; g < valid_end; g += 256u) {
            const uint32_t ord = use_smem ? s_ord[g] : hy41_f2ord(srow[g]);
            if ((ord >> 10u) == prefix22) atomicAdd(&s_hist[ord & 1023u], 1u);
        }
        __syncthreads();
        find_bucket_desc(1024u, rem_k2);
        if (tid == 0u) {
            s_thresh   = (prefix22 << 10u) | s_b_idx;
            s_eq_limit = s_rem_k;
        }
        __syncthreads();

        const uint32_t tk = s_thresh;
        for (uint32_t i = tid; i < 512u; i += 256u) s_sel[i] = -1;
        __syncthreads();

        auto rank_in_chunk = [&](bool v, uint32_t& total) -> uint32_t {
            const uint32_t b = __ballot_sync(0xFFFFFFFFu, v);
            if (lane == 0u) s_warp_cnt[wid] = static_cast<uint32_t>(__popc(b));
            __syncthreads();
            uint32_t before = static_cast<uint32_t>(__popc(b & ((1u << lane) - 1u)));
            total = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t c = s_warp_cnt[w];
                if (w < wid) before += c;
                total += c;
            }
            __syncthreads();
            return before;
        };

        uint32_t ties_left = s_eq_limit;
        uint32_t base_out  = 0u;
        for (uint32_t base = 0u; base < valid_end; base += 256u) {
            const uint32_t g   = base + tid;
            const uint32_t ord = (g < valid_end) ? (use_smem ? s_ord[g] : hy41_f2ord(srow[g])) : 0u;
            const bool is_eq   = (g < valid_end) && (ord == tk);
            uint32_t n_eq = 0u, n_take = 0u;
            const uint32_t eq_rank = rank_in_chunk(is_eq, n_eq);
            const bool take = ((g < valid_end) && (ord > tk)) || (is_eq && eq_rank < ties_left);
            const uint32_t pos = base_out + rank_in_chunk(take, n_take);
            if (take && pos < kIdxHistTopK) s_sel[pos] = static_cast<int32_t>(g);
            ties_left -= min(ties_left, n_eq);
            base_out  += n_take;
        }
        __syncthreads();
    }

    if (tid == 0u) s_sel[kIdxHistTopK] = static_cast<int32_t>(own_grp);
    __syncthreads();

    if (topk_groups) {
        int32_t* gdst = topk_groups + static_cast<size_t>(m) * kIdxGroupTopK;
        gdst[tid]        = s_sel[tid];
        gdst[tid + 256u] = s_sel[tid + 256u];
    }
    if (topk_tokens) {
        int32_t* tdst = topk_tokens + static_cast<size_t>(m) * kIdxTopK;
        for (uint32_t col = tid; col < kIdxTopK; col += 256u) {
            const uint32_t gi  = col >> 2u;
            const uint32_t r   = col & 3u;
            const int32_t  grp = s_sel[gi];
            int32_t tok = -1;
            if (grp >= 0) {
                const uint32_t cand = static_cast<uint32_t>(grp) * 4u + r;
                if (cand <= q_pos) tok = static_cast<int32_t>(cand);
            }
            tdst[col] = tok;
        }
    }
    BE_PDL_TAIL();
}

/* Standalone expander: `topk_groups [M, 512]` -> `topk_tokens [M, 2048]` (masks `> q_pos` to `-1`) */
__global__ __launch_bounds__(256, 4) void k_hy41_dsa_expand_groups_to_tokens(
    const int32_t* __restrict__ topk_groups, /* [M, 512] */
    int32_t*       __restrict__ topk_tokens, /* [M, 2048] */
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }
    const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const int32_t* gsrc  = topk_groups + static_cast<size_t>(m) * kIdxGroupTopK;
    int32_t*       tdst  = topk_tokens + static_cast<size_t>(m) * kIdxTopK;
    for (uint32_t col = threadIdx.x; col < kIdxTopK; col += 256u) {
        const int32_t grp = gsrc[col >> 2u];
        int32_t tok = -1;
        if (grp >= 0) {
            const uint32_t cand = static_cast<uint32_t>(grp) * 4u + (col & 3u);
            if (cand <= q_pos) tok = static_cast<int32_t>(cand);
        }
        tdst[col] = tok;
    }
    BE_PDL_TAIL();
}

/* -------- LatentMoE Clamped SwiGLU (`limit = 10.0f`) & Top-16 Sigmoid Router -------- */

/* Clamped SwiGLU (`limit > 0` clamps `g <= limit` and `u in [-limit, limit]`, `limit <= 0` unclamped).
 * When `up == nullptr`, reads fused `[M, 2*inter]` from `gate`; else reads separate `gate[M,inter]` & `up[M,inter]`. */
__global__ __launch_bounds__(256, 4) void k_hy41_clamped_swiglu(
    const float* __restrict__ gate,  /* [M, inter] or fused [M, 2*inter] */
    const float* __restrict__ up,    /* [M, inter] or nullptr if fused */
    float*       __restrict__ out,   /* [M, inter] */
    uint32_t M, uint32_t inter, float limit)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= inter) { BE_PDL_TAIL(); return; }
    const float* gp = up ? (gate + static_cast<size_t>(m) * inter) : (gate + static_cast<size_t>(m) * 2u * inter);
    const float* up_p = up ? (up + static_cast<size_t>(m) * inter) : (gp + inter);
    float g = gp[i];
    float u = up_p[i];
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    out[static_cast<size_t>(m) * inter + i] = (g * hy41_sigmoid(g)) * u;
    BE_PDL_TAIL();
}

/* Exact FP32 Sigmoid + Bias Top-16 Router for E=512 with pre-bias L1 renorm * `routed_scale` (`3.998f`) */
__global__ __launch_bounds__(256, 4) void k_hy41_moe_router_topk16(
    const float* __restrict__ logits,     /* [M, 512] F32 */
    const float* __restrict__ bias,       /* [512] F32 (nullable) */
    int32_t*     __restrict__ out_ids,    /* [M, 16] I32 */
    float*       __restrict__ out_w,      /* [M, 16] F32 */
    uint32_t M, float routed_scale)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const float* lr = logits + static_cast<size_t>(m) * kNumExperts;

    const float r0 = hy41_sigmoid(lr[tid]);
    const float r1 = hy41_sigmoid(lr[tid + 256u]);
    float v0 = r0 + (bias ? __ldg(&bias[tid]) : 0.0f);
    float v1 = r1 + (bias ? __ldg(&bias[tid + 256u]) : 0.0f);

    __shared__ float   sg_v[8];
    __shared__ int32_t sg_i[8];
    __shared__ int32_t win_i;
    __shared__ float   picked_r[16];
    __shared__ int32_t picked_i[16];

    for (uint32_t k = 0u; k < 16u; ++k) {
        float bv   = (v0 >= v1) ? v0 : v1;
        int32_t bi = (v0 >= v1) ? static_cast<int32_t>(tid) : static_cast<int32_t>(tid + 256u);
        hy41_warp_argmax(bv, bi);
        if (lane == 0u) { sg_v[warp] = bv; sg_i[warp] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float gv = sg_v[0];
            int32_t gi = sg_i[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (sg_v[w] > gv || (sg_v[w] == gv && sg_i[w] < gi)) { gv = sg_v[w]; gi = sg_i[w]; }
            }
            win_i = gi;
            picked_i[k] = gi;
        }
        __syncthreads();
        const int32_t w = win_i;
        if (static_cast<int32_t>(tid) == w) { picked_r[k] = r0; v0 = -INFINITY; }
        else if (static_cast<int32_t>(tid + 256u) == w) { picked_r[k] = r1; v1 = -INFINITY; }
    }
    __syncthreads();
    if (warp == 0u) {
        const float r     = (lane < 16u) ? picked_r[lane] : 0.0f;
        const float denom = hy41_warp_sum(r) + 1e-20f;
        if (lane < 16u) {
            out_ids[static_cast<size_t>(m) * 16u + lane] = picked_i[lane];
            out_w[static_cast<size_t>(m) * 16u + lane]   = (r / denom) * routed_scale;
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 3. Hy4.1 Engram (`L = 1, 11, 21, 31`) — 119 GiB NVMe O_DIRECT / VRAM Engine
 * ============================================================================ */

/* Exact Barrett/Lemire Euclidean remainder mod odd prime p < 2^31 */
struct Hy41FastModPrime {
    uint64_t p   = 1ULL;
    uint64_t inv = 0ULL;

    void init(int64_t prime) noexcept {
        p = (prime > 0) ? static_cast<uint64_t>(prime) : 1ULL;
        inv = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) / p) + 1ULL;
    }

    inline uint32_t rem_euclid(int64_t z) const noexcept {
        const bool neg = (z < 0);
        const uint64_t az = neg ? (static_cast<uint64_t>(-(z + 1)) + 1ULL) : static_cast<uint64_t>(z);
        uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(az) * inv) >> 64);
        uint64_t r;
        if (q * p > az) {
            --q;
            r = az - q * p;
        } else {
            r = az - q * p;
            if (r >= p) r -= p;
        }
        if (neg && r != 0ULL) r = p - r;
        return static_cast<uint32_t>(r);
    }
};

struct Hy41EngramTail {
    int64_t prev[2] = {0, 0}; /* [t-2, t-1] compressed vocab IDs */
    bool operator==(const Hy41EngramTail& o) const noexcept {
        return prev[0] == o.prev[0] && prev[1] == o.prev[1];
    }
};

inline Hy41EngramTail hy41_engram_initial_tail(
    const int32_t* lookup_table, uint32_t lookup_len) noexcept
{
    const int64_t pad_c = (lookup_table && static_cast<uint32_t>(kEngramPadId) < lookup_len)
                              ? static_cast<int64_t>(lookup_table[kEngramPadId])
                              : 0LL;
    return Hy41EngramTail{{pad_c, pad_c}};
}

/* Host helper: compute exact [M * 16] Engram row indices for one Engram slot (0..3 -> L1, L11, L21, L31).
 * Uses `lookup_table [120832]`, `pad = 120002`, `rem_euclid(z2, prime[h]) + off[h]` (heads 0..7)
 * and `rem_euclid(z3, prime[h]) + off[h]` (heads 8..15), plus valid mask (`!= pad, img, vid`). */
inline void hy41_engram_compute_rows(
    int engram_slot,                /* 0..3 (or layer id 1, 11, 21, 31) */
    const int32_t* tok_ids,         /* [M] */
    uint32_t M,
    const int32_t* lookup_table,    /* [lookup_len] (120832) */
    uint32_t lookup_len,
    const int64_t head_primes[16],  /* 16 head primes for this layer */
    Hy41EngramTail prev_tail,
    uint32_t* out_rows,             /* [M * 16] output row indices */
    uint8_t*  out_mask = nullptr,   /* optional [M] valid mask (1=active, 0=pad/img/vid) */
    Hy41EngramTail* out_new_tail = nullptr,
    Hy41EngramTail* out_tails_per_step = nullptr) noexcept /* optional [M+1] for DFly2.1 rollback */
{
    int slot = engram_slot;
    if (slot == 11) slot = 1;
    else if (slot == 21) slot = 2;
    else if (slot == 31) slot = 3;
    else if (slot < 0 || slot >= static_cast<int>(kNumEngramLayers)) slot = 0;

    const int64_t pad_c = (lookup_table && static_cast<uint32_t>(kEngramPadId) < lookup_len)
                              ? static_cast<int64_t>(lookup_table[kEngramPadId])
                              : 0LL;

    Hy41FastModPrime fp[kEngramHeads];
    uint32_t off[kEngramHeads];
    uint32_t running = 0u;
    for (uint32_t h = 0u; h < kEngramHeads; ++h) {
        fp[h].init(head_primes[h]);
        off[h] = running;
        running += static_cast<uint32_t>(head_primes[h]);
    }

    const int64_t m0 = kEngramMultipliers[slot][0];
    const int64_t m1 = kEngramMultipliers[slot][1];
    const int64_t m2 = kEngramMultipliers[slot][2];

    Hy41EngramTail tail = prev_tail;
    if (out_tails_per_step) out_tails_per_step[0] = tail;

    for (uint32_t t = 0u; t < M; ++t) {
        const int32_t tok = tok_ids[t];
        const int64_t c = (lookup_table && tok >= 0 && static_cast<uint32_t>(tok) < lookup_len)
                              ? static_cast<int64_t>(lookup_table[tok])
                              : pad_c;
        if (out_mask) {
            out_mask[t] = (tok != kEngramPadId && tok != kImageTokId && tok != kVideoTokId) ? 1u : 0u;
        }
        const int64_t z2 = static_cast<int64_t>(
            (static_cast<uint64_t>(c) * static_cast<uint64_t>(m0)) ^
            (static_cast<uint64_t>(tail.prev[1]) * static_cast<uint64_t>(m1)));
        const int64_t z3 = static_cast<int64_t>(
            static_cast<uint64_t>(z2) ^
            (static_cast<uint64_t>(tail.prev[0]) * static_cast<uint64_t>(m2)));

        uint32_t* dst = out_rows + static_cast<size_t>(t) * kEngramHeads;
        for (uint32_t h = 0u; h < 8u; ++h)  dst[h] = fp[h].rem_euclid(z2) + off[h];
        for (uint32_t h = 8u; h < 16u; ++h) dst[h] = fp[h].rem_euclid(z3) + off[h];

        tail = Hy41EngramTail{{tail.prev[1], c}};
        if (out_tails_per_step) out_tails_per_step[t + 1u] = tail;
    }
    if (out_new_tail) *out_new_tail = tail;
}

/* Minimal safetensors header locator for Engram embedding weights (zero external JSON deps) */
inline bool hy41_find_safetensors_tensor_span(
    int fd, const char* target_substr, uint64_t& out_data_off, uint64_t& out_nbytes) noexcept
{
    uint64_t hdr_len = 0ULL;
    if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0ULL || hdr_len > (64ULL << 20)) return false;
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    size_t got = 0;
    while (got < hdr.size()) {
        const ssize_t r = ::pread(fd, &hdr[got], hdr.size() - got, static_cast<off_t>(8ULL + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }

    const std::string needle = (target_substr && target_substr[0])
                                   ? std::string(target_substr)
                                   : std::string(".engram_layer.multi_head_embedding.embedding.weight");
    const size_t pos = hdr.find(needle);
    if (pos == std::string::npos) return false;
    const size_t off_key = hdr.find("\"data_offsets\"", pos);
    if (off_key == std::string::npos) return false;
    const size_t lb = hdr.find('[', off_key);
    if (lb == std::string::npos) return false;
    char* p1 = nullptr;
    const unsigned long long b0 = std::strtoull(hdr.c_str() + lb + 1, &p1, 10);
    if (!p1) return false;
    while (*p1 == ' ' || *p1 == '\t' || *p1 == ',') ++p1;
    char* p2 = nullptr;
    const unsigned long long b1 = std::strtoull(p1, &p2, 10);
    if (!p2 || b1 <= b0) return false;
    out_data_off = 8ULL + hdr_len + static_cast<uint64_t>(b0);
    out_nbytes   = static_cast<uint64_t>(b1 - b0);
    return true;
}

/* 64-Way Sharded Chunked LRU Hot-Row Cache for Hy4.1 Engram (0-ULP bit-exact, lazy slab alloc!) */
struct Hy41EngramLruShard {
    static constexpr uint32_t kNil        = 0xFFFFFFFFu;
    static constexpr uint32_t kChunkShift = 12u;
    static constexpr uint32_t kChunkRows  = 1u << kChunkShift; /* 4096 rows = 768 KiB/chunk */
    static constexpr uint32_t kChunkMask  = kChunkRows - 1u;

    struct Node {
        uint32_t key  = 0u;
        uint32_t prev = kNil;
        uint32_t next = kNil;
    };

    std::mutex mu;
    size_t   cap_rows = 0;
    uint32_t used     = 0u;
    uint32_t head     = kNil;
    uint32_t tail     = kNil;
    uint32_t ht_mask  = 0u;
    std::vector<Node>                        nodes;
    std::vector<std::unique_ptr<uint16_t[]>> chunks;
    std::vector<uint32_t>                    ht;

    void configure(size_t cap) {
        std::lock_guard<std::mutex> lk(mu);
        cap_rows = cap;
        used     = 0u;
        head     = tail = kNil;
        nodes.clear();
        chunks.clear();
        ht.clear();
        ht_mask  = 0u;
    }

    inline uint16_t* row_ptr(uint32_t idx) const noexcept {
        return chunks[idx >> kChunkShift].get() + static_cast<size_t>(idx & kChunkMask) * kEngramHeadDim;
    }

    static inline uint32_t hash_key(uint32_t k) noexcept {
        uint32_t x = k;
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        x *= 0x846ca68bu;
        x ^= x >> 16u;
        return x;
    }

    void rehash(size_t new_sz) {
        std::vector<uint32_t> nht(new_sz, kNil);
        const uint32_t mask = static_cast<uint32_t>(new_sz - 1u);
        for (uint32_t i = 0u; i < used; ++i) {
            uint32_t s = hash_key(nodes[i].key) & mask;
            while (nht[s] != kNil) s = (s + 1u) & mask;
            nht[s] = i;
        }
        ht.swap(nht);
        ht_mask = mask;
    }

    void ensure_room(uint32_t need) {
        if (ht.empty()) {
            rehash(2048);
        } else if (static_cast<size_t>(need) * 2ULL > ht.size()) {
            rehash(ht.size() * 2ULL);
        }
        if (need > nodes.size()) {
            size_t ncap = std::min(cap_rows, std::max<size_t>(1024ULL, nodes.size() * 2ULL));
            if (ncap < need) ncap = need;
            nodes.resize(ncap);
        }
        const size_t need_chunks = (static_cast<size_t>(need) + kChunkRows - 1ULL) >> kChunkShift;
        while (chunks.size() < need_chunks) {
            chunks.emplace_back(new uint16_t[static_cast<size_t>(kChunkRows) * kEngramHeadDim]);
        }
    }

    uint32_t ht_find(uint32_t key) const noexcept {
        if (ht.empty()) return kNil;
        uint32_t s = hash_key(key) & ht_mask;
        for (;;) {
            const uint32_t idx = ht[s];
            if (idx == kNil) return kNil;
            if (nodes[idx].key == key) return idx;
            s = (s + 1u) & ht_mask;
        }
    }

    void ht_insert(uint32_t key, uint32_t idx) noexcept {
        uint32_t s = hash_key(key) & ht_mask;
        while (ht[s] != kNil) s = (s + 1u) & ht_mask;
        ht[s] = idx;
    }

    void ht_erase(uint32_t key) noexcept {
        uint32_t s = hash_key(key) & ht_mask;
        while (ht[s] != kNil && nodes[ht[s]].key != key) s = (s + 1u) & ht_mask;
        if (ht[s] == kNil) return;
        uint32_t hole = s;
        for (;;) {
            s = (s + 1u) & ht_mask;
            const uint32_t idx = ht[s];
            if (idx == kNil) { ht[hole] = kNil; return; }
            const uint32_t ideal = hash_key(nodes[idx].key) & ht_mask;
            if (((s - ideal) & ht_mask) >= ((s - hole) & ht_mask)) {
                ht[hole] = idx;
                hole = s;
            }
        }
    }

    void move_to_front(uint32_t idx) noexcept {
        if (head == idx) return;
        Node& nd = nodes[idx];
        if (nd.prev != kNil) nodes[nd.prev].next = nd.next;
        if (nd.next != kNil) nodes[nd.next].prev = nd.prev;
        if (tail == idx) tail = nd.prev;
        nd.prev = kNil;
        nd.next = head;
        if (head != kNil) nodes[head].prev = idx;
        head = idx;
        if (tail == kNil) tail = idx;
    }

    bool get(uint32_t key, uint16_t* dst) {
        if (cap_rows == 0) return false;
        std::lock_guard<std::mutex> lk(mu);
        if (used == 0u) return false;
        const uint32_t idx = ht_find(key);
        if (idx == kNil) return false;
        move_to_front(idx);
        std::memcpy(dst, row_ptr(idx), kEngramRowBytes);
        return true;
    }

    void put(uint32_t key, const uint16_t* src) {
        if (cap_rows == 0) return;
        std::lock_guard<std::mutex> lk(mu);
        uint32_t idx = ht_find(key);
        if (idx != kNil) { move_to_front(idx); return; }
        if (used < static_cast<uint32_t>(cap_rows)) {
            ensure_room(used + 1u);
            idx = used++;
            nodes[idx].key  = key;
            nodes[idx].prev = kNil;
            nodes[idx].next = head;
            if (head != kNil) nodes[head].prev = idx;
            head = idx;
            if (tail == kNil) tail = idx;
        } else {
            idx = tail;
            ht_erase(nodes[idx].key);
            nodes[idx].key = key;
            move_to_front(idx);
        }
        std::memcpy(row_ptr(idx), src, kEngramRowBytes);
        ht_insert(key, idx);
    }
};

struct Hy41EngramLruCache {
    static constexpr uint32_t kNumShards = 64u;
    std::array<Hy41EngramLruShard, kNumShards> shards;
    bool enabled = false;

    void configure_bytes(size_t total_bytes) {
        const size_t total_rows = total_bytes / kEngramRowBytes;
        const size_t per_shard  = total_rows / kNumShards;
        enabled = (per_shard > 0);
        for (auto& s : shards) s.configure(per_shard);
    }

    bool get(uint32_t key, uint16_t* dst) {
        if (!enabled) return false;
        return shards[Hy41EngramLruShard::hash_key(key) & (kNumShards - 1u)].get(key, dst);
    }

    void put(uint32_t key, const uint16_t* src) {
        if (!enabled) return;
        shards[Hy41EngramLruShard::hash_key(key) & (kNumShards - 1u)].put(key, src);
    }
};

#ifdef BE_HY41_HAS_RAW_URING
/* Zero-Dependency Raw Linux `io_uring` Context (`IORING_OP_READ_FIXED`, QD up to 256,
 * 8 KiB coalesced page slots, safe `poll` timeout + `IORING_OP_ASYNC_CANCEL` + ring retirement). */
struct Hy41EngramUringCtx {
    int                   fd           = -1;
    uint32_t              sq_entries   = 0u;
    uint32_t              cq_entries   = 0u;
    void*                 sq_ptr       = nullptr;
    size_t                sq_map_sz    = 0;
    void*                 cq_ptr       = nullptr;
    size_t                cq_map_sz    = 0;
    struct io_uring_sqe*  sqes         = nullptr;
    size_t                sqes_sz      = 0;
    uint32_t*             sq_head      = nullptr;
    uint32_t*             sq_tail      = nullptr;
    uint32_t*             sq_mask      = nullptr;
    uint32_t*             sq_array     = nullptr;
    uint32_t*             cq_head      = nullptr;
    uint32_t*             cq_tail      = nullptr;
    uint32_t*             cq_mask      = nullptr;
    struct io_uring_cqe*  cqes         = nullptr;
    void*                 reg_buf      = nullptr;
    size_t                reg_buf_sz   = 0;
    uint32_t              slot_stride  = 8192u;
    uint32_t              max_inflight = 128u;
    bool                  fixed_bufs   = false;
    bool                  retired      = false;
    int                   timeout_ms   = 15000;

    bool init(uint32_t qdepth, uint32_t dio_align) {
        destroy();
        retired    = false;
        fixed_bufs = false;
        timeout_ms = 15000;
        if (const char* env = std::getenv("BE_ENGRAM_TIMEOUT_MS")) {
            const int v = std::atoi(env);
            if (v > 0) timeout_ms = v;
        }
        struct io_uring_params p{};
        fd = static_cast<int>(::syscall(__NR_io_uring_setup, qdepth, &p));
        if (fd < 0) return false;
        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;

        sq_map_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_map_sz = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            const size_t mx = std::max(sq_map_sz, cq_map_sz);
            sq_map_sz = cq_map_sz = mx;
        }
        sq_ptr = ::mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; destroy(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; destroy(); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { sqes = nullptr; destroy(); return false; }

        auto* sb = static_cast<uint8_t*>(sq_ptr);
        auto* cb = static_cast<uint8_t*>(cq_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        slot_stride  = std::max<uint32_t>(8192u, 2u * dio_align);
        max_inflight = std::min<uint32_t>(qdepth, 256u);
        reg_buf_sz   = static_cast<size_t>(max_inflight) * slot_stride;
        if (::posix_memalign(&reg_buf, 4096, reg_buf_sz) != 0 || !reg_buf) {
            reg_buf = nullptr; destroy(); return false;
        }
        struct iovec iov{reg_buf, reg_buf_sz};
        fixed_bufs = (::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0);
        return true;
    }

    void destroy() {
        if (retired) {
            /* Preserve reg_buf so any uncancelled DMA never lands on recycled heap memory. */
            reg_buf = nullptr;
            reg_buf_sz = 0;
        } else if (reg_buf) {
            std::free(reg_buf);
            reg_buf = nullptr;
            reg_buf_sz = 0;
        }
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { ::munmap(cq_ptr, cq_map_sz); }
        if (sq_ptr) { ::munmap(sq_ptr, sq_map_sz); }
        sq_ptr = cq_ptr = nullptr;
        if (fd >= 0) { ::close(fd); fd = -1; }
    }

    void cancel_and_retire(uint32_t pending_ops) {
        retired = true;
        bool submitted_cancel = false;
        const uint32_t head = *sq_head;
        const uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (tail - head < sq_entries) {
            const uint32_t mask = *sq_mask;
            const uint32_t idx  = tail & mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode       = IORING_OP_ASYNC_CANCEL;
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL;
            sqe.user_data    = UINT64_MAX;
            sq_array[idx]    = idx;
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail + 1u;
            submitted_cancel = (::syscall(__NR_io_uring_enter, fd, 1u, 0u, 0u, nullptr, 0) >= 1);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        uint32_t drained = 0u;
        bool saw_cancel = !submitted_cancel;
        while (drained < pending_ops || !saw_cancel) {
            uint32_t chead = *cq_head;
            const uint32_t ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t cmask = *cq_mask;
            if (chead != ctail) {
                while (chead != ctail) {
                    const struct io_uring_cqe& cqe = cqes[chead & cmask];
                    if (cqe.user_data == UINT64_MAX) saw_cancel = true;
                    else ++drained;
                    ++chead;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            const int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            if (rem_ms <= 0) break;
            struct pollfd pfd{};
            pfd.fd     = fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, rem_ms);
            if (pr < 0 && errno == EINTR) continue;
            if (pr <= 0) break;
        }
    }

    struct PageSpan {
        uint64_t off;
        uint32_t len;
        uint32_t req_begin;
        uint32_t req_end;
    };

    /* Submit coalesced aligned page spans via pipelined io_uring (QD up to 256) and scatter rows! */
    template <typename ScatterFn>
    bool read_spans(int file_fd, const PageSpan* spans, size_t n_spans, ScatterFn&& on_span_done) {
        if (retired || fd < 0) return false;
        size_t pos = 0;
        while (pos < n_spans) {
            const uint32_t batch = static_cast<uint32_t>(std::min<size_t>(max_inflight, n_spans - pos));
            uint32_t tail = *sq_tail;
            const uint32_t mask = *sq_mask;
            for (uint32_t i = 0u; i < batch; ++i) {
                const PageSpan& sp = spans[pos + i];
                const uint32_t idx = tail & mask;
                struct io_uring_sqe& sqe = sqes[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = fixed_bufs ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe.fd        = file_fd;
                sqe.off       = sp.off;
                sqe.addr      = reinterpret_cast<uint64_t>(
                    static_cast<uint8_t*>(reg_buf) + static_cast<size_t>(i) * slot_stride);
                sqe.len       = sp.len;
                sqe.buf_index = 0u;
                sqe.user_data = static_cast<uint64_t>(i);
                sq_array[idx] = idx;
                ++tail;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail;

            uint32_t to_submit = batch;
            while (to_submit > 0u) {
                const long sr = ::syscall(__NR_io_uring_enter, fd, to_submit, 0u, 0u, nullptr, 0);
                if (sr < 0 && errno == EINTR) continue;
                if (sr < 0) { cancel_and_retire(batch); return false; }
                if (sr == 0) break;
                to_submit -= static_cast<uint32_t>(sr);
            }

            uint32_t completed = 0u;
            while (completed < batch) {
                uint32_t chead = *cq_head;
                const uint32_t ctail = *cq_tail;
                std::atomic_thread_fence(std::memory_order_acquire);
                if (chead == ctail) {
                    struct pollfd pfd{};
                    pfd.fd     = fd;
                    pfd.events = POLLIN;
                    int pr = 0;
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
                    while (true) {
                        const auto now = std::chrono::steady_clock::now();
                        const int rem = static_cast<int>(
                            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                        if (rem <= 0) { pr = 0; break; }
                        pr = ::poll(&pfd, 1, rem);
                        if (pr < 0 && errno == EINTR) continue;
                        break;
                    }
                    if (pr <= 0) {
                        cancel_and_retire(batch - completed);
                        return false;
                    }
                    continue;
                }
                const uint32_t cmask = *cq_mask;
                while (chead != ctail && completed < batch) {
                    const struct io_uring_cqe& cqe = cqes[chead & cmask];
                    const uint32_t slot = static_cast<uint32_t>(cqe.user_data);
                    const uint8_t* sbuf = static_cast<const uint8_t*>(reg_buf) + static_cast<size_t>(slot) * slot_stride;
                    on_span_done(spans[pos + slot], sbuf, cqe.res);
                    ++chead;
                    ++completed;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
            }
            pos += batch;
        }
        return true;
    }
};
#endif

/* O_DIRECT Shard Reader for Hy4.1 Engram (`engram_L{1,11,21,31}.bin` OR `.safetensors`)
 * with pipelined raw Linux `io_uring` (`QD=256`, `IORING_OP_READ_FIXED`), exact row dedup +
 * 4K page-span coalescing, 64-way sharded chunked LRU cache (`BE_ENGRAM_LRU_MB`), AND
 * optional `--engram-vram` resident GPU preload! */
struct Hy41EngramShardReader {
    int       dio_fd        = -1;
    int       buf_fd        = -1;
    uint32_t  dio_align     = 4096u;
    uint64_t  data_offset   = 0ULL;
    uint64_t  data_bytes    = 0ULL;
    uint64_t  total_rows    = 0ULL;
    uint8_t*  bounce_buf    = nullptr;
    size_t    bounce_bytes  = 0;
    __nv_bfloat16* d_vram   = nullptr; /* non-null if loaded via load_to_vram() */
    uint64_t  ssd_reads     = 0ULL;
    uint64_t  dedup_hits    = 0ULL;
    uint64_t  lru_hits      = 0ULL;
    Hy41EngramLruCache lru;
#ifdef BE_HY41_HAS_RAW_URING
    Hy41EngramUringCtx uring;
#endif

    Hy41EngramShardReader() = default;
    ~Hy41EngramShardReader() { close(); }
    Hy41EngramShardReader(const Hy41EngramShardReader&) = delete;
    Hy41EngramShardReader& operator=(const Hy41EngramShardReader&) = delete;

    static inline uint32_t probe_align(int fd) noexcept {
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(__NR_statx)
        struct statx stx{};
        if (::syscall(__NR_statx, fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0) {
            if ((stx.stx_mask & STATX_DIOALIGN) && stx.stx_dio_offset_align >= 512u) {
                return stx.stx_dio_offset_align;
            }
        }
#else
        (void)fd;
#endif
        return 4096u;
    }

    void close() {
#ifdef BE_HY41_HAS_RAW_URING
        uring.destroy();
#endif
        lru.configure_bytes(0);
        if (d_vram) { cudaFree(d_vram); d_vram = nullptr; }
        if (bounce_buf) { std::free(bounce_buf); bounce_buf = nullptr; bounce_bytes = 0; }
        if (dio_fd >= 0) { ::close(dio_fd); dio_fd = -1; }
        if (buf_fd >= 0) { ::close(buf_fd); buf_fd = -1; }
        data_offset = data_bytes = total_rows = 0ULL;
    }

    /* Open either flat `engram_L*.bin` or a `.safetensors` shard directly. */
    bool open(const std::string& path, const char* safetensors_tensor_substr = nullptr) {
        close();
        buf_fd = ::open(path.c_str(), O_RDONLY);
        if (buf_fd < 0) return false;

        struct stat st{};
        if (::fstat(buf_fd, &st) != 0 || st.st_size < static_cast<off_t>(kEngramRowBytes)) {
            close();
            return false;
        }
        const uint64_t fsz = static_cast<uint64_t>(st.st_size);
        const bool is_st = (path.size() >= 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0);
        if (is_st) {
            if (!hy41_find_safetensors_tensor_span(buf_fd, safetensors_tensor_substr, data_offset, data_bytes)) {
                close();
                return false;
            }
            if (data_offset + data_bytes > fsz) { close(); return false; }
        } else {
            data_offset = 0ULL;
            data_bytes  = fsz;
        }
        total_rows = data_bytes / kEngramRowBytes;

#if defined(__linux__) && defined(O_DIRECT)
        dio_fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (dio_fd >= 0) {
            dio_align = probe_align(dio_fd);
            /* Verify O_DIRECT actually succeeds on this filesystem (tmpfs/overlayfs reject reads!) */
            void* probe = nullptr;
            if (::posix_memalign(&probe, 4096, dio_align) == 0 && probe) {
                const ssize_t pr = ::pread(dio_fd, probe, dio_align, 0);
                std::free(probe);
                if (pr < 0) { ::close(dio_fd); dio_fd = -1; dio_align = 4096u; }
            }
        }
#ifdef BE_HY41_HAS_RAW_URING
        if (dio_fd >= 0) {
            const char* no_ur = std::getenv("BE_ENGRAM_NO_URING");
            if (!(no_ur && no_ur[0] == '1')) {
                if (!uring.init(256u, dio_align)) {
                    (void)uring.init(128u, dio_align);
                }
            }
        }
#endif
#else
#ifdef F_NOCACHE
        (void)::fcntl(buf_fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        (void)::fcntl(buf_fd, F_RDAHEAD, 0);
#endif
#endif

        /* Configure per-shard chunked LRU cache (default 128 MiB/shard = 512 MiB total; BE_ENGRAM_LRU_MB=0 disables) */
        size_t lru_mb_total = 512ULL;
        if (const char* env_lru = std::getenv("BE_ENGRAM_LRU_MB")) {
            const long v = std::strtol(env_lru, nullptr, 10);
            lru_mb_total = (v > 0) ? static_cast<size_t>(v) : 0ULL;
        }
        lru.configure_bytes((lru_mb_total / 4ULL) << 20);

        bounce_bytes = std::max<size_t>(65536u, static_cast<size_t>(dio_align) * 4u);
        void* raw = nullptr;
        if (::posix_memalign(&raw, 4096, bounce_bytes) != 0 || !raw) {
            close();
            return false;
        }
        bounce_buf = static_cast<uint8_t*>(raw);
        return true;
    }

    /* Stream entire shard into GPU VRAM / UMA via O_DIRECT (for `--engram-vram` mode). */
    bool load_to_vram(cudaStream_t stream = nullptr) {
        if (buf_fd < 0 || data_bytes == 0ULL) return false;
        if (d_vram) return true;

        if (cudaMalloc(&d_vram, static_cast<size_t>(data_bytes)) != cudaSuccess) {
            d_vram = nullptr;
            return false;
        }
        const size_t kChunk = 16ULL << 20;
        void* host_buf = nullptr;
        if (::posix_memalign(&host_buf, 4096, kChunk + 4096u) != 0 || !host_buf) {
            cudaFree(d_vram); d_vram = nullptr;
            return false;
        }

        const uint64_t amask = static_cast<uint64_t>(dio_align) - 1ULL;
        uint64_t done = 0ULL;
        bool ok = true;
        while (done < data_bytes) {
            const uint64_t foff  = data_offset + done;
            const size_t   want  = static_cast<size_t>(std::min<uint64_t>(kChunk, data_bytes - done));
            const uint64_t aoff  = foff & ~amask;
            const uint32_t delta = static_cast<uint32_t>(foff - aoff);
            const size_t   alen  = static_cast<size_t>((delta + want + amask) & ~amask);

            bool used_dio = false;
            if (dio_fd >= 0 && alen <= kChunk + 4096u) {
                const ssize_t got = ::pread(dio_fd, host_buf, alen, static_cast<off_t>(aoff));
                if (got >= static_cast<ssize_t>(delta + want)) {
                    used_dio = true;
                }
            }
            if (!used_dio) {
                size_t got_tot = 0;
                while (got_tot < want) {
                    const ssize_t r = ::pread(buf_fd, static_cast<uint8_t*>(host_buf) + delta + got_tot,
                                              want - got_tot, static_cast<off_t>(foff + got_tot));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) { ok = false; break; }
                    got_tot += static_cast<size_t>(r);
                }
                if (!ok) break;
            }
            const cudaError_t ce = stream
                ? cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_vram) + done,
                                  static_cast<uint8_t*>(host_buf) + delta, want, cudaMemcpyHostToDevice, stream)
                : cudaMemcpy(reinterpret_cast<uint8_t*>(d_vram) + done,
                             static_cast<uint8_t*>(host_buf) + delta, want, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) { ok = false; break; }
            if (stream) cudaStreamSynchronize(stream);
            done += want;
        }
        std::free(host_buf);
        if (!ok) { cudaFree(d_vram); d_vram = nullptr; return false; }
        return true;
    }

    /* Pipelined `io_uring` O_DIRECT + Exact Row Dedup + 4K Page Coalescing + 64-Way LRU Read
     * of `num_rows` (`M * 16`) 192B BF16 rows (0-ULP bit-identical to serial pread!). */
    bool read_rows_bf16(const uint32_t* row_ids, size_t num_rows, uint16_t* dst_bf16) {
        if (buf_fd < 0 || !dst_bf16) return false;
        if (num_rows == 0) return true;

        struct MissReq {
            uint64_t byte_off;
            uint32_t rid;
            uint32_t dst_slot;
        };
        std::vector<MissReq> misses;
        misses.reserve(num_rows);

        for (size_t i = 0; i < num_rows; ++i) {
            const uint32_t rid = row_ids[i];
            uint16_t* dst = dst_bf16 + i * kEngramHeadDim;
            if (static_cast<uint64_t>(rid) >= total_rows) {
                std::memset(dst, 0, kEngramRowBytes);
                continue;
            }
            if (lru.enabled && lru.get(rid, dst)) {
                ++lru_hits;
                continue;
            }
            misses.push_back(MissReq{data_offset + static_cast<uint64_t>(rid) * kEngramRowBytes,
                                     rid, static_cast<uint32_t>(i)});
        }
        if (misses.empty()) return true;

        std::sort(misses.begin(), misses.end(), [](const MissReq& a, const MissReq& b) {
            return a.byte_off < b.byte_off;
        });

        /* Build coalesced aligned page spans:
         *  - Decode (`misses < 128`): align to `dio_align` (512B on GB10 NVMe -> minimal read amp!)
         *  - Prefill (`misses >= 128`): coalesce up to 4096B windows (max 8192B if row straddles) */
        const uint64_t amask = static_cast<uint64_t>(dio_align) - 1ULL;
        const uint32_t coal_win = (misses.size() >= 128u) ? std::max<uint32_t>(4096u, dio_align) : dio_align;
#ifdef BE_HY41_HAS_RAW_URING
        const uint32_t max_span = (dio_fd >= 0 && uring.fd >= 0 && !uring.retired)
            ? uring.slot_stride
            : static_cast<uint32_t>(bounce_bytes);
        using SpanT = Hy41EngramUringCtx::PageSpan;
#else
        const uint32_t max_span = static_cast<uint32_t>(bounce_bytes);
        struct SpanT { uint64_t off; uint32_t len; uint32_t req_begin; uint32_t req_end; };
#endif
        std::vector<SpanT> spans;
        spans.reserve(misses.size());
        size_t i = 0;
        while (i < misses.size()) {
            const uint64_t b0   = misses[i].byte_off;
            const uint64_t aoff = b0 & ~amask;
            uint64_t aend       = (b0 + kEngramRowBytes + amask) & ~amask;
            const uint32_t rb   = static_cast<uint32_t>(i);
            ++i;
            while (i < misses.size()) {
                const uint64_t bn   = misses[i].byte_off;
                const uint64_t nend = (bn + kEngramRowBytes + amask) & ~amask;
                const uint64_t cand_len = nend - aoff;
                if (cand_len <= coal_win && cand_len <= max_span) {
                    if (nend > aend) aend = nend;
                    ++i;
                } else if (bn == misses[i - 1].byte_off) {
                    /* Exact duplicate row always shares the same read! */
                    ++i;
                } else {
                    break;
                }
            }
            spans.push_back(SpanT{aoff, static_cast<uint32_t>(aend - aoff), rb, static_cast<uint32_t>(i)});
        }
        dedup_hits += (misses.size() - spans.size());

        auto scatter_span = [&](const SpanT& sp, const uint8_t* sbuf, int32_t res_bytes) {
            uint32_t last_rid = UINT32_MAX;
            for (uint32_t r = sp.req_begin; r < sp.req_end; ++r) {
                const MissReq& mr = misses[r];
                uint16_t* dst = dst_bf16 + static_cast<size_t>(mr.dst_slot) * kEngramHeadDim;
                const size_t delta = static_cast<size_t>(mr.byte_off - sp.off);
                if (res_bytes >= static_cast<int32_t>(delta + kEngramRowBytes)) {
                    std::memcpy(dst, sbuf + delta, kEngramRowBytes);
                } else {
                    const ssize_t got = ::pread(buf_fd, dst, kEngramRowBytes, static_cast<off_t>(mr.byte_off));
                    if (got != static_cast<ssize_t>(kEngramRowBytes)) {
                        std::memset(dst, 0, kEngramRowBytes);
                    }
                }
                if (lru.enabled && mr.rid != last_rid) {
                    lru.put(mr.rid, dst);
                    last_rid = mr.rid;
                }
            }
        };

#ifdef BE_HY41_HAS_RAW_URING
        if (dio_fd >= 0 && uring.fd >= 0 && !uring.retired) {
            if (uring.read_spans(dio_fd, spans.data(), spans.size(), scatter_span)) {
                ssd_reads += spans.size();
                return true;
            }
        }
#endif
        /* Fallback: sorted coalesced O_DIRECT / buffered pread */
        for (const auto& sp : spans) {
            int32_t got = -1;
            if (dio_fd >= 0 && sp.len <= bounce_bytes) {
                got = static_cast<int32_t>(::pread(dio_fd, bounce_buf, sp.len, static_cast<off_t>(sp.off)));
            }
            scatter_span(sp, bounce_buf, got);
            ++ssd_reads;
        }
        return true;
    }
};

/* 4-Thread Persistent Cross-Layer Async Engram Prefetch Pool (1 worker per slot {L1,L11,L21,L31}):
 * Allows all 4 SSD shards to execute pipelined io_uring reads CONCURRENTLY with GPU layers! */
struct Hy41EngramAsyncPool {
    struct Worker {
        std::thread             th;
        std::mutex              mu;
        std::condition_variable cv_req;
        std::condition_variable cv_done;
        bool                    started = false;
        bool                    stop    = false;
        bool                    busy    = false;
        bool                    ok      = true;
        Hy41EngramShardReader*  reader  = nullptr;
        const uint32_t*         rows    = nullptr;
        size_t                  n_rows  = 0;
        uint16_t*               dst     = nullptr;

        void ensure_started() {
            if (started) return;
            started = true;
            th = std::thread([this]() {
                for (;;) {
                    Hy41EngramShardReader* rdr = nullptr;
                    const uint32_t*        rr  = nullptr;
                    size_t                 nr  = 0;
                    uint16_t*              out = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_req.wait(lk, [this]() { return stop || busy; });
                        if (stop) break;
                        rdr = reader; rr = rows; nr = n_rows; out = dst;
                    }
                    const bool res = (rdr != nullptr) ? rdr->read_rows_bf16(rr, nr, out) : true;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        ok   = res;
                        busy = false;
                    }
                    cv_done.notify_one();
                }
            });
        }

        void submit(Hy41EngramShardReader* rdr, const uint32_t* rr, size_t nr, uint16_t* out) {
            ensure_started();
            {
                std::lock_guard<std::mutex> lk(mu);
                reader = rdr; rows = rr; n_rows = nr; dst = out;
                ok     = true;
                busy   = true;
            }
            cv_req.notify_one();
        }

        bool wait() {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [this]() { return !busy; });
            return ok;
        }

        void shutdown() {
            if (!started) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_req.notify_one();
            if (th.joinable()) th.join();
            started = false;
            stop    = false;
            busy    = false;
        }

        ~Worker() { shutdown(); }
    };

    Worker workers[kNumEngramLayers];

    void submit(uint32_t slot, Hy41EngramShardReader* rdr, const uint32_t* rows, size_t n_rows, uint16_t* dst) {
        if (slot < kNumEngramLayers) workers[slot].submit(rdr, rows, n_rows, dst);
    }

    bool wait(uint32_t slot) {
        return (slot < kNumEngramLayers) ? workers[slot].wait() : true;
    }

    void shutdown() {
        for (uint32_t s = 0u; s < kNumEngramLayers; ++s) workers[s].shutdown();
    }
};

/* `--engram-vram` GPU Gather Kernel:
 * Gathers `d_table [total_rows, 96]` BF16 at `d_rows [M, 16]` -> `d_out_bf16 [M, 16, 96]` BF16.
 * Grid: `dim3(16, M)`, Block: `32` (1 warp per head; 12 uint4 loads = 96 BF16 = 192B exact!). */
__global__ __launch_bounds__(32, 8) void k_hy41_engram_vram_gather(
    const __nv_bfloat16* __restrict__ d_table,    /* [total_rows, 96] BF16 */
    const uint32_t*      __restrict__ d_rows,     /* [M, 16] U32 */
    __nv_bfloat16*       __restrict__ d_out_bf16, /* [M, 16, 96] BF16 */
    uint32_t M, uint64_t total_rows)
{
    BE_PDL_ENTRY();
    const uint32_t h    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (h >= kEngramHeads || m >= M) { BE_PDL_TAIL(); return; }
    if (lane < 12u) { /* 12 * 8 = 96 BF16 */
        const uint64_t rid = static_cast<uint64_t>(d_rows[static_cast<size_t>(m) * kEngramHeads + h]);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (rid < total_rows) {
            v = __ldg(&reinterpret_cast<const uint4*>(d_table + rid * kEngramHeadDim)[lane]);
        }
        reinterpret_cast<uint4*>(d_out_bf16 + (static_cast<size_t>(m) * kEngramHeads + h) * kEngramHeadDim)[lane] = v;
    }
    BE_PDL_TAIL();
}

/* Engram Per-Head (`16 x 96`) RMSNorm with `eps = FLT_EPSILON` (`1.1920929e-7f`) -> `e_norm [M, 1536]` F32.
 * Accepts raw BF16 `[M, 16, 96]` (directly from SSD H2D or VRAM gather!).
 * Grid: `dim3(16, M)`, Block: `96` (3 warps exact!). */
__global__ __launch_bounds__(96, 6) void k_hy41_engram_per_head_norm(
    const __nv_bfloat16* __restrict__ raw_bf16,    /* [M, 16, 96] BF16 */
    const float*         __restrict__ head_norm_w, /* [16, 96] F32 */
    float*               __restrict__ e_norm_out,  /* [M, 1536] F32 */
    uint32_t M)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (h >= kEngramHeads || m >= M || d >= kEngramHeadDim) { BE_PDL_TAIL(); return; }

    const uint32_t lane = d & 31u;
    const uint32_t warp = d >> 5u; /* 0..2 */
    __shared__ float s_sq[3];

    const size_t base  = (static_cast<size_t>(m) * kEngramHeads + h) * kEngramHeadDim;
    const size_t wbase = static_cast<size_t>(h) * kEngramHeadDim;
    const float v = __bfloat162float(raw_bf16[base + d]);
    const float ws = hy41_warp_sum(v * v);
    if (lane == 0u) s_sq[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2]) / static_cast<float>(kEngramHeadDim) + FLT_EPSILON);
    e_norm_out[base + d] = v * inv * __ldg(&head_norm_w[wbase + d]);
    BE_PDL_TAIL();
}

/* F32-input overload of `k_hy41_engram_per_head_norm` */
__global__ __launch_bounds__(96, 6) void k_hy41_engram_per_head_norm_f32(
    const float* __restrict__ raw_f32,     /* [M, 16, 96] F32 */
    const float* __restrict__ head_norm_w, /* [16, 96] F32 */
    float*       __restrict__ e_norm_out,  /* [M, 1536] F32 */
    uint32_t M)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (h >= kEngramHeads || m >= M || d >= kEngramHeadDim) { BE_PDL_TAIL(); return; }

    const uint32_t lane = d & 31u;
    const uint32_t warp = d >> 5u;
    __shared__ float s_sq[3];

    const size_t base  = (static_cast<size_t>(m) * kEngramHeads + h) * kEngramHeadDim;
    const size_t wbase = static_cast<size_t>(h) * kEngramHeadDim;
    const float v = raw_f32[base + d];
    const float ws = hy41_warp_sum(v * v);
    if (lane == 0u) s_sq[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2]) / static_cast<float>(kEngramHeadDim) + FLT_EPSILON);
    e_norm_out[base + d] = v * inv * __ldg(&head_norm_w[wbase + d]);
    BE_PDL_TAIL();
}

/* Fused 1-Launch `--engram-vram` Gather + Per-Head RMSNorm -> `e_norm [M, 1536]` F32 */
__global__ __launch_bounds__(96, 6) void k_hy41_engram_vram_gather_norm(
    const __nv_bfloat16* __restrict__ d_table,     /* [total_rows, 96] BF16 */
    const uint32_t*      __restrict__ d_rows,      /* [M, 16] U32 */
    const float*         __restrict__ head_norm_w, /* [16, 96] F32 */
    float*               __restrict__ e_norm_out,  /* [M, 1536] F32 */
    uint32_t M, uint64_t total_rows)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (h >= kEngramHeads || m >= M || d >= kEngramHeadDim) { BE_PDL_TAIL(); return; }

    const uint32_t lane = d & 31u;
    const uint32_t warp = d >> 5u;
    __shared__ float s_sq[3];

    const uint64_t rid = static_cast<uint64_t>(d_rows[static_cast<size_t>(m) * kEngramHeads + h]);
    const float v = (rid < total_rows) ? __bfloat162float(__ldg(&d_table[rid * kEngramHeadDim + d])) : 0.0f;
    const float ws = hy41_warp_sum(v * v);
    if (lane == 0u) s_sq[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2]) / static_cast<float>(kEngramHeadDim) + FLT_EPSILON);
    const size_t obase = (static_cast<size_t>(m) * kEngramHeads + h) * kEngramHeadDim;
    e_norm_out[obase + d] = v * inv * __ldg(&head_norm_w[static_cast<size_t>(h) * kEngramHeadDim + d]);
    BE_PDL_TAIL();
}

/* Engram 4-Stream Signed-Sqrt Gated Residual Add (supports in-place `H_out == H_in`):
 *   mv = val * rsqrtf(mean(val^2) + FLT_EPSILON) * unified_pre_gamma
 *   For c = 0..3:
 *     kc = RMSNorm(keys[c], norm_key[c], FLT_EPSILON)
 *     qc = RMSNorm(H[c], norm_query[c], FLT_EPSILON)
 *     d  = dot(kc, qc) * rsqrtf(D)
 *     gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d))
 *     H_out[c] = H_in[c] + mask * (gate + unified_per_hc_scales[c]) * mv
 * Grid: `M`, Block: `256`. */
__global__ __launch_bounds__(256, 3) void k_hy41_engram_gate_add_4stream(
    const float*   __restrict__ val,                   /* [M, D] F32 */
    const float*   __restrict__ keys,                  /* [M, 4, D] F32 */
    const float*   __restrict__ H_in,                  /* [M, 4, D] F32 */
    const float*   __restrict__ unified_pre_gamma,     /* [D] F32 */
    const float*   __restrict__ norm_key,              /* [4, D] F32 */
    const float*   __restrict__ norm_query,            /* [4, D] F32 */
    const float*   __restrict__ unified_per_hc_scales, /* [4, D] F32 */
    const uint8_t* __restrict__ mask,                  /* [M] U8 (nullable -> all 1) */
    float*         __restrict__ H_out,                 /* [M, 4, D] F32 (may alias H_in) */
    uint32_t M, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const float m_val   = (mask && mask[m] == 0u) ? 0.0f : 1.0f;

    const float* vp = val  + static_cast<size_t>(m) * D;
    const float* hp = H_in + static_cast<size_t>(m) * 4u * D;
    const float* kp = keys + static_cast<size_t>(m) * 4u * D;
    float*       op = H_out + static_cast<size_t>(m) * 4u * D;

    if (m_val == 0.0f) {
        if (H_out != H_in) {
            for (uint32_t i = tid; i < 4u * D; i += 256u) op[i] = hp[i];
        }
        BE_PDL_TAIL();
        return;
    }

    __shared__ float sg[2][8];
    __shared__ float s_val_inv;
    __shared__ float s_k_inv[4];
    __shared__ float s_q_inv[4];
    __shared__ float s_gate[4];

    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const bool aligned4    = ((D & 3u) == 0u);
    const uint32_t dim4    = D >> 2u;

    /* 1. RMS of shared value */
    float vsq = 0.0f;
    if (aligned4) {
        const float4* v4 = reinterpret_cast<const float4*>(vp);
        for (uint32_t i = tid; i < dim4; i += 256u) {
            const float4 x = v4[i];
            vsq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, vsq))));
        }
    } else {
        for (uint32_t i = tid; i < D; i += 256u) { const float x = vp[i]; vsq = fmaf(x, x, vsq); }
    }
    vsq = hy41_warp_sum(vsq);
    if (lane == 0u) sg[0][warp] = vsq;
    __syncthreads();
    if (tid == 0u) {
        const float tot = sg[0][0] + sg[0][1] + sg[0][2] + sg[0][3] +
                          sg[0][4] + sg[0][5] + sg[0][6] + sg[0][7];
        s_val_inv = rsqrtf(tot / static_cast<float>(D) + FLT_EPSILON);
    }
    __syncthreads();

    /* 2. Per-stream RMSNorm(key[c]), RMSNorm(H[c]) -> signed-sqrt sigmoid gate */
    for (uint32_t c = 0u; c < 4u; ++c) {
        float ksq = 0.0f, qsq = 0.0f;
        const float* kc_p = kp + static_cast<size_t>(c) * D;
        const float* qc_p = hp + static_cast<size_t>(c) * D;
        if (aligned4) {
            const float4* k4 = reinterpret_cast<const float4*>(kc_p);
            const float4* q4 = reinterpret_cast<const float4*>(qc_p);
            for (uint32_t i = tid; i < dim4; i += 256u) {
                const float4 kf = k4[i], qf = q4[i];
                ksq = fmaf(kf.x, kf.x, fmaf(kf.y, kf.y, fmaf(kf.z, kf.z, fmaf(kf.w, kf.w, ksq))));
                qsq = fmaf(qf.x, qf.x, fmaf(qf.y, qf.y, fmaf(qf.z, qf.z, fmaf(qf.w, qf.w, qsq))));
            }
        } else {
            for (uint32_t i = tid; i < D; i += 256u) {
                const float kf = kc_p[i], qf = qc_p[i];
                ksq = fmaf(kf, kf, ksq);
                qsq = fmaf(qf, qf, qsq);
            }
        }
        ksq = hy41_warp_sum(ksq);
        qsq = hy41_warp_sum(qsq);
        if (lane == 0u) { sg[0][warp] = ksq; sg[1][warp] = qsq; }
        __syncthreads();
        if (tid < 2u) {
            const float tot = sg[tid][0] + sg[tid][1] + sg[tid][2] + sg[tid][3] +
                              sg[tid][4] + sg[tid][5] + sg[tid][6] + sg[tid][7];
            const float inv = rsqrtf(tot / static_cast<float>(D) + FLT_EPSILON);
            if (tid == 0u) s_k_inv[c] = inv; else s_q_inv[c] = inv;
        }
        __syncthreads();

        const float ki = s_k_inv[c];
        const float qi = s_q_inv[c];
        const float* nkw_p = norm_key   + static_cast<size_t>(c) * D;
        const float* nqw_p = norm_query + static_cast<size_t>(c) * D;
        float dot = 0.0f;
        if (aligned4) {
            const float4* k4  = reinterpret_cast<const float4*>(kc_p);
            const float4* q4  = reinterpret_cast<const float4*>(qc_p);
            const float4* kw4 = reinterpret_cast<const float4*>(nkw_p);
            const float4* qw4 = reinterpret_cast<const float4*>(nqw_p);
            for (uint32_t i = tid; i < dim4; i += 256u) {
                const float4 kf = k4[i], qf = q4[i];
                const float4 kw = __ldg(&kw4[i]), qw = __ldg(&qw4[i]);
                dot = fmaf(kf.x * ki * kw.x, qf.x * qi * qw.x, dot);
                dot = fmaf(kf.y * ki * kw.y, qf.y * qi * qw.y, dot);
                dot = fmaf(kf.z * ki * kw.z, qf.z * qi * qw.z, dot);
                dot = fmaf(kf.w * ki * kw.w, qf.w * qi * qw.w, dot);
            }
        } else {
            for (uint32_t i = tid; i < D; i += 256u) {
                const float kn = kc_p[i] * ki * __ldg(&nkw_p[i]);
                const float qn = qc_p[i] * qi * __ldg(&nqw_p[i]);
                dot = fmaf(kn, qn, dot);
            }
        }
        dot = hy41_warp_sum(dot);
        if (lane == 0u) sg[0][warp] = dot;
        __syncthreads();
        if (tid == 0u) {
            const float d_val = (sg[0][0] + sg[0][1] + sg[0][2] + sg[0][3] +
                                 sg[0][4] + sg[0][5] + sg[0][6] + sg[0][7]) * inv_sqrt_d;
            const float ss = copysignf(sqrtf(fmaxf(fabsf(d_val), 1e-6f)), d_val);
            s_gate[c] = hy41_sigmoid(ss);
        }
        __syncthreads();
    }

    /* 3. Apply gated residual across all 4 streams */
    const float vi = s_val_inv;
    const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    if (aligned4) {
        const float4* v4  = reinterpret_cast<const float4*>(vp);
        const float4* pg4 = reinterpret_cast<const float4*>(unified_pre_gamma);
        const float4* h4  = reinterpret_cast<const float4*>(hp);
        const float4* sc4 = reinterpret_cast<const float4*>(unified_per_hc_scales);
        float4*       o4  = reinterpret_cast<float4*>(op);
        const float ga[4] = {g0, g1, g2, g3};
        for (uint32_t i = tid; i < dim4; i += 256u) {
            const float4 vf = v4[i];
            const float4 gf = __ldg(&pg4[i]);
            const float4 mv = make_float4(
                vf.x * vi * gf.x * m_val,
                vf.y * vi * gf.y * m_val,
                vf.z * vi * gf.z * m_val,
                vf.w * vi * gf.w * m_val);
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float4 hf = h4[c * dim4 + i];
                const float4 sf = __ldg(&sc4[c * dim4 + i]);
                const float gc  = ga[c];
                o4[c * dim4 + i] = make_float4(
                    fmaf(gc + sf.x, mv.x, hf.x),
                    fmaf(gc + sf.y, mv.y, hf.y),
                    fmaf(gc + sf.z, mv.z, hf.z),
                    fmaf(gc + sf.w, mv.w, hf.w));
            }
        }
    } else {
        const float ga[4] = {g0, g1, g2, g3};
        for (uint32_t i = tid; i < D; i += 256u) {
            const float mv = vp[i] * vi * __ldg(&unified_pre_gamma[i]) * m_val;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float sf = __ldg(&unified_per_hc_scales[static_cast<size_t>(c) * D + i]);
                op[c * D + i] = fmaf(ga[c] + sf, mv, hp[c * D + i]);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 4. Hy4.1 Native DFly2.1 Drafter Helpers
 * ============================================================================ */

/* DFly2.1 `fuse_eh`: computes `[RMSNorm(h[r], enorm, 1e-5f), RMSNorm(h_target, hnorm, 1e-5f)]`
 * into `cat_out [rows, 2*D]` (`[3, 6144]` for fuse012).
 * When `broadcast_target != 0`, `h_target` is a single `[D]` anchor row shared across all `rows`;
 * otherwise `h_target` has `[rows, D]` rows.
 * Grid: `dim3(rows, 2)`, Block: `256`. */
__global__ __launch_bounds__(256, 4) void k_hy41_dfly_fuse_eh(
    const float* __restrict__ h,        /* [rows, D] */
    const float* __restrict__ enorm,    /* [D] */
    const float* __restrict__ h_target, /* [D] if broadcast_target else [rows, D] */
    const float* __restrict__ hnorm,    /* [D] */
    float*       __restrict__ cat_out,  /* [rows, 2*D] */
    uint32_t rows, uint32_t D, float rms_eps, uint32_t broadcast_target)
{
    BE_PDL_ENTRY();
    const uint32_t r    = blockIdx.x;
    const uint32_t half = blockIdx.y; /* 0 -> h[r], 1 -> h_target */
    if (r >= rows || half >= 2u) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    __shared__ float s_sq[8];

    const float* src = (half == 0u)
        ? (h + static_cast<size_t>(r) * D)
        : (broadcast_target ? h_target : (h_target + static_cast<size_t>(r) * D));
    const float* nw  = (half == 0u) ? enorm : hnorm;
    float*       dst = cat_out + (static_cast<size_t>(r) * 2u + half) * D;

    float sq = 0.0f;
    if ((D & 3u) == 0u) {
        const uint32_t dim4 = D >> 2u;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        for (uint32_t i = tid; i < dim4; i += 256u) {
            const float4 x = s4[i];
            sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq))));
        }
    } else {
        for (uint32_t i = tid; i < D; i += 256u) { const float x = src[i]; sq = fmaf(x, x, sq); }
    }
    sq = hy41_warp_sum(sq);
    if (lane == 0u) s_sq[warp] = sq;
    __syncthreads();
    if (tid == 0u) {
        const float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] +
                          s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
        s_sq[0] = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float inv = s_sq[0];

    if ((D & 3u) == 0u) {
        const uint32_t dim4 = D >> 2u;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        const float4* w4 = reinterpret_cast<const float4*>(nw);
        float4*       d4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = tid; i < dim4; i += 256u) {
            const float4 x = s4[i];
            const float4 w = __ldg(&w4[i]);
            d4[i] = make_float4(x.x * inv * w.x, x.y * inv * w.y, x.z * inv * w.z, x.w * inv * w.w);
        }
    } else {
        for (uint32_t i = tid; i < D; i += 256u) {
            dst[i] = src[i] * inv * __ldg(&nw[i]);
        }
    }
    BE_PDL_TAIL();
}

/* DFly2.1 `add_gates`: `h[r] += gate_r * eh[r]` for `r = 0, 1, 2` (up to `W`).
 * Grid: `(D + 255) / 256` (or `(D/4 + 255) / 256` via launcher), Block: `256`. */
__global__ __launch_bounds__(256, 4) void k_hy41_dfly_add_gates(
    float*       __restrict__ h,      /* [W, D] modified in-place */
    const float* __restrict__ eh,     /* [fuse_rows, D] */
    const float* __restrict__ gate0,  /* [D] */
    const float* __restrict__ gate1,  /* [D] (nullable) */
    const float* __restrict__ gate2,  /* [D] (nullable) */
    uint32_t W, uint32_t D, uint32_t fuse012)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) { BE_PDL_TAIL(); return; }
    if (W > 0u && gate0) {
        h[0u * D + d] = fmaf(__ldg(&gate0[d]), eh[0u * D + d], h[0u * D + d]);
    }
    if (fuse012 != 0u) {
        if (W > 1u && gate1) {
            h[1u * D + d] = fmaf(__ldg(&gate1[d]), eh[1u * D + d], h[1u * D + d]);
        }
        if (W > 2u && gate2) {
            h[2u * D + d] = fmaf(__ldg(&gate2[d]), eh[2u * D + d], h[2u * D + d]);
        }
    }
    BE_PDL_TAIL();
}

/* DFly2.1 Logit-Correction Concat-Norm:
 *   `cat_out[m, 0..D-1]    = RMSNorm(h_slot[m], hidden_norm, rms_eps)`
 *   `cat_out[m, D..2*D-1]  = RMSNorm(prev_embed[m], embed_norm, rms_eps)` (`[M, 6144]`, M=1 -> `[6144]`).
 * Grid: `dim3(M, 2)`, Block: `256`. */
__global__ __launch_bounds__(256, 4) void k_hy41_dfly_lc_concat_norm(
    const float* __restrict__ h_slot,      /* [M, D] */
    const float* __restrict__ hidden_norm, /* [D] */
    const float* __restrict__ prev_embed,  /* [M, D] */
    const float* __restrict__ embed_norm,  /* [D] */
    float*       __restrict__ cat_out,     /* [M, 2*D] */
    uint32_t M, uint32_t D, float rms_eps)
{
    BE_PDL_ENTRY();
    const uint32_t m    = blockIdx.x;
    const uint32_t half = blockIdx.y; /* 0 -> h_slot, 1 -> prev_embed */
    if (m >= M || half >= 2u) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    __shared__ float s_sq[8];

    const float* src = (half == 0u) ? (h_slot + static_cast<size_t>(m) * D)
                                    : (prev_embed + static_cast<size_t>(m) * D);
    const float* nw  = (half == 0u) ? hidden_norm : embed_norm;
    float*       dst = cat_out + (static_cast<size_t>(m) * 2u + half) * D;

    float sq = 0.0f;
    if ((D & 3u) == 0u) {
        const uint32_t dim4 = D >> 2u;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        for (uint32_t i = tid; i < dim4; i += 256u) {
            const float4 x = s4[i];
            sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq))));
        }
    } else {
        for (uint32_t i = tid; i < D; i += 256u) { const float x = src[i]; sq = fmaf(x, x, sq); }
    }
    sq = hy41_warp_sum(sq);
    if (lane == 0u) s_sq[warp] = sq;
    __syncthreads();
    if (tid == 0u) {
        const float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] +
                          s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
        s_sq[0] = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float inv = s_sq[0];

    if ((D & 3u) == 0u) {
        const uint32_t dim4 = D >> 2u;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        const float4* w4 = reinterpret_cast<const float4*>(nw);
        float4*       d4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = tid; i < dim4; i += 256u) {
            const float4 x = s4[i];
            const float4 w = __ldg(&w4[i]);
            d4[i] = make_float4(x.x * inv * w.x, x.y * inv * w.y, x.z * inv * w.z, x.w * inv * w.w);
        }
    } else {
        for (uint32_t i = tid; i < D; i += 256u) {
            dst[i] = src[i] * inv * __ldg(&nw[i]);
        }
    }
    BE_PDL_TAIL();
}

/* DFly2.1 Scaled Logit Correction Add:
 *   `out_logits[v] = base_logits[v] + scale * delta_logits[v]`
 * where `scale = slot_scale ? slot_scale[slot_idx] : scale_fallback`.
 * Supports in-place (`out_logits == base_logits`) and arbitrary odd `vocab_size`. */
__global__ __launch_bounds__(256, 4) void k_hy41_dfly_lc_add_scaled_logits(
    const float* __restrict__ base_logits,  /* [vocab_size] */
    const float* __restrict__ delta_logits, /* [vocab_size] */
    const float* __restrict__ slot_scale,   /* device array [>= slot_idx+1] (nullable) */
    float*       __restrict__ out_logits,   /* [vocab_size] (may alias base_logits) */
    uint32_t vocab_size, uint32_t slot_idx, float scale_fallback)
{
    BE_PDL_ENTRY();
    const float sc = slot_scale ? __ldg(&slot_scale[slot_idx]) : scale_fallback;
    if ((vocab_size & 3u) == 0u) {
        const uint32_t v4 = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t n4 = vocab_size >> 2u;
        if (v4 < n4) {
            const float4 b = reinterpret_cast<const float4*>(base_logits)[v4];
            const float4 d = reinterpret_cast<const float4*>(delta_logits)[v4];
            reinterpret_cast<float4*>(out_logits)[v4] = make_float4(
                fmaf(sc, d.x, b.x),
                fmaf(sc, d.y, b.y),
                fmaf(sc, d.z, b.z),
                fmaf(sc, d.w, b.w));
        }
    } else {
        const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v < vocab_size) {
            out_logits[v] = fmaf(sc, delta_logits[v], base_logits[v]);
        }
    }
    BE_PDL_TAIL();
}

/* DFly2.1 Confidence Head Sigmoid:
 *   `out_prob[m] = sigmoid(dot(h_slot[m, 0..D-1], conf_w[0..D-1]) +
 *                          dot(lc_feat[m, 0..lc_rank-1], conf_w[D..D+lc_rank-1]) + conf_b[0])`
 * Grid: `M`, Block: `256`. */
__global__ __launch_bounds__(256, 4) void k_hy41_dfly_confidence_head(
    const float* __restrict__ h_slot,   /* [M, D] (D=3072) */
    const float* __restrict__ lc_feat,  /* [M, lc_rank] (lc_rank=128) */
    const float* __restrict__ conf_w,   /* [D + lc_rank] F32 (3200) */
    const float* __restrict__ conf_b,   /* [1] F32 (nullable -> 0.0f) */
    float*       __restrict__ out_prob, /* [M] F32 */
    uint32_t M, uint32_t D, uint32_t lc_rank)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) { BE_PDL_TAIL(); return; }
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    __shared__ float s_sum[8];

    const float* hs = h_slot  + static_cast<size_t>(m) * D;
    const float* lf = lc_feat + static_cast<size_t>(m) * lc_rank;
    float acc = 0.0f;
    for (uint32_t i = tid; i < D; i += 256u) {
        acc = fmaf(hs[i], __ldg(&conf_w[i]), acc);
    }
    for (uint32_t i = tid; i < lc_rank; i += 256u) {
        acc = fmaf(lf[i], __ldg(&conf_w[D + i]), acc);
    }
    acc = hy41_warp_sum(acc);
    if (lane == 0u) s_sum[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] +
                          s_sum[4] + s_sum[5] + s_sum[6] + s_sum[7] +
                          (conf_b ? __ldg(&conf_b[0]) : 0.0f);
        out_prob[m] = hy41_sigmoid(tot);
    }
    BE_PDL_TAIL();
}

/* DFly2.1 Shared-KV Gather + Block Append + Causal Mask Builder (supports FP8-g32 & BF16!).
 * Gathers `ctx_k` latent rows from target DSA layer (`{25,29,33,37,41}`), appends `W <= 8`
 * draft-block latent rows (`blk_ckv [W, 512]`, `blk_kpe [W, 64]` F32), and writes causal
 * `out_ids [W, ctx_k + W]` (`-1` for masked future block tokens or invalid sparse ctx slots).
 * Grid: `ctx_k + W`, Block: `256`. */
__global__ __launch_bounds__(256, 4) void k_hy41_dfly_gather_kv_and_ids(
    const void*    __restrict__ src_ckv,     /* target DSA c_kv cache (FP8 u8 or BF16) */
    const float*   __restrict__ src_ckv_sc,  /* target DSA c_kv scales (FP8 f32[cap,16] or nullptr) */
    const void*    __restrict__ src_kpe,     /* target DSA k_pe cache (FP8 u8 or BF16) */
    const float*   __restrict__ src_kpe_sc,  /* target DSA k_pe scales (FP8 f32[cap,2] or nullptr) */
    const int32_t* __restrict__ ctx_ids,     /* [ctx_k] sparse token IDs or nullptr (dense 0..ctx_len-1) */
    const float*   __restrict__ blk_ckv,     /* [W, 512] F32 draft block normed c_kv */
    const float*   __restrict__ blk_kpe,     /* [W, 64]  F32 draft block RoPEd k_pe */
    void*          __restrict__ dst_ckv,     /* [ctx_k + W, 512] (same kv_mode as src) */
    float*         __restrict__ dst_ckv_sc,  /* [ctx_k + W, 16] (FP8 only) */
    void*          __restrict__ dst_kpe,     /* [ctx_k + W, 64] (same kv_mode as src) */
    float*         __restrict__ dst_kpe_sc,  /* [ctx_k + W, 2]  (FP8 only) */
    int32_t*       __restrict__ out_ids,     /* [W, ctx_k + W] */
    uint32_t ctx_len, uint32_t ctx_k, uint32_t W, uint32_t kv_mode)
{
    BE_PDL_ENTRY();
    const uint32_t row   = blockIdx.x;
    const uint32_t total = ctx_k + W;
    if (row >= total) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    if (row < ctx_k) {
        const int32_t raw   = ctx_ids ? ctx_ids[row] : static_cast<int32_t>(row);
        const bool    valid = (raw >= 0 && static_cast<uint32_t>(raw) < ctx_len);
        const size_t  srow  = valid ? static_cast<size_t>(raw) : 0ULL;
        if (kv_mode == kKvModeFp8G32) {
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(src_ckv);
            const uint8_t* sk = reinterpret_cast<const uint8_t*>(src_kpe);
            uint8_t*       dc = reinterpret_cast<uint8_t*>(dst_ckv);
            uint8_t*       dk = reinterpret_cast<uint8_t*>(dst_kpe);
            dc[static_cast<size_t>(row) * kKvLoraRank + tid]        = valid ? sc[srow * kKvLoraRank + tid]        : 0u;
            dc[static_cast<size_t>(row) * kKvLoraRank + tid + 256u] = valid ? sc[srow * kKvLoraRank + tid + 256u] : 0u;
            if (tid < 16u) dst_ckv_sc[static_cast<size_t>(row) * 16u + tid] = valid ? src_ckv_sc[srow * 16u + tid] : 1.0f;
            if (tid < 64u) dk[static_cast<size_t>(row) * kQkRopeDim + tid]  = valid ? sk[srow * kQkRopeDim + tid]  : 0u;
            if (tid < 2u)  dst_kpe_sc[static_cast<size_t>(row) * 2u + tid]  = valid ? src_kpe_sc[srow * 2u + tid]  : 1.0f;
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            if (tid < 64u) {
                reinterpret_cast<uint4*>(dst_ckv)[static_cast<size_t>(row) * 64u + tid] =
                    valid ? reinterpret_cast<const uint4*>(src_ckv)[srow * 64u + tid] : z4;
            }
            if (tid < 8u) {
                reinterpret_cast<uint4*>(dst_kpe)[static_cast<size_t>(row) * 8u + tid] =
                    valid ? reinterpret_cast<const uint4*>(src_kpe)[srow * 8u + tid] : z4;
            }
        }
        if (tid < W) {
            out_ids[static_cast<size_t>(tid) * total + row] = valid ? static_cast<int32_t>(row) : -1;
        }
    } else {
        const uint32_t blk = row - ctx_k;
        const uint32_t d0  = warp * 32u + lane;
        const uint32_t d1  = (warp + 8u) * 32u + lane;
        const float v0 = blk_ckv[static_cast<size_t>(blk) * kKvLoraRank + d0];
        const float v1 = blk_ckv[static_cast<size_t>(blk) * kKvLoraRank + d1];
        if (kv_mode == kKvModeFp8G32) {
            uint8_t* dc = reinterpret_cast<uint8_t*>(dst_ckv) + static_cast<size_t>(row) * kKvLoraRank;
            const float am0 = hy41_warp_max(fabsf(v0));
            const float sc0 = (am0 > 0.0f) ? (am0 / 448.0f) : 1.0f;
            dc[d0] = hy41_f32_to_fp8_e4m3(v0 * ((am0 > 0.0f) ? (448.0f / am0) : 0.0f));
            if (lane == 0u) dst_ckv_sc[static_cast<size_t>(row) * 16u + warp] = sc0;

            const float am1 = hy41_warp_max(fabsf(v1));
            const float sc1 = (am1 > 0.0f) ? (am1 / 448.0f) : 1.0f;
            dc[d1] = hy41_f32_to_fp8_e4m3(v1 * ((am1 > 0.0f) ? (448.0f / am1) : 0.0f));
            if (lane == 0u) dst_ckv_sc[static_cast<size_t>(row) * 16u + warp + 8u] = sc1;

            if (warp < 2u) {
                const uint32_t kidx = warp * 32u + lane;
                const float kv  = blk_kpe[static_cast<size_t>(blk) * kQkRopeDim + kidx];
                const float kam = hy41_warp_max(fabsf(kv));
                const float ksc = (kam > 0.0f) ? (kam / 448.0f) : 1.0f;
                reinterpret_cast<uint8_t*>(dst_kpe)[static_cast<size_t>(row) * kQkRopeDim + kidx] =
                    hy41_f32_to_fp8_e4m3(kv * ((kam > 0.0f) ? (448.0f / kam) : 0.0f));
                if (lane == 0u) dst_kpe_sc[static_cast<size_t>(row) * 2u + warp] = ksc;
            }
        } else {
            __nv_bfloat16* dc = reinterpret_cast<__nv_bfloat16*>(dst_ckv) + static_cast<size_t>(row) * kKvLoraRank;
            dc[d0] = __float2bfloat16_rn(v0);
            dc[d1] = __float2bfloat16_rn(v1);
            if (warp < 2u) {
                const uint32_t kidx = warp * 32u + lane;
                reinterpret_cast<__nv_bfloat16*>(dst_kpe)[static_cast<size_t>(row) * kQkRopeDim + kidx] =
                    __float2bfloat16_rn(blk_kpe[static_cast<size_t>(blk) * kQkRopeDim + kidx]);
            }
        }
        if (tid < W) {
            out_ids[static_cast<size_t>(tid) * total + row] = (blk <= tid) ? static_cast<int32_t>(row) : -1;
        }
    }
    BE_PDL_TAIL();
}

/* -------- Fast Split + Exact Cauchy-Schwarz Pruned DFly2.1 Logit Correction (BF16) -------- */

/* Precompute exact FP32 L2 row norms of BF16 matrix `[rows, K]` for Cauchy-Schwarz pruning.
 * Grid: `(rows + 7) / 8`, Block: `256` (8 warps = 8 rows/CTA). */
__global__ __launch_bounds__(256, 4) void k_hy41_bf16_row_l2(
    const __nv_bfloat16* __restrict__ w,       /* [rows, K] BF16 */
    float*               __restrict__ row_l2,  /* [rows] F32 */
    uint32_t rows, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    if (row >= rows) return;

    const __nv_bfloat16* wr = w + static_cast<size_t>(row) * K;
    float sq = 0.0f;
    if ((K & 7u) == 0u) {
        const uint32_t k8 = K >> 3u;
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        for (uint32_t i = lane; i < k8; i += 32u) {
            float wf[8];
            hy41_unpack8_bf16(hy41_ld_na_u4(&w4[i]), wf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq = fmaf(wf[j], wf[j], sq);
        }
    } else {
        for (uint32_t i = lane; i < K; i += 32u) {
            const float v = __bfloat162float(wr[i]);
            sq = fmaf(v, v, sq);
        }
    }
    sq = hy41_warp_sum(sq);
    if (lane == 0u) row_l2[row] = sqrtf(sq);
}

/* Weight-reusing FP8-g32 GEMV for DFly2.1 Draft LM Head (`W <= 8`, `K % 512 == 0`, 1.88x less DRAM!).
 * Streams FP8 weights ONCE with `hy41_ld_na_u4` and reuses across all `W` draft slots!
 * Grid: `(N + 3) / 4`, Block: `128` (4 warps = 4 vocab rows/CTA). */
__global__ __launch_bounds__(128, 4) void k_hy41_gemv_fp8_g32_m8(
    const float*         __restrict__ x,     /* [W, K] F32 */
    const uint8_t*       __restrict__ w_fp8, /* [N, K] E4M3 */
    const __nv_bfloat16* __restrict__ w_sc,  /* [N, K/32] BF16 */
    float*               __restrict__ out,   /* [W, N] F32 */
    uint32_t W, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row >= N || W == 0u || W > 8u) { BE_PDL_TAIL(); return; }

    const uint32_t k16 = K >> 4u;
    const uint32_t k32 = K >> 5u;
    const uint4* wp = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * K);
    const __nv_bfloat16* sp = w_sc + static_cast<size_t>(row) * k32;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = lane; i < k16; i += 32u) {
        const uint4 wv = hy41_ld_na_u4(&wp[i]);
        const float sc = __bfloat162float(__ldg(&sp[i >> 1u]));
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            if (s < W) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(s) * K);
                const float4 x0 = __ldg(&xp[i * 4u + 0u]);
                const float4 x1 = __ldg(&xp[i * 4u + 1u]);
                const float4 x2 = __ldg(&xp[i * 4u + 2u]);
                const float4 x3 = __ldg(&xp[i * 4u + 3u]);
                acc[s] = fmaf(hy41_dot16_e4m3_f32(wv, x0, x1, x2, x3), sc, acc[s]);
            }
        }
    }
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        const float v = hy41_warp_sum(acc[s]);
        if (lane == 0u && s < W) out[static_cast<size_t>(s) * N + row] = v;
    }
    BE_PDL_TAIL();
}

/* FP8-g32 Precompute H-half of DFly2.1 `lc_gate_proj` & `lc_up_proj` ONCE for all `W <= 8` slots!
 * Grid: `(inter + 3) / 4`, Block: `128`. */
__global__ __launch_bounds__(128, 4) void k_hy41_dfly_lc_h_proj_fp8(
    const float*         __restrict__ h_norm,    /* [W, D] F32 */
    const uint8_t*       __restrict__ wg_fp8,    /* [inter, 2*D] E4M3 */
    const __nv_bfloat16* __restrict__ wg_sc,     /* [inter, 2*D/32] BF16 */
    const uint8_t*       __restrict__ wu_fp8,    /* [inter, 2*D] E4M3 */
    const __nv_bfloat16* __restrict__ wu_sc,     /* [inter, 2*D/32] BF16 */
    float*               __restrict__ h_g_out,   /* [W, inter] F32 */
    float*               __restrict__ h_u_out,   /* [W, inter] F32 */
    uint32_t W, uint32_t inter, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row >= inter || W == 0u || W > 8u) { BE_PDL_TAIL(); return; }

    const size_t w_stride = static_cast<size_t>(2u) * D;
    const size_t s_stride = w_stride >> 5u;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_fp8 + static_cast<size_t>(row) * w_stride);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_fp8 + static_cast<size_t>(row) * w_stride);
    const __nv_bfloat16* sgp = wg_sc + static_cast<size_t>(row) * s_stride;
    const __nv_bfloat16* sup = wu_sc + static_cast<size_t>(row) * s_stride;

    float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t d16 = D >> 4u;
    for (uint32_t i = lane; i < d16; i += 32u) {
        const uint4 gw = hy41_ld_na_u4(&wg4[i]);
        const uint4 uw = hy41_ld_na_u4(&wu4[i]);
        const float gs = __bfloat162float(__ldg(&sgp[i >> 1u]));
        const float us = __bfloat162float(__ldg(&sup[i >> 1u]));
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            if (s < W) {
                const float4* hp = reinterpret_cast<const float4*>(h_norm + static_cast<size_t>(s) * D);
                const float4 x0 = __ldg(&hp[i * 4u + 0u]);
                const float4 x1 = __ldg(&hp[i * 4u + 1u]);
                const float4 x2 = __ldg(&hp[i * 4u + 2u]);
                const float4 x3 = __ldg(&hp[i * 4u + 3u]);
                ag[s] = fmaf(hy41_dot16_e4m3_f32(gw, x0, x1, x2, x3), gs, ag[s]);
                au[s] = fmaf(hy41_dot16_e4m3_f32(uw, x0, x1, x2, x3), us, au[s]);
            }
        }
    }
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        const float sg = hy41_warp_sum(ag[s]);
        const float su = hy41_warp_sum(au[s]);
        if (lane == 0u && s < W) {
            h_g_out[static_cast<size_t>(s) * inter + row] = sg;
            h_u_out[static_cast<size_t>(s) * inter + row] = su;
        }
    }
    BE_PDL_TAIL();
}

/* FP8-g32 Fused E-half (`D..2*D-1`) projection + H-half add + SwiGLU for ONE DFly2.1 step!
 * Grid: `(inter + 3) / 4`, Block: `128`. */
__global__ __launch_bounds__(128, 6) void k_hy41_dfly_lc_e_add_swiglu_fp8(
    const float*         __restrict__ e_norm,  /* [D] F32 */
    const uint8_t*       __restrict__ wg_fp8,  /* [inter, 2*D] E4M3 */
    const __nv_bfloat16* __restrict__ wg_sc,   /* [inter, 2*D/32] BF16 */
    const uint8_t*       __restrict__ wu_fp8,  /* [inter, 2*D] E4M3 */
    const __nv_bfloat16* __restrict__ wu_sc,   /* [inter, 2*D/32] BF16 */
    const float*         __restrict__ h_g_row, /* [inter] F32 */
    const float*         __restrict__ h_u_row, /* [inter] F32 */
    float*               __restrict__ mid_out, /* [inter] F32 */
    uint32_t inter, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row >= inter) { BE_PDL_TAIL(); return; }

    const size_t w_stride = static_cast<size_t>(2u) * D;
    const size_t s_stride = w_stride >> 5u;
    const uint32_t d32    = D >> 5u;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_fp8 + static_cast<size_t>(row) * w_stride + D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_fp8 + static_cast<size_t>(row) * w_stride + D);
    const __nv_bfloat16* sgp = wg_sc + static_cast<size_t>(row) * s_stride + d32;
    const __nv_bfloat16* sup = wu_sc + static_cast<size_t>(row) * s_stride + d32;
    const float4* ep = reinterpret_cast<const float4*>(e_norm);

    float ag = 0.0f, au = 0.0f;
    const uint32_t d16 = D >> 4u;
    for (uint32_t i = lane; i < d16; i += 32u) {
        const float4 x0 = __ldg(&ep[i * 4u + 0u]);
        const float4 x1 = __ldg(&ep[i * 4u + 1u]);
        const float4 x2 = __ldg(&ep[i * 4u + 2u]);
        const float4 x3 = __ldg(&ep[i * 4u + 3u]);
        const uint4 gw  = hy41_ld_na_u4(&wg4[i]);
        const uint4 uw  = hy41_ld_na_u4(&wu4[i]);
        const float gs  = __bfloat162float(__ldg(&sgp[i >> 1u]));
        const float us  = __bfloat162float(__ldg(&sup[i >> 1u]));
        ag = fmaf(hy41_dot16_e4m3_f32(gw, x0, x1, x2, x3), gs, ag);
        au = fmaf(hy41_dot16_e4m3_f32(uw, x0, x1, x2, x3), us, au);
    }
    ag = hy41_warp_sum(ag);
    au = hy41_warp_sum(au);
    if (lane == 0u) {
        const float g = ag + h_g_row[row];
        const float u = au + h_u_row[row];
        mid_out[row]  = (g * hy41_sigmoid(g)) * u;
    }
    BE_PDL_TAIL();
}

/* Precompute H-half of DFly2.1 `lc_gate_proj` & `lc_up_proj` ONCE for all `W <= 8` slots!
 * Reads columns `[0..D-1]` of BF16 `w_gate [inter, 2*D]` & `w_up [inter, 2*D]` ONCE instead of W times!
 * Grid: `(inter + 3) / 4`, Block: `128` (4 warps = 4 output rows/CTA). */
__global__ __launch_bounds__(128, 4) void k_hy41_dfly_lc_h_proj_bf16(
    const float*         __restrict__ h_norm,  /* [W, D] F32 (post lc_hidden_norm) */
    const __nv_bfloat16* __restrict__ w_gate,  /* [inter, 2*D] BF16 */
    const __nv_bfloat16* __restrict__ w_up,    /* [inter, 2*D] BF16 */
    float*               __restrict__ h_g_out, /* [W, inter] F32 */
    float*               __restrict__ h_u_out, /* [W, inter] F32 */
    uint32_t W, uint32_t inter, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row >= inter || W == 0u || W > 8u) { BE_PDL_TAIL(); return; }

    const size_t w_stride = static_cast<size_t>(2u) * D;
    const __nv_bfloat16* wg_r = w_gate + static_cast<size_t>(row) * w_stride;
    const __nv_bfloat16* wu_r = w_up   + static_cast<size_t>(row) * w_stride;

    float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t d8 = D >> 3u;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_r);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_r);
    for (uint32_t i = lane; i < d8; i += 32u) {
        float gf[8], uf[8];
        hy41_unpack8_bf16(hy41_ld_na_u4(&wg4[i]), gf);
        hy41_unpack8_bf16(hy41_ld_na_u4(&wu4[i]), uf);
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            if (s < W) {
                const float4* hp = reinterpret_cast<const float4*>(h_norm + static_cast<size_t>(s) * D);
                const float4 x0 = __ldg(&hp[i * 2u]);
                const float4 x1 = __ldg(&hp[i * 2u + 1u]);
                ag[s] = fmaf(x0.x, gf[0], fmaf(x0.y, gf[1], fmaf(x0.z, gf[2], fmaf(x0.w, gf[3],
                        fmaf(x1.x, gf[4], fmaf(x1.y, gf[5], fmaf(x1.z, gf[6], fmaf(x1.w, gf[7], ag[s]))))))));
                au[s] = fmaf(x0.x, uf[0], fmaf(x0.y, uf[1], fmaf(x0.z, uf[2], fmaf(x0.w, uf[3],
                        fmaf(x1.x, uf[4], fmaf(x1.y, uf[5], fmaf(x1.z, uf[6], fmaf(x1.w, uf[7], au[s]))))))));
            }
        }
    }
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        const float sg = hy41_warp_sum(ag[s]);
        const float su = hy41_warp_sum(au[s]);
        if (lane == 0u && s < W) {
            h_g_out[static_cast<size_t>(s) * inter + row] = sg;
            h_u_out[static_cast<size_t>(s) * inter + row] = su;
        }
    }
    BE_PDL_TAIL();
}

/* Fused E-half (`D..2*D-1`) projection + H-half add + SwiGLU for ONE DFly2.1 step!
 * Grid: `(inter + 3) / 4`, Block: `128` (4 warps = 4 output rows/CTA). */
__global__ __launch_bounds__(128, 6) void k_hy41_dfly_lc_e_add_swiglu_bf16(
    const float*         __restrict__ e_norm,  /* [D] F32 (post lc_embed_norm) */
    const __nv_bfloat16* __restrict__ w_gate,  /* [inter, 2*D] BF16 */
    const __nv_bfloat16* __restrict__ w_up,    /* [inter, 2*D] BF16 */
    const float*         __restrict__ h_g_row, /* [inter] F32 */
    const float*         __restrict__ h_u_row, /* [inter] F32 */
    float*               __restrict__ mid_out, /* [inter] F32 */
    uint32_t inter, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row >= inter) { BE_PDL_TAIL(); return; }

    const size_t w_stride = static_cast<size_t>(2u) * D;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(row) * w_stride + D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w_up   + static_cast<size_t>(row) * w_stride + D);
    const float4* ep = reinterpret_cast<const float4*>(e_norm);

    float ag = 0.0f, au = 0.0f;
    const uint32_t d8 = D >> 3u;
    for (uint32_t i = lane; i < d8; i += 32u) {
        const float4 x0 = __ldg(&ep[i * 2u]);
        const float4 x1 = __ldg(&ep[i * 2u + 1u]);
        float gf[8], uf[8];
        hy41_unpack8_bf16(hy41_ld_na_u4(&wg4[i]), gf);
        hy41_unpack8_bf16(hy41_ld_na_u4(&wu4[i]), uf);
        ag = fmaf(x0.x, gf[0], fmaf(x0.y, gf[1], fmaf(x0.z, gf[2], fmaf(x0.w, gf[3],
             fmaf(x1.x, gf[4], fmaf(x1.y, gf[5], fmaf(x1.z, gf[6], fmaf(x1.w, gf[7], ag))))))));
        au = fmaf(x0.x, uf[0], fmaf(x0.y, uf[1], fmaf(x0.z, uf[2], fmaf(x0.w, uf[3],
             fmaf(x1.x, uf[4], fmaf(x1.y, uf[5], fmaf(x1.z, uf[6], fmaf(x1.w, uf[7], au))))))));
    }
    ag = hy41_warp_sum(ag);
    au = hy41_warp_sum(au);
    if (lane == 0u) {
        const float g = ag + h_g_row[row];
        const float u = au + h_u_row[row];
        mid_out[row]  = (g * hy41_sigmoid(g)) * u;
    }
    BE_PDL_TAIL();
}

/* Exact Cauchy-Schwarz Lower-Bound & Norm Prepass for DFly2.1 Pruned `lc_out_proj`:
 *   - Computes `||feat||_2`, finds `v_base = argmax_v base_logits[v]`, evaluates EXACT
 *     `cand_val = base_logits[v_base] + scale * dot(w_out[v_base], feat)`.
 *   - Writes `out_bound[0] = cand_val`, `out_bound[1] = |scale| * ||feat||_2 * 1.0001f`, `out_bound[2] = scale`.
 * Grid: `1`, Block: `256`. */
__global__ __launch_bounds__(256, 4) void k_hy41_dfly_lc_bound_bf16(
    const float*         __restrict__ feat,        /* [lc_rank] F32 */
    const __nv_bfloat16* __restrict__ w_out,       /* [v_loc, lc_rank] BF16 */
    const float*         __restrict__ base_logits, /* [v_loc] F32 */
    const float*         __restrict__ slot_scale,  /* [>= slot_idx+1] (nullable) */
    float*               __restrict__ out_bound,   /* [4] F32 */
    uint32_t v_loc, uint32_t lc_rank, uint32_t slot_idx, float scale_fallback)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float   s_fnorm;
    __shared__ int32_t s_vbase;

    /* 1. Compute ||feat||_2 */
    float fsq = 0.0f;
    for (uint32_t k = tid; k < lc_rank; k += 256u) {
        const float f = feat[k];
        fsq = fmaf(f, f, fsq);
    }
    fsq = hy41_warp_sum(fsq);
    if (lane == 0u) s_v[warp] = fsq;
    __syncthreads();
    if (tid == 0u) {
        const float tot = s_v[0] + s_v[1] + s_v[2] + s_v[3] + s_v[4] + s_v[5] + s_v[6] + s_v[7];
        s_fnorm = sqrtf(tot);
    }

    /* 2. Find argmax of base_logits[0..v_loc) */
    float bv = -INFINITY;
    int32_t bi = 0;
    for (uint32_t v = tid; v < v_loc; v += 256u) {
        const float val = base_logits[v];
        if (val > bv || (val == bv && static_cast<int32_t>(v) < bi)) {
            bv = val;
            bi = static_cast<int32_t>(v);
        }
    }
    hy41_warp_argmax(bv, bi);
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0];
        int32_t gi = s_i[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        s_vbase = gi;
    }
    __syncthreads();

    /* 3. Exact dot(w_out[v_base], feat) -> guaranteed valid lower bound! */
    const uint32_t vb = static_cast<uint32_t>(s_vbase);
    const __nv_bfloat16* wr = w_out + static_cast<size_t>(vb) * lc_rank;
    float dot = 0.0f;
    for (uint32_t k = tid; k < lc_rank; k += 256u) {
        dot = fmaf(__bfloat162float(wr[k]), feat[k], dot);
    }
    dot = hy41_warp_sum(dot);
    if (lane == 0u) s_v[warp] = dot;
    __syncthreads();
    if (tid == 0u) {
        const float d_tot = s_v[0] + s_v[1] + s_v[2] + s_v[3] + s_v[4] + s_v[5] + s_v[6] + s_v[7];
        const float sc = slot_scale ? __ldg(&slot_scale[slot_idx]) : scale_fallback;
        out_bound[0] = fmaf(sc, d_tot, base_logits[vb]);
        out_bound[1] = fabsf(sc) * s_fnorm * 1.0001f;
        out_bound[2] = sc;
        out_bound[3] = static_cast<float>(vb);
    }
    BE_PDL_TAIL();
}

/* Exact Cauchy-Schwarz Row-L2 Pruned BF16 `lc_out_proj` + Per-CTA Argmax:
 *   Prunes >99.5% of vocab rows via `base_logits[v] + bound_scale * row_l2[v] < cand_val`,
 *   evaluates surviving rows cooperatively across all 32 lanes (256B coalesced uint4 loads!),
 *   producing the MATHEMATICALLY EXACT same argmax as dense `lc_out_proj`!
 * Grid: `256`, Block: `256`. */
__global__ __launch_bounds__(256, 3) void k_hy41_dfly_lc_pruned_scan_bf16(
    const float*         __restrict__ feat,        /* [lc_rank] F32 (lc_rank <= 512) */
    const __nv_bfloat16* __restrict__ w_out,       /* [v_loc, lc_rank] BF16 */
    const float*         __restrict__ row_l2,      /* [v_loc] F32 */
    const float*         __restrict__ base_logits, /* [v_loc] F32 */
    const float*         __restrict__ bound,       /* [4] F32 from k_hy41_dfly_lc_bound_bf16 */
    float*               __restrict__ cta_val,     /* [gridDim.x] F32 */
    int32_t*             __restrict__ cta_idx,     /* [gridDim.x] I32 */
    uint32_t v_loc, uint32_t lc_rank)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float   s_feat[512];
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];

    for (uint32_t k = tid; k < lc_rank; k += 256u) s_feat[k] = feat[k];
    __syncthreads();

    const float cand_val    = bound[0];
    const float bound_scale = bound[1];
    const float sc          = bound[2];
    const bool  vec8        = ((lc_rank & 7u) == 0u);
    const uint32_t rank8    = lc_rank >> 3u;

    float   best_v = -INFINITY;
    int32_t best_i = 0x7FFFFFFF;

    const uint32_t stride   = gridDim.x * 256u;
    const uint32_t v_base0  = blockIdx.x * 256u;
    const uint32_t n_iters  = (v_loc > v_base0) ? ((v_loc - v_base0 + stride - 1u) / stride) : 0u;

    /* Uniform loop count across all 32 lanes in warp so __ballot_sync is 100% deadlock-free! */
    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t v = v_base0 + it * stride + tid;
        bool survive = false;
        float bl = -INFINITY;
        if (v < v_loc) {
            bl = base_logits[v];
            const float ub = fmaf(bound_scale, __ldg(&row_l2[v]), bl);
            survive = (ub >= cand_val);
        }
        uint32_t msk = __ballot_sync(0xFFFFFFFFu, survive);
        while (msk != 0u) {
            const int src_lane = __ffs(static_cast<int>(msk)) - 1;
            msk &= (msk - 1u);
            const uint32_t sv  = __shfl_sync(0xFFFFFFFFu, v,  src_lane);
            const float    sbl = __shfl_sync(0xFFFFFFFFu, bl, src_lane);

            float dot = 0.0f;
            if (vec8) {
                const uint4* wr4 = reinterpret_cast<const uint4*>(w_out + static_cast<size_t>(sv) * lc_rank);
                for (uint32_t k8 = lane; k8 < rank8; k8 += 32u) {
                    float wf[8];
                    hy41_unpack8_bf16(hy41_ld_na_u4(&wr4[k8]), wf);
                    const uint32_t ko = k8 << 3u;
                    dot = fmaf(wf[0], s_feat[ko + 0u], fmaf(wf[1], s_feat[ko + 1u],
                          fmaf(wf[2], s_feat[ko + 2u], fmaf(wf[3], s_feat[ko + 3u],
                          fmaf(wf[4], s_feat[ko + 4u], fmaf(wf[5], s_feat[ko + 5u],
                          fmaf(wf[6], s_feat[ko + 6u], fmaf(wf[7], s_feat[ko + 7u], dot))))))));
                }
            } else {
                const __nv_bfloat16* wr = w_out + static_cast<size_t>(sv) * lc_rank;
                for (uint32_t k = lane; k < lc_rank; k += 32u) {
                    dot = fmaf(__bfloat162float(wr[k]), s_feat[k], dot);
                }
            }
            dot = hy41_warp_sum(dot);
            if (static_cast<int>(lane) == src_lane) {
                const float exact_val = fmaf(sc, dot, sbl);
                if (exact_val > best_v || (exact_val == best_v && static_cast<int32_t>(sv) < best_i)) {
                    best_v = exact_val;
                    best_i = static_cast<int32_t>(sv);
                }
            }
        }
    }

    hy41_warp_argmax(best_v, best_i);
    if (lane == 0u) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float gv   = s_v[0];
        int32_t gi = s_i[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        cta_val[blockIdx.x] = gv;
        cta_idx[blockIdx.x] = gi;
    }
    BE_PDL_TAIL();
}

/* Final Reduction of Pruned `lc_out_proj` CTA Argmaxes -> GPU `d_prev_id` + `d_draft_out_slot`
 * (or TP-sharded `d_argmax_pairs[0]` when `tp_ws > 1`). Grid: `1`, Block: `256`. */
__global__ __launch_bounds__(256, 4) void k_hy41_dfly_lc_final_argmax(
    const float*   __restrict__ cta_val,       /* [num_ctas] F32 */
    const int32_t* __restrict__ cta_idx,       /* [num_ctas] I32 */
    uint32_t num_ctas, uint32_t tp_rank, uint32_t tp_ws,
    uint64_t*      __restrict__ out_pair_u64,  /* nullable (set when tp_ws > 1) */
    int32_t*       __restrict__ d_prev_id,     /* nullable (set when tp_ws == 1) */
    int32_t*       __restrict__ d_draft_slot)  /* nullable (set when tp_ws == 1) */
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];

    float   bv = (tid < num_ctas) ? cta_val[tid] : -INFINITY;
    int32_t bi = (tid < num_ctas) ? cta_idx[tid] : 0x7FFFFFFF;
    if (tp_ws > 1u && bi != 0x7FFFFFFF) {
        const uint32_t li = static_cast<uint32_t>(bi);
        bi = static_cast<int32_t>(((li >> 4u) * tp_ws + tp_rank) * 16u + (li & 15u));
    }
    hy41_warp_argmax(bv, bi);
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float   gv = s_v[0];
        int32_t gi = s_i[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        if (out_pair_u64) {
            const uint32_t fb = __float_as_uint(gv);
            out_pair_u64[0] = static_cast<uint64_t>(fb) | (static_cast<uint64_t>(static_cast<uint32_t>(gi)) << 32u);
        }
        if (d_prev_id)    d_prev_id[0]    = gi;
        if (d_draft_slot) d_draft_slot[0] = gi;
    }
    BE_PDL_TAIL();
}

/* Tiny 1-thread GPU copy `*d_src -> *d_prev_id` and `*d_draft_slot` (eliminates host sync per step!) */
__global__ __launch_bounds__(32, 4) void k_hy41_dfly_store_pick(
    const int32_t* __restrict__ d_src,
    int32_t*       __restrict__ d_prev_id,
    int32_t*       __restrict__ d_draft_slot)
{
    if (threadIdx.x == 0u) {
        const int32_t v = d_src[0];
        if (d_prev_id)    d_prev_id[0]    = v;
        if (d_draft_slot) d_draft_slot[0] = v;
    }
}

/* ============================================================================
 * 5. Clean Host Launch Wrappers (Automatic M=1 / M=2..16 / M>16 Dispatch)
 * ============================================================================ */

inline void launch_hy41_init_4stream(
    const float* emb, float* H, uint32_t M, uint32_t D, cudaStream_t stream)
{
    if (M == 0u || D == 0u) return;
    const uint32_t n = ((D & 3u) == 0u) ? (D >> 2u) : D;
    k_hy41_init_4stream<<<dim3((n + 255u) / 256u, M), 256, 0, stream>>>(emb, H, M, D);
}

inline void launch_hy41_ihc_pre_norm(
    const float* H, const float* hc_fn, const float* hc_base, const float* hc_scale,
    const float* norm_w, float* x_norm_out, float* post_out,
    uint32_t M, uint32_t D, cudaStream_t stream,
    float rms_eps = kRmsEps, float hc_eps = kHcEps)
{
    if (M == 0u || D == 0u) return;
    k_hy41_ihc_pre_norm<<<M, 256, 0, stream>>>(
        H, hc_fn, hc_base, hc_scale, norm_w, x_norm_out, post_out, M, D, rms_eps, hc_eps);
}

inline void launch_hy41_ihc_post_expand(
    const float* H_in, const float* branch, const float* post, float* H_out,
    uint32_t M, uint32_t D, cudaStream_t stream)
{
    if (M == 0u || D == 0u) return;
    const uint32_t n = ((D & 3u) == 0u) ? (D >> 2u) : D;
    k_hy41_ihc_post_expand<<<dim3((n + 255u) / 256u, M), 256, 0, stream>>>(
        H_in, branch, post, H_out, M, D);
}

inline void launch_hy41_ihc_super_fused(
    const float* H_in, const float* prev_branch, const float* prev_post,
    const float* next_fn, const float* next_base, const float* next_scale,
    const float* next_norm_w, float* H_out, float* x_norm_out, float* next_post,
    uint32_t M, uint32_t D, cudaStream_t stream,
    float rms_eps = kRmsEps, float hc_eps = kHcEps)
{
    if (M == 0u || D == 0u) return;
    k_hy41_ihc_super_fused<<<M, 256, 0, stream>>>(
        H_in, prev_branch, prev_post, next_fn, next_base, next_scale, next_norm_w,
        H_out, x_norm_out, next_post, M, D, rms_eps, hc_eps);
}

inline void launch_hy41_hc_head_collapse(
    const float* H, const float* hc_head_fn, const float* hc_head_base,
    const float* hc_head_scale, const float* final_norm_w, float* x_final_out,
    uint32_t M, uint32_t D, cudaStream_t stream,
    float rms_eps = kRmsEps, float hc_eps = kHcEps)
{
    if (M == 0u || D == 0u) return;
    k_hy41_hc_head_collapse<<<M, 256, 0, stream>>>(
        H, hc_head_fn, hc_head_base, hc_head_scale, final_norm_w, x_final_out, M, D, rms_eps, hc_eps);
}

inline void launch_hy41_rope_interleaved_tail64(
    float* x, const float* inv_freq, uint32_t M, uint32_t H, uint32_t head_dim,
    uint32_t start_pos, const int32_t* d_start_pos, float theta, cudaStream_t stream)
{
    if (M == 0u || H == 0u || head_dim < 64u) return;
    const uint32_t total = M * H * 32u;
    k_hy41_rope_interleaved_tail64<<<(total + 255u) / 256u, 256, 0, stream>>>(
        x, inv_freq, M, H, head_dim, start_pos, d_start_pos, theta);
}

inline void launch_hy41_kv_norm_rope_cache(
    const float* kv_a_out, const float* kv_a_norm, const float* inv_freq,
    void* d_ckv_cache, float* d_ckv_scale, void* d_kpe_cache, float* d_kpe_scale,
    float* d_ckv_out, float* d_kpe_out,
    uint32_t M, uint32_t kv_a_stride, uint32_t start_pos, const int32_t* d_start_pos,
    uint32_t max_seq, uint32_t ring_cap, uint32_t slot,
    uint32_t kv_mode, float theta, cudaStream_t stream, float rms_eps = kRmsEps)
{
    if (M == 0u) return;
    k_hy41_kv_norm_rope_cache<<<M, 256, 0, stream>>>(
        kv_a_out, kv_a_norm, inv_freq, d_ckv_cache, d_ckv_scale, d_kpe_cache, d_kpe_scale,
        d_ckv_out, d_kpe_out, M, kv_a_stride, start_pos, d_start_pos,
        max_seq, ring_cap, slot, kv_mode, theta, rms_eps);
}

/* Automatic M=1 / M=2..16 (0-ULP Law-7) / M>16 (HMMA TC Prefill) dispatcher for `mla_q_absorb` */
inline void launch_hy41_mla_q_absorb(
    const float* q_in, const __nv_bfloat16* w_uk, const float* inv_freq,
    float* q_abs_out, float* q_pe_out,
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* d_start_pos,
    float theta, uint32_t apply_rope, cudaStream_t stream, bool force_exact_fma = false)
{
    if (M == 0u || H_loc == 0u) return;
    if (M == 1u) {
        k_hy41_mla_q_absorb<<<dim3(kKvLoraRank / 16u, H_loc, 1u), 128, 0, stream>>>(
            q_in, w_uk, inv_freq, q_abs_out, q_pe_out, M, H_loc, q_stride, start_pos, d_start_pos, theta, apply_rope);
    } else if (M <= 16u || force_exact_fma) {
        k_hy41_mla_q_absorb_m8<<<dim3(kKvLoraRank / 4u, H_loc, (M + 7u) / 8u), 128, 0, stream>>>(
            q_in, w_uk, inv_freq, q_abs_out, q_pe_out, M, H_loc, q_stride, start_pos, d_start_pos, theta, apply_rope);
    } else {
        k_hy41_mla_q_absorb_prefill<<<dim3(kKvLoraRank / 64u, H_loc, (M + 31u) / 32u), 128, 0, stream>>>(
            q_in, w_uk, inv_freq, q_abs_out, q_pe_out, M, H_loc, q_stride, start_pos, d_start_pos, theta, apply_rope);
    }
}

/* FP8-g32 `mla_q_absorb` dispatcher (1.88x less DRAM, 0-ULP M=1 == M=2..16, HMMA TC Prefill for M > 16!) */
inline void launch_hy41_mla_q_absorb_fp8(
    const float* q_in, const uint8_t* w_uk_fp8, const __nv_bfloat16* w_uk_sc, const float* inv_freq,
    float* q_abs_out, float* q_pe_out,
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* d_start_pos,
    float theta, uint32_t apply_rope, cudaStream_t stream, bool force_exact_fma = false)
{
    if (M == 0u || H_loc == 0u) return;
    if (M == 1u) {
        k_hy41_mla_q_absorb_fp8<<<dim3(kKvLoraRank / 16u, H_loc, 1u), 128, 0, stream>>>(
            q_in, w_uk_fp8, w_uk_sc, inv_freq, q_abs_out, q_pe_out, M, H_loc, q_stride, start_pos, d_start_pos, theta, apply_rope);
    } else if (M <= 16u || force_exact_fma) {
        k_hy41_mla_q_absorb_fp8_m8<<<dim3(kKvLoraRank / 8u, H_loc, (M + 7u) / 8u), 128, 0, stream>>>(
            q_in, w_uk_fp8, w_uk_sc, inv_freq, q_abs_out, q_pe_out, M, H_loc, q_stride, start_pos, d_start_pos, theta, apply_rope);
    } else {
        k_hy41_mla_q_absorb_fp8_prefill<<<dim3(kKvLoraRank / 64u, H_loc, (M + 31u) / 32u), 128, 0, stream>>>(
            q_in, w_uk_fp8, w_uk_sc, inv_freq, q_abs_out, q_pe_out, M, H_loc, q_stride, start_pos, d_start_pos, theta, apply_rope);
    }
}

inline void launch_hy41_mla_q_absorb(
    const float* q_in, const float* w_uk_f32, const float* inv_freq,
    float* q_abs_out, float* q_pe_out,
    uint32_t M, uint32_t H_loc, uint32_t q_stride,
    uint32_t start_pos, const int32_t* d_start_pos,
    float theta, uint32_t apply_rope, cudaStream_t stream)
{
    if (M == 0u || H_loc == 0u) return;
    k_hy41_mla_q_absorb_f32<<<dim3(kKvLoraRank / 8u, H_loc, M), 128, 0, stream>>>(
        q_in, w_uk_f32, inv_freq, q_abs_out, q_pe_out, M, H_loc, q_stride, start_pos, d_start_pos, theta, apply_rope);
}

/* Automatic Blackwell FP8 m16n8k32 / BF16 TC FlashMLA Prefill (M > 16) + Zero-Barrier Split-KV Decode (M <= 16) */
inline void launch_hy41_mla_sdpa_sink(
    const float* q_abs, const float* q_pe,
    const void* c_kv_cache, const float* c_kv_scale,
    const void* k_pe_cache, const float* k_pe_scale,
    const float* sinks, const int32_t* topk_tokens, float* out_lat,
    uint32_t M, uint32_t H_loc, uint32_t start_pos, const int32_t* d_start_pos,
    uint32_t max_seq, uint32_t ring_cap, uint32_t slot,
    uint32_t window, uint32_t topk_count, uint32_t topk_stride,
    uint32_t kv_mode, cudaStream_t stream, float scale = kMlaScale,
    float* d_split_buf = nullptr, uint32_t num_splits = 8u,
    uint8_t* d_fp8_kv = nullptr, float2* d_fp8_sc = nullptr)
{
    if (M == 0u || H_loc == 0u) return;
    const bool use_sp = (topk_tokens != nullptr) && (topk_count > 0u);
    if (M > 16u) {
        if (d_fp8_kv != nullptr && d_fp8_sc != nullptr && d_start_pos == nullptr) {
            if (use_sp && topk_count <= 4096u) {
                const uint32_t kv_rows = (start_pos + M < max_seq) ? (start_pos + M) : max_seq;
                if (kv_rows > 0u) {
                    k_hy41_pack_kv_to_fp8_576<<<(kv_rows + 7u) >> 3u, 256, 0, stream>>>(
                        c_kv_cache, c_kv_scale, k_pe_cache, k_pe_scale,
                        d_fp8_kv, d_fp8_sc, kv_rows, 0u, max_seq, ring_cap, slot, kv_mode);
                    k_hy41_mla_prefill_sparse_fp8_h32_tc<<<dim3(M, (H_loc + 31u) >> 5u), 256, 0, stream>>>(
                        q_abs, q_pe, d_fp8_kv, d_fp8_sc, sinks, topk_tokens, out_lat,
                        M, H_loc, kv_rows, topk_count, topk_stride, scale);
                    return;
                }
            } else if (!use_sp) {
                const uint32_t k_begin = (window > 0u && start_pos + 1u > window) ? (start_pos + 1u - window) : 0u;
                const uint32_t k_end   = start_pos + M;
                const uint32_t kv_rows = (k_end > k_begin) ? (k_end - k_begin) : 0u;
                if (kv_rows > 0u) {
                    k_hy41_pack_kv_to_fp8_576<<<(kv_rows + 7u) >> 3u, 256, 0, stream>>>(
                        c_kv_cache, c_kv_scale, k_pe_cache, k_pe_scale,
                        d_fp8_kv, d_fp8_sc, kv_rows, k_begin, max_seq, ring_cap, slot, kv_mode);
                    k_hy41_mla_prefill_dense_fp8_tc<<<dim3(H_loc, (M + 31u) >> 5u), 256, 0, stream>>>(
                        q_abs, q_pe, d_fp8_kv, d_fp8_sc, sinks, out_lat,
                        M, H_loc, start_pos, k_begin, kv_rows, window, scale);
                    return;
                }
            }
        }
        if (use_sp) {
            k_hy41_mla_prefill_sparse_tc<<<dim3(M, (H_loc + 15u) >> 4u), 128, 0, stream>>>(
                q_abs, q_pe, c_kv_cache, c_kv_scale, k_pe_cache, k_pe_scale, sinks, topk_tokens, out_lat,
                M, H_loc, max_seq, ring_cap, slot, topk_count, topk_stride, kv_mode, scale);
        } else {
            k_hy41_mla_prefill_dense_tc<<<dim3(H_loc, (M + 15u) >> 4u), 128, 0, stream>>>(
                q_abs, q_pe, c_kv_cache, c_kv_scale, k_pe_cache, k_pe_scale, sinks, out_lat,
                M, H_loc, start_pos, d_start_pos, max_seq, ring_cap, slot, window, kv_mode, scale);
        }
        return;
    }
    if (d_split_buf != nullptr && num_splits > 0u) {
        if ((H_loc & 1u) == 0u) {
            k_hy41_mla_splitk_pass1<2u><<<dim3(num_splits, (H_loc + 7u) >> 3u, M), 128, 0, stream>>>(
                q_abs, q_pe, c_kv_cache, c_kv_scale, k_pe_cache, k_pe_scale, topk_tokens, d_split_buf,
                M, H_loc, start_pos, d_start_pos, max_seq, ring_cap, slot,
                window, topk_count, topk_stride, num_splits, kv_mode, scale);
        } else {
            k_hy41_mla_splitk_pass1<1u><<<dim3(num_splits, (H_loc + 3u) >> 2u, M), 128, 0, stream>>>(
                q_abs, q_pe, c_kv_cache, c_kv_scale, k_pe_cache, k_pe_scale, topk_tokens, d_split_buf,
                M, H_loc, start_pos, d_start_pos, max_seq, ring_cap, slot,
                window, topk_count, topk_stride, num_splits, kv_mode, scale);
        }
        k_hy41_mla_splitk_merge<<<dim3(H_loc, M), 256, 0, stream>>>(
            d_split_buf, sinks, out_lat, M, H_loc, num_splits);
        return;
    }
    k_hy41_mla_sdpa_sink<<<dim3(H_loc, M), 256, 0, stream>>>(
        q_abs, q_pe, c_kv_cache, c_kv_scale, k_pe_cache, k_pe_scale, sinks, topk_tokens, out_lat,
        M, H_loc, start_pos, d_start_pos, max_seq, ring_cap, slot,
        window, topk_count, topk_stride, kv_mode, scale);
}

/* Automatic M=1 / M=2..16 (0-ULP Law-7) / M>16 (HMMA TC Prefill) dispatcher for `mla_v_unembed_gate` */
inline void launch_hy41_mla_v_unembed_gate(
    const float* out_lat, const __nv_bfloat16* w_uv, const float* gate, float* attn_out,
    uint32_t M, uint32_t H_loc, uint32_t gate_stride, cudaStream_t stream, bool force_exact_fma = false)
{
    if (M == 0u || H_loc == 0u) return;
    if (M == 1u) {
        k_hy41_mla_v_unembed_gate<<<dim3(kVHeadDim / 16u, H_loc, 1u), 128, 0, stream>>>(
            out_lat, w_uv, gate, attn_out, M, H_loc, gate_stride);
    } else if (M <= 16u || force_exact_fma) {
        k_hy41_mla_v_unembed_gate_m8<<<dim3(kVHeadDim / 4u, H_loc, (M + 7u) / 8u), 128, 0, stream>>>(
            out_lat, w_uv, gate, attn_out, M, H_loc, gate_stride);
    } else {
        k_hy41_mla_v_unembed_gate_prefill<<<dim3(kVHeadDim / 64u, H_loc, (M + 31u) / 32u), 128, 0, stream>>>(
            out_lat, w_uv, gate, attn_out, M, H_loc, gate_stride);
    }
}

/* FP8-g32 `mla_v_unembed_gate` dispatcher (1.88x less DRAM, 0-ULP M=1 == M=2..16, HMMA TC Prefill for M > 16!) */
inline void launch_hy41_mla_v_unembed_gate_fp8(
    const float* out_lat, const uint8_t* w_uv_fp8, const __nv_bfloat16* w_uv_sc,
    const float* gate, float* attn_out,
    uint32_t M, uint32_t H_loc, uint32_t gate_stride, cudaStream_t stream, bool force_exact_fma = false)
{
    if (M == 0u || H_loc == 0u) return;
    if (M == 1u) {
        k_hy41_mla_v_unembed_gate_fp8<<<dim3(kVHeadDim / 16u, H_loc, 1u), 128, 0, stream>>>(
            out_lat, w_uv_fp8, w_uv_sc, gate, attn_out, M, H_loc, gate_stride);
    } else if (M <= 16u || force_exact_fma) {
        k_hy41_mla_v_unembed_gate_fp8_m8<<<dim3(kVHeadDim / 4u, H_loc, (M + 7u) / 8u), 128, 0, stream>>>(
            out_lat, w_uv_fp8, w_uv_sc, gate, attn_out, M, H_loc, gate_stride);
    } else {
        k_hy41_mla_v_unembed_gate_fp8_prefill<<<dim3(kVHeadDim / 64u, H_loc, (M + 31u) / 32u), 128, 0, stream>>>(
            out_lat, w_uv_fp8, w_uv_sc, gate, attn_out, M, H_loc, gate_stride);
    }
}

inline void launch_hy41_mla_v_unembed_gate(
    const float* out_lat, const float* w_uv_f32, const float* gate, float* attn_out,
    uint32_t M, uint32_t H_loc, uint32_t gate_stride, cudaStream_t stream)
{
    if (M == 0u || H_loc == 0u) return;
    k_hy41_mla_v_unembed_gate_f32<<<dim3(kVHeadDim / 8u, H_loc, M), 128, 0, stream>>>(
        out_lat, w_uv_f32, gate, attn_out, M, H_loc, gate_stride);
}

inline void launch_hy41_dsa_pool_group4(
    const float* k_tok, const float* W_kv, const float* W_kg, const float* intra_ape,
    const float* key_norm, const float* inv_freq, float* K_grp_out,
    uint32_t num_groups, uint32_t dst_group_offset, uint32_t base_pos,
    cudaStream_t stream, float theta = kRopeThetaDsa, float rms_eps = kRmsEps)
{
    if (num_groups == 0u) return;
    k_hy41_dsa_pool_group4<<<(num_groups + 3u) / 4u, 256, 0, stream>>>(
        k_tok, W_kv, W_kg, intra_ape, key_norm, inv_freq, K_grp_out,
        num_groups, dst_group_offset, base_pos, theta, rms_eps);
}

inline void launch_hy41_dsa_score_topk512(
    const float* Q_ix, const float* w_ix, const float* K_grp,
    int32_t* topk_groups, int32_t* topk_tokens, float* d_scores_scratch,
    uint32_t M, uint32_t start_pos, const int32_t* d_start_pos,
    uint32_t g_total, uint32_t score_stride, cudaStream_t stream)
{
    if (M == 0u) return;
    if (g_total > kIdxHistTopK && d_scores_scratch != nullptr && score_stride >= g_total) {
        if (M > 16u) {
            k_hy41_dsa_scores_tc<<<dim3((g_total + 127u) / 128u, (M + 15u) / 16u), 128, 0, stream>>>(
                Q_ix, w_ix, K_grp, d_scores_scratch, M, start_pos, d_start_pos, g_total, score_stride);
        } else {
            k_hy41_dsa_scores_vec<<<dim3((g_total + 7u) / 8u, M), 256, 0, stream>>>(
                Q_ix, w_ix, K_grp, d_scores_scratch, M, start_pos, d_start_pos, g_total, score_stride);
        }
        k_hy41_dsa_topk512_from_scores<<<M, 256, 0, stream>>>(
            d_scores_scratch, topk_groups, topk_tokens, M, start_pos, d_start_pos, g_total, score_stride);
        return;
    }
    k_hy41_dsa_score_topk512<<<M, 256, 0, stream>>>(
        Q_ix, w_ix, K_grp, topk_groups, topk_tokens, d_scores_scratch,
        M, start_pos, d_start_pos, g_total, score_stride);
}

inline void launch_hy41_engram_per_head_norm(
    const __nv_bfloat16* raw_bf16, const float* head_norm_w, float* e_norm_out,
    uint32_t M, cudaStream_t stream)
{
    if (M == 0u) return;
    k_hy41_engram_per_head_norm<<<dim3(kEngramHeads, M), kEngramHeadDim, 0, stream>>>(
        raw_bf16, head_norm_w, e_norm_out, M);
}

inline void launch_hy41_engram_vram_gather(
    const __nv_bfloat16* d_table, const uint32_t* d_rows, __nv_bfloat16* d_out_bf16,
    uint32_t M, uint64_t total_rows, cudaStream_t stream)
{
    if (M == 0u) return;
    k_hy41_engram_vram_gather<<<dim3(kEngramHeads, M), 32, 0, stream>>>(
        d_table, d_rows, d_out_bf16, M, total_rows);
}

inline void launch_hy41_engram_vram_gather_norm(
    const __nv_bfloat16* d_table, const uint32_t* d_rows, const float* head_norm_w,
    float* e_norm_out, uint32_t M, uint64_t total_rows, cudaStream_t stream)
{
    if (M == 0u) return;
    k_hy41_engram_vram_gather_norm<<<dim3(kEngramHeads, M), kEngramHeadDim, 0, stream>>>(
        d_table, d_rows, head_norm_w, e_norm_out, M, total_rows);
}

inline void launch_hy41_engram_gate_add_4stream(
    const float* val, const float* keys, const float* H_in,
    const float* unified_pre_gamma, const float* norm_key, const float* norm_query,
    const float* unified_per_hc_scales, const uint8_t* mask, float* H_out,
    uint32_t M, uint32_t D, cudaStream_t stream)
{
    if (M == 0u || D == 0u) return;
    k_hy41_engram_gate_add_4stream<<<M, 256, 0, stream>>>(
        val, keys, H_in, unified_pre_gamma, norm_key, norm_query,
        unified_per_hc_scales, mask, H_out, M, D);
}

inline void launch_hy41_dfly_fuse_eh(
    const float* h, const float* enorm, const float* h_target, const float* hnorm,
    float* cat_out, uint32_t rows, uint32_t D, cudaStream_t stream,
    float rms_eps = kRmsEps, bool broadcast_target = true)
{
    if (rows == 0u || D == 0u) return;
    k_hy41_dfly_fuse_eh<<<dim3(rows, 2u), 256, 0, stream>>>(
        h, enorm, h_target, hnorm, cat_out, rows, D, rms_eps, broadcast_target ? 1u : 0u);
}

inline void launch_hy41_dfly_add_gates(
    float* h, const float* eh, const float* gate0, const float* gate1, const float* gate2,
    uint32_t W, uint32_t D, bool fuse012, cudaStream_t stream)
{
    if (W == 0u || D == 0u) return;
    k_hy41_dfly_add_gates<<<(D + 255u) / 256u, 256, 0, stream>>>(
        h, eh, gate0, gate1, gate2, W, D, fuse012 ? 1u : 0u);
}

inline void launch_hy41_dfly_lc_concat_norm(
    const float* h_slot, const float* hidden_norm,
    const float* prev_embed, const float* embed_norm,
    float* cat_out, uint32_t M, uint32_t D, cudaStream_t stream, float rms_eps = kRmsEps)
{
    if (M == 0u || D == 0u) return;
    k_hy41_dfly_lc_concat_norm<<<dim3(M, 2u), 256, 0, stream>>>(
        h_slot, hidden_norm, prev_embed, embed_norm, cat_out, M, D, rms_eps);
}

inline void launch_hy41_dfly_lc_add_scaled_logits(
    const float* base_logits, const float* delta_logits,
    const float* slot_scale, float* out_logits,
    uint32_t vocab_size, uint32_t slot_idx, float scale_fallback, cudaStream_t stream)
{
    if (vocab_size == 0u) return;
    const uint32_t n = ((vocab_size & 3u) == 0u) ? (vocab_size >> 2u) : vocab_size;
    k_hy41_dfly_lc_add_scaled_logits<<<(n + 255u) / 256u, 256, 0, stream>>>(
        base_logits, delta_logits, slot_scale, out_logits, vocab_size, slot_idx, scale_fallback);
}

inline void launch_hy41_dfly_confidence_head(
    const float* h_slot, const float* lc_feat, const float* conf_w, const float* conf_b,
    float* out_prob, uint32_t M, uint32_t D, uint32_t lc_rank, cudaStream_t stream)
{
    if (M == 0u) return;
    k_hy41_dfly_confidence_head<<<M, 256, 0, stream>>>(
        h_slot, lc_feat, conf_w, conf_b, out_prob, M, D, lc_rank);
}

inline void launch_hy41_quant_bf16_to_fp8_g32(
    const __nv_bfloat16* src, uint8_t* dst_q, __nv_bfloat16* dst_sc,
    size_t num_elems, cudaStream_t stream)
{
    if (num_elems == 0ULL) return;
    const size_t total_blocks = num_elems >> 5u;
    if (total_blocks == 0ULL) return;
    k_hy41_quant_bf16_to_fp8_g32<<<static_cast<unsigned>((total_blocks + 7ULL) >> 3u), 256, 0, stream>>>(
        src, dst_q, dst_sc, total_blocks);
}

inline void launch_hy41_bf16_row_l2(
    const __nv_bfloat16* w, float* row_l2, uint32_t rows, uint32_t K, cudaStream_t stream)
{
    if (rows == 0u || K == 0u) return;
    k_hy41_bf16_row_l2<<<(rows + 7u) / 8u, 256, 0, stream>>>(w, row_l2, rows, K);
}

inline void launch_hy41_gemv_fp8_g32_m8(
    const float* x, const uint8_t* w_fp8, const __nv_bfloat16* w_sc, float* out,
    uint32_t W, uint32_t N, uint32_t K, cudaStream_t stream)
{
    if (W == 0u || N == 0u || K == 0u) return;
    k_hy41_gemv_fp8_g32_m8<<<(N + 3u) / 4u, 128, 0, stream>>>(x, w_fp8, w_sc, out, W, N, K);
}

inline void launch_hy41_dfly_lc_h_proj_fp8(
    const float* h_norm, const uint8_t* wg_fp8, const __nv_bfloat16* wg_sc,
    const uint8_t* wu_fp8, const __nv_bfloat16* wu_sc,
    float* h_g_out, float* h_u_out, uint32_t W, uint32_t inter, uint32_t D, cudaStream_t stream)
{
    if (W == 0u || inter == 0u || D == 0u) return;
    k_hy41_dfly_lc_h_proj_fp8<<<(inter + 3u) / 4u, 128, 0, stream>>>(
        h_norm, wg_fp8, wg_sc, wu_fp8, wu_sc, h_g_out, h_u_out, W, inter, D);
}

inline void launch_hy41_dfly_lc_e_add_swiglu_fp8(
    const float* e_norm, const uint8_t* wg_fp8, const __nv_bfloat16* wg_sc,
    const uint8_t* wu_fp8, const __nv_bfloat16* wu_sc,
    const float* h_g_row, const float* h_u_row, float* mid_out,
    uint32_t inter, uint32_t D, cudaStream_t stream)
{
    if (inter == 0u || D == 0u) return;
    k_hy41_dfly_lc_e_add_swiglu_fp8<<<(inter + 3u) / 4u, 128, 0, stream>>>(
        e_norm, wg_fp8, wg_sc, wu_fp8, wu_sc, h_g_row, h_u_row, mid_out, inter, D);
}

inline void launch_hy41_dfly_lc_h_proj_bf16(
    const float* h_norm, const __nv_bfloat16* w_gate, const __nv_bfloat16* w_up,
    float* h_g_out, float* h_u_out, uint32_t W, uint32_t inter, uint32_t D, cudaStream_t stream)
{
    if (W == 0u || inter == 0u || D == 0u) return;
    k_hy41_dfly_lc_h_proj_bf16<<<(inter + 3u) / 4u, 128, 0, stream>>>(
        h_norm, w_gate, w_up, h_g_out, h_u_out, W, inter, D);
}

inline void launch_hy41_dfly_lc_e_add_swiglu_bf16(
    const float* e_norm, const __nv_bfloat16* w_gate, const __nv_bfloat16* w_up,
    const float* h_g_row, const float* h_u_row, float* mid_out,
    uint32_t inter, uint32_t D, cudaStream_t stream)
{
    if (inter == 0u || D == 0u) return;
    k_hy41_dfly_lc_e_add_swiglu_bf16<<<(inter + 3u) / 4u, 128, 0, stream>>>(
        e_norm, w_gate, w_up, h_g_row, h_u_row, mid_out, inter, D);
}

inline void launch_hy41_dfly_lc_pruned_argmax_bf16(
    const float* feat, const __nv_bfloat16* w_out, const float* row_l2,
    const float* base_logits, const float* slot_scale,
    float* d_bound, float* d_cta_val, int32_t* d_cta_idx,
    uint64_t* out_pair_u64, int32_t* d_prev_id, int32_t* d_draft_slot,
    uint32_t v_loc, uint32_t lc_rank, uint32_t slot_idx, float scale_fallback,
    uint32_t tp_rank, uint32_t tp_ws, cudaStream_t stream)
{
    if (v_loc == 0u || lc_rank == 0u) return;
    constexpr uint32_t kScanCtas = 256u;
    k_hy41_dfly_lc_bound_bf16<<<1, 256, 0, stream>>>(
        feat, w_out, base_logits, slot_scale, d_bound, v_loc, lc_rank, slot_idx, scale_fallback);
    k_hy41_dfly_lc_pruned_scan_bf16<<<kScanCtas, 256, 0, stream>>>(
        feat, w_out, row_l2, base_logits, d_bound, d_cta_val, d_cta_idx, v_loc, lc_rank);
    k_hy41_dfly_lc_final_argmax<<<1, 256, 0, stream>>>(
        d_cta_val, d_cta_idx, kScanCtas, tp_rank, tp_ws, out_pair_u64, d_prev_id, d_draft_slot);
}

} // namespace bloodengine::spark::hy41
