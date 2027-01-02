/*
 * spark_mtp_proxy_tree.cuh — Clean-room, standalone, zero-spill NVIDIA Blackwell / DGX Spark
 *                            Native MTP Acceleration Suite:
 *   1. `BeMtpProxy2Head`: Load-time 2-bit per-group Lloyd-Max + least-squares LM-head proxy
 *      (~143 MB for V=248,320, D=2,048) with 2-launch zero-sync strict-PDL exact top-K rescore
 *      across BF16, F16, F32, Affine (4/6/8-bit), MXFP8, and GGUF (Q8_0/Q6_K/Q4_K/Q4_0).
 *   2. `BeAdaptiveSpecController`: Rule-0 uncapped request-local adaptive draft depth & Y-Tree
 *      branching controller (bundle hints seed only, rolling AR calibration + context refresh,
 *      vocab-scaled GPU confidence-abort threshold, load-time CostPrior seeding).
 *   3. `PromptLookupRing`: 32K trailing ring 4/8/16-gram verbatim tail copy extension with
 *      neural-confidence merge protection and explicit non-empty prompt gating.
 *   4. `BeYTreePlan` + Single-Forward Parallel / Y-Tree GPU Verifier Kernels:
 *      - `k_q4_tree_rope_rows_pdl`
 *      - `k_q4_tree_qsa_sdpa_fp8_pdl` / `k_q4_tree_qsa_sdpa_bf16_pdl` (exact AR warp-order
 *        ancestor-mask QSA SDPA + fused sigmoid gate -> 0-ULP parity with Pure AR!)
 *      - `k_q4_tree_gdn_branch_step_pdl` + `k_q4_tree_gdn_commit_pdl` (exact branching GDN
 *        state snapshots across up to 4 fork points -> 0-ULP parity, zero target replay!)
 *      - `k_q4_tree_kv_gather_pdl` (in-place winning-path KV compaction -> zero target replay!)
 *      - Exact Greedy (T=0) and Deterministic Fixed-Seed Sampled (T>0 Gumbel-Max + Rejection)
 *        tree path verification!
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
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                                  \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
    } while (0)
#define BE_PDL_TAIL()                                                   \
    do {                                                                \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define BE_PDL_ENTRY() do {} while (0)
#define BE_PDL_TAIL()  do {} while (0)
#endif
#endif

namespace bloodengine::spark::mtp {

/* ============================================================================
 * 0. Strict-PDL Launcher & Low-Level Zero-Spill Device Primitives
 * ============================================================================ */

template <typename Kernel, typename... Args>
inline cudaError_t mtp_launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    bool enable_pdl,
    Kernel kernel,
    Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    if (enable_pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1u;
    }
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

namespace detail {

/* 4-level unit-RMS symmetric Gaussian Lloyd-Max centroids & threshold */
static constexpr float kLmC0     = -1.5104176f;
static constexpr float kLmC1     = -0.4527800f;
static constexpr float kLmC2     =  0.4527800f;
static constexpr float kLmC3     =  1.5104176f;
static constexpr float kLmThresh =  0.9815988f; /* 0.5 * (0.4527800 + 1.5104176) */

static __device__ __forceinline__ float decode_lm2_f32(uint32_t q) {
    const float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? kLmC2 : kLmC3;
    return ((q & 2u) != 0u) ? mag : -mag;
}

static __device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ uint32_t warp_or_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v |= __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}

static __device__ __forceinline__ float sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

static __device__ __forceinline__ uint4 ld_noalloc_u4(const uint4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint2 ld_noalloc_u2(const uint2* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint2 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
        : "=r"(out.x), "=r"(out.y) : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint32_t ld_noalloc_u32(const uint32_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint16_t ld_noalloc_u16(const uint16_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t out;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2 = 0u;
    const uint16_t b16 = static_cast<uint16_t>(raw);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b16));
    __half2 hh;
    memcpy(&hh, &h2, sizeof(uint32_t));
    return __low2float(hh);
#else
    __nv_fp8_e4m3 q;
    memcpy(&q, &raw, 1u);
    return static_cast<float>(q);
#endif
}

static __device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2 = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    __half2 hh;
    memcpy(&hh, &h2, sizeof(uint32_t));
    return __half22float2(hh);
#else
    return make_float2(
        fp8_e4m3_to_f32(static_cast<uint8_t>(raw2 & 0xFFu)),
        fp8_e4m3_to_f32(static_cast<uint8_t>(raw2 >> 8u)));
#endif
}

static __device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7FC00000u);
    if (e == 0u)   return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23u);
}

static __device__ __forceinline__ float half_bits_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

/* Zero-stack-frame sincosf (matches spark_qwen4.cuh 0-ULP exact!) */
static __device__ __forceinline__ void sincosf_zerostack(float theta, float* sp, float* cp) {
    if (fabsf(theta) < 48039.0f) {
        sincosf(theta, sp, cp);
        return;
    }
    if (!isfinite(theta)) {
        const float qnan = __uint_as_float(0x7FC00000u);
        *sp = qnan;
        *cp = qnan;
        return;
    }
    const double td = static_cast<double>(theta);
    const double q  = nearbyint(td * 0.15915494309189533577);
    const float  r  = static_cast<float>(td - q * 6.28318530717958647692);
    __sincosf(r, sp, cp);
}

/* In-SMEM 512-element bitonic sort descending by (val, -id) using 256 threads/CTA, 0 stack/spills */
static __device__ __forceinline__ void bitonic_sort_512_desc(
    float* s_val, int32_t* s_idx, uint32_t tid)
{
    for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t lo = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
            const uint32_t hi = lo + j;
            const bool desc = ((lo & k) == 0u);
            const float   va = s_val[lo];
            const float   vb = s_val[hi];
            const int32_t ia = s_idx[lo];
            const int32_t ib = s_idx[hi];
            const bool a_better = topk_better(va, ia, vb, ib);
            if (desc ? (!a_better) : a_better) {
                s_val[lo] = vb; s_idx[lo] = ib;
                s_val[hi] = va; s_idx[hi] = ia;
            }
            __syncthreads();
        }
    }
}

/* Unpack 4 packed 2-bit Lloyd-Max codes in `b` -> signed int8x4 {-10, -3, +3, +10}
 * (ratio 10/3 = 3.3333 vs exact Gaussian Lloyd-Max 1.5104176/0.4527800 = 3.335875, 0.076% err)
 * using 1 single hardware `prmt.b32` + `__dp4a`! */
static __device__ __forceinline__ int32_t dp4a_q2_byte(uint32_t b, int32_t xq8_4, int32_t acc) {
    const uint32_t t   = (b | (b << 4u)) & 0x0F0Fu;
    const uint32_t sel = (t | (t << 2u)) & 0x3333u;
    const uint32_t w4  = __byte_perm(0x0A03FDF6u, 0u, sel);
    return __dp4a(static_cast<int32_t>(w4), xq8_4, acc);
}

/* Pack 4 consecutive 2-bit weights (1 byte) dot float4 (generic fallback) */
static __device__ __forceinline__ float dot4_q2_byte(uint32_t b, float4 xv, float acc) {
    acc = fmaf(decode_lm2_f32( b        & 3u), xv.x, acc);
    acc = fmaf(decode_lm2_f32((b >> 2u) & 3u), xv.y, acc);
    acc = fmaf(decode_lm2_f32((b >> 4u) & 3u), xv.z, acc);
    acc = fmaf(decode_lm2_f32((b >> 6u) & 3u), xv.w, acc);
    return acc;
}

/* GGUF packed block structs (exact byte layout matching spark_engine_kernels.cuh) */
struct Proxy2GgufQ40 { uint16_t d; uint8_t qs[16]; };
struct Proxy2GgufQ80 { uint16_t d; int8_t  qs[32]; };
struct Proxy2GgufQ4K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct Proxy2GgufQ6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };

} // namespace detail

/* ============================================================================
 * 1. BeMtpProxy2Head — 2-Bit Exact-Rescore Proxy Draft Head
 * ============================================================================ */

enum Proxy2TargetKind : uint32_t {
    PROXY2_TARGET_NONE      = 0u,
    PROXY2_TARGET_BF16      = 1u,
    PROXY2_TARGET_F16       = 2u,
    PROXY2_TARGET_F32       = 3u,
    PROXY2_TARGET_AFFINE    = 4u, /* bits=4/6/8, gs=32/64/128, BF16 scales/biases */
    PROXY2_TARGET_MXFP8     = 5u, /* F8_E4M3 bytes + UE8M0 block-32 scales */
    PROXY2_TARGET_GGUF_Q8_0 = 6u,
    PROXY2_TARGET_GGUF_Q6_K = 7u,
    PROXY2_TARGET_GGUF_Q4_K = 8u,
    PROXY2_TARGET_GGUF_Q4_0 = 9u,
    PROXY2_TARGET_NVFP4     = 10u, /* FP4 E2M1 nibbles + E4M3 block-16 scales + tensor_scale */
    PROXY2_TARGET_JANGH2    = 11u, /* 2-bit Hadamard Lloyd-Max + FP16 per-row scale */
};

struct Proxy2TargetDesc {
    uint32_t             kind = PROXY2_TARGET_NONE;
    const void*          d_w  = nullptr;
    const void*          d_s  = nullptr; /* BF16* (Affine), uint8_t* (MXFP8/NVFP4), __half* (JANGH2) */
    const void*          d_b  = nullptr; /* BF16* (Affine) */
    uint32_t             V    = 0u;
    uint32_t             K    = 0u;
    uint32_t             bits = 0u;
    uint32_t             gs   = 0u;
    uint32_t             wpr  = 0u;
    float                tensor_scale  = 1.0f;
    float                output_mult   = 1.0f;
    float                final_softcap = 0.0f;
};

/* Device output written by Launch 2 (`k_mtp_proxy2_rescore_pdl`) */
struct __align__(16) BeMtpProxy2Out {
    int32_t  top_ids[4];     /* Exact top-1, top-2, top-3, top-4 token IDs */
    float    top_logits[4];  /* Exact target logits for top-1..4 */
    float    top1_conf;      /* Local softmax probability of top-1 over rescored top-K_cand */
    float    margin;         /* Exact logit gap: top_logits[0] - top_logits[1] */
    uint32_t should_abort;   /* 1 iff top1_conf < conf_thresh (GPU-side confidence abort!) */
    uint32_t pad;
};

namespace detail {

/* Decode ONE weight element `W[row, col]` from any supported target LM-head format. */
static __device__ __forceinline__ float proxy2_target_elem_f32(
    const Proxy2TargetDesc& t, uint32_t row, uint32_t col)
{
    if (col >= t.K) return 0.0f;
    switch (t.kind) {
        case PROXY2_TARGET_BF16: {
            const uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(t.d_w) +
                                     static_cast<size_t>(row) * t.K + col);
            return __uint_as_float(static_cast<uint32_t>(b) << 16u);
        }
        case PROXY2_TARGET_F16: {
            const uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(t.d_w) +
                                     static_cast<size_t>(row) * t.K + col);
            return half_bits_to_f32(b);
        }
        case PROXY2_TARGET_F32: {
            return __ldg(reinterpret_cast<const float*>(t.d_w) +
                         static_cast<size_t>(row) * t.K + col);
        }
        case PROXY2_TARGET_AFFINE: {
            const uint32_t gpr = t.K / t.gs;
            const uint32_t grp = col / t.gs;
            const size_t sg = static_cast<size_t>(row) * gpr + grp;
            const float sc = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(t.d_s) + sg));
            const float bi = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(t.d_b) + sg));
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(t.d_w) + static_cast<size_t>(row) * t.wpr;
            const uint32_t bit = col * t.bits;
            const uint32_t wi  = bit >> 5u;
            const uint32_t sh  = bit & 31u;
            uint32_t q = __ldg(&wp[wi]) >> sh;
            if (sh + t.bits > 32u) q |= __ldg(&wp[wi + 1u]) << (32u - sh);
            const uint32_t mask = (t.bits >= 32u) ? 0xFFFFFFFFu : ((1u << t.bits) - 1u);
            return fmaf(static_cast<float>(q & mask), sc, bi);
        }
        case PROXY2_TARGET_MXFP8: {
            const uint32_t gpr = t.K >> 5u;
            const uint8_t wb = __ldg(reinterpret_cast<const uint8_t*>(t.d_w) +
                                     static_cast<size_t>(row) * t.K + col);
            const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(t.d_s) +
                                     static_cast<size_t>(row) * gpr + (col >> 5u));
            return fp8_e4m3_to_f32(wb) * ue8m0_to_f32(sb);
        }
        case PROXY2_TARGET_GGUF_Q8_0: {
            const uint32_t bpr = t.K >> 5u;
            const Proxy2GgufQ80* blk = reinterpret_cast<const Proxy2GgufQ80*>(t.d_w) +
                                       static_cast<size_t>(row) * bpr + (col >> 5u);
            return static_cast<float>(__ldg(&blk->qs[col & 31u])) * half_bits_to_f32(__ldg(&blk->d));
        }
        case PROXY2_TARGET_GGUF_Q4_0: {
            const uint32_t bpr = t.K >> 5u;
            const Proxy2GgufQ40* blk = reinterpret_cast<const Proxy2GgufQ40*>(t.d_w) +
                                       static_cast<size_t>(row) * bpr + (col >> 5u);
            const uint32_t in_b = col & 31u;
            const uint8_t byte  = __ldg(&blk->qs[in_b & 15u]);
            const int q = (in_b < 16u) ? (static_cast<int>(byte & 15u) - 8)
                                       : (static_cast<int>(byte >> 4u) - 8);
            return static_cast<float>(q) * half_bits_to_f32(__ldg(&blk->d));
        }
        case PROXY2_TARGET_GGUF_Q4_K: {
            const uint32_t bpr = t.K >> 8u;
            const Proxy2GgufQ4K* blk = reinterpret_cast<const Proxy2GgufQ4K*>(t.d_w) +
                                       static_cast<size_t>(row) * bpr + (col >> 8u);
            const uint32_t in_b = col & 255u;
            const uint32_t grp  = in_b >> 6u;
            const uint32_t hi32 = (in_b >> 5u) & 1u;
            const uint32_t l    = in_b & 31u;
            const uint32_t is   = grp * 2u + hi32;
            const uint8_t* sc   = blk->scales;
            uint8_t sv, mv;
            if (is < 4u) {
                sv = __ldg(&sc[is]) & 63u;
                mv = __ldg(&sc[is + 4u]) & 63u;
            } else {
                sv = (__ldg(&sc[is + 4u]) & 15u) | ((__ldg(&sc[is - 4u]) >> 6u) << 4u);
                mv = (__ldg(&sc[is + 4u]) >> 4u) | ((__ldg(&sc[is]) >> 6u) << 4u);
            }
            const uint8_t qb = __ldg(&blk->qs[grp * 32u + l]);
            const uint32_t q = hi32 ? (qb >> 4u) : (qb & 15u);
            const float d    = half_bits_to_f32(__ldg(&blk->d));
            const float dmin = half_bits_to_f32(__ldg(&blk->dmin));
            return d * static_cast<float>(sv) * static_cast<float>(q) - dmin * static_cast<float>(mv);
        }
        case PROXY2_TARGET_GGUF_Q6_K: {
            const uint32_t bpr = t.K >> 8u;
            const Proxy2GgufQ6K* blk = reinterpret_cast<const Proxy2GgufQ6K*>(t.d_w) +
                                       static_cast<size_t>(row) * bpr + (col >> 8u);
            const uint32_t in_b = col & 255u;
            const uint32_t h    = in_b >> 7u;
            const uint32_t q_id = (in_b >> 5u) & 3u; /* 0..3 -> 0,32,64,96 */
            const uint32_t l    = in_b & 31u;
            const uint32_t is   = (l >> 4u) + q_id * 2u;
            const uint8_t  qlv  = __ldg(&blk->ql[h * 64u + (q_id & 1u) * 32u + l]);
            const uint8_t  qhv  = __ldg(&blk->qh[h * 32u + l]);
            const uint32_t low4 = (q_id < 2u) ? (qlv & 15u) : (qlv >> 4u);
            const uint32_t hi2  = (qhv >> (q_id * 2u)) & 3u;
            const int q = static_cast<int>(low4 | (hi2 << 4u)) - 32;
            const float d = half_bits_to_f32(__ldg(&blk->d));
            const int8_t scv = __ldg(&blk->scales[h * 8u + is]);
            return d * static_cast<float>(scv) * static_cast<float>(q);
        }
        case PROXY2_TARGET_NVFP4: {
            const uint32_t bpr = t.K >> 1u;
            const uint32_t gpr = t.K >> 4u;
            const uint8_t  pb  = __ldg(reinterpret_cast<const uint8_t*>(t.d_w) +
                                       static_cast<size_t>(row) * bpr + (col >> 1u));
            const uint32_t nib = (col & 1u) ? (pb >> 4u) : (pb & 15u);
            const uint32_t mag = nib & 7u;
            float v = 0.0f;
            if (mag == 1u) v = 0.5f;
            else if (mag == 2u) v = 1.0f;
            else if (mag == 3u) v = 1.5f;
            else if (mag == 4u) v = 2.0f;
            else if (mag == 5u) v = 3.0f;
            else if (mag == 6u) v = 4.0f;
            else if (mag == 7u) v = 6.0f;
            if (nib & 8u) v = -v;
            const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(t.d_s) +
                                     static_cast<size_t>(row) * gpr + (col >> 4u));
            return v * fp8_e4m3_to_f32(sb) * t.tensor_scale;
        }
        case PROXY2_TARGET_JANGH2: {
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(t.d_w) + static_cast<size_t>(row) * t.wpr;
            const uint32_t  q  = (__ldg(&wp[col >> 4u]) >> ((col & 15u) * 2u)) & 3u;
            const float mag    = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
            const float rsc    = __half2float(__ldg(reinterpret_cast<const __half*>(t.d_s) + row));
            return (((q & 2u) != 0u) ? mag : -mag) * rsc;
        }
        default:
            return 0.0f;
    }
}

/* Warp-cooperative BIT-EXACT dot product of target LM-head row `row` with `x[0..K-1]`
 * (exact operation order matching spark_engine_kernels.cuh across all 9 formats!). */
static __device__ __forceinline__ float proxy2_exact_row_dot_warp(
    const Proxy2TargetDesc& t,
    const float* __restrict__ x,
    uint32_t row,
    uint32_t lane)
{
    float acc = 0.0f;
    if (t.kind == PROXY2_TARGET_BF16 && (t.K & 3u) == 0u &&
        ((reinterpret_cast<uintptr_t>(t.d_w) & 7ull) == 0ull) &&
        ((reinterpret_cast<uintptr_t>(x) & 15ull) == 0ull)) {
        const uint2* wr2 = reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(t.d_w) + static_cast<size_t>(row) * t.K);
        const float4* xr4 = reinterpret_cast<const float4*>(x);
        const uint32_t g4 = t.K >> 2u;
        for (uint32_t i = lane; i < g4; i += 32u) {
            const uint2  qw = __ldg(wr2 + i);
            const float4 xv = __ldg(xr4 + i);
            acc = fmaf(__uint_as_float(qw.x << 16u),        xv.x, acc);
            acc = fmaf(__uint_as_float(qw.x & 0xFFFF0000u), xv.y, acc);
            acc = fmaf(__uint_as_float(qw.y << 16u),        xv.z, acc);
            acc = fmaf(__uint_as_float(qw.y & 0xFFFF0000u), xv.w, acc);
        }
    } else if (t.kind == PROXY2_TARGET_GGUF_Q8_0) {
        const uint32_t bpr = t.K >> 5u;
        const Proxy2GgufQ80* br = reinterpret_cast<const Proxy2GgufQ80*>(t.d_w) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            const float sc = half_bits_to_f32(__ldg(&br[b].d));
            acc = fmaf(static_cast<float>(__ldg(&br[b].qs[lane])) * sc, __ldg(&x[b * 32u + lane]), acc);
        }
    } else if (t.kind == PROXY2_TARGET_GGUF_Q4_0) {
        const uint32_t bpr = t.K >> 5u;
        const Proxy2GgufQ40* br = reinterpret_cast<const Proxy2GgufQ40*>(t.d_w) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            const float sc = half_bits_to_f32(__ldg(&br[b].d));
            const uint8_t byte = __ldg(&br[b].qs[lane & 15u]);
            const int q = (lane < 16u) ? (static_cast<int>(byte & 15u) - 8)
                                       : (static_cast<int>(byte >> 4u) - 8);
            acc = fmaf(static_cast<float>(q) * sc, __ldg(&x[b * 32u + lane]), acc);
        }
    } else if (t.kind == PROXY2_TARGET_GGUF_Q4_K) {
        const uint32_t bpr = t.K >> 8u;
        const Proxy2GgufQ4K* br = reinterpret_cast<const Proxy2GgufQ4K*>(t.d_w) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            const float d    = half_bits_to_f32(__ldg(&br[b].d));
            const float dmin = half_bits_to_f32(__ldg(&br[b].dmin));
            const uint8_t* sc = br[b].scales;
            const uint8_t* qs = br[b].qs;
            #pragma unroll
            for (uint32_t grp = 0u; grp < 4u; ++grp) {
                const uint32_t is0 = grp * 2u, is1 = is0 + 1u;
                uint8_t s0, m0, s1, m1;
                if (is0 < 4u) { s0 = __ldg(&sc[is0]) & 63u; m0 = __ldg(&sc[is0 + 4u]) & 63u; }
                else {
                    s0 = (__ldg(&sc[is0 + 4u]) & 15u) | ((__ldg(&sc[is0 - 4u]) >> 6u) << 4u);
                    m0 = (__ldg(&sc[is0 + 4u]) >> 4u) | ((__ldg(&sc[is0]) >> 6u) << 4u);
                }
                if (is1 < 4u) { s1 = __ldg(&sc[is1]) & 63u; m1 = __ldg(&sc[is1 + 4u]) & 63u; }
                else {
                    s1 = (__ldg(&sc[is1 + 4u]) & 15u) | ((__ldg(&sc[is1 - 4u]) >> 6u) << 4u);
                    m1 = (__ldg(&sc[is1 + 4u]) >> 4u) | ((__ldg(&sc[is1]) >> 6u) << 4u);
                }
                const uint8_t qb = __ldg(&qs[grp * 32u + lane]);
                const float w0 = d * static_cast<float>(s0) * static_cast<float>(qb & 15u) - dmin * static_cast<float>(m0);
                const float w1 = d * static_cast<float>(s1) * static_cast<float>(qb >> 4u)  - dmin * static_cast<float>(m1);
                acc = fmaf(w0, __ldg(&x[b * 256u + grp * 64u + lane]), acc);
                acc = fmaf(w1, __ldg(&x[b * 256u + grp * 64u + 32u + lane]), acc);
            }
        }
    } else if (t.kind == PROXY2_TARGET_GGUF_Q6_K) {
        const uint32_t bpr = t.K >> 8u;
        const Proxy2GgufQ6K* br = reinterpret_cast<const Proxy2GgufQ6K*>(t.d_w) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            const float d = half_bits_to_f32(__ldg(&br[b].d));
            const uint8_t* ql = br[b].ql;
            const uint8_t* qh = br[b].qh;
            const int8_t*  sc = br[b].scales;
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint8_t* qlh = ql + h * 64u;
                const uint8_t* qhh = qh + h * 32u;
                const int8_t*  sch = sc + h * 8u;
                const uint32_t is  = lane >> 4u;
                const uint8_t  qhb = __ldg(&qhh[lane]);
                const uint8_t  ql0 = __ldg(&qlh[lane]);
                const uint8_t  ql1 = __ldg(&qlh[lane + 32u]);
                const int q1 = static_cast<int>((ql0 & 15u) | (((qhb >> 0u) & 3u) << 4u)) - 32;
                const int q2 = static_cast<int>((ql1 & 15u) | (((qhb >> 2u) & 3u) << 4u)) - 32;
                const int q3 = static_cast<int>((ql0 >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32;
                const int q4 = static_cast<int>((ql1 >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32;
                const uint32_t base = b * 256u + h * 128u + lane;
                acc = fmaf(d * static_cast<float>(__ldg(&sch[is + 0u])) * static_cast<float>(q1), __ldg(&x[base +  0u]), acc);
                acc = fmaf(d * static_cast<float>(__ldg(&sch[is + 2u])) * static_cast<float>(q2), __ldg(&x[base + 32u]), acc);
                acc = fmaf(d * static_cast<float>(__ldg(&sch[is + 4u])) * static_cast<float>(q3), __ldg(&x[base + 64u]), acc);
                acc = fmaf(d * static_cast<float>(__ldg(&sch[is + 6u])) * static_cast<float>(q4), __ldg(&x[base + 96u]), acc);
            }
        }
    } else if (t.kind == PROXY2_TARGET_AFFINE && t.bits == 8u && (t.K & 15u) == 0u &&
               (t.gs & 15u) == 0u && ((reinterpret_cast<uintptr_t>(x) & 15ull) == 0ull)) {
        const uint32_t gpr = t.K / t.gs;
        const uint32_t u4_per_row = t.wpr >> 2u;
        const uint4* w4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint32_t*>(t.d_w) + static_cast<size_t>(row) * t.wpr);
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(t.d_s) + static_cast<size_t>(row) * gpr;
        const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(t.d_b) + static_cast<size_t>(row) * gpr;
        const float4* xr4 = reinterpret_cast<const float4*>(x);
        for (uint32_t q = lane; q < u4_per_row; q += 32u) {
            const uint4 wv = __ldg(w4 + q);
            const uint32_t c0 = q << 4u;
            const uint32_t g  = c0 / t.gs;
            const float sc = __bfloat162float(__ldg(&sr[g]));
            const float bi = __bfloat162float(__ldg(&br[g]));
            const float4 x0 = __ldg(xr4 + (q << 2u) + 0u);
            const float4 x1 = __ldg(xr4 + (q << 2u) + 1u);
            const float4 x2 = __ldg(xr4 + (q << 2u) + 2u);
            const float4 x3 = __ldg(xr4 + (q << 2u) + 3u);
            float ga = 0.0f;
            ga = fmaf(static_cast<float>( wv.x         & 0xFFu), x0.x, ga);
            ga = fmaf(static_cast<float>((wv.x >>  8u) & 0xFFu), x0.y, ga);
            ga = fmaf(static_cast<float>((wv.x >> 16u) & 0xFFu), x0.z, ga);
            ga = fmaf(static_cast<float>((wv.x >> 24u) & 0xFFu), x0.w, ga);
            ga = fmaf(static_cast<float>( wv.y         & 0xFFu), x1.x, ga);
            ga = fmaf(static_cast<float>((wv.y >>  8u) & 0xFFu), x1.y, ga);
            ga = fmaf(static_cast<float>((wv.y >> 16u) & 0xFFu), x1.z, ga);
            ga = fmaf(static_cast<float>((wv.y >> 24u) & 0xFFu), x1.w, ga);
            ga = fmaf(static_cast<float>( wv.z         & 0xFFu), x2.x, ga);
            ga = fmaf(static_cast<float>((wv.z >>  8u) & 0xFFu), x2.y, ga);
            ga = fmaf(static_cast<float>((wv.z >> 16u) & 0xFFu), x2.z, ga);
            ga = fmaf(static_cast<float>((wv.z >> 24u) & 0xFFu), x2.w, ga);
            ga = fmaf(static_cast<float>( wv.w         & 0xFFu), x3.x, ga);
            ga = fmaf(static_cast<float>((wv.w >>  8u) & 0xFFu), x3.y, ga);
            ga = fmaf(static_cast<float>((wv.w >> 16u) & 0xFFu), x3.z, ga);
            ga = fmaf(static_cast<float>((wv.w >> 24u) & 0xFFu), x3.w, ga);
            const float sx = ((x0.x + x0.y) + (x0.z + x0.w))
                           + ((x1.x + x1.y) + (x1.z + x1.w))
                           + ((x2.x + x2.y) + (x2.z + x2.w))
                           + ((x3.x + x3.y) + (x3.z + x3.w));
            acc = fmaf(ga, sc, fmaf(sx, bi, acc));
        }
    } else if (t.kind == PROXY2_TARGET_AFFINE && t.bits == 4u && (t.K & 7u) == 0u &&
               (t.gs & 7u) == 0u && ((reinterpret_cast<uintptr_t>(x) & 15ull) == 0ull)) {
        const uint32_t gpr = t.K / t.gs;
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(t.d_w) + static_cast<size_t>(row) * t.wpr;
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(t.d_s) + static_cast<size_t>(row) * gpr;
        const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(t.d_b) + static_cast<size_t>(row) * gpr;
        const float4* xr4 = reinterpret_cast<const float4*>(x);
        for (uint32_t w = lane; w < t.wpr; w += 32u) {
            const uint32_t q = __ldg(&wp[w]);
            const uint32_t c0 = w << 3u;
            const uint32_t g  = c0 / t.gs;
            const float sc = __bfloat162float(__ldg(&sr[g]));
            const float bi = __bfloat162float(__ldg(&br[g]));
            const float4 x0 = __ldg(xr4 + (w << 1u) + 0u);
            const float4 x1 = __ldg(xr4 + (w << 1u) + 1u);
            float ga = 0.0f;
            ga = fmaf(static_cast<float>( q         & 15u), x0.x, ga);
            ga = fmaf(static_cast<float>((q >>  4u) & 15u), x0.y, ga);
            ga = fmaf(static_cast<float>((q >>  8u) & 15u), x0.z, ga);
            ga = fmaf(static_cast<float>((q >> 12u) & 15u), x0.w, ga);
            ga = fmaf(static_cast<float>((q >> 16u) & 15u), x1.x, ga);
            ga = fmaf(static_cast<float>((q >> 20u) & 15u), x1.y, ga);
            ga = fmaf(static_cast<float>((q >> 24u) & 15u), x1.z, ga);
            ga = fmaf(static_cast<float>((q >> 28u) & 15u), x1.w, ga);
            const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
            acc = fmaf(ga, sc, fmaf(sx, bi, acc));
        }
    } else if (t.kind == PROXY2_TARGET_MXFP8) {
        const uint32_t gpr = t.K >> 5u;
        const uint8_t* wr = reinterpret_cast<const uint8_t*>(t.d_w) + static_cast<size_t>(row) * t.K;
        const uint8_t* sr = reinterpret_cast<const uint8_t*>(t.d_s) + static_cast<size_t>(row) * gpr;
        for (uint32_t g = 0u; g < gpr; ++g) {
            const float sc = ue8m0_to_f32(__ldg(&sr[g]));
            const float wv = fp8_e4m3_to_f32(__ldg(&wr[g * 32u + lane])) * sc;
            acc = fmaf(wv, __ldg(&x[g * 32u + lane]), acc);
        }
    } else {
        /* BF16 odd-K, F16, F32, and Affine 4/6/8-bit */
        for (uint32_t c = lane; c < t.K; c += 32u) {
            acc = fmaf(proxy2_target_elem_f32(t, row, c), __ldg(&x[c]), acc);
        }
    }

    float s = warp_sum_f32(acc);
    if (t.output_mult != 1.0f) s *= t.output_mult;
    if (t.final_softcap > 0.0f) s = tanhf(s / t.final_softcap) * t.final_softcap;
    return s;
}

} // namespace detail

/* Load-time GPU Proxy Builder: 2-iteration warp-cooperative Lloyd-Max + exact least-squares scale.
 *   - Supports gs = 64 (default, ~143.0 MB for 248,320 x 2,048) and gs = 32.
 *   - Zero local memory, zero stack frame, zero spills, strict single-exit PDL.
 * Grid: [ceil(V / 8)], Block: 256 (8 warps = 8 vocab rows/CTA). */
__global__ __launch_bounds__(256, 4) void k_mtp_proxy2_build_pdl(
    const __grid_constant__ Proxy2TargetDesc target,
    uint32_t* __restrict__ d_q2, /* [V, n_groups * (gs / 16)] */
    __half*   __restrict__ d_sc, /* [V, n_groups] */
    uint32_t proxy_gs,           /* 64 or 32 */
    uint32_t n_groups)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < target.V && (proxy_gs == 64u || proxy_gs == 32u)) {
        const uint32_t words_per_grp = proxy_gs >> 4u; /* 4 for gs=64, 2 for gs=32 */
        uint32_t* q_row = d_q2 + static_cast<size_t>(row) * n_groups * words_per_grp;
        __half*   s_row = d_sc + static_cast<size_t>(row) * n_groups;

        for (uint32_t g = 0u; g < n_groups; ++g) {
            const uint32_t c0 = g * proxy_gs + lane;
            const float w0 = detail::proxy2_target_elem_f32(target, row, c0);
            const float w1 = (proxy_gs == 64u)
                ? detail::proxy2_target_elem_f32(target, row, c0 + 32u)
                : 0.0f;

            const float sum_sq = detail::warp_sum_f32(fmaf(w0, w0, w1 * w1));
            float s = sqrtf(sum_sq / static_cast<float>(proxy_gs));

            uint32_t q0 = 1u;
            uint32_t q1 = 1u;
            if (s > 1e-12f) {
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const float th = detail::kLmThresh * s;
                    q0 = (w0 < 0.0f) ? ((w0 < -th) ? 0u : 1u) : ((w0 > th) ? 3u : 2u);
                    if (proxy_gs == 64u) {
                        q1 = (w1 < 0.0f) ? ((w1 < -th) ? 0u : 1u) : ((w1 > th) ? 3u : 2u);
                    }
                    const float f0 = detail::decode_lm2_f32(q0);
                    const float f1 = (proxy_gs == 64u) ? detail::decode_lm2_f32(q1) : 0.0f;
                    const float num = detail::warp_sum_f32(fmaf(w0, f0, w1 * f1));
                    const float den = detail::warp_sum_f32(fmaf(f0, f0, f1 * f1));
                    s = (den > 1e-12f && num > 0.0f) ? (num / den) : 0.0f;
                }
                const __half sh = __float2half_rn(s);
                const float  sq = __half2float(sh);
                const float  th = detail::kLmThresh * sq;
                q0 = (w0 < 0.0f) ? ((w0 < -th) ? 0u : 1u) : ((w0 > th) ? 3u : 2u);
                if (proxy_gs == 64u) {
                    q1 = (w1 < 0.0f) ? ((w1 < -th) ? 0u : 1u) : ((w1 > th) ? 3u : 2u);
                }
                if (lane == 0u) s_row[g] = sh;
            } else {
                if (lane == 0u) s_row[g] = __float2half_rn(0.0f);
            }

            const uint32_t w0_pack = detail::warp_or_u32((lane < 16u) ? (q0 << (lane << 1u)) : 0u);
            const uint32_t w1_pack = detail::warp_or_u32((lane >= 16u) ? (q0 << ((lane - 16u) << 1u)) : 0u);
            if (proxy_gs == 64u) {
                const uint32_t w2_pack = detail::warp_or_u32((lane < 16u) ? (q1 << (lane << 1u)) : 0u);
                const uint32_t w3_pack = detail::warp_or_u32((lane >= 16u) ? (q1 << ((lane - 16u) << 1u)) : 0u);
                if (lane == 0u) {
                    reinterpret_cast<uint4*>(q_row)[g] = make_uint4(w0_pack, w1_pack, w2_pack, w3_pack);
                }
            } else {
                if (lane == 0u) {
                    reinterpret_cast<uint2*>(q_row)[g] = make_uint2(w0_pack, w1_pack);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Launch 1 (`k_mtp_proxy2_score_pdl`):
 *   - Streams 2-bit proxy via non-volatile 128-bit `ld.global.nc.L1::no_allocate.v4.u32`
 *     with `#pragma unroll 4` (4 concurrent rows in flight on D<=2048 gs=64 fast path,
 *     zero-bank-conflict `LDS.128` SMEM `s_x4[16][32]`!).
 *   - Maintains top-4 candidates per warp in registers -> reduces to top-`K_blk=4` per CTA
 *     across `G = 128` CTAs -> writes `512` survivors (`<= 512`) to scratch with ZERO atomics!
 *   - Strict single-exit PDL, 0 register spills, 0 stack frame, CUDA-Graph safe!
 * Grid: [128], Block: 256 (8 warps/CTA). */
static constexpr uint32_t kProxy2ScoreBlocks   = 128u;
static constexpr uint32_t kProxy2BlockTopK     = 4u;
static constexpr uint32_t kProxy2MaxSurvivors  = kProxy2ScoreBlocks * kProxy2BlockTopK; /* 512 */

__global__ __launch_bounds__(256, 4) void k_mtp_proxy2_score_pdl(
    const uint32_t* __restrict__ d_q2,     /* [V, n_groups * (gs / 16)] */
    const __half*   __restrict__ d_sc,     /* [V, n_groups] */
    const float*    __restrict__ d_x,      /* [K] */
    float*          __restrict__ d_surv_v, /* [512] */
    int32_t*        __restrict__ d_surv_i, /* [512] */
    uint32_t V,
    uint32_t K,
    uint32_t proxy_gs,
    uint32_t n_groups)
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_xq8[16][32]; /* 2048 B: [k4=0..15][grp=0..31], 0-bank-conflict LDS.32! */
    __shared__ float   s_xsc[32];     /* 128 B: per-group x_max / 127.0f * (kLmC3 / 10.0f) */
    __shared__ float   s_cand_v[32];
    __shared__ int32_t s_cand_i[32];

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    /* Strided across CTAs first so V <= 512 retains 100% of all rows with zero pruning! */
    const uint32_t warp_glob  = warp * gridDim.x + blockIdx.x;
    const uint32_t total_warp = gridDim.x * 8u;

    const bool fast_2k_g64 = (proxy_gs == 64u && n_groups <= 32u && K <= 2048u);
    if (fast_2k_g64) {
        /* 8 warps quantize up to 32 groups (64 floats each -> 16 int8x4 words) in parallel! */
        for (uint32_t g = warp; g < n_groups; g += 8u) {
            const uint32_t c0 = g * 64u + lane;
            const uint32_t c1 = c0 + 32u;
            const float x0 = (c0 < K) ? __ldg(&d_x[c0]) : 0.0f;
            const float x1 = (c1 < K) ? __ldg(&d_x[c1]) : 0.0f;
            float amax = fmaxf(fabsf(x0), fabsf(x1));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const float sc  = amax * (1.0f / 127.0f);
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            if (lane == 0u) s_xsc[g] = sc * (detail::kLmC3 * 0.1f);

            /* Quantize 2 values per lane and pack groups of 4 consecutive elements into int8x4 */
            const int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, x0 * inv)));
            const int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, x1 * inv)));
            const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)));
            const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)));
            const uint32_t p0 = b0
                | (__shfl_down_sync(0xffffffffu, b0, 1) << 8u)
                | (__shfl_down_sync(0xffffffffu, b0, 2) << 16u)
                | (__shfl_down_sync(0xffffffffu, b0, 3) << 24u);
            const uint32_t p1 = b1
                | (__shfl_down_sync(0xffffffffu, b1, 1) << 8u)
                | (__shfl_down_sync(0xffffffffu, b1, 2) << 16u)
                | (__shfl_down_sync(0xffffffffu, b1, 3) << 24u);
            if ((lane & 3u) == 0u) {
                const uint32_t q4 = lane >> 2u; /* 0..7 */
                s_xq8[q4][g]      = static_cast<int32_t>(p0);
                s_xq8[q4 + 8u][g] = static_cast<int32_t>(p1);
            }
        }
        __syncthreads();
    }

    /* Per-warp top-4 kept in registers (updated by lane 0 only -> zero SMEM writes in hot loop!) */
    float   bv0 = -3.402823466e+38f, bv1 = -3.402823466e+38f, bv2 = -3.402823466e+38f, bv3 = -3.402823466e+38f;
    int32_t bi0 = -1, bi1 = -1, bi2 = -1, bi3 = -1;

    auto insert_top4 = [&](float v, int32_t id) {
        if (detail::topk_better(v, id, bv3, bi3)) {
            if (detail::topk_better(v, id, bv0, bi0)) {
                bv3 = bv2; bi3 = bi2;
                bv2 = bv1; bi2 = bi1;
                bv1 = bv0; bi1 = bi0;
                bv0 = v;   bi0 = id;
            } else if (detail::topk_better(v, id, bv1, bi1)) {
                bv3 = bv2; bi3 = bi2;
                bv2 = bv1; bi2 = bi1;
                bv1 = v;   bi1 = id;
            } else if (detail::topk_better(v, id, bv2, bi2)) {
                bv3 = bv2; bi3 = bi2;
                bv2 = v;   bi2 = id;
            } else {
                bv3 = v;   bi3 = id;
            }
        }
    };

    if (fast_2k_g64) {
        const uint4*    q4_base = reinterpret_cast<const uint4*>(d_q2);
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(d_sc);
        const bool lane_active  = (lane < n_groups);
        const float xsc_lane    = lane_active ? s_xsc[lane] : 0.0f;
        const uint32_t stride4  = total_warp * 4u;

        /* 4-row unrolled software-pipelined PRMT+DP4A loop: 4x MLP on DRAM + 1.5 inst/weight! */
        uint32_t r = warp_glob;
        for (; r + 3u * total_warp < V; r += stride4) {
            const uint32_t r0 = r;
            const uint32_t r1 = r + total_warp;
            const uint32_t r2 = r + 2u * total_warp;
            const uint32_t r3 = r + 3u * total_warp;

            uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w3 = make_uint4(0u, 0u, 0u, 0u);
            float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

            if (lane_active) {
                w0 = detail::ld_noalloc_u4(q4_base, static_cast<size_t>(r0) * n_groups + lane);
                w1 = detail::ld_noalloc_u4(q4_base, static_cast<size_t>(r1) * n_groups + lane);
                w2 = detail::ld_noalloc_u4(q4_base, static_cast<size_t>(r2) * n_groups + lane);
                w3 = detail::ld_noalloc_u4(q4_base, static_cast<size_t>(r3) * n_groups + lane);
                sc0 = detail::half_bits_to_f32(detail::ld_noalloc_u16(sc_base, static_cast<size_t>(r0) * n_groups + lane)) * xsc_lane;
                sc1 = detail::half_bits_to_f32(detail::ld_noalloc_u16(sc_base, static_cast<size_t>(r1) * n_groups + lane)) * xsc_lane;
                sc2 = detail::half_bits_to_f32(detail::ld_noalloc_u16(sc_base, static_cast<size_t>(r2) * n_groups + lane)) * xsc_lane;
                sc3 = detail::half_bits_to_f32(detail::ld_noalloc_u16(sc_base, static_cast<size_t>(r3) * n_groups + lane)) * xsc_lane;
            }

            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (lane_active) {
                #pragma unroll 4
                for (uint32_t wi = 0u; wi < 4u; ++wi) {
                    const uint32_t p0 = (wi == 0u) ? w0.x : ((wi == 1u) ? w0.y : ((wi == 2u) ? w0.z : w0.w));
                    const uint32_t p1 = (wi == 0u) ? w1.x : ((wi == 1u) ? w1.y : ((wi == 2u) ? w1.z : w1.w));
                    const uint32_t p2 = (wi == 0u) ? w2.x : ((wi == 1u) ? w2.y : ((wi == 2u) ? w2.z : w2.w));
                    const uint32_t p3 = (wi == 0u) ? w3.x : ((wi == 1u) ? w3.y : ((wi == 2u) ? w3.z : w3.w));
                    const uint32_t kbase = wi << 2u;
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        const int32_t xv = s_xq8[kbase + sub][lane];
                        const uint32_t sh = sub << 3u;
                        a0 = detail::dp4a_q2_byte((p0 >> sh) & 0xFFu, xv, a0);
                        a1 = detail::dp4a_q2_byte((p1 >> sh) & 0xFFu, xv, a1);
                        a2 = detail::dp4a_q2_byte((p2 >> sh) & 0xFFu, xv, a2);
                        a3 = detail::dp4a_q2_byte((p3 >> sh) & 0xFFu, xv, a3);
                    }
                }
            }

            const float s0 = detail::warp_sum_f32(static_cast<float>(a0) * sc0);
            const float s1 = detail::warp_sum_f32(static_cast<float>(a1) * sc1);
            const float s2 = detail::warp_sum_f32(static_cast<float>(a2) * sc2);
            const float s3 = detail::warp_sum_f32(static_cast<float>(a3) * sc3);
            if (lane == 0u) {
                insert_top4(s0, static_cast<int32_t>(r0));
                insert_top4(s1, static_cast<int32_t>(r1));
                insert_top4(s2, static_cast<int32_t>(r2));
                insert_top4(s3, static_cast<int32_t>(r3));
            }
        }
        /* Tail rows */
        for (; r < V; r += total_warp) {
            int32_t a0 = 0;
            float sc0 = 0.0f;
            if (lane_active) {
                const uint4 w0 = detail::ld_noalloc_u4(q4_base, static_cast<size_t>(r) * n_groups + lane);
                sc0 = detail::half_bits_to_f32(detail::ld_noalloc_u16(sc_base, static_cast<size_t>(r) * n_groups + lane)) * xsc_lane;
                #pragma unroll 4
                for (uint32_t wi = 0u; wi < 4u; ++wi) {
                    const uint32_t p0 = (wi == 0u) ? w0.x : ((wi == 1u) ? w0.y : ((wi == 2u) ? w0.z : w0.w));
                    const uint32_t kbase = wi << 2u;
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        const int32_t xv = s_xq8[kbase + sub][lane];
                        a0 = detail::dp4a_q2_byte((p0 >> (sub << 3u)) & 0xFFu, xv, a0);
                    }
                }
            }
            const float s0 = detail::warp_sum_f32(static_cast<float>(a0) * sc0);
            if (lane == 0u) insert_top4(s0, static_cast<int32_t>(r));
        }
    } else {
        /* Generic path: arbitrary D (> 2048 or odd) and gs = 64 or gs = 32 */
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(d_sc);
        for (uint32_t r = warp_glob; r < V; r += total_warp) {
            float acc = 0.0f;
            if (proxy_gs == 64u) {
                const uint4* q4_row = reinterpret_cast<const uint4*>(d_q2) + static_cast<size_t>(r) * n_groups;
                const uint16_t* sc_row = sc_base + static_cast<size_t>(r) * n_groups;
                #pragma unroll 4
                for (uint32_t g = lane; g < n_groups; g += 32u) {
                    const uint4 w = detail::ld_noalloc_u4(q4_row, g);
                    const float sc = detail::half_bits_to_f32(detail::ld_noalloc_u16(sc_row, g));
                    const uint32_t c_base = g << 6u;
                    float ga = 0.0f;
                    #pragma unroll
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        const uint32_t pw = (wi == 0u) ? w.x : ((wi == 1u) ? w.y : ((wi == 2u) ? w.z : w.w));
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 4u; ++sub) {
                            const uint32_t c = c_base + wi * 16u + sub * 4u;
                            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (c + 3u < K && ((reinterpret_cast<uintptr_t>(d_x) & 15ull) == 0ull)) {
                                xv = __ldg(reinterpret_cast<const float4*>(d_x + c));
                            } else {
                                if (c + 0u < K) xv.x = __ldg(&d_x[c + 0u]);
                                if (c + 1u < K) xv.y = __ldg(&d_x[c + 1u]);
                                if (c + 2u < K) xv.z = __ldg(&d_x[c + 2u]);
                                if (c + 3u < K) xv.w = __ldg(&d_x[c + 3u]);
                            }
                            ga = detail::dot4_q2_byte((pw >> (sub << 3u)) & 0xFFu, xv, ga);
                        }
                    }
                    acc = fmaf(ga, sc, acc);
                }
            } else {
                const uint2* q2_row = reinterpret_cast<const uint2*>(d_q2) + static_cast<size_t>(r) * n_groups;
                const uint16_t* sc_row = sc_base + static_cast<size_t>(r) * n_groups;
                #pragma unroll 4
                for (uint32_t g = lane; g < n_groups; g += 32u) {
                    const uint2 w = detail::ld_noalloc_u2(q2_row, g);
                    const float sc = detail::half_bits_to_f32(detail::ld_noalloc_u16(sc_row, g));
                    const uint32_t c_base = g << 5u;
                    float ga = 0.0f;
                    #pragma unroll
                    for (uint32_t wi = 0u; wi < 2u; ++wi) {
                        const uint32_t pw = (wi == 0u) ? w.x : w.y;
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 4u; ++sub) {
                            const uint32_t c = c_base + wi * 16u + sub * 4u;
                            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (c + 3u < K && ((reinterpret_cast<uintptr_t>(d_x) & 15ull) == 0ull)) {
                                xv = __ldg(reinterpret_cast<const float4*>(d_x + c));
                            } else {
                                if (c + 0u < K) xv.x = __ldg(&d_x[c + 0u]);
                                if (c + 1u < K) xv.y = __ldg(&d_x[c + 1u]);
                                if (c + 2u < K) xv.z = __ldg(&d_x[c + 2u]);
                                if (c + 3u < K) xv.w = __ldg(&d_x[c + 3u]);
                            }
                            ga = detail::dot4_q2_byte((pw >> (sub << 3u)) & 0xFFu, xv, ga);
                        }
                    }
                    acc = fmaf(ga, sc, acc);
                }
            }
            const float s0 = detail::warp_sum_f32(acc);
            if (lane == 0u) insert_top4(s0, static_cast<int32_t>(r));
        }
    }

    if (lane == 0u) {
        s_cand_v[warp * 4u + 0u] = bv0; s_cand_i[warp * 4u + 0u] = bi0;
        s_cand_v[warp * 4u + 1u] = bv1; s_cand_i[warp * 4u + 1u] = bi1;
        s_cand_v[warp * 4u + 2u] = bv2; s_cand_i[warp * 4u + 2u] = bi2;
        s_cand_v[warp * 4u + 3u] = bv3; s_cand_i[warp * 4u + 3u] = bi3;
    }
    __syncthreads();

    /* Warp 0 extracts CTA's exact top-4 survivors out of 32 warp candidates */
    if (warp == 0u) {
        float   my_v = s_cand_v[lane];
        int32_t my_i = s_cand_i[lane];
        #pragma unroll
        for (uint32_t k = 0u; k < kProxy2BlockTopK; ++k) {
            float   wv = my_v;
            int32_t wi = my_i;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (detail::topk_better(ov, oi, wv, wi)) {
                    wv = ov; wi = oi;
                }
            }
            if (lane == 0u) {
                d_surv_v[blockIdx.x * kProxy2BlockTopK + k] = wv;
                d_surv_i[blockIdx.x * kProxy2BlockTopK + k] = wi;
            }
            if (my_i == wi && wi >= 0) {
                my_v = -3.402823466e+38f;
                my_i = -1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Launch 2 (`k_mtp_proxy2_rescore_pdl`):
 *   - Bitonic-sorts all 512 block survivors to global top-`k_cand` (`<= 256`, default 64).
 *   - Evaluates BIT-EXACT target LM-head dot products ONLY on those `k_cand` rows across 8 warps!
 *   - Writes exact top-4 token IDs/logits, exact local softmax confidence, margin,
 *     GPU confidence-abort flag, and optional `d_argmax_out[0]`.
 *   - Strict single-exit PDL, 0 register spills, 0 stack frame, CUDA-Graph safe!
 * Grid: [1], Block: 256 (8 warps). */
__global__ __launch_bounds__(256, 2) void k_mtp_proxy2_rescore_pdl(
    const __grid_constant__ Proxy2TargetDesc target,
    const float*   __restrict__ d_x,
    const float*   __restrict__ d_surv_v, /* [512] */
    const int32_t* __restrict__ d_surv_i, /* [512] */
    BeMtpProxy2Out* __restrict__ d_out,
    int32_t*       __restrict__ d_argmax_out, /* nullable */
    uint32_t k_cand,
    float    conf_thresh)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[512];
    __shared__ int32_t s_idx[512];
    __shared__ float   s_exact[256];
    __shared__ int32_t s_exact_id[256];
    __shared__ float   s_red[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    s_val[tid]        = d_surv_v[tid];
    s_idx[tid]        = d_surv_i[tid];
    s_val[tid + 256u] = d_surv_v[tid + 256u];
    s_idx[tid + 256u] = d_surv_i[tid + 256u];
    __syncthreads();

    detail::bitonic_sort_512_desc(s_val, s_idx, tid);

    const uint32_t kc = (k_cand < 1u) ? 1u : ((k_cand > 256u) ? 256u : k_cand);
    const uint32_t eff_kc = (kc < target.V) ? kc : target.V;

    for (uint32_t ci = warp; ci < eff_kc; ci += 8u) {
        const int32_t row = s_idx[ci];
        float ev = -3.402823466e+38f;
        if (row >= 0 && static_cast<uint32_t>(row) < target.V) {
            ev = detail::proxy2_exact_row_dot_warp(target, d_x, static_cast<uint32_t>(row), lane);
        }
        if (lane == 0u) {
            s_exact[ci]    = ev;
            s_exact_id[ci] = row;
        }
    }
    if (tid >= eff_kc) {
        s_exact[tid]    = -3.402823466e+38f;
        s_exact_id[tid] = -1;
    }
    __syncthreads();

    /* Select exact top-4 (deterministic tie-break: higher logit, lower token ID) */
    float   tval[4];
    int32_t tidx[4];
    float   my_v = s_exact[tid];
    int32_t my_i = s_exact_id[tid];
    #pragma unroll
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        float   wv = my_v;
        int32_t wi = my_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (detail::topk_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) {
            s_val[warp] = wv;
            s_idx[warp] = wi;
        }
        __syncthreads();
        if (warp == 0u) {
            float   bv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
            int32_t bi = (lane < 8u) ? s_idx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (detail::topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                s_val[16u + pass] = bv;
                s_idx[16u + pass] = bi;
            }
        }
        __syncthreads();
        tval[pass] = s_val[16u + pass];
        tidx[pass] = s_idx[16u + pass];
        if (my_i == tidx[pass] && tidx[pass] >= 0) {
            my_v = -3.402823466e+38f;
            my_i = -1;
        }
    }

    /* Exact local softmax denominator over rescored top-`eff_kc` exact logits */
    const float max_v = tval[0];
    const float e_val = (tid < eff_kc && s_exact_id[tid] >= 0) ? expf(s_exact[tid] - max_v) : 0.0f;
    const float w_sum = detail::warp_sum_f32(e_val);
    if (lane == 0u) s_red[warp] = w_sum;
    __syncthreads();

    if (warp == 0u) {
        const float tot_exp = detail::warp_sum_f32((lane < 8u) ? s_red[lane] : 0.0f);
        if (lane == 0u) {
            const float p1 = (tot_exp > 0.0f) ? (1.0f / tot_exp) : 0.0f;
            const float margin = (tidx[1] >= 0) ? (tval[0] - tval[1]) : 1e6f;
            if (d_out != nullptr) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    d_out->top_ids[k]    = tidx[k];
                    d_out->top_logits[k] = tval[k];
                }
                d_out->top1_conf    = p1;
                d_out->margin       = margin;
                d_out->should_abort = (p1 < conf_thresh) ? 1u : 0u;
                d_out->pad          = 0u;
            }
            if (d_argmax_out != nullptr) {
                *d_argmax_out = (tidx[0] >= 0) ? tidx[0] : 0;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Self-contained GPU-resident 2-Bit Exact-Rescore Proxy Draft Head controller. */
struct BeMtpProxy2Head {
    static constexpr uint32_t kDefaultMinVocab = 65536u;
    static constexpr uint32_t kDefaultGroupSz  = 64u;
    static constexpr uint32_t kDefaultKCand    = 64u;

    Proxy2TargetDesc target{};
    uint32_t proxy_gs    = kDefaultGroupSz;
    uint32_t n_groups    = 0u;
    uint32_t k_cand      = kDefaultKCand;
    size_t   proxy_bytes = 0u;

    uint32_t*       d_q2     = nullptr; /* [V, n_groups * (gs / 16)] */
    __half*         d_sc     = nullptr; /* [V, n_groups] */
    float*          d_surv_v = nullptr; /* [512] */
    int32_t*        d_surv_i = nullptr; /* [512] */
    BeMtpProxy2Out* d_out    = nullptr; /* [1] */
    BeMtpProxy2Out* h_out_pin = nullptr;

    static bool env_enabled() {
        const char* v = std::getenv("BE_MTP_PROXY_HEAD");
        return !(v != nullptr && v[0] == '0');
    }

    static float vocab_scaled_conf_thresh(uint32_t vocab_size, float base_thresh = 0.25f) {
        const double v = static_cast<double>(vocab_size > 32000u ? vocab_size : 32000u);
        const double scale = std::log(32000.0) / std::log(v);
        const double t = static_cast<double>(base_thresh) * scale;
        return static_cast<float>(std::max(0.05, std::min(0.65, t)));
    }

    bool ready() const {
        return target.kind != PROXY2_TARGET_NONE && d_q2 != nullptr && d_sc != nullptr && d_out != nullptr;
    }

    void destroy() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_q2); cf(d_sc); cf(d_surv_v); cf(d_surv_i); cf(d_out);
        if (h_out_pin) { cudaFreeHost(h_out_pin); h_out_pin = nullptr; }
        target = Proxy2TargetDesc{};
        n_groups = 0u;
        proxy_bytes = 0u;
    }

    cudaError_t build(
        const Proxy2TargetDesc& desc,
        uint32_t gs = kDefaultGroupSz,
        uint32_t cand_k = kDefaultKCand,
        uint32_t min_vocab_threshold = kDefaultMinVocab,
        cudaStream_t stream = nullptr,
        bool enable_pdl = true)
    {
        destroy();
        if (!env_enabled()) return cudaSuccess;
        if (desc.kind == PROXY2_TARGET_NONE || desc.d_w == nullptr || desc.V == 0u || desc.K == 0u) {
            return cudaErrorInvalidValue;
        }
        if (desc.V < min_vocab_threshold) return cudaSuccess;
        if (gs != 64u && gs != 32u) return cudaErrorInvalidValue;

        target   = desc;
        proxy_gs = gs;
        n_groups = (desc.K + gs - 1u) / gs;
        k_cand   = std::max<uint32_t>(16u, std::min<uint32_t>(cand_k, 256u));

        const uint32_t words_per_grp = gs >> 4u;
        const size_t q2_bytes = static_cast<size_t>(desc.V) * n_groups * words_per_grp * sizeof(uint32_t);
        const size_t sc_bytes = static_cast<size_t>(desc.V) * n_groups * sizeof(__half);
        proxy_bytes = q2_bytes + sc_bytes;

        cudaError_t err = cudaSuccess;
        if ((err = cudaMalloc(&d_q2,     q2_bytes))                                     != cudaSuccess) goto fail;
        if ((err = cudaMalloc(&d_sc,     sc_bytes))                                     != cudaSuccess) goto fail;
        if ((err = cudaMalloc(&d_surv_v, kProxy2MaxSurvivors * sizeof(float)))          != cudaSuccess) goto fail;
        if ((err = cudaMalloc(&d_surv_i, kProxy2MaxSurvivors * sizeof(int32_t)))        != cudaSuccess) goto fail;
        if ((err = cudaMalloc(&d_out,    sizeof(BeMtpProxy2Out)))                       != cudaSuccess) goto fail;
        if ((err = cudaHostAlloc(&h_out_pin, sizeof(BeMtpProxy2Out), cudaHostAllocDefault)) != cudaSuccess) goto fail;

        err = mtp_launch_pdl(
            stream, dim3((desc.V + 7u) / 8u), dim3(256u), 0u, enable_pdl,
            k_mtp_proxy2_build_pdl, target, d_q2, d_sc, proxy_gs, n_groups);
        if (err != cudaSuccess) goto fail;
        return cudaSuccess;
    fail:
        destroy();
        return err;
    }

    /* 2-Launch Zero-Sync Strict-PDL Draft Step (100% CUDA-Graph Capturable!) */
    cudaError_t run_step(
        const float* d_x,
        int32_t* d_argmax_out,
        float conf_thresh = 0.0f,
        cudaStream_t stream = nullptr,
        bool enable_pdl = true) const
    {
        if (!ready() || d_x == nullptr) return cudaErrorInvalidValue;
        cudaError_t err = mtp_launch_pdl(
            stream, dim3(kProxy2ScoreBlocks), dim3(256u), 0u, enable_pdl,
            k_mtp_proxy2_score_pdl,
            d_q2, d_sc, d_x, d_surv_v, d_surv_i, target.V, target.K, proxy_gs, n_groups);
        if (err != cudaSuccess) return err;
        return mtp_launch_pdl(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_mtp_proxy2_rescore_pdl,
            target, d_x, d_surv_v, d_surv_i, d_out, d_argmax_out, k_cand, conf_thresh);
    }

    cudaError_t readback_async(BeMtpProxy2Out* host_dst, cudaStream_t stream = nullptr) const {
        if (!ready() || host_dst == nullptr) return cudaErrorInvalidValue;
        return cudaMemcpyAsync(host_dst, d_out, sizeof(BeMtpProxy2Out), cudaMemcpyDeviceToHost, stream);
    }
};

/* ============================================================================
 * 2. PromptLookupRing (32K Trailing Ring, 4/8/16-Gram Verbatim Tail Copy +
 *    Neural-Confidence Merge Guard + Non-Empty Prompt Gate)
 * ============================================================================ */

struct PromptLookupRing {
    static constexpr uint32_t kRingCap = 32768u;
    static constexpr uint32_t kRingMask = kRingCap - 1u;

    std::vector<int32_t> ring;
    uint64_t total_seen   = 0u;
    uint32_t prompt_len   = 0u;
    float    neural_guard = 0.65f; /* Protect confident neural predictions from lookup overwrite */

    struct Bucket {
        uint64_t pos[4] = { 0u, 0u, 0u, 0u };
        uint8_t  cnt    = 0u;
    };
    std::unordered_map<uint64_t, Bucket> idx4;
    std::unordered_map<uint64_t, Bucket> idx8;
    std::unordered_map<uint64_t, Bucket> idx16;

    void reset() {
        ring.assign(kRingCap, 0);
        total_seen = 0u;
        prompt_len = 0u;
        idx4.clear();
        idx8.clear();
        idx16.clear();
    }

    bool enabled() const { return prompt_len > 0u && total_seen >= 4u; }

    static uint64_t hash_ngram(const std::vector<int32_t>& r, uint64_t end_excl, uint32_t n) {
        uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(n);
        const uint64_t start = end_excl - n;
        for (uint64_t i = start; i < end_excl; ++i) {
            const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(r[i & kRingMask]));
            h ^= v;
            h *= 1099511628211ULL;
        }
        return h;
    }

    static void record_bucket(std::unordered_map<uint64_t, Bucket>& mp, uint64_t h, uint64_t end_pos) {
        auto& b = mp[h];
        if (b.cnt < 4u) {
            b.pos[b.cnt++] = end_pos;
        } else {
            b.pos[0] = b.pos[1];
            b.pos[1] = b.pos[2];
            b.pos[2] = b.pos[3];
            b.pos[3] = end_pos;
        }
    }

    void ingest_prompt(const int32_t* toks, uint32_t n) {
        reset();
        if (toks == nullptr || n == 0u) return;
        prompt_len = n;
        for (uint32_t i = 0u; i < n; ++i) push_token(toks[i]);
    }

    void push_token(int32_t tok) {
        if (ring.empty()) ring.assign(kRingCap, 0);
        ring[total_seen & kRingMask] = tok;
        ++total_seen;
        if (prompt_len == 0u) return; /* Explicit non-empty prompt gate */
        if (total_seen >= 4u)  record_bucket(idx4,  hash_ngram(ring, total_seen, 4u),  total_seen);
        if (total_seen >= 8u)  record_bucket(idx8,  hash_ngram(ring, total_seen, 8u),  total_seen);
        if (total_seen >= 16u) record_bucket(idx16, hash_ngram(ring, total_seen, 16u), total_seen);
    }

    /* Longest-match verbatim tail copy extension (`16-gram > 8-gram > 4-gram`).
     * Returns number of tokens appended into `out_ext` (up to `max_ext`). */
    uint32_t propose_extension(int32_t* out_ext, uint32_t max_ext) const {
        if (!enabled() || out_ext == nullptr || max_ext == 0u) return 0u;
        const uint64_t oldest_valid = (total_seen > kRingCap) ? (total_seen - kRingCap) : 0u;

        auto try_n = [&](const std::unordered_map<uint64_t, Bucket>& mp, uint32_t n) -> uint32_t {
            if (total_seen < n + 1u) return 0u;
            const uint64_t h = hash_ngram(ring, total_seen, n);
            auto it = mp.find(h);
            if (it == mp.end()) return 0u;
            const Bucket& b = it->second;
            for (int bi = static_cast<int>(b.cnt) - 1; bi >= 0; --bi) {
                const uint64_t cand_end = b.pos[bi];
                if (cand_end >= total_seen) continue;
                if (cand_end < oldest_valid + n) continue;
                /* Exact match verification (zero hash-collision risk!) */
                bool exact = true;
                for (uint32_t k = 0u; k < n; ++k) {
                    if (ring[(cand_end - n + k) & kRingMask] != ring[(total_seen - n + k) & kRingMask]) {
                        exact = false;
                        break;
                    }
                }
                if (!exact) continue;
                const uint32_t avail = static_cast<uint32_t>(std::min<uint64_t>(max_ext, total_seen - cand_end));
                for (uint32_t j = 0u; j < avail; ++j) {
                    out_ext[j] = ring[(cand_end + j) & kRingMask];
                }
                return avail;
            }
            return 0u;
        };

        uint32_t got = try_n(idx16, 16u);
        if (got == 0u) got = try_n(idx8, 8u);
        if (got == 0u) got = try_n(idx4, 4u);
        return got;
    }

    /* Neural-confidence merge guard:
     *   - If neural confidence >= neural_guard and neural_tok != lookup_tok -> keep neural_tok
     *     (caller may attach lookup_tok as a parallel Y-Tree branch!).
     *   - Returns true iff lookup_tok is safe to adopt directly on the spine. */
    bool allow_spine_merge(int32_t neural_tok, float neural_conf, int32_t lookup_tok) const {
        if (!enabled()) return false;
        if (neural_tok == lookup_tok) return true;
        return neural_conf < neural_guard;
    }
};

/* ============================================================================
 * 3. Rule-0 Request-Local Adaptive Depth / Tree-Branching Controller
 * ============================================================================ */

struct BeAdaptiveSpecDecision {
    uint32_t draft_depth     = 1u;  /* Spine draft depth in [0..15] (0 = AR step) */
    uint32_t tree_branches   = 0u;  /* Parallel runner-up branches in [0..3] */
    uint32_t verify_width    = 2u;  /* Total tree nodes M = 1 + draft_depth + tree_branches <= 16 */
    float    conf_abort_th   = 0.20f;
    bool     use_ar_probe    = false;
};

struct BeAdaptiveSpecController {
    static constexpr uint32_t kMaxDraftDepth = 15u;
    static constexpr uint32_t kMaxVerifyW    = 16u;
    static constexpr uint32_t kMaxBranches   = 3u;
    static constexpr uint32_t kArWarmup      = 4u;
    static constexpr uint32_t kArCalibration = 16u;
    static constexpr uint32_t kArRefreshMin  = 512u;
    static constexpr uint32_t kArRefreshMax  = 4096u;

    /* Rule-0: seed_depth is ONLY the starting hint; NEVER caps the ladder! */
    uint32_t seed_depth       = 2u;
    uint32_t pinned_depth     = 0u; /* 0 = Rule-0 adaptive; >0 = explicit diagnostic pin ONLY */
    uint32_t vocab_size       = 248320u;
    bool     cost_prior_ready = false;

    /* Per-position acceptance EMA & branch-hit EMA */
    double pos_acc[kMaxDraftDepth]{};
    double pos_obs[kMaxDraftDepth]{};
    double all_acc         = 2.0 * 0.78;
    double all_obs         = 2.0;
    double branch_hit_ema  = 0.35;

    /* Rolling AR calibration & context-growth refresh */
    uint32_t ar_warmup_done  = 0u;
    uint32_t ar_calib_done   = 0u;
    uint32_t tokens_since_ar = 0u;
    uint32_t ar_refresh_span = kArRefreshMin;
    double   ar_ms           = 0.0;
    double   draft_step_ms   = 0.0;
    double   verify_ms[kMaxVerifyW + 1u]{};

    int32_t  parked_ar_left  = 0;
    int32_t  sub_ar_streak   = 0;
    int32_t  reprobe_span    = 16;
    uint64_t total_steps     = 0u;

    void reset_request(uint32_t vocab = 248320u) {
        vocab_size = vocab;
        for (uint32_t j = 0u; j < kMaxDraftDepth; ++j) {
            pos_acc[j] = 0.0;
            pos_obs[j] = 0.0;
        }
        all_acc         = 2.0 * 0.78;
        all_obs         = 2.0;
        branch_hit_ema  = 0.35;
        tokens_since_ar = 0u;
        ar_refresh_span = kArRefreshMin;
        parked_ar_left  = 0;
        sub_ar_streak   = 0;
        reprobe_span    = 16;
        total_steps     = 0u;
        if (!cost_prior_ready) {
            ar_warmup_done = 0u;
            ar_calib_done  = 0u;
            ar_ms          = 0.0;
            draft_step_ms  = 0.0;
            for (uint32_t w = 0u; w <= kMaxVerifyW; ++w) verify_ms[w] = 0.0;
        }
    }

    /* Rule-0 Seed ONLY: bundle hints (`recommended_num_drafts`, `mtp_num_hidden_layers`)
     * NEVER cap max_depth or force a fixed width! */
    void seed_from_config(uint32_t recommended_num_drafts, uint32_t mtp_num_hidden_layers) {
        uint32_t s = (recommended_num_drafts > 0u) ? recommended_num_drafts
                   : ((mtp_num_hidden_layers > 0u) ? mtp_num_hidden_layers : 2u);
        seed_depth = std::max<uint32_t>(1u, std::min<uint32_t>(s, kMaxDraftDepth));
    }

    /* Zero-Ramp Load-Time Prewarm CostPrior seeding -> Request #1 starts warm on token #1! */
    void seed_cost_prior(double measured_ar_ms, double measured_draft_ms,
                         const double* measured_verify_ms, uint32_t max_w) {
        if (measured_ar_ms <= 0.0) return;
        ar_ms          = measured_ar_ms;
        draft_step_ms  = (measured_draft_ms > 0.0) ? measured_draft_ms : (measured_ar_ms * 0.08);
        ar_warmup_done = kArWarmup;
        ar_calib_done  = kArCalibration;
        for (uint32_t w = 2u; w <= kMaxVerifyW; ++w) {
            if (measured_verify_ms != nullptr && w <= max_w && measured_verify_ms[w] > 0.0) {
                verify_ms[w] = measured_verify_ms[w];
            } else {
                verify_ms[w] = ar_ms * (1.0 + 0.025 * static_cast<double>(w - 1u));
            }
        }
        cost_prior_ready = true;
    }

    double accept_rate(uint32_t j) const {
        constexpr double kLean = 4.0;
        const double pooled = all_acc / std::max(all_obs, 1e-6);
        if (j >= kMaxDraftDepth) return pooled;
        return (pos_acc[j] + kLean * pooled) / (pos_obs[j] + kLean);
    }

    double est_verify_ms(uint32_t W) const {
        if (W <= 1u) return (ar_ms > 0.0) ? ar_ms : 1.0;
        const uint32_t wc = std::min<uint32_t>(W, kMaxVerifyW);
        if (verify_ms[wc] > 0.0) return verify_ms[wc];
        const double base = (ar_ms > 0.0) ? ar_ms : 1.0;
        return base * (1.0 + 0.025 * static_cast<double>(wc - 1u));
    }

    double est_draft_ms() const {
        if (draft_step_ms > 0.0) return draft_step_ms;
        return ((ar_ms > 0.0) ? ar_ms : 1.0) * 0.08;
    }

    void observe_ar(double ms) {
        if (ms <= 0.0) return;
        if (ar_warmup_done < kArWarmup) {
            ++ar_warmup_done;
            return;
        }
        if (ar_calib_done < kArCalibration) {
            ++ar_calib_done;
            const double alpha = 1.0 / static_cast<double>(ar_calib_done);
            ar_ms = (ar_ms <= 0.0) ? ms : ((1.0 - alpha) * ar_ms + alpha * ms);
        } else {
            ar_ms = 0.85 * ar_ms + 0.15 * ms;
            if (ar_refresh_span < kArRefreshMax) {
                ar_refresh_span = std::min<uint32_t>(kArRefreshMax, ar_refresh_span * 2u);
            }
        }
        tokens_since_ar = 0u;
        if (parked_ar_left > 0) --parked_ar_left;
        ++total_steps;
    }

    void observe_spec_step(
        uint32_t proposed_depth,
        uint32_t verify_width,
        uint32_t accepted_tokens,
        bool     won_via_alt_branch,
        double   measured_draft_total_ms,
        double   measured_verify_ms)
    {
        constexpr double kDecay = 0.96;
        const uint32_t pd = std::min<uint32_t>(proposed_depth, kMaxDraftDepth);
        const uint32_t obs_pos = std::min<uint32_t>(pd, accepted_tokens + 1u);
        for (uint32_t j = 0u; j < obs_pos; ++j) {
            const double hit = (j < accepted_tokens) ? 1.0 : 0.0;
            pos_acc[j] = pos_acc[j] * kDecay + hit;
            pos_obs[j] = pos_obs[j] * kDecay + 1.0;
            all_acc    = all_acc    * kDecay + hit;
            all_obs    = all_obs    * kDecay + 1.0;
        }
        if (verify_width > pd + 1u) {
            branch_hit_ema = 0.90 * branch_hit_ema + 0.10 * (won_via_alt_branch ? 1.0 : 0.0);
        }
        if (pd > 0u && measured_draft_total_ms > 0.0) {
            const double per_step = measured_draft_total_ms / static_cast<double>(pd);
            draft_step_ms = (draft_step_ms <= 0.0) ? per_step : (0.85 * draft_step_ms + 0.15 * per_step);
        }
        if (verify_width >= 2u && verify_width <= kMaxVerifyW && measured_verify_ms > 0.0) {
            verify_ms[verify_width] = (verify_ms[verify_width] <= 0.0)
                ? measured_verify_ms
                : (0.85 * verify_ms[verify_width] + 0.15 * measured_verify_ms);
        }
        tokens_since_ar += (accepted_tokens + 1u);
        ++total_steps;

        if (ar_ms > 0.0 && measured_verify_ms > 0.0) {
            const double spec_tps = static_cast<double>(accepted_tokens + 1u) /
                                    std::max(measured_draft_total_ms + measured_verify_ms, 1e-6);
            const double ar_tps   = 1.0 / std::max(ar_ms, 1e-6);
            if (spec_tps < ar_tps * 0.98) {
                ++sub_ar_streak;
                if (sub_ar_streak >= 4) {
                    parked_ar_left = reprobe_span;
                    reprobe_span   = std::min<int32_t>(reprobe_span * 2, 128);
                    sub_ar_streak  = 0;
                }
            } else {
                sub_ar_streak = 0;
                reprobe_span  = 16;
            }
        }
    }

    /* Choose tok/s-maximizing (draft_depth, tree_branches, verify_width) every step! */
    BeAdaptiveSpecDecision choose(uint32_t remaining_tokens, bool allow_tree = true) const {
        BeAdaptiveSpecDecision dec{};
        dec.conf_abort_th = BeMtpProxy2Head::vocab_scaled_conf_thresh(vocab_size);

        if (remaining_tokens <= 1u) {
            dec.draft_depth = 0u; dec.tree_branches = 0u; dec.verify_width = 1u; dec.use_ar_probe = true;
            return dec;
        }
        if (pinned_depth > 0u) {
            const uint32_t d = std::min<uint32_t>(pinned_depth, std::min<uint32_t>(kMaxDraftDepth, remaining_tokens - 1u));
            dec.draft_depth   = d;
            dec.tree_branches = 0u;
            dec.verify_width  = d + 1u;
            return dec;
        }
        /* Rolling AR warmup / calibration / periodic context-growth refresh */
        if (!cost_prior_ready && (ar_warmup_done < kArWarmup || ar_calib_done < kArCalibration)) {
            dec.draft_depth = 0u; dec.tree_branches = 0u; dec.verify_width = 1u; dec.use_ar_probe = true;
            return dec;
        }
        if (tokens_since_ar >= ar_refresh_span || parked_ar_left > 0) {
            dec.draft_depth = 0u; dec.tree_branches = 0u; dec.verify_width = 1u; dec.use_ar_probe = true;
            return dec;
        }

        const uint32_t max_d = std::min<uint32_t>(kMaxDraftDepth, remaining_tokens - 1u);
        if (total_steps == 0u && !cost_prior_ready) {
            const uint32_t sd = std::min<uint32_t>(seed_depth, max_d);
            dec.draft_depth   = sd;
            dec.tree_branches = allow_tree ? std::min<uint32_t>(1u, kMaxVerifyW - 1u - sd) : 0u;
            dec.verify_width  = 1u + dec.draft_depth + dec.tree_branches;
            return dec;
        }

        const double d_ms    = est_draft_ms();
        const double ar_tps  = (ar_ms > 0.0) ? (1.0 / ar_ms) : 0.0;
        double best_tps      = -1.0;
        uint32_t best_d      = std::min<uint32_t>(seed_depth, max_d);
        uint32_t best_b      = 0u;

        for (uint32_t d = 1u; d <= max_d; ++d) {
            /* Expected tokens along greedy spine of depth d */
            double e_lin = 1.0;
            double surv  = 1.0;
            double miss_mass[kMaxDraftDepth]{};
            for (uint32_t j = 0u; j < d; ++j) {
                const double pj = accept_rate(j);
                miss_mass[j] = surv * (1.0 - pj);
                surv *= pj;
                e_lin += surv;
            }

            const uint32_t b_max = allow_tree
                ? std::min<uint32_t>(kMaxBranches, std::min<uint32_t>(d, kMaxVerifyW - 1u - d))
                : 0u;
            for (uint32_t b = 0u; b <= b_max; ++b) {
                const uint32_t W = 1u + d + b;
                /* Extra expected tokens rescued by b parallel runner-up leaves at highest-miss nodes */
                double e_extra = 0.0;
                for (uint32_t bi = 0u; bi < b && bi < d; ++bi) {
                    e_extra += miss_mass[bi] * branch_hit_ema;
                }
                const double cyc_ms = static_cast<double>(d) * d_ms + est_verify_ms(W);
                const double tps    = (e_lin + e_extra) / std::max(cyc_ms, 1e-6);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_d   = d;
                    best_b   = b;
                }
            }
        }

        if (ar_tps > 0.0 && best_tps < ar_tps * 1.01) {
            dec.draft_depth = 0u; dec.tree_branches = 0u; dec.verify_width = 1u; dec.use_ar_probe = true;
            return dec;
        }
        dec.draft_depth   = best_d;
        dec.tree_branches = best_b;
        dec.verify_width  = 1u + best_d + best_b;
        return dec;
    }
};

/* ============================================================================
 * 4. BeYTreePlan & Single-Forward Parallel / Y-Tree GPU Verifier Kernels
 * ============================================================================ */

struct BeYTreePlan {
    static constexpr uint32_t kMaxNodes = 16u;
    static constexpr uint32_t kMaxForks = 4u;

    uint32_t num_nodes = 0u;
    int32_t  token_ids[kMaxNodes]{};
    int32_t  parent[kMaxNodes]{};
    uint32_t depth[kMaxNodes]{};
    uint32_t ancestor_mask[kMaxNodes]{};
    uint32_t fork_slot[kMaxNodes]{};
    uint32_t num_forks_used = 1u;

    void init_root(int32_t anchor_tok) {
        num_nodes        = 1u;
        num_forks_used   = 1u;
        token_ids[0]     = anchor_tok;
        parent[0]        = -1;
        depth[0]         = 0u;
        ancestor_mask[0] = 1u;
        fork_slot[0]     = 0u;
    }

    /* Append a child node under `par_idx` (< num_nodes). Returns node index or -1 if full/duplicate. */
    int32_t add_child(int32_t par_idx, int32_t tok_id) {
        if (num_nodes >= kMaxNodes || par_idx < 0 || static_cast<uint32_t>(par_idx) >= num_nodes) {
            return -1;
        }
        /* Reject duplicate sibling token under the same parent */
        for (uint32_t i = 1u; i < num_nodes; ++i) {
            if (parent[i] == par_idx && token_ids[i] == tok_id) return -1;
        }
        const uint32_t idx = num_nodes++;
        token_ids[idx]     = tok_id;
        parent[idx]        = par_idx;
        depth[idx]         = depth[par_idx] + 1u;
        ancestor_mask[idx] = ancestor_mask[par_idx] | (1u << idx);

        /* Count existing children of par_idx to assign fork slots cleanly */
        uint32_t sib_cnt = 0u;
        for (uint32_t i = 1u; i < idx; ++i) {
            if (parent[i] == par_idx) ++sib_cnt;
        }
        if (sib_cnt == 0u) {
            fork_slot[idx] = fork_slot[par_idx];
        } else {
            fork_slot[idx] = (num_forks_used < kMaxForks) ? num_forks_used++ : (kMaxForks - 1u);
        }
        return static_cast<int32_t>(idx);
    }

    /* Build a Y-Tree from spine proposals + optional runner-up alternatives (up to M <= 16 nodes). */
    void build_ytree(
        int32_t anchor_tok,
        const int32_t* spine_toks,
        const int32_t* alt_toks,     /* nullable [spine_len]: runner-up top-2 token at each spine step */
        const float*   spine_margin, /* nullable [spine_len]: smaller margin -> higher branch priority */
        uint32_t spine_len,
        uint32_t max_branches)
    {
        init_root(anchor_tok);
        const uint32_t sl = std::min<uint32_t>(spine_len, kMaxNodes - 1u);
        int32_t spine_nodes[kMaxNodes];
        spine_nodes[0] = 0;
        int32_t cur = 0;
        for (uint32_t i = 0u; i < sl && num_nodes < kMaxNodes; ++i) {
            cur = add_child(cur, spine_toks[i]);
            if (cur < 0) break;
            spine_nodes[i + 1u] = cur;
        }
        const uint32_t actual_sl = num_nodes - 1u;
        if (alt_toks == nullptr || max_branches == 0u || actual_sl == 0u || num_nodes >= kMaxNodes) {
            return;
        }

        /* Rank fork positions by lowest logit margin (highest uncertainty first!) */
        uint32_t order[kMaxNodes];
        for (uint32_t i = 0u; i < actual_sl; ++i) order[i] = i;
        if (spine_margin != nullptr) {
            std::sort(order, order + actual_sl, [&](uint32_t a, uint32_t b) {
                return (spine_margin[a] != spine_margin[b]) ? (spine_margin[a] < spine_margin[b]) : (a < b);
            });
        }

        uint32_t added = 0u;
        const uint32_t lim_b = std::min<uint32_t>(max_branches, kMaxForks - 1u);
        for (uint32_t oi = 0u; oi < actual_sl && added < lim_b && num_nodes < kMaxNodes; ++oi) {
            const uint32_t pos_i = order[oi];
            const int32_t alt = alt_toks[pos_i];
            if (alt >= 0 && alt != spine_toks[pos_i]) {
                if (add_child(spine_nodes[pos_i], alt) >= 0) ++added;
            }
        }
    }

    /* Validate strict topological invariants */
    bool validate() const {
        if (num_nodes == 0u || num_nodes > kMaxNodes) return false;
        if (parent[0] != -1 || depth[0] != 0u || ancestor_mask[0] != 1u) return false;
        for (uint32_t i = 1u; i < num_nodes; ++i) {
            if (parent[i] < 0 || static_cast<uint32_t>(parent[i]) >= i) return false;
            if (depth[i] != depth[parent[i]] + 1u) return false;
            if (ancestor_mask[i] != (ancestor_mask[parent[i]] | (1u << i))) return false;
        }
        return true;
    }
};

/* Compact __grid_constant__ device descriptor for tree metadata */
struct BeYTreeDevMeta {
    int32_t  parent[BeYTreePlan::kMaxNodes];
    uint32_t depth[BeYTreePlan::kMaxNodes];
    uint32_t ancestor_mask[BeYTreePlan::kMaxNodes];
    uint32_t num_nodes;
};

inline BeYTreeDevMeta make_ytree_dev_meta(const BeYTreePlan& plan) {
    BeYTreeDevMeta m{};
    m.num_nodes = plan.num_nodes;
    for (uint32_t i = 0u; i < BeYTreePlan::kMaxNodes; ++i) {
        m.parent[i]        = plan.parent[i];
        m.depth[i]         = plan.depth[i];
        m.ancestor_mask[i] = plan.ancestor_mask[i];
    }
    return m;
}

/* Winning-path descriptor for 1-launch in-place KV & recurrent state gather (ZERO target replay!) */
struct BeYTreeWinPath {
    uint32_t path_nodes[BeYTreePlan::kMaxNodes]; /* Topological node indices [0, ..., win_tail] */
    int32_t  emitted_toks[BeYTreePlan::kMaxNodes];
    uint32_t path_len         = 0u; /* Number of tree nodes committed to KV (>= 1) */
    uint32_t emitted_count    = 0u; /* Number of new tokens emitted (= accepted_drafts + 1 bonus) */
    uint32_t accepted_drafts  = 0u;
    uint32_t win_tail_node    = 0u;
    bool     won_via_branch   = false;
};

/* Exact Greedy (T=0) Tree Path Selection (0-ULP bit-identical to Pure AR!) */
inline BeYTreeWinPath verify_ytree_greedy(
    const BeYTreePlan& plan,
    const int32_t* target_argmax) /* [plan.num_nodes] */
{
    BeYTreeWinPath res{};
    if (plan.num_nodes == 0u || target_argmax == nullptr) return res;

    uint32_t cur = 0u;
    res.path_nodes[0] = 0u;
    res.path_len = 1u;

    while (true) {
        const int32_t pred = target_argmax[cur];
        res.emitted_toks[res.emitted_count++] = pred;

        int32_t matched_child = -1;
        for (uint32_t c = cur + 1u; c < plan.num_nodes; ++c) {
            if (plan.parent[c] == static_cast<int32_t>(cur) && plan.token_ids[c] == pred) {
                matched_child = static_cast<int32_t>(c);
                break;
            }
        }
        if (matched_child < 0) {
            res.win_tail_node = cur;
            break;
        }
        cur = static_cast<uint32_t>(matched_child);
        if (plan.fork_slot[cur] != 0u) res.won_via_branch = true;
        res.path_nodes[res.path_len++] = cur;
        res.accepted_drafts++;
    }
    return res;
}

/* Deterministic SplitMix64 keyed by (seed, seq_pos, vocab_id) for Exact Gumbel-Max Fixed-Seed
 * Sampled Verification (exact softmax(logits/T) distribution AND 0-ULP token-identical parity
 * across Pure AR == Chained MTP == Adaptive Y-Tree!). */
inline double deterministic_u01(uint64_t seed, uint64_t seq_pos, uint64_t vocab_id) {
    uint64_t z = seed ^ (seq_pos * 0x9E3779B97F4A7C15ULL) ^ (vocab_id * 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31u);
    const double u = static_cast<double>(z >> 11u) * (1.0 / 9007199254740992.0);
    return std::max(1e-12, std::min(1.0 - 1e-12, u));
}

inline int32_t sample_gumbel_max_exact(
    const float* logits, uint32_t V, float temperature, uint64_t seed, uint64_t seq_pos)
{
    if (temperature <= 0.0f) {
        int32_t best = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0u; v < V; ++v) {
            if (logits[v] > bv) { bv = logits[v]; best = static_cast<int32_t>(v); }
        }
        return best;
    }
    const double inv_t = 1.0 / static_cast<double>(temperature);
    int32_t best = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (uint32_t v = 0u; v < V; ++v) {
        const double u = deterministic_u01(seed, seq_pos, v);
        const double g = -std::log(-std::log(u));
        const double sc = static_cast<double>(logits[v]) * inv_t + g;
        if (sc > best_score) {
            best_score = sc;
            best = static_cast<int32_t>(v);
        }
    }
    return best;
}

/* Exact Fixed-Seed Sampled (T > 0) Tree Path Selection using Coupled Gumbel-Max at exact
 * logical position `start_pos + plan.depth[cur]` -> 100% bit-identical to Pure AR(T, seed)! */
inline BeYTreeWinPath verify_ytree_sampled_gumbel(
    const BeYTreePlan& plan,
    const float* target_logits, /* [plan.num_nodes, V] */
    uint32_t V,
    uint32_t start_pos,
    float temperature,
    uint64_t seed)
{
    BeYTreeWinPath res{};
    if (plan.num_nodes == 0u || target_logits == nullptr || V == 0u) return res;

    uint32_t cur = 0u;
    res.path_nodes[0] = 0u;
    res.path_len = 1u;

    while (true) {
        const uint64_t ar_pos = static_cast<uint64_t>(start_pos) + plan.depth[cur];
        const int32_t sampled = sample_gumbel_max_exact(
            target_logits + static_cast<size_t>(cur) * V, V, temperature, seed, ar_pos);
        res.emitted_toks[res.emitted_count++] = sampled;

        int32_t matched_child = -1;
        for (uint32_t c = cur + 1u; c < plan.num_nodes; ++c) {
            if (plan.parent[c] == static_cast<int32_t>(cur) && plan.token_ids[c] == sampled) {
                matched_child = static_cast<int32_t>(c);
                break;
            }
        }
        if (matched_child < 0) {
            res.win_tail_node = cur;
            break;
        }
        cur = static_cast<uint32_t>(matched_child);
        if (plan.fork_slot[cur] != 0u) res.won_via_branch = true;
        res.path_nodes[res.path_len++] = cur;
        res.accepted_drafts++;
    }
    return res;
}

/* ----------------------------------------------------------------------------
 * 4A. Tree Split-Half RoPE (`k_q4_tree_rope_rows_pdl`)
 *     Uses exact per-node AR position `start_pos + meta.depth[m]`!
 *     Grid: (num_heads, M), Block: 128. Strict single-exit PDL, 0 spills, 0 stack!
 * ---------------------------------------------------------------------------- */
__global__ __launch_bounds__(128, 4) void k_q4_tree_rope_rows_pdl(
    float* __restrict__ qk, /* [M, num_heads, head_dim] updated in-place */
    const __grid_constant__ BeYTreeDevMeta meta,
    uint32_t start_pos,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float    log_theta)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t half_r = rotary_dim >> 1u;

    if (h < num_heads && m < meta.num_nodes && half_r > 0u) {
        const float pos = static_cast<float>(start_pos + meta.depth[m]);
        float* row = qk + (static_cast<size_t>(m) * num_heads + h) * head_dim;
        for (uint32_t p = threadIdx.x; p < half_r; p += 128u) {
            const float exponent = -static_cast<float>(2u * p) / static_cast<float>(rotary_dim);
            const float inv_f = expf(exponent * log_theta);
            float sn = 0.0f, cs = 1.0f;
            detail::sincosf_zerostack(pos * inv_f, &sn, &cs);
            const float x0 = row[p];
            const float x1 = row[p + half_r];
            row[p]          = fmaf(x0, cs, -x1 * sn);
            row[p + half_r] = fmaf(x0, sn,  x1 * cs);
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_tree_rope_rows(
    float* qk,
    const BeYTreePlan& plan,
    uint32_t start_pos,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float rope_theta,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (plan.num_nodes == 0u || num_heads == 0u) return cudaSuccess;
    const BeYTreeDevMeta meta = make_ytree_dev_meta(plan);
    return mtp_launch_pdl(
        stream, dim3(num_heads, plan.num_nodes, 1u), dim3(128u), 0u, enable_pdl,
        k_q4_tree_rope_rows_pdl, qk, meta, start_pos, num_heads, head_dim, rotary_dim, std::log(rope_theta));
}

/* ----------------------------------------------------------------------------
 * 4B. Tree QSA Ancestor-Mask SDPA + Fused Sigmoid Gate (FP8 E4M3 & BF16 KV!)
 *     - Each node `m in [0..M-1]` attends to:
 *         1. Committed prefix `t in [0 .. start_pos - 1]` assigned to warp `(t & 3u)`
 *         2. Tree ancestors `j in [0 .. m]` where `((ancestor_mask[m] >> j) & 1u) != 0`
 *            assigned to warp `((start_pos + depth[j]) & 3u)`!
 *     - Exact AR warp token assignment + ascending order -> LITERAL 0-ULP EQUALITY WITH AR!
 *     - Grid: (num_q_heads, M), Block: 128 (4 warps). Strict single-exit PDL, 0 spills!
 * ---------------------------------------------------------------------------- */
__global__ __launch_bounds__(128, 4) void k_q4_tree_qsa_sdpa_fp8_pdl(
    const float*   __restrict__ q,       /* [M, Hq, Hd] */
    const uint8_t* __restrict__ k_cache, /* [max_seq, Hkv, Hd] */
    const float*   __restrict__ k_scale, /* [max_seq, Hkv, Hd/32] */
    const uint8_t* __restrict__ v_cache, /* [max_seq, Hkv, Hd] */
    const float*   __restrict__ v_scale, /* [max_seq, Hkv, Hd/32] */
    const float*   __restrict__ gate,    /* nullable [M, Hq, Hd] */
    float*         __restrict__ out,     /* [M, Hq, Hd] */
    const __grid_constant__ BeYTreeDevMeta meta,
    uint32_t start_pos,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float    attn_scale)
{
    BE_PDL_ENTRY();
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];

    const uint32_t qh   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gph  = head_dim >> 5u;

    if (qh < num_q_heads && m < meta.num_nodes && num_kv_heads > 0u &&
        head_dim >= 32u && gph <= 8u) {
        const uint32_t gqa   = num_q_heads / num_kv_heads;
        const uint32_t kvh   = qh / gqa;
        const size_t   q_off = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
        const float*   qp    = q + q_off;
        const float*   gp    = gate ? (gate + q_off) : nullptr;
        float*         op    = out + q_off;

        float qv[8];
        float acc[8];
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            qv[g]  = (g < gph) ? __ldg(&qp[g * 32u + lane]) : 0.0f;
            acc[g] = 0.0f;
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;

        auto attend_slot = [&](uint32_t kv_slot) {
            const size_t kv_h = static_cast<size_t>(kv_slot) * num_kv_heads + kvh;
            const size_t kv_b = kv_h * head_dim;
            const size_t s_b  = kv_h * gph;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) {
                    const float kv = detail::fp8_e4m3_to_f32(__ldg(&k_cache[kv_b + g * 32u + lane])) *
                                     __ldg(&k_scale[s_b + g]);
                    dot = fmaf(qv[g], kv, dot);
                }
            }
            const float score = detail::warp_sum_f32(dot) * attn_scale;
            const float m_new = fmaxf(m_max, score);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float beta  = expf(score - m_new);
            l_sum = fmaf(l_sum, alpha, beta);
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) {
                    const float vv = detail::fp8_e4m3_to_f32(__ldg(&v_cache[kv_b + g * 32u + lane])) *
                                     __ldg(&v_scale[s_b + g]);
                    acc[g] = fmaf(acc[g], alpha, beta * vv);
                }
            }
            m_max = m_new;
        };

        /* 1. Committed prefix [0 .. start_pos - 1] */
        for (uint32_t t = warp; t < start_pos; t += 4u) {
            attend_slot(t);
        }
        /* 2. Ancestor tree nodes j in [0 .. m] in exact AR warp partition ((start_pos + depth[j]) & 3u) */
        const uint32_t amask = meta.ancestor_mask[m];
        for (uint32_t j = 0u; j <= m; ++j) {
            if (((amask >> j) & 1u) != 0u) {
                const uint32_t ar_pos = start_pos + meta.depth[j];
                if ((ar_pos & 3u) == warp) {
                    attend_slot(start_pos + j);
                }
            }
        }

        if (lane == 0u) {
            s_m[warp] = m_max;
            s_l[warp] = l_sum;
        }
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (g < gph) s_acc[warp][g * 32u + lane] = acc[g];
        }
        __syncthreads();

        const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float ws0   = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
        const float ws1   = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
        const float ws2   = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
        const float ws3   = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
        const float l_all = s_l[0] * ws0 + s_l[1] * ws1 + s_l[2] * ws2 + s_l[3] * ws3;
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        for (uint32_t d = tid; d < head_dim; d += 128u) {
            float v = (s_acc[0][d] * ws0 + s_acc[1][d] * ws1 +
                       s_acc[2][d] * ws2 + s_acc[3][d] * ws3) * inv_l;
            if (gp != nullptr) v *= detail::sigmoid_f32(__ldg(&gp[d]));
            op[d] = v;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 4) void k_q4_tree_qsa_sdpa_bf16_pdl(
    const float*         __restrict__ q,       /* [M, Hq, Hd] */
    const __nv_bfloat16* __restrict__ k_cache, /* [max_seq, Hkv, Hd] */
    const __nv_bfloat16* __restrict__ v_cache, /* [max_seq, Hkv, Hd] */
    const float*         __restrict__ gate,    /* nullable [M, Hq, Hd] */
    float*               __restrict__ out,     /* [M, Hq, Hd] */
    const __grid_constant__ BeYTreeDevMeta meta,
    uint32_t start_pos,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float    attn_scale)
{
    BE_PDL_ENTRY();
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];

    const uint32_t qh   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gph  = (head_dim + 31u) >> 5u;

    if (qh < num_q_heads && m < meta.num_nodes && num_kv_heads > 0u &&
        head_dim > 0u && gph <= 8u) {
        const uint32_t gqa   = num_q_heads / num_kv_heads;
        const uint32_t kvh   = qh / gqa;
        const size_t   q_off = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
        const float*   qp    = q + q_off;
        const float*   gp    = gate ? (gate + q_off) : nullptr;
        float*         op    = out + q_off;

        float qv[8];
        float acc[8];
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t d = g * 32u + lane;
            qv[g]  = (d < head_dim) ? __ldg(&qp[d]) : 0.0f;
            acc[g] = 0.0f;
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;

        auto attend_slot = [&](uint32_t kv_slot) {
            const size_t kv_b = (static_cast<size_t>(kv_slot) * num_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t d = g * 32u + lane;
                if (d < head_dim) dot = fmaf(qv[g], __bfloat162float(__ldg(&k_cache[kv_b + d])), dot);
            }
            const float score = detail::warp_sum_f32(dot) * attn_scale;
            const float m_new = fmaxf(m_max, score);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float beta  = expf(score - m_new);
            l_sum = fmaf(l_sum, alpha, beta);
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t d = g * 32u + lane;
                if (d < head_dim) acc[g] = fmaf(acc[g], alpha, beta * __bfloat162float(__ldg(&v_cache[kv_b + d])));
            }
            m_max = m_new;
        };

        for (uint32_t t = warp; t < start_pos; t += 4u) {
            attend_slot(t);
        }
        const uint32_t amask = meta.ancestor_mask[m];
        for (uint32_t j = 0u; j <= m; ++j) {
            if (((amask >> j) & 1u) != 0u) {
                const uint32_t ar_pos = start_pos + meta.depth[j];
                if ((ar_pos & 3u) == warp) {
                    attend_slot(start_pos + j);
                }
            }
        }

        if (lane == 0u) {
            s_m[warp] = m_max;
            s_l[warp] = l_sum;
        }
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t d = g * 32u + lane;
            if (d < head_dim) s_acc[warp][d] = acc[g];
        }
        __syncthreads();

        const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float ws0   = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
        const float ws1   = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
        const float ws2   = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
        const float ws3   = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
        const float l_all = s_l[0] * ws0 + s_l[1] * ws1 + s_l[2] * ws2 + s_l[3] * ws3;
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        for (uint32_t d = tid; d < head_dim; d += 128u) {
            float v = (s_acc[0][d] * ws0 + s_acc[1][d] * ws1 +
                       s_acc[2][d] * ws2 + s_acc[3][d] * ws3) * inv_l;
            if (gp != nullptr) v *= detail::sigmoid_f32(__ldg(&gp[d]));
            op[d] = v;
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_tree_qsa_sdpa_fp8(
    const float* q,
    const uint8_t* k_cache, const float* k_scale,
    const uint8_t* v_cache, const float* v_scale,
    const float* gate, float* out,
    const BeYTreePlan& plan, uint32_t start_pos,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, float attn_scale,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (plan.num_nodes == 0u || num_q_heads == 0u) return cudaSuccess;
    const BeYTreeDevMeta meta = make_ytree_dev_meta(plan);
    return mtp_launch_pdl(
        stream, dim3(num_q_heads, plan.num_nodes, 1u), dim3(128u), 0u, enable_pdl,
        k_q4_tree_qsa_sdpa_fp8_pdl, q, k_cache, k_scale, v_cache, v_scale, gate, out,
        meta, start_pos, num_q_heads, num_kv_heads, head_dim, attn_scale);
}

inline cudaError_t launch_q4_tree_qsa_sdpa_bf16(
    const float* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const float* gate, float* out,
    const BeYTreePlan& plan, uint32_t start_pos,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, float attn_scale,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (plan.num_nodes == 0u || num_q_heads == 0u) return cudaSuccess;
    const BeYTreeDevMeta meta = make_ytree_dev_meta(plan);
    return mtp_launch_pdl(
        stream, dim3(num_q_heads, plan.num_nodes, 1u), dim3(128u), 0u, enable_pdl,
        k_q4_tree_qsa_sdpa_bf16_pdl, q, k_cache, v_cache, gate, out,
        meta, start_pos, num_q_heads, num_kv_heads, head_dim, attn_scale);
}

/* ----------------------------------------------------------------------------
 * 4C. In-Place Winning Path KV Cache Gather (`k_q4_tree_kv_gather_pdl`)
 *     - Safely compacts `[start_pos + path_nodes[0..path_len-1]] -> [start_pos + 0..path_len-1]`
 *       in ONE strict-PDL launch with ZERO target replay!
 *     - Handles FP8 KV + scales (kv_kind=0) AND BF16 KV (kv_kind=1) + optional idx_k_cache_f32!
 *     - Topological guarantee `path_nodes[k] >= k` + register/SMEM staging guarantees race-free
 *       in-place gather for ANY winning path!
 *     Grid: (Hkv * ceil(Hd / 256) + (idx_k ? 1 : 0)), Block: 256.
 * ---------------------------------------------------------------------------- */
struct BeYTreeGatherMeta {
    uint32_t path_nodes[BeYTreePlan::kMaxNodes];
    uint32_t path_len;
};

__global__ __launch_bounds__(256, 4) void k_q4_tree_kv_gather_pdl(
    void*  __restrict__ k_cache, /* [max_seq, Hkv, Hd] (uint8_t* FP8 or __nv_bfloat16* BF16) */
    float* __restrict__ k_scale, /* nullable [max_seq, Hkv, Hd/32] */
    void*  __restrict__ v_cache, /* [max_seq, Hkv, Hd] */
    float* __restrict__ v_scale, /* nullable [max_seq, Hkv, Hd/32] */
    float* __restrict__ idx_k,   /* nullable [max_seq, idx_hd] */
    const __grid_constant__ BeYTreeGatherMeta gmeta,
    uint32_t start_pos,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t idx_hd,
    uint32_t kv_is_bf16)
{
    BE_PDL_ENTRY();
    const uint32_t tid     = threadIdx.x;
    const uint32_t kv_len  = num_kv_heads * head_dim;
    const uint32_t kv_blks = (kv_len + 255u) >> 8u;
    const uint32_t gph     = head_dim >> 5u;
    const uint32_t sc_len  = num_kv_heads * gph;

    if (gmeta.path_len > 0u && gmeta.path_len <= BeYTreePlan::kMaxNodes) {
        if (blockIdx.x < kv_blks) {
            const uint32_t elem = blockIdx.x * 256u + tid;
            if (elem < kv_len) {
                if (kv_is_bf16 != 0u) {
                    __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(k_cache);
                    __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(v_cache);
                    /* Topological ascending order: path_nodes[k] >= k -> race-free in-place! */
                    for (uint32_t k = 0u; k < gmeta.path_len; ++k) {
                        const uint32_t src_t = start_pos + gmeta.path_nodes[k];
                        const uint32_t dst_t = start_pos + k;
                        if (src_t != dst_t) {
                            kc[static_cast<size_t>(dst_t) * kv_len + elem] =
                                kc[static_cast<size_t>(src_t) * kv_len + elem];
                            vc[static_cast<size_t>(dst_t) * kv_len + elem] =
                                vc[static_cast<size_t>(src_t) * kv_len + elem];
                        }
                    }
                } else {
                    uint8_t* kc = reinterpret_cast<uint8_t*>(k_cache);
                    uint8_t* vc = reinterpret_cast<uint8_t*>(v_cache);
                    for (uint32_t k = 0u; k < gmeta.path_len; ++k) {
                        const uint32_t src_t = start_pos + gmeta.path_nodes[k];
                        const uint32_t dst_t = start_pos + k;
                        if (src_t != dst_t) {
                            kc[static_cast<size_t>(dst_t) * kv_len + elem] =
                                kc[static_cast<size_t>(src_t) * kv_len + elem];
                            vc[static_cast<size_t>(dst_t) * kv_len + elem] =
                                vc[static_cast<size_t>(src_t) * kv_len + elem];
                        }
                    }
                }
            }
            /* Block 0 also gathers per-group FP8 scales + optional indexer K rows */
            if (blockIdx.x == 0u) {
                if (kv_is_bf16 == 0u && k_scale != nullptr && v_scale != nullptr) {
                    for (uint32_t s = tid; s < sc_len; s += 256u) {
                        for (uint32_t k = 0u; k < gmeta.path_len; ++k) {
                            const uint32_t src_t = start_pos + gmeta.path_nodes[k];
                            const uint32_t dst_t = start_pos + k;
                            if (src_t != dst_t) {
                                k_scale[static_cast<size_t>(dst_t) * sc_len + s] =
                                    k_scale[static_cast<size_t>(src_t) * sc_len + s];
                                v_scale[static_cast<size_t>(dst_t) * sc_len + s] =
                                    v_scale[static_cast<size_t>(src_t) * sc_len + s];
                            }
                        }
                    }
                }
                if (idx_k != nullptr && idx_hd > 0u) {
                    for (uint32_t d = tid; d < idx_hd; d += 256u) {
                        for (uint32_t k = 0u; k < gmeta.path_len; ++k) {
                            const uint32_t src_t = start_pos + gmeta.path_nodes[k];
                            const uint32_t dst_t = start_pos + k;
                            if (src_t != dst_t) {
                                idx_k[static_cast<size_t>(dst_t) * idx_hd + d] =
                                    idx_k[static_cast<size_t>(src_t) * idx_hd + d];
                            }
                        }
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_tree_kv_gather(
    void* k_cache, float* k_scale,
    void* v_cache, float* v_scale,
    float* idx_k,
    const BeYTreeWinPath& win,
    uint32_t start_pos,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t idx_hd,
    bool kv_is_bf16,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (win.path_len <= 1u || num_kv_heads == 0u || head_dim == 0u) return cudaSuccess;
    BeYTreeGatherMeta gm{};
    gm.path_len = win.path_len;
    for (uint32_t k = 0u; k < win.path_len && k < BeYTreePlan::kMaxNodes; ++k) {
        gm.path_nodes[k] = win.path_nodes[k];
    }
    const uint32_t kv_blks = std::max<uint32_t>(1u, (num_kv_heads * head_dim + 255u) >> 8u);
    return mtp_launch_pdl(
        stream, dim3(kv_blks), dim3(256u), 0u, enable_pdl,
        k_q4_tree_kv_gather_pdl, k_cache, k_scale, v_cache, v_scale, idx_k,
        gm, start_pos, num_kv_heads, head_dim, idx_hd, kv_is_bf16 ? 1u : 0u);
}

/* ----------------------------------------------------------------------------
 * 4D. Tree Branching GDN Recurrent Step (`k_q4_tree_gdn_branch_step_pdl`) +
 *     1-Launch Winning-Tail State Commit (`k_q4_tree_gdn_commit_pdl`)
 *     - Block = 256 (`__launch_bounds__(256, 2)` -> 128 regs/th, 2 CTAs/SM, 0 spills, 0 stack!).
 *     - Stage 1 computes causal depthwise conv1d + SiLU + L2-norm across all tree nodes `m < M <= 16`
 *       into SMEM (`s_q[16][128], s_k[16][128], s_v[2][16][128]`, 33.5 KiB); Stage 2 loops `vi = 0, 1`
 *       reusing `rS0[32], rS1[32]` in exact 0-ULP operation order of `k_q4_gdn_conv_step_m1`!
 *     - Keeps linear `parent == m - 1` continuations 100% register-resident (zero reload!) and
 *       switches cleanly to `node_ssm[parent[m]]` on fork children!
 *     - Strict single-exit PDL, 0 register spills, 0 stack frame, WAR=0!
 * Grid: [H_k], Block: 256.
 * ---------------------------------------------------------------------------- */
__global__ __launch_bounds__(256, 2) void k_q4_tree_gdn_branch_step_pdl(
    const float* __restrict__ qkv_raw,      /* [M, conv_dim] PRE-conv */
    const float* __restrict__ conv_w,       /* [conv_dim, conv_k] */
    const float* __restrict__ init_conv_st, /* [conv_dim, conv_k - 1] read-only pre-tree */
    const float* __restrict__ a_proj,       /* [M, H_v] */
    const float* __restrict__ b_proj,       /* [M, H_v] */
    const float* __restrict__ z_gate,       /* [M, H_v * D_v] */
    const float* __restrict__ A_log,        /* [H_v] */
    const float* __restrict__ dt_bias,      /* [H_v] */
    const float* __restrict__ norm_w,       /* [D_v], nullable */
    const float* __restrict__ init_ssm_st,  /* [H_v, D_k, D_v] read-only pre-tree */
    float*       __restrict__ node_conv_st, /* [M, conv_dim, conv_k - 1] per-node post conv_st */
    float*       __restrict__ node_ssm_st,  /* [M, H_v, D_k, D_v] per-node post ssm_st */
    float*       __restrict__ out,          /* [M, H_v * D_v] */
    const __grid_constant__ BeYTreeDevMeta meta,
    uint32_t H_k,
    uint32_t H_v,
    uint32_t D_k,
    uint32_t D_v,
    uint32_t conv_k,
    float    norm_eps,
    uint32_t z_sigmoid,
    uint32_t tiled_v)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[16][128];
    __shared__ float s_k[16][128];
    __shared__ float s_v[2][16][128];
    __shared__ float s_red[128];
    __shared__ float s_bdel[128];
    __shared__ float s_y[128];
    __shared__ float s_wsum[2][4];

    const uint32_t hk = blockIdx.x;
    if (hk < H_k && meta.num_nodes > 0u && meta.num_nodes <= BeYTreePlan::kMaxNodes &&
        H_v == 2u * H_k && D_k == 128u && D_v == 128u && conv_k >= 2u && conv_k <= 8u) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t hi    = tid >> 7u; /* 0: q, v0, j=0..63; 1: k, v1, j=64..127 */
        const uint32_t col   = tid & 127u;
        const uint32_t warp  = col >> 5u;
        const uint32_t lane  = col & 31u;
        const uint32_t j0    = hi << 6u;
        const uint32_t q_dim = H_k * 128u;
        const uint32_t km1   = conv_k - 1u;
        const uint32_t hv0   = (tiled_v != 0u) ? hk         : (2u * hk);
        const uint32_t hv1   = (tiled_v != 0u) ? (hk + H_k) : (2u * hk + 1u);
        const uint32_t ch_qk = (hi == 0u) ? (hk * 128u + col) : (q_dim + hk * 128u + col);
        const uint32_t ch_v  = 2u * q_dim + ((hi == 0u) ? hv0 : hv1) * 128u + col;

        const size_t conv_dim   = static_cast<size_t>(2u * q_dim + H_v * 128u);
        const size_t conv_elems = conv_dim * km1;
        const size_t ssm_elems  = static_cast<size_t>(H_v) * (128u * 128u);
        const size_t v_dim      = static_cast<size_t>(H_v) * 128u;

        /* Stage 1: Causal depthwise conv1d + SiLU + L2-norm across all tree nodes m = 0..num_nodes-1 */
        #pragma unroll 1
        for (uint32_t m = 0u; m < meta.num_nodes; ++m) {
            const int32_t par = meta.parent[m];
            {
                const float  x_cur  = __ldg(&qkv_raw[static_cast<size_t>(m) * conv_dim + ch_qk]);
                const float* cw     = conv_w + static_cast<size_t>(ch_qk) * conv_k;
                const float* cs_in  = (par < 0)
                    ? (init_conv_st + static_cast<size_t>(ch_qk) * km1)
                    : (node_conv_st + static_cast<size_t>(par) * conv_elems + static_cast<size_t>(ch_qk) * km1);
                float* cs_out = node_conv_st + static_cast<size_t>(m) * conv_elems + static_cast<size_t>(ch_qk) * km1;
                float cacc = 0.0f;
                for (uint32_t k = 0u; k < km1; ++k) {
                    const float sv = cs_in[k];
                    cacc = fmaf(sv, __ldg(&cw[k]), cacc);
                    if (k + 1u < km1) cs_out[k] = cs_in[k + 1u];
                }
                cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
                cs_out[km1 - 1u] = x_cur;
                const float act_v = detail::silu_f32(cacc);
                if (hi == 0u) {
                    s_q[m][col] = act_v;
                    const float ws = detail::warp_sum_f32(act_v * act_v);
                    if (lane == 0u) s_wsum[0][warp] = ws;
                } else {
                    s_k[m][col] = act_v;
                    const float ws = detail::warp_sum_f32(act_v * act_v);
                    if (lane == 0u) s_wsum[1][warp] = ws;
                }
            }
            {
                const float  x_cur  = __ldg(&qkv_raw[static_cast<size_t>(m) * conv_dim + ch_v]);
                const float* cw     = conv_w + static_cast<size_t>(ch_v) * conv_k;
                const float* cs_in  = (par < 0)
                    ? (init_conv_st + static_cast<size_t>(ch_v) * km1)
                    : (node_conv_st + static_cast<size_t>(par) * conv_elems + static_cast<size_t>(ch_v) * km1);
                float* cs_out = node_conv_st + static_cast<size_t>(m) * conv_elems + static_cast<size_t>(ch_v) * km1;
                float cacc = 0.0f;
                for (uint32_t k = 0u; k < km1; ++k) {
                    const float sv = cs_in[k];
                    cacc = fmaf(sv, __ldg(&cw[k]), cacc);
                    if (k + 1u < km1) cs_out[k] = cs_in[k + 1u];
                }
                cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
                cs_out[km1 - 1u] = x_cur;
                s_v[hi][m][col] = detail::silu_f32(cacc);
            }
            __syncthreads();

            if (hi == 0u) {
                const float q_tot = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
                s_q[m][col] *= rsqrtf(q_tot + 1e-6f) * 0.08838834764831845f;
            } else {
                const float k_tot = (s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3]);
                s_k[m][col] *= rsqrtf(k_tot + 1e-6f);
            }
            __syncthreads();
        }

        /* Stage 2: Tree-branching GDN recurrence across vi = 0, 1 reusing rS0[32], rS1[32] */
        float rS0[32];
        float rS1[32];
        #pragma unroll 1
        for (uint32_t vi = 0u; vi < 2u; ++vi) {
            const uint32_t hv = (vi == 0u) ? hv0 : hv1;
            int32_t loaded_state_node = -2;

            #pragma unroll 1
            for (uint32_t m = 0u; m < meta.num_nodes; ++m) {
                const int32_t par = meta.parent[m];
                if (loaded_state_node != par) {
                    const float* src_S = (par < 0)
                        ? (init_ssm_st + static_cast<size_t>(hv) * (128u * 128u))
                        : (node_ssm_st + static_cast<size_t>(par) * ssm_elems + static_cast<size_t>(hv) * (128u * 128u));
                    #pragma unroll
                    for (uint32_t u = 0u; u < 32u; ++u) rS0[u] = src_S[(j0 + u) * 128u + col];
                    #pragma unroll
                    for (uint32_t u = 0u; u < 32u; ++u) rS1[u] = src_S[(j0 + 32u + u) * 128u + col];
                    loaded_state_node = par;
                }

                const float a_val = __ldg(&a_proj[static_cast<size_t>(m) * H_v + hv]) + __ldg(&dt_bias[hv]);
                const float sp    = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
                const float dec   = expf(-expf(__ldg(&A_log[hv])) * sp);
                const float beta  = detail::sigmoid_f32(__ldg(&b_proj[static_cast<size_t>(m) * H_v + hv]));

                float pred_h = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = rS0[u] * dec;
                    rS0[u] = sv;
                    pred_h = fmaf(s_k[m][j0 + u], sv, pred_h);
                }
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = rS1[u] * dec;
                    rS1[u] = sv;
                    pred_h = fmaf(s_k[m][j0 + 32u + u], sv, pred_h);
                }

                if (hi == 1u) s_red[col] = pred_h;
                __syncthreads();
                if (hi == 0u) s_bdel[col] = beta * (s_v[vi][m][col] - (pred_h + s_red[col]));
                __syncthreads();
                const float bdel = s_bdel[col];
                __syncthreads();

                float* dst_S = node_ssm_st + static_cast<size_t>(m) * ssm_elems + static_cast<size_t>(hv) * (128u * 128u);
                float y_h = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = fmaf(s_k[m][j0 + u], bdel, rS0[u]);
                    rS0[u] = sv;
                    dst_S[(j0 + u) * 128u + col] = sv;
                    y_h = fmaf(s_q[m][j0 + u], sv, y_h);
                }
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = fmaf(s_k[m][j0 + 32u + u], bdel, rS1[u]);
                    rS1[u] = sv;
                    dst_S[(j0 + 32u + u) * 128u + col] = sv;
                    y_h = fmaf(s_q[m][j0 + 32u + u], sv, y_h);
                }
                loaded_state_node = static_cast<int32_t>(m);

                if (hi == 1u) s_red[col] = y_h;
                __syncthreads();

                if (hi == 0u) {
                    const float y  = y_h + s_red[col];
                    const float ws = detail::warp_sum_f32(y * y);
                    if (lane == 0u) s_wsum[0][warp] = ws;
                    s_y[col] = y;
                }
                __syncthreads();

                if (hi == 0u) {
                    const float y_tot   = (s_wsum[0][0] + s_wsum[0][1]) +
                                          (s_wsum[0][2] + s_wsum[0][3]);
                    const float inv_rms = rsqrtf(y_tot * (1.0f / 128.0f) + norm_eps);
                    const float nw      = norm_w ? __ldg(&norm_w[col]) : 1.0f;
                    const size_t oidx   = static_cast<size_t>(m) * v_dim + static_cast<size_t>(hv) * 128u + col;
                    const float zv      = __ldg(&z_gate[oidx]);
                    const float gv      = (z_sigmoid != 0u) ? detail::sigmoid_f32(zv) : detail::silu_f32(zv);
                    out[oidx] = (s_y[col] * inv_rms * nw) * gv;
                }
                __syncthreads();
            }
        }
    }
    BE_PDL_TAIL();
}

/* 1-Launch Zero-Replay Winning-Tail GDN State Commit (`node_ssm[win_tail] -> live state`).
 * Grid: [ceil((conv_elems + ssm_elems) / 256)], Block: 256. Strict single-exit PDL. */
__global__ __launch_bounds__(256, 4) void k_q4_tree_gdn_commit_pdl(
    const float* __restrict__ node_conv_st,
    const float* __restrict__ node_ssm_st,
    float*       __restrict__ live_conv_st,
    float*       __restrict__ live_ssm_st,
    uint32_t win_tail_node,
    size_t   conv_elems,
    size_t   ssm_elems)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx < conv_elems) {
        live_conv_st[idx] = node_conv_st[static_cast<size_t>(win_tail_node) * conv_elems + idx];
    } else {
        const size_t si = idx - conv_elems;
        if (si < ssm_elems) {
            live_ssm_st[si] = node_ssm_st[static_cast<size_t>(win_tail_node) * ssm_elems + si];
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_tree_gdn_branch_step(
    const float* qkv_raw, const float* conv_w, const float* init_conv_st,
    const float* a_proj, const float* b_proj, const float* z_gate,
    const float* A_log, const float* dt_bias, const float* norm_w,
    const float* init_ssm_st,
    float* node_conv_st, float* node_ssm_st, float* out,
    const BeYTreePlan& plan,
    uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v, uint32_t conv_k,
    float norm_eps, uint32_t z_sigmoid, uint32_t tiled_v,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (plan.num_nodes == 0u || H_k == 0u) return cudaSuccess;
    const BeYTreeDevMeta meta = make_ytree_dev_meta(plan);
    return mtp_launch_pdl(
        stream, dim3(H_k), dim3(256u), 0u, enable_pdl,
        k_q4_tree_gdn_branch_step_pdl,
        qkv_raw, conv_w, init_conv_st, a_proj, b_proj, z_gate,
        A_log, dt_bias, norm_w, init_ssm_st, node_conv_st, node_ssm_st, out,
        meta, H_k, H_v, D_k, D_v, conv_k, norm_eps, z_sigmoid, tiled_v);
}

inline cudaError_t launch_q4_tree_gdn_commit(
    const float* node_conv_st, const float* node_ssm_st,
    float* live_conv_st, float* live_ssm_st,
    uint32_t win_tail_node, size_t conv_elems, size_t ssm_elems,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    const size_t tot = conv_elems + ssm_elems;
    if (tot == 0u) return cudaSuccess;
    return mtp_launch_pdl(
        stream, dim3(static_cast<uint32_t>((tot + 255u) >> 8u)), dim3(256u), 0u, enable_pdl,
        k_q4_tree_gdn_commit_pdl,
        node_conv_st, node_ssm_st, live_conv_st, live_ssm_st,
        win_tail_node, conv_elems, ssm_elems);
}

/* ============================================================================
 * 5. Zero-Ramp Load-Time Prewarm Configuration Helper
 * ============================================================================ */

struct BeSpecPrewarmConfig {
    static constexpr uint32_t kNumRungs = 5u;
    uint32_t widths[kNumRungs] = { 1u, 2u, 4u, 6u, 8u };

    static bool env_enabled() {
        const char* v = std::getenv("BE_SPEC_PREWARM");
        return !(v != nullptr && v[0] == '0');
    }
};

} // namespace bloodengine::spark::mtp
