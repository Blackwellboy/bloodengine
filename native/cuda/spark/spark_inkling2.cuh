/*
 * spark_inkling2.cuh — Zero-Spill 4-Arch Blackwell CUDA Kernel Suite for Inkling-2-Mini
 *                      (`inkling2_loop`: 3-Pass Recurrent Looped Transformer + `AttnRes` +
 *                       `LoopCD` + Custom Relative-Bias Sink Attention + Interleaved SiTU MoE +
 *                       Native `mtp.safetensors` RNN-Hidden Drafter).
 *
 * All kernels satisfy:
 *   - 4-Arch Blackwell (`sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`):
 *     0 warnings (`-Werror=all-warnings`), 0 bytes stack frame, 0 bytes spills, 0 `__half2`
 *   - Strict single-exit Programmatic Dependent Launch (`BE_PDL_ENTRY()` / `BE_PDL_TAIL()`)
 *   - Non-volatile `LDG.128.NA` (`load_u4_l1_noalloc`) streaming weight loads
 *   - Law-7 `0-ULP` exact parity across `M = 1..16` (decode == speculative verify)
 *   - Dynamic-position (`d_start_pos`) CUDA Graph capture support (`M = 1..16`)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../common/be_quant_math.cuh"

namespace bloodengine::spark::inkling2 {

using namespace bloodengine::cuda_math;

static constexpr uint32_t kInk2MaxResSrc   = 6u;
static constexpr uint32_t kInk2MaxTopK     = 16u;
static constexpr uint32_t kInk2MaxRouterE  = 512u;
static constexpr uint32_t kInk2MaxConvK    = 4u;
static constexpr uint32_t kInk2MaxHeadDim  = 128u;
static constexpr uint32_t kInk2MaxRelDim   = 32u;
static constexpr uint32_t kInk2MaxSplits   = 16u;
static constexpr uint32_t kInk2TcBM        = 64u;
static constexpr uint32_t kInk2TcBN        = 64u;
static constexpr uint32_t kInk2TcBK        = 64u;
static constexpr uint32_t kInk2TcLd        = 72u; /* 144B: 16B aligned, 0-bank-conflict ldmatrix */

template <typename KernelFn, typename... Args>
static inline cudaError_t ink2_pdl_launch(
    cudaStream_t stream, dim3 grid, dim3 block, size_t smem_bytes, bool enable_pdl,
    KernelFn kernel, Args... args)
{
    if (enable_pdl) {
        return be_launch_pdl(stream, grid, block, smem_bytes, true, kernel, args...);
    }
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
}

/* Exact bitwise E4M3FN byte -> FP32 (0 stack, 0 __half2, exact subnormals & NaN->0) */
__device__ __forceinline__ float ink2_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24u;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3u) & 0xFu;
    const uint32_t man  = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * 0.001953125f; /* man * 2^-9 */
        return __uint_as_float(__float_as_uint(mag) | sign);
    }
    if (exp == 15u && man == 7u) return 0.0f;
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (man << 20u));
}

/* Hardware E4M3FNx2 -> float2 (cvt.rn.f16x2.e4m3x2 on sm_89+, 0 FP16 arithmetic, 0-ULP exact for finite scales) */
__device__ __forceinline__ float2 ink2_e4m3x2_to_f32x2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(
        ink2_e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)),
        ink2_e4m3_to_f32(static_cast<uint8_t>(pair >> 8u)));
#endif
}

/* Exact UE8M0 byte -> FP32 (code 0 -> 2^-127 subnormal, c -> 2^(c-127)) */
__device__ __forceinline__ float ink2_ue8m0_to_f32(uint8_t e) {
    return __uint_as_float((e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u));
}

/* Exact E2M1 nibble -> FP32 (branchless 0-SMEM register LUT: [0,1,2,3,4,6,8,12]*0.5) */
__device__ __forceinline__ float ink2_e2m1_to_f32(uint32_t q) {
    const uint32_t mag2 = (0xC8643210u >> ((q & 7u) << 2u)) & 0xFu;
    const float v = static_cast<float>(mag2) * 0.5f;
    return (q & 8u) ? -v : v;
}

/* Hardware Blackwell E2M1x8 -> float[8] (4x cvt.rn.f16x2.e2m1x2, ZERO I2F, ZERO FP16 math, 0-ULP exact!) */
__device__ __forceinline__ void ink2_e2m1x8_to_f32x8(uint32_t w4b, float (&wf)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 h;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h.x), "=r"(h.y), "=r"(h.z), "=r"(h.w) : "r"(w4b));
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&h.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&h.w));
    wf[0] = p0.x; wf[1] = p0.y; wf[2] = p1.x; wf[3] = p1.y;
    wf[4] = p2.x; wf[5] = p2.y; wf[6] = p3.x; wf[7] = p3.y;
#else
    wf[0] = ink2_e2m1_to_f32( w4b         & 15u);
    wf[1] = ink2_e2m1_to_f32((w4b >>  4u) & 15u);
    wf[2] = ink2_e2m1_to_f32((w4b >>  8u) & 15u);
    wf[3] = ink2_e2m1_to_f32((w4b >> 12u) & 15u);
    wf[4] = ink2_e2m1_to_f32((w4b >> 16u) & 15u);
    wf[5] = ink2_e2m1_to_f32((w4b >> 20u) & 15u);
    wf[6] = ink2_e2m1_to_f32((w4b >> 24u) & 15u);
    wf[7] = ink2_e2m1_to_f32((w4b >> 28u) & 15u);
#endif
}

/* Hardware Blackwell FP32x2 -> E2M1x2 (packed low/high nibbles in low byte) */
__device__ __forceinline__ uint32_t ink2_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out = 0u;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    auto q1 = [](float x) -> uint32_t {
        const uint32_t s = (x < 0.0f) ? 8u : 0u;
        const float a = fabsf(x);
        const uint32_t m = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u :
                           (a < 1.75f) ? 3u : (a <= 2.50f) ? 4u : (a < 3.50f) ? 5u :
                           (a <= 5.00f) ? 6u : 7u;
        return s | m;
    };
    return q1(lo) | (q1(hi) << 4u);
#endif
}

/* Exact FP32 -> E4M3FN byte (hardware PTX on sm_89+, exact clamp [-448, 448], 0 __half2) */
__device__ __forceinline__ uint8_t ink2_f32_to_e4m3(float v) {
    const float c = fminf(fmaxf(v, -448.0f), 448.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out16 = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out16) : "f"(0.0f), "f"(c));
    return static_cast<uint8_t>(out16 & 0xFFu);
#else
    __nv_fp8_e4m3 q(c);
    uint8_t b = 0u;
    memcpy(&b, &q, 1);
    return b;
#endif
}

__device__ __forceinline__ uint8_t ink2_f32_to_ue4m3(float v) {
    const float c = fminf(fmaxf(v, 0.0f), 448.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out16 = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out16) : "f"(0.0f), "f"(c));
    return static_cast<uint8_t>(out16 & 0x7Fu);
#else
    __nv_fp8_e4m3 q(c);
    uint8_t b = 0u;
    memcpy(&b, &q, 1);
    return static_cast<uint8_t>(b & 0x7Fu);
#endif
}

/* Non-volatile streaming 128-bit float4 load (LDG.128.NA) */
__device__ __forceinline__ float4 ink2_load_f4_na(const float4* base, size_t idx) {
    const uint4 u = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(base), idx);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

/* Streaming L1-bypass + L2 256B prefetch 128-bit load for cold MoE weight matrices */
__device__ __forceinline__ uint4 ink2_load_u4_na_l2_256(const uint4* ptr, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr + idx));
    return v;
#else
    return load_u4_l1_noalloc(ptr, idx);
#endif
}

/* Hardware 128-bit relaxed global float4 reduction (sm_90+) */
__device__ __forceinline__ void ink2_red_add_f32x4(float* addr, float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(addr), "f"(f0), "f"(f1), "f"(f2), "f"(f3));
#else
    atomicAdd(addr + 0, f0); atomicAdd(addr + 1, f1);
    atomicAdd(addr + 2, f2); atomicAdd(addr + 3, f3);
#endif
}

/* Cached host check for sm_120a / sm_121a (native OMMA.SF & QMMA.SF) */
static inline bool ink2_is_sm12x() {
    static int cached[16] = {0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int st = cached[dev];
    if (st == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 12) {
            st = 1;
        } else {
            st = -1;
        }
        cached[dev] = st;
    }
    return st > 0;
}

__device__ __forceinline__ uint32_t ink2_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out = 0u;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return static_cast<uint32_t>(f32_to_bf16_bits_rn(a)) |
           (static_cast<uint32_t>(f32_to_bf16_bits_rn(b)) << 16u);
#endif
}

__device__ __forceinline__ float ink2_situ_f32(
    float g, float u, float gate_cap, float inv_gcap, float up_cap, float inv_ucap)
{
    const float sg = sigmoid_f32(g);
    const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g * inv_gcap)) : g;
    const float uc = (up_cap   > 0.0f) ? (up_cap   * tanhf(u * inv_ucap)) : u;
    return gc * sg * uc;
}

__device__ __forceinline__ float ink2_block_sum_256(float v) {
    __shared__ float s_ws[8];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const float ws = warp_reduce_sum(v);
    if (lane == 0u) s_ws[warp] = ws;
    __syncthreads();
    const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                      ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
    __syncthreads();
    return tot;
}

__device__ __forceinline__ void ink2_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void ink2_ldmatrix_x2(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void ink2_ldmatrix_x2_trans(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

/* ============================================================================
 * SUITE 1: Embedding + Norm, Residual Utilities, AttnRes Mixing,
 *          Loop Controllers & LoopCD
 * ============================================================================ */

/* Fused Embedding Lookup (BF16/F16/F32) + embed_norm RMSNorm (no sqrt(D) scale).
 * Grid = M, Block = 256. Law-7 0-ULP for all M. */
__global__ __launch_bounds__(256, 4)
void k_ink2_embed_rmsnorm_pdl(
    const void*    __restrict__ embed_w,   /* [V, D] */
    const float*   __restrict__ norm_w,    /* [D] nullable */
    const int32_t* __restrict__ ids,       /* [M] */
    float*         __restrict__ out,       /* [M, D] */
    uint32_t M, uint32_t D, uint32_t dtype, /* 0=F32, 1=BF16, 2=F16 */
    float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && D > 0u) {
        const size_t tok = static_cast<size_t>(ids[m]);
        const size_t row_off = tok * D;
        float* dst = out + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            float v = 0.0f;
            if (dtype == 0u)      v = reinterpret_cast<const float*>(embed_w)[row_off + d];
            else if (dtype == 1u) v = bf16_to_f32_exact(reinterpret_cast<const __nv_bfloat16*>(embed_w)[row_off + d]);
            else                  v = __half2float(reinterpret_cast<const __half*>(embed_w)[row_off + d]);
            dst[d] = v;
            sq = fmaf(v, v, sq);
        }
        const float tot = ink2_block_sum_256(sq);
        const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float nw = norm_w ? __ldg(&norm_w[d]) : 1.0f;
            dst[d] = dst[d] * inv * nw;
        }
    }
    BE_PDL_TAIL();
}

/* General RMSNorm across M rows of width D (1-pass float4 reg-cached for aligned D<=3072 + odd-D fallback).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_rmsnorm_rows_pdl(
    const float* __restrict__ x,
    const float* __restrict__ gamma, /* nullable -> 1.0 */
    float*       __restrict__ y,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_ws[8];
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M && D > 0u) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float*       yr = y + static_cast<size_t>(m) * D;
        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(yr) & 15ULL) == 0ULL) &&
                             (gamma == nullptr || ((reinterpret_cast<uintptr_t>(gamma) & 15ULL) == 0ULL));
        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const float4* xr4 = reinterpret_cast<const float4*>(xr);
            const float4* g4  = reinterpret_cast<const float4*>(gamma);
            float4*       yr4 = reinterpret_cast<float4*>(yr);
            float4 reg[3];
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 v = ink2_load_f4_na(xr4, i);
                    reg[it] = v;
                    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
                }
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 v = reg[it];
                    if (g4 != nullptr) {
                        const float4 gw = __ldg(g4 + i);
                        yr4[i] = make_float4(v.x * inv * gw.x, v.y * inv * gw.y,
                                             v.z * inv * gw.z, v.w * inv * gw.w);
                    } else {
                        yr4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                    }
                }
            }
        } else {
            float sq = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float v = xr[d];
                sq = fmaf(v, v, sq);
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            for (uint32_t d = tid; d < D; d += 256u) {
                const float nw = gamma ? __ldg(&gamma[d]) : 1.0f;
                yr[d] = xr[d] * inv * nw;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Elementwise FP32 add: out[i] = a[i] + b[i]. Grid = ceil(n/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_add_f32_pdl(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float*       __restrict__ out,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
    BE_PDL_TAIL();
}

/* Capture one target tap [M, D] into [M, n_taps, D] at tap_slot. Grid = (ceil(D/256), M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_capture_tap_pdl(
    const float* __restrict__ src,
    float*       __restrict__ tap_buf,
    uint32_t M, uint32_t D, uint32_t n_taps, uint32_t tap_slot)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (m < M && d < D && tap_slot < n_taps) {
        tap_buf[(static_cast<size_t>(m) * n_taps + tap_slot) * D + d] =
            src[static_cast<size_t>(m) * D + d];
    }
    BE_PDL_TAIL();
}

/* Fused 1-Kernel AttnRes Depth-Attention Residual Pooling (+ optional fused RMSNorm):
 *   Vectorized float4 2-sweep (1x L1-cached DRAM read per source + 1x fused mix/norm write,
 *   ONLY 3 CTA barriers total instead of ~35!) for aligned D <= 3072, + exact odd-D fallback.
 *   Grid = M, Block = 256. Strictly Law-7 0-ULP across ALL M! */
__global__ __launch_bounds__(256, 4)
void k_ink2_attn_res_mix_pdl(
    const float* __restrict__ s0,
    const float* __restrict__ s1,
    const float* __restrict__ s2,
    const float* __restrict__ s3,
    const float* __restrict__ s4,
    const float* __restrict__ s5,
    uint32_t num_src,
    const float* __restrict__ queries, /* [Q, D] F32 */
    uint32_t Q,                        /* 1 or 3 */
    const float* __restrict__ g0,      /* nullable [D] */
    const float* __restrict__ g1,      /* nullable [D] */
    const float* __restrict__ g2,      /* nullable [D] */
    float*       __restrict__ o0,      /* [M, D] */
    float*       __restrict__ o1,      /* nullable [M, D] */
    float*       __restrict__ o2,      /* nullable [M, D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_ws1[kInk2MaxResSrc][4][8]; /* [src][0=sq, 1..3=dot_q][warp] */
    __shared__ float s_coef[3][kInk2MaxResSrc];   /* [q][src] = softmax(q,s) * inv_rms(s) */
    __shared__ float s_ws2[3][8];                 /* [q][warp] = sq_mix for fused RMSNorm */
    __shared__ float s_inv_tmp[kInk2MaxResSrc];
    __shared__ float s_lg_tmp[kInk2MaxResSrc];
    __shared__ float s_ex_tmp[kInk2MaxResSrc];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && D > 0u && num_src > 0u && num_src <= kInk2MaxResSrc && Q > 0u && Q <= 3u) {
        const size_t row_off = static_cast<size_t>(m) * D;
        const float* p0 = s0 ? (s0 + row_off) : nullptr;
        const float* p1 = s1 ? (s1 + row_off) : nullptr;
        const float* p2 = s2 ? (s2 + row_off) : nullptr;
        const float* p3 = s3 ? (s3 + row_off) : nullptr;
        const float* p4 = s4 ? (s4 + row_off) : nullptr;
        const float* p5 = s5 ? (s5 + row_off) : nullptr;
        float* d0 = o0 ? (o0 + row_off) : nullptr;
        float* d1 = o1 ? (o1 + row_off) : nullptr;
        float* d2 = o2 ? (o2 + row_off) : nullptr;

        auto get_src = [&](uint32_t s) -> const float* {
            return (s == 0u) ? p0 : ((s == 1u) ? p1 : ((s == 2u) ? p2 :
                   ((s == 3u) ? p3 : ((s == 4u) ? p4 : p5))));
        };

        const float inv_D = 1.0f / static_cast<float>(D);
        const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

        auto aligned16 = [](const void* ptr) -> bool {
            return (ptr == nullptr) || ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL);
        };
        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             aligned16(p0) && aligned16(p1) && aligned16(p2) &&
                             aligned16(p3) && aligned16(p4) && aligned16(p5) &&
                             aligned16(queries) && aligned16(g0) && aligned16(g1) && aligned16(g2) &&
                             aligned16(d0) && aligned16(d1) && aligned16(d2);

        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const float4* q0_4 = reinterpret_cast<const float4*>(queries);
            const float4* q1_4 = (Q >= 2u) ? reinterpret_cast<const float4*>(queries + static_cast<size_t>(D)) : nullptr;
            const float4* q2_4 = (Q >= 3u) ? reinterpret_cast<const float4*>(queries + 2ULL * D) : nullptr;

            /* Pass 1: Read each source ONCE (L1-cached float4), accumulate sq AND all Q dots simultaneously! */
            for (uint32_t s = 0u; s < num_src; ++s) {
                const float4* xp4 = reinterpret_cast<const float4*>(get_src(s));
                float sq = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
                #pragma unroll
                for (uint32_t it = 0u; it < 3u; ++it) {
                    const uint32_t i = tid + it * 256u;
                    if (i < d4) {
                        const float4 xv = __ldg(xp4 + i);
                        sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
                        const float4 qv0 = __ldg(q0_4 + i);
                        dt0 = fmaf(qv0.x, xv.x, fmaf(qv0.y, xv.y, fmaf(qv0.z, xv.z, fmaf(qv0.w, xv.w, dt0))));
                        if (Q >= 2u) {
                            const float4 qv1 = __ldg(q1_4 + i);
                            dt1 = fmaf(qv1.x, xv.x, fmaf(qv1.y, xv.y, fmaf(qv1.z, xv.z, fmaf(qv1.w, xv.w, dt1))));
                        }
                        if (Q >= 3u) {
                            const float4 qv2 = __ldg(q2_4 + i);
                            dt2 = fmaf(qv2.x, xv.x, fmaf(qv2.y, xv.y, fmaf(qv2.z, xv.z, fmaf(qv2.w, xv.w, dt2))));
                        }
                    }
                }
                const float w_sq  = warp_reduce_sum(sq);
                const float w_dt0 = warp_reduce_sum(dt0);
                const float w_dt1 = (Q >= 2u) ? warp_reduce_sum(dt1) : 0.0f;
                const float w_dt2 = (Q >= 3u) ? warp_reduce_sum(dt2) : 0.0f;
                if (lane == 0u) {
                    s_ws1[s][0][warp] = w_sq;
                    s_ws1[s][1][warp] = w_dt0;
                    if (Q >= 2u) s_ws1[s][2][warp] = w_dt1;
                    if (Q >= 3u) s_ws1[s][3][warp] = w_dt2;
                }
            }
            __syncthreads();

            /* Compute all inv_rms[s] and softmax coefficients s_coef[q][s] in ONE barrier! */
            if (tid == 0u) {
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float tot_sq = ((s_ws1[s][0][0] + s_ws1[s][0][1]) + (s_ws1[s][0][2] + s_ws1[s][0][3])) +
                                         ((s_ws1[s][0][4] + s_ws1[s][0][5]) + (s_ws1[s][0][6] + s_ws1[s][0][7]));
                    s_inv_tmp[s] = rsqrtf(tot_sq * inv_D + eps);
                }
                for (uint32_t q = 0u; q < Q; ++q) {
                    float mx = -CUDART_INF_F;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float tot_d = ((s_ws1[s][q + 1u][0] + s_ws1[s][q + 1u][1]) + (s_ws1[s][q + 1u][2] + s_ws1[s][q + 1u][3])) +
                                            ((s_ws1[s][q + 1u][4] + s_ws1[s][q + 1u][5]) + (s_ws1[s][q + 1u][6] + s_ws1[s][q + 1u][7]));
                        const float l = tot_d * s_inv_tmp[s] * inv_sqrt_D;
                        s_lg_tmp[s] = l;
                        mx = fmaxf(mx, l);
                    }
                    float sum_e = 0.0f;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float e = expf(s_lg_tmp[s] - mx);
                        s_ex_tmp[s] = e;
                        sum_e += e;
                    }
                    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(num_src));
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        s_coef[q][s] = (s_ex_tmp[s] * inv_sum) * s_inv_tmp[s];
                    }
                }
            }
            __syncthreads();

            /* Pass 2: Fused register-cached value mix + RMSNorm -> SINGLE coalesced float4 store! */
            if (Q == 1u) {
                float4 a0[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float c0 = s_coef[0][s];
                    const float4* xp4 = reinterpret_cast<const float4*>(get_src(s));
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) {
                            const float4 xv = __ldg(xp4 + i);
                            a0[it].x = fmaf(c0, xv.x, a0[it].x);
                            a0[it].y = fmaf(c0, xv.y, a0[it].y);
                            a0[it].z = fmaf(c0, xv.z, a0[it].z);
                            a0[it].w = fmaf(c0, xv.w, a0[it].w);
                        }
                    }
                }
                float4* dst0 = reinterpret_cast<float4*>(d0);
                if (g0 != nullptr) {
                    float sq0 = 0.0f;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        if (tid + it * 256u < d4) {
                            sq0 = fmaf(a0[it].x, a0[it].x, fmaf(a0[it].y, a0[it].y,
                                  fmaf(a0[it].z, a0[it].z, fmaf(a0[it].w, a0[it].w, sq0))));
                        }
                    }
                    const float w0 = warp_reduce_sum(sq0);
                    if (lane == 0u) s_ws2[0][warp] = w0;
                    __syncthreads();
                    const float tot0 = ((s_ws2[0][0] + s_ws2[0][1]) + (s_ws2[0][2] + s_ws2[0][3])) +
                                       ((s_ws2[0][4] + s_ws2[0][5]) + (s_ws2[0][6] + s_ws2[0][7]));
                    const float inv0 = rsqrtf(tot0 * inv_D + eps);
                    const float4* gam0 = reinterpret_cast<const float4*>(g0);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) {
                            const float4 gw = __ldg(gam0 + i);
                            dst0[i] = make_float4(a0[it].x * inv0 * gw.x, a0[it].y * inv0 * gw.y,
                                                  a0[it].z * inv0 * gw.z, a0[it].w * inv0 * gw.w);
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) dst0[i] = a0[it];
                    }
                }
            } else {
                /* Q == 2 or Q == 3: read each L1-cached source ONCE across all Q mixes! */
                float4 a0[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
                float4 a1[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
                float4 a2[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float c0 = s_coef[0][s];
                    const float c1 = (Q >= 2u) ? s_coef[1][s] : 0.0f;
                    const float c2 = (Q >= 3u) ? s_coef[2][s] : 0.0f;
                    const float4* xp4 = reinterpret_cast<const float4*>(get_src(s));
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) {
                            const float4 xv = __ldg(xp4 + i);
                            a0[it].x = fmaf(c0, xv.x, a0[it].x); a0[it].y = fmaf(c0, xv.y, a0[it].y);
                            a0[it].z = fmaf(c0, xv.z, a0[it].z); a0[it].w = fmaf(c0, xv.w, a0[it].w);
                            if (Q >= 2u) {
                                a1[it].x = fmaf(c1, xv.x, a1[it].x); a1[it].y = fmaf(c1, xv.y, a1[it].y);
                                a1[it].z = fmaf(c1, xv.z, a1[it].z); a1[it].w = fmaf(c1, xv.w, a1[it].w);
                            }
                            if (Q >= 3u) {
                                a2[it].x = fmaf(c2, xv.x, a2[it].x); a2[it].y = fmaf(c2, xv.y, a2[it].y);
                                a2[it].z = fmaf(c2, xv.z, a2[it].z); a2[it].w = fmaf(c2, xv.w, a2[it].w);
                            }
                        }
                    }
                }
                const bool any_gam = (g0 != nullptr) || (Q >= 2u && g1 != nullptr) || (Q >= 3u && g2 != nullptr);
                float inv0 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
                if (any_gam) {
                    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        if (tid + it * 256u < d4) {
                            if (g0 != nullptr)
                                sq0 = fmaf(a0[it].x, a0[it].x, fmaf(a0[it].y, a0[it].y, fmaf(a0[it].z, a0[it].z, fmaf(a0[it].w, a0[it].w, sq0))));
                            if (Q >= 2u && g1 != nullptr)
                                sq1 = fmaf(a1[it].x, a1[it].x, fmaf(a1[it].y, a1[it].y, fmaf(a1[it].z, a1[it].z, fmaf(a1[it].w, a1[it].w, sq1))));
                            if (Q >= 3u && g2 != nullptr)
                                sq2 = fmaf(a2[it].x, a2[it].x, fmaf(a2[it].y, a2[it].y, fmaf(a2[it].z, a2[it].z, fmaf(a2[it].w, a2[it].w, sq2))));
                        }
                    }
                    const float w0 = (g0 != nullptr) ? warp_reduce_sum(sq0) : 0.0f;
                    const float w1 = (Q >= 2u && g1 != nullptr) ? warp_reduce_sum(sq1) : 0.0f;
                    const float w2 = (Q >= 3u && g2 != nullptr) ? warp_reduce_sum(sq2) : 0.0f;
                    if (lane == 0u) { s_ws2[0][warp] = w0; s_ws2[1][warp] = w1; s_ws2[2][warp] = w2; }
                    __syncthreads();
                    if (g0 != nullptr) {
                        const float t0 = ((s_ws2[0][0] + s_ws2[0][1]) + (s_ws2[0][2] + s_ws2[0][3])) +
                                         ((s_ws2[0][4] + s_ws2[0][5]) + (s_ws2[0][6] + s_ws2[0][7]));
                        inv0 = rsqrtf(t0 * inv_D + eps);
                    }
                    if (Q >= 2u && g1 != nullptr) {
                        const float t1 = ((s_ws2[1][0] + s_ws2[1][1]) + (s_ws2[1][2] + s_ws2[1][3])) +
                                         ((s_ws2[1][4] + s_ws2[1][5]) + (s_ws2[1][6] + s_ws2[1][7]));
                        inv1 = rsqrtf(t1 * inv_D + eps);
                    }
                    if (Q >= 3u && g2 != nullptr) {
                        const float t2 = ((s_ws2[2][0] + s_ws2[2][1]) + (s_ws2[2][2] + s_ws2[2][3])) +
                                         ((s_ws2[2][4] + s_ws2[2][5]) + (s_ws2[2][6] + s_ws2[2][7]));
                        inv2 = rsqrtf(t2 * inv_D + eps);
                    }
                }
                auto emit_q = [&](float4 (&a)[3], float* dst_f, const float* gam_f, float inv_m) {
                    float4* dst4 = reinterpret_cast<float4*>(dst_f);
                    const float4* gam4 = reinterpret_cast<const float4*>(gam_f);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) {
                            if (gam4 != nullptr) {
                                const float4 gw = __ldg(gam4 + i);
                                dst4[i] = make_float4(a[it].x * inv_m * gw.x, a[it].y * inv_m * gw.y,
                                                      a[it].z * inv_m * gw.z, a[it].w * inv_m * gw.w);
                            } else {
                                dst4[i] = a[it];
                            }
                        }
                    }
                };
                emit_q(a0, d0, g0, inv0);
                if (Q >= 2u) emit_q(a1, d1, g1, inv1);
                if (Q >= 3u) emit_q(a2, d2, g2, inv2);
            }
        } else {
            /* Odd-D / unaligned fallback: 1-barrier fused Pass 1 + Pass 2 */
            for (uint32_t s = 0u; s < num_src; ++s) {
                const float* xp = get_src(s);
                float sq = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
                const float* qp0 = queries;
                const float* qp1 = queries + static_cast<size_t>(D);
                const float* qp2 = queries + 2ULL * D;
                for (uint32_t d = tid; d < D; d += 256u) {
                    const float v = xp[d];
                    sq = fmaf(v, v, sq);
                    dt0 = fmaf(__ldg(&qp0[d]), v, dt0);
                    if (Q >= 2u) dt1 = fmaf(__ldg(&qp1[d]), v, dt1);
                    if (Q >= 3u) dt2 = fmaf(__ldg(&qp2[d]), v, dt2);
                }
                const float w_sq  = warp_reduce_sum(sq);
                const float w_dt0 = warp_reduce_sum(dt0);
                const float w_dt1 = (Q >= 2u) ? warp_reduce_sum(dt1) : 0.0f;
                const float w_dt2 = (Q >= 3u) ? warp_reduce_sum(dt2) : 0.0f;
                if (lane == 0u) {
                    s_ws1[s][0][warp] = w_sq;
                    s_ws1[s][1][warp] = w_dt0;
                    if (Q >= 2u) s_ws1[s][2][warp] = w_dt1;
                    if (Q >= 3u) s_ws1[s][3][warp] = w_dt2;
                }
            }
            __syncthreads();
            if (tid == 0u) {
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float tot_sq = ((s_ws1[s][0][0] + s_ws1[s][0][1]) + (s_ws1[s][0][2] + s_ws1[s][0][3])) +
                                         ((s_ws1[s][0][4] + s_ws1[s][0][5]) + (s_ws1[s][0][6] + s_ws1[s][0][7]));
                    s_inv_tmp[s] = rsqrtf(tot_sq * inv_D + eps);
                }
                for (uint32_t q = 0u; q < Q; ++q) {
                    float mx = -CUDART_INF_F;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float tot_d = ((s_ws1[s][q + 1u][0] + s_ws1[s][q + 1u][1]) + (s_ws1[s][q + 1u][2] + s_ws1[s][q + 1u][3])) +
                                            ((s_ws1[s][q + 1u][4] + s_ws1[s][q + 1u][5]) + (s_ws1[s][q + 1u][6] + s_ws1[s][q + 1u][7]));
                        const float l = tot_d * s_inv_tmp[s] * inv_sqrt_D;
                        s_lg_tmp[s] = l;
                        mx = fmaxf(mx, l);
                    }
                    float sum_e = 0.0f;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float e = expf(s_lg_tmp[s] - mx);
                        s_ex_tmp[s] = e;
                        sum_e += e;
                    }
                    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(num_src));
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        s_coef[q][s] = (s_ex_tmp[s] * inv_sum) * s_inv_tmp[s];
                    }
                }
            }
            __syncthreads();
            for (uint32_t q = 0u; q < Q; ++q) {
                float* dst = (q == 0u) ? d0 : ((q == 1u) ? d1 : d2);
                const float* gam = (q == 0u) ? g0 : ((q == 1u) ? g1 : g2);
                float sq_mix = 0.0f;
                for (uint32_t d = tid; d < D; d += 256u) {
                    float acc = 0.0f;
                    for (uint32_t s = 0u; s < num_src; ++s) acc = fmaf(s_coef[q][s], get_src(s)[d], acc);
                    dst[d] = acc;
                    if (gam != nullptr) sq_mix = fmaf(acc, acc, sq_mix);
                }
                if (gam != nullptr) {
                    const float wm = warp_reduce_sum(sq_mix);
                    if (lane == 0u) s_ws2[q][warp] = wm;
                    __syncthreads();
                    const float tot_m = ((s_ws2[q][0] + s_ws2[q][1]) + (s_ws2[q][2] + s_ws2[q][3])) +
                                        ((s_ws2[q][4] + s_ws2[q][5]) + (s_ws2[q][6] + s_ws2[q][7]));
                    const float inv_m = rsqrtf(tot_m * inv_D + eps);
                    for (uint32_t d = tid; d < D; d += 256u) {
                        dst[d] = dst[d] * inv_m * __ldg(&gam[d]);
                    }
                    __syncthreads();
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Loop Controller Step 1: Build cat[m, 0..2D-1] = concat(rms(dest[m]), rms(msg[m])).
 * 1-pass float4 register-cached (reads dest & msg ONCE, 1 single barrier!).
 * Grid = M, Block = 256. Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_ink2_ctrl_concat_rms_pdl(
    const float* __restrict__ dest, /* [M, D] */
    const float* __restrict__ msg,  /* [M, D] */
    float*       __restrict__ cat,  /* [M, 2*D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_ws[2][8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M && D > 0u) {
        const float* dr = dest + static_cast<size_t>(m) * D;
        const float* mr = msg  + static_cast<size_t>(m) * D;
        float*       cr = cat  + static_cast<size_t>(m) * (2ULL * D);
        const float inv_D = 1.0f / static_cast<float>(D);

        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             ((reinterpret_cast<uintptr_t>(dr) & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(mr) & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(cr) & 15ULL) == 0ULL);
        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const float4* dr4 = reinterpret_cast<const float4*>(dr);
            const float4* mr4 = reinterpret_cast<const float4*>(mr);
            float4*       c0_4 = reinterpret_cast<float4*>(cr);
            float4*       c1_4 = reinterpret_cast<float4*>(cr + D);
            float4 vd[3], vm[3];
            float sq_d = 0.0f, sq_m = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 a = ink2_load_f4_na(dr4, i);
                    const float4 b = ink2_load_f4_na(mr4, i);
                    vd[it] = a; vm[it] = b;
                    sq_d = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq_d))));
                    sq_m = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, sq_m))));
                }
            }
            const float wd = warp_reduce_sum(sq_d);
            const float wm = warp_reduce_sum(sq_m);
            if (lane == 0u) { s_ws[0][warp] = wd; s_ws[1][warp] = wm; }
            __syncthreads();
            const float tot_d = ((s_ws[0][0] + s_ws[0][1]) + (s_ws[0][2] + s_ws[0][3])) +
                                ((s_ws[0][4] + s_ws[0][5]) + (s_ws[0][6] + s_ws[0][7]));
            const float tot_m = ((s_ws[1][0] + s_ws[1][1]) + (s_ws[1][2] + s_ws[1][3])) +
                                ((s_ws[1][4] + s_ws[1][5]) + (s_ws[1][6] + s_ws[1][7]));
            const float inv_d = rsqrtf(tot_d * inv_D + eps);
            const float inv_m = rsqrtf(tot_m * inv_D + eps);
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    c0_4[i] = make_float4(vd[it].x * inv_d, vd[it].y * inv_d, vd[it].z * inv_d, vd[it].w * inv_d);
                    c1_4[i] = make_float4(vm[it].x * inv_m, vm[it].y * inv_m, vm[it].z * inv_m, vm[it].w * inv_m);
                }
            }
        } else {
            float sq_d = 0.0f, sq_m = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float vd = dr[d];
                const float vm = mr[d];
                sq_d = fmaf(vd, vd, sq_d);
                sq_m = fmaf(vm, vm, sq_m);
            }
            const float wd = warp_reduce_sum(sq_d);
            const float wm = warp_reduce_sum(sq_m);
            if (lane == 0u) { s_ws[0][warp] = wd; s_ws[1][warp] = wm; }
            __syncthreads();
            const float tot_d = ((s_ws[0][0] + s_ws[0][1]) + (s_ws[0][2] + s_ws[0][3])) +
                                ((s_ws[0][4] + s_ws[0][5]) + (s_ws[0][6] + s_ws[0][7]));
            const float tot_m = ((s_ws[1][0] + s_ws[1][1]) + (s_ws[1][2] + s_ws[1][3])) +
                                ((s_ws[1][4] + s_ws[1][5]) + (s_ws[1][6] + s_ws[1][7]));
            const float inv_d = rsqrtf(tot_d * inv_D + eps);
            const float inv_m = rsqrtf(tot_m * inv_D + eps);
            for (uint32_t d = tid; d < D; d += 256u) {
                cr[d]     = dr[d] * inv_d;
                cr[D + d] = mr[d] * inv_m;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Loop Controller Step 3: Fused gain_w*h, forget_w*h & blend = (1 - tanh(f))*dest + tanh(g)*msg.
 * 100%-lane-active 32-lane BF16x2 streaming (R=64 -> 1x 128B transaction, 0% idle, 0 SMEM, 0 barriers!).
 * Grid = dim3((D + 3) / 4, (M + 7) / 8), Block = 128 (4 warps = 4 output rows d per CTA).
 * Law-7 0-ULP for ALL M! Supports arbitrary R (64 in Inkling-2-Mini, odd R in unit tests). */
__global__ __launch_bounds__(128, 8)
void k_ink2_ctrl_gf_blend_pdl(
    const __nv_bfloat16* __restrict__ gain_w,   /* [D, R] BF16 */
    const __nv_bfloat16* __restrict__ forget_w, /* [D, R] BF16 */
    const float*         __restrict__ h,        /* [M, R] F32 */
    const float*         __restrict__ dest,     /* [M, D] F32 */
    const float*         __restrict__ msg,      /* [M, D] F32 */
    float*               __restrict__ out,      /* [M, D] F32 */
    uint32_t M, uint32_t D, uint32_t R)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = blockIdx.x * 4u + warp;
    const uint32_t m0   = blockIdx.y * 8u;

    if (m0 < M && d < D && R > 0u) {
        const uint32_t mc = min(8u, M - m0);
        const __nv_bfloat16* gw = gain_w   + static_cast<size_t>(d) * R;
        const __nv_bfloat16* fw = forget_w + static_cast<size_t>(d) * R;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

        const uint32_t r2 = R >> 1u;
        const bool aligned2 = ((R & 1u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(gw) & 3ULL) == 0ULL) &&
                              ((reinterpret_cast<uintptr_t>(fw) & 3ULL) == 0ULL) &&
                              ((reinterpret_cast<uintptr_t>(h)  & 7ULL) == 0ULL);
        if (aligned2) {
            /* 32 lanes x 2 BF16 = 64 elems/iter -> 100% active lanes for R=64, 1x 128B cache line! */
            const uint32_t* gw2 = reinterpret_cast<const uint32_t*>(gw);
            const uint32_t* fw2 = reinterpret_cast<const uint32_t*>(fw);
            for (uint32_t c2 = lane; c2 < r2; c2 += 32u) {
                const uint32_t gv = load_u32_l1_noalloc(gw2, c2);
                const uint32_t fv = load_u32_l1_noalloc(fw2, c2);
                const float gw_0 = __uint_as_float((gv & 0xFFFFu) << 16u);
                const float gw_1 = __uint_as_float(gv & 0xFFFF0000u);
                const float fw_0 = __uint_as_float((fv & 0xFFFFu) << 16u);
                const float fw_1 = __uint_as_float(fv & 0xFFFF0000u);
                auto acc2 = [&](uint32_t mm, float& ga, float& fa) {
                    const float2 hv = __ldg(reinterpret_cast<const float2*>(
                        h + static_cast<size_t>(m0 + mm) * R) + c2);
                    ga = fmaf(gw_1, hv.y, fmaf(gw_0, hv.x, ga));
                    fa = fmaf(fw_1, hv.y, fmaf(fw_0, hv.x, fa));
                };
                if (mc > 0u) acc2(0u, g0, f0);
                if (mc > 1u) acc2(1u, g1, f1);
                if (mc > 2u) acc2(2u, g2, f2);
                if (mc > 3u) acc2(3u, g3, f3);
                if (mc > 4u) acc2(4u, g4, f4);
                if (mc > 5u) acc2(5u, g5, f5);
                if (mc > 6u) acc2(6u, g6, f6);
                if (mc > 7u) acc2(7u, g7, f7);
            }
        } else {
            for (uint32_t r = lane; r < R; r += 32u) {
                const float gv = bf16_to_f32_exact(__ldg(&gw[r]));
                const float fv = bf16_to_f32_exact(__ldg(&fw[r]));
                if (mc > 0u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 0u) * R + r]); g0 = fmaf(gv, hv, g0); f0 = fmaf(fv, hv, f0); }
                if (mc > 1u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 1u) * R + r]); g1 = fmaf(gv, hv, g1); f1 = fmaf(fv, hv, f1); }
                if (mc > 2u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 2u) * R + r]); g2 = fmaf(gv, hv, g2); f2 = fmaf(fv, hv, f2); }
                if (mc > 3u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 3u) * R + r]); g3 = fmaf(gv, hv, g3); f3 = fmaf(fv, hv, f3); }
                if (mc > 4u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 4u) * R + r]); g4 = fmaf(gv, hv, g4); f4 = fmaf(fv, hv, f4); }
                if (mc > 5u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 5u) * R + r]); g5 = fmaf(gv, hv, g5); f5 = fmaf(fv, hv, f5); }
                if (mc > 6u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 6u) * R + r]); g6 = fmaf(gv, hv, g6); f6 = fmaf(fv, hv, f6); }
                if (mc > 7u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 7u) * R + r]); g7 = fmaf(gv, hv, g7); f7 = fmaf(fv, hv, f7); }
            }
        }

        auto emit = [&](uint32_t mm, float ga, float fa) {
            const float gs = warp_reduce_sum(ga);
            const float fs = warp_reduce_sum(fa);
            if (lane == 0u) {
                const size_t idx = static_cast<size_t>(m0 + mm) * D + d;
                const float gv = tanhf(gs);
                const float fv = tanhf(fs);
                out[idx] = fmaf(1.0f - fv, dest[idx], gv * msg[idx]);
            }
        };
        if (mc > 0u) emit(0u, g0, f0);
        if (mc > 1u) emit(1u, g1, f1);
        if (mc > 2u) emit(2u, g2, f2);
        if (mc > 3u) emit(3u, g3, f3);
        if (mc > 4u) emit(4u, g4, f4);
        if (mc > 5u) emit(5u, g5, f5);
        if (mc > 6u) emit(6u, g6, f6);
        if (mc > 7u) emit(7u, g7, f7);
    }
    BE_PDL_TAIL();
}

/* Prefill Controller Fused Blend + RMSNorm (1-pass float4 reg-cached, zero intermediate dst write/re-read!).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_ctrl_blend_norm_pdl(
    const float* __restrict__ g_raw,  /* [M, D] = gain_w * h */
    const float* __restrict__ f_raw,  /* [M, D] = forget_w * h */
    const float* __restrict__ dest,   /* [M, D] */
    const float* __restrict__ msg,    /* [M, D] */
    const float* __restrict__ gamma,  /* [D] nullable */
    float*       __restrict__ out,    /* [M, D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_ws[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M && D > 0u) {
        const size_t base = static_cast<size_t>(m) * D;
        const float* gr = g_raw + base;
        const float* fr = f_raw + base;
        const float* dr = dest  + base;
        const float* mr = msg   + base;
        float*       dst = out  + base;

        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             ((reinterpret_cast<uintptr_t>(gr)  & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(fr)  & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(dr)  & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(mr)  & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) &&
                             (gamma == nullptr || ((reinterpret_cast<uintptr_t>(gamma) & 15ULL) == 0ULL));
        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const float4* gr4  = reinterpret_cast<const float4*>(gr);
            const float4* fr4  = reinterpret_cast<const float4*>(fr);
            const float4* dr4  = reinterpret_cast<const float4*>(dr);
            const float4* mr4  = reinterpret_cast<const float4*>(mr);
            const float4* gam4 = reinterpret_cast<const float4*>(gamma);
            float4*       dst4 = reinterpret_cast<float4*>(dst);

            float4 bv[3];
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 gv = ink2_load_f4_na(gr4, i);
                    const float4 fv = ink2_load_f4_na(fr4, i);
                    const float4 dv = ink2_load_f4_na(dr4, i);
                    const float4 mv = ink2_load_f4_na(mr4, i);
                    const float b0 = fmaf(1.0f - tanhf(fv.x), dv.x, tanhf(gv.x) * mv.x);
                    const float b1 = fmaf(1.0f - tanhf(fv.y), dv.y, tanhf(gv.y) * mv.y);
                    const float b2 = fmaf(1.0f - tanhf(fv.z), dv.z, tanhf(gv.z) * mv.z);
                    const float b3 = fmaf(1.0f - tanhf(fv.w), dv.w, tanhf(gv.w) * mv.w);
                    bv[it] = make_float4(b0, b1, b2, b3);
                    sq = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, sq))));
                }
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    if (gam4 != nullptr) {
                        const float4 gw = __ldg(gam4 + i);
                        dst4[i] = make_float4(bv[it].x * inv * gw.x, bv[it].y * inv * gw.y,
                                              bv[it].z * inv * gw.z, bv[it].w * inv * gw.w);
                    } else {
                        dst4[i] = make_float4(bv[it].x * inv, bv[it].y * inv, bv[it].z * inv, bv[it].w * inv);
                    }
                }
            }
        } else {
            float sq = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float gv = tanhf(gr[d]);
                const float fv = tanhf(fr[d]);
                const float bv = fmaf(1.0f - fv, dr[d], gv * mr[d]);
                dst[d] = bv;
                sq = fmaf(bv, bv, sq);
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            for (uint32_t d = tid; d < D; d += 256u) {
                const float nw = gamma ? __ldg(&gamma[d]) : 1.0f;
                dst[d] = dst[d] * inv * nw;
            }
        }
    }
    BE_PDL_TAIL();
}

/* LoopCD-Hidden: h[i] = h[i] + omega * (h[i] - h_ref[i]) in FP32. Grid = ceil(n/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_loopcd_blend_pdl(
    float*       __restrict__ h,
    const float* __restrict__ h_ref,
    size_t n, float omega)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) {
        const float hf = h[i];
        const float hr = h_ref[i];
        h[i] = fmaf(omega, hf - hr, hf);
    }
    BE_PDL_TAIL();
}

/* LoopCD-Logits & LoopCD-LogitsAdaptive (with -inf / non-finite padded vocab guard!).
 *   adaptive == 0: z_out[j] = z_f[j] + omega * (z_f[j] - z_r[j])
 *   adaptive == 1: omega_eff = omega * (1 - clamp(p1 - p2, 0, 1)) where p1 >= p2 are top-2 softmax probs of z_f
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_loopcd_logits_pdl(
    float*       __restrict__ z_final, /* [M, V] in-place */
    const float* __restrict__ z_ref,   /* [M, V] */
    uint32_t M, uint32_t V, float omega, uint32_t adaptive)
{
    BE_PDL_ENTRY();
    __shared__ float s_wmax1[8];
    __shared__ float s_wmax2[8];
    __shared__ uint32_t s_widx1[8];
    __shared__ float s_omega_eff;

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && V > 0u) {
        float*       zf = z_final + static_cast<size_t>(m) * V;
        const float* zr = z_ref   + static_cast<size_t>(m) * V;

        float eff = omega;
        if (adaptive != 0u) {
            float t1 = -CUDART_INF_F, t2 = -CUDART_INF_F;
            uint32_t i1 = 0xFFFFFFFFu;
            for (uint32_t j = tid; j < V; j += 256u) {
                const float v = zf[j];
                if (isfinite(v)) {
                    if (v > t1) { t2 = t1; t1 = v; i1 = j; }
                    else if (v > t2) { t2 = v; }
                }
            }
            /* Warp-level top-2 merge */
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float o1 = __shfl_xor_sync(0xFFFFFFFFu, t1, off);
                const float o2 = __shfl_xor_sync(0xFFFFFFFFu, t2, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
                if (oi != i1) {
                    if (o1 > t1) {
                        const float cand2 = fmaxf(t1, o2);
                        t1 = o1; i1 = oi; t2 = cand2;
                    } else {
                        t2 = fmaxf(t2, o1);
                    }
                } else {
                    t2 = fmaxf(t2, o2);
                }
            }
            if (lane == 0u) { s_wmax1[warp] = t1; s_wmax2[warp] = t2; s_widx1[warp] = i1; }
            __syncthreads();
            if (tid == 0u) {
                float b1 = s_wmax1[0], b2 = s_wmax2[0];
                uint32_t bi = s_widx1[0];
                for (uint32_t w = 1u; w < 8u; ++w) {
                    const float c1 = s_wmax1[w], c2 = s_wmax2[w];
                    const uint32_t ci = s_widx1[w];
                    if (ci != bi) {
                        if (c1 > b1) { b2 = fmaxf(b1, c2); b1 = c1; bi = ci; }
                        else { b2 = fmaxf(b2, c1); }
                    } else {
                        b2 = fmaxf(b2, c2);
                    }
                }
                s_wmax1[0] = b1;
                s_wmax2[0] = b2;
            }
            __syncthreads();
            const float top1 = s_wmax1[0];
            const float top2 = s_wmax2[0];
            float dsum = 0.0f;
            if (isfinite(top1)) {
                for (uint32_t j = tid; j < V; j += 256u) {
                    const float v = zf[j];
                    if (isfinite(v)) dsum += expf(v - top1);
                }
            }
            const float denom = fmaxf(ink2_block_sum_256(dsum), 1e-30f);
            if (tid == 0u) {
                const float p1 = isfinite(top1) ? (1.0f / denom) : 0.0f;
                const float p2 = (isfinite(top1) && isfinite(top2)) ? (expf(top2 - top1) / denom) : 0.0f;
                const float margin = fminf(fmaxf(p1 - p2, 0.0f), 1.0f);
                s_omega_eff = omega * (1.0f - margin);
            }
            __syncthreads();
            eff = s_omega_eff;
        }

        for (uint32_t j = tid; j < V; j += 256u) {
            const float vf = zf[j];
            const float vr = zr[j];
            if (isfinite(vf) && isfinite(vr)) {
                zf[j] = fmaf(eff, vf - vr, vf);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 2: Causal Short Convolutions (W = 4, Static & Dynamic) +
 *          Optional Fused Residual Add + Zero-Replay State History Journal
 * ============================================================================ */

/* Decode / Verify M <= 16 single-launch causal short conv (K = 4):
 *   Static  (dyn == nullptr): taps[c*4 + 0..3] oldest-first (taps[c*4+3] = current), div sqrt(5)
 *   Dynamic (dyn != nullptr): taps[c*4 + 0..3] newest-first (lag 0..3),
 *                             dyn[(t*H_kv + c/head_dim)*4 + lag], div sqrt(9) = 3.0f
 *   Optional add_res[t, c] added OUTSIDE the division!
 *   Optional state_hist[t * 3 * C + s * C + c] saves post-step-t conv state for zero-replay rollback!
 * Grid = ceil(C / 256), Block = 256. Strictly Law-7 0-ULP across ALL M! */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_m16_pdl(
    const float* __restrict__ x,          /* [M, C] */
    const float* __restrict__ taps,       /* [C, 4] */
    const float* __restrict__ dyn,        /* nullable: [M, H_kv, 4] */
    const float* __restrict__ add_res,    /* nullable: [M, C] */
    float*       __restrict__ state,      /* [3, C] oldest-first: s[0]=t-3, s[1]=t-2, s[2]=t-1 */
    float*       __restrict__ state_hist, /* nullable: base ptr at visit's conv_off in [M_hist, hist_stride] */
    float*       __restrict__ y,          /* [M, C] */
    uint32_t M, uint32_t C, uint32_t head_dim, uint32_t H_kv, size_t hist_stride = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < C && M > 0u) {
        const size_t h_st = (hist_stride != 0u) ? hist_stride : (3ULL * C);
        float s0 = state[0ULL * C + c]; /* t - 3 */
        float s1 = state[1ULL * C + c]; /* t - 2 */
        float s2 = state[2ULL * C + c]; /* t - 1 */

        const float4 wt = __ldg(reinterpret_cast<const float4*>(taps) + c);
        const float w0 = wt.x, w1 = wt.y, w2 = wt.z, w3 = wt.w;

        if (dyn == nullptr) {
            constexpr float kInvSqrt5 = 0.44721359549995793f;
            for (uint32_t t = 0u; t < M; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                float acc = w0 * s0;
                acc = fmaf(w1, s1, acc);
                acc = fmaf(w2, s2, acc);
                acc = fmaf(w3, x0, acc);
                float out_v = __fmul_rn(__fadd_rn(acc, x0), kInvSqrt5);
                if (add_res != nullptr) out_v = __fadd_rn(out_v, add_res[idx]);
                y[idx] = out_v;
                s0 = s1; s1 = s2; s2 = x0;
                if (state_hist != nullptr) {
                    const size_t hbase = static_cast<size_t>(t) * h_st;
                    state_hist[hbase + 0ULL * C + c] = s0;
                    state_hist[hbase + 1ULL * C + c] = s1;
                    state_hist[hbase + 2ULL * C + c] = s2;
                }
            }
        } else {
            constexpr float kInv3 = 0.3333333333333333f;
            const uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
            const float4* dyn4 = reinterpret_cast<const float4*>(dyn);
            for (uint32_t t = 0u; t < M; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                const float4 dv = __ldg(dyn4 + static_cast<size_t>(t) * H_kv + h);
                float acc = (w3 + dv.w) * s0;
                acc = fmaf(w2 + dv.z, s1, acc);
                acc = fmaf(w1 + dv.y, s2, acc);
                acc = fmaf(w0 + dv.x, x0, acc);
                float out_v = __fmul_rn(__fadd_rn(acc, x0), kInv3);
                if (add_res != nullptr) out_v = __fadd_rn(out_v, add_res[idx]);
                y[idx] = out_v;
                s0 = s1; s1 = s2; s2 = x0;
                if (state_hist != nullptr) {
                    const size_t hbase = static_cast<size_t>(t) * h_st;
                    state_hist[hbase + 0ULL * C + c] = s0;
                    state_hist[hbase + 1ULL * C + c] = s1;
                    state_hist[hbase + 2ULL * C + c] = s2;
                }
            }
        }
        state[0ULL * C + c] = s0;
        state[1ULL * C + c] = s1;
        state[2ULL * C + c] = s2;
    }
    BE_PDL_TAIL();
}

/* Prefill M >= 17 parallel-across-T causal short conv (0-ULP bit-identical FMA order to k_ink2_sconv_m16_pdl!).
 * 4-group-of-64 float4 vectorized LDG.128.NA + STG.128 for aligned C, + exact scalar fallback for odd C!
 * Does NOT mutate `state`; follow with `k_ink2_sconv_state_tail_pdl`.
 * Grid = dim3(ceil(C / 256), ceil(M / 16)), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_prefill_pdl(
    const float* __restrict__ x,       /* [M, C] */
    const float* __restrict__ taps,    /* [C, 4] */
    const float* __restrict__ dyn,     /* nullable: [M, H_kv, 4] */
    const float* __restrict__ add_res, /* nullable: [M, C] */
    const float* __restrict__ state,   /* [3, C] read-only */
    float*       __restrict__ y,       /* [M, C] */
    uint32_t M, uint32_t C, uint32_t head_dim, uint32_t H_kv)
{
    BE_PDL_ENTRY();
    const uint32_t tid = threadIdx.x;
    const uint32_t t0_blk = blockIdx.y * 16u;
    const bool vec4_ok = ((C & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(x)     & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(y)     & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(state) & 15ULL) == 0ULL) &&
                         (add_res == nullptr || ((reinterpret_cast<uintptr_t>(add_res) & 15ULL) == 0ULL));

    if (vec4_ok) {
        /* 4 groups of 64 threads: each thread handles 4 contiguous channels (float4) across 4 tokens! */
        const uint32_t grp = tid >> 6u;  /* 0..3 -> 4 tokens each */
        const uint32_t c4l = tid & 63u;  /* 0..63 -> 256 channels/CTA */
        const uint32_t c4  = blockIdx.x * 64u + c4l;
        const uint32_t c4n = C >> 2u;
        const uint32_t t0  = t0_blk + grp * 4u;
        if (c4 < c4n && t0 < M) {
            const uint32_t t1 = min(M, t0 + 4u);
            const uint32_t c0 = c4 << 2u;
            const float4* taps4 = reinterpret_cast<const float4*>(taps);
            const float4 wt0 = __ldg(taps4 + c0 + 0u);
            const float4 wt1 = __ldg(taps4 + c0 + 1u);
            const float4 wt2 = __ldg(taps4 + c0 + 2u);
            const float4 wt3 = __ldg(taps4 + c0 + 3u);

            const float4* x4   = reinterpret_cast<const float4*>(x);
            const float4* st4  = reinterpret_cast<const float4*>(state);
            const float4* res4 = reinterpret_cast<const float4*>(add_res);
            float4*       y4   = reinterpret_cast<float4*>(y);

            auto fetch4 = [&](int32_t pos) -> float4 {
                if (pos < 0) return __ldg(st4 + static_cast<size_t>(pos + 3) * c4n + c4);
                return ink2_load_f4_na(x4, static_cast<size_t>(pos) * c4n + c4);
            };
            float4 s0 = fetch4(static_cast<int32_t>(t0) - 3);
            float4 s1 = fetch4(static_cast<int32_t>(t0) - 2);
            float4 s2 = fetch4(static_cast<int32_t>(t0) - 1);

            if (dyn == nullptr) {
                constexpr float kInvSqrt5 = 0.44721359549995793f;
                auto step1 = [](float4 wt, float a0, float a1, float a2, float x0) -> float {
                    float acc = wt.x * a0;
                    acc = fmaf(wt.y, a1, acc);
                    acc = fmaf(wt.z, a2, acc);
                    acc = fmaf(wt.w, x0, acc);
                    return __fmul_rn(__fadd_rn(acc, x0), kInvSqrt5);
                };
                #pragma unroll
                for (uint32_t t = t0; t < t1; ++t) {
                    const size_t idx4 = static_cast<size_t>(t) * c4n + c4;
                    const float4 xv = ink2_load_f4_na(x4, idx4);
                    float4 ov = make_float4(
                        step1(wt0, s0.x, s1.x, s2.x, xv.x),
                        step1(wt1, s0.y, s1.y, s2.y, xv.y),
                        step1(wt2, s0.z, s1.z, s2.z, xv.z),
                        step1(wt3, s0.w, s1.w, s2.w, xv.w));
                    if (res4 != nullptr) {
                        const float4 rv = ink2_load_f4_na(res4, idx4);
                        ov.x = __fadd_rn(ov.x, rv.x); ov.y = __fadd_rn(ov.y, rv.y);
                        ov.z = __fadd_rn(ov.z, rv.z); ov.w = __fadd_rn(ov.w, rv.w);
                    }
                    y4[idx4] = ov;
                    s0 = s1; s1 = s2; s2 = xv;
                }
            } else {
                constexpr float kInv3 = 0.3333333333333333f;
                const uint32_t h = (head_dim > 0u) ? (c0 / head_dim) : 0u;
                const float4* dyn4 = reinterpret_cast<const float4*>(dyn);
                auto step1d = [](float4 wt, float4 dv, float a0, float a1, float a2, float x0) -> float {
                    float acc = (wt.w + dv.w) * a0;
                    acc = fmaf(wt.z + dv.z, a1, acc);
                    acc = fmaf(wt.y + dv.y, a2, acc);
                    acc = fmaf(wt.x + dv.x, x0, acc);
                    return __fmul_rn(__fadd_rn(acc, x0), kInv3);
                };
                #pragma unroll
                for (uint32_t t = t0; t < t1; ++t) {
                    const size_t idx4 = static_cast<size_t>(t) * c4n + c4;
                    const float4 xv = ink2_load_f4_na(x4, idx4);
                    const float4 dv = __ldg(dyn4 + static_cast<size_t>(t) * H_kv + h);
                    float4 ov = make_float4(
                        step1d(wt0, dv, s0.x, s1.x, s2.x, xv.x),
                        step1d(wt1, dv, s0.y, s1.y, s2.y, xv.y),
                        step1d(wt2, dv, s0.z, s1.z, s2.z, xv.z),
                        step1d(wt3, dv, s0.w, s1.w, s2.w, xv.w));
                    if (res4 != nullptr) {
                        const float4 rv = ink2_load_f4_na(res4, idx4);
                        ov.x = __fadd_rn(ov.x, rv.x); ov.y = __fadd_rn(ov.y, rv.y);
                        ov.z = __fadd_rn(ov.z, rv.z); ov.w = __fadd_rn(ov.w, rv.w);
                    }
                    y4[idx4] = ov;
                    s0 = s1; s1 = s2; s2 = xv;
                }
            }
        }
    } else {
        const uint32_t c  = blockIdx.x * 256u + tid;
        const uint32_t t0 = t0_blk;
        if (c < C && t0 < M) {
            const uint32_t t1 = min(M, t0 + 16u);
            const float4 wt = __ldg(reinterpret_cast<const float4*>(taps) + c);
            const float w0 = wt.x, w1 = wt.y, w2 = wt.z, w3 = wt.w;

            auto fetch = [&](int32_t pos) -> float {
                if (pos < 0) return state[static_cast<size_t>(pos + 3) * C + c];
                return __ldg(x + static_cast<size_t>(pos) * C + c);
            };
            float s0 = fetch(static_cast<int32_t>(t0) - 3);
            float s1 = fetch(static_cast<int32_t>(t0) - 2);
            float s2 = fetch(static_cast<int32_t>(t0) - 1);

            if (dyn == nullptr) {
                constexpr float kInvSqrt5 = 0.44721359549995793f;
                for (uint32_t t = t0; t < t1; ++t) {
                    const size_t idx = static_cast<size_t>(t) * C + c;
                    const float x0 = __ldg(x + idx);
                    float acc = w0 * s0;
                    acc = fmaf(w1, s1, acc);
                    acc = fmaf(w2, s2, acc);
                    acc = fmaf(w3, x0, acc);
                    float out_v = __fmul_rn(__fadd_rn(acc, x0), kInvSqrt5);
                    if (add_res != nullptr) out_v = __fadd_rn(out_v, __ldg(add_res + idx));
                    y[idx] = out_v;
                    s0 = s1; s1 = s2; s2 = x0;
                }
            } else {
                constexpr float kInv3 = 0.3333333333333333f;
                const uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
                const float4* dyn4 = reinterpret_cast<const float4*>(dyn);
                for (uint32_t t = t0; t < t1; ++t) {
                    const size_t idx = static_cast<size_t>(t) * C + c;
                    const float x0 = __ldg(x + idx);
                    const float4 dv = __ldg(dyn4 + static_cast<size_t>(t) * H_kv + h);
                    float acc = (w3 + dv.w) * s0;
                    acc = fmaf(w2 + dv.z, s1, acc);
                    acc = fmaf(w1 + dv.y, s2, acc);
                    acc = fmaf(w0 + dv.x, x0, acc);
                    float out_v = __fmul_rn(__fadd_rn(acc, x0), kInv3);
                    if (add_res != nullptr) out_v = __fadd_rn(out_v, __ldg(add_res + idx));
                    y[idx] = out_v;
                    s0 = s1; s1 = s2; s2 = x0;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Update [3, C] conv state from last 3 raw inputs of [state, x[0..M-1]]. Grid = ceil(C/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_state_tail_pdl(
    const float* __restrict__ x,     /* [M, C] */
    float*       __restrict__ state, /* [3, C] */
    uint32_t M, uint32_t C)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < C && M > 0u) {
        const float old0 = state[0ULL * C + c];
        const float old1 = state[1ULL * C + c];
        const float old2 = state[2ULL * C + c];
        auto at = [&](uint32_t pos) -> float {
            if (pos == 0u) return old0;
            if (pos == 1u) return old1;
            if (pos == 2u) return old2;
            return x[static_cast<size_t>(pos - 3u) * C + c];
        };
        state[0ULL * C + c] = at(M + 0u);
        state[1ULL * C + c] = at(M + 1u);
        state[2ULL * C + c] = at(M + 2u);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 3: Inkling-2 Custom Attention (NoPE + L2 Clip + Global tau + Value RMS +
 *          Relative Bias [d_rel, extent] + Sink Logit + Output Gate + SWA/Global)
 * ============================================================================ */

/* Fused Q/R L2-clip (+ global log-scale tau) + K L2-clip + V per-head RMSNorm + KV Cache Write.
 *   qgrs layout: [M, qgrs_stride] where Q is at col 0, G at col H_q*HD, R at col 2*H_q*HD, S at col 2*H_q*HD + H_q*d_rel.
 *   Grid = dim3(H_q + H_kv, M), Block = 128 (4 warps).
 *     blockIdx.x < H_q: clips Q head h and R head h (applies tau on global layers), writes q_out & r_out.
 *     blockIdx.x >= H_q: clips K head kvh, RMS-norms V head kvh (no gamma), writes FP8 g32 or BF16 KV cache.
 *   100% CUDA-Graph safe via dynamic `d_start_pos`! Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_ink2_qkrv_prep_kv_write_pdl(
    const float*   __restrict__ qgrs,        /* [M, qgrs_stride] */
    const float*   __restrict__ k_conv,      /* [M, H_kv * HD] */
    const float*   __restrict__ v_conv,      /* [M, H_kv * HD] */
    const float*   __restrict__ q_clip_sc,   /* [H_q, HD] nullable -> 1.0 */
    const float*   __restrict__ r_clip_sc,   /* [H_q, d_rel] nullable -> 1.0 */
    float*         __restrict__ q_out,       /* [M, H_q * HD] */
    float*         __restrict__ r_out,       /* [M, H_q * d_rel] */
    uint8_t*       __restrict__ k_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    float*         __restrict__ k_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    uint8_t*       __restrict__ v_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    float*         __restrict__ v_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    __nv_bfloat16* __restrict__ k_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    __nv_bfloat16* __restrict__ v_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t HD, uint32_t d_rel, uint32_t qgrs_stride,
    uint32_t start_pos, uint32_t kv_cap, uint32_t ring_mask, /* 0 if linear, (cap-1) if power-of-2 ring */
    uint32_t is_global, float qk_clip, float rel_clip, uint32_t log_floor, float log_alpha, float eps,
    const int32_t* __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];

    const uint32_t m    = blockIdx.y;
    const uint32_t blk  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && HD > 0u && HD <= kInk2MaxHeadDim) {
        const uint32_t base_pos = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t pos = base_pos + m;

        if (blk < H_q) {
            const uint32_t h = blk;
            float tau = 1.0f;
            if (is_global != 0u && log_floor > 0u && (pos + 1u) > log_floor) {
                tau = 1.0f + log_alpha * logf(static_cast<float>(pos + 1u) / static_cast<float>(log_floor));
            }

            /* 1. Clip Q head h */
            const float* q_src = qgrs + static_cast<size_t>(m) * qgrs_stride + static_cast<size_t>(h) * HD;
            float*       q_dst = q_out + (static_cast<size_t>(m) * H_q + h) * HD;
            const float* qsc   = q_clip_sc ? (q_clip_sc + static_cast<size_t>(h) * HD) : nullptr;
            float q_val = 0.0f;
            if (tid < HD) {
                q_val = q_src[tid] * (qsc ? __ldg(&qsc[tid]) : 1.0f);
            }
            float qsq = warp_reduce_sum(q_val * q_val);
            if (lane == 0u) s_wsum[warp] = qsq;
            __syncthreads();
            const float q_norm = sqrtf((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
            const float q_fac = fminf(qk_clip / (q_norm + 1e-6f), 1.0f) * tau;
            if (tid < HD) {
                q_dst[tid] = q_val * q_fac;
            }

            /* 2. Clip R head h (d_rel <= 32, warp 0 handles all d_rel elements) */
            if (warp == 0u && d_rel > 0u && d_rel <= kInk2MaxRelDim) {
                const size_t r_off = static_cast<size_t>(m) * qgrs_stride + 2ULL * H_q * HD + static_cast<size_t>(h) * d_rel;
                const float* r_src = qgrs + r_off;
                float*       r_dst = r_out + (static_cast<size_t>(m) * H_q + h) * d_rel;
                const float* rsc   = r_clip_sc ? (r_clip_sc + static_cast<size_t>(h) * d_rel) : nullptr;
                float rv = 0.0f;
                if (lane < d_rel) {
                    rv = r_src[lane] * (rsc ? __ldg(&rsc[lane]) : 1.0f);
                }
                const float r_norm = sqrtf(warp_reduce_sum(rv * rv));
                const float r_fac = fminf(rel_clip / (r_norm + 1e-6f), 1.0f) * tau;
                if (lane < d_rel) {
                    r_dst[lane] = rv * r_fac;
                }
            }
        } else if (blk < H_q + H_kv) {
            const uint32_t kvh = blk - H_q;
            const uint32_t slot = (ring_mask != 0u) ? (pos & ring_mask) : pos;
            if (slot < kv_cap) {
                const float* ks = k_conv + (static_cast<size_t>(m) * H_kv + kvh) * HD;
                const float* vs = v_conv + (static_cast<size_t>(m) * H_kv + kvh) * HD;

                /* 1. K L2 clip (scale = 1) */
                const float kv = (tid < HD) ? ks[tid] : 0.0f;
                const float ksq = warp_reduce_sum(kv * kv);
                if (lane == 0u) s_wsum[warp] = ksq;
                __syncthreads();
                const float k_norm = sqrtf((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
                __syncthreads();
                const float k_fac = fminf(qk_clip / (k_norm + 1e-6f), 1.0f);
                const float k_fin = kv * k_fac;

                /* 2. V per-head RMSNorm (no gamma) */
                const float vv = (tid < HD) ? vs[tid] : 0.0f;
                const float vsq = warp_reduce_sum(vv * vv);
                if (lane == 0u) s_wsum[warp] = vsq;
                __syncthreads();
                const float v_tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
                __syncthreads();
                const float v_inv = rsqrtf(v_tot / static_cast<float>(HD) + eps);
                const float v_fin = vv * v_inv;

                const size_t kv_base = (static_cast<size_t>(slot) * H_kv + kvh) * HD;
                if (k_bf16 != nullptr && v_bf16 != nullptr) {
                    if (tid < HD) {
                        k_bf16[kv_base + tid] = f32_to_bf16_rn_exact(k_fin);
                        v_bf16[kv_base + tid] = f32_to_bf16_rn_exact(v_fin);
                    }
                } else if (k_fp8 != nullptr && v_fp8 != nullptr) {
                    /* Group-32 FP8 E4M3 quantization: each warp handles one 32-elem group! */
                    const uint32_t n_grp = (HD + 31u) >> 5u;
                    const size_t sc_base = (static_cast<size_t>(slot) * H_kv + kvh) * n_grp;
                    if (warp < n_grp) {
                        const float ka = (tid < HD) ? fabsf(k_fin) : 0.0f;
                        const float km = warp_reduce_max(ka);
                        const float kscale = fmaxf(km / 448.0f, 1e-12f);
                        const float kinv = 1.0f / kscale;
                        if (lane == 0u) k_sc[sc_base + warp] = kscale;
                        if (tid < HD) k_fp8[kv_base + tid] = ink2_f32_to_e4m3(k_fin * kinv);

                        const float va = (tid < HD) ? fabsf(v_fin) : 0.0f;
                        const float vm = warp_reduce_max(va);
                        const float vscale = fmaxf(vm / 448.0f, 1e-12f);
                        const float vinv = 1.0f / vscale;
                        if (lane == 0u) v_sc[sc_base + warp] = vscale;
                        if (tid < HD) v_fp8[kv_base + tid] = ink2_f32_to_e4m3(v_fin * vinv);
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Split-KV Inkling-2 Attention (NoPE + on-the-fly L1-cached Relative Bias + Sink + Output Gate):
 *   Grid = dim3(num_splits, H_q, M), Block = 128 (4 warps, 32 lanes per warp; HD <= 128 -> 4 elems/lane!).
 *   - num_splits == 1 (Prefill M >= 17): initializes online softmax with sink logit, divides by l,
 *     multiplies by sigmoid(G[m, h, d]), writes directly to `attn_out[M, H_q, HD]`!
 *   - num_splits > 1 (Decode/Verify M = 1..16, e.g. num_splits = 8): writes partial `(m_s, l_s, o_s[HD])`
 *     for deterministic sink+gate merge in `k_ink2_attn_reduce_gate_pdl` -> STRICT Law-7 0-ULP!
 *   - `rel_proj_T` is BF16 [rel_extent, d_rel] (32 KB for Inkling-2-Mini -> 100% L1/L2 resident!). */
__global__ __launch_bounds__(128, 4)
void k_ink2_attn_split_pdl(
    const float*         __restrict__ q_ready,     /* [M, H_q, HD] */
    const float*         __restrict__ r_ready,     /* [M, H_q, d_rel] */
    const float*         __restrict__ qgrs,        /* [M, qgrs_stride] for G and S */
    const __nv_bfloat16* __restrict__ rel_proj_T,  /* [rel_extent, d_rel] BF16 */
    const uint8_t*       __restrict__ k_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    const float*         __restrict__ k_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    const uint8_t*       __restrict__ v_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    const float*         __restrict__ v_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    const __nv_bfloat16* __restrict__ k_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    const __nv_bfloat16* __restrict__ v_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    float*               __restrict__ partial_out, /* nullable: [M, H_q, num_splits, 2 + HD] */
    float*               __restrict__ attn_out,    /* nullable: [M, H_q, HD] */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t HD, uint32_t d_rel, uint32_t rel_extent,
    uint32_t qgrs_stride, uint32_t window, uint32_t ring_mask,
    uint32_t start_pos, uint32_t num_splits, float qk_scale,
    const int32_t*       __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];
    __shared__ __align__(16) float s_wo[4][kInk2MaxHeadDim];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sp   = blockIdx.x;
    const uint32_t h    = blockIdx.y;
    const uint32_t m    = blockIdx.z;

    if (m < M && h < H_q && sp < num_splits && HD > 0u && HD <= kInk2MaxHeadDim) {
        const uint32_t base_pos = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t qpos = base_pos + m;
        const uint32_t hi   = qpos + 1u;
        const uint32_t lo   = (window > 0u && hi > window) ? (hi - window) : 0u;
        const uint32_t span = hi - lo;

        const uint32_t per_sp = (span + num_splits - 1u) / num_splits;
        const uint32_t j_lo   = lo + min(span, sp * per_sp);
        const uint32_t j_hi   = lo + min(span, (sp + 1u) * per_sp);

        const uint32_t group = H_q / H_kv;
        const uint32_t kvh   = h / group;
        const uint32_t n_grp = (HD + 31u) >> 5u;

        /* Load R[m, h, 0..d_rel-1] (1 elem per lane < d_rel) */
        const float* rr = r_ready + (static_cast<size_t>(m) * H_q + h) * d_rel;
        const float rv = (lane < d_rel) ? __ldg(&rr[lane]) : 0.0f;

        const bool use_bf16 = (k_bf16 != nullptr && v_bf16 != nullptr);
        const bool vec4_hd  = ((HD & 3u) == 0u);

        float wm = -CUDART_INF_F;
        float wl = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        const float* qr = q_ready + (static_cast<size_t>(m) * H_q + h) * HD;

        if (vec4_hd) {
            /* 4 contiguous elements/lane -> 1x LDG.32.NA (FP8) or LDG.64.NA (BF16) + 1x scale + HW cvt! */
            const uint32_t d4 = lane << 2u;
            const bool active_d = (d4 < HD);
            float4 qv = active_d ? __ldg(reinterpret_cast<const float4*>(qr + d4)) : make_float4(0,0,0,0);
            const uint32_t g_idx = lane >> 3u;

            for (uint32_t j = j_lo + warp; j < j_hi; j += 4u) {
                const uint32_t slot = (ring_mask != 0u) ? (j & ring_mask) : j;
                const size_t kv_off = (static_cast<size_t>(slot) * H_kv + kvh) * HD;

                float qk_p = 0.0f;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                float vs = 1.0f;

                if (active_d) {
                    if (use_bf16) {
                        const uint2 kw = load_u2_l1_noalloc(reinterpret_cast<const uint2*>(k_bf16 + kv_off), lane);
                        const uint2 vw = load_u2_l1_noalloc(reinterpret_cast<const uint2*>(v_bf16 + kv_off), lane);
                        const float k0 = __uint_as_float((kw.x & 0xFFFFu) << 16u);
                        const float k1 = __uint_as_float(kw.x & 0xFFFF0000u);
                        const float k2 = __uint_as_float((kw.y & 0xFFFFu) << 16u);
                        const float k3 = __uint_as_float(kw.y & 0xFFFF0000u);
                        qk_p = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
                        v0 = __uint_as_float((vw.x & 0xFFFFu) << 16u);
                        v1 = __uint_as_float(vw.x & 0xFFFF0000u);
                        v2 = __uint_as_float((vw.y & 0xFFFFu) << 16u);
                        v3 = __uint_as_float(vw.y & 0xFFFF0000u);
                    } else {
                        const uint32_t kw = load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(k_fp8 + kv_off), lane);
                        const uint32_t vw = load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(v_fp8 + kv_off), lane);
                        const size_t sc_off = (static_cast<size_t>(slot) * H_kv + kvh) * n_grp + g_idx;
                        const float ks = __ldg(&k_sc[sc_off]);
                        vs = __ldg(&v_sc[sc_off]);
                        const float2 k01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(kw & 0xFFFFu));
                        const float2 k23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(kw >> 16u));
                        qk_p = fmaf(qv.x, k01.x, fmaf(qv.y, k01.y, fmaf(qv.z, k23.x, qv.w * k23.y))) * ks;
                        const float2 v01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(vw & 0xFFFFu));
                        const float2 v23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(vw >> 16u));
                        v0 = v01.x; v1 = v01.y; v2 = v23.x; v3 = v23.y;
                    }
                }

                const float qk = warp_reduce_sum(qk_p);

                const uint32_t dist = qpos - j;
                float rb_p = 0.0f;
                if (dist < rel_extent && lane < d_rel && rel_proj_T != nullptr) {
                    rb_p = rv * bf16_to_f32_exact(__ldg(&rel_proj_T[static_cast<size_t>(dist) * d_rel + lane]));
                }
                const float rb = (dist < rel_extent) ? warp_reduce_sum(rb_p) : 0.0f;
                const float sc = fmaf(qk, qk_scale, rb);

                const float m_new = fmaxf(wm, sc);
                const float alpha = (wl > 0.0f) ? expf(wm - m_new) : 0.0f;
                const float w     = expf(sc - m_new);
                const float wv    = w * vs;
                wl = fmaf(wl, alpha, w);
                o0 = fmaf(o0, alpha, wv * v0);
                o1 = fmaf(o1, alpha, wv * v1);
                o2 = fmaf(o2, alpha, wv * v2);
                o3 = fmaf(o3, alpha, wv * v3);
                wm = m_new;
            }

            if (lane == 0u) {
                s_wm[warp] = wm;
                s_wl[warp] = wl;
            }
            if (active_d) {
                *reinterpret_cast<float4*>(&s_wo[warp][d4]) = make_float4(o0, o1, o2, o3);
            }
        } else {
            const float q0 = (lane +  0u < HD) ? qr[lane +  0u] : 0.0f;
            const float q1 = (lane + 32u < HD) ? qr[lane + 32u] : 0.0f;
            const float q2 = (lane + 64u < HD) ? qr[lane + 64u] : 0.0f;
            const float q3 = (lane + 96u < HD) ? qr[lane + 96u] : 0.0f;

            for (uint32_t j = j_lo + warp; j < j_hi; j += 4u) {
                const uint32_t slot = (ring_mask != 0u) ? (j & ring_mask) : j;
                const size_t kv_off = (static_cast<size_t>(slot) * H_kv + kvh) * HD;

                float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;

                if (use_bf16) {
                    const __nv_bfloat16* kp = k_bf16 + kv_off;
                    const __nv_bfloat16* vp = v_bf16 + kv_off;
                    if (lane +  0u < HD) { k0 = bf16_to_f32_exact(kp[lane +  0u]); v0 = bf16_to_f32_exact(vp[lane +  0u]); }
                    if (lane + 32u < HD) { k1 = bf16_to_f32_exact(kp[lane + 32u]); v1 = bf16_to_f32_exact(vp[lane + 32u]); }
                    if (lane + 64u < HD) { k2 = bf16_to_f32_exact(kp[lane + 64u]); v2 = bf16_to_f32_exact(vp[lane + 64u]); }
                    if (lane + 96u < HD) { k3 = bf16_to_f32_exact(kp[lane + 96u]); v3 = bf16_to_f32_exact(vp[lane + 96u]); }
                } else {
                    const uint8_t* kp = k_fp8 + kv_off;
                    const uint8_t* vp = v_fp8 + kv_off;
                    const size_t sc_off = (static_cast<size_t>(slot) * H_kv + kvh) * n_grp;
                    if (lane +  0u < HD) { k0 = ink2_e4m3_to_f32(kp[lane +  0u]) * k_sc[sc_off + 0u]; v0 = ink2_e4m3_to_f32(vp[lane +  0u]) * v_sc[sc_off + 0u]; }
                    if (lane + 32u < HD) { k1 = ink2_e4m3_to_f32(kp[lane + 32u]) * k_sc[sc_off + 1u]; v1 = ink2_e4m3_to_f32(vp[lane + 32u]) * v_sc[sc_off + 1u]; }
                    if (lane + 64u < HD) { k2 = ink2_e4m3_to_f32(kp[lane + 64u]) * k_sc[sc_off + 2u]; v2 = ink2_e4m3_to_f32(vp[lane + 64u]) * v_sc[sc_off + 2u]; }
                    if (lane + 96u < HD) { k3 = ink2_e4m3_to_f32(kp[lane + 96u]) * k_sc[sc_off + 3u]; v3 = ink2_e4m3_to_f32(vp[lane + 96u]) * v_sc[sc_off + 3u]; }
                }

                float qk_p = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
                const float qk = warp_reduce_sum(qk_p);

                const uint32_t dist = qpos - j;
                float rb_p = 0.0f;
                if (dist < rel_extent && lane < d_rel && rel_proj_T != nullptr) {
                    rb_p = rv * bf16_to_f32_exact(__ldg(&rel_proj_T[static_cast<size_t>(dist) * d_rel + lane]));
                }
                const float rb = (dist < rel_extent) ? warp_reduce_sum(rb_p) : 0.0f;
                const float sc = fmaf(qk, qk_scale, rb);

                const float m_new = fmaxf(wm, sc);
                const float alpha = (wl > 0.0f) ? expf(wm - m_new) : 0.0f;
                const float w     = expf(sc - m_new);
                wl = fmaf(wl, alpha, w);
                o0 = fmaf(o0, alpha, w * v0);
                o1 = fmaf(o1, alpha, w * v1);
                o2 = fmaf(o2, alpha, w * v2);
                o3 = fmaf(o3, alpha, w * v3);
                wm = m_new;
            }

            if (lane == 0u) { s_wm[warp] = wm; s_wl[warp] = wl; }
            if (lane +  0u < HD) s_wo[warp][lane +  0u] = o0;
            if (lane + 32u < HD) s_wo[warp][lane + 32u] = o1;
            if (lane + 64u < HD) s_wo[warp][lane + 64u] = o2;
            if (lane + 96u < HD) s_wo[warp][lane + 96u] = o3;
        }
        __syncthreads();

        if (tid < HD) {
            float fm = -CUDART_INF_F;
            float fl = 0.0f;
            float fo = 0.0f;
            if (num_splits == 1u) {
                const size_t s_off = static_cast<size_t>(m) * qgrs_stride + 2ULL * H_q * HD + static_cast<size_t>(H_q) * d_rel + h;
                fm = qgrs[s_off];
                fl = 1.0f;
            }
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const float l_w = s_wl[w];
                if (l_w > 0.0f) {
                    const float m_w = s_wm[w];
                    const float mn = fmaxf(fm, m_w);
                    const float a_f = (fl > 0.0f) ? expf(fm - mn) : 0.0f;
                    const float a_w = expf(m_w - mn);
                    fl = fmaf(fl, a_f, l_w * a_w);
                    fo = fmaf(fo, a_f, s_wo[w][tid] * a_w);
                    fm = mn;
                }
            }
            if (num_splits == 1u) {
                const size_t g_off = static_cast<size_t>(m) * qgrs_stride + static_cast<size_t>(H_q) * HD + static_cast<size_t>(h) * HD + tid;
                const float gate = sigmoid_f32(qgrs[g_off]);
                attn_out[(static_cast<size_t>(m) * H_q + h) * HD + tid] = (fl > 0.0f ? (fo / fl) : 0.0f) * gate;
            } else {
                const size_t pbase = ((static_cast<size_t>(m) * H_q + h) * num_splits + sp) * (2ULL + HD);
                if (tid == 0u) {
                    partial_out[pbase + 0u] = fm;
                    partial_out[pbase + 1u] = fl;
                }
                partial_out[pbase + 2u + tid] = fo;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Split-KV Reduce + Sink Logit + Fused Output Gate (`sigmoid(G)`).
 * Grid = dim3(H_q, M), Block = 128. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_ink2_attn_reduce_gate_pdl(
    const float* __restrict__ partial_out, /* [M, H_q, num_splits, 2 + HD] */
    const float* __restrict__ qgrs,        /* [M, qgrs_stride] for G and S */
    float*       __restrict__ attn_out,    /* [M, H_q, HD] */
    uint32_t M, uint32_t H_q, uint32_t HD, uint32_t d_rel,
    uint32_t qgrs_stride, uint32_t num_splits)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    if (m < M && h < H_q && tid < HD && num_splits > 0u) {
        const size_t s_off = static_cast<size_t>(m) * qgrs_stride + 2ULL * H_q * HD + static_cast<size_t>(H_q) * d_rel + h;
        float fm = qgrs[s_off];
        float fl = 1.0f;
        float fo = 0.0f;

        const size_t mh_base = (static_cast<size_t>(m) * H_q + h) * num_splits * (2ULL + HD);
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            const size_t pbase = mh_base + static_cast<size_t>(sp) * (2ULL + HD);
            const float l_s = partial_out[pbase + 1u];
            if (l_s > 0.0f) {
                const float m_s = partial_out[pbase + 0u];
                const float mn  = fmaxf(fm, m_s);
                const float a_f = expf(fm - mn);
                const float a_s = expf(m_s - mn);
                fl = fmaf(fl, a_f, l_s * a_s);
                fo = fmaf(fo, a_f, partial_out[pbase + 2u + tid] * a_s);
                fm = mn;
            }
        }
        const size_t g_off = static_cast<size_t>(m) * qgrs_stride + static_cast<size_t>(H_q) * HD + static_cast<size_t>(h) * HD + tid;
        const float gate = sigmoid_f32(qgrs[g_off]);
        attn_out[(static_cast<size_t>(m) * H_q + h) * HD + tid] = (fl > 0.0f ? (fo / fl) : 0.0f) * gate;
    }
    BE_PDL_TAIL();
}

/* Blackwell BF16 Tensor-Core Split-KV Flash Attention Prefill (BM=64, BN=64, HD=128, Block=256 = 4 warp_m x 2 warp_n):
 *   - ZERO duplicate Q@K^T / rel-bias / softmax work across warps (2x fewer KV steps & barriers vs BN=32!)
 *   - Pre-scaled Q*(qk_scale*log2e) & register-cached R*log2e (BF16x2), 2x LDS.128 uint4 rel-bias dot,
 *     single-instruction MUFU.EX2 (exp2f) online softmax, interior unmasked fast-path, single epilogue merge!
 *   - Total SMEM = 38.0 KiB (<= 48 KiB default carveout -> 2 CTAs/SM, 0 spills across all 4 Blackwell arches!).
 * Grid = dim3(H_q, ceil(M / 64)), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_attn_prefill_tc_pdl(
    const float*         __restrict__ q_ready,     /* [M, H_q, 128] */
    const float*         __restrict__ r_ready,     /* [M, H_q, d_rel] */
    const float*         __restrict__ qgrs,        /* [M, qgrs_stride] for G and S */
    const __nv_bfloat16* __restrict__ rel_proj_T,  /* [rel_extent, d_rel] BF16 */
    const uint8_t*       __restrict__ k_fp8,       /* nullable: [kv_cap, H_kv, 128] */
    const float*         __restrict__ k_sc,        /* nullable: [kv_cap, H_kv, 4] */
    const uint8_t*       __restrict__ v_fp8,       /* nullable: [kv_cap, H_kv, 128] */
    const float*         __restrict__ v_sc,        /* nullable: [kv_cap, H_kv, 4] */
    const __nv_bfloat16* __restrict__ k_bf16,      /* nullable: [kv_cap, H_kv, 128] */
    const __nv_bfloat16* __restrict__ v_bf16,      /* nullable: [kv_cap, H_kv, 128] */
    float*               __restrict__ attn_out,    /* [M, H_q, 128] */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t d_rel, uint32_t rel_extent,
    uint32_t qgrs_stride, uint32_t window, uint32_t ring_mask,
    uint32_t start_pos, float qk_scale)
{
    BE_PDL_ENTRY();
    static constexpr uint32_t kBM = 64u;
    static constexpr uint32_t kBN = 64u;
    static constexpr uint32_t kHD = 128u;
    static constexpr uint32_t kLd = 136u; /* 272B, 16B aligned, 0-BC ldmatrix */
    static constexpr float    kLog2E = 1.4426950408889634074f;

    __shared__ union {
        struct {
            __align__(16) uint16_t s_Q [kBM][kLd];  /* 17.0 KiB */
            __align__(16) uint16_t s_KV[kBN][kLd];  /* 17.0 KiB */
        } k;
        struct {
            __align__(16) float s_o1[kBM][kHD];     /* 32.0 KiB */
            float s_m1[kBM];                        /* 256 B */
            float s_l1[kBM];                        /* 256 B */
        } merge;
    } sm;
    __shared__ __align__(16) uint16_t s_rel[128][16]; /* 4.0 KiB (dist window [d_base .. d_base+127]) */
    __shared__ __align__(16) uint16_t s_R_bf[kBM][16]; /* 2.0 KiB pre-scaled R*log2(e) BF16 (0 reg pressure!) */

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t warp_m = warp >> 1u; /* 0..3 -> 16 query rows */
    const uint32_t warp_n = warp & 1u;  /* 0..1 -> 32 KV cols each (ZERO duplicate QK/rb/softmax!) */
    const uint32_t h      = blockIdx.x;
    const uint32_t m0     = blockIdx.y * kBM;

    if (h < H_q && m0 < M && d_rel <= 16u) {
        const uint32_t mc    = min(kBM, M - m0);
        const uint32_t kvh   = h / (H_q / H_kv);
        const bool use_bf16  = (k_bf16 != nullptr && v_bf16 != nullptr);
        const float q_log2sc = qk_scale * kLog2E;

        /* 1. Cooperatively load Q[64, 128] -> pre-scaled BF16 & R[64, 16] -> pre-scaled BF16 */
        for (uint32_t idx = tid; idx < kBM * (kHD >> 2u); idx += 256u) {
            const uint32_t r  = idx >> 5u;         /* 0..63 */
            const uint32_t c4 = (idx & 31u) << 2u; /* 0..124 step 4 */
            uint2 pk = make_uint2(0u, 0u);
            if (r < mc) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(
                    q_ready + (static_cast<size_t>(m0 + r) * H_q + h) * kHD + c4));
                pk.x = ink2_pack_bf16x2(f4.x * q_log2sc, f4.y * q_log2sc);
                pk.y = ink2_pack_bf16x2(f4.z * q_log2sc, f4.w * q_log2sc);
            }
            *reinterpret_cast<uint2*>(&sm.k.s_Q[r][c4]) = pk;
        }
        for (uint32_t idx = tid; idx < kBM * 8u; idx += 256u) {
            const uint32_t r  = idx >> 3u;
            const uint32_t c2 = (idx & 7u) << 1u;
            uint32_t pk = 0u;
            if (r < mc && d_rel > 0u) {
                const float* rp = r_ready + (static_cast<size_t>(m0 + r) * H_q + h) * d_rel;
                const float a = (c2 + 0u < d_rel) ? (__ldg(&rp[c2 + 0u]) * kLog2E) : 0.0f;
                const float b = (c2 + 1u < d_rel) ? (__ldg(&rp[c2 + 1u]) * kLog2E) : 0.0f;
                pk = ink2_pack_bf16x2(a, b);
            }
            *reinterpret_cast<uint32_t*>(&s_R_bf[r][c2]) = pk;
        }
        __syncthreads();

        const uint32_t wr0 = warp_m * 16u;
        const uint32_t g   = lane >> 2u;       /* 0..7 */
        const uint32_t t2  = (lane & 3u) << 1u;/* 0,2,4,6 */
        const uint32_t r0  = wr0 + g;
        const uint32_t r1  = r0 + 8u;
        const uint32_t qpos0 = start_pos + m0 + r0;
        const uint32_t qpos1 = start_pos + m0 + r1;

        /* Initialize online softmax in log2 space: warp_n=0 owns Sink, warp_n=1 starts empty! */
        const size_t s_base = 2ULL * H_q * kHD + static_cast<size_t>(H_q) * d_rel + h;
        float m_r0 = (warp_n == 0u) ? ((r0 < mc) ? (qgrs[static_cast<size_t>(m0 + r0) * qgrs_stride + s_base] * kLog2E) : 0.0f) : -CUDART_INF_F;
        float m_r1 = (warp_n == 0u) ? ((r1 < mc) ? (qgrs[static_cast<size_t>(m0 + r1) * qgrs_stride + s_base] * kLog2E) : 0.0f) : -CUDART_INF_F;
        float l_r0 = (warp_n == 0u) ? 1.0f : 0.0f;
        float l_r1 = (warp_n == 0u) ? 1.0f : 0.0f;

        float o0[16], o1[16], o2[16], o3[16];
        #pragma unroll
        for (uint32_t nd = 0u; nd < 16u; ++nd) { o0[nd] = 0.0f; o1[nd] = 0.0f; o2[nd] = 0.0f; o3[nd] = 0.0f; }

        const uint32_t j_hi_cta = start_pos + m0 + mc;
        const uint32_t first_q  = start_pos + m0;
        const uint32_t j_lo_cta = (window > 0u && (first_q + 1u) > window) ? (first_q + 1u - window) : 0u;
        const uint32_t j_lo_aln = j_lo_cta & ~63u;
        const uint32_t kv_off_w = warp_n * 32u;

        auto bf16_dot16_smem = [](const uint16_t* r_row, const uint16_t* rel_row) -> float {
            auto d2 = [](uint32_t a, uint32_t b, float acc) -> float {
                acc = fmaf(__uint_as_float((a & 0xFFFFu) << 16u), __uint_as_float((b & 0xFFFFu) << 16u), acc);
                acc = fmaf(__uint_as_float(a & 0xFFFF0000u),      __uint_as_float(b & 0xFFFF0000u),      acc);
                return acc;
            };
            float s = 0.0f;
            {
                const uint4 a0 = *reinterpret_cast<const uint4*>(r_row + 0u);
                const uint4 v0 = *reinterpret_cast<const uint4*>(rel_row + 0u);
                s = d2(a0.x, v0.x, s); s = d2(a0.y, v0.y, s); s = d2(a0.z, v0.z, s); s = d2(a0.w, v0.w, s);
            }
            {
                const uint4 a1 = *reinterpret_cast<const uint4*>(r_row + 8u);
                const uint4 v1 = *reinterpret_cast<const uint4*>(rel_row + 8u);
                s = d2(a1.x, v1.x, s); s = d2(a1.y, v1.y, s); s = d2(a1.z, v1.z, s); s = d2(a1.w, v1.w, s);
            }
            return s;
        };

        auto load_kv_64 = [&](uint32_t j0, const __nv_bfloat16* p_bf16, const uint8_t* p_fp8, const float* p_sc) {
            /* 256 threads x 2 passes of 16 elems = 64 rows x 128 elems! */
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t j_rel = p * 32u + (tid >> 3u);
                const uint32_t g8    = tid & 7u;
                const uint32_t j     = j0 + j_rel;
                uint16_t* dst = &sm.k.s_KV[j_rel][g8 << 4u];
                if (j < j_hi_cta) {
                    const uint32_t slot = (ring_mask != 0u) ? (j & ring_mask) : j;
                    const size_t koff = (static_cast<size_t>(slot) * H_kv + kvh) * kHD + (g8 << 4u);
                    if (use_bf16) {
                        const uint4* kp4 = reinterpret_cast<const uint4*>(p_bf16 + koff);
                        *reinterpret_cast<uint4*>(&dst[0]) = __ldg(kp4 + 0u);
                        *reinterpret_cast<uint4*>(&dst[8]) = __ldg(kp4 + 1u);
                    } else {
                        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(p_fp8 + koff));
                        const float sc = __ldg(&p_sc[(static_cast<size_t>(slot) * H_kv + kvh) * 4u + (g8 >> 1u)]);
                        auto dec4 = [&](uint32_t wd, uint32_t off) {
                            const float2 f01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd & 0xFFFFu));
                            const float2 f23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd >> 16u));
                            *reinterpret_cast<uint32_t*>(&dst[off + 0u]) = ink2_pack_bf16x2(f01.x * sc, f01.y * sc);
                            *reinterpret_cast<uint32_t*>(&dst[off + 2u]) = ink2_pack_bf16x2(f23.x * sc, f23.y * sc);
                        };
                        dec4(v4.x, 0u); dec4(v4.y, 4u); dec4(v4.z, 8u); dec4(v4.w, 12u);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        #pragma unroll 1
        for (uint32_t j0 = j_lo_aln; j0 < j_hi_cta; j0 += kBN) {
            /* A. Load K[64, 128] -> sm.k.s_KV */
            load_kv_64(j0, k_bf16, k_fp8, k_sc);

            /* B. Preload relative-bias window into s_rel[128][16] (dist in [d_base .. d_base + 127]) */
            const int32_t d_base = static_cast<int32_t>(first_q) - static_cast<int32_t>(j0 + kBN - 1u);
            const bool any_rel = (rel_proj_T != nullptr) && (d_rel > 0u) &&
                                 (static_cast<int32_t>(j_hi_cta) - 1 - static_cast<int32_t>(j0) >= 0) &&
                                 (d_base < static_cast<int32_t>(rel_extent));
            if (any_rel) {
                if (d_rel == 16u) {
                    /* Fast 128-bit load: 128 rows x 2 uint4s = 256 threads -> 1 load/thread! */
                    const uint32_t dr = tid >> 1u;
                    const uint32_t h2 = tid & 1u;
                    const int32_t dist = d_base + static_cast<int32_t>(dr);
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (dist >= 0 && static_cast<uint32_t>(dist) < rel_extent) {
                        v = __ldg(reinterpret_cast<const uint4*>(rel_proj_T + static_cast<size_t>(dist) * 16u) + h2);
                    }
                    *reinterpret_cast<uint4*>(&s_rel[dr][h2 * 8u]) = v;
                } else {
                    for (uint32_t idx = tid; idx < 128u * 8u; idx += 256u) {
                        const uint32_t dr = idx >> 3u;
                        const uint32_t c2 = (idx & 7u) << 1u;
                        const int32_t dist = d_base + static_cast<int32_t>(dr);
                        uint32_t v = 0u;
                        if (dist >= 0 && static_cast<uint32_t>(dist) < rel_extent && c2 < d_rel) {
                            const uint16_t* rp = reinterpret_cast<const uint16_t*>(rel_proj_T + static_cast<size_t>(dist) * d_rel);
                            const uint32_t lo16 = __ldg(&rp[c2]);
                            const uint32_t hi16 = (c2 + 1u < d_rel) ? __ldg(&rp[c2 + 1u]) : 0u;
                            v = lo16 | (hi16 << 16u);
                        }
                        *reinterpret_cast<uint32_t*>(&s_rel[dr][c2]) = v;
                    }
                }
            }
            __syncthreads();

            /* C. Each warp_n owns 32 KV columns [j_w .. j_w + 31]! Skip entirely if above causal diagonal! */
            const uint32_t j_w = j0 + kv_off_w;
            const uint32_t warp_qmax = start_pos + m0 + min(wr0 + 16u, mc) - 1u;
            const bool warp_active = (j_w <= warp_qmax) && (j_w < j_hi_cta) && (wr0 < mc);

            uint32_t pa0_0 = 0u, pa0_1 = 0u, pa0_2 = 0u, pa0_3 = 0u;
            uint32_t pa1_0 = 0u, pa1_1 = 0u, pa1_2 = 0u, pa1_3 = 0u;
            if (warp_active) {
                float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0}, s2[4] = {0,0,0,0}, s3[4] = {0,0,0,0};
                const uint32_t a_ldm_r = wr0 + (lane & 15u);
                const uint32_t a_ldm_c = (lane >> 4u) << 3u;
                const uint32_t b_ldm_r = lane & 7u;
                const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;
                #pragma unroll
                for (uint32_t kk = 0u; kk < kHD; kk += 16u) {
                    uint32_t ra[4];
                    ink2_ldmatrix_x4(ra, &sm.k.s_Q[a_ldm_r][kk + a_ldm_c]);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        uint32_t rb[2];
                        ink2_ldmatrix_x2(rb, &sm.k.s_KV[kv_off_w + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                        mma_m16n8k16_bf16(s0[ns], s1[ns], s2[ns], s3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                    }
                }

                const bool interior = (r1 < mc) && ((j_w + 31u) <= (start_pos + m0 + wr0)) &&
                                      (window == 0u || ((warp_qmax - j_w) < window));
                float row_m0 = -CUDART_INF_F, row_m1 = -CUDART_INF_F;
                if (interior) {
                    if (any_rel) {
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            const uint32_t jk0 = j_w + (ns << 3u) + t2;
                            const uint32_t d00 = qpos0 - jk0, d01 = d00 - 1u;
                            const uint32_t d10 = qpos1 - jk0, d11 = d10 - 1u;
                            if (d00 < rel_extent) s0[ns] += bf16_dot16_smem(s_R_bf[r0], s_rel[static_cast<uint32_t>(static_cast<int32_t>(d00) - d_base)]);
                            if (d01 < rel_extent) s1[ns] += bf16_dot16_smem(s_R_bf[r0], s_rel[static_cast<uint32_t>(static_cast<int32_t>(d01) - d_base)]);
                            if (d10 < rel_extent) s2[ns] += bf16_dot16_smem(s_R_bf[r1], s_rel[static_cast<uint32_t>(static_cast<int32_t>(d10) - d_base)]);
                            if (d11 < rel_extent) s3[ns] += bf16_dot16_smem(s_R_bf[r1], s_rel[static_cast<uint32_t>(static_cast<int32_t>(d11) - d_base)]);
                            row_m0 = fmaxf(row_m0, fmaxf(s0[ns], s1[ns]));
                            row_m1 = fmaxf(row_m1, fmaxf(s2[ns], s3[ns]));
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            row_m0 = fmaxf(row_m0, fmaxf(s0[ns], s1[ns]));
                            row_m1 = fmaxf(row_m1, fmaxf(s2[ns], s3[ns]));
                        }
                    }
                } else {
                    auto mask_bias = [&](uint32_t r_loc, uint32_t qpos, uint32_t jk, float v) -> float {
                        if (r_loc >= mc || jk > qpos) return -CUDART_INF_F;
                        const uint32_t dist = qpos - jk;
                        if (window > 0u && dist >= window) return -CUDART_INF_F;
                        if (any_rel && dist < rel_extent) {
                            v += bf16_dot16_smem(s_R_bf[r_loc], s_rel[static_cast<uint32_t>(static_cast<int32_t>(dist) - d_base)]);
                        }
                        return v;
                    };
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        const uint32_t jk0 = j_w + (ns << 3u) + t2;
                        const uint32_t jk1 = jk0 + 1u;
                        s0[ns] = mask_bias(r0, qpos0, jk0, s0[ns]);
                        s1[ns] = mask_bias(r0, qpos0, jk1, s1[ns]);
                        s2[ns] = mask_bias(r1, qpos1, jk0, s2[ns]);
                        s3[ns] = mask_bias(r1, qpos1, jk1, s3[ns]);
                        row_m0 = fmaxf(row_m0, fmaxf(s0[ns], s1[ns]));
                        row_m1 = fmaxf(row_m1, fmaxf(s2[ns], s3[ns]));
                    }
                }

                row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xFFFFFFFFu, row_m0, 1));
                row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xFFFFFFFFu, row_m0, 2));
                row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xFFFFFFFFu, row_m1, 1));
                row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xFFFFFFFFu, row_m1, 2));

                const float m_new0 = fmaxf(m_r0, row_m0);
                const float m_new1 = fmaxf(m_r1, row_m1);
                const float al0    = (l_r0 > 0.0f && m_new0 > -1e30f) ? exp2f(m_r0 - m_new0) : 0.0f;
                const float al1    = (l_r1 > 0.0f && m_new1 > -1e30f) ? exp2f(m_r1 - m_new1) : 0.0f;
                m_r0 = m_new0;
                m_r1 = m_new1;

                float sum_p0 = 0.0f, sum_p1 = 0.0f;
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    s0[ns] = (s0[ns] > -1e30f) ? exp2f(s0[ns] - m_new0) : 0.0f;
                    s1[ns] = (s1[ns] > -1e30f) ? exp2f(s1[ns] - m_new0) : 0.0f;
                    s2[ns] = (s2[ns] > -1e30f) ? exp2f(s2[ns] - m_new1) : 0.0f;
                    s3[ns] = (s3[ns] > -1e30f) ? exp2f(s3[ns] - m_new1) : 0.0f;
                    sum_p0 += s0[ns] + s1[ns];
                    sum_p1 += s2[ns] + s3[ns];
                }
                sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 1);
                sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 2);
                sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 1);
                sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 2);
                l_r0 = fmaf(l_r0, al0, sum_p0);
                l_r1 = fmaf(l_r1, al1, sum_p1);

                /* Pack P -> 8 BF16x2 regs BEFORE loading V (kills 16 float regs -> 0 spills on all 4 arches!) */
                pa0_0 = ink2_pack_bf16x2(s0[0], s1[0]); pa0_1 = ink2_pack_bf16x2(s2[0], s3[0]);
                pa0_2 = ink2_pack_bf16x2(s0[1], s1[1]); pa0_3 = ink2_pack_bf16x2(s2[1], s3[1]);
                pa1_0 = ink2_pack_bf16x2(s0[2], s1[2]); pa1_1 = ink2_pack_bf16x2(s2[2], s3[2]);
                pa1_2 = ink2_pack_bf16x2(s0[3], s1[3]); pa1_3 = ink2_pack_bf16x2(s2[3], s3[3]);

                #pragma unroll
                for (uint32_t nd = 0u; nd < 16u; ++nd) {
                    o0[nd] *= al0; o1[nd] *= al0;
                    o2[nd] *= al1; o3[nd] *= al1;
                }
            }

            /* E. Load V[64, 128] -> sm.k.s_KV */
            __syncthreads();
            load_kv_64(j0, v_bf16, v_fp8, v_sc);
            __syncthreads();

            /* F. O[16, 128] += P[16, 32] @ V[32, 128] */
            if (warp_active) {
                const uint32_t vt_r = lane & 15u;
                #pragma unroll
                for (uint32_t nd = 0u; nd < 16u; ++nd) {
                    uint32_t rb0[2], rb1[2];
                    ink2_ldmatrix_x2_trans(rb0, &sm.k.s_KV[kv_off_w +  0u + vt_r][nd << 3u]);
                    ink2_ldmatrix_x2_trans(rb1, &sm.k.s_KV[kv_off_w + 16u + vt_r][nd << 3u]);
                    mma_m16n8k16_bf16(o0[nd], o1[nd], o2[nd], o3[nd], pa0_0, pa0_1, pa0_2, pa0_3, rb0[0], rb0[1]);
                    mma_m16n8k16_bf16(o0[nd], o1[nd], o2[nd], o3[nd], pa1_0, pa1_1, pa1_2, pa1_3, rb1[0], rb1[1]);
                }
            }
            __syncthreads();
        }

        /* G. Single Epilogue Merge across warp_n = 0 & 1 -> divide by l & multiply by sigmoid(G)! */
        if (warp_n == 1u) {
            if ((lane & 3u) == 0u) {
                if (r0 < mc) { sm.merge.s_m1[r0] = m_r0; sm.merge.s_l1[r0] = l_r0; }
                if (r1 < mc) { sm.merge.s_m1[r1] = m_r1; sm.merge.s_l1[r1] = l_r1; }
            }
            #pragma unroll
            for (uint32_t nd = 0u; nd < 16u; ++nd) {
                const uint32_t c0 = (nd << 3u) + t2;
                if (r0 < mc) { sm.merge.s_o1[r0][c0] = o0[nd]; sm.merge.s_o1[r0][c0 + 1u] = o1[nd]; }
                if (r1 < mc) { sm.merge.s_o1[r1][c0] = o2[nd]; sm.merge.s_o1[r1][c0 + 1u] = o3[nd]; }
            }
        }
        __syncthreads();

        if (warp_n == 0u) {
            const float m1_0 = (r0 < mc) ? sm.merge.s_m1[r0] : -CUDART_INF_F;
            const float l1_0 = (r0 < mc) ? sm.merge.s_l1[r0] : 0.0f;
            const float m1_1 = (r1 < mc) ? sm.merge.s_m1[r1] : -CUDART_INF_F;
            const float l1_1 = (r1 < mc) ? sm.merge.s_l1[r1] : 0.0f;

            const float mf0 = (l1_0 > 0.0f) ? fmaxf(m_r0, m1_0) : m_r0;
            const float a00 = (l1_0 > 0.0f) ? exp2f(m_r0 - mf0) : 1.0f;
            const float a01 = (l1_0 > 0.0f) ? exp2f(m1_0 - mf0) : 0.0f;
            const float lt0 = fmaf(l_r0, a00, l1_0 * a01);
            const float inv_l0 = (lt0 > 0.0f) ? (1.0f / lt0) : 0.0f;

            const float mf1 = (l1_1 > 0.0f) ? fmaxf(m_r1, m1_1) : m_r1;
            const float a10 = (l1_1 > 0.0f) ? exp2f(m_r1 - mf1) : 1.0f;
            const float a11 = (l1_1 > 0.0f) ? exp2f(m1_1 - mf1) : 0.0f;
            const float lt1 = fmaf(l_r1, a10, l1_1 * a11);
            const float inv_l1 = (lt1 > 0.0f) ? (1.0f / lt1) : 0.0f;

            const size_t g_off0 = static_cast<size_t>(m0 + r0) * qgrs_stride + static_cast<size_t>(H_q) * kHD + static_cast<size_t>(h) * kHD;
            const size_t g_off1 = static_cast<size_t>(m0 + r1) * qgrs_stride + static_cast<size_t>(H_q) * kHD + static_cast<size_t>(h) * kHD;
            #pragma unroll
            for (uint32_t nd = 0u; nd < 16u; ++nd) {
                const uint32_t c0 = (nd << 3u) + t2;
                const uint32_t c1 = c0 + 1u;
                if (r0 < mc) {
                    const float v0 = fmaf(o0[nd], a00, sm.merge.s_o1[r0][c0] * a01);
                    const float v1 = fmaf(o1[nd], a00, sm.merge.s_o1[r0][c1] * a01);
                    attn_out[(static_cast<size_t>(m0 + r0) * H_q + h) * kHD + c0] = (v0 * inv_l0) * sigmoid_f32(qgrs[g_off0 + c0]);
                    attn_out[(static_cast<size_t>(m0 + r0) * H_q + h) * kHD + c1] = (v1 * inv_l0) * sigmoid_f32(qgrs[g_off0 + c1]);
                }
                if (r1 < mc) {
                    const float v0 = fmaf(o2[nd], a10, sm.merge.s_o1[r1][c0] * a11);
                    const float v1 = fmaf(o3[nd], a10, sm.merge.s_o1[r1][c1] * a11);
                    attn_out[(static_cast<size_t>(m0 + r1) * H_q + h) * kHD + c0] = (v0 * inv_l1) * sigmoid_f32(qgrs[g_off1 + c0]);
                    attn_out[(static_cast<size_t>(m0 + r1) * H_q + h) * kHD + c1] = (v1 * inv_l1) * sigmoid_f32(qgrs[g_off1 + c1]);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4: Inkling-2 MoE (128E, top_k=8, Sigmoid+Bias Router, SiTU(4, 25),
 *          Interleaved w13, Native NVFP4 / MXFP8 / BF16,
 *          Law-7 0-ULP M=1..16 Cooperative Decode + Blackwell TC Prefill)
 * ============================================================================ */

enum Ink2MoeCodec : uint32_t {
    INK2_MOE_NONE  = 0u,
    INK2_MOE_NVFP4 = 1u, /* U8 packed E2M1 [E, N, K/2] + F8_E4M3/U8 [E, N, K/16] + F32 outer[E] */
    INK2_MOE_MXFP8 = 2u, /* F8_E4M3 U8 [E, N, K] + UE8M0 U8 [E, N, K/32] */
    INK2_MOE_BF16  = 3u, /* BF16 [E, N, K] */
};

struct Ink2MoeProj {
    Ink2MoeCodec codec = INK2_MOE_NONE;
    uint32_t E = 0u, N = 0u, K = 0u; /* For w13: N = 2*I (interleaved: 2j=gate, 2j+1=up); for w2: N = D, K = I */
    const void*  d_w     = nullptr;
    const void*  d_s     = nullptr;
    const float* d_outer = nullptr; /* [E] F32 = amax[e] / denom (NVFP4 only) */
};

struct Ink2MoeScratch {
    int32_t*  d_top_ids     = nullptr; /* [M * top_k] */
    float*    d_top_w       = nullptr; /* [M * top_k] */
    float*    d_act         = nullptr; /* [M * top_k, I] */
    float*    d_down_slots  = nullptr; /* [M * top_k, D] */
    /* M <= 16 on-device deduplication */
    int32_t*  d_u_exp       = nullptr; /* [16 * top_k] */
    uint32_t* d_u_off       = nullptr; /* [16 * top_k] */
    uint32_t* d_u_cnt       = nullptr; /* [16 * top_k] */
    uint32_t* d_u_slots     = nullptr; /* [16 * top_k] */
    uint32_t* d_u_num       = nullptr; /* [1] */
    /* M >= 17 TC grouped prefill */
    int32_t*  d_sorted_tok  = nullptr; /* [M * top_k] */
    int32_t*  d_sorted_slot = nullptr; /* [M * top_k] */
    int32_t*  d_tile_exp    = nullptr; /* [max_tiles] */
    uint32_t* d_tile_m0     = nullptr; /* [max_tiles] */
    uint32_t* d_tile_mc     = nullptr; /* [max_tiles] */
    uint32_t* d_num_tiles   = nullptr; /* [1] */
    uint32_t* d_exp_counts  = nullptr; /* [E] */
    uint32_t* d_exp_offs    = nullptr; /* [E] */
    /* Native Blackwell OMMA.SF (NVFP4) & QMMA.SF (MXFP8) activation scratch */
    uint8_t*  d_x_q         = nullptr; /* [M, D] (holds NVFP4 hi+lo or MXFP8 E4M3) */
    uint8_t*  d_x_sf        = nullptr; /* [M, D/8] (holds NVFP4 sf hi+lo or MXFP8 UE8M0) */
    float*    d_x_s2        = nullptr; /* [M] per-token NVFP4 outer scale */
    uint8_t*  d_act_q       = nullptr; /* [M * top_k, I] (NVFP4 hi+lo or MXFP8 E4M3) */
    uint8_t*  d_act_sf      = nullptr; /* [M * top_k, I/8] (NVFP4 sf hi+lo or MXFP8 UE8M0) */
    float*    d_pair_bound  = nullptr; /* [M * top_k] deterministic fixed-point bound */
    float*    d_sum_step    = nullptr; /* [M] deterministic fixed-point quantum */

    size_t cap_mk = 0u, cap_m = 0u, cap_act = 0u, cap_down = 0u, cap_tiles = 0u, cap_e = 0u;
    size_t cap_xq = 0u, cap_xsf = 0u, cap_aq = 0u, cap_asf = 0u;
    bool   dedup_ready = false;

    bool ensure(uint32_t M, uint32_t top_k, uint32_t I, uint32_t D, uint32_t E) {
        const size_t mk = static_cast<size_t>(M) * top_k;
        auto re = [](auto*& p, size_t elems) -> bool {
            if (p) { cudaFree(p); p = nullptr; }
            return cudaMalloc(&p, elems * sizeof(*p)) == cudaSuccess;
        };
        if (mk > cap_mk) {
            if (!re(d_top_ids, mk) || !re(d_top_w, mk) ||
                !re(d_sorted_tok, mk) || !re(d_sorted_slot, mk) ||
                !re(d_pair_bound, mk)) return false;
            cap_mk = mk;
        }
        if (M > cap_m) {
            if (!re(d_x_s2, M) || !re(d_sum_step, M)) return false;
            cap_m = M;
        }
        const size_t na = mk * I;
        if (na > cap_act) {
            if (!re(d_act, na)) return false;
            cap_act = na;
        }
        const size_t nd = mk * D;
        if (nd > cap_down) {
            if (!re(d_down_slots, nd)) return false;
            cap_down = nd;
        }
        if (!dedup_ready) {
            const size_t dm = 16ULL * kInk2MaxTopK;
            if (!re(d_u_exp, dm) || !re(d_u_off, dm) || !re(d_u_cnt, dm) ||
                !re(d_u_slots, dm) || !re(d_u_num, 1u) || !re(d_num_tiles, 1u)) return false;
            dedup_ready = true;
        }
        const size_t mt = mk / kInk2TcBM + E + 4u;
        if (mt > cap_tiles) {
            if (!re(d_tile_exp, mt) || !re(d_tile_m0, mt) || !re(d_tile_mc, mt)) return false;
            cap_tiles = mt;
        }
        if (E > cap_e) {
            if (!re(d_exp_counts, E) || !re(d_exp_offs, E)) return false;
            cap_e = E;
        }
        if (M >= 17u) {
            const size_t xq_b  = static_cast<size_t>(M) * D;
            const size_t xsf_b = static_cast<size_t>(M) * ((D + 7u) >> 3u);
            const size_t aq_b  = mk * I;
            const size_t asf_b = mk * ((I + 7u) >> 3u);
            if (xq_b  > cap_xq)  { if (!re(d_x_q,   xq_b))  return false; cap_xq  = xq_b; }
            if (xsf_b > cap_xsf) { if (!re(d_x_sf,  xsf_b)) return false; cap_xsf = xsf_b; }
            if (aq_b  > cap_aq)  { if (!re(d_act_q, aq_b))  return false; cap_aq  = aq_b; }
            if (asf_b > cap_asf) { if (!re(d_act_sf, asf_b)) return false; cap_asf = asf_b; }
        }
        return true;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_top_ids); cf(d_top_w); cf(d_act); cf(d_down_slots);
        cf(d_u_exp); cf(d_u_off); cf(d_u_cnt); cf(d_u_slots); cf(d_u_num);
        cf(d_sorted_tok); cf(d_sorted_slot); cf(d_tile_exp); cf(d_tile_m0); cf(d_tile_mc);
        cf(d_num_tiles); cf(d_exp_counts); cf(d_exp_offs);
        cf(d_x_q); cf(d_x_sf); cf(d_x_s2); cf(d_act_q); cf(d_act_sf);
        cf(d_pair_bound); cf(d_sum_step);
        cap_mk = cap_m = cap_act = cap_down = cap_tiles = cap_e = 0u;
        cap_xq = cap_xsf = cap_aq = cap_asf = 0u;
        dedup_ready = false;
    }
};

/* Router: select top_k largest (sigmoid(logit) + bias) breaking ties to LOWER index,
 * weights = unbiased sigmoid / (sum_sel(sigmoid) + 1e-20f) * route_scale.
 * 0-SMEM 1-warp parallel register top-K for E <= 256 (exact tie-break & 0-ULP!), + E <= 512 fallback.
 * Grid = M, Block = 256. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_router_pdl(
    const float* __restrict__ logits,  /* [M, E] */
    const float* __restrict__ bias,    /* [E] nullable */
    int32_t*     __restrict__ top_ids, /* [M, top_k] */
    float*       __restrict__ top_w,   /* [M, top_k] */
    uint32_t M, uint32_t E, uint32_t top_k, float route_scale)
{
    BE_PDL_ENTRY();
    __shared__ float s_sig[kInk2MaxRouterE];
    __shared__ float s_key[kInk2MaxRouterE];
    __shared__ float s_sel_sig[kInk2MaxTopK];

    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (m < M && E > 0u && E <= kInk2MaxRouterE && top_k > 0u && top_k <= kInk2MaxTopK) {
        const float* lg = logits + static_cast<size_t>(m) * E;
        if (E <= 128u) {
            if (tid < 32u) {
                const uint32_t lane = tid;
                float r_sig[4], r_key[4];
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t e = lane + s * 32u;
                    if (e < E) {
                        const float sig = sigmoid_f32(__ldg(&lg[e]));
                        const float b   = bias ? __ldg(&bias[e]) : 0.0f;
                        r_sig[s] = sig;
                        r_key[s] = sig + b;
                    } else {
                        r_sig[s] = 0.0f;
                        r_key[s] = -CUDART_INF_F;
                    }
                }
                int32_t* id_out = top_ids + static_cast<size_t>(m) * top_k;
                float*   w_out  = top_w   + static_cast<size_t>(m) * top_k;
                float my_sel_sig = 0.0f;
                float sum_s = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    float bk = r_key[0]; uint32_t be = lane;
                    if (r_key[1] > bk) { bk = r_key[1]; be = lane + 32u; }
                    if (r_key[2] > bk) { bk = r_key[2]; be = lane + 64u; }
                    if (r_key[3] > bk) { bk = r_key[3]; be = lane + 96u; }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
                        const uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                        if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; }
                    }
                    float own_sig = 0.0f;
                    if ((be & 31u) == lane) {
                        const uint32_t ss = be >> 5u;
                        own_sig = (ss == 0u) ? r_sig[0] : ((ss == 1u) ? r_sig[1] : ((ss == 2u) ? r_sig[2] : r_sig[3]));
                        if (ss == 0u) r_key[0] = -CUDART_INF_F;
                        else if (ss == 1u) r_key[1] = -CUDART_INF_F;
                        else if (ss == 2u) r_key[2] = -CUDART_INF_F;
                        else r_key[3] = -CUDART_INF_F;
                    }
                    const float best_sig = __shfl_sync(0xFFFFFFFFu, own_sig, static_cast<int>(be & 31u));
                    sum_s += best_sig;
                    if (lane == k) {
                        id_out[k] = static_cast<int32_t>(be);
                        my_sel_sig = best_sig;
                    }
                }
                const float mult = route_scale / (sum_s + 1e-20f);
                if (lane < top_k) w_out[lane] = my_sel_sig * mult;
            }
        } else if (E <= 256u) {
            if (tid < 32u) {
                const uint32_t lane = tid;
                float r_sig[8];
                float r_key[8];
                #pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const uint32_t e = lane + s * 32u;
                    if (e < E) {
                        const float sig = sigmoid_f32(__ldg(&lg[e]));
                        const float b   = bias ? __ldg(&bias[e]) : 0.0f;
                        r_sig[s] = sig;
                        r_key[s] = sig + b;
                    } else {
                        r_sig[s] = 0.0f;
                        r_key[s] = -CUDART_INF_F;
                    }
                }
                int32_t* id_out = top_ids + static_cast<size_t>(m) * top_k;
                float*   w_out  = top_w   + static_cast<size_t>(m) * top_k;
                float my_sel_sig = 0.0f;
                float sum_s = 0.0f;

                for (uint32_t k = 0u; k < top_k; ++k) {
                    float bk = -CUDART_INF_F;
                    uint32_t be = 0xFFFFFFFFu;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        const uint32_t e = lane + s * 32u;
                        const float kv = r_key[s];
                        if (kv > bk) { bk = kv; be = e; }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
                        const uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                        if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; }
                    }
                    float own_sig = 0.0f;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        if (lane + s * 32u == be) {
                            own_sig  = r_sig[s];
                            r_key[s] = -CUDART_INF_F;
                        }
                    }
                    const float best_sig = __shfl_sync(0xFFFFFFFFu, own_sig, static_cast<int>(be & 31u));
                    sum_s += best_sig;
                    if (lane == k) {
                        id_out[k] = static_cast<int32_t>(be);
                        my_sel_sig = best_sig;
                    }
                }
                const float mult = route_scale / (sum_s + 1e-20f);
                if (lane < top_k) w_out[lane] = my_sel_sig * mult;
            }
        } else {
            for (uint32_t e = tid; e < E; e += 256u) {
                const float sig = sigmoid_f32(lg[e]);
                const float b   = bias ? __ldg(&bias[e]) : 0.0f;
                s_sig[e] = sig;
                s_key[e] = sig + b;
            }
            __syncthreads();

            if (tid == 0u) {
                int32_t* id_out = top_ids + static_cast<size_t>(m) * top_k;
                float*   w_out  = top_w   + static_cast<size_t>(m) * top_k;
                float sum_s = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    float best_v = -CUDART_INF_F;
                    uint32_t best_e = 0u;
                    for (uint32_t e = 0u; e < E; ++e) {
                        const float kv = s_key[e];
                        if (kv > best_v) {
                            best_v = kv;
                            best_e = e;
                        }
                    }
                    id_out[k] = static_cast<int32_t>(best_e);
                    const float sv = s_sig[best_e];
                    s_sel_sig[k] = sv;
                    sum_s += sv;
                    s_key[best_e] = -CUDART_INF_F;
                }
                const float mult = route_scale / (sum_s + 1e-20f);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    w_out[k] = s_sel_sig[k] * mult;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-sync on-device deduplication of M*top_k expert slots for M <= 16.
 * Ultra-fast 1-cycle parallel path when M == 1 (all top_k router IDs are strictly distinct!).
 * Grid = 1, Block = 32. */
__global__ __launch_bounds__(32, 1)
void k_ink2_moe_dedup_m16_pdl(
    const int32_t* __restrict__ top_ids, /* [M * top_k] */
    int32_t*       __restrict__ u_exp,
    uint32_t*      __restrict__ u_off,
    uint32_t*      __restrict__ u_cnt,
    uint32_t*      __restrict__ u_slots,
    uint32_t*      __restrict__ u_num,
    uint32_t M, uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ int32_t  s_exp[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_cur[256];

    const uint32_t lane = threadIdx.x;
    if (M == 1u) {
        if (lane < top_k) {
            u_exp[lane]   = top_ids[lane];
            u_off[lane]   = lane;
            u_cnt[lane]   = 1u;
            u_slots[lane] = lane;
        }
        if (lane == 0u) u_num[0] = top_k;
    } else if (lane == 0u) {
        const uint32_t total = M * top_k;
        uint32_t n_u = 0u;
        for (uint32_t sl = 0u; sl < total; ++sl) {
            const int32_t eid = top_ids[sl];
            uint32_t found = n_u;
            for (uint32_t u = 0u; u < n_u; ++u) {
                if (s_exp[u] == eid) { found = u; break; }
            }
            if (found == n_u) {
                s_exp[n_u] = eid;
                s_cnt[n_u] = 1u;
                ++n_u;
            } else {
                s_cnt[found] += 1u;
            }
        }
        uint32_t run = 0u;
        for (uint32_t u = 0u; u < n_u; ++u) {
            u_exp[u] = s_exp[u];
            u_off[u] = run;
            u_cnt[u] = s_cnt[u];
            s_cur[u] = run;
            run += s_cnt[u];
        }
        for (uint32_t sl = 0u; sl < total; ++sl) {
            const int32_t eid = top_ids[sl];
            for (uint32_t u = 0u; u < n_u; ++u) {
                if (s_exp[u] == eid) {
                    u_slots[s_cur[u]++] = sl;
                    break;
                }
            }
        }
        u_num[0] = n_u;
    }
    BE_PDL_TAIL();
}

template <uint32_t SUB>
__device__ __forceinline__ float ink2_subwarp_sum(float v) {
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t smask = (SUB >= 32u) ? 0xFFFFFFFFu
                                        : (((1u << SUB) - 1u) << (lane & ~(SUB - 1u)));
    if constexpr (SUB >= 32u) v += __shfl_xor_sync(smask, v, 16);
    if constexpr (SUB >= 16u) v += __shfl_xor_sync(smask, v, 8);
    if constexpr (SUB >=  8u) v += __shfl_xor_sync(smask, v, 4);
    if constexpr (SUB >=  4u) v += __shfl_xor_sync(smask, v, 2);
    if constexpr (SUB >=  2u) v += __shfl_xor_sync(smask, v, 1);
    return v;
}

__device__ __forceinline__ float ink2_dot8_f32_f4x2(const float (&wf)[8], float4 a, float4 b) {
    float s = wf[0] * a.x;
    s = fmaf(wf[1], a.y, s); s = fmaf(wf[2], a.z, s); s = fmaf(wf[3], a.w, s);
    s = fmaf(wf[4], b.x, s); s = fmaf(wf[5], b.y, s); s = fmaf(wf[6], b.z, s); s = fmaf(wf[7], b.w, s);
    return s;
}

/* Helper: Hardware-unpack NVFP4 32-element dual (gate + up) dot across C in {1, 2} rows.
 * ZERO SMEM, ZERO I2F (uses cvt.rn.f16x2.e2m1x2 & cvt.rn.f16x2.e4m3x2), STRICT Law-7 0-ULP! */
template <uint32_t C>
__device__ __forceinline__ void ink2_nvfp4_dot32_dual_c(
    uint4 wgv, uint16_t sg_pair, uint4 wuv, uint16_t su_pair,
    uint32_t g32,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    float& ag0, float& ag1, float& au0, float& au1)
{
    const float2 sg = ink2_e4m3x2_to_f32x2(sg_pair);
    const float2 su = ink2_e4m3x2_to_f32x2(su_pair);
    const uint32_t f4_base = g32 << 3u;

    auto step8 = [&](uint32_t wg_w, uint32_t wu_w, float scg, float scu, uint32_t f4_off) {
        float gw[8], uw[8];
        ink2_e2m1x8_to_f32x8(wg_w, gw);
        ink2_e2m1x8_to_f32x8(wu_w, uw);
        const float4 xa0 = __ldg(x0 + f4_off + 0u);
        const float4 xa1 = __ldg(x0 + f4_off + 1u);
        ag0 = fmaf(ink2_dot8_f32_f4x2(gw, xa0, xa1), scg, ag0);
        au0 = fmaf(ink2_dot8_f32_f4x2(uw, xa0, xa1), scu, au0);
        if constexpr (C >= 2u) {
            const float4 xb0 = __ldg(x1 + f4_off + 0u);
            const float4 xb1 = __ldg(x1 + f4_off + 1u);
            ag1 = fmaf(ink2_dot8_f32_f4x2(gw, xb0, xb1), scg, ag1);
            au1 = fmaf(ink2_dot8_f32_f4x2(uw, xb0, xb1), scu, au1);
        }
    };
    step8(wgv.x, wuv.x, sg.x, su.x, f4_base + 0u);
    step8(wgv.y, wuv.y, sg.x, su.x, f4_base + 2u);
    step8(wgv.z, wuv.z, sg.y, su.y, f4_base + 4u);
    step8(wgv.w, wuv.w, sg.y, su.y, f4_base + 6u);
}

/* Helper: Hardware-unpack NVFP4 32-element single-row dot across C in {1, 2} rows. */
template <uint32_t C>
__device__ __forceinline__ void ink2_nvfp4_dot32_single_c(
    uint4 w4, uint16_t s_pair, uint32_t g32,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    float& a0, float& a1)
{
    const float2 sc = ink2_e4m3x2_to_f32x2(s_pair);
    const uint32_t f4_base = g32 << 3u;

    auto step8 = [&](uint32_t ww, float scq, uint32_t f4_off) {
        float wf[8];
        ink2_e2m1x8_to_f32x8(ww, wf);
        const float4 xa0 = __ldg(x0 + f4_off + 0u);
        const float4 xa1 = __ldg(x0 + f4_off + 1u);
        a0 = fmaf(ink2_dot8_f32_f4x2(wf, xa0, xa1), scq, a0);
        if constexpr (C >= 2u) {
            const float4 xb0 = __ldg(x1 + f4_off + 0u);
            const float4 xb1 = __ldg(x1 + f4_off + 1u);
            a1 = fmaf(ink2_dot8_f32_f4x2(wf, xb0, xb1), scq, a1);
        }
    };
    step8(w4.x, sc.x, f4_base + 0u);
    step8(w4.y, sc.x, f4_base + 2u);
    step8(w4.z, sc.y, f4_base + 4u);
    step8(w4.w, sc.y, f4_base + 6u);
}

/* NVFP4 0%-Idle Sub-Warp (SUB=8: K=2304 -> 72=8*9 exact!) Law-7 0-ULP Interleaved w13 + SiTU Decode/Verify (M <= 16).
 *   Grid = dim3(ceil(I / 16), M * top_k), Block = 128 (16 sub-warps of 8 lanes = 16 channels j / CTA).
 *   8 lanes x 16B = 128B exact cache line/iter, #pragma unroll 2 hoists LDG.128.NA, 0 SMEM, 0 spills! */
__global__ __launch_bounds__(128, 4)
void k_ink2_moe_nvfp4_w13_situ_pdl(
    Ink2MoeProj w13,                        /* [E, 2*I, K/2] U8, scales [E, 2*I, K/16] U8, outer[E] */
    const float*    __restrict__ x_in,      /* [M, K] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ act_out,   /* [M * top_k, I] */
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u; /* 0..15 */
    const uint32_t slane = threadIdx.x & 7u;  /* 0..7  */
    const uint32_t j     = blockIdx.x * 16u + sub;
    const uint32_t u_id  = blockIdx.y;
    const uint32_t I     = w13.N >> 1u;
    const uint32_t K     = w13.K;

    if (u_id < u_num[0] && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g32 = K >> 5u;
        const uint32_t k_b   = K >> 1u;
        const uint32_t k_g   = K >> 4u;
        const float outer    = (w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * k_b);
        const uint4* wu4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * k_b);
        const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g);
        const uint16_t* su2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g);

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
            const float4* x1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);

            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

            if (c_now == 1u) {
                #pragma unroll 1
                for (uint32_t g = slane; g < n_g32; g += 8u) {
                    ink2_nvfp4_dot32_dual_c<1u>(
                        load_u4_l1_noalloc(wg4, g), __ldg(&sg2[g]),
                        load_u4_l1_noalloc(wu4, g), __ldg(&su2[g]),
                        g, x0, x1, ag0, ag1, au0, au1);
                }
            } else {
                #pragma unroll 1
                for (uint32_t g = slane; g < n_g32; g += 8u) {
                    ink2_nvfp4_dot32_dual_c<2u>(
                        load_u4_l1_noalloc(wg4, g), __ldg(&sg2[g]),
                        load_u4_l1_noalloc(wu4, g), __ldg(&su2[g]),
                        g, x0, x1, ag0, ag1, au0, au1);
                }
            }

            const float gv0 = ink2_subwarp_sum<8u>(ag0) * outer;
            const float uv0 = ink2_subwarp_sum<8u>(au0) * outer;
            if (slane == 0u) {
                act_out[static_cast<size_t>(sl0) * I + j] =
                    ink2_situ_f32(gv0, uv0, gate_cap, inv_gcap, up_cap, inv_ucap);
            }
            if (c_now > 1u) {
                const float gv1 = ink2_subwarp_sum<8u>(ag1) * outer;
                const float uv1 = ink2_subwarp_sum<8u>(au1) * outer;
                if (slane == 0u) {
                    act_out[static_cast<size_t>(sl1) * I + j] =
                        ink2_situ_f32(gv1, uv1, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* M == 1 Zero-Dedup NVFP4 w13 + SiTU (0-ULP BIT-IDENTICAL to k_ink2_moe_nvfp4_w13_situ_pdl!).
 * Grid = dim3(ceil(I / 16), top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_ink2_moe_nvfp4_m1_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*   __restrict__ x_in,    /* [1, K] */
    const int32_t* __restrict__ top_ids, /* [top_k] */
    float*         __restrict__ act_out, /* [top_k, I] */
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u;
    const uint32_t slane = threadIdx.x & 7u;
    const uint32_t j     = blockIdx.x * 16u + sub;
    const uint32_t ks    = blockIdx.y;
    const uint32_t I     = w13.N >> 1u;
    const uint32_t K     = w13.K;

    if (ks < top_k && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(top_ids[ks]);
        const uint32_t n_g32 = K >> 5u;
        const uint32_t k_b   = K >> 1u;
        const uint32_t k_g   = K >> 4u;
        const float outer    = (w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * k_b);
        const uint4* wu4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * k_b);
        const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g);
        const uint16_t* su2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g);
        const float4* x0    = reinterpret_cast<const float4*>(x_in);

        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        #pragma unroll 2
        for (uint32_t g = slane; g < n_g32; g += 8u) {
            ink2_nvfp4_dot32_dual_c<1u>(
                ink2_load_u4_na_l2_256(wg4, g), __ldg(&sg2[g]),
                ink2_load_u4_na_l2_256(wu4, g), __ldg(&su2[g]),
                g, x0, x0, ag0, ag1, au0, au1);
        }
        const float gv0 = ink2_subwarp_sum<8u>(ag0) * outer;
        const float uv0 = ink2_subwarp_sum<8u>(au0) * outer;
        if (slane == 0u) {
            act_out[static_cast<size_t>(ks) * I + j] =
                ink2_situ_f32(gv0, uv0, gate_cap, inv_gcap, up_cap, inv_ucap);
        }
    }
    BE_PDL_TAIL();
}

/* NVFP4 0%-Idle Sub-Warp (SUB=4: K=1152 -> 36=4*9 exact!) Law-7 0-ULP w2 (Down) Decode/Verify (M <= 16).
 * Grid = dim3(ceil(D / 32), M * top_k), Block = 128 (32 sub-warps of 4 lanes = 32 rows / CTA). */
__global__ __launch_bounds__(128, 6)
void k_ink2_moe_nvfp4_w2_pdl(
    Ink2MoeProj w2,                         /* [E, D, I/2] U8, scales [E, D, I/16] U8, outer[E] */
    const float*    __restrict__ act_in,    /* [M * top_k, I] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ down_out)  /* [M * top_k, D] */
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 2u; /* 0..31 */
    const uint32_t slane = threadIdx.x & 3u;  /* 0..3  */
    const uint32_t row   = blockIdx.x * 32u + sub;
    const uint32_t u_id  = blockIdx.y;
    const uint32_t D     = w2.N;
    const uint32_t K     = w2.K;

    if (u_id < u_num[0] && row < D && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g32 = K >> 5u;
        const uint32_t k_b   = K >> 1u;
        const uint32_t k_g   = K >> 4u;
        const float outer    = (w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f;

        const size_t r_abs  = static_cast<size_t>(eid) * D + row;
        const uint4* w4p    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * k_b);
        const uint16_t* sp2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g);

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl0) * K);
            const float4* x1 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl1) * K);

            float a0 = 0.0f, a1 = 0.0f;
            if (c_now == 1u) {
                #pragma unroll 2
                for (uint32_t g = slane; g < n_g32; g += 4u) {
                    ink2_nvfp4_dot32_single_c<1u>(load_u4_l1_noalloc(w4p, g), __ldg(&sp2[g]), g, x0, x1, a0, a1);
                }
            } else {
                #pragma unroll 1
                for (uint32_t g = slane; g < n_g32; g += 4u) {
                    ink2_nvfp4_dot32_single_c<2u>(load_u4_l1_noalloc(w4p, g), __ldg(&sp2[g]), g, x0, x1, a0, a1);
                }
            }

            const float r0 = ink2_subwarp_sum<4u>(a0) * outer;
            if (slane == 0u) down_out[static_cast<size_t>(sl0) * D + row] = r0;
            if (c_now > 1u) {
                const float r1 = ink2_subwarp_sum<4u>(a1) * outer;
                if (slane == 0u) down_out[static_cast<size_t>(sl1) * D + row] = r1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* M == 1 Expert-Uniform-Per-Warp Fused NVFP4 w2 + Weighted Reduce (top_k <= 8, 256B SMEM, 0-ULP == M=2..16!).
 * 8 warps = 8 experts (1 expert/warp -> 100% L1-broadcast act_in[ks] + 8 contiguous rows/warp coalesced DRAM burst!),
 * 2-stage L2::256B prefetch, reduces 8 experts across warps in 256B SMEM with 1 barrier!
 * Grid = dim3(ceil(D / 8)), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_nvfp4_m1_w2_reduce_pdl(
    Ink2MoeProj w2,
    const float*   __restrict__ act_in,  /* [top_k, I] */
    const int32_t* __restrict__ top_ids, /* [top_k] */
    const float*   __restrict__ top_w,   /* [top_k] */
    float*         __restrict__ out,     /* [D] */
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ float s_res[8][8]; /* [ks][r_loc] = 256B */
    const uint32_t tid   = threadIdx.x;
    const uint32_t ks    = tid >> 5u;   /* 0..7 -> 1 warp per expert! */
    const uint32_t lane  = tid & 31u;
    const uint32_t r_loc = lane >> 2u;  /* 0..7 -> 8 contiguous rows/CTA */
    const uint32_t slane = lane & 3u;   /* 0..3 -> 4 lanes/row (36 = 4*9 exact!) */
    const uint32_t row0  = blockIdx.x * 8u;
    const uint32_t row   = row0 + r_loc;
    const uint32_t D     = w2.N;
    const uint32_t K     = w2.K;

    if (row0 < D && (K & 31u) == 0u && top_k > 0u && top_k <= 8u) {
        if (ks < top_k && row < D) {
            const uint32_t eid   = static_cast<uint32_t>(top_ids[ks]);
            const uint32_t n_g32 = K >> 5u;
            const uint32_t k_b   = K >> 1u;
            const uint32_t k_g   = K >> 4u;
            const float outer    = (w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f;
            const size_t r_abs   = static_cast<size_t>(eid) * D + row;
            const uint4* w4p     = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * k_b);
            const uint16_t* sp2  = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g);
            const float4* x0     = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(ks) * K);

            float a0 = 0.0f, a1 = 0.0f;
            if (slane < n_g32) {
                uint4 w_c = ink2_load_u4_na_l2_256(w4p, slane);
                uint16_t s_c = __ldg(&sp2[slane]);
                #pragma unroll 2
                for (uint32_t g = slane; g < n_g32; g += 4u) {
                    const uint32_t gn = g + 4u;
                    uint4 w_n = make_uint4(0,0,0,0); uint16_t s_n = 0u;
                    if (gn < n_g32) {
                        w_n = ink2_load_u4_na_l2_256(w4p, gn);
                        s_n = __ldg(&sp2[gn]);
                    }
                    ink2_nvfp4_dot32_single_c<1u>(w_c, s_c, g, x0, x0, a0, a1);
                    w_c = w_n; s_c = s_n;
                }
            }
            const float rv = ink2_subwarp_sum<4u>(a0) * outer;
            if (slane == 0u) s_res[ks][r_loc] = rv;
        }
        __syncthreads();
        if (tid < 8u && (row0 + tid) < D) {
            float acc = 0.0f;
            for (uint32_t ek = 0u; ek < top_k; ++ek) {
                acc = fmaf(__ldg(&top_w[ek]), s_res[ek][tid], acc);
            }
            out[row0 + tid] = acc;
        }
    }
    BE_PDL_TAIL();
}

/* Helper: Hardware-unpack MXFP8 16-element dual (gate + up) dot across C in {1, 2} rows (ZERO SMEM LUT!). */
template <uint32_t C>
__device__ __forceinline__ void ink2_mxfp8_dot16_dual_c(
    uint4 wgv, float scg, uint4 wuv, float scu, uint32_t g16,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    float& ag0, float& ag1, float& au0, float& au1)
{
    const uint32_t f4_base = g16 << 2u;
    auto step4 = [&](uint32_t wgw, uint32_t wuw, uint32_t q) {
        const float2 g01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wgw & 0xFFFFu));
        const float2 g23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wgw >> 16u));
        const float2 u01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wuw & 0xFFFFu));
        const float2 u23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wuw >> 16u));
        const float4 xa = __ldg(x0 + f4_base + q);
        ag0 = fmaf(fmaf(g23.y, xa.w, fmaf(g23.x, xa.z, fmaf(g01.y, xa.y, g01.x * xa.x))), scg, ag0);
        au0 = fmaf(fmaf(u23.y, xa.w, fmaf(u23.x, xa.z, fmaf(u01.y, xa.y, u01.x * xa.x))), scu, au0);
        if constexpr (C >= 2u) {
            const float4 xb = __ldg(x1 + f4_base + q);
            ag1 = fmaf(fmaf(g23.y, xb.w, fmaf(g23.x, xb.z, fmaf(g01.y, xb.y, g01.x * xb.x))), scg, ag1);
            au1 = fmaf(fmaf(u23.y, xb.w, fmaf(u23.x, xb.z, fmaf(u01.y, xb.y, u01.x * xb.x))), scu, au1);
        }
    };
    step4(wgv.x, wuv.x, 0u);
    step4(wgv.y, wuv.y, 1u);
    step4(wgv.z, wuv.z, 2u);
    step4(wgv.w, wuv.w, 3u);
}

/* Helper: Hardware-unpack MXFP8 16-element single-row dot across C in {1, 2} rows (ZERO SMEM LUT!). */
template <uint32_t C>
__device__ __forceinline__ void ink2_mxfp8_dot16_single_c(
    uint4 w4, float sc, uint32_t g16,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    float& a0, float& a1)
{
    const uint32_t f4_base = g16 << 2u;
    auto step4 = [&](uint32_t ww, uint32_t q) {
        const float2 f01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(ww & 0xFFFFu));
        const float2 f23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(ww >> 16u));
        const float4 xa = __ldg(x0 + f4_base + q);
        a0 = fmaf(fmaf(f23.y, xa.w, fmaf(f23.x, xa.z, fmaf(f01.y, xa.y, f01.x * xa.x))), sc, a0);
        if constexpr (C >= 2u) {
            const float4 xb = __ldg(x1 + f4_base + q);
            a1 = fmaf(fmaf(f23.y, xb.w, fmaf(f23.x, xb.z, fmaf(f01.y, xb.y, f01.x * xb.x))), sc, a1);
        }
    };
    step4(w4.x, 0u);
    step4(w4.y, 1u);
    step4(w4.z, 2u);
    step4(w4.w, 3u);
}

/* MXFP8 0%-Idle Sub-Warp (SUB=16: K=2304 -> 144=16*9 exact!) Zero-SMEM Law-7 0-ULP Interleaved w13 + SiTU (M <= 16).
 * Grid = dim3(ceil(I / 8), M * top_k), Block = 128 (8 sub-warps of 16 lanes = 8 channels / CTA). */
__global__ __launch_bounds__(128, 5)
void k_ink2_moe_mxfp8_w13_situ_pdl(
    Ink2MoeProj w13,                        /* [E, 2*I, K] F8_E4M3 U8, scales [E, 2*I, K/32] UE8M0 */
    const float*    __restrict__ x_in,      /* [M, K] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ act_out,   /* [M * top_k, I] */
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 4u; /* 0..7  */
    const uint32_t slane = threadIdx.x & 15u; /* 0..15 */
    const uint32_t j     = blockIdx.x * 8u + sub;
    const uint32_t u_id  = blockIdx.y;
    const uint32_t I     = w13.N >> 1u;
    const uint32_t K     = w13.K;

    if (u_id < u_num[0] && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g16 = K >> 4u;
        const uint32_t k_g   = K >> 5u;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * K);
        const uint4* wu4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * K);
        const uint8_t* sg = reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g;
        const uint8_t* su = reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g;

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
            const float4* x1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);

            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

            if (c_now == 1u) {
                #pragma unroll 1
                for (uint32_t g = slane; g < n_g16; g += 16u) {
                    ink2_mxfp8_dot16_dual_c<1u>(
                        load_u4_l1_noalloc(wg4, g), ink2_ue8m0_to_f32(__ldg(&sg[g >> 1u])),
                        load_u4_l1_noalloc(wu4, g), ink2_ue8m0_to_f32(__ldg(&su[g >> 1u])),
                        g, x0, x1, ag0, ag1, au0, au1);
                }
            } else {
                #pragma unroll 1
                for (uint32_t g = slane; g < n_g16; g += 16u) {
                    ink2_mxfp8_dot16_dual_c<2u>(
                        load_u4_l1_noalloc(wg4, g), ink2_ue8m0_to_f32(__ldg(&sg[g >> 1u])),
                        load_u4_l1_noalloc(wu4, g), ink2_ue8m0_to_f32(__ldg(&su[g >> 1u])),
                        g, x0, x1, ag0, ag1, au0, au1);
                }
            }

            const float gv0 = ink2_subwarp_sum<16u>(ag0);
            const float uv0 = ink2_subwarp_sum<16u>(au0);
            if (slane == 0u) {
                act_out[static_cast<size_t>(sl0) * I + j] =
                    ink2_situ_f32(gv0, uv0, gate_cap, inv_gcap, up_cap, inv_ucap);
            }
            if (c_now > 1u) {
                const float gv1 = ink2_subwarp_sum<16u>(ag1);
                const float uv1 = ink2_subwarp_sum<16u>(au1);
                if (slane == 0u) {
                    act_out[static_cast<size_t>(sl1) * I + j] =
                        ink2_situ_f32(gv1, uv1, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* M == 1 Zero-Dedup MXFP8 w13 + SiTU (0-ULP BIT-IDENTICAL to k_ink2_moe_mxfp8_w13_situ_pdl!).
 * Grid = dim3(ceil(I / 8), top_k), Block = 128. */
__global__ __launch_bounds__(128, 8)
void k_ink2_moe_mxfp8_m1_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*   __restrict__ x_in,
    const int32_t* __restrict__ top_ids,
    float*         __restrict__ act_out,
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 4u;
    const uint32_t slane = threadIdx.x & 15u;
    const uint32_t j     = blockIdx.x * 8u + sub;
    const uint32_t ks    = blockIdx.y;
    const uint32_t I     = w13.N >> 1u;
    const uint32_t K     = w13.K;

    if (ks < top_k && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(top_ids[ks]);
        const uint32_t n_g16 = K >> 4u;
        const uint32_t k_g   = K >> 5u;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * K);
        const uint4* wu4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * K);
        const uint8_t* sg = reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g;
        const uint8_t* su = reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g;
        const float4* x0  = reinterpret_cast<const float4*>(x_in);

        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        #pragma unroll 3
        for (uint32_t g = slane; g < n_g16; g += 16u) {
            ink2_mxfp8_dot16_dual_c<1u>(
                ink2_load_u4_na_l2_256(wg4, g), ink2_ue8m0_to_f32(__ldg(&sg[g >> 1u])),
                ink2_load_u4_na_l2_256(wu4, g), ink2_ue8m0_to_f32(__ldg(&su[g >> 1u])),
                g, x0, x0, ag0, ag1, au0, au1);
        }
        const float gv0 = ink2_subwarp_sum<16u>(ag0);
        const float uv0 = ink2_subwarp_sum<16u>(au0);
        if (slane == 0u) {
            act_out[static_cast<size_t>(ks) * I + j] =
                ink2_situ_f32(gv0, uv0, gate_cap, inv_gcap, up_cap, inv_ucap);
        }
    }
    BE_PDL_TAIL();
}

/* MXFP8 0%-Idle Sub-Warp (SUB=4: K=1152 -> 72=4*18 exact!) Zero-SMEM Law-7 0-ULP w2 (Down) (M <= 16).
 * Grid = dim3(ceil(D / 32), M * top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_ink2_moe_mxfp8_w2_pdl(
    Ink2MoeProj w2,                         /* [E, D, I] F8_E4M3 U8, scales [E, D, I/32] UE8M0 */
    const float*    __restrict__ act_in,    /* [M * top_k, I] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ down_out)  /* [M * top_k, D] */
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 2u; /* 0..31 */
    const uint32_t slane = threadIdx.x & 3u;  /* 0..3  */
    const uint32_t row   = blockIdx.x * 32u + sub;
    const uint32_t u_id  = blockIdx.y;
    const uint32_t D     = w2.N;
    const uint32_t K     = w2.K;

    if (u_id < u_num[0] && row < D && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g16 = K >> 4u;
        const uint32_t k_g   = K >> 5u;

        const size_t r_abs = static_cast<size_t>(eid) * D + row;
        const uint4* w4p   = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * K);
        const uint8_t* sp  = reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g;

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl0) * K);
            const float4* x1 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl1) * K);

            float a0 = 0.0f, a1 = 0.0f;
            if (c_now == 1u) {
                #pragma unroll 2
                for (uint32_t g = slane; g < n_g16; g += 4u) {
                    ink2_mxfp8_dot16_single_c<1u>(load_u4_l1_noalloc(w4p, g), ink2_ue8m0_to_f32(__ldg(&sp[g >> 1u])), g, x0, x1, a0, a1);
                }
            } else {
                #pragma unroll 1
                for (uint32_t g = slane; g < n_g16; g += 4u) {
                    ink2_mxfp8_dot16_single_c<2u>(load_u4_l1_noalloc(w4p, g), ink2_ue8m0_to_f32(__ldg(&sp[g >> 1u])), g, x0, x1, a0, a1);
                }
            }

            const float r0 = ink2_subwarp_sum<4u>(a0);
            if (slane == 0u) down_out[static_cast<size_t>(sl0) * D + row] = r0;
            if (c_now > 1u) {
                const float r1 = ink2_subwarp_sum<4u>(a1);
                if (slane == 0u) down_out[static_cast<size_t>(sl1) * D + row] = r1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* M == 1 Expert-Uniform-Per-Warp Fused MXFP8 w2 + Weighted Reduce (top_k <= 8, 256B SMEM, 0-ULP == M=2..16!).
 * Grid = dim3(ceil(D / 8)), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_mxfp8_m1_w2_reduce_pdl(
    Ink2MoeProj w2,
    const float*   __restrict__ act_in,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ top_w,
    float*         __restrict__ out,
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ float s_res[8][8];
    const uint32_t tid   = threadIdx.x;
    const uint32_t ks    = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t r_loc = lane >> 2u;
    const uint32_t slane = lane & 3u;
    const uint32_t row0  = blockIdx.x * 8u;
    const uint32_t row   = row0 + r_loc;
    const uint32_t D     = w2.N;
    const uint32_t K     = w2.K;

    if (row0 < D && (K & 31u) == 0u && top_k > 0u && top_k <= 8u) {
        if (ks < top_k && row < D) {
            const uint32_t eid   = static_cast<uint32_t>(top_ids[ks]);
            const uint32_t n_g16 = K >> 4u;
            const uint32_t k_g   = K >> 5u;
            const size_t r_abs   = static_cast<size_t>(eid) * D + row;
            const uint4* w4p     = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * K);
            const uint8_t* sp    = reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g;
            const float4* x0     = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(ks) * K);

            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll 3
            for (uint32_t g = slane; g < n_g16; g += 4u) {
                ink2_mxfp8_dot16_single_c<1u>(ink2_load_u4_na_l2_256(w4p, g), ink2_ue8m0_to_f32(__ldg(&sp[g >> 1u])), g, x0, x0, a0, a1);
            }
            const float rv = ink2_subwarp_sum<4u>(a0);
            if (slane == 0u) s_res[ks][r_loc] = rv;
        }
        __syncthreads();
        if (tid < 8u && (row0 + tid) < D) {
            float acc = 0.0f;
            for (uint32_t ek = 0u; ek < top_k; ++ek) {
                acc = fmaf(__ldg(&top_w[ek]), s_res[ek][tid], acc);
            }
            out[row0 + tid] = acc;
        }
    }
    BE_PDL_TAIL();
}

/* BF16 Interleaved w13 + SiTU Decode/Verify (supports arbitrary odd D & I!).
 * Grid = dim3(ceil(I / 8), M * top_k), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_bf16_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ act_out,
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t j    = blockIdx.x * 8u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t I    = w13.N >> 1u;
    const uint32_t K    = w13.K;

    if (u_id < u_num[0] && j < I) {
        const uint32_t eid = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off = u_off[u_id];
        const uint32_t cnt = u_cnt[u_id];
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const __nv_bfloat16* wg = reinterpret_cast<const __nv_bfloat16*>(w13.d_w) + rg * K;
        const __nv_bfloat16* wu = wg + K;

        for (uint32_t s = 0u; s < cnt; ++s) {
            const uint32_t sl = u_slots[off + s];
            const float* xr = x_in + static_cast<size_t>(sl / top_k) * K;
            float ag = 0.0f, au = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float xv = xr[k];
                ag = fmaf(bf16_to_f32_exact(__ldg(&wg[k])), xv, ag);
                au = fmaf(bf16_to_f32_exact(__ldg(&wu[k])), xv, au);
            }
            const float gv = warp_reduce_sum(ag);
            const float uv = warp_reduce_sum(au);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl) * I + j] =
                    ink2_situ_f32(gv, uv, gate_cap, inv_gcap, up_cap, inv_ucap);
            }
        }
    }
    BE_PDL_TAIL();
}

/* BF16 w2 (Down) Decode/Verify (supports arbitrary odd D & I!).
 * Grid = dim3(ceil(D / 8), M * top_k), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_bf16_w2_pdl(
    Ink2MoeProj w2,
    const float*    __restrict__ act_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ down_out)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t D    = w2.N;
    const uint32_t K    = w2.K;

    if (u_id < u_num[0] && row < D) {
        const uint32_t eid = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off = u_off[u_id];
        const uint32_t cnt = u_cnt[u_id];
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w2.d_w) +
                                  (static_cast<size_t>(eid) * D + row) * K;
        for (uint32_t s = 0u; s < cnt; ++s) {
            const uint32_t sl = u_slots[off + s];
            const float* xr = act_in + static_cast<size_t>(sl) * K;
            float a = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                a = fmaf(bf16_to_f32_exact(__ldg(&wr[k])), xr[k], a);
            }
            const float r = warp_reduce_sum(a);
            if (lane == 0u) down_out[static_cast<size_t>(sl) * D + row] = r;
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Weighted MoE Reduce across k = 0..top_k-1 (SMEM top_w cache + unrolled streaming loads).
 * Grid = dim3(ceil(D / 256), M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_weighted_reduce_pdl(
    const float* __restrict__ down_slots, /* [M * top_k, D] */
    const float* __restrict__ top_w,      /* [M, top_k] */
    float*       __restrict__ out,        /* [M, D] */
    uint32_t M, uint32_t top_k, uint32_t D)
{
    BE_PDL_ENTRY();
    __shared__ float s_w[kInk2MaxTopK];
    const uint32_t tid = threadIdx.x;
    const uint32_t d   = blockIdx.x * 256u + tid;
    const uint32_t m   = blockIdx.y;
    if (m < M && top_k <= kInk2MaxTopK) {
        const size_t base_k = static_cast<size_t>(m) * top_k;
        if (tid < top_k) s_w[tid] = __ldg(&top_w[base_k + tid]);
        __syncthreads();
        if (d < D) {
            float acc = 0.0f;
            if (top_k == 8u) {
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t bits = load_u32_l1_noalloc(
                        reinterpret_cast<const uint32_t*>(down_slots + (base_k + k) * D), d);
                    acc = fmaf(s_w[k], __uint_as_float(bits), acc);
                }
            } else {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t bits = load_u32_l1_noalloc(
                        reinterpret_cast<const uint32_t*>(down_slots + (base_k + k) * D), d);
                    acc = fmaf(s_w[k], __uint_as_float(bits), acc);
                }
            }
            out[static_cast<size_t>(m) * D + d] = acc;
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4B: Expert-Grouped Blackwell BF16 Tensor Core Prefill (M >= 17)
 *           Single-Pass Interleaved w13 + Register-Fused SiTU(d0, d1)!
 * ============================================================================ */

/* Zero-sync GPU SMEM-histogram & configurable-BM tile planner for M >= 17 grouped TC prefill.
 * Grid = 1, Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_group_plan_pdl(
    const int32_t* __restrict__ top_ids,      /* [M * top_k] */
    uint32_t*      __restrict__ exp_counts,   /* [E] */
    uint32_t*      __restrict__ exp_offs,     /* [E] */
    int32_t*       __restrict__ sorted_tok,   /* [M * top_k] */
    int32_t*       __restrict__ sorted_slot,  /* [M * top_k] */
    int32_t*       __restrict__ tile_exp,     /* [max_tiles] */
    uint32_t*      __restrict__ tile_m0,      /* [max_tiles] */
    uint32_t*      __restrict__ tile_mc,      /* [max_tiles] */
    uint32_t*      __restrict__ num_tiles,    /* [1] */
    uint32_t M, uint32_t top_k, uint32_t E, uint32_t tile_bm = kInk2TcBM)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[kInk2MaxRouterE];
    __shared__ uint32_t s_off[kInk2MaxRouterE];
    const uint32_t tid   = threadIdx.x;
    const uint32_t total = M * top_k;
    const uint32_t bm    = (tile_bm > 0u) ? tile_bm : kInk2TcBM;

    if (E <= kInk2MaxRouterE) {
        for (uint32_t e = tid; e < E; e += 256u) s_cnt[e] = 0u;
        __syncthreads();

        for (uint32_t sl = tid; sl < total; sl += 256u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < E) atomicAdd(&s_cnt[eid], 1u);
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t run = 0u;
            uint32_t nt  = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t c = s_cnt[e];
                s_off[e]      = run;
                exp_offs[e]   = run;
                s_cnt[e]      = 0u;
                exp_counts[e] = c;
                for (uint32_t off = 0u; off < c; off += bm) {
                    tile_exp[nt] = static_cast<int32_t>(e);
                    tile_m0[nt]  = run + off;
                    tile_mc[nt]  = min(bm, c - off);
                    ++nt;
                }
                run += c;
            }
            num_tiles[0] = nt;
        }
        __syncthreads();

        for (uint32_t sl = tid; sl < total; sl += 256u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < E) {
                const uint32_t dst = s_off[eid] + atomicAdd(&s_cnt[eid], 1u);
                sorted_tok[dst]  = static_cast<int32_t>(sl / top_k);
                sorted_slot[dst] = static_cast<int32_t>(sl);
            }
        }
    } else {
        for (uint32_t e = tid; e < E; e += 256u) exp_counts[e] = 0u;
        __syncthreads();
        for (uint32_t sl = tid; sl < total; sl += 256u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < E) atomicAdd(&exp_counts[eid], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t run = 0u, nt = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t c = exp_counts[e];
                exp_offs[e] = run;
                exp_counts[e] = 0u;
                for (uint32_t off = 0u; off < c; off += bm) {
                    tile_exp[nt] = static_cast<int32_t>(e);
                    tile_m0[nt]  = run + off;
                    tile_mc[nt]  = min(bm, c - off);
                    ++nt;
                }
                run += c;
            }
            num_tiles[0] = nt;
        }
        __syncthreads();
        for (uint32_t sl = tid; sl < total; sl += 256u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < E) {
                const uint32_t dst = exp_offs[eid] + atomicAdd(&exp_counts[eid], 1u);
                sorted_tok[dst]  = static_cast<int32_t>(sl / top_k);
                sorted_slot[dst] = static_cast<int32_t>(sl);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4C: Native Blackwell OMMA.SF (NVFP4, 493.7 TF) & QMMA.SF (MXFP8, 246.8 TF)
 *           Expert-Grouped Prefill (sm_120a / sm_121a)
 *   - 0-way bank-conflict XOR swizzle: (c4 ^ ((r >> 1u) & 3u)) << 2u
 *   - Register-pipelined LDG.128.NA double-buffering (0 LDGSTS -> guaranteed odd_ur=0!)
 *   - <= 37 KiB SMEM (fits 48 KiB default carveout -> 2 CTAs/SM), 0 spills, 0 WAR races
 *   - Register-fused SiTU -> contiguous sorted NVFP4 / MXFP8 activation write
 *   - Deterministic fixed-point 128-bit red.relaxed.gpu.global.add.v4.f32 for NVFP4 w2!
 * ============================================================================ */

/* Per-token FP32 -> NVFP4 (optional 2-pass residual hi+lo for BF16-class <0.6% rel_l2).
 * Grid = ceil(rows / 8), Block = 256 (8 warps = 8 rows / CTA). */
template <bool TWO_PASS>
__global__ __launch_bounds__(256, 4)
void k_ink2_quant_f32_to_nvfp4_pdl(
    const float* __restrict__ src,       /* [rows, K] */
    uint8_t*     __restrict__ dst_fp4,   /* [rows, K/2] */
    uint8_t*     __restrict__ dst_sf,    /* [rows, K/16] */
    uint8_t*     __restrict__ dst_fp4_lo,/* nullable when !TWO_PASS: [rows, K/2] */
    uint8_t*     __restrict__ dst_sf_lo, /* nullable when !TWO_PASS: [rows, K/16] */
    float*       __restrict__ dst_s2,    /* [rows] */
    uint32_t rows, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < rows && (K & 15u) == 0u) {
        const uint32_t k4 = K >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(row) * K);
        float rmax = 0.0f;
        for (uint32_t i = lane; i < k4; i += 32u) {
            const float4 v = __ldg(x4 + i);
            rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        rmax = warp_reduce_max(rmax);
        const float s2 = (rmax > 1e-12f) ? (rmax / (448.0f * 6.0f)) : 1.0f;
        if (lane == 0u) dst_s2[row] = s2;
        const float inv_s2 = 1.0f / s2;

        const uint32_t n_grp = K >> 4u;
        uint8_t* q_row = dst_fp4 + static_cast<size_t>(row) * (K >> 1u);
        uint8_t* s_row = dst_sf  + static_cast<size_t>(row) * n_grp;
        uint8_t* q_lo  = TWO_PASS ? (dst_fp4_lo + static_cast<size_t>(row) * (K >> 1u)) : nullptr;
        uint8_t* s_lo  = TWO_PASS ? (dst_sf_lo  + static_cast<size_t>(row) * n_grp)     : nullptr;

        for (uint32_t g = lane; g < n_grp; g += 32u) {
            const float4 v0 = __ldg(x4 + g * 4u + 0u), v1 = __ldg(x4 + g * 4u + 1u);
            const float4 v2 = __ldg(x4 + g * 4u + 2u), v3 = __ldg(x4 + g * 4u + 3u);
            const float vals[16] = {
                v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
            };
            float gmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) gmax = fmaxf(gmax, fabsf(vals[j]));
            const uint8_t sf_u8 = ink2_f32_to_ue4m3((gmax * (1.0f / 6.0f)) * inv_s2);
            s_row[g] = sf_u8;
            const float sf_f  = ink2_e4m3_to_f32(sf_u8);
            const float inv_q = (sf_f > 0.0f) ? (inv_s2 / sf_f) : 0.0f;

            uint32_t pk0 = 0u, pk1 = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                pk0 |= (ink2_f32x2_to_e2m1x2(vals[j * 2] * inv_q, vals[j * 2 + 1] * inv_q) << (j * 8));
                pk1 |= (ink2_f32x2_to_e2m1x2(vals[8 + j * 2] * inv_q, vals[8 + j * 2 + 1] * inv_q) << (j * 8));
            }
            *reinterpret_cast<uint2*>(q_row + g * 8u) = make_uint2(pk0, pk1);

            if constexpr (TWO_PASS) {
                const float sc_hi = sf_f * s2;
                float dq0[8], dq1[8], res[16];
                ink2_e2m1x8_to_f32x8(pk0, dq0);
                ink2_e2m1x8_to_f32x8(pk1, dq1);
                float rmax_lo = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    res[j]     = fmaf(-dq0[j], sc_hi, vals[j]);
                    res[8 + j] = fmaf(-dq1[j], sc_hi, vals[8 + j]);
                    rmax_lo = fmaxf(rmax_lo, fmaxf(fabsf(res[j]), fabsf(res[8 + j])));
                }
                const uint8_t sf1_u8 = ink2_f32_to_ue4m3((rmax_lo * (1.0f / 6.0f)) * inv_s2);
                s_lo[g] = sf1_u8;
                const float sf1_f  = ink2_e4m3_to_f32(sf1_u8);
                const float inv_q1 = (sf1_f > 0.0f) ? (inv_s2 / sf1_f) : 0.0f;
                uint32_t lk0 = 0u, lk1 = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lk0 |= (ink2_f32x2_to_e2m1x2(res[j * 2] * inv_q1, res[j * 2 + 1] * inv_q1) << (j * 8));
                    lk1 |= (ink2_f32x2_to_e2m1x2(res[8 + j * 2] * inv_q1, res[8 + j * 2 + 1] * inv_q1) << (j * 8));
                }
                *reinterpret_cast<uint2*>(q_lo + g * 8u) = make_uint2(lk0, lk1);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native Blackwell OMMA.SF Lockstep-L2 Interleaved w13 + Register-Fused SiTU -> Contiguous Sorted NVFP4!
 *   - BN = 128 interleaved rows (= 64 intermediate channels = 4 NVFP4 scale-16 groups)
 *   - BM = 128 (TWO_PASS=false) or BM = 64 (TWO_PASS=true), BK = 128 (2x m16n8k64_sf)
 *   - Grid = dim3(max_tiles, ceil(2*I / 128)): adjacent m-tiles of same (expert, n0) launch in lockstep -> L2 hit on W!
 *   - 39 KiB SMEM (<= 48 KiB default carveout -> 2 CTAs/SM), 0-way bank conflict, 0 LDGSTS, 0 spills!
 * Grid = dim3(max_tiles, ceil(2*I / 128)), Block = 256. */
template <bool TWO_PASS>
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_omma_w13_situ_pdl(
    Ink2MoeProj w13,
    const uint8_t*  __restrict__ x_fp4,       /* [M, K/2] */
    const uint8_t*  __restrict__ x_sf,        /* [M, K/16] */
    const uint8_t*  __restrict__ x_fp4_lo,    /* nullable when !TWO_PASS */
    const uint8_t*  __restrict__ x_sf_lo,     /* nullable when !TWO_PASS */
    const float*    __restrict__ x_s2,        /* [M] */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    uint8_t*        __restrict__ act_fp4,     /* [total, I/2] contiguous sorted order! */
    uint8_t*        __restrict__ act_sf,      /* [total, I/16] contiguous sorted order! */
    uint8_t*        __restrict__ act_fp4_lo,  /* nullable when !TWO_PASS */
    uint8_t*        __restrict__ act_sf_lo,   /* nullable when !TWO_PASS */
    float gate_cap, float up_cap, float act_s2)
{
    BE_PDL_ENTRY();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    static constexpr uint32_t kBM     = TWO_PASS ? 64u : 128u;
    static constexpr uint32_t kMSteps = TWO_PASS ? 2u : 4u;

    __shared__ union {
        struct {
            uint32_t s_W[2][128][16];  /* 16 KiB (0-way XOR swizzled) */
            uint32_t s_X[2][128][16];  /* 16 KiB (128 hi rows, or 64 hi + 64 lo) */
        } k;
        struct {
            uint2   fp4[kBM][4];       /* 4 KiB / 2 KiB */
            uint2   fp4_lo[kBM][4];    /* 4 KiB / 2 KiB */
            uint8_t sf[kBM][4];        /* 512 B / 256 B */
            uint8_t sf_lo[kBM][4];     /* 512 B / 256 B */
        } out;
    } sm;
    __shared__ uint32_t s_Ws[2][128][2]; /* 2 KiB */
    __shared__ uint32_t s_Xs[2][128][2]; /* 2 KiB */
    __shared__ int32_t  s_tok[kBM];
    __shared__ float    s_xs2[kBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.x;
    const uint32_t n0    = blockIdx.y * 128u;
    const uint32_t I     = w13.N >> 1u;

    if (t_idx < num_tiles[0] && n0 < w13.N && (w13.K & 63u) == 0u) {
        const uint32_t eid    = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0     = tile_m0[t_idx];
        const uint32_t mc     = tile_mc[t_idx];
        const uint32_t K      = w13.K;
        const uint32_t k_b    = K >> 1u;
        const uint32_t k_sfs  = K >> 4u;
        const uint32_t n_k128 = (K + 127u) >> 7u;

        if (tid < kBM) {
            if (tid < mc) {
                const int32_t tk = sorted_tok[m0 + tid];
                s_tok[tid] = tk;
                s_xs2[tid] = __ldg(&x_s2[tk]);
            } else {
                s_tok[tid] = -1;
                s_xs2[tid] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t wid    = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = wid >> 2u; /* 0..1 */
        const uint32_t warp_n = wid & 3u;  /* 0..3 -> 32 interleaved rows = 16 channels = 1 NVFP4 group */
        const uint32_t wm0    = warp_m * (kMSteps * 16u);
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u; /* 0..7 */
        const uint32_t t      = lane & 3u;  /* 0..3 */

        const uint32_t lr     = tid >> 2u; /* 0..63 */
        const uint32_t lc4    = tid & 3u;  /* 0..3 */
        const uint32_t swz_r0 = (lc4 ^ ((lr >> 1u) & 3u)) << 2u;
        const uint32_t swz_r1 = (lc4 ^ (((lr + 64u) >> 1u) & 3u)) << 2u;

        const size_t e_base = static_cast<size_t>(eid) * w13.N;
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w13.d_w);
        const uint8_t* s_base = reinterpret_cast<const uint8_t*>(w13.d_s);
        const float outer = (w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;

        const bool vw0 = (n0 + lr) < w13.N;
        const bool vw1 = (n0 + lr + 64u) < w13.N;
        const uint8_t* wp0 = vw0 ? (w_base + (e_base + n0 + lr)       * k_b)   : nullptr;
        const uint8_t* wp1 = vw1 ? (w_base + (e_base + n0 + lr + 64u) * k_b)   : nullptr;
        const uint8_t* sp0 = vw0 ? (s_base + (e_base + n0 + lr)       * k_sfs) : nullptr;
        const uint8_t* sp1 = vw1 ? (s_base + (e_base + n0 + lr + 64u) * k_sfs) : nullptr;

        const int32_t tk0 = s_tok[lr];
        const int32_t tk1 = TWO_PASS ? tk0 : s_tok[lr + 64u];
        const bool vx0 = (tk0 >= 0);
        const bool vx1 = (tk1 >= 0);
        const uint8_t* xp0  = vx0 ? (x_fp4 + static_cast<size_t>(tk0) * k_b)   : nullptr;
        const uint8_t* xsp0 = vx0 ? (x_sf  + static_cast<size_t>(tk0) * k_sfs) : nullptr;
        const uint8_t* xp1  = vx1 ? ((TWO_PASS ? x_fp4_lo : x_fp4) + static_cast<size_t>(tk1) * k_b)   : nullptr;
        const uint8_t* xsp1 = vx1 ? ((TWO_PASS ? x_sf_lo  : x_sf)  + static_cast<size_t>(tk1) * k_sfs) : nullptr;

        auto load_stage_regs = [&](uint32_t ks,
                                   uint4& rw0, uint4& rw1, uint4& rx0, uint4& rx1,
                                   uint32_t& rws0, uint32_t& rws1, uint32_t& rxs0, uint32_t& rxs1) {
            const uint32_t bo = ks * 64u + lc4 * 16u;
            const uint32_t so = ks * 8u  + lc4 * 4u;
            const bool kb_ok  = (bo < k_b);
            const bool ks_ok  = (lc4 < 2u) && (so < k_sfs);
            rw0 = (vw0 && kb_ok) ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp0 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rw1 = (vw1 && kb_ok) ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp1 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rx0 = (vx0 && kb_ok) ? __ldg(reinterpret_cast<const uint4*>(xp0 + bo))                  : make_uint4(0u,0u,0u,0u);
            rx1 = (vx1 && kb_ok) ? __ldg(reinterpret_cast<const uint4*>(xp1 + bo))                  : make_uint4(0u,0u,0u,0u);
            rws0 = (vw0 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(sp0  + so)) : 0u;
            rws1 = (vw1 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(sp1  + so)) : 0u;
            rxs0 = (vx0 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsp0 + so)) : 0u;
            rxs1 = (vx1 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsp1 + so)) : 0u;
        };

        auto store_stage_smem = [&](uint32_t st,
                                    uint4 rw0, uint4 rw1, uint4 rx0, uint4 rx1,
                                    uint32_t rws0, uint32_t rws1, uint32_t rxs0, uint32_t rxs1) {
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr][swz_r0])       = rw0;
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr + 64u][swz_r1]) = rw1;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr][swz_r0])       = rx0;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr + 64u][swz_r1]) = rx1;
            if (lc4 < 2u) {
                s_Ws[st][lr][lc4]       = rws0;
                s_Ws[st][lr + 64u][lc4] = rws1;
                s_Xs[st][lr][lc4]       = rxs0;
                s_Xs[st][lr + 64u][lc4] = rxs1;
            }
        };

        float d0[kMSteps][4], d1[kMSteps][4], d2[kMSteps][4], d3[kMSteps][4];
        #pragma unroll
        for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                d0[ms][ns] = 0.0f; d1[ms][ns] = 0.0f; d2[ms][ns] = 0.0f; d3[ms][ns] = 0.0f;
            }
        }

        /* Prologue: stage 0 */
        {
            uint4 rw0, rw1, rx0, rx1;
            uint32_t rws0, rws1, rxs0, rxs1;
            load_stage_regs(0u, rw0, rw1, rx0, rx1, rws0, rws1, rxs0, rxs1);
            store_stage_smem(0u, rw0, rw1, rx0, rx1, rws0, rws1, rxs0, rxs1);
            __syncthreads();
        }

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < n_k128; ++ks) {
            const uint32_t cur = ks & 1u;
            const bool has_nxt = (ks + 1u < n_k128);
            uint4 nw0, nw1, nx0, nx1;
            uint32_t nws0, nws1, nxs0, nxs1;
            if (has_nxt) {
                load_stage_regs(ks + 1u, nw0, nw1, nx0, nx1, nws0, nws1, nxs0, nxs1);
            }

            const uint32_t n_sk = ((ks * 128u + 64u) < K) ? 2u : 1u;
            #pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                if (sk < n_sk) {
                    const uint32_t c0_k = sk * 2u;
                    const uint32_t c1_k = sk * 2u + 1u;
                    const uint32_t sw_g0 = ((c0_k ^ ((g >> 1u) & 3u)) << 2u) + t;
                    const uint32_t sw_g1 = ((c1_k ^ ((g >> 1u) & 3u)) << 2u) + t;

                    uint32_t b0[4], b1[4], sfb[4];
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        const uint32_t bn = wn0 + ns * 8u + g;
                        b0[ns]  = sm.k.s_W[cur][bn][sw_g0];
                        b1[ns]  = sm.k.s_W[cur][bn][sw_g1];
                        sfb[ns] = (t == 0u) ? s_Ws[cur][bn][sk] : 0u;
                    }

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
                        const uint32_t ar0 = wm0 + ms * 16u + g;
                        const uint32_t ar8 = ar0 + 8u;
                        const uint32_t a0  = sm.k.s_X[cur][ar0][sw_g0];
                        const uint32_t a2  = sm.k.s_X[cur][ar0][sw_g1];
                        const uint32_t a1  = sm.k.s_X[cur][ar8][sw_g0];
                        const uint32_t a3  = sm.k.s_X[cur][ar8][sw_g1];
                        const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0][sk] : ((t == 1u) ? s_Xs[cur][ar8][sk] : 0u);
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            mma_nvfp4_m16n8k64_sf(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                  a0, a1, a2, a3, b0[ns], b1[ns], sfa, sfb[ns]);
                        }
                        if constexpr (TWO_PASS) {
                            const uint32_t lr0 = ar0 + 64u;
                            const uint32_t lr8 = ar8 + 64u;
                            const uint32_t la0 = sm.k.s_X[cur][lr0][sw_g0];
                            const uint32_t la2 = sm.k.s_X[cur][lr0][sw_g1];
                            const uint32_t la1 = sm.k.s_X[cur][lr8][sw_g0];
                            const uint32_t la3 = sm.k.s_X[cur][lr8][sw_g1];
                            const uint32_t lsfa = (t == 0u) ? s_Xs[cur][lr0][sk] : ((t == 1u) ? s_Xs[cur][lr8][sk] : 0u);
                            #pragma unroll
                            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                                mma_nvfp4_m16n8k64_sf(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                      la0, la1, la2, la3, b0[ns], b1[ns], lsfa, sfb[ns]);
                            }
                        }
                    }
                }
            }

            if (has_nxt) {
                store_stage_smem(cur ^ 1u, nw0, nw1, nx0, nx1, nws0, nws1, nxs0, nxs1);
                __syncthreads();
            }
        }
        __syncthreads(); /* Finish all SMEM reads of sm.k before writing sm.out! */

        /* Register-fused SiTU + Register-Quad NVFP4 Quantization -> Union SMEM */
        const float inv_gcap   = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap   = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const float inv_act_s2 = 1.0f / act_s2;

        auto quant_row16 = [&](uint32_t r_loc, const float (&gv)[4], const float (&uv)[4]) {
            const float sc = outer * s_xs2[r_loc];
            float act[4];
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                act[ns] = ink2_situ_f32(gv[ns] * sc, uv[ns] * sc, gate_cap, inv_gcap, up_cap, inv_ucap);
            }
            float gmax = fmaxf(fmaxf(fabsf(act[0]), fabsf(act[1])), fmaxf(fabsf(act[2]), fabsf(act[3])));
            gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 1));
            gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 2));
            const uint8_t sf0_u8 = ink2_f32_to_ue4m3((gmax * (1.0f / 6.0f)) * inv_act_s2);
            const float sf0_f  = ink2_e4m3_to_f32(sf0_u8);
            const float inv_q0 = (sf0_f > 0.0f) ? (inv_act_s2 / sf0_f) : 0.0f;

            uint32_t u_ev = 0u;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const float hi_a = __shfl_xor_sync(0xFFFFFFFFu, act[ns], 1);
                const uint32_t b = ink2_f32x2_to_e2m1x2(act[ns] * inv_q0, hi_a * inv_q0);
                u_ev |= (b << (ns * 8u));
            }
            const uint32_t u_od = __shfl_xor_sync(0xFFFFFFFFu, u_ev, 2);
            if (t == 0u && r_loc < mc) {
                const uint32_t pk0 = __byte_perm(u_ev, u_od, 0x5140u);
                const uint32_t pk1 = __byte_perm(u_ev, u_od, 0x7362u);
                sm.out.fp4[r_loc][warp_n] = make_uint2(pk0, pk1);
                sm.out.sf[r_loc][warp_n]  = sf0_u8;
            }

            if constexpr (TWO_PASS) {
                const float sc_hi = sf0_f * act_s2;
                float res[4];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t qn = ink2_f32x2_to_e2m1x2(act[ns] * inv_q0, 0.0f) & 0xFu;
                    res[ns] = fmaf(-ink2_e2m1_to_f32(qn), sc_hi, act[ns]);
                }
                float rmax = fmaxf(fmaxf(fabsf(res[0]), fabsf(res[1])), fmaxf(fabsf(res[2]), fabsf(res[3])));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                const uint8_t sf1_u8 = ink2_f32_to_ue4m3((rmax * (1.0f / 6.0f)) * inv_act_s2);
                const float sf1_f  = ink2_e4m3_to_f32(sf1_u8);
                const float inv_q1 = (sf1_f > 0.0f) ? (inv_act_s2 / sf1_f) : 0.0f;

                uint32_t lv_ev = 0u;
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const float hi_r = __shfl_xor_sync(0xFFFFFFFFu, res[ns], 1);
                    const uint32_t b = ink2_f32x2_to_e2m1x2(res[ns] * inv_q1, hi_r * inv_q1);
                    lv_ev |= (b << (ns * 8u));
                }
                const uint32_t lv_od = __shfl_xor_sync(0xFFFFFFFFu, lv_ev, 2);
                if (t == 0u && r_loc < mc) {
                    const uint32_t lk0 = __byte_perm(lv_ev, lv_od, 0x5140u);
                    const uint32_t lk1 = __byte_perm(lv_ev, lv_od, 0x7362u);
                    sm.out.fp4_lo[r_loc][warp_n] = make_uint2(lk0, lk1);
                    sm.out.sf_lo[r_loc][warp_n]  = sf1_u8;
                }
            }
        };

        #pragma unroll
        for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
            const uint32_t r0 = wm0 + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            quant_row16(r0, d0[ms], d1[ms]);
            quant_row16(r1, d2[ms], d3[ms]);
        }
        __syncthreads();

        /* Coalesced contiguous sorted write to act_fp4 / act_sf (4 groups of 16 = 32B/row!) */
        const uint32_t i_b   = I >> 1u;
        const uint32_t i_sfs = I >> 4u;
        const uint32_t j0    = n0 >> 1u;
        const uint32_t g0    = j0 >> 4u;
        for (uint32_t idx = tid; idx < mc * 4u; idx += 256u) {
            const uint32_t rr = idx >> 2u;
            const uint32_t gr = idx & 3u;
            if ((g0 + gr) < i_sfs) {
                const size_t slot = static_cast<size_t>(m0 + rr);
                *reinterpret_cast<uint2*>(act_fp4 + slot * i_b + (g0 + gr) * 8u) = sm.out.fp4[rr][gr];
                act_sf[slot * i_sfs + g0 + gr] = sm.out.sf[rr][gr];
                if constexpr (TWO_PASS) {
                    *reinterpret_cast<uint2*>(act_fp4_lo + slot * i_b + (g0 + gr) * 8u) = sm.out.fp4_lo[rr][gr];
                    act_sf_lo[slot * i_sfs + g0 + gr] = sm.out.sf_lo[rr][gr];
                }
            }
        }
    }
#else
    (void)w13; (void)x_fp4; (void)x_sf; (void)x_fp4_lo; (void)x_sf_lo; (void)x_s2;
    (void)sorted_tok; (void)tile_exp; (void)tile_m0; (void)tile_mc; (void)num_tiles;
    (void)act_fp4; (void)act_sf; (void)act_fp4_lo; (void)act_sf_lo;
    (void)gate_cap; (void)up_cap; (void)act_s2;
#endif
    BE_PDL_TAIL();
}

/* Deterministic fixed-point bound per sorted slot for 0-ULP red.add.v4.f32 in NVFP4 w2!
 * Grid = ceil(total / 8), Block = 256 (8 warps = 8 slots / CTA). */
template <bool TWO_PASS>
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_nvfp4_pair_bound_pdl(
    const uint8_t* __restrict__ act_sf,      /* [total, I/16] contiguous sorted */
    const uint8_t* __restrict__ act_sf_lo,   /* nullable when !TWO_PASS */
    const int32_t* __restrict__ sorted_slot, /* [total] */
    const int32_t* __restrict__ top_ids,     /* [total] */
    const float*   __restrict__ top_w,       /* [total] */
    const float*   __restrict__ w2_outer,    /* [E] nullable */
    float*         __restrict__ pair_bound,  /* [total] indexed by original slot! */
    uint32_t total, uint32_t n_sf, float act_s2)
{
    BE_PDL_ENTRY();
    const uint32_t slot_s = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane   = threadIdx.x & 31u;
    if (slot_s < total) {
        float sf_sum = 0.0f;
        const uint8_t* sp  = act_sf + static_cast<size_t>(slot_s) * n_sf;
        const uint8_t* spl = TWO_PASS ? (act_sf_lo + static_cast<size_t>(slot_s) * n_sf) : nullptr;
        for (uint32_t g = lane; g < n_sf; g += 32u) {
            sf_sum += ink2_e4m3_to_f32(__ldg(&sp[g]));
            if constexpr (TWO_PASS) sf_sum += ink2_e4m3_to_f32(__ldg(&spl[g]));
        }
        sf_sum = warp_reduce_sum(sf_sum);
        if (lane == 0u) {
            const int32_t sl = sorted_slot[slot_s];
            const int32_t eid = top_ids[sl];
            const float ow = (w2_outer != nullptr) ? __ldg(&w2_outer[eid]) : 1.0f;
            pair_bound[sl] = fabsf(top_w[sl]) * fabsf(ow) * (6.0f * 448.0f) * (sf_sum * 16.0f * 6.0f * act_s2);
        }
    }
    BE_PDL_TAIL();
}

/* Per-token deterministic power-of-2 quantum step (guarantees exact integer FP32 red.add!).
 * Grid = ceil(M / 256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_sum_step_pdl(
    const float* __restrict__ pair_bound, /* [M * top_k] */
    float*       __restrict__ sum_step,   /* [M] */
    uint32_t M, uint32_t top_k)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x * 256u + threadIdx.x;
    if (m < M) {
        float bound = 0.0f;
        const size_t base = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) bound += pair_bound[base + k];
        sum_step[m] = (bound > 1e-28f && bound < 1e28f)
            ? __uint_as_float((__float_as_uint(bound) & 0x7F800000u) - (22u << 23u))
            : 1.0f;
    }
    BE_PDL_TAIL();
}

/* Native Blackwell OMMA.SF Lockstep-L2 w2 (Down) + Deterministic Fixed-Point Fused Scatter-Add!
 *   - BN = 128 output cols, BM = 128 (1-pass) / 64 (2-pass), BK = 128
 *   - Grid = dim3(max_tiles, ceil(D / 128)): adjacent m-tiles of same (expert, n0) launch in lockstep -> L2 hit on W!
 *   - Eliminates 151 MB down_slots write + 151 MB weighted_reduce read!
 *   - 39 KiB SMEM (<= 48 KiB default carveout -> 2 CTAs/SM), 0-way bank conflict, 0 LDGSTS, 0 spills!
 * Grid = dim3(max_tiles, ceil(D / 128)), Block = 256. */
template <bool TWO_PASS>
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_omma_w2_pdl(
    Ink2MoeProj w2,
    const uint8_t*  __restrict__ act_fp4,     /* [total, K/2] contiguous sorted */
    const uint8_t*  __restrict__ act_sf,      /* [total, K/16] contiguous sorted */
    const uint8_t*  __restrict__ act_fp4_lo,  /* nullable when !TWO_PASS */
    const uint8_t*  __restrict__ act_sf_lo,   /* nullable when !TWO_PASS */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const float*    __restrict__ top_w,       /* [total] */
    const float*    __restrict__ sum_step,    /* [M] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ out_f32,     /* [M, D] pre-zeroed! */
    float act_s2)
{
    BE_PDL_ENTRY();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    static constexpr uint32_t kBM     = TWO_PASS ? 64u : 128u;
    static constexpr uint32_t kMSteps = TWO_PASS ? 2u : 4u;

    __shared__ union {
        struct {
            uint32_t s_W[2][128][16];  /* 16 KiB */
            uint32_t s_X[2][128][16];  /* 16 KiB */
        } k;
        float s_out[64][128];          /* 32 KiB epilogue (exact fit in 32 KiB union!) */
    } sm;
    __shared__ uint32_t s_Ws[2][128][2]; /* 2 KiB */
    __shared__ uint32_t s_Xs[2][128][2]; /* 2 KiB */
    __shared__ int32_t  s_tok[kBM];
    __shared__ float    s_scale[kBM];
    __shared__ float    s_step[kBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.x;
    const uint32_t n0    = blockIdx.y * 128u;
    const uint32_t D     = w2.N;

    if (t_idx < num_tiles[0] && n0 < D && (w2.K & 63u) == 0u) {
        const uint32_t eid    = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0     = tile_m0[t_idx];
        const uint32_t mc     = tile_mc[t_idx];
        const uint32_t K      = w2.K;
        const uint32_t k_b    = K >> 1u;
        const uint32_t k_sfs  = K >> 4u;
        const uint32_t n_k128 = (K + 127u) >> 7u;
        const float outer_sc  = ((w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f) * act_s2;

        if (tid < kBM) {
            if (tid < mc) {
                const int32_t tk = sorted_tok[m0 + tid];
                const int32_t sl = sorted_slot[m0 + tid];
                const float st   = __ldg(&sum_step[tk]);
                s_tok[tid]   = tk;
                s_step[tid]  = st;
                s_scale[tid] = (__ldg(&top_w[sl]) * outer_sc) / st;
            } else {
                s_tok[tid]   = -1;
                s_step[tid]  = 1.0f;
                s_scale[tid] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t wid    = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = wid >> 2u;
        const uint32_t warp_n = wid & 3u;
        const uint32_t wm0    = warp_m * (kMSteps * 16u);
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;

        const uint32_t lr     = tid >> 2u;
        const uint32_t lc4    = tid & 3u;
        const uint32_t swz_r0 = (lc4 ^ ((lr >> 1u) & 3u)) << 2u;
        const uint32_t swz_r1 = (lc4 ^ (((lr + 64u) >> 1u) & 3u)) << 2u;

        const size_t e_base = static_cast<size_t>(eid) * D;
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w2.d_w);
        const uint8_t* s_base = reinterpret_cast<const uint8_t*>(w2.d_s);

        const bool vw0 = (n0 + lr) < D;
        const bool vw1 = (n0 + lr + 64u) < D;
        const uint8_t* wp0 = vw0 ? (w_base + (e_base + n0 + lr)       * k_b)   : nullptr;
        const uint8_t* wp1 = vw1 ? (w_base + (e_base + n0 + lr + 64u) * k_b)   : nullptr;
        const uint8_t* sp0 = vw0 ? (s_base + (e_base + n0 + lr)       * k_sfs) : nullptr;
        const uint8_t* sp1 = vw1 ? (s_base + (e_base + n0 + lr + 64u) * k_sfs) : nullptr;

        const bool vx0 = (lr < mc);
        const bool vx1 = TWO_PASS ? vx0 : ((lr + 64u) < mc);
        const size_t sl0_s = static_cast<size_t>(m0 + lr);
        const size_t sl1_s = TWO_PASS ? sl0_s : static_cast<size_t>(m0 + lr + 64u);
        const uint8_t* xp0  = vx0 ? (act_fp4 + sl0_s * k_b)   : nullptr;
        const uint8_t* xsp0 = vx0 ? (act_sf  + sl0_s * k_sfs) : nullptr;
        const uint8_t* xp1  = vx1 ? ((TWO_PASS ? act_fp4_lo : act_fp4) + sl1_s * k_b)   : nullptr;
        const uint8_t* xsp1 = vx1 ? ((TWO_PASS ? act_sf_lo  : act_sf)  + sl1_s * k_sfs) : nullptr;

        auto load_stage_regs = [&](uint32_t ks,
                                   uint4& rw0, uint4& rw1, uint4& rx0, uint4& rx1,
                                   uint32_t& rws0, uint32_t& rws1, uint32_t& rxs0, uint32_t& rxs1) {
            const uint32_t bo = ks * 64u + lc4 * 16u;
            const uint32_t so = ks * 8u  + lc4 * 4u;
            const bool kb_ok  = (bo < k_b);
            const bool ks_ok  = (lc4 < 2u) && (so < k_sfs);
            rw0 = (vw0 && kb_ok) ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp0 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rw1 = (vw1 && kb_ok) ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp1 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rx0 = (vx0 && kb_ok) ? __ldg(reinterpret_cast<const uint4*>(xp0 + bo))                  : make_uint4(0u,0u,0u,0u);
            rx1 = (vx1 && kb_ok) ? __ldg(reinterpret_cast<const uint4*>(xp1 + bo))                  : make_uint4(0u,0u,0u,0u);
            rws0 = (vw0 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(sp0  + so)) : 0u;
            rws1 = (vw1 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(sp1  + so)) : 0u;
            rxs0 = (vx0 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsp0 + so)) : 0u;
            rxs1 = (vx1 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsp1 + so)) : 0u;
        };

        auto store_stage_smem = [&](uint32_t st,
                                    uint4 rw0, uint4 rw1, uint4 rx0, uint4 rx1,
                                    uint32_t rws0, uint32_t rws1, uint32_t rxs0, uint32_t rxs1) {
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr][swz_r0])       = rw0;
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr + 64u][swz_r1]) = rw1;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr][swz_r0])       = rx0;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr + 64u][swz_r1]) = rx1;
            if (lc4 < 2u) {
                s_Ws[st][lr][lc4]       = rws0;
                s_Ws[st][lr + 64u][lc4] = rws1;
                s_Xs[st][lr][lc4]       = rxs0;
                s_Xs[st][lr + 64u][lc4] = rxs1;
            }
        };

        float d0[kMSteps][4], d1[kMSteps][4], d2[kMSteps][4], d3[kMSteps][4];
        #pragma unroll
        for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                d0[ms][ns] = 0.0f; d1[ms][ns] = 0.0f; d2[ms][ns] = 0.0f; d3[ms][ns] = 0.0f;
            }
        }

        {
            uint4 rw0, rw1, rx0, rx1;
            uint32_t rws0, rws1, rxs0, rxs1;
            load_stage_regs(0u, rw0, rw1, rx0, rx1, rws0, rws1, rxs0, rxs1);
            store_stage_smem(0u, rw0, rw1, rx0, rx1, rws0, rws1, rxs0, rxs1);
            __syncthreads();
        }

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < n_k128; ++ks) {
            const uint32_t cur = ks & 1u;
            const bool has_nxt = (ks + 1u < n_k128);
            uint4 nw0, nw1, nx0, nx1;
            uint32_t nws0, nws1, nxs0, nxs1;
            if (has_nxt) {
                load_stage_regs(ks + 1u, nw0, nw1, nx0, nx1, nws0, nws1, nxs0, nxs1);
            }

            const uint32_t n_sk = ((ks * 128u + 64u) < K) ? 2u : 1u;
            #pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                if (sk < n_sk) {
                    const uint32_t c0_k = sk * 2u;
                    const uint32_t c1_k = sk * 2u + 1u;
                    const uint32_t sw_g0 = ((c0_k ^ ((g >> 1u) & 3u)) << 2u) + t;
                    const uint32_t sw_g1 = ((c1_k ^ ((g >> 1u) & 3u)) << 2u) + t;

                    uint32_t b0[4], b1[4], sfb[4];
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        const uint32_t bn = wn0 + ns * 8u + g;
                        b0[ns]  = sm.k.s_W[cur][bn][sw_g0];
                        b1[ns]  = sm.k.s_W[cur][bn][sw_g1];
                        sfb[ns] = (t == 0u) ? s_Ws[cur][bn][sk] : 0u;
                    }

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
                        const uint32_t ar0 = wm0 + ms * 16u + g;
                        const uint32_t ar8 = ar0 + 8u;
                        const uint32_t a0  = sm.k.s_X[cur][ar0][sw_g0];
                        const uint32_t a2  = sm.k.s_X[cur][ar0][sw_g1];
                        const uint32_t a1  = sm.k.s_X[cur][ar8][sw_g0];
                        const uint32_t a3  = sm.k.s_X[cur][ar8][sw_g1];
                        const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0][sk] : ((t == 1u) ? s_Xs[cur][ar8][sk] : 0u);
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            mma_nvfp4_m16n8k64_sf(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                  a0, a1, a2, a3, b0[ns], b1[ns], sfa, sfb[ns]);
                        }
                        if constexpr (TWO_PASS) {
                            const uint32_t lr0 = ar0 + 64u;
                            const uint32_t lr8 = ar8 + 64u;
                            const uint32_t la0 = sm.k.s_X[cur][lr0][sw_g0];
                            const uint32_t la2 = sm.k.s_X[cur][lr0][sw_g1];
                            const uint32_t la1 = sm.k.s_X[cur][lr8][sw_g0];
                            const uint32_t la3 = sm.k.s_X[cur][lr8][sw_g1];
                            const uint32_t lsfa = (t == 0u) ? s_Xs[cur][lr0][sk] : ((t == 1u) ? s_Xs[cur][lr8][sk] : 0u);
                            #pragma unroll
                            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                                mma_nvfp4_m16n8k64_sf(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                      la0, la1, la2, la3, b0[ns], b1[ns], lsfa, sfb[ns]);
                            }
                        }
                    }
                }
            }

            if (has_nxt) {
                store_stage_smem(cur ^ 1u, nw0, nw1, nx0, nx1, nws0, nws1, nxs0, nxs1);
                __syncthreads();
            }
        }
        __syncthreads(); /* Finish reading sm.k before epilogue writes sm.s_out! */

        const uint32_t n_halves = TWO_PASS ? 1u : 2u;
        const uint32_t t2 = t << 1u;
        for (uint32_t half = 0u; half < n_halves; ++half) {
            const uint32_t h_base = half * 64u;
            if (h_base < mc) {
                const uint32_t h_cnt = min(64u, mc - h_base);
                if (TWO_PASS || warp_m == half) {
                    const uint32_t local_m0 = TWO_PASS ? wm0 : 0u;
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
                        const uint32_t lc0 = local_m0 + ms * 16u + g;
                        const uint32_t lc1 = lc0 + 8u;
                        const float sc0 = (lc0 < h_cnt) ? s_scale[h_base + lc0] : 0.0f;
                        const float sc1 = (lc1 < h_cnt) ? s_scale[h_base + lc1] : 0.0f;
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            const uint32_t col = wn0 + ns * 8u + t2;
                            if (lc0 < h_cnt) {
                                sm.s_out[lc0][col + 0u] = d0[ms][ns] * sc0;
                                sm.s_out[lc0][col + 1u] = d1[ms][ns] * sc0;
                            }
                            if (lc1 < h_cnt) {
                                sm.s_out[lc1][col + 0u] = d2[ms][ns] * sc1;
                                sm.s_out[lc1][col + 1u] = d3[ms][ns] * sc1;
                            }
                        }
                    }
                }
                __syncthreads();

                const uint32_t r_grp = tid >> 5u; /* 0..7 */
                const uint32_t c4    = tid & 31u; /* 0..31 -> 32 float4s = 128 cols! */
                const uint32_t g_col = n0 + c4 * 4u;
                for (uint32_t ci = r_grp; ci < h_cnt; ci += 8u) {
                    const int32_t tk = s_tok[h_base + ci];
                    const float st   = s_step[h_base + ci];
                    const float4 v   = *reinterpret_cast<const float4*>(&sm.s_out[ci][c4 * 4u]);
                    if (g_col + 3u < D) {
                        ink2_red_add_f32x4(
                            out_f32 + static_cast<size_t>(tk) * D + g_col,
                            rintf(v.x) * st, rintf(v.y) * st, rintf(v.z) * st, rintf(v.w) * st);
                    } else {
                        float* dst_p = out_f32 + static_cast<size_t>(tk) * D + g_col;
                        if (g_col + 0u < D) atomicAdd(dst_p + 0u, rintf(v.x) * st);
                        if (g_col + 1u < D) atomicAdd(dst_p + 1u, rintf(v.y) * st);
                        if (g_col + 2u < D) atomicAdd(dst_p + 2u, rintf(v.z) * st);
                    }
                }
                __syncthreads();
            }
        }
    }
#else
    (void)w2; (void)act_fp4; (void)act_sf; (void)act_fp4_lo; (void)act_sf_lo;
    (void)sorted_tok; (void)sorted_slot; (void)top_w; (void)sum_step;
    (void)tile_exp; (void)tile_m0; (void)tile_mc; (void)num_tiles; (void)out_f32; (void)act_s2;
#endif
    BE_PDL_TAIL();
}

/* Per-token FP32 -> OCP MXFP8 (E4M3 + UE8M0 per 32 elems) for QMMA.SF layers.
 * Grid = ceil(rows / 8), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_quant_f32_to_mxfp8_pdl(
    const float* __restrict__ src,       /* [rows, K] */
    uint8_t*     __restrict__ dst_fp8,   /* [rows, K] */
    uint8_t*     __restrict__ dst_ue8m0, /* [rows, K/32] */
    uint32_t rows, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < rows && (K & 31u) == 0u) {
        const uint32_t n_blk = K >> 5u;
        const float4* x4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(row) * K);
        uint32_t* q4 = reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<size_t>(row) * K);
        uint8_t*  sr = dst_ue8m0 + static_cast<size_t>(row) * n_blk;

        for (uint32_t b = lane; b < n_blk; b += 32u) {
            float4 v[8];
            float gmax = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                v[j] = __ldg(x4 + b * 8u + j);
                gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
            }
            const uint8_t e8 = ceil_pow2_ue8m0(gmax * (1.0f / 448.0f));
            sr[b] = e8;
            const float inv = 1.0f / ink2_ue8m0_to_f32(e8);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                q4[b * 8u + j] = pack4_fp8_e4m3(v[j].x * inv, v[j].y * inv, v[j].z * inv, v[j].w * inv);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native Blackwell QMMA.SF (MXFP8, 246.8 TF) Lockstep-L2 Interleaved w13 + SiTU -> Sorted MXFP8!
 *   BM = 64, BN = 64 (32 intermediate channels = 1 MXFP8 scale-32 group!), BK = 64 (2x m16n8k32_sf).
 *   Grid = dim3(max_tiles, ceil(2*I / 64)): adjacent m-tiles of same (expert, n0) launch in lockstep -> L2 hit on W!
 *   17.5 KiB SMEM, 0-way bank conflict, 0 LDGSTS, 0 spills!
 * Grid = dim3(max_tiles, ceil(2*I / 64)), Block = 256. */
__global__ __launch_bounds__(256, 3)
void k_ink2_moe_qmma_w13_situ_pdl(
    Ink2MoeProj w13,
    const uint8_t*  __restrict__ x_fp8,       /* [M, K] */
    const uint8_t*  __restrict__ x_ue8m0,     /* [M, K/32] */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    uint8_t*        __restrict__ act_fp8,     /* [total, I] contiguous sorted */
    uint8_t*        __restrict__ act_ue8m0,   /* [total, I/32] contiguous sorted */
    float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ union {
        struct {
            uint32_t s_W[2][64][16]; /* 8 KiB (0-way XOR swizzled) */
            uint32_t s_X[2][64][16]; /* 8 KiB */
        } k;
        float s_act[64][32];         /* 8 KiB epilogue */
    } sm;
    __shared__ uint32_t s_Ws[2][64]; /* 512 B (2 UE8M0 bytes in low 16 bits) */
    __shared__ uint32_t s_Xs[2][64]; /* 512 B */
    __shared__ int32_t  s_tok[64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.x;
    const uint32_t n0    = blockIdx.y * 64u;
    const uint32_t I     = w13.N >> 1u;

    if (t_idx < num_tiles[0] && n0 < w13.N && (w13.K & 63u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = w13.K;
        const uint32_t k_sfs = K >> 5u;
        const uint32_t n_k64 = K >> 6u;

        if (tid < 64u) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t wid    = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = wid >> 1u; /* 0..3 -> 16 tokens */
        const uint32_t warp_n = wid & 1u;  /* 0..1 -> 32 interleaved rows */
        const uint32_t wm0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;

        const uint32_t lr     = tid >> 2u; /* 0..63 */
        const uint32_t lc4    = tid & 3u;  /* 0..3 */
        const uint32_t swz_r  = (lc4 ^ ((lr >> 1u) & 3u)) << 2u;

        const size_t e_base = static_cast<size_t>(eid) * w13.N;
        const bool vw = (n0 + lr) < w13.N;
        const uint8_t* wp  = vw ? (reinterpret_cast<const uint8_t*>(w13.d_w) + (e_base + n0 + lr) * K)     : nullptr;
        const uint8_t* wsp = vw ? (reinterpret_cast<const uint8_t*>(w13.d_s) + (e_base + n0 + lr) * k_sfs) : nullptr;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const uint32_t i_sfs = I >> 5u;
        const uint32_t j0    = n0 >> 1u;
        const uint32_t b_idx = j0 >> 5u;
        const uint32_t ar0   = wm0 + g;
        const uint32_t ar8   = ar0 + 8u;
        const int32_t tk   = s_tok[lr];
        const bool vx      = (tk >= 0);
        const uint8_t* xp  = vx ? (x_fp8   + static_cast<size_t>(tk) * K)     : nullptr;
        const uint8_t* xsp = vx ? (x_ue8m0 + static_cast<size_t>(tk) * k_sfs) : nullptr;

        auto load_regs = [&](uint32_t ks, uint4& rw, uint4& rx, uint32_t& rws, uint32_t& rxs) {
            const uint32_t bo = ks * 64u + lc4 * 16u;
            const uint32_t so = ks * 2u;
            rw = vw ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rx = vx ? __ldg(reinterpret_cast<const uint4*>(xp + bo))                      : make_uint4(0u,0u,0u,0u);
            rws = (vw && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(wsp + so))) : 0x7F7Fu;
            rxs = (vx && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(xsp + so))) : 0x7F7Fu;
        };
        auto store_smem = [&](uint32_t st, uint4 rw, uint4 rx, uint32_t rws, uint32_t rxs) {
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr][swz_r]) = rw;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr][swz_r]) = rx;
            if (lc4 == 0u) { s_Ws[st][lr] = rws; s_Xs[st][lr] = rxs; }
        };

        float d0[4] = {0,0,0,0}, d1[4] = {0,0,0,0}, d2[4] = {0,0,0,0}, d3[4] = {0,0,0,0};
        {
            uint4 rw, rx; uint32_t rws, rxs;
            load_regs(0u, rw, rx, rws, rxs);
            store_smem(0u, rw, rx, rws, rxs);
            __syncthreads();
        }

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < n_k64; ++ks) {
            const uint32_t cur = ks & 1u;
            const bool has_nxt = (ks + 1u < n_k64);
            uint4 nrw, nrx; uint32_t nrws, nrxs;
            if (has_nxt) load_regs(ks + 1u, nrw, nrx, nrws, nrxs);

            const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0] : ((t == 1u) ? s_Xs[cur][ar8] : 0x7F7F7F7Fu);

            /* sk = 0 (K = 0..31, byte 0 of sfa/sfb) */
            {
                const uint32_t sw0 = ((0u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t sw1 = ((1u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t a0 = sm.k.s_X[cur][ar0][sw0], a2 = sm.k.s_X[cur][ar0][sw1];
                const uint32_t a1 = sm.k.s_X[cur][ar8][sw0], a3 = sm.k.s_X[cur][ar8][sw1];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t bn = wn0 + ns * 8u + g;
                    const uint32_t b0 = sm.k.s_W[cur][bn][sw0], b1 = sm.k.s_W[cur][bn][sw1];
                    const uint32_t sfb = (t == 0u) ? s_Ws[cur][bn] : 0x7F7F7F7Fu;
                    mma_mxfp8_m16n8k32_sf<0, 0, 0, 0>(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
            /* sk = 1 (K = 32..63, byte 1 of sfa/sfb) */
            {
                const uint32_t sw0 = ((2u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t sw1 = ((3u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t a0 = sm.k.s_X[cur][ar0][sw0], a2 = sm.k.s_X[cur][ar0][sw1];
                const uint32_t a1 = sm.k.s_X[cur][ar8][sw0], a3 = sm.k.s_X[cur][ar8][sw1];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t bn = wn0 + ns * 8u + g;
                    const uint32_t b0 = sm.k.s_W[cur][bn][sw0], b1 = sm.k.s_W[cur][bn][sw1];
                    const uint32_t sfb = (t == 0u) ? s_Ws[cur][bn] : 0x7F7F7F7Fu;
                    mma_mxfp8_m16n8k32_sf<1, 0, 1, 0>(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }

            if (has_nxt) {
                store_smem(cur ^ 1u, nrw, nrx, nrws, nrxs);
                __syncthreads();
            }
        }
        __syncthreads();

        const uint32_t r0 = wm0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t j_loc = (wn0 >> 1u) + ns * 4u + t;
            if (r0 < mc) sm.s_act[r0][j_loc] = ink2_situ_f32(d0[ns], d1[ns], gate_cap, inv_gcap, up_cap, inv_ucap);
            if (r1 < mc) sm.s_act[r1][j_loc] = ink2_situ_f32(d2[ns], d3[ns], gate_cap, inv_gcap, up_cap, inv_ucap);
        }
        __syncthreads();

        /* Quantize each of mc <= 64 rows (32 channels = 1 MXFP8 block) -> coalesced sorted write! */
        if (tid < mc && b_idx < i_sfs) {
            float gmax = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) gmax = fmaxf(gmax, fabsf(sm.s_act[tid][c]));
            const uint8_t e8 = ceil_pow2_ue8m0(gmax * (1.0f / 448.0f));
            const float inv = 1.0f / ink2_ue8m0_to_f32(e8);
            const size_t slot = static_cast<size_t>(m0 + tid);
            uint32_t* q4 = reinterpret_cast<uint32_t*>(act_fp8 + slot * I + j0);
            #pragma unroll
            for (uint32_t c4 = 0u; c4 < 8u; ++c4) {
                q4[c4] = pack4_fp8_e4m3(sm.s_act[tid][c4*4u+0u]*inv, sm.s_act[tid][c4*4u+1u]*inv,
                                        sm.s_act[tid][c4*4u+2u]*inv, sm.s_act[tid][c4*4u+3u]*inv);
            }
            act_ue8m0[slot * i_sfs + b_idx] = e8;
        }
    }
#else
    (void)w13; (void)x_fp8; (void)x_ue8m0; (void)sorted_tok; (void)tile_exp; (void)tile_m0;
    (void)tile_mc; (void)num_tiles; (void)act_fp8; (void)act_ue8m0; (void)gate_cap; (void)up_cap;
#endif
    BE_PDL_TAIL();
}

/* Native Blackwell QMMA.SF (MXFP8, 246.8 TF) Lockstep-L2 w2 (Down) -> down_slots[sorted_slot, D].
 * BM = 64, BN = 64, BK = 64 (2x m16n8k32_sf), 17.5 KiB SMEM, 0-way BC, 0 LDGSTS, 0 spills!
 * Grid = dim3(max_tiles, ceil(D / 64)), Block = 256. */
__global__ __launch_bounds__(256, 3)
void k_ink2_moe_qmma_w2_pdl(
    Ink2MoeProj w2,
    const uint8_t*  __restrict__ act_fp8,     /* [total, I] contiguous sorted */
    const uint8_t*  __restrict__ act_ue8m0,   /* [total, I/32] contiguous sorted */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ down_out)    /* [total, D] indexed by sorted_slot */
{
    BE_PDL_ENTRY();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ union {
        struct {
            uint32_t s_W[2][64][16]; /* 8 KiB */
            uint32_t s_X[2][64][16]; /* 8 KiB */
        } k;
        float s_out[64][64];         /* 16 KiB coalesced float4 epilogue (0 extra SMEM!) */
    } sm;
    __shared__ uint32_t s_Ws[2][64];    /* 512 B */
    __shared__ uint32_t s_Xs[2][64];    /* 512 B */
    __shared__ int32_t  s_sl[64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.x;
    const uint32_t n0    = blockIdx.y * 64u;
    const uint32_t D     = w2.N;

    if (t_idx < num_tiles[0] && n0 < D && (w2.K & 63u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = w2.K;
        const uint32_t k_sfs = K >> 5u;
        const uint32_t n_k64 = K >> 6u;

        if (tid < 64u) s_sl[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
        __syncthreads();

        const uint32_t wid    = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = wid >> 1u;
        const uint32_t warp_n = wid & 1u;
        const uint32_t wm0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;

        const uint32_t lr    = tid >> 2u;
        const uint32_t lc4   = tid & 3u;
        const uint32_t swz_r = (lc4 ^ ((lr >> 1u) & 3u)) << 2u;

        const size_t e_base = static_cast<size_t>(eid) * D;
        const bool vw = (n0 + lr) < D;
        const uint8_t* wp  = vw ? (reinterpret_cast<const uint8_t*>(w2.d_w) + (e_base + n0 + lr) * K)     : nullptr;
        const uint8_t* wsp = vw ? (reinterpret_cast<const uint8_t*>(w2.d_s) + (e_base + n0 + lr) * k_sfs) : nullptr;
        const uint32_t ar0 = wm0 + g;
        const uint32_t ar8 = ar0 + 8u;
        const uint32_t t2  = t << 1u;
        const bool vx = (lr < mc);
        const size_t sl_s  = static_cast<size_t>(m0 + lr);
        const uint8_t* xp  = vx ? (act_fp8   + sl_s * K)     : nullptr;
        const uint8_t* xsp = vx ? (act_ue8m0 + sl_s * k_sfs) : nullptr;

        auto load_regs = [&](uint32_t ks, uint4& rw, uint4& rx, uint32_t& rws, uint32_t& rxs) {
            const uint32_t bo = ks * 64u + lc4 * 16u;
            const uint32_t so = ks * 2u;
            rw = vw ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rx = vx ? __ldg(reinterpret_cast<const uint4*>(xp + bo))                      : make_uint4(0u,0u,0u,0u);
            rws = (vw && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(wsp + so))) : 0x7F7Fu;
            rxs = (vx && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(xsp + so))) : 0x7F7Fu;
        };
        auto store_smem = [&](uint32_t st, uint4 rw, uint4 rx, uint32_t rws, uint32_t rxs) {
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr][swz_r]) = rw;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr][swz_r]) = rx;
            if (lc4 == 0u) { s_Ws[st][lr] = rws; s_Xs[st][lr] = rxs; }
        };

        float d0[4] = {0,0,0,0}, d1[4] = {0,0,0,0}, d2[4] = {0,0,0,0}, d3[4] = {0,0,0,0};
        {
            uint4 rw, rx; uint32_t rws, rxs;
            load_regs(0u, rw, rx, rws, rxs);
            store_smem(0u, rw, rx, rws, rxs);
            __syncthreads();
        }

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < n_k64; ++ks) {
            const uint32_t cur = ks & 1u;
            const bool has_nxt = (ks + 1u < n_k64);
            uint4 nrw, nrx; uint32_t nrws, nrxs;
            if (has_nxt) load_regs(ks + 1u, nrw, nrx, nrws, nrxs);

            const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0] : ((t == 1u) ? s_Xs[cur][ar8] : 0x7F7F7F7Fu);

            {
                const uint32_t sw0 = ((0u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t sw1 = ((1u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t a0 = sm.k.s_X[cur][ar0][sw0], a2 = sm.k.s_X[cur][ar0][sw1];
                const uint32_t a1 = sm.k.s_X[cur][ar8][sw0], a3 = sm.k.s_X[cur][ar8][sw1];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t bn = wn0 + ns * 8u + g;
                    const uint32_t b0 = sm.k.s_W[cur][bn][sw0], b1 = sm.k.s_W[cur][bn][sw1];
                    const uint32_t sfb = (t == 0u) ? s_Ws[cur][bn] : 0x7F7F7F7Fu;
                    mma_mxfp8_m16n8k32_sf<0, 0, 0, 0>(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
            {
                const uint32_t sw0 = ((2u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t sw1 = ((3u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t a0 = sm.k.s_X[cur][ar0][sw0], a2 = sm.k.s_X[cur][ar0][sw1];
                const uint32_t a1 = sm.k.s_X[cur][ar8][sw0], a3 = sm.k.s_X[cur][ar8][sw1];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t bn = wn0 + ns * 8u + g;
                    const uint32_t b0 = sm.k.s_W[cur][bn][sw0], b1 = sm.k.s_W[cur][bn][sw1];
                    const uint32_t sfb = (t == 0u) ? s_Ws[cur][bn] : 0x7F7F7F7Fu;
                    mma_mxfp8_m16n8k32_sf<1, 0, 1, 0>(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }

            if (has_nxt) {
                store_smem(cur ^ 1u, nrw, nrx, nrws, nrxs);
                __syncthreads();
            }
        }
        __syncthreads();

        const uint32_t r0 = wm0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col_l = wn0 + (ns << 3u) + t2;
            if (r0 < mc) { sm.s_out[r0][col_l + 0u] = d0[ns]; sm.s_out[r0][col_l + 1u] = d1[ns]; }
            if (r1 < mc) { sm.s_out[r1][col_l + 0u] = d2[ns]; sm.s_out[r1][col_l + 1u] = d3[ns]; }
        }
        __syncthreads();

        /* Coalesced float4 STG.128 to down_out[sl, n0..n0+63] (16 float4s/row x 16 rows/pass = 256 threads!) */
        const uint32_t r_grp = tid >> 4u; /* 0..15 */
        const uint32_t c4    = tid & 15u; /* 0..15 -> 64 floats */
        const uint32_t g_col = n0 + c4 * 4u;
        for (uint32_t rr = r_grp; rr < mc; rr += 16u) {
            const int32_t sl = s_sl[rr];
            if (sl >= 0) {
                const float4 v = *reinterpret_cast<const float4*>(&sm.s_out[rr][c4 * 4u]);
                if (g_col + 3u < D) {
                    *reinterpret_cast<float4*>(down_out + static_cast<size_t>(sl) * D + g_col) = v;
                } else {
                    float* dst_p = down_out + static_cast<size_t>(sl) * D + g_col;
                    if (g_col + 0u < D) dst_p[0] = v.x;
                    if (g_col + 1u < D) dst_p[1] = v.y;
                    if (g_col + 2u < D) dst_p[2] = v.z;
                }
            }
        }
    }
#else
    (void)w2; (void)act_fp8; (void)act_ue8m0; (void)sorted_slot; (void)tile_exp;
    (void)tile_m0; (void)tile_mc; (void)num_tiles; (void)down_out;
#endif
    BE_PDL_TAIL();
}

/* Expert-Grouped Blackwell Double-Buffered BF16 TC Interleaved w13 + Register-Fused SiTU
 * (Hardware cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 -> ZERO I2F, ZERO s_e4m3 LUT!
 *  Serves sm_100a/sm_103a fallback, BF16 experts, and non-64-aligned K!).
 * 36.25 KiB SMEM (<= 48 KiB default carveout -> 2 CTAs/SM), 0 LDGSTS, 0 spills!
 * Grid = dim3(ceil(2*I / 64), max_tiles), Block = 256. */
template <Ink2MoeCodec Codec>
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_tc_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*    __restrict__ x_in,        /* [M, K] */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ act_out,     /* [total, I] indexed by sorted_slot! */
    float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[2][kInk2TcBM][kInk2TcLd]; /* 18 KiB */
    __shared__ __align__(16) uint16_t s_B[2][kInk2TcBN][kInk2TcLd]; /* 18 KiB */
    __shared__ int32_t s_tok[kInk2TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kInk2TcBN;
    const uint32_t I     = w13.N >> 1u;

    if (t_idx < num_tiles[0] && n0 < w13.N && (w13.K & 31u) == 0u) {
        const uint32_t eid = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0  = tile_m0[t_idx];
        const uint32_t mc  = tile_mc[t_idx];
        const uint32_t K   = w13.K;

        if (tid < kInk2TcBM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const size_t e_base = static_cast<size_t>(eid) * w13.N;
        const float outer = (Codec == INK2_MOE_NVFP4 && w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;
        const uint32_t n_ksteps = (K + kInk2TcBK - 1u) / kInk2TcBK;

        auto load_tile = [&](uint32_t k0, uint32_t st) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r    = idx >> 5u;
                const uint32_t c2_i = (idx & 31u) << 1u;
                const int32_t tok   = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0 && (k0 + c2_i + 1u) < K) {
                    const float2 f2 = __ldg(reinterpret_cast<const float2*>(
                        x_in + static_cast<size_t>(tok) * K + k0 + c2_i));
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[st][r][c2_i]) = ink2_pack_bf16x2(v0, v1);
            }

            const uint32_t r  = tid >> 2u;
            const uint32_t g4 = tid & 3u;
            const uint32_t gn = n0 + r;
            const uint32_t gk = k0 + (g4 << 4u);
            uint16_t* dst = &s_B[st][r][g4 << 4u];
            if constexpr (Codec == INK2_MOE_NVFP4) {
                if (gn < w13.N && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint2* w2p = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(w13.d_w) + r_abs * (K >> 1u));
                    const uint2 v = load_u2_l1_noalloc(w2p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w13.d_s) + r_abs * (K >> 4u) + (gk >> 4u));
                    const float sc = ink2_e4m3_to_f32(sb);
                    float wf0[8], wf1[8];
                    ink2_e2m1x8_to_f32x8(v.x, wf0);
                    ink2_e2m1x8_to_f32x8(v.y, wf1);
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(
                        ink2_pack_bf16x2(wf0[0]*sc, wf0[1]*sc), ink2_pack_bf16x2(wf0[2]*sc, wf0[3]*sc),
                        ink2_pack_bf16x2(wf0[4]*sc, wf0[5]*sc), ink2_pack_bf16x2(wf0[6]*sc, wf0[7]*sc));
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(
                        ink2_pack_bf16x2(wf1[0]*sc, wf1[1]*sc), ink2_pack_bf16x2(wf1[2]*sc, wf1[3]*sc),
                        ink2_pack_bf16x2(wf1[4]*sc, wf1[5]*sc), ink2_pack_bf16x2(wf1[6]*sc, wf1[7]*sc));
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            } else if constexpr (Codec == INK2_MOE_MXFP8) {
                if (gn < w13.N && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(w13.d_w) + r_abs * K);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w13.d_s) + r_abs * (K >> 5u) + (gk >> 5u));
                    const float sc = ink2_ue8m0_to_f32(sb);
                    auto dec4 = [&](uint32_t wd, uint32_t d_off) {
                        const float2 f01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd & 0xFFFFu));
                        const float2 f23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd >> 16u));
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 0u]) = ink2_pack_bf16x2(f01.x * sc, f01.y * sc);
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 2u]) = ink2_pack_bf16x2(f23.x * sc, f23.y * sc);
                    };
                    dec4(v.x, 0u); dec4(v.y, 4u); dec4(v.z, 8u); dec4(v.w, 12u);
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            } else {
                if (gn < w13.N && gk < K) {
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(w13.d_w) + (e_base + gn) * K);
                    *reinterpret_cast<uint4*>(&dst[0]) = load_u4_l1_noalloc(w4p, (gk >> 3u) + 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = load_u4_l1_noalloc(w4p, (gk >> 3u) + 1u);
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            }
        };

        load_tile(0u, 0u);
        __syncthreads();

        for (uint32_t ks = 0u; ks < n_ksteps; ++ks) {
            const uint32_t cur = ks & 1u;
            #pragma unroll
            for (uint32_t kk = 0u; kk < kInk2TcBK; kk += 16u) {
                uint32_t ra[4];
                ink2_ldmatrix_x4(ra, &s_A[cur][a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    ink2_ldmatrix_x2(rb, &s_B[cur][br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            if (ks + 1u < n_ksteps) {
                load_tile((ks + 1u) * kInk2TcBK, cur ^ 1u);
                __syncthreads();
            }
        }

        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? sorted_slot[m0 + r0] : -1;
        const int32_t sl1 = (r1 < mc) ? sorted_slot[m0 + r1] : -1;

        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col_even = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t j = col_even >> 1u;
            if (j < I) {
                if (sl0 >= 0) {
                    act_out[static_cast<size_t>(sl0) * I + j] =
                        ink2_situ_f32(c0[ns] * outer, c1[ns] * outer, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
                if (sl1 >= 0) {
                    act_out[static_cast<size_t>(sl1) * I + j] =
                        ink2_situ_f32(c2[ns] * outer, c3[ns] * outer, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Expert-Grouped Blackwell Double-Buffered BF16 TC w2 (Down) Prefill (sm_100a/sm_103a & BF16 fallback).
 * Hardware cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2, 36.25 KiB SMEM, 0 LDGSTS, 0 spills!
 * Grid = dim3(ceil(D / 64), max_tiles), Block = 256. */
template <Ink2MoeCodec Codec>
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_tc_w2_pdl(
    Ink2MoeProj w2,
    const float*    __restrict__ act_in,      /* [total, I] indexed by sorted_slot */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ down_out)    /* [total, D] indexed by sorted_slot */
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[2][kInk2TcBM][kInk2TcLd]; /* 18 KiB */
    __shared__ __align__(16) uint16_t s_B[2][kInk2TcBN][kInk2TcLd]; /* 18 KiB */
    __shared__ int32_t s_sl[kInk2TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kInk2TcBN;
    const uint32_t D     = w2.N;

    if (t_idx < num_tiles[0] && n0 < D && (w2.K & 31u) == 0u) {
        const uint32_t eid = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0  = tile_m0[t_idx];
        const uint32_t mc  = tile_mc[t_idx];
        const uint32_t K   = w2.K;

        if (tid < kInk2TcBM) s_sl[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const size_t e_base = static_cast<size_t>(eid) * D;
        const float outer = (Codec == INK2_MOE_NVFP4 && w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f;
        const uint32_t n_ksteps = (K + kInk2TcBK - 1u) / kInk2TcBK;

        auto load_tile = [&](uint32_t k0, uint32_t st) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r    = idx >> 5u;
                const uint32_t c2_i = (idx & 31u) << 1u;
                const int32_t sl    = s_sl[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (sl >= 0 && (k0 + c2_i + 1u) < K) {
                    const float2 f2 = __ldg(reinterpret_cast<const float2*>(
                        act_in + static_cast<size_t>(sl) * K + k0 + c2_i));
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[st][r][c2_i]) = ink2_pack_bf16x2(v0, v1);
            }

            const uint32_t r  = tid >> 2u;
            const uint32_t g4 = tid & 3u;
            const uint32_t gn = n0 + r;
            const uint32_t gk = k0 + (g4 << 4u);
            uint16_t* dst = &s_B[st][r][g4 << 4u];
            if constexpr (Codec == INK2_MOE_NVFP4) {
                if (gn < D && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint2* w2p = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * (K >> 1u));
                    const uint2 v = load_u2_l1_noalloc(w2p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * (K >> 4u) + (gk >> 4u));
                    const float sc = ink2_e4m3_to_f32(sb);
                    float wf0[8], wf1[8];
                    ink2_e2m1x8_to_f32x8(v.x, wf0);
                    ink2_e2m1x8_to_f32x8(v.y, wf1);
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(
                        ink2_pack_bf16x2(wf0[0]*sc, wf0[1]*sc), ink2_pack_bf16x2(wf0[2]*sc, wf0[3]*sc),
                        ink2_pack_bf16x2(wf0[4]*sc, wf0[5]*sc), ink2_pack_bf16x2(wf0[6]*sc, wf0[7]*sc));
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(
                        ink2_pack_bf16x2(wf1[0]*sc, wf1[1]*sc), ink2_pack_bf16x2(wf1[2]*sc, wf1[3]*sc),
                        ink2_pack_bf16x2(wf1[4]*sc, wf1[5]*sc), ink2_pack_bf16x2(wf1[6]*sc, wf1[7]*sc));
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            } else if constexpr (Codec == INK2_MOE_MXFP8) {
                if (gn < D && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * K);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * (K >> 5u) + (gk >> 5u));
                    const float sc = ink2_ue8m0_to_f32(sb);
                    auto dec4 = [&](uint32_t wd, uint32_t d_off) {
                        const float2 f01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd & 0xFFFFu));
                        const float2 f23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd >> 16u));
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 0u]) = ink2_pack_bf16x2(f01.x * sc, f01.y * sc);
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 2u]) = ink2_pack_bf16x2(f23.x * sc, f23.y * sc);
                    };
                    dec4(v.x, 0u); dec4(v.y, 4u); dec4(v.z, 8u); dec4(v.w, 12u);
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            } else {
                if (gn < D && gk < K) {
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(w2.d_w) + (e_base + gn) * K);
                    *reinterpret_cast<uint4*>(&dst[0]) = load_u4_l1_noalloc(w4p, (gk >> 3u) + 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = load_u4_l1_noalloc(w4p, (gk >> 3u) + 1u);
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            }
        };

        load_tile(0u, 0u);
        __syncthreads();

        for (uint32_t ks = 0u; ks < n_ksteps; ++ks) {
            const uint32_t cur = ks & 1u;
            #pragma unroll
            for (uint32_t kk = 0u; kk < kInk2TcBK; kk += 16u) {
                uint32_t ra[4];
                ink2_ldmatrix_x4(ra, &s_A[cur][a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    ink2_ldmatrix_x2(rb, &s_B[cur][br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            if (ks + 1u < n_ksteps) {
                load_tile((ks + 1u) * kInk2TcBK, cur ^ 1u);
                __syncthreads();
            }
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? s_sl[r0] : -1;
        const int32_t sl1 = (r1 < mc) ? s_sl[r1] : -1;

        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col = n0 + wn0 + (ns << 3u) + t2;
            if (sl0 >= 0) {
                if (col + 0u < D) down_out[static_cast<size_t>(sl0) * D + col + 0u] = c0[ns] * outer;
                if (col + 1u < D) down_out[static_cast<size_t>(sl0) * D + col + 1u] = c1[ns] * outer;
            }
            if (sl1 >= 0) {
                if (col + 0u < D) down_out[static_cast<size_t>(sl1) * D + col + 0u] = c2[ns] * outer;
                if (col + 1u < D) down_out[static_cast<size_t>(sl1) * D + col + 1u] = c3[ns] * outer;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Host launcher for Inkling-2 MoE (NVFP4 / MXFP8 / BF16, Law-7 0-ULP M<=16 & Native OMMA.SF/QMMA.SF M>=17). */
static inline cudaError_t launch_ink2_moe_forward(
    const Ink2MoeProj& w13,
    const Ink2MoeProj& w2,
    const float* d_x,
    const float* d_router_logits,
    const float* d_router_bias,
    float*       d_out,
    Ink2MoeScratch& sc,
    uint32_t M, uint32_t E, uint32_t top_k,
    float route_scale, float gate_cap, float up_cap,
    bool force_exact_decode, bool enable_pdl, cudaStream_t stream,
    uint32_t* out_launches = nullptr)
{
    const uint32_t I = w13.N >> 1u;
    const uint32_t D = w2.N;
    if (!sc.ensure(M, top_k, I, D, E)) return cudaErrorMemoryAllocation;

    uint32_t nl = 0u;
    cudaError_t err = ink2_pdl_launch(
        stream, dim3(M), dim3(256u), 0u, enable_pdl,
        k_ink2_moe_router_pdl,
        d_router_logits, d_router_bias, sc.d_top_ids, sc.d_top_w,
        M, E, top_k, route_scale);
    if (err != cudaSuccess) return err;
    ++nl;

    bool did_fused_reduce = false;
    const bool use_tc = (!force_exact_decode) && (M >= 17u) &&
                        ((w13.K & 31u) == 0u) && ((w2.K & 31u) == 0u);
    if (!use_tc) {
        if (M == 1u && top_k <= 8u && ((w13.K & 31u) == 0u) && ((w2.K & 31u) == 0u) &&
            (w13.codec == INK2_MOE_NVFP4 || w13.codec == INK2_MOE_MXFP8) &&
            (w2.codec  == INK2_MOE_NVFP4 || w2.codec  == INK2_MOE_MXFP8))
        {
            /* M == 1 Zero-Dedup + Fused 1-Warp w2+Reduce fast path (0-ULP BIT-IDENTICAL to M = 2..16!) */
            if (w13.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, dim3((I + 15u) >> 4u, top_k), dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_m1_w13_situ_pdl, w13, d_x, sc.d_top_ids, sc.d_act, top_k, gate_cap, up_cap);
            } else {
                err = ink2_pdl_launch(stream, dim3((I + 7u) >> 3u, top_k), dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_m1_w13_situ_pdl, w13, d_x, sc.d_top_ids, sc.d_act, top_k, gate_cap, up_cap);
            }
            if (err != cudaSuccess) return err;
            ++nl;

            if (w2.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, dim3((D + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_m1_w2_reduce_pdl, w2, sc.d_act, sc.d_top_ids, sc.d_top_w, d_out, top_k);
            } else {
                err = ink2_pdl_launch(stream, dim3((D + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_m1_w2_reduce_pdl, w2, sc.d_act, sc.d_top_ids, sc.d_top_w, d_out, top_k);
            }
            if (err != cudaSuccess) return err;
            ++nl;
            did_fused_reduce = true;
        } else if (M <= 16u) {
            err = ink2_pdl_launch(
                stream, dim3(1u), dim3(32u), 0u, enable_pdl,
                k_ink2_moe_dedup_m16_pdl,
                sc.d_top_ids, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, M, top_k);
            if (err != cudaSuccess) return err;
            ++nl;

            const uint32_t max_u = M * top_k;
            const dim3 g13_nv((I + 15u) >> 4u, max_u);
            const dim3 g13_mx((I +  7u) >> 3u, max_u);
            const dim3 g2_q  ((D + 31u) >> 5u, max_u);
            const dim3 g13_b ((I +  7u) >> 3u, max_u);
            const dim3 g2_b  ((D +  7u) >> 3u, max_u);
            if (w13.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, g13_nv, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_w13_situ_pdl, w13, d_x, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gate_cap, up_cap);
            } else if (w13.codec == INK2_MOE_MXFP8) {
                err = ink2_pdl_launch(stream, g13_mx, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_w13_situ_pdl, w13, d_x, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gate_cap, up_cap);
            } else {
                err = ink2_pdl_launch(stream, g13_b, dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_bf16_w13_situ_pdl, w13, d_x, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gate_cap, up_cap);
            }
            if (err != cudaSuccess) return err;
            ++nl;

            if (w2.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_w2_pdl, w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
            } else if (w2.codec == INK2_MOE_MXFP8) {
                err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_w2_pdl, w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
            } else {
                err = ink2_pdl_launch(stream, g2_b, dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_bf16_w2_pdl, w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
            }
            if (err != cudaSuccess) return err;
            ++nl;
        } else {
            /* Exact decode fallback for M > 16 when force_exact_decode or odd K: chunk in slices of 16 */
            for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
                const uint32_t mc = (M - m0 < 16u) ? (M - m0) : 16u;
                err = ink2_pdl_launch(
                    stream, dim3(1u), dim3(32u), 0u, enable_pdl,
                    k_ink2_moe_dedup_m16_pdl,
                    sc.d_top_ids + static_cast<size_t>(m0) * top_k,
                    sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, mc, top_k);
                if (err != cudaSuccess) return err;
                const uint32_t max_u = mc * top_k;
                const dim3 g13_nv((I + 15u) >> 4u, max_u);
                const dim3 g13_mx((I +  7u) >> 3u, max_u);
                const dim3 g2_q  ((D + 31u) >> 5u, max_u);
                const dim3 g13_b ((I +  7u) >> 3u, max_u);
                const dim3 g2_b  ((D +  7u) >> 3u, max_u);
                float* act_p  = sc.d_act        + static_cast<size_t>(m0) * top_k * I;
                float* down_p = sc.d_down_slots + static_cast<size_t>(m0) * top_k * D;
                const float* xp = d_x + static_cast<size_t>(m0) * w13.K;
                if (w13.codec == INK2_MOE_NVFP4)
                    err = ink2_pdl_launch(stream, g13_nv, dim3(128u), 0u, enable_pdl, k_ink2_moe_nvfp4_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
                else if (w13.codec == INK2_MOE_MXFP8)
                    err = ink2_pdl_launch(stream, g13_mx, dim3(128u), 0u, enable_pdl, k_ink2_moe_mxfp8_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
                else
                    err = ink2_pdl_launch(stream, g13_b, dim3(256u), 0u, enable_pdl, k_ink2_moe_bf16_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
                if (err != cudaSuccess) return err;
                if (w2.codec == INK2_MOE_NVFP4)
                    err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_nvfp4_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
                else if (w2.codec == INK2_MOE_MXFP8)
                    err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_mxfp8_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
                else
                    err = ink2_pdl_launch(stream, g2_b, dim3(256u), 0u, enable_pdl, k_ink2_moe_bf16_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
                if (err != cudaSuccess) return err;
                nl += 3u;
            }
        }
    } else if (ink2_is_sm12x() && M >= 64u && w13.codec == INK2_MOE_NVFP4 && w2.codec == INK2_MOE_NVFP4 &&
               (w13.K & 63u) == 0u && (w2.K & 63u) == 0u && (I & 15u) == 0u)
    {
        /* Native Blackwell sm_12x OMMA.SF NVFP4 Prefill (default 2-pass residual hi+lo for BF16-class accuracy!) */
        static const bool two_pass = []() {
            const char* env_2p = getenv("BE_INK2_OMMA_2PASS");
            return (env_2p && env_2p[0]) ? (env_2p[0] != '0') : true;
        }();
        const uint32_t bm   = two_pass ? 64u : 128u;
        const uint32_t total = M * top_k;
        const float act_s2  = (gate_cap > 0.0f && up_cap > 0.0f) ? ((gate_cap * up_cap) / (6.0f * 448.0f)) : (100.0f / (6.0f * 448.0f));

        uint8_t* x_fp4    = sc.d_x_q;
        uint8_t* x_fp4_lo = sc.d_x_q  + static_cast<size_t>(M) * (w13.K >> 1u);
        uint8_t* x_sf     = sc.d_x_sf;
        uint8_t* x_sf_lo  = sc.d_x_sf + static_cast<size_t>(M) * (w13.K >> 4u);
        uint8_t* a_fp4    = sc.d_act_q;
        uint8_t* a_fp4_lo = sc.d_act_q  + static_cast<size_t>(total) * (I >> 1u);
        uint8_t* a_sf     = sc.d_act_sf;
        uint8_t* a_sf_lo  = sc.d_act_sf + static_cast<size_t>(total) * (I >> 4u);

        err = ink2_pdl_launch(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_exp_counts, sc.d_exp_offs,
            sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, E, bm);
        if (err != cudaSuccess) return err;
        ++nl;

        const uint32_t max_tiles = total / bm + E;
        const dim3 g13(max_tiles, (w13.N + 127u) >> 7u);
        const dim3 g2 (max_tiles, (D     + 127u) >> 7u);

        if (two_pass) {
            err = ink2_pdl_launch(stream, dim3((M + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                k_ink2_quant_f32_to_nvfp4_pdl<true>,
                d_x, x_fp4, x_sf, x_fp4_lo, x_sf_lo, sc.d_x_s2, M, w13.K);
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_omma_w13_situ_pdl<true>,
                w13, x_fp4, x_sf, x_fp4_lo, x_sf_lo, sc.d_x_s2, sc.d_sorted_tok,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                a_fp4, a_sf, a_fp4_lo, a_sf_lo, gate_cap, up_cap, act_s2);
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, dim3((total + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                k_ink2_moe_nvfp4_pair_bound_pdl<true>,
                a_sf, a_sf_lo, sc.d_sorted_slot, sc.d_top_ids, sc.d_top_w, w2.d_outer,
                sc.d_pair_bound, total, I >> 4u, act_s2);
            if (err != cudaSuccess) return err;
        } else {
            err = ink2_pdl_launch(stream, dim3((M + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                k_ink2_quant_f32_to_nvfp4_pdl<false>,
                d_x, x_fp4, x_sf, static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), sc.d_x_s2, M, w13.K);
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_omma_w13_situ_pdl<false>,
                w13, x_fp4, x_sf, static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                sc.d_x_s2, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                a_fp4, a_sf, static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), gate_cap, up_cap, act_s2);
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, dim3((total + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                k_ink2_moe_nvfp4_pair_bound_pdl<false>,
                a_sf, static_cast<const uint8_t*>(nullptr), sc.d_sorted_slot, sc.d_top_ids, sc.d_top_w, w2.d_outer,
                sc.d_pair_bound, total, I >> 4u, act_s2);
            if (err != cudaSuccess) return err;
        }
        err = ink2_pdl_launch(stream, dim3((M + 255u) >> 8u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_sum_step_pdl, sc.d_pair_bound, sc.d_sum_step, M, top_k);
        if (err != cudaSuccess) return err;
        err = cudaMemsetAsync(d_out, 0, static_cast<size_t>(M) * D * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        if (two_pass) {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_omma_w2_pdl<true>,
                w2, a_fp4, a_sf, a_fp4_lo, a_sf_lo, sc.d_sorted_tok, sc.d_sorted_slot, sc.d_top_w, sc.d_sum_step,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, d_out, act_s2);
        } else {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_omma_w2_pdl<false>,
                w2, a_fp4, a_sf, static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                sc.d_sorted_tok, sc.d_sorted_slot, sc.d_top_w, sc.d_sum_step,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, d_out, act_s2);
        }
        if (err != cudaSuccess) return err;
        nl += 5u;
        did_fused_reduce = true;
    } else if (ink2_is_sm12x() && M >= 64u && w13.codec == INK2_MOE_MXFP8 && w2.codec == INK2_MOE_MXFP8 &&
               (w13.K & 63u) == 0u && (w2.K & 63u) == 0u && (I & 31u) == 0u)
    {
        /* Native Blackwell sm_12x QMMA.SF MXFP8 Prefill (246.8 TF) */
        err = ink2_pdl_launch(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_exp_counts, sc.d_exp_offs,
            sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, E, 64u);
        if (err != cudaSuccess) return err;
        err = ink2_pdl_launch(stream, dim3((M + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
            k_ink2_quant_f32_to_mxfp8_pdl, d_x, sc.d_x_q, sc.d_x_sf, M, w13.K);
        if (err != cudaSuccess) return err;

        const uint32_t max_tiles = (M * top_k) / 64u + E;
        const dim3 g13(max_tiles, (w13.N + 63u) >> 6u);
        const dim3 g2 (max_tiles, (D     + 63u) >> 6u);
        err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
            k_ink2_moe_qmma_w13_situ_pdl,
            w13, sc.d_x_q, sc.d_x_sf, sc.d_sorted_tok,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            sc.d_act_q, sc.d_act_sf, gate_cap, up_cap);
        if (err != cudaSuccess) return err;
        err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
            k_ink2_moe_qmma_w2_pdl,
            w2, sc.d_act_q, sc.d_act_sf, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;
        nl += 4u;
    } else {
        /* Expert-Grouped Double-Buffered Blackwell BF16 TC Prefill (sm_100a/sm_103a & BF16 fallback) */
        err = ink2_pdl_launch(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_exp_counts, sc.d_exp_offs,
            sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, E, kInk2TcBM);
        if (err != cudaSuccess) return err;
        ++nl;

        const uint32_t max_tiles = (M * top_k) / kInk2TcBM + E;
        const dim3 g13((w13.N + kInk2TcBN - 1u) / kInk2TcBN, max_tiles);
        const dim3 g2 ((D     + kInk2TcBN - 1u) / kInk2TcBN, max_tiles);

        if (w13.codec == INK2_MOE_NVFP4) {
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_NVFP4>,
                w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                sc.d_act, gate_cap, up_cap);
        } else if (w13.codec == INK2_MOE_MXFP8) {
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_MXFP8>,
                w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                sc.d_act, gate_cap, up_cap);
        } else {
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_BF16>,
                w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                sc.d_act, gate_cap, up_cap);
        }
        if (err != cudaSuccess) return err;
        ++nl;

        if (w2.codec == INK2_MOE_NVFP4) {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w2_pdl<INK2_MOE_NVFP4>,
                w2, sc.d_act, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        } else if (w2.codec == INK2_MOE_MXFP8) {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w2_pdl<INK2_MOE_MXFP8>,
                w2, sc.d_act, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        } else {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w2_pdl<INK2_MOE_BF16>,
                w2, sc.d_act, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        }
        if (err != cudaSuccess) return err;
        ++nl;
    }

    if (!did_fused_reduce) {
        err = ink2_pdl_launch(
            stream, dim3((D + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_weighted_reduce_pdl, sc.d_down_slots, sc.d_top_w, d_out, M, top_k, D);
        if (err != cudaSuccess) return err;
        ++nl;
    }
    if (out_launches) *out_launches += nl;
    return cudaSuccess;
}

/* ============================================================================
 * SUITE 5: Native MTP / DSpark Drafter Kernels (`mtp.safetensors`:
 *          3-layer dense RoPE-1e6 transformer + RNN-Hidden Markov Head)
 * ============================================================================ */

/* Fuse 4 target taps [M, 4, D] with softmax weights alpha[0..3] + RMSNorm(dflare_norm).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_fuse_norm_pdl(
    const float* __restrict__ taps,   /* [M, 4, D] */
    const float* __restrict__ gamma,  /* [D] */
    float*       __restrict__ out,    /* [M, D] */
    float a0, float a1, float a2, float a3,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && D > 0u) {
        const float* t0 = taps + (static_cast<size_t>(m) * 4ULL + 0u) * D;
        const float* t1 = taps + (static_cast<size_t>(m) * 4ULL + 1u) * D;
        const float* t2 = taps + (static_cast<size_t>(m) * 4ULL + 2u) * D;
        const float* t3 = taps + (static_cast<size_t>(m) * 4ULL + 3u) * D;
        float* dst = out + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = fmaf(a0, t0[d], fmaf(a1, t1[d], fmaf(a2, t2[d], a3 * t3[d])));
            dst[d] = v;
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(ink2_block_sum_256(sq) / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            dst[d] = dst[d] * inv * __ldg(&gamma[d]);
        }
    }
    BE_PDL_TAIL();
}

/* Per-head RMSNorm + NeoX half-split RoPE (theta = 1e6, 0-stack be_sincosf_zerostack) + optional BF16 KV store.
 * Grid = dim3(H, M), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_ink2_mtp_head_norm_rope_pdl(
    float*         __restrict__ x,           /* [M, H, HD] in-place (if kv_bf16 == nullptr) or read */
    const float*   __restrict__ v_in,        /* nullable: [M, H, HD] for simultaneous V store */
    const float*   __restrict__ norm_w,      /* [HD] */
    __nv_bfloat16* __restrict__ k_kv_bf16,   /* nullable: [max_seq, H, HD] */
    __nv_bfloat16* __restrict__ v_kv_bf16,   /* nullable: [max_seq, H, HD] */
    uint32_t M, uint32_t H, uint32_t HD,
    uint32_t start_pos, uint32_t max_seq, float theta, float eps,
    const int32_t* __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];
    __shared__ float s_n[kInk2MaxHeadDim];

    const uint32_t h    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && h < H && HD > 0u && HD <= kInk2MaxHeadDim && (HD & 1u) == 0u) {
        const uint32_t base_pos = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t pos = base_pos + m;
        float* xr = x + (static_cast<size_t>(m) * H + h) * HD;

        const float xv = (tid < HD) ? xr[tid] : 0.0f;
        const float ws = warp_reduce_sum(xv * xv);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float inv = rsqrtf(tot / static_cast<float>(HD) + eps);
        if (tid < HD) s_n[tid] = xv * inv * __ldg(&norm_w[tid]);
        __syncthreads();

        const uint32_t half = HD >> 1u;
        if (tid < half) {
            const float x0 = s_n[tid];
            const float x1 = s_n[tid + half];
            const float inv_freq = powf(theta, -2.0f * static_cast<float>(tid) / static_cast<float>(HD));
            float sv = 0.0f, cv = 1.0f;
            be_sincosf_zerostack(static_cast<float>(pos) * inv_freq, &sv, &cv);
            const float r0 = fmaf(x0, cv, -x1 * sv);
            const float r1 = fmaf(x1, cv,  x0 * sv);
            if (k_kv_bf16 != nullptr) {
                if (pos < max_seq) {
                    const size_t dst = (static_cast<size_t>(pos) * H + h) * HD;
                    k_kv_bf16[dst + tid]        = f32_to_bf16_rn_exact(r0);
                    k_kv_bf16[dst + tid + half] = f32_to_bf16_rn_exact(r1);
                    if (v_kv_bf16 != nullptr && v_in != nullptr) {
                        const float* vr = v_in + (static_cast<size_t>(m) * H + h) * HD;
                        v_kv_bf16[dst + tid]        = f32_to_bf16_rn_exact(vr[tid]);
                        v_kv_bf16[dst + tid + half] = f32_to_bf16_rn_exact(vr[tid + half]);
                    }
                }
            } else {
                xr[tid]        = r0;
                xr[tid + half] = r1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Initialize 8-row MTP block: row 0 = anchor_emb_norm[D], rows 1..B-1 = mask_embed[D].
 * Grid = dim3(ceil(D / 256), B), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_init_block_pdl(
    const float* __restrict__ anchor_row, /* [D] */
    const float* __restrict__ mask_embed, /* [D] */
    float*       __restrict__ block_x,    /* [B, D] */
    uint32_t B, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (b < B && d < D) {
        block_x[static_cast<size_t>(b) * D + d] = (b == 0u) ? anchor_row[d] : __ldg(&mask_embed[d]);
    }
    BE_PDL_TAIL();
}

/* Non-causal MTP Block Attention: B query rows attend to [first..ctx_len) context BF16 KV + [0..B) block FP32 KV.
 * Grid = dim3(H_q, B), Block = 128 (4 warps, HD <= 128). 100% GPU-resident! */
__global__ __launch_bounds__(128, 4)
void k_ink2_mtp_noncausal_attn_pdl(
    const float*         __restrict__ q_blk,    /* [B, H_q, HD] */
    const float*         __restrict__ k_blk,    /* [B, H_kv, HD] */
    const float*         __restrict__ v_blk,    /* [B, H_kv, HD] */
    const __nv_bfloat16* __restrict__ k_ctx,    /* [max_seq, H_kv, HD] */
    const __nv_bfloat16* __restrict__ v_ctx,    /* [max_seq, H_kv, HD] */
    float*               __restrict__ out_blk,  /* [B, H_q, HD] */
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t HD,
    uint32_t ctx_len, uint32_t window, float scale,
    const int32_t*       __restrict__ d_ctx_len)
{
    BE_PDL_ENTRY();
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];
    __shared__ float s_wo[4][kInk2MaxHeadDim];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
    const uint32_t b    = blockIdx.y;

    if (b < B && h < H_q && HD > 0u && HD <= kInk2MaxHeadDim) {
        const uint32_t C = (d_ctx_len != nullptr) ? static_cast<uint32_t>(__ldg(d_ctx_len)) : ctx_len;
        const uint32_t first = (window > 0u && C > window) ? (C - window) : 0u;
        const uint32_t n_ctx = (C > first) ? (C - first) : 0u;
        const uint32_t kv_tot = n_ctx + B;

        const uint32_t kvh = h / (H_q / H_kv);
        const float* qr = q_blk + (static_cast<size_t>(b) * H_q + h) * HD;
        const float q0 = (lane +  0u < HD) ? qr[lane +  0u] : 0.0f;
        const float q1 = (lane + 32u < HD) ? qr[lane + 32u] : 0.0f;
        const float q2 = (lane + 64u < HD) ? qr[lane + 64u] : 0.0f;
        const float q3 = (lane + 96u < HD) ? qr[lane + 96u] : 0.0f;

        float wm = -CUDART_INF_F;
        float wl = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (uint32_t idx = warp; idx < kv_tot; idx += 4u) {
            float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (idx < n_ctx) {
                const uint32_t pos = first + idx;
                const size_t off = (static_cast<size_t>(pos) * H_kv + kvh) * HD;
                const __nv_bfloat16* kp = k_ctx + off;
                const __nv_bfloat16* vp = v_ctx + off;
                if (lane +  0u < HD) { k0 = bf16_to_f32_exact(kp[lane +  0u]); v0 = bf16_to_f32_exact(vp[lane +  0u]); }
                if (lane + 32u < HD) { k1 = bf16_to_f32_exact(kp[lane + 32u]); v1 = bf16_to_f32_exact(vp[lane + 32u]); }
                if (lane + 64u < HD) { k2 = bf16_to_f32_exact(kp[lane + 64u]); v2 = bf16_to_f32_exact(vp[lane + 64u]); }
                if (lane + 96u < HD) { k3 = bf16_to_f32_exact(kp[lane + 96u]); v3 = bf16_to_f32_exact(vp[lane + 96u]); }
            } else {
                const uint32_t bi = idx - n_ctx;
                const size_t off = (static_cast<size_t>(bi) * H_kv + kvh) * HD;
                const float* kp = k_blk + off;
                const float* vp = v_blk + off;
                if (lane +  0u < HD) { k0 = kp[lane +  0u]; v0 = vp[lane +  0u]; }
                if (lane + 32u < HD) { k1 = kp[lane + 32u]; v1 = vp[lane + 32u]; }
                if (lane + 64u < HD) { k2 = kp[lane + 64u]; v2 = vp[lane + 64u]; }
                if (lane + 96u < HD) { k3 = kp[lane + 96u]; v3 = vp[lane + 96u]; }
            }
            const float sc = warp_reduce_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))) * scale;
            const float mn = fmaxf(wm, sc);
            const float al = (wl > 0.0f) ? expf(wm - mn) : 0.0f;
            const float w  = expf(sc - mn);
            wl = fmaf(wl, al, w);
            o0 = fmaf(o0, al, w * v0);
            o1 = fmaf(o1, al, w * v1);
            o2 = fmaf(o2, al, w * v2);
            o3 = fmaf(o3, al, w * v3);
            wm = mn;
        }

        if (lane == 0u) { s_wm[warp] = wm; s_wl[warp] = wl; }
        if (lane +  0u < HD) s_wo[warp][lane +  0u] = o0;
        if (lane + 32u < HD) s_wo[warp][lane + 32u] = o1;
        if (lane + 64u < HD) s_wo[warp][lane + 64u] = o2;
        if (lane + 96u < HD) s_wo[warp][lane + 96u] = o3;
        __syncthreads();

        if (tid < HD) {
            float fm = -CUDART_INF_F, fl = 0.0f, fo = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const float l_w = s_wl[w];
                if (l_w > 0.0f) {
                    const float m_w = s_wm[w];
                    const float mn = fmaxf(fm, m_w);
                    const float a_f = (fl > 0.0f) ? expf(fm - mn) : 0.0f;
                    const float a_w = expf(m_w - mn);
                    fl = fmaf(fl, a_f, l_w * a_w);
                    fo = fmaf(fo, a_f, s_wo[w][tid] * a_w);
                    fm = mn;
                }
            }
            out_blk[(static_cast<size_t>(b) * H_q + h) * HD + tid] = (fl > 0.0f) ? (fo / fl) : 0.0f;
        }
    }
    BE_PDL_TAIL();
}

/* Dense SiLU MLP activation: out[i] = silu(gate[i]) * up[i]. Grid = ceil(n/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_swiglu_pdl(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) out[i] = silu_f32(gate[i]) * up[i];
    BE_PDL_TAIL();
}

/* Markov RNN Step Input Builder (100% GPU-resident, zero host sync):
 *   input = concat(state[R], markov_w1[*d_prev_tok][R], hidden[(step+1)*D], f_rnn[D]) -> [2*R + 2*D]
 * Grid = ceil((2*R + 2*D) / 256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_markov_prep_pdl(
    const float*         __restrict__ state,      /* [R] */
    const __nv_bfloat16* __restrict__ markov_w1,  /* [V, R] BF16 */
    const int32_t*       __restrict__ d_prev_tok, /* [1] */
    const float*         __restrict__ hidden_row, /* [D] */
    const float*         __restrict__ f_rnn,      /* [D] */
    float*               __restrict__ rnn_in,     /* [2*R + 2*D] */
    uint32_t R, uint32_t D, uint32_t V)
{
    BE_PDL_ENTRY();
    const uint32_t tot = 2u * R + 2u * D;
    const uint32_t i   = blockIdx.x * 256u + threadIdx.x;
    if (i < tot) {
        float v = 0.0f;
        if (i < R) {
            v = state[i];
        } else if (i < 2u * R) {
            int32_t pt = __ldg(d_prev_tok);
            if (pt < 0) pt = 0;
            if (static_cast<uint32_t>(pt) >= V) pt = static_cast<int32_t>(V - 1u);
            v = bf16_to_f32_exact(markov_w1[static_cast<size_t>(pt) * R + (i - R)]);
        } else if (i < 2u * R + D) {
            v = hidden_row[i - 2u * R];
        } else {
            v = f_rnn[i - (2u * R + D)];
        }
        rnn_in[i] = v;
    }
    BE_PDL_TAIL();
}

/* Markov RNN GRU-style State Update + Latent:
 *   gate = sigmoid(raw[c]), cand = tanh(raw[R + c]),
 *   state[c] = gate * state[c] + (1 - gate) * cand,
 *   latent[c] = tanh(raw[2*R + c]).
 * Grid = ceil(R / 256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_markov_gru_pdl(
    const float* __restrict__ raw,    /* [3*R] */
    float*       __restrict__ state,  /* [R] in-place */
    float*       __restrict__ latent, /* [R] */
    uint32_t R)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < R) {
        const float g    = sigmoid_f32(raw[c]);
        const float cand = tanhf(raw[R + c]);
        const float st   = state[c];
        state[c]  = fmaf(g, st, (1.0f - g) * cand);
        latent[c] = tanhf(raw[2u * R + c]);
    }
    BE_PDL_TAIL();
}

/* 1-thread GPU store: copies *d_argmax -> d_draft_out[step] and *d_prev_tok. */
__global__ __launch_bounds__(32, 1)
void k_ink2_mtp_store_draft_pdl(
    const int32_t* __restrict__ d_argmax,
    int32_t*       __restrict__ d_draft_out,
    int32_t*       __restrict__ d_prev_tok,
    uint32_t step)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        const int32_t tok = d_argmax[0];
        d_draft_out[step] = tok;
        d_prev_tok[0]     = tok;
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::inkling2
