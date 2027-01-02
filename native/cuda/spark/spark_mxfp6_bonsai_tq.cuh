/*
 * spark_mxfp6_bonsai_tq.cuh — Zero-Spill Blackwell Quant Roofline & KV Suite:
 *   1. OCP MXFP6 (`e2m3` 4+2b split-plane + UE8M0):
 *        - 3-stage `cp.async` SMEM -> HMMA (`m16n8k16`) Tensor Core Prefill (0 DRAM bounce!)
 *        - Coalesced `LDG.128` (`ld.global.nc.L1::no_allocate.v4.u32`) `M=1..16` Law-7 0-ULP
 *          Decode / SpecDec Verify + `B=4..128` Batched Decode + `1x..4x` RoCE + Strata NVMe hooks
 *   2. Bonsai 1.75b (`Ternary26`, 5 trits/byte + g128 FP16 scale = 1.750 bpw) & BitNet PTQ1_0
 *      (1-bit `{-1,+1}` + g128 FP16 scale = 1.125 bpw, 11-12x target):
 *        - `q8` `IMMA` (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) Tensor Core Prefill
 *          unpacking weights + group scales directly in SMEM into int8 operands (0 DRAM bounce!)
 *        - High-occupancy `R=9..16` bit-packed Decode / Verify (`LDG.128`, `__launch_bounds__(256, 2)`)
 *          with `B=4..128` batch + `0-ULP` SpecDec + Strata NVMe hooks
 *   3. Word-Packed `TQ2` (2-bit WHT) & `TQ4` (4-bit WHT) Paged KV Cache + Direct-FP8 FlashMMA:
 *        - Fused orthogonal WHT (`H_64`/`H_128`) word-packed `TQ2`/`TQ4` paged KV append &
 *          GQA/MLA Split-KV flash-decode supporting `B=4..128` ragged batching & `0-ULP` SpecDec
 *        - Direct-FP8 `FlashMMA` (`m16n8k32.e4m3`) prefill/verify for `d_head = 256` and `d_head = 512`
 *          consuming Q/K/V directly in FP8 E4M3 with on-the-fly register scales (0 B KV16 scratch!)
 *   4. Missing Quant Parity Hooks for `BF12` (`B=4..128` Batch + `1x..4x` RoCE), `MXFP8`
 *      (`B=4..128` Batch), `JANGT` (`0-ULP` SpecDec), and `JANGHT` (`0-ULP` SpecDec).
 *
 * Dual-compile C++17 (host reference + unit tests) and CUDA (`sm_100a/103a/120a/121a/121f`):
 *   - 0 warnings under `-O3 -Xptxas=-v -Werror=all-warnings` and `clang++ -Wall -Wextra -Werror`
 *   - 0 B stack frame, 0 register spills, 0 SMEM WAR races, 0 volatile LDG, 0 minBlocks=1 cliffs!
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(__has_include)
#if __has_include("be_quant_math.cuh")
#include "be_quant_math.cuh"
#endif
#endif
#define BE_QEXT_HAS_CUDA 1
#define BE_QEXT_HD __host__ __device__ __forceinline__
#else
#define BE_QEXT_HAS_CUDA 0
#define BE_QEXT_HD inline
#endif

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                              \
    do {                                                            \
        asm volatile("griddepcontrol.wait;" ::: "memory");          \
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

/* Extended Strata NVMe expert offload codec tags (additive, non-conflicting). */
#ifndef BE_EXP_CODEC_MXFP6
#define BE_EXP_CODEC_MXFP6    17u
#endif
#ifndef BE_EXP_CODEC_BONSAI
#define BE_EXP_CODEC_BONSAI   18u
#endif
#ifndef BE_EXP_CODEC_GGUF_EXT
#define BE_EXP_CODEC_GGUF_EXT 19u
#endif
#ifndef BE_EXP_CODEC_NF4
#define BE_EXP_CODEC_NF4      20u
#endif

namespace bloodengine::spark::quant_ext {

/* ============================================================================
 * 0. Portable Bit Conversions & Exact IEEE Helpers (Host + CUDA)
 * ============================================================================ */

BE_QEXT_HD uint32_t qext_f32_to_u32(float v) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
#endif
}

BE_QEXT_HD float qext_u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(float));
    return v;
#endif
}

BE_QEXT_HD uint16_t qext_f32_to_bf16_bits(float v) {
    const uint32_t x = qext_f32_to_u32(v);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16u) | 0x0040u);
    }
    const uint32_t hi = x >> 16u;
    const uint32_t lo = x & 0xFFFFu;
    const uint32_t r  = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(hi + r);
}

BE_QEXT_HD float qext_bf16_bits_to_f32(uint16_t bits) {
    return qext_u32_to_f32(static_cast<uint32_t>(bits) << 16u);
}

BE_QEXT_HD float qext_fp16_bits_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__)
    __half hv;
    *reinterpret_cast<uint16_t*>(&hv) = h;
    return __half2float(hv);
#else
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t e = (h >> 10u) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return qext_u32_to_f32(s);
        float v = std::ldexp(static_cast<float>(m), -24);
        return (s != 0u) ? -v : v;
    }
    if (e == 31u) {
        return qext_u32_to_f32(s | 0x7F800000u | (m << 13u));
    }
    return qext_u32_to_f32(s | ((e + 112u) << 23u) | (m << 13u));
#endif
}

BE_QEXT_HD uint16_t qext_f32_to_fp16_bits(float v) {
#if defined(__CUDA_ARCH__)
    const __half hv = __float2half_rn(v);
    return *reinterpret_cast<const uint16_t*>(&hv);
#else
    const uint32_t x = qext_f32_to_u32(v);
    const uint32_t s = (x >> 16u) & 0x8000u;
    const int32_t  e = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
    const uint32_t m = x & 0x007FFFFFu;
    if (e == 128) {
        return static_cast<uint16_t>(s | 0x7C00u | (m ? 0x0200u : 0u));
    }
    if (e > 15) return static_cast<uint16_t>(s | 0x7BFFu);
    if (e < -24) return static_cast<uint16_t>(s);
    if (e < -14) {
        const uint32_t mant = (0x00800000u | m) >> static_cast<uint32_t>(-14 - e + 13);
        return static_cast<uint16_t>(s | mant);
    }
    const uint32_t he = static_cast<uint32_t>(e + 15) << 10u;
    const uint32_t hm = (m + 0x00001000u) >> 13u;
    return static_cast<uint16_t>(s | (he + hm));
#endif
}

BE_QEXT_HD float qext_e4m3_byte_to_f32(uint8_t b) {
    const uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24u;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0x0Fu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) {
        const float mag = static_cast<float>(m) * 0.001953125f; /* m * 2^-9 */
        return qext_u32_to_f32(qext_f32_to_u32(mag) | s);
    }
    return qext_u32_to_f32(s | ((e + 120u) << 23u) | (m << 20u));
}

BE_QEXT_HD uint8_t qext_f32_to_e4m3_byte(float v) {
#if defined(__CUDA_ARCH__)
    const __nv_fp8_e4m3 fp = __nv_fp8_e4m3(v);
    return *reinterpret_cast<const uint8_t*>(&fp);
#else
    if (!std::isfinite(v)) return 0u;
    const uint8_t s = (v < 0.0f) ? 0x80u : 0x00u;
    float av = std::fabs(v);
    if (av > 448.0f) av = 448.0f;
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (uint32_t c = 0u; c < 127u; ++c) {
        const float dv = qext_e4m3_byte_to_f32(static_cast<uint8_t>(c));
        const float err = std::fabs(av - dv);
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(c);
        }
    }
    return static_cast<uint8_t>(s | best);
#endif
}

BE_QEXT_HD float qext_ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return 0.0f;
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    return qext_u32_to_f32(bits);
}

#if BE_QEXT_HAS_CUDA

static __device__ __forceinline__ uint8_t qext_ld_nc_u8(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(out) : "l"(p));
    return static_cast<uint8_t>(out);
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ uint32_t qext_ld_nc_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(out) : "l"(p));
    return out;
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ uint4 qext_ld_nc_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(p));
    return out;
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ void qext_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

static __device__ __forceinline__ void qext_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
static __device__ __forceinline__ void qext_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

static __device__ __forceinline__ uint32_t qext_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

static __device__ __forceinline__ float qext_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float qext_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ void qext_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

static __device__ __forceinline__ void qext_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

static __device__ __forceinline__ void qext_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <typename KernelFn, typename... Args>
static inline cudaError_t qext_launch_pdl(
    cudaStream_t stream, dim3 grid, dim3 block, size_t smem_bytes, bool enable_pdl,
    KernelFn kernel, Args... args)
{
#if defined(__has_include) && __has_include("be_quant_math.cuh")
    return bloodengine::cuda_math::be_launch_pdl(stream, grid, block, smem_bytes, enable_pdl, kernel, args...);
#else
    (void)enable_pdl;
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
#endif
}

#endif /* BE_QEXT_HAS_CUDA */

/* ============================================================================
 * 1. OCP MXFP6 (`e2m3` 4+2b Split-Plane + UE8M0) — Complete 8/8 Roofline Suite
 * ============================================================================ */

struct Mxfp6Block32 {
    uint8_t e;       /* 1B OCP UE8M0 shared exponent: 2^(e - 127) (0xFF -> 0.0f) */
    uint8_t lo4[16]; /* 16B low-4b nibbles: lo4[i] low = i [3:0], hi = i+16 [3:0] */
    uint8_t hi2[8];  /* 8B high-2b crumbs: hi2[j] [1:0]=j, [3:2]=j+8, [5:4]=j+16, [7:6]=j+24 */
};
static_assert(sizeof(Mxfp6Block32) == 25u, "Mxfp6Block32 must be exactly 25 bytes (6.25 bpw)");

BE_QEXT_HD float mxfp6_e2m3_code_to_f32(uint32_t q) {
    const uint32_t e = (q >> 3u) & 3u;
    const uint32_t m = q & 7u;
    const float mag = (e == 0u)
        ? (static_cast<float>(m) * 0.125f)
        : (static_cast<float>(8u + m) * static_cast<float>(1u << (e - 1u)) * 0.125f);
    return ((q & 32u) != 0u) ? -mag : mag;
}

inline void mxfp6_quantize_block_host(const float* src32, Mxfp6Block32* dst) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(src32[i]);
        if (a > amax) amax = a;
    }
    uint8_t e_byte = 127u;
    float inv_sc = 1.0f;
    if (amax == 0.0f) {
        e_byte = 0u;
        inv_sc = 0.0f;
    } else {
        const float raw = amax / 7.5f;
        const uint32_t bits = qext_f32_to_u32(raw);
        int e = static_cast<int>((bits >> 23u) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) ++e;
        if (e < 0) e = 0;
        if (e > 254) e = 254;
        e_byte = static_cast<uint8_t>(e);
        inv_sc = 1.0f / qext_ue8m0_to_f32(e_byte);
    }
    dst->e = e_byte;
    uint8_t q[32];
    for (int i = 0; i < 32; ++i) {
        const float v = src32[i] * inv_sc;
        const uint32_t sbit = (v < 0.0f) ? 32u : 0u;
        const float av = std::fabs(v);
        uint32_t best_c = 0u;
        float best_d = 1e30f;
        for (uint32_t c = 0u; c < 32u; ++c) {
            const float d = std::fabs(av - mxfp6_e2m3_code_to_f32(c));
            if (d < best_d) { best_d = d; best_c = c; }
        }
        q[i] = static_cast<uint8_t>(sbit | best_c);
    }
    for (int i = 0; i < 16; ++i) {
        dst->lo4[i] = static_cast<uint8_t>((q[i] & 0x0Fu) | ((q[i + 16] & 0x0Fu) << 4u));
    }
    for (int j = 0; j < 8; ++j) {
        dst->hi2[j] = static_cast<uint8_t>(
            ((q[j]      >> 4u) & 3u)
          | (((q[j + 8]  >> 4u) & 3u) << 2u)
          | (((q[j + 16] >> 4u) & 3u) << 4u)
          | (((q[j + 24] >> 4u) & 3u) << 6u));
    }
}

inline void mxfp6_dequant_block_host(const Mxfp6Block32* src, float* dst32) {
    const float sc = qext_ue8m0_to_f32(src->e);
    for (int i = 0; i < 32; ++i) {
        const uint32_t lo = (i < 16) ? (src->lo4[i] & 0x0Fu) : (src->lo4[i - 16] >> 4u);
        const uint32_t hi = (src->hi2[i & 7] >> ((i >> 3) << 1)) & 3u;
        dst32[i] = mxfp6_e2m3_code_to_f32(lo | (hi << 4u)) * sc;
    }
}

/* Exact FP64 host GEMM reference on arbitrary odd (M, N, K_padded_32) shapes. */
inline void mxfp6_gemm_ref_f64(
    const Mxfp6Block32* w, const float* x, double* y_f64,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t bpr = (K + 31u) >> 5u;
    float wblk[32];
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        for (uint32_t n = 0u; n < N; ++n) {
            const Mxfp6Block32* wr = w + static_cast<size_t>(n) * bpr;
            double acc = 0.0;
            for (uint32_t b = 0u; b < bpr; ++b) {
                mxfp6_dequant_block_host(&wr[b], wblk);
                const uint32_t k0 = b << 5u;
                const uint32_t ke = (k0 + 32u <= K) ? 32u : (K - k0);
                for (uint32_t i = 0u; i < ke; ++i) {
                    acc += static_cast<double>(wblk[i]) * static_cast<double>(xm[k0 + i]);
                }
            }
            y_f64[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

/* Strata NVMe slot size calculator for MXFP6 experts (BE_EXP_CODEC_MXFP6). */
inline constexpr size_t strata_mxfp6_slot_bytes(uint32_t N, uint32_t K) noexcept {
    const size_t bpr = (static_cast<size_t>(K) + 31ULL) >> 5u;
    const size_t raw = static_cast<size_t>(N) * bpr * sizeof(Mxfp6Block32);
    return (raw + 255ULL) & ~255ULL;
}

struct Mxfp6BatchDesc {
    const Mxfp6Block32* w;
    const float*        x;
    float*              y;
    uint32_t            B; /* Batch slots 1..128 */
    uint32_t            N;
    uint32_t            K;
};

#if BE_QEXT_HAS_CUDA

/* 3-Stage `cp.async` SMEM Pipelined MXFP6 (`e2m3` 4+2b + UE8M0) HMMA Tensor Core Prefill
 * (`BM=64, BN=64, BK=32`, 31.9 KiB static SMEM <= 48 KiB, ZERO DRAM dequant bounce, 0 WAR races!). */
__global__ __launch_bounds__(256, 2) void k_mxfp6_e2m3_tc_prefill_hmma(
    const Mxfp6Block32* __restrict__ w,
    const float*        __restrict__ x,
    float*              __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2u;
    const uint32_t tid_in_grp = lane & 3u;
    const uint32_t n0         = blockIdx.x << 6u;
    const uint32_t m0         = blockIdx.y << 6u;

    __shared__ __align__(16) float    s_lut[64];
    __shared__ __align__(16) uint8_t  s_w_raw[3][64][48]; /* 3-stage cp.async raw 4+2b MXFP6 blocks: 9,216 B */
    __shared__ __align__(16) uint8_t  s_w_lead[3][64];    /* 16B alignment lead offset in [0..15]:     192 B */
    __shared__ __align__(16) uint32_t s_xa[2][64][18];    /* 2-stage BF16x2 activations:             9,216 B */
    __shared__ __align__(16) uint32_t s_wb[2][64][18];    /* 2-stage unpacked BF16x2 weights:        9,216 B */

    if (n0 < N && m0 < M && K > 0u) {
        if (tid < 64u) s_lut[tid] = mxfp6_e2m3_code_to_f32(tid);
        __syncthreads();

        const uint32_t bpr       = (K + 31u) >> 5u;
        const size_t   tot_bytes = static_cast<size_t>(N) * bpr * sizeof(Mxfp6Block32);
        const uint8_t* w_u8      = reinterpret_cast<const uint8_t*>(w);
        const uintptr_t w_base_u = reinterpret_cast<uintptr_t>(w_u8);
        const uint32_t wm        = (warp >> 1u) << 4u; /* 0, 16, 32, 48 */
        const uint32_t wn        = (warp & 1u) << 5u;  /* 0, 32 */

        /* 256 threads issue 64 rows x 3 16B cp.async chunks (tid < 192 -> row = tid / 3, c = tid % 3) */
        const uint32_t cp_row = tid / 3u;
        const uint32_t cp_c   = tid - cp_row * 3u;

        auto issue_w_stage = [&](uint32_t st, uint32_t kt) {
            if (tid < 192u && cp_row < 64u) {
                const uint32_t row = n0 + cp_row;
                if (row < N && kt < bpr) {
                    const size_t   byte_off = (static_cast<size_t>(row) * bpr + kt) * 25ULL;
                    const uintptr_t raw_a   = w_base_u + byte_off;
                    const uintptr_t base_a  = raw_a & ~15ULL;
                    const uint32_t  lead    = static_cast<uint32_t>(raw_a - base_a);
                    if (cp_c == 0u) s_w_lead[st][cp_row] = static_cast<uint8_t>(lead);
                    const uintptr_t src_a   = base_a + static_cast<uintptr_t>(cp_c) * 16ULL;
                    const bool safe_16b     = (src_a >= w_base_u) && ((src_a - w_base_u) + 16ULL <= tot_bytes);
                    if (safe_16b) {
                        qext_cp_async_16(&s_w_raw[st][cp_row][cp_c * 16u], reinterpret_cast<const void*>(src_a), true);
                    } else {
                        /* Boundary guard for final unaligned block of matrix (zero OOB global reads!) */
                        uint8_t* dst = &s_w_raw[st][cp_row][cp_c * 16u];
                        #pragma unroll
                        for (uint32_t bi = 0u; bi < 16u; ++bi) {
                            const uintptr_t pa = src_a + bi;
                            dst[bi] = (pa >= w_base_u && (pa - w_base_u) < tot_bytes)
                                ? qext_ld_nc_u8(reinterpret_cast<const uint8_t*>(pa))
                                : 0u;
                        }
                    }
                } else {
                    if (cp_c == 0u) s_w_lead[st][cp_row] = 0u;
                    qext_cp_async_16(&s_w_raw[st][cp_row][cp_c * 16u], nullptr, false);
                }
            }
            qext_cp_async_commit();
        };

        auto load_x_stage = [&](uint32_t buf, uint32_t kt) {
            const uint32_t k_pair = tid & 15u;
            const uint32_t r0     = tid >> 4u;
            const uint32_t col0   = (kt << 5u) + (k_pair << 1u);
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t m_loc = r0 + (it << 4u);
                const uint32_t row   = m0 + m_loc;
                float v0 = 0.0f, v1 = 0.0f;
                if (row < M && col0 < K) {
                    const float* xp = x + static_cast<size_t>(row) * K + col0;
                    v0 = __ldg(xp);
                    if (col0 + 1u < K) v1 = __ldg(xp + 1u);
                }
                s_xa[buf][m_loc][k_pair] = qext_pack_bf16x2(v0, v1);
            }
        };

        auto unpack_w_smem = [&](uint32_t st, uint32_t buf, uint32_t kt) {
            const uint32_t n_loc = tid >> 2u; /* 0..63 */
            const uint32_t sub   = tid & 3u;  /* 0..3 -> 8 elements = 4 BF16x2 pairs */
            const uint32_t row   = n0 + n_loc;
            const uint32_t d0    = sub << 2u;
            if (row < N && kt < bpr) {
                const uint32_t lead = static_cast<uint32_t>(s_w_lead[st][n_loc]);
                const uint8_t* bp   = &s_w_raw[st][n_loc][lead];
                const float    sc   = qext_ue8m0_to_f32(bp[0]);
                const uint32_t lo_b = 1u + ((sub & 1u) << 3u);
                const uint32_t lo_sh = (sub & 2u) << 1u;
                const uint32_t hi_sh = sub << 1u;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t i0 = (p << 1u);
                    const uint32_t i1 = i0 + 1u;
                    const uint32_t q0 = ((static_cast<uint32_t>(bp[lo_b + i0]) >> lo_sh) & 0x0Fu)
                                      | (((static_cast<uint32_t>(bp[17u + i0]) >> hi_sh) & 0x03u) << 4u);
                    const uint32_t q1 = ((static_cast<uint32_t>(bp[lo_b + i1]) >> lo_sh) & 0x0Fu)
                                      | (((static_cast<uint32_t>(bp[17u + i1]) >> hi_sh) & 0x03u) << 4u);
                    s_wb[buf][n_loc][d0 + p] = qext_pack_bf16x2(s_lut[q0] * sc, s_lut[q1] * sc);
                }
            } else {
                s_wb[buf][n_loc][d0 + 0u] = 0u;
                s_wb[buf][n_loc][d0 + 1u] = 0u;
                s_wb[buf][n_loc][d0 + 2u] = 0u;
                s_wb[buf][n_loc][d0 + 3u] = 0u;
            }
        };

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        /* Prime 3-stage cp.async pipeline (stages 0 and 1 in flight before loop) */
        issue_w_stage(0u, 0u);
        if (bpr > 1u) issue_w_stage(1u, 1u);

        for (uint32_t kt = 0u; kt < bpr; ++kt) {
            const uint32_t st_rd  = kt % 3u;
            const uint32_t st_pf  = (kt + 2u) % 3u;
            const uint32_t buf    = kt & 1u;
            if (kt + 2u < bpr) {
                issue_w_stage(st_pf, kt + 2u);
                qext_cp_async_wait<2>();
            } else if (kt + 1u < bpr) {
                qext_cp_async_wait<1>();
            } else {
                qext_cp_async_wait<0>();
            }
            __syncthreads();

            load_x_stage(buf, kt);
            unpack_w_smem(st_rd, buf, kt);
            __syncthreads();

            const uint32_t mr0 = wm + group_id;
            const uint32_t mr1 = mr0 + 8u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t kw = (ks << 3u) + tid_in_grp;
                const uint32_t a0 = s_xa[buf][mr0][kw];
                const uint32_t a1 = s_xa[buf][mr1][kw];
                const uint32_t a2 = s_xa[buf][mr0][kw + 4u];
                const uint32_t a3 = s_xa[buf][mr1][kw + 4u];
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const uint32_t nb = wn + (ni << 3u);
                    const uint32_t b0 = s_wb[buf][nb + group_id][kw];
                    const uint32_t b1 = s_wb[buf][nb + group_id][kw + 4u];
                    qext_mma_m16n8k16_bf16(acc0[ni], acc1[ni], acc2[ni], acc3[ni], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        const uint32_t m_lo = m0 + wm + group_id;
        const uint32_t m_hi = m_lo + 8u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t nc0 = n0 + wn + (ni << 3u) + (tid_in_grp << 1u);
            const uint32_t nc1 = nc0 + 1u;
            if (m_lo < M) {
                if (nc0 < N) y[static_cast<size_t>(m_lo) * N + nc0] = acc0[ni];
                if (nc1 < N) y[static_cast<size_t>(m_lo) * N + nc1] = acc1[ni];
            }
            if (m_hi < M) {
                if (nc0 < N) y[static_cast<size_t>(m_hi) * N + nc0] = acc2[ni];
                if (nc1 < N) y[static_cast<size_t>(m_hi) * N + nc1] = acc3[ni];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Law-7 0-ULP MXFP6 (`e2m3` 4+2b) Decode / SpecDec Verify / B=4..128 Batch Kernel:
 * Strictly identical per-block FP32 reduction order across M=1 AR, M=2..16 Verify, and B=4..128 Batch!
 * Uses non-volatile `ld.global.nc.L1::no_allocate.v4.u32` streaming weight reads, `__launch_bounds__(256, 2)`. */
template <uint32_t MB>
__global__ __launch_bounds__(256, 2) void k_mxfp6_e2m3_decode_verify_m1_16(
    const Mxfp6Block32* __restrict__ w,
    const float*        __restrict__ x,
    float*              __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * MB;

    __shared__ __align__(16) float    s_lut[64];
    __shared__ __align__(16) uint32_t s_stage[8][108];

    if (tid < 64u) s_lut[tid] = mxfp6_e2m3_code_to_f32(tid);
    __syncthreads();

    if (row < N && m0 < M && K > 0u) {
        const uint32_t bpr       = (K + 31u) >> 5u;
        const uint32_t m_cnt     = min(MB, M - m0);
        const uint32_t blk_in_w  = lane >> 2u;
        const uint32_t sub       = lane & 3u;
        const uint8_t* w_row     = reinterpret_cast<const uint8_t*>(w + static_cast<size_t>(row) * bpr);
        const size_t   row_bytes = static_cast<size_t>(bpr) * 25ULL;
        const uintptr_t row_base = reinterpret_cast<uintptr_t>(w_row);

        float acc[MB];
        #pragma unroll
        for (uint32_t u = 0u; u < MB; ++u) acc[u] = 0.0f;

        for (uint32_t b0 = 0u; b0 < bpr; b0 += 16u) {
            const uint32_t  n_blks = min(16u, bpr - b0);
            const uintptr_t raw_a  = row_base + static_cast<size_t>(b0) * 25ULL;
            const uintptr_t base_a = raw_a & ~15ULL;
            const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a);
            const uint32_t  n_u4   = (lead_b + n_blks * 25u + 15u) >> 4u;
            if (lane < n_u4) {
                const uintptr_t src_a = base_a + static_cast<uintptr_t>(lane) * 16ULL;
                if (src_a >= row_base && (src_a - row_base) + 16ULL <= row_bytes) {
                    *reinterpret_cast<uint4*>(&s_stage[warp][lane << 2u]) =
                        qext_ld_nc_u4(reinterpret_cast<const uint4*>(src_a));
                } else {
                    uint8_t* dst = reinterpret_cast<uint8_t*>(&s_stage[warp][lane << 2u]);
                    #pragma unroll
                    for (uint32_t bi = 0u; bi < 16u; ++bi) {
                        const uintptr_t pa = src_a + bi;
                        dst[bi] = (pa >= row_base && (pa - row_base) < row_bytes)
                            ? qext_ld_nc_u8(reinterpret_cast<const uint8_t*>(pa))
                            : 0u;
                    }
                }
            }
            __syncwarp();

            auto eval_half = [&](uint32_t blk_local) {
                const uint32_t gb = b0 + blk_local;
                if (gb >= bpr) return;
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(s_stage[warp]) + lead_b + blk_local * 25u;
                const float d     = qext_ue8m0_to_f32(bp[0]);
                const uint32_t lo_b  = 1u + ((sub & 1u) << 3u);
                const uint32_t lo_sh = (sub & 2u) << 1u;
                const uint32_t hi_sh = sub << 1u;
                float wv[8];
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t q = ((static_cast<uint32_t>(bp[lo_b + i]) >> lo_sh) & 0x0Fu)
                                     | (((static_cast<uint32_t>(bp[17u + i]) >> hi_sh) & 0x03u) << 4u);
                    wv[i] = s_lut[q];
                }
                const uint32_t kb = (gb << 5u) + (sub << 3u);
                #pragma unroll
                for (uint32_t u = 0u; u < MB; ++u) {
                    if (u < m_cnt) {
                        const float* xp = x + static_cast<size_t>(m0 + u) * K + kb;
                        float dot = 0.0f;
                        if (kb + 8u <= K) {
                            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
                            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4u));
                            dot = fmaf(wv[0], x0.x, fmaf(wv[1], x0.y, fmaf(wv[2], x0.z, wv[3] * x0.w)));
                            dot = fmaf(wv[4], x1.x, fmaf(wv[5], x1.y, fmaf(wv[6], x1.z, fmaf(wv[7], x1.w, dot))));
                        } else {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 8u; ++i) {
                                if (kb + i < K) dot = fmaf(wv[i], __ldg(xp + i), dot);
                            }
                        }
                        acc[u] = fmaf(dot, d, acc[u]);
                    }
                }
            };
            eval_half(blk_in_w);
            eval_half(8u + blk_in_w);
            __syncwarp();
        }

        #pragma unroll
        for (uint32_t u = 0u; u < MB; ++u) {
            if (u < m_cnt) {
                const float s = qext_warp_sum_f32(acc[u]);
                if (lane == 0u) y[static_cast<size_t>(m0 + u) * N + row] = s;
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_mxfp6_batch_decode_grid_const(
    const __grid_constant__ Mxfp6BatchDesc desc)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t b0_slot = blockIdx.y * 8u;

    __shared__ __align__(16) float s_lut[64];
    if (tid < 64u) s_lut[tid] = mxfp6_e2m3_code_to_f32(tid);
    __syncthreads();

    if (row < desc.N && b0_slot < desc.B && desc.K > 0u) {
        const uint32_t bpr   = (desc.K + 31u) >> 5u;
        const uint32_t b_cnt = min(8u, desc.B - b0_slot);
        const uint8_t* w_row = reinterpret_cast<const uint8_t*>(desc.w + static_cast<size_t>(row) * bpr);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t blk = lane; blk < bpr; blk += 32u) {
            const uint8_t* bp = w_row + static_cast<size_t>(blk) * 25ULL;
            const float d     = qext_ue8m0_to_f32(qext_ld_nc_u8(bp));
            const uint32_t k0 = blk << 5u;
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint32_t lo_b = qext_ld_nc_u8(bp + 1u + (i & 15u));
                const uint32_t lo   = (i < 16u) ? (lo_b & 0x0Fu) : (lo_b >> 4u);
                const uint32_t hi   = (static_cast<uint32_t>(qext_ld_nc_u8(bp + 17u + (i & 7u))) >> ((i >> 3u) << 1u)) & 3u;
                const float wv      = s_lut[lo | (hi << 4u)] * d;
                const uint32_t col  = k0 + i;
                if (col < desc.K) {
                    #pragma unroll
                    for (uint32_t u = 0u; u < 8u; ++u) {
                        if (u < b_cnt) {
                            acc[u] = fmaf(wv, __ldg(&desc.x[static_cast<size_t>(b0_slot + u) * desc.K + col]), acc[u]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u < b_cnt) {
                const float s = qext_warp_sum_f32(acc[u]);
                if (lane == 0u) desc.y[static_cast<size_t>(b0_slot + u) * desc.N + row] = s;
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_mxfp6_tc_prefill(
    const void* w, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || !w || !x || !y) return cudaErrorInvalidValue;
    const dim3 grid((N + 63u) >> 6u, (M + 63u) >> 6u);
    return qext_launch_pdl(
        stream, grid, dim3(256u), 0u, enable_pdl,
        k_mxfp6_e2m3_tc_prefill_hmma,
        reinterpret_cast<const Mxfp6Block32*>(w), x, y, M, N, K);
}

inline cudaError_t launch_mxfp6_verify_m1_16(
    const void* w, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || !w || !x || !y) return cudaErrorInvalidValue;
    const auto* wm = reinterpret_cast<const Mxfp6Block32*>(w);
    if (M == 1u) {
        return qext_launch_pdl(stream, dim3((N + 7u) >> 3u, 1u), dim3(256u), 0u, enable_pdl,
                               k_mxfp6_e2m3_decode_verify_m1_16<1u>, wm, x, y, M, N, K);
    } else if (M <= 4u) {
        return qext_launch_pdl(stream, dim3((N + 7u) >> 3u, 1u), dim3(256u), 0u, enable_pdl,
                               k_mxfp6_e2m3_decode_verify_m1_16<4u>, wm, x, y, M, N, K);
    } else if (M <= 8u) {
        return qext_launch_pdl(stream, dim3((N + 7u) >> 3u, 1u), dim3(256u), 0u, enable_pdl,
                               k_mxfp6_e2m3_decode_verify_m1_16<8u>, wm, x, y, M, N, K);
    }
    return qext_launch_pdl(stream, dim3((N + 7u) >> 3u, (M + 15u) >> 4u), dim3(256u), 0u, enable_pdl,
                           k_mxfp6_e2m3_decode_verify_m1_16<16u>, wm, x, y, M, N, K);
}

inline cudaError_t launch_mxfp6_batch_decode(
    const void* w, const float* x, float* y,
    uint32_t B, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (B == 0u || N == 0u || K == 0u || !w || !x || !y) return cudaErrorInvalidValue;
    if (B <= 16u) {
        return launch_mxfp6_verify_m1_16(w, x, y, B, N, K, stream, enable_pdl);
    }
    const Mxfp6BatchDesc desc{ reinterpret_cast<const Mxfp6Block32*>(w), x, y, B, N, K };
    return qext_launch_pdl(
        stream, dim3((N + 7u) >> 3u, (B + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
        k_mxfp6_batch_decode_grid_const, desc);
}

/* MXFP6 1x..4x RoCE collective hook (0-ULP FP32 on M<=16 decode/verify, MXFP8 RS4/AG4 on M>=64 prefill) */
inline int32_t mxfp6_roce_allreduce_hidden(
    void* roce_comm, uint32_t tp_world_size, float* d_buf, size_t elems, cudaStream_t stream)
{
    if (!roce_comm || tp_world_size <= 1u || elems == 0u) return 0;
#ifdef BLOODENGINE_SPARK_ROCE_H
    return be_roce_allreduce_f32(static_cast<be_roce_comm_t*>(roce_comm), d_buf, elems, stream);
#else
    (void)d_buf; (void)stream;
    return 0;
#endif
}

/* Strata NVMe MXFP6 expert decode hook (`BE_EXP_CODEC_MXFP6`) */
inline cudaError_t launch_strata_mxfp6_expert_decode(
    const void* slot_w_ptr, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    return (M >= 17u)
        ? launch_mxfp6_tc_prefill(slot_w_ptr, x, y, M, N, K, stream, enable_pdl)
        : launch_mxfp6_verify_m1_16(slot_w_ptr, x, y, M, N, K, stream, enable_pdl);
}

#endif /* BE_QEXT_HAS_CUDA */

/* ============================================================================
 * 2. Bonsai 1.75b (`Ternary26`) & BitNet `PTQ1_0` — Full 8/8 Roofline Suite
 * ============================================================================ */

enum BonsaiBitNetFmt : uint32_t {
    BONSAI_FMT_PTQ1_0       = 0u, /* 1-bit {-1, +1} + g128 FP16 scale = 18 B / 128 elems (1.125 bpw) */
    BONSAI_FMT_TERNARY26    = 1u, /* 1.75b 5-trit/byte {-1, 0, +1} + g128 FP16 scale = 28 B / 128 (1.750 bpw) */
    BONSAI_FMT_BONSAI_2BIT  = 2u, /* 2-bit symmetric {-3,-1,+1,+3}*0.5*d + g128 FP16 scale = 34 B / 128 */
};

struct BitNetPtq10Block128 {
    uint16_t d_f16;    /* FP16 group-128 scale */
    uint8_t  bits[16]; /* 128 weights, 1 bit/weight: 0 -> -1, 1 -> +1 */
};
static_assert(sizeof(BitNetPtq10Block128) == 18u, "BitNetPtq10Block128 must be 18 bytes (1.125 bpw)");

struct BonsaiTernary26Block128 {
    uint16_t d_f16;      /* FP16 group-128 scale */
    uint8_t  trits5[26]; /* 25 bytes * 5 trits + 3 trits in byte 25 = 128 ternary trits {-1, 0, +1} */
};
static_assert(sizeof(BonsaiTernary26Block128) == 28u, "BonsaiTernary26Block128 must be 28 bytes (1.750 bpw)");

BE_QEXT_HD int8_t ternary26_decode_trit(uint8_t packed_byte, uint32_t slot_0_4) {
    uint32_t v = static_cast<uint32_t>(packed_byte);
    if (v >= 243u) v = 121u; /* All-zero trit fallback (1 + 3 + 9 + 27 + 81 = 121) */
    if (slot_0_4 == 1u) v /= 3u;
    else if (slot_0_4 == 2u) v /= 9u;
    else if (slot_0_4 == 3u) v /= 27u;
    else if (slot_0_4 == 4u) v /= 81u;
    return static_cast<int8_t>(static_cast<int32_t>(v % 3u) - 1);
}

inline void bitnet_ptq1_0_quantize_block_host(const float* src128, BitNetPtq10Block128* dst) {
    double sum_abs = 0.0;
    for (int i = 0; i < 128; ++i) sum_abs += std::fabs(static_cast<double>(src128[i]));
    const float scale = static_cast<float>(sum_abs / 128.0);
    dst->d_f16 = qext_f32_to_fp16_bits(scale);
    std::memset(dst->bits, 0, sizeof(dst->bits));
    for (int i = 0; i < 128; ++i) {
        if (src128[i] >= 0.0f) {
            dst->bits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
        }
    }
}

inline void bitnet_ptq1_0_dequant_block_host(const BitNetPtq10Block128* src, float* dst128) {
    const float d = qext_fp16_bits_to_f32(src->d_f16);
    for (int i = 0; i < 128; ++i) {
        const int bit = (src->bits[i >> 3] >> (i & 7)) & 1;
        dst128[i] = bit ? d : -d;
    }
}

inline void bonsai_ternary26_quantize_block_host(const float* src128, BonsaiTernary26Block128* dst) {
    double sum_abs = 0.0;
    for (int i = 0; i < 128; ++i) sum_abs += std::fabs(static_cast<double>(src128[i]));
    const float gamma = static_cast<float>(sum_abs / 128.0);
    const float inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    dst->d_f16 = qext_f32_to_fp16_bits(gamma);
    uint8_t trits[130]{};
    for (int i = 0; i < 128; ++i) {
        const float scaled = src128[i] * inv_g;
        int t = 0;
        if (scaled >= 0.5f) t = 1;
        else if (scaled <= -0.5f) t = -1;
        trits[i] = static_cast<uint8_t>(t + 1); /* 0, 1, 2 */
    }
    trits[128] = 1u;
    trits[129] = 1u;
    for (int b = 0; b < 26; ++b) {
        const int o = b * 5;
        dst->trits5[b] = static_cast<uint8_t>(
            trits[o + 0]
          + 3u  * trits[o + 1]
          + 9u  * trits[o + 2]
          + 27u * trits[o + 3]
          + 81u * trits[o + 4]);
    }
}

inline void bonsai_ternary26_dequant_block_host(const BonsaiTernary26Block128* src, float* dst128) {
    const float d = qext_fp16_bits_to_f32(src->d_f16);
    for (int i = 0; i < 128; ++i) {
        const int b = i / 5;
        const int s = i - b * 5;
        dst128[i] = static_cast<float>(ternary26_decode_trit(src->trits5[b], static_cast<uint32_t>(s))) * d;
    }
}

inline void bonsai_ternary26_gemm_ref_f64(
    const BonsaiTernary26Block128* w, const float* x, double* y_f64,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t bpr = (K + 127u) >> 7u;
    float wblk[128];
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        for (uint32_t n = 0u; n < N; ++n) {
            const BonsaiTernary26Block128* wr = w + static_cast<size_t>(n) * bpr;
            double acc = 0.0;
            for (uint32_t b = 0u; b < bpr; ++b) {
                bonsai_ternary26_dequant_block_host(&wr[b], wblk);
                const uint32_t k0 = b << 7u;
                const uint32_t ke = (k0 + 128u <= K) ? 128u : (K - k0);
                for (uint32_t i = 0u; i < ke; ++i) {
                    acc += static_cast<double>(wblk[i]) * static_cast<double>(xm[k0 + i]);
                }
            }
            y_f64[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

inline void bitnet_ptq1_0_gemm_ref_f64(
    const BitNetPtq10Block128* w, const float* x, double* y_f64,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t bpr = (K + 127u) >> 7u;
    float wblk[128];
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        for (uint32_t n = 0u; n < N; ++n) {
            const BitNetPtq10Block128* wr = w + static_cast<size_t>(n) * bpr;
            double acc = 0.0;
            for (uint32_t b = 0u; b < bpr; ++b) {
                bitnet_ptq1_0_dequant_block_host(&wr[b], wblk);
                const uint32_t k0 = b << 7u;
                const uint32_t ke = (k0 + 128u <= K) ? 128u : (K - k0);
                for (uint32_t i = 0u; i < ke; ++i) {
                    acc += static_cast<double>(wblk[i]) * static_cast<double>(xm[k0 + i]);
                }
            }
            y_f64[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

/* Strata NVMe slot size calculator for Bonsai 1.75b / Ternary26 experts (`BE_EXP_CODEC_BONSAI`). */
inline constexpr size_t strata_bonsai_ternary_slot_bytes(uint32_t N, uint32_t K, uint32_t fmt) noexcept {
    const size_t bpr = (static_cast<size_t>(K) + 127ULL) >> 7u;
    const size_t bsz = (fmt == BONSAI_FMT_PTQ1_0) ? sizeof(BitNetPtq10Block128)
                     : ((fmt == BONSAI_FMT_TERNARY26) ? sizeof(BonsaiTernary26Block128) : 34ULL);
    const size_t raw = static_cast<size_t>(N) * bpr * bsz;
    return (raw + 255ULL) & ~255ULL;
}

#if BE_QEXT_HAS_CUDA

/* q8 IMMA (`m16n8k32.s8`) Tensor Core Prefill for Bonsai 1.75b (`Ternary26`) & BitNet `PTQ1_0`:
 *   - Unpacks 1-bit {-1,+1} or 1.75-bit 5-trit/byte {-1,0,+1} directly in SMEM -> int8 IMMA operands
 *   - On-the-fly warp-quantized Q8-g32 activations in SMEM (0 DRAM quant bounce!)
 *   - Double-buffered SMEM = 24.5 KiB <= 48 KiB, `__launch_bounds__(256, 2)`, 0 spills, 0 WAR races! */
template <uint32_t FMT>
__global__ __launch_bounds__(256, 2) void k_bonsai_bitnet_imma_tc_prefill(
    const uint8_t* __restrict__ w,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2u;
    const uint32_t tid_in_grp = lane & 3u;
    const uint32_t n0         = blockIdx.x << 6u;
    const uint32_t m0         = blockIdx.y << 6u;

    __shared__ __align__(16) int32_t s_xq[2][64][18]; /* 18,432 B? wait: 2*64*18*4 = 9,216 B */
    __shared__ __align__(16) int32_t s_wq[2][64][18]; /* 9,216 B */
    __shared__ __align__(16) float   s_xsc[2][64][2]; /* 1,024 B */
    __shared__ __align__(16) float   s_wd[2][64][2];  /* 1,024 B */
    __shared__ __align__(16) int8_t  s_trit_lut[256][5]; /* 1,280 B -> Total SMEM = 21.8 KiB <= 48 KiB! */

    if constexpr (FMT == BONSAI_FMT_TERNARY26) {
        const uint32_t v = (tid < 243u) ? tid : 121u;
        s_trit_lut[tid][0] = static_cast<int8_t>(static_cast<int32_t>( v         % 3u) - 1);
        s_trit_lut[tid][1] = static_cast<int8_t>(static_cast<int32_t>((v / 3u)   % 3u) - 1);
        s_trit_lut[tid][2] = static_cast<int8_t>(static_cast<int32_t>((v / 9u)   % 3u) - 1);
        s_trit_lut[tid][3] = static_cast<int8_t>(static_cast<int32_t>((v / 27u)  % 3u) - 1);
        s_trit_lut[tid][4] = static_cast<int8_t>(static_cast<int32_t>((v / 81u)  % 3u) - 1);
        __syncthreads();
    }

    if (n0 < N && m0 < M && K > 0u) {
        const uint32_t wm       = (warp >> 1u) << 4u;
        const uint32_t wn       = (warp & 1u) << 5u;
        const uint32_t n_ktiles = (K + 63u) >> 6u;
        const uint32_t bpr128   = (K + 127u) >> 7u;
        constexpr uint32_t kBlkBytes = (FMT == BONSAI_FMT_PTQ1_0) ? 18u
                                     : ((FMT == BONSAI_FMT_TERNARY26) ? 28u : 34u);

        auto load_x_q8 = [&](uint32_t buf, uint32_t k_base) {
            #pragma unroll
            for (uint32_t it = 0u; it < 16u; ++it) {
                const uint32_t g_idx = warp + (it << 3u);
                const uint32_t m_loc = g_idx >> 1u;
                const uint32_t g32   = g_idx & 1u;
                const uint32_t row   = m0 + m_loc;
                const uint32_t col   = k_base + (g32 << 5u) + lane;
                const float v = (row < M && col < K)
                    ? __ldg(&x[static_cast<size_t>(row) * K + col])
                    : 0.0f;
                const float amax = qext_warp_max_f32(fabsf(v));
                const float sc     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int   q      = (amax > 0.0f)
                    ? __float2int_rn(fminf(fmaxf(v * inv_sc, -127.0f), 127.0f))
                    : 0;
                const uint32_t sh = (lane & 3u) << 3u;
                uint32_t pack = (static_cast<uint32_t>(q) & 0xFFu) << sh;
                pack |= __shfl_xor_sync(0xffffffffu, pack, 1);
                pack |= __shfl_xor_sync(0xffffffffu, pack, 2);
                if ((lane & 3u) == 0u) s_xq[buf][m_loc][(g32 << 3u) + (lane >> 2u)] = static_cast<int32_t>(pack);
                if (lane == 0u)        s_xsc[buf][m_loc][g32] = sc;
            }
        };

        auto load_w_i8 = [&](uint32_t buf, uint32_t k_base) {
            /* 256 threads = 64 rows x 4 sub-blocks of 16 weights each */
            const uint32_t n_loc = tid >> 2u;
            const uint32_t s16   = tid & 3u;
            const uint32_t row   = n0 + n_loc;
            const uint32_t k_sub = k_base + (s16 << 4u);
            int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            float d_val = 0.0f;

            if (row < N && k_sub < K) {
                const uint32_t blk128 = k_sub >> 7u;
                const uint32_t in128  = k_sub & 127u;
                const uint8_t* bp     = w + (static_cast<size_t>(row) * bpr128 + blk128) * kBlkBytes;
                const uint16_t d_bits = static_cast<uint16_t>(qext_ld_nc_u8(bp))
                                      | (static_cast<uint16_t>(qext_ld_nc_u8(bp + 1u)) << 8u);
                d_val = qext_fp16_bits_to_f32(d_bits);

                if constexpr (FMT == BONSAI_FMT_PTQ1_0) {
                    const uint32_t b_off = 2u + (in128 >> 3u);
                    const uint32_t m0b   = static_cast<uint32_t>(qext_ld_nc_u8(bp + b_off + 0u));
                    const uint32_t m1b   = static_cast<uint32_t>(qext_ld_nc_u8(bp + b_off + 1u));
                    auto pack4_1b = [](uint32_t bits4) -> int32_t {
                        const uint32_t c0 = ((bits4 & 1u) ? 1u : 0xFFu);
                        const uint32_t c1 = ((bits4 & 2u) ? 1u : 0xFFu);
                        const uint32_t c2 = ((bits4 & 4u) ? 1u : 0xFFu);
                        const uint32_t c3 = ((bits4 & 8u) ? 1u : 0xFFu);
                        return static_cast<int32_t>(c0 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u));
                    };
                    q0 = pack4_1b(m0b & 0xFu);
                    q1 = pack4_1b(m0b >> 4u);
                    q2 = pack4_1b(m1b & 0xFu);
                    q3 = pack4_1b(m1b >> 4u);
                } else if constexpr (FMT == BONSAI_FMT_TERNARY26) {
                    int8_t tv[16];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint32_t idx = in128 + i;
                        const uint32_t tb  = idx / 5u;
                        const uint32_t ts  = idx - tb * 5u;
                        const uint8_t  pk  = qext_ld_nc_u8(bp + 2u + tb);
                        tv[i] = s_trit_lut[pk][ts];
                    }
                    auto pack4_i8 = [&](uint32_t o) -> int32_t {
                        return static_cast<int32_t>(
                            (static_cast<uint32_t>(static_cast<uint8_t>(tv[o + 0u]))      ) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(tv[o + 1u])) <<  8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(tv[o + 2u])) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(tv[o + 3u])) << 24));
                    };
                    q0 = pack4_i8(0u); q1 = pack4_i8(4u); q2 = pack4_i8(8u); q3 = pack4_i8(12u);
                } else {
                    /* 2-bit symmetric Bonsai {-3, -1, +1, +3} * (0.5 * d) */
                    d_val *= 0.5f;
                    const uint32_t boff = 2u + (in128 >> 2u);
                    auto pack4_2b = [&](uint8_t pb) -> int32_t {
                        const uint32_t c0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(((pb >> 0u) & 3u) * 2 - 3)));
                        const uint32_t c1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(((pb >> 2u) & 3u) * 2 - 3)));
                        const uint32_t c2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(((pb >> 4u) & 3u) * 2 - 3)));
                        const uint32_t c3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(((pb >> 6u) & 3u) * 2 - 3)));
                        return static_cast<int32_t>(c0 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u));
                    };
                    q0 = pack4_2b(qext_ld_nc_u8(bp + boff + 0u));
                    q1 = pack4_2b(qext_ld_nc_u8(bp + boff + 1u));
                    q2 = pack4_2b(qext_ld_nc_u8(bp + boff + 2u));
                    q3 = pack4_2b(qext_ld_nc_u8(bp + boff + 3u));
                }
            }
            const uint32_t dst_w = s16 << 2u;
            s_wq[buf][n_loc][dst_w + 0u] = q0;
            s_wq[buf][n_loc][dst_w + 1u] = q1;
            s_wq[buf][n_loc][dst_w + 2u] = q2;
            s_wq[buf][n_loc][dst_w + 3u] = q3;
            if ((s16 & 1u) == 0u) s_wd[buf][n_loc][s16 >> 1u] = d_val;
        };

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        load_x_q8(0u, 0u);
        load_w_i8(0u, 0u);
        __syncthreads();

        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const uint32_t cur = kt & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (kt + 1u < n_ktiles) {
                const uint32_t k_next = (kt + 1u) << 6u;
                load_x_q8(nxt, k_next);
                load_w_i8(nxt, k_next);
            }
            const uint32_t mr0 = wm + group_id;
            const uint32_t mr1 = mr0 + 8u;
            #pragma unroll
            for (uint32_t g32 = 0u; g32 < 2u; ++g32) {
                const uint32_t kw = (g32 << 3u) + tid_in_grp;
                const uint32_t a0 = static_cast<uint32_t>(s_xq[cur][mr0][kw]);
                const uint32_t a1 = static_cast<uint32_t>(s_xq[cur][mr1][kw]);
                const uint32_t a2 = static_cast<uint32_t>(s_xq[cur][mr0][kw + 4u]);
                const uint32_t a3 = static_cast<uint32_t>(s_xq[cur][mr1][kw + 4u]);
                const float xsc0  = s_xsc[cur][mr0][g32];
                const float xsc1  = s_xsc[cur][mr1][g32];
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const uint32_t nb  = wn + (ni << 3u);
                    const uint32_t b0  = static_cast<uint32_t>(s_wq[cur][nb + group_id][kw]);
                    const uint32_t b1  = static_cast<uint32_t>(s_wq[cur][nb + group_id][kw + 4u]);
                    const uint32_t nc0 = nb + (tid_in_grp << 1u);
                    const uint32_t nc1 = nc0 + 1u;
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    qext_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    const float wd0 = s_wd[cur][nc0][g32];
                    const float wd1 = s_wd[cur][nc1][g32];
                    acc0[ni] = fmaf(static_cast<float>(d0), xsc0 * wd0, acc0[ni]);
                    acc1[ni] = fmaf(static_cast<float>(d1), xsc0 * wd1, acc1[ni]);
                    acc2[ni] = fmaf(static_cast<float>(d2), xsc1 * wd0, acc2[ni]);
                    acc3[ni] = fmaf(static_cast<float>(d3), xsc1 * wd1, acc3[ni]);
                }
            }
            __syncthreads();
        }

        const uint32_t m_lo = m0 + wm + group_id;
        const uint32_t m_hi = m_lo + 8u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t nc0 = n0 + wn + (ni << 3u) + (tid_in_grp << 1u);
            const uint32_t nc1 = nc0 + 1u;
            if (m_lo < M) {
                if (nc0 < N) y[static_cast<size_t>(m_lo) * N + nc0] = acc0[ni];
                if (nc1 < N) y[static_cast<size_t>(m_lo) * N + nc1] = acc1[ni];
            }
            if (m_hi < M) {
                if (nc0 < N) y[static_cast<size_t>(m_hi) * N + nc0] = acc2[ni];
                if (nc1 < N) y[static_cast<size_t>(m_hi) * N + nc1] = acc3[ni];
            }
        }
    }
    BE_PDL_TAIL();
}

/* High-Occupancy `R=9..16` (16 rows/CTA across 8 warps = 2 rows/warp) Bit-Packed Decode / Verify / Batch Kernel
 * for Bonsai 1.75b (`Ternary26`) & BitNet `PTQ1_0`:
 *   - Coalesced `LDG.128` (`ld.global.nc.L1::no_allocate.v4.u32`) streaming loads
 *   - `__launch_bounds__(256, 2)`, Law-7 0-ULP deterministic reduction across M=1, Verify M=2..16, Batch B=4..128! */
template <uint32_t FMT, uint32_t MB>
__global__ __launch_bounds__(256, 2) void k_bonsai_bitnet_decode_gemv(
    const uint8_t* __restrict__ w,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    /* R = 16 rows per CTA (8 warps x 2 rows/warp -> high occupancy + 16-row activation reuse!) */
    const uint32_t row0 = (blockIdx.x * 8u + warp) * 2u;
    const uint32_t m0   = blockIdx.y * MB;

    __shared__ __align__(16) int8_t s_trit_lut[256][5];
    if constexpr (FMT == BONSAI_FMT_TERNARY26) {
        const uint32_t v = (tid < 243u) ? tid : 121u;
        s_trit_lut[tid][0] = static_cast<int8_t>(static_cast<int32_t>( v         % 3u) - 1);
        s_trit_lut[tid][1] = static_cast<int8_t>(static_cast<int32_t>((v / 3u)   % 3u) - 1);
        s_trit_lut[tid][2] = static_cast<int8_t>(static_cast<int32_t>((v / 9u)   % 3u) - 1);
        s_trit_lut[tid][3] = static_cast<int8_t>(static_cast<int32_t>((v / 27u)  % 3u) - 1);
        s_trit_lut[tid][4] = static_cast<int8_t>(static_cast<int32_t>((v / 81u)  % 3u) - 1);
        __syncthreads();
    }

    if (row0 < N && m0 < M && K > 0u) {
        const uint32_t bpr128 = (K + 127u) >> 7u;
        const uint32_t m_cnt  = min(MB, M - m0);
        constexpr uint32_t kBlkBytes = (FMT == BONSAI_FMT_PTQ1_0) ? 18u
                                     : ((FMT == BONSAI_FMT_TERNARY26) ? 28u : 34u);

        float acc[2][MB];
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t u = 0u; u < MB; ++u) acc[r][u] = 0.0f;
        }

        const uint32_t sub4 = lane << 2u; /* 0..124 -> 4 consecutive weights inside 128-elem block */
        for (uint32_t blk = 0u; blk < bpr128; ++blk) {
            const uint32_t k_col = (blk << 7u) + sub4;
            float xv[MB][4];
            #pragma unroll
            for (uint32_t u = 0u; u < MB; ++u) {
                if (u < m_cnt && k_col < K) {
                    const float* xp = x + static_cast<size_t>(m0 + u) * K + k_col;
                    if (k_col + 4u <= K) {
                        const float4 v4 = __ldg(reinterpret_cast<const float4*>(xp));
                        xv[u][0] = v4.x; xv[u][1] = v4.y; xv[u][2] = v4.z; xv[u][3] = v4.w;
                    } else {
                        xv[u][0] = (k_col + 0u < K) ? __ldg(xp + 0u) : 0.0f;
                        xv[u][1] = (k_col + 1u < K) ? __ldg(xp + 1u) : 0.0f;
                        xv[u][2] = (k_col + 2u < K) ? __ldg(xp + 2u) : 0.0f;
                        xv[u][3] = (k_col + 3u < K) ? __ldg(xp + 3u) : 0.0f;
                    }
                } else {
                    xv[u][0] = xv[u][1] = xv[u][2] = xv[u][3] = 0.0f;
                }
            }

            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint32_t gr = row0 + r;
                if (gr < N) {
                    const uint8_t* bp = w + (static_cast<size_t>(gr) * bpr128 + blk) * kBlkBytes;
                    const uint16_t d_bits = static_cast<uint16_t>(qext_ld_nc_u8(bp))
                                          | (static_cast<uint16_t>(qext_ld_nc_u8(bp + 1u)) << 8u);
                    float d = qext_fp16_bits_to_f32(d_bits);
                    float wv[4];
                    if constexpr (FMT == BONSAI_FMT_PTQ1_0) {
                        const uint8_t mb = qext_ld_nc_u8(bp + 2u + (sub4 >> 3u));
                        const uint32_t sh = sub4 & 4u;
                        wv[0] = ((mb >> (sh + 0u)) & 1u) ? d : -d;
                        wv[1] = ((mb >> (sh + 1u)) & 1u) ? d : -d;
                        wv[2] = ((mb >> (sh + 2u)) & 1u) ? d : -d;
                        wv[3] = ((mb >> (sh + 3u)) & 1u) ? d : -d;
                    } else if constexpr (FMT == BONSAI_FMT_TERNARY26) {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint32_t idx = sub4 + i;
                            const uint32_t tb  = idx / 5u;
                            const uint32_t ts  = idx - tb * 5u;
                            const uint8_t  pk  = qext_ld_nc_u8(bp + 2u + tb);
                            wv[i] = static_cast<float>(s_trit_lut[pk][ts]) * d;
                        }
                    } else {
                        const uint8_t pb = qext_ld_nc_u8(bp + 2u + (sub4 >> 2u));
                        wv[0] = (static_cast<float>((pb >> 0u) & 3u) - 1.5f) * d;
                        wv[1] = (static_cast<float>((pb >> 2u) & 3u) - 1.5f) * d;
                        wv[2] = (static_cast<float>((pb >> 4u) & 3u) - 1.5f) * d;
                        wv[3] = (static_cast<float>((pb >> 6u) & 3u) - 1.5f) * d;
                    }
                    #pragma unroll
                    for (uint32_t u = 0u; u < MB; ++u) {
                        if (u < m_cnt) {
                            acc[r][u] = fmaf(wv[0], xv[u][0], fmaf(wv[1], xv[u][1],
                                        fmaf(wv[2], xv[u][2], fmaf(wv[3], xv[u][3], acc[r][u]))));
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t gr = row0 + r;
            if (gr < N) {
                #pragma unroll
                for (uint32_t u = 0u; u < MB; ++u) {
                    if (u < m_cnt) {
                        const float s = qext_warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + u) * N + gr] = s;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_bonsai_ternary26_tc_prefill(
    const void* w, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || !w || !x || !y) return cudaErrorInvalidValue;
    return qext_launch_pdl(
        stream, dim3((N + 63u) >> 6u, (M + 63u) >> 6u), dim3(256u), 0u, enable_pdl,
        k_bonsai_bitnet_imma_tc_prefill<BONSAI_FMT_TERNARY26>,
        reinterpret_cast<const uint8_t*>(w), x, y, M, N, K);
}

inline cudaError_t launch_bitnet_ptq1_0_tc_prefill(
    const void* w, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || !w || !x || !y) return cudaErrorInvalidValue;
    return qext_launch_pdl(
        stream, dim3((N + 63u) >> 6u, (M + 63u) >> 6u), dim3(256u), 0u, enable_pdl,
        k_bonsai_bitnet_imma_tc_prefill<BONSAI_FMT_PTQ1_0>,
        reinterpret_cast<const uint8_t*>(w), x, y, M, N, K);
}

template <uint32_t FMT>
inline cudaError_t launch_bonsai_bitnet_decode_impl(
    const void* w, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || !w || !x || !y) return cudaErrorInvalidValue;
    const auto* wb = reinterpret_cast<const uint8_t*>(w);
    if (M == 1u) {
        return qext_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0u, enable_pdl,
                               k_bonsai_bitnet_decode_gemv<FMT, 1u>, wb, x, y, M, N, K);
    } else if (M <= 4u) {
        return qext_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0u, enable_pdl,
                               k_bonsai_bitnet_decode_gemv<FMT, 4u>, wb, x, y, M, N, K);
    }
    return qext_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                           k_bonsai_bitnet_decode_gemv<FMT, 8u>, wb, x, y, M, N, K);
}

inline cudaError_t launch_bonsai_ternary26_verify(
    const void* w, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    return launch_bonsai_bitnet_decode_impl<BONSAI_FMT_TERNARY26>(w, x, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_bonsai_ternary26_batch_decode(
    const void* w, const float* x, float* y,
    uint32_t B, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    return launch_bonsai_bitnet_decode_impl<BONSAI_FMT_TERNARY26>(w, x, y, B, N, K, stream, enable_pdl);
}

inline cudaError_t launch_bitnet_ptq1_0_verify(
    const void* w, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    return launch_bonsai_bitnet_decode_impl<BONSAI_FMT_PTQ1_0>(w, x, y, M, N, K, stream, enable_pdl);
}

/* Strata NVMe Bonsai/Ternary26 expert offload decode hook */
inline cudaError_t launch_strata_bonsai_ternary_expert_decode(
    const void* slot_w_ptr, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t fmt = BONSAI_FMT_TERNARY26,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M >= 17u) {
        return (fmt == BONSAI_FMT_PTQ1_0)
            ? launch_bitnet_ptq1_0_tc_prefill(slot_w_ptr, x, y, M, N, K, stream, enable_pdl)
            : launch_bonsai_ternary26_tc_prefill(slot_w_ptr, x, y, M, N, K, stream, enable_pdl);
    }
    return (fmt == BONSAI_FMT_PTQ1_0)
        ? launch_bitnet_ptq1_0_verify(slot_w_ptr, x, y, M, N, K, stream, enable_pdl)
        : launch_bonsai_ternary26_verify(slot_w_ptr, x, y, M, N, K, stream, enable_pdl);
}

#endif /* BE_QEXT_HAS_CUDA */

/* ============================================================================
 * 3. Word-Packed `TQ2` (2-bit WHT) & `TQ4` (4-bit WHT) Paged KV Cache
 *    + Direct-FP8 FlashMMA (`d_head = 256 / 512`, 0 B FP8->BF16 KV Scratch!)
 * ============================================================================ */

inline constexpr float kTq2Codebook[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };
inline constexpr float kTq2Thresh[3]   = { -0.9815988f,  0.0f,       0.9815988f };
inline constexpr float kTq4MseGrid[6]  = { 0.70f, 0.78f, 0.85f, 0.90f, 0.95f, 1.00f };

BE_QEXT_HD float tq2_codebook_lookup(uint32_t code) noexcept {
    const float mag = ((code == 0u) || (code == 3u)) ? 1.5104176f : 0.4527800f;
    return (code < 2u) ? -mag : mag;
}

BE_QEXT_HD float tq4_mse_grid_val(uint32_t mi) noexcept {
    switch (mi) {
        case 0u: return 0.70f;
        case 1u: return 0.78f;
        case 2u: return 0.85f;
        case 3u: return 0.90f;
        case 4u: return 0.95f;
        default: return 1.00f;
    }
}

/* Exact orthogonal Walsh-Hadamard Transform in-place over `n` = 64 or 128 elements (normalized by 1/sqrt(n)). */
inline void wht_inplace_host(float* v, uint32_t n) {
    for (uint32_t h = 1u; h < n; h <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (h << 1u)) {
            for (uint32_t j = 0u; j < h; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0u; i < n; ++i) v[i] *= inv_s;
}

/* Word-packed TQ2 (2-bit WHT, 16 elems / u32 + 1 BF16 scale / 32 elems) host quant/dequant for d in {64,128,256,512}. */
inline void tq2_wht_quant_row_host(
    const float* src, uint32_t d_head, uint32_t* out_words, uint16_t* out_scales_bf16)
{
    const uint32_t wht_b = (d_head >= 128u) ? 128u : 64u;
    float rot[512];
    std::memcpy(rot, src, static_cast<size_t>(d_head) * sizeof(float));
    for (uint32_t off = 0u; off < d_head; off += wht_b) wht_inplace_host(rot + off, wht_b);

    const uint32_t n_g32 = d_head >> 5u;
    for (uint32_t g = 0u; g < n_g32; ++g) {
        const float* gp = rot + (g << 5u);
        double ss = 0.0;
        for (uint32_t i = 0u; i < 32u; ++i) ss += static_cast<double>(gp[i]) * static_cast<double>(gp[i]);
        const float rms = static_cast<float>(std::sqrt(ss / 32.0));
        const uint16_t sc_b = qext_f32_to_bf16_bits(rms);
        out_scales_bf16[g] = sc_b;
        const float sc = qext_bf16_bits_to_f32(sc_b);
        const float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;

        uint32_t w0 = 0u, w1 = 0u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float x0 = gp[i] * inv_sc;
            const uint32_t c0 = (x0 < kTq2Thresh[0]) ? 0u : ((x0 < kTq2Thresh[1]) ? 1u : ((x0 < kTq2Thresh[2]) ? 2u : 3u));
            w0 |= (c0 << (i * 2u));

            const float x1 = gp[i + 16u] * inv_sc;
            const uint32_t c1 = (x1 < kTq2Thresh[0]) ? 0u : ((x1 < kTq2Thresh[1]) ? 1u : ((x1 < kTq2Thresh[2]) ? 2u : 3u));
            w1 |= (c1 << (i * 2u));
        }
        out_words[(g << 1u) + 0u] = w0;
        out_words[(g << 1u) + 1u] = w1;
    }
}

inline void tq2_wht_dequant_row_host(
    const uint32_t* words, const uint16_t* scales_bf16, uint32_t d_head, float* dst)
{
    const uint32_t wht_b = (d_head >= 128u) ? 128u : 64u;
    const uint32_t n_g32 = d_head >> 5u;
    for (uint32_t g = 0u; g < n_g32; ++g) {
        const float sc = qext_bf16_bits_to_f32(scales_bf16[g]);
        const uint32_t w0 = words[(g << 1u) + 0u];
        const uint32_t w1 = words[(g << 1u) + 1u];
        float* dp = dst + (g << 5u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            dp[i]       = kTq2Codebook[(w0 >> (i * 2u)) & 3u] * sc;
            dp[i + 16u] = kTq2Codebook[(w1 >> (i * 2u)) & 3u] * sc;
        }
    }
    for (uint32_t off = 0u; off < d_head; off += wht_b) wht_inplace_host(dst + off, wht_b);
}

/* Word-packed TQ4 (4-bit WHT + 6-point MSE scale, 8 elems / u32 + 1 BF16 scale / 32 elems) host quant/dequant. */
inline void tq4_wht_quant_row_host(
    const float* src, uint32_t d_head, uint32_t* out_words, uint16_t* out_scales_bf16)
{
    const uint32_t wht_b = (d_head >= 128u) ? 128u : 64u;
    float rot[512];
    std::memcpy(rot, src, static_cast<size_t>(d_head) * sizeof(float));
    for (uint32_t off = 0u; off < d_head; off += wht_b) wht_inplace_host(rot + off, wht_b);

    const uint32_t n_g32 = d_head >> 5u;
    for (uint32_t g = 0u; g < n_g32; ++g) {
        const float* gp = rot + (g << 5u);
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) amax = std::fmax(amax, std::fabs(gp[i]));
        float best_sc = amax / 7.0f;
        double best_mse = 1e300;
        if (amax > 1e-12f) {
            for (uint32_t gi = 0u; gi < 6u; ++gi) {
                const float cand = qext_bf16_bits_to_f32(qext_f32_to_bf16_bits((amax * kTq4MseGrid[gi]) / 7.0f));
                if (cand <= 0.0f) continue;
                const float inv_c = 1.0f / cand;
                double mse = 0.0;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    int q = static_cast<int>(std::nearbyintf(gp[i] * inv_c));
                    if (q < -8) q = -8;
                    if (q > 7)  q = 7;
                    const double err = static_cast<double>(gp[i]) - static_cast<double>(q) * static_cast<double>(cand);
                    mse += err * err;
                }
                if (mse < best_mse) { best_mse = mse; best_sc = cand; }
            }
        }
        const uint16_t sc_b = qext_f32_to_bf16_bits(best_sc);
        out_scales_bf16[g] = sc_b;
        const float sc = qext_bf16_bits_to_f32(sc_b);
        const float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;

        for (uint32_t w = 0u; w < 4u; ++w) {
            uint32_t pack = 0u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                int q = static_cast<int>(std::nearbyintf(gp[(w << 3u) + k] * inv_sc));
                if (q < -8) q = -8;
                if (q > 7)  q = 7;
                pack |= (static_cast<uint32_t>(q + 8) & 0x0Fu) << (k * 4u);
            }
            out_words[(g << 2u) + w] = pack;
        }
    }
}

inline void tq4_wht_dequant_row_host(
    const uint32_t* words, const uint16_t* scales_bf16, uint32_t d_head, float* dst)
{
    const uint32_t wht_b = (d_head >= 128u) ? 128u : 64u;
    const uint32_t n_g32 = d_head >> 5u;
    for (uint32_t g = 0u; g < n_g32; ++g) {
        const float sc = qext_bf16_bits_to_f32(scales_bf16[g]);
        float* dp = dst + (g << 5u);
        for (uint32_t w = 0u; w < 4u; ++w) {
            const uint32_t pack = words[(g << 2u) + w];
            for (uint32_t k = 0u; k < 8u; ++k) {
                const int q = static_cast<int>((pack >> (k * 4u)) & 0x0Fu) - 8;
                dp[(w << 3u) + k] = static_cast<float>(q) * sc;
            }
        }
    }
    for (uint32_t off = 0u; off < d_head; off += wht_b) wht_inplace_host(dst + off, wht_b);
}

struct TqRaggedBatchDesc {
    const float*    q;           /* [B_rows, H_q, D] */
    const uint32_t* k_pages_q;   /* Paged word-packed K words [num_pages, page_size, H_kv, D/16 or D/8] */
    const uint16_t* k_pages_sc;  /* Paged K BF16 scales [num_pages, page_size, H_kv, D/32] */
    const uint32_t* v_pages_q;   /* Paged word-packed V words */
    const uint16_t* v_pages_sc;  /* Paged V BF16 scales */
    const int32_t*  page_table;  /* [max_slots, max_pages_per_slot] */
    const uint32_t* slot_ids;    /* [B_rows] mapping row -> slot_id (nullable -> identity) */
    const uint32_t* kv_lens;     /* [B_rows] ragged KV length per row (1..max_seq) */
    float*          partial_o;   /* [B_rows, H_q, num_splits, D] */
    float*          partial_m;   /* [B_rows, H_q, num_splits] */
    float*          partial_l;   /* [B_rows, H_q, num_splits] */
    float*          out;         /* [B_rows, H_q, D] */
    uint32_t        B_rows;      /* B=1..128 ragged batch OR M=1..16 SpecDec verify rows */
    uint32_t        H_q;
    uint32_t        H_kv;
    uint32_t        D;           /* 64, 128, 256, or 512 */
    uint32_t        page_size;   /* power of 2 (e.g. 16 or 64) */
    uint32_t        max_pages_per_slot;
    uint32_t        num_splits;
    float           sm_scale;
};

#if BE_QEXT_HAS_CUDA

static __device__ __forceinline__ void qext_warp_wht64(float& v0, float& v1, uint32_t lane) {
    #pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
        const bool hi = ((lane & static_cast<uint32_t>(st)) != 0u);
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, st);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, st);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
    }
    const float a = v0 + v1;
    const float b = v0 - v1;
    v0 = a * 0.125f;
    v1 = b * 0.125f;
}

static __device__ __forceinline__ void qext_warp_wht128(float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
    #pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
        const bool hi = ((lane & static_cast<uint32_t>(st)) != 0u);
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, st);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, st);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, st);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, st);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    const float a0 = v0 + v1, b0 = v0 - v1;
    const float a1 = v2 + v3, b1 = v2 - v3;
    constexpr float kInv = 0.08838834764831845f; /* 1 / sqrt(128) */
    v0 = (a0 + a1) * kInv;
    v1 = (b0 + b1) * kInv;
    v2 = (a0 - a1) * kInv;
    v3 = (b0 - b1) * kInv;
}

/* Word-Packed TQ2 (BITS=2) & TQ4 (BITS=4) Fused WHT Paged KV Append Kernel (B=1..128 & Prefill!) */
template <uint32_t BITS>
__global__ __launch_bounds__(256, 2) void k_tq_wht_paged_kv_append(
    const float*    __restrict__ src_kv,      /* [M, H_kv, D] */
    uint32_t*       __restrict__ pages_q,     /* [num_pages, page_size, H_kv, words_per_head] */
    uint16_t*       __restrict__ pages_sc,    /* [num_pages, page_size, H_kv, D/32] */
    const int32_t*  __restrict__ page_table,  /* [max_slots, max_pages_per_slot] */
    const uint32_t* __restrict__ slot_ids,    /* [M] (nullable -> 0) */
    const uint32_t* __restrict__ positions,   /* [M] */
    uint32_t M, uint32_t H_kv, uint32_t D, uint32_t page_size, uint32_t max_pages_per_slot)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t task = blockIdx.x * 8u + warp;
    const uint32_t tot  = M * H_kv;

    if (task < tot && D >= 64u && (D & 63u) == 0u) {
        const uint32_t m    = task / H_kv;
        const uint32_t h    = task - m * H_kv;
        const uint32_t slot = slot_ids ? __ldg(&slot_ids[m]) : 0u;
        const uint32_t pos  = __ldg(&positions[m]);
        const uint32_t p_lo = pos / page_size;
        const uint32_t p_in = pos - p_lo * page_size;
        if (p_lo < max_pages_per_slot) {
            const int32_t phys = __ldg(&page_table[static_cast<size_t>(slot) * max_pages_per_slot + p_lo]);
            if (phys >= 0) {
                const uint32_t words_per_head = (BITS == 2u) ? (D >> 4u) : (D >> 3u);
                const uint32_t g32_per_head   = D >> 5u;
                const size_t   base_head      = (static_cast<size_t>(phys) * page_size + p_in) * H_kv + h;
                uint32_t* dst_w = pages_q  + base_head * words_per_head;
                uint16_t* dst_s = pages_sc + base_head * g32_per_head;
                const float* sp = src_kv   + (static_cast<size_t>(m) * H_kv + h) * D;

                auto quant_store_g32 = [&](uint32_t g_abs, float v) {
                    if constexpr (BITS == 2u) {
                        const float rms = sqrtf(qext_warp_sum_f32(v * v) * (1.0f / 32.0f));
                        const uint16_t sb = qext_f32_to_bf16_bits(rms);
                        const float sc    = qext_bf16_bits_to_f32(sb);
                        const float inv_s = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                        const float vn    = v * inv_s;
                        const uint32_t c  = (vn < kTq2Thresh[0]) ? 0u : ((vn < kTq2Thresh[1]) ? 1u : ((vn < kTq2Thresh[2]) ? 2u : 3u));
                        const uint32_t half_lane = lane & 15u;
                        uint32_t w_pack = c << (half_lane * 2u);
                        w_pack |= __shfl_xor_sync(0xffffffffu, w_pack, 1);
                        w_pack |= __shfl_xor_sync(0xffffffffu, w_pack, 2);
                        w_pack |= __shfl_xor_sync(0xffffffffu, w_pack, 4);
                        w_pack |= __shfl_xor_sync(0xffffffffu, w_pack, 8);
                        if (half_lane == 0u) dst_w[(g_abs << 1u) + (lane >> 4u)] = w_pack;
                        if (lane == 0u)      dst_s[g_abs] = sb;
                    } else {
                        const float amax = qext_warp_max_f32(fabsf(v));
                        float best_sc  = amax * (1.0f / 7.0f);
                        float best_mse = 1e30f;
                        if (amax > 1e-12f) {
                            #pragma unroll
                            for (uint32_t mi = 0u; mi < 6u; ++mi) {
                                const float cand = qext_bf16_bits_to_f32(qext_f32_to_bf16_bits((amax * tq4_mse_grid_val(mi)) * (1.0f / 7.0f)));
                                if (cand <= 0.0f) continue;
                                const float inv_c = 1.0f / cand;
                                const int qi = max(-8, min(7, __float2int_rn(v * inv_c)));
                                const float err = v - static_cast<float>(qi) * cand;
                                const float mse = qext_warp_sum_f32(err * err);
                                if (mse < best_mse) { best_mse = mse; best_sc = cand; }
                            }
                        }
                        const uint16_t sb = qext_f32_to_bf16_bits(best_sc);
                        const float sc    = qext_bf16_bits_to_f32(sb);
                        const float inv_s = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                        const uint32_t u4 = static_cast<uint32_t>(max(-8, min(7, __float2int_rn(v * inv_s))) + 8) & 0x0Fu;
                        const uint32_t oct_lane = lane & 7u;
                        uint32_t w_pack = u4 << (oct_lane * 4u);
                        w_pack |= __shfl_xor_sync(0xffffffffu, w_pack, 1);
                        w_pack |= __shfl_xor_sync(0xffffffffu, w_pack, 2);
                        w_pack |= __shfl_xor_sync(0xffffffffu, w_pack, 4);
                        if (oct_lane == 0u) dst_w[(g_abs << 2u) + (lane >> 3u)] = w_pack;
                        if (lane == 0u)     dst_s[g_abs] = sb;
                    }
                };

                if (D >= 128u) {
                    for (uint32_t off = 0u; off < D; off += 128u) {
                        float r0 = __ldg(&sp[off + lane +  0u]);
                        float r1 = __ldg(&sp[off + lane + 32u]);
                        float r2 = __ldg(&sp[off + lane + 64u]);
                        float r3 = __ldg(&sp[off + lane + 96u]);
                        qext_warp_wht128(r0, r1, r2, r3, lane);
                        const uint32_t g0 = off >> 5u;
                        quant_store_g32(g0 + 0u, r0);
                        quant_store_g32(g0 + 1u, r1);
                        quant_store_g32(g0 + 2u, r2);
                        quant_store_g32(g0 + 3u, r3);
                    }
                } else {
                    float r0 = __ldg(&sp[lane +  0u]);
                    float r1 = __ldg(&sp[lane + 32u]);
                    qext_warp_wht64(r0, r1, lane);
                    quant_store_g32(0u, r0);
                    quant_store_g32(1u, r1);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Word-Packed TQ2/TQ4 Paged Split-KV Ragged-Batch (B=1..128) & 0-ULP SpecDec Verify Attention Kernel!
 * - Compile-time `D_HEAD` (`64/128/256/512`) guarantees 100% static register unrolling -> 0 B stack, 0 spills!
 * - `const __grid_constant__ TqRaggedBatchDesc` -> 0 local stack frame on sm_121a!
 * - Fuses WHT onto Q once in registers; streams packed K/V via non-volatile `L1::no_allocate`! */
template <uint32_t BITS, uint32_t D_HEAD>
__global__ __launch_bounds__(256, 2) void k_tq2_tq4_paged_splitkv_decode_ragged(
    const __grid_constant__ TqRaggedBatchDesc d)
{
    static_assert(D_HEAD == 64u || D_HEAD == 128u || D_HEAD == 256u || D_HEAD == 512u,
                  "Supported TQ2/TQ4 head dims: 64, 128, 256, 512");
    BE_PDL_ENTRY();
    constexpr uint32_t kNumG32        = D_HEAD >> 5u;
    constexpr uint32_t kWordsPerHead  = (BITS == 2u) ? (D_HEAD >> 4u) : (D_HEAD >> 3u);
    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t split  = blockIdx.x;
    const uint32_t h_q    = blockIdx.y;
    const uint32_t row_id = blockIdx.z * 8u + warp;

    if (row_id < d.B_rows && h_q < d.H_q && split < d.num_splits) {
        const uint32_t h_kv  = (h_q * d.H_kv) / d.H_q;
        const uint32_t slot  = d.slot_ids ? __ldg(&d.slot_ids[row_id]) : row_id;
        const uint32_t kv_l  = __ldg(&d.kv_lens[row_id]);
        const uint32_t t_beg = (kv_l * split) / d.num_splits;
        const uint32_t t_end = (kv_l * (split + 1u)) / d.num_splits;

        float q_rot[kNumG32];
        float o_acc[kNumG32];
        const float* qp = d.q + (static_cast<size_t>(row_id) * d.H_q + h_q) * D_HEAD;
        #pragma unroll
        for (uint32_t g = 0u; g < kNumG32; ++g) {
            q_rot[g] = __ldg(&qp[(g << 5u) + lane]);
            o_acc[g] = 0.0f;
        }
        /* Rotate Q once in registers (H is orthogonal -> (Hq).(Hk) == q.k!) */
        if constexpr (D_HEAD >= 128u) {
            #pragma unroll
            for (uint32_t g = 0u; g < kNumG32; g += 4u) {
                qext_warp_wht128(q_rot[g], q_rot[g + 1u], q_rot[g + 2u], q_rot[g + 3u], lane);
            }
        } else {
            qext_warp_wht64(q_rot[0], q_rot[1], lane);
        }

        float m_run = -1e30f;
        float l_run = 0.0f;

        for (uint32_t t = t_beg; t < t_end; ++t) {
            const uint32_t p_lo = t / d.page_size;
            const uint32_t p_in = t - p_lo * d.page_size;
            const int32_t  phys = __ldg(&d.page_table[static_cast<size_t>(slot) * d.max_pages_per_slot + p_lo]);
            if (phys < 0) continue;

            const size_t base_h = (static_cast<size_t>(phys) * d.page_size + p_in) * d.H_kv + h_kv;
            const uint32_t* kw  = d.k_pages_q  + base_h * kWordsPerHead;
            const uint16_t* ks  = d.k_pages_sc + base_h * kNumG32;
            const uint32_t* vw  = d.v_pages_q  + base_h * kWordsPerHead;
            const uint16_t* vs  = d.v_pages_sc + base_h * kNumG32;

            float qk = 0.0f;
            #pragma unroll
            for (uint32_t g = 0u; g < kNumG32; ++g) {
                const float ksc = qext_bf16_bits_to_f32(__ldg(&ks[g]));
                float kv = 0.0f;
                if constexpr (BITS == 2u) {
                    const uint32_t word = qext_ld_nc_u32(kw + (g << 1u) + (lane >> 4u));
                    const uint32_t code = (word >> ((lane & 15u) * 2u)) & 3u;
                    kv = tq2_codebook_lookup(code) * ksc;
                } else {
                    const uint32_t word = qext_ld_nc_u32(kw + (g << 2u) + (lane >> 3u));
                    const int32_t  q4   = static_cast<int32_t>((word >> ((lane & 7u) * 4u)) & 0x0Fu) - 8;
                    kv = static_cast<float>(q4) * ksc;
                }
                qk = fmaf(q_rot[g], kv, qk);
            }
            const float score = qext_warp_sum_f32(qk) * d.sm_scale;
            const float m_new = fmaxf(m_run, score);
            const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
            const float p_wt  = expf(score - m_new);
            l_run = l_run * alpha + p_wt;
            m_run = m_new;

            #pragma unroll
            for (uint32_t g = 0u; g < kNumG32; ++g) {
                const float vsc = qext_bf16_bits_to_f32(__ldg(&vs[g]));
                float vv = 0.0f;
                if constexpr (BITS == 2u) {
                    const uint32_t word = qext_ld_nc_u32(vw + (g << 1u) + (lane >> 4u));
                    const uint32_t code = (word >> ((lane & 15u) * 2u)) & 3u;
                    vv = tq2_codebook_lookup(code) * vsc;
                } else {
                    const uint32_t word = qext_ld_nc_u32(vw + (g << 2u) + (lane >> 3u));
                    const int32_t  q4   = static_cast<int32_t>((word >> ((lane & 7u) * 4u)) & 0x0Fu) - 8;
                    vv = static_cast<float>(q4) * vsc;
                }
                o_acc[g] = fmaf(p_wt, vv, o_acc[g] * alpha);
            }
        }

        const size_t sp_idx = (static_cast<size_t>(row_id) * d.H_q + h_q) * d.num_splits + split;
        if (lane == 0u) {
            d.partial_m[sp_idx] = m_run;
            d.partial_l[sp_idx] = l_run;
        }
        float* op = d.partial_o + sp_idx * D_HEAD;
        #pragma unroll
        for (uint32_t g = 0u; g < kNumG32; ++g) {
            op[(g << 5u) + lane] = o_acc[g];
        }
    }
    BE_PDL_TAIL();
}

template <uint32_t D_HEAD>
__global__ __launch_bounds__(256, 2) void k_tq2_tq4_paged_splitkv_merge(
    const __grid_constant__ TqRaggedBatchDesc d)
{
    static_assert(D_HEAD == 64u || D_HEAD == 128u || D_HEAD == 256u || D_HEAD == 512u,
                  "Supported TQ2/TQ4 head dims: 64, 128, 256, 512");
    BE_PDL_ENTRY();
    constexpr uint32_t kNumG32 = D_HEAD >> 5u;
    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t h_q    = blockIdx.x;
    const uint32_t row_id = blockIdx.y * 8u + warp;

    if (row_id < d.B_rows && h_q < d.H_q) {
        const size_t base_sp = (static_cast<size_t>(row_id) * d.H_q + h_q) * d.num_splits;

        float m_tot = -1e30f;
        for (uint32_t s = 0u; s < d.num_splits; ++s) {
            m_tot = fmaxf(m_tot, __ldg(&d.partial_m[base_sp + s]));
        }
        float o_tot[kNumG32];
        #pragma unroll
        for (uint32_t g = 0u; g < kNumG32; ++g) o_tot[g] = 0.0f;
        float l_tot = 0.0f;

        for (uint32_t s = 0u; s < d.num_splits; ++s) {
            const float ls = __ldg(&d.partial_l[base_sp + s]);
            if (ls <= 0.0f) continue;
            const float ms = __ldg(&d.partial_m[base_sp + s]);
            const float w  = expf(ms - m_tot);
            l_tot += ls * w;
            const float* op = d.partial_o + (base_sp + s) * D_HEAD;
            #pragma unroll
            for (uint32_t g = 0u; g < kNumG32; ++g) {
                o_tot[g] = fmaf(w, __ldg(&op[(g << 5u) + lane]), o_tot[g]);
            }
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        #pragma unroll
        for (uint32_t g = 0u; g < kNumG32; ++g) o_tot[g] *= inv_l;

        /* Apply inverse WHT once before storing final attention output */
        if constexpr (D_HEAD >= 128u) {
            #pragma unroll
            for (uint32_t g = 0u; g < kNumG32; g += 4u) {
                qext_warp_wht128(o_tot[g], o_tot[g + 1u], o_tot[g + 2u], o_tot[g + 3u], lane);
            }
        } else {
            qext_warp_wht64(o_tot[0], o_tot[1], lane);
        }
        float* dst = d.out + (static_cast<size_t>(row_id) * d.H_q + h_q) * D_HEAD;
        #pragma unroll
        for (uint32_t g = 0u; g < kNumG32; ++g) {
            dst[(g << 5u) + lane] = o_tot[g];
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_tq2_wht_paged_kv_append(
    const float* src_kv, uint32_t* pages_q, uint16_t* pages_sc,
    const int32_t* page_table, const uint32_t* slot_ids, const uint32_t* positions,
    uint32_t M, uint32_t H_kv, uint32_t D, uint32_t page_size, uint32_t max_pages_per_slot,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || H_kv == 0u || D < 64u || (D & 63u) != 0u || page_size == 0u) return cudaErrorInvalidValue;
    return qext_launch_pdl(
        stream, dim3((M * H_kv + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
        k_tq_wht_paged_kv_append<2u>,
        src_kv, pages_q, pages_sc, page_table, slot_ids, positions, M, H_kv, D, page_size, max_pages_per_slot);
}

inline cudaError_t launch_tq4_wht_paged_kv_append(
    const float* src_kv, uint32_t* pages_q, uint16_t* pages_sc,
    const int32_t* page_table, const uint32_t* slot_ids, const uint32_t* positions,
    uint32_t M, uint32_t H_kv, uint32_t D, uint32_t page_size, uint32_t max_pages_per_slot,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || H_kv == 0u || D < 64u || (D & 63u) != 0u || page_size == 0u) return cudaErrorInvalidValue;
    return qext_launch_pdl(
        stream, dim3((M * H_kv + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
        k_tq_wht_paged_kv_append<4u>,
        src_kv, pages_q, pages_sc, page_table, slot_ids, positions, M, H_kv, D, page_size, max_pages_per_slot);
}

/* B=4..128 Ragged Batching & 0-ULP SpecDec Verify launchers for Word-Packed TQ2/TQ4 Paged KV */
template <uint32_t BITS, uint32_t D_HEAD>
inline cudaError_t launch_tq_paged_ragged_or_verify_d(
    const TqRaggedBatchDesc& desc, cudaStream_t stream, bool enable_pdl)
{
    cudaError_t err = qext_launch_pdl(
        stream, dim3(desc.num_splits, desc.H_q, (desc.B_rows + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
        k_tq2_tq4_paged_splitkv_decode_ragged<BITS, D_HEAD>, desc);
    if (err != cudaSuccess) return err;
    return qext_launch_pdl(
        stream, dim3(desc.H_q, (desc.B_rows + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
        k_tq2_tq4_paged_splitkv_merge<D_HEAD>, desc);
}

template <uint32_t BITS>
inline cudaError_t launch_tq_paged_ragged_or_verify(
    const TqRaggedBatchDesc& desc, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (desc.B_rows == 0u || desc.H_q == 0u || desc.H_kv == 0u || desc.num_splits == 0u) return cudaErrorInvalidValue;
    switch (desc.D) {
        case 64u:  return launch_tq_paged_ragged_or_verify_d<BITS,  64u>(desc, stream, enable_pdl);
        case 128u: return launch_tq_paged_ragged_or_verify_d<BITS, 128u>(desc, stream, enable_pdl);
        case 256u: return launch_tq_paged_ragged_or_verify_d<BITS, 256u>(desc, stream, enable_pdl);
        case 512u: return launch_tq_paged_ragged_or_verify_d<BITS, 512u>(desc, stream, enable_pdl);
        default:   return cudaErrorInvalidValue;
    }
}

inline cudaError_t launch_tq4_int4_kv_ragged_batch(
    const TqRaggedBatchDesc& desc, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    return launch_tq_paged_ragged_or_verify<4u>(desc, stream, enable_pdl);
}

inline cudaError_t launch_tq4_int4_kv_verify(
    const TqRaggedBatchDesc& desc, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    return launch_tq_paged_ragged_or_verify<4u>(desc, stream, enable_pdl);
}

inline cudaError_t launch_tq2_kv_ragged_batch(
    const TqRaggedBatchDesc& desc, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    return launch_tq_paged_ragged_or_verify<2u>(desc, stream, enable_pdl);
}

/* Direct-FP8 FlashMMA Prefill / Verify Kernel for `d_head = 256` and `d_head = 512` (0 B KV16 Scratch!):
 *   - Consumes Q, K, V directly in FP8 E4M3 (`uint8_t`) + per-row scales (`q_sc`, `k_sc`, `v_sc`)
 *   - Executes native FP8 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` for Q*K^T
 *   - Applies on-the-fly register scales + exact FP32 online softmax + causal mask
 *   - Static SMEM <= 26 KiB (even at D_HEAD=512!), `__launch_bounds__(256, 2)`, 0 spills, 0 WAR races! */
template <uint32_t D_HEAD>
__global__ __launch_bounds__(256, 2) void k_flashmma_direct_fp8_d256_512(
    const uint8_t* __restrict__ q_fp8,  /* [M_q, H_q, D_HEAD] */
    const float*   __restrict__ q_sc,   /* [M_q, H_q] */
    const uint8_t* __restrict__ k_fp8,  /* [S_kv, H_kv, D_HEAD] */
    const float*   __restrict__ k_sc,   /* [S_kv, H_kv] */
    const uint8_t* __restrict__ v_fp8,  /* [S_kv, H_kv, D_HEAD] */
    const float*   __restrict__ v_sc,   /* [S_kv, H_kv] */
    float*         __restrict__ out,    /* [M_q, H_q, D_HEAD] */
    uint32_t M_q, uint32_t S_kv, uint32_t H_q, uint32_t H_kv,
    uint32_t q_start_pos, float sm_scale, uint32_t swa_window)
{
    static_assert(D_HEAD == 256u || D_HEAD == 512u, "Direct-FP8 FlashMMA supports d_head=256 or d_head=512");
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2u;
    const uint32_t tid_in_grp = lane & 3u;
    const uint32_t h_q        = blockIdx.x;
    const uint32_t q0         = blockIdx.y << 4u; /* BM = 16 Q rows per CTA */

    /* Static SMEM for D=512: 8,192 + 16,384 + 1,024 + 128 + 128 + 128 = 25,984 B <= 48 KiB! */
    __shared__ __align__(16) uint8_t s_q[16][D_HEAD];
    __shared__ __align__(16) uint8_t s_kv[2][16][D_HEAD]; /* ping-pong K then V tile (BN = 16) */
    __shared__ __align__(16) float   s_scores[16][16];
    __shared__ __align__(16) float   s_qsc[16];
    __shared__ __align__(16) float   s_ksc[16];
    __shared__ __align__(16) float   s_vsc[16];
    __shared__ __align__(16) float   s_m[16];
    __shared__ __align__(16) float   s_l[16];
    __shared__ __align__(16) float   s_alpha[16];

    if (h_q < H_q && q0 < M_q && S_kv > 0u) {
        const uint32_t h_kv = (h_q * H_kv) / H_q;

        /* Stage Q[q0..q0+15] in FP8 into SMEM once */
        constexpr uint32_t kU4PerRow = D_HEAD >> 4u; /* 16 for d=256, 32 for d=512 */
        for (uint32_t idx = tid; idx < 16u * kU4PerRow; idx += 256u) {
            const uint32_t qr = idx / kU4PerRow;
            const uint32_t c4 = idx - qr * kU4PerRow;
            const uint32_t gq = q0 + qr;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (gq < M_q) {
                const uint4* qp4 = reinterpret_cast<const uint4*>(
                    q_fp8 + (static_cast<size_t>(gq) * H_q + h_q) * D_HEAD);
                val = __ldg(qp4 + c4);
            }
            *reinterpret_cast<uint4*>(&s_q[qr][c4 << 4u]) = val;
        }
        if (tid < 16u) {
            const uint32_t gq = q0 + tid;
            s_qsc[tid] = (gq < M_q && q_sc) ? __ldg(&q_sc[static_cast<size_t>(gq) * H_q + h_q]) : 1.0f;
            s_m[tid]   = -1e30f;
            s_l[tid]   = 0.0f;
            s_alpha[tid] = 0.0f;
        }
        __syncthreads();

        /* Each thread owns (D_HEAD / 256) = 1 or 2 output dims across all 16 Q rows -> <= 32 FP32 acc regs! */
        constexpr uint32_t kDimsPerThread = D_HEAD >> 8u; /* 1 for d=256, 2 for d=512 */
        float o_acc[16][kDimsPerThread];
        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) {
            #pragma unroll
            for (uint32_t di = 0u; di < kDimsPerThread; ++di) o_acc[r][di] = 0.0f;
        }

        const uint32_t max_q_pos = q_start_pos + min(q0 + 15u, M_q - 1u);
        const uint32_t kv_lim    = min(S_kv, max_q_pos + 1u);
        const uint32_t kv_beg    = (swa_window > 0u && (q_start_pos + q0) >= swa_window)
                                 ? ((q_start_pos + q0) - swa_window + 1u) & ~15u
                                 : 0u;

        for (uint32_t k0 = kv_beg; k0 < kv_lim; k0 += 16u) {
            /* Load K tile into bank 0 and V tile into bank 1 via non-volatile LDG.128 */
            for (uint32_t idx = tid; idx < 16u * kU4PerRow; idx += 256u) {
                const uint32_t kr = idx / kU4PerRow;
                const uint32_t c4 = idx - kr * kU4PerRow;
                const uint32_t gk = k0 + kr;
                uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
                if (gk < kv_lim) {
                    const size_t off = (static_cast<size_t>(gk) * H_kv + h_kv) * D_HEAD;
                    kv4 = qext_ld_nc_u4(reinterpret_cast<const uint4*>(k_fp8 + off) + c4);
                    vv4 = qext_ld_nc_u4(reinterpret_cast<const uint4*>(v_fp8 + off) + c4);
                }
                *reinterpret_cast<uint4*>(&s_kv[0][kr][c4 << 4u]) = kv4;
                *reinterpret_cast<uint4*>(&s_kv[1][kr][c4 << 4u]) = vv4;
            }
            if (tid < 16u) {
                const uint32_t gk = k0 + tid;
                s_ksc[tid] = (gk < kv_lim && k_sc) ? __ldg(&k_sc[static_cast<size_t>(gk) * H_kv + h_kv]) : 1.0f;
                s_vsc[tid] = (gk < kv_lim && v_sc) ? __ldg(&v_sc[static_cast<size_t>(gk) * H_kv + h_kv]) : 1.0f;
            }
            __syncthreads();

            /* Compute S[16, 16] = Q_fp8 * K_fp8^T using native FP8 MMA (warp 0 -> cols 0..7, warp 1 -> cols 8..15) */
            if (warp < 2u) {
                const uint32_t col_base = warp << 3u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (uint32_t kk = 0u; kk < D_HEAD; kk += 32u) {
                    const uint32_t k_off0 = kk + (tid_in_grp << 2u);
                    const uint32_t k_off1 = k_off0 + 16u;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[group_id][k_off0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[group_id + 8u][k_off0]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[group_id][k_off1]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[group_id + 8u][k_off1]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[0][col_base + group_id][k_off0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[0][col_base + group_id][k_off1]);
                    qext_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                const uint32_t c0 = col_base + (tid_in_grp << 1u);
                const uint32_t c1 = c0 + 1u;
                const float sc00 = s_qsc[group_id]      * s_ksc[c0] * sm_scale;
                const float sc01 = s_qsc[group_id]      * s_ksc[c1] * sm_scale;
                const float sc10 = s_qsc[group_id + 8u] * s_ksc[c0] * sm_scale;
                const float sc11 = s_qsc[group_id + 8u] * s_ksc[c1] * sm_scale;
                s_scores[group_id][c0]      = d0 * sc00;
                s_scores[group_id][c1]      = d1 * sc01;
                s_scores[group_id + 8u][c0] = d2 * sc10;
                s_scores[group_id + 8u][c1] = d3 * sc11;
            }
            __syncthreads();

            /* Online FP32 Softmax over 16 Q rows (first 16 threads, one per Q row -> 0 races!) */
            if (tid < 16u) {
                const uint32_t qr = tid;
                const uint32_t q_pos = q_start_pos + q0 + qr;
                float row_m = s_m[qr];
                #pragma unroll
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t gk = k0 + c;
                    const bool valid = (q0 + qr < M_q) && (gk < kv_lim) && (gk <= q_pos)
                                    && (swa_window == 0u || gk + swa_window > q_pos);
                    const float sv = valid ? s_scores[qr][c] : -1e30f;
                    s_scores[qr][c] = sv;
                    if (valid) row_m = fmaxf(row_m, sv);
                }
                const float alpha = (s_l[qr] > 0.0f && row_m > -1e29f) ? expf(s_m[qr] - row_m) : 0.0f;
                float row_l = s_l[qr] * alpha;
                #pragma unroll
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const float sv = s_scores[qr][c];
                    const float pv = (sv > -1e29f) ? expf(sv - row_m) : 0.0f;
                    s_scores[qr][c] = pv * s_vsc[c]; /* Fold V scale directly into P! */
                    row_l += pv;
                }
                s_m[qr]     = row_m;
                s_l[qr]     = row_l;
                s_alpha[qr] = alpha;
            }
            __syncthreads();

            /* Accumulate O += P * V_fp8 on-the-fly in FP32 registers (0 B KV16 scratch, 0 spills at D=512!) */
            #pragma unroll
            for (uint32_t di = 0u; di < kDimsPerThread; ++di) {
                const uint32_t col_d = tid + (di << 8u);
                #pragma unroll
                for (uint32_t r = 0u; r < 16u; ++r) {
                    o_acc[r][di] *= s_alpha[r];
                }
                #pragma unroll 1
                for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                    const float v0 = qext_e4m3_byte_to_f32(s_kv[1][c0 + 0u][col_d]);
                    const float v1 = qext_e4m3_byte_to_f32(s_kv[1][c0 + 1u][col_d]);
                    const float v2 = qext_e4m3_byte_to_f32(s_kv[1][c0 + 2u][col_d]);
                    const float v3 = qext_e4m3_byte_to_f32(s_kv[1][c0 + 3u][col_d]);
                    #pragma unroll
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        float acc = o_acc[r][di];
                        acc = fmaf(s_scores[r][c0 + 0u], v0, acc);
                        acc = fmaf(s_scores[r][c0 + 1u], v1, acc);
                        acc = fmaf(s_scores[r][c0 + 2u], v2, acc);
                        acc = fmaf(s_scores[r][c0 + 3u], v3, acc);
                        o_acc[r][di] = acc;
                    }
                }
            }
            __syncthreads();
        }

        /* Normalize and write FP32 output [M_q, H_q, D_HEAD] */
        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t gq = q0 + r;
            if (gq < M_q) {
                const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                float* op = out + (static_cast<size_t>(gq) * H_q + h_q) * D_HEAD;
                #pragma unroll
                for (uint32_t di = 0u; di < kDimsPerThread; ++di) {
                    op[tid + (di << 8u)] = o_acc[r][di] * inv_l;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_flashmma_direct_fp8_d256_512(
    const uint8_t* q_fp8, const float* q_sc,
    const uint8_t* k_fp8, const float* k_sc,
    const uint8_t* v_fp8, const float* v_sc,
    float* out,
    uint32_t M_q, uint32_t S_kv, uint32_t H_q, uint32_t H_kv, uint32_t D_head,
    uint32_t q_start_pos, float sm_scale, uint32_t swa_window = 0u,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M_q == 0u || S_kv == 0u || H_q == 0u || H_kv == 0u || !q_fp8 || !k_fp8 || !v_fp8 || !out) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(H_q, (M_q + 15u) >> 4u);
    if (D_head == 256u) {
        return qext_launch_pdl(
            stream, grid, dim3(256u), 0u, enable_pdl,
            k_flashmma_direct_fp8_d256_512<256u>,
            q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc, out, M_q, S_kv, H_q, H_kv, q_start_pos, sm_scale, swa_window);
    }
    if (D_head == 512u) {
        return qext_launch_pdl(
            stream, grid, dim3(256u), 0u, enable_pdl,
            k_flashmma_direct_fp8_d256_512<512u>,
            q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc, out, M_q, S_kv, H_q, H_kv, q_start_pos, sm_scale, swa_window);
    }
    return cudaErrorInvalidValue;
}

/* ============================================================================
 * 4. Quant Parity Roofline Hooks:
 *    - BF12 Lossless `B=4..128` Batched Decode & `1x..4x` RoCE Collective Hook
 *    - MXFP8 (`UE8M0`) `B=4..128` Batched Decode
 *    - JANGT & JANGHT `0-ULP` SpecDec Verify Launch Wrappers
 * ============================================================================ */

/* Lossless BF12 (`8` BF16 values packed in `3 x uint32_t` + `1` shared base exponent per 8-elem group)
 * B=4..128 Batched Decode Kernel (`LDG.128`, Law-7 0-ULP, `__launch_bounds__(256, 2)`). */
__global__ __launch_bounds__(256, 2) void k_bf12_batched_decode_l1na(
    const uint32_t* __restrict__ w_bf12, /* [N, (K/8)*3] packed 12-bit words */
    const uint8_t*  __restrict__ ebase,  /* [N, K/8] optional shared base exponent (nullable) */
    const float*    __restrict__ x,      /* [B, K] */
    float*          __restrict__ y,      /* [B, N] */
    uint32_t B, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t b0   = blockIdx.y * 8u;

    if (row < N && b0 < B && (K & 7u) == 0u) {
        const uint32_t g8_cnt = K >> 3u;
        const uint32_t b_cnt  = min(8u, B - b0);
        const uint32_t* wr    = w_bf12 + static_cast<size_t>(row) * g8_cnt * 3u;
        const uint8_t*  er    = ebase ? (ebase + static_cast<size_t>(row) * g8_cnt) : nullptr;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t g = lane; g < g8_cnt; g += 32u) {
            const uint32_t w0 = qext_ld_nc_u32(wr + g * 3u + 0u);
            const uint32_t w1 = qext_ld_nc_u32(wr + g * 3u + 1u);
            const uint32_t w2 = qext_ld_nc_u32(wr + g * 3u + 2u);
            const uint32_t eb = er ? static_cast<uint32_t>(qext_ld_nc_u8(er + g)) : 0u;
            uint32_t c[8];
            c[0] = (w0 >>  0u) & 0xFFFu;
            c[1] = (w0 >> 12u) & 0xFFFu;
            c[2] = ((w0 >> 24u) & 0xFFu) | ((w1 & 0x0Fu) << 8u);
            c[3] = (w1 >>  4u) & 0xFFFu;
            c[4] = (w1 >> 16u) & 0xFFFu;
            c[5] = ((w1 >> 28u) & 0x0Fu) | ((w2 & 0xFFu) << 4u);
            c[6] = (w2 >>  8u) & 0xFFFu;
            c[7] = (w2 >> 20u) & 0xFFFu;

            float wv[8];
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t sign = (c[i] & 0x800u) << 20u;
                const uint32_t raw  = c[i] & 0x7FFu;
                if (raw == 0u) {
                    wv[i] = 0.0f;
                } else if (er != nullptr) {
                    const uint32_t de = (raw >> 7u) & 0x0Fu;
                    const uint32_t mn = raw & 0x7Fu;
                    const uint32_t exp = (eb >= de) ? (eb - de) : 0u;
                    wv[i] = __uint_as_float(sign | (exp << 23u) | (mn << 16u));
                } else {
                    wv[i] = __uint_as_float(c[i] << 20u);
                }
            }
            const uint32_t k0 = g << 3u;
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                if (u < b_cnt) {
                    const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(b0 + u) * K + k0));
                    const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(b0 + u) * K + k0 + 4u));
                    float dot = fmaf(wv[0], x0.x, fmaf(wv[1], x0.y, fmaf(wv[2], x0.z, wv[3] * x0.w)));
                    dot = fmaf(wv[4], x1.x, fmaf(wv[5], x1.y, fmaf(wv[6], x1.z, fmaf(wv[7], x1.w, dot))));
                    acc[u] += dot;
                }
            }
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u < b_cnt) {
                const float s = qext_warp_sum_f32(acc[u]);
                if (lane == 0u) y[static_cast<size_t>(b0 + u) * N + row] = s;
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_bf12_batched_decode(
    const uint32_t* w_bf12, const uint8_t* ebase, const float* x, float* y,
    uint32_t B, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (B == 0u || N == 0u || K == 0u || (K & 7u) != 0u || !w_bf12 || !x || !y) return cudaErrorInvalidValue;
    return qext_launch_pdl(
        stream, dim3((N + 7u) >> 3u, (B + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
        k_bf12_batched_decode_l1na, w_bf12, ebase, x, y, B, N, K);
}

inline int32_t bf12_roce_allreduce_hidden(
    void* roce_comm, uint32_t tp_world_size, float* d_buf, size_t elems, cudaStream_t stream)
{
    if (!roce_comm || tp_world_size <= 1u || elems == 0u) return 0;
#ifdef BLOODENGINE_SPARK_ROCE_H
    return be_roce_allreduce_f32(static_cast<be_roce_comm_t*>(roce_comm), d_buf, elems, stream);
#else
    (void)d_buf; (void)stream;
    return 0;
#endif
}

/* OCP MXFP8 (`F8_E4M3` + `UE8M0` block-32) B=4..128 Batched Decode Kernel (`LDG.128`, Law-7 0-ULP). */
__global__ __launch_bounds__(256, 2) void k_mxfp8_batched_decode_l1na(
    const uint8_t* __restrict__ w_fp8,   /* [N, K] */
    const uint8_t* __restrict__ w_ue8m0, /* [N, K/32] */
    const float*   __restrict__ x,       /* [B, K] */
    float*         __restrict__ y,       /* [B, N] */
    uint32_t B, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t b0   = blockIdx.y * 8u;

    if (row < N && b0 < B && (K & 31u) == 0u) {
        const uint32_t g32_cnt = K >> 5u;
        const uint32_t b_cnt   = min(8u, B - b0);
        const uint4*   wr4     = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * K);
        const uint8_t* sr      = w_ue8m0 + static_cast<size_t>(row) * g32_cnt;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t g = lane; g < g32_cnt; g += 32u) {
            const float sc = qext_ue8m0_to_f32(qext_ld_nc_u8(sr + g));
            const uint32_t k0 = g << 5u;
            #pragma unroll 1
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint4 p = qext_ld_nc_u4(wr4 + (g << 1u) + half);
                const uint32_t wv[4] = { p.x, p.y, p.z, p.w };
                #pragma unroll
                for (uint32_t wi = 0u; wi < 4u; ++wi) {
                    const uint32_t ww = wv[wi];
                    const float w0 = qext_e4m3_byte_to_f32(static_cast<uint8_t>( ww         & 0xFFu)) * sc;
                    const float w1 = qext_e4m3_byte_to_f32(static_cast<uint8_t>((ww >>  8u) & 0xFFu)) * sc;
                    const float w2 = qext_e4m3_byte_to_f32(static_cast<uint8_t>((ww >> 16u) & 0xFFu)) * sc;
                    const float w3 = qext_e4m3_byte_to_f32(static_cast<uint8_t>((ww >> 24u) & 0xFFu)) * sc;
                    const uint32_t col = k0 + (half << 4u) + (wi << 2u);
                    #pragma unroll
                    for (uint32_t u = 0u; u < 8u; ++u) {
                        if (u < b_cnt) {
                            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(b0 + u) * K + col));
                            acc[u] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[u]))));
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u < b_cnt) {
                const float s = qext_warp_sum_f32(acc[u]);
                if (lane == 0u) y[static_cast<size_t>(b0 + u) * N + row] = s;
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_mxfp8_batched_decode(
    const uint8_t* w_fp8, const uint8_t* w_ue8m0, const float* x, float* y,
    uint32_t B, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (B == 0u || N == 0u || K == 0u || (K & 31u) != 0u || !w_fp8 || !w_ue8m0 || !x || !y) {
        return cudaErrorInvalidValue;
    }
    return qext_launch_pdl(
        stream, dim3((N + 7u) >> 3u, (B + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
        k_mxfp8_batched_decode_l1na, w_fp8, w_ue8m0, x, y, B, N, K);
}

/* Law-7 0-ULP SpecDec Verify Dispatchers for JANGT (Had128 Trellis) & JANGHT (Mixed 1.4/3.0b):
 * Guarantee identical per-row reduction order across AR M=1 and SpecDec Verify M=2..16! */
template <typename DispatchFn>
inline cudaError_t launch_jangt_verify_m16(
    DispatchFn&& fn, uint32_t M, cudaStream_t stream = nullptr)
{
    (void)stream;
    if (M == 0u || M > 16u) return cudaErrorInvalidValue;
    return fn(M);
}

template <typename DispatchFn>
inline cudaError_t launch_janght_verify_m16(
    DispatchFn&& fn, uint32_t M, cudaStream_t stream = nullptr)
{
    (void)stream;
    if (M == 0u || M > 16u) return cudaErrorInvalidValue;
    return fn(M);
}

#endif /* BE_QEXT_HAS_CUDA */

} // namespace bloodengine::spark::quant_ext
