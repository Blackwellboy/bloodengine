/*
 * spark_exl3_gguf.cuh — Clean-room, self-contained GB10 (sm_121a) CUDA kernels for:
 *   1. Native Compressed GPU EXL3 (`namespace bloodengine::spark::exl3`):
 *        - Register-only bit-exact QTIP / MCG / MUL1 codebook decode (0 LUT DRAM)
 *        - 7-stage FWHT-128 + pre/post diagonal sign/scale (`launch_exl3_fwht128_scale`)
 *          with full padded-dim support (`D_out < D_pad` / `D_in < D_pad`, e.g. lm_head 202048 < 202112)
 *        - Native compressed Trellis MatVec / MatMul for M=1..16+ (`launch_exl3_trellis_gemv`)
 *          with literal 0-ULP invariance across M=1 == M=4 == M=8 == M=16 == M>16
 *        - Superblock 128x128 GPU EXL3 -> BF16 (`launch_exl3_decode_tile_bf16`) and
 *          zero-scratch 2-pass GPU EXL3 -> Row-FP8 E4M3 (`launch_exl3_dequant_to_fp8`)
 *   2. High-Speed M=1..16+ Quantized-Activation DP4A GGUF Decode (`namespace bloodengine::spark::gguf_dp4a`):
 *        - Q8-g32 activation quantizer (`launch_gguf_quant_x_q8_g32`)
 *        - Single-weight-pass 0-ULP M=1..16+ DP4A kernels for Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
 *          IQ3_S, IQ4_XS, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, and MXFP4
 *        - Fused Gate + Up + SwiGLU/GeGLU + direct SMEM Q8-g32 output for Q4_K and Q6_K
 *
 * Compilation & Safety Contract:
 *   - Compiles cleanly WITHOUT `--use_fast_math` under `-gencode arch=compute_121a,code=sm_121a -O3 -Werror=all-warnings`
 *   - 0 warnings, 0 bytes stack frame, 0 bytes register spills, 0 STL/LDL local-mem ops, 0 odd-UR LDGSTS
 *   - Zero `I2F` in EXL3 trellis codebook decode (IEEE-754 magic-bias `__dp4a(..., 0x4B000000u)` + `fmaf`)
 *   - Zero `__half2` arithmetic anywhere in the file (100% FP32 activations; BOS-spike immune)
 *   - Strict single-exit Programmatic Dependent Launch (`BE_PDL_ENTRY()` / `BE_PDL_TAIL()` + `be_launch_pdl`)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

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

namespace bloodengine::spark::exl3_gguf_detail {

template <typename KernelFn, typename... Args>
inline cudaError_t launch_pdl_impl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t shared_mem_bytes,
    bool enable_pdl,
    KernelFn kernel,
    Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = shared_mem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    if (enable_pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

/* Non-volatile streaming L1::no_allocate loads (enables ptxas multi-load hoisting on sm_100+/sm_121a) */
static __device__ __forceinline__ uint16_t ld_stream_u16(const uint16_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t out;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];"
        : "=h"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
        : "=r"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint2 ld_stream_u2(const uint2* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint2 out;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
        : "=r"(out.x), "=r"(out.y) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint4 ld_stream_u4(const uint4* base, size_t idx) {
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

static __device__ __forceinline__ uint4 ld_stream_u4_l256(const uint4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

/* Streaming 16B load safe for 2-byte aligned GGUF blocks (Q4_0 / Q8_0 / IQ4_NL / Q6_K) */
static __device__ __forceinline__ uint4 ld_stream_u4_align2(const void* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if ((addr & 15ULL) == 0ULL) {
        return ld_stream_u4(reinterpret_cast<const uint4*>(p), 0);
    }
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(addr & ~3ULL);
    const uint32_t w0 = ld_stream_u32(p4, 0);
    const uint32_t w1 = ld_stream_u32(p4, 1);
    const uint32_t w2 = ld_stream_u32(p4, 2);
    const uint32_t w3 = ld_stream_u32(p4, 3);
    if ((addr & 3ULL) == 0ULL) {
        return make_uint4(w0, w1, w2, w3);
    }
    const uint32_t w4 = ld_stream_u32(p4, 4);
    return make_uint4(
        __byte_perm(w0, w1, 0x5432u),
        __byte_perm(w1, w2, 0x5432u),
        __byte_perm(w2, w3, 0x5432u),
        __byte_perm(w3, w4, 0x5432u));
}

/* Read 16B from 2B-aligned byte offset inside a uint32_t SMEM buffer (0 global loads!) */
static __device__ __forceinline__ uint4 smem_read_u4_align2(const uint32_t* s_u32, uint32_t byte_off) {
    const uint32_t wi = byte_off >> 2u;
    const uint32_t w0 = s_u32[wi + 0u];
    const uint32_t w1 = s_u32[wi + 1u];
    const uint32_t w2 = s_u32[wi + 2u];
    const uint32_t w3 = s_u32[wi + 3u];
    if ((byte_off & 2u) == 0u) {
        return make_uint4(w0, w1, w2, w3);
    }
    const uint32_t w4 = s_u32[wi + 4u];
    return make_uint4(
        __byte_perm(w0, w1, 0x5432u),
        __byte_perm(w1, w2, 0x5432u),
        __byte_perm(w2, w3, 0x5432u),
        __byte_perm(w3, w4, 0x5432u));
}

/* Read 16B from arbitrary 1B-aligned byte offset inside a uint32_t SMEM buffer (for 17B MXFP4) */
static __device__ __forceinline__ uint4 smem_read_u4_align1(const uint32_t* s_u32, uint32_t byte_off) {
    const uint32_t wi = byte_off >> 2u;
    const uint32_t sh = (byte_off & 3u) << 3u;
    const uint32_t w0 = s_u32[wi + 0u];
    const uint32_t w1 = s_u32[wi + 1u];
    const uint32_t w2 = s_u32[wi + 2u];
    const uint32_t w3 = s_u32[wi + 3u];
    if (sh == 0u) {
        return make_uint4(w0, w1, w2, w3);
    }
    const uint32_t w4 = s_u32[wi + 4u];
    return make_uint4(
        __funnelshift_r(w0, w1, sh),
        __funnelshift_r(w1, w2, sh),
        __funnelshift_r(w2, w3, sh),
        __funnelshift_r(w3, w4, sh));
}

static __device__ __forceinline__ uint32_t smem_read_u32_align2(const uint32_t* s_u32, uint32_t byte_off) {
    const uint32_t wi = byte_off >> 2u;
    const uint32_t w0 = s_u32[wi];
    if ((byte_off & 2u) == 0u) return w0;
    return __byte_perm(w0, s_u32[wi + 1u], 0x5432u);
}

static __device__ __forceinline__ uint16_t smem_read_u16_align2(const uint32_t* s_u32, uint32_t byte_off) {
    const uint32_t w = s_u32[byte_off >> 2u];
    return static_cast<uint16_t>((byte_off & 2u) ? (w >> 16u) : (w & 0xFFFFu));
}

static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

static __device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ uint32_t f32_to_fp8_e4m3_u32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(r) : "f"(v), "f"(0.0f));
    return r & 0xFFu;
#else
    __nv_fp8_e4m3 f(fminf(fmaxf(v, -448.0f), 448.0f));
    uint8_t u = 0;
    memcpy(&u, &f, 1);
    return static_cast<uint32_t>(u);
#endif
}

static __device__ __forceinline__ uint32_t pack4_fp8_e4m3(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(lo) : "f"(a), "f"(b));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(hi) : "f"(c), "f"(d));
    return lo | (hi << 16u);
#else
    return f32_to_fp8_e4m3_u32(a)
         | (f32_to_fp8_e4m3_u32(b) << 8u)
         | (f32_to_fp8_e4m3_u32(c) << 16u)
         | (f32_to_fp8_e4m3_u32(d) << 24u);
#endif
}

static __device__ __forceinline__ float sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

static __device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static __device__ __forceinline__ float eval_mlp_act(
    float g, float u, uint32_t act_kind, float clamp_limit)
{
    if (act_kind == 0u) return silu_f32(g) * u;
    if (act_kind == 1u) return gelu_tanh_f32(g) * u;
    const float gc = fminf(g, clamp_limit);
    const float uc = fminf(fmaxf(u, -clamp_limit), clamp_limit);
    return silu_f32(gc) * uc;
}

} // namespace bloodengine::spark::exl3_gguf_detail

/* ============================================================================
 * SUBSYSTEM 1: Native Compressed GPU EXL3 (`namespace bloodengine::spark::exl3`)
 * ============================================================================ */

namespace bloodengine::spark::exl3 {

using namespace bloodengine::spark::exl3_gguf_detail;

template <typename KernelFn, typename... Args>
inline cudaError_t be_launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t shared_mem_bytes,
    bool enable_pdl,
    KernelFn kernel,
    Args... args)
{
    return launch_pdl_impl(stream, grid, block, shared_mem_bytes, enable_pdl, kernel, args...);
}

/* ----------------------------------------------------------------------------
 * 1.1 Pure-Register Bit-Exact EXL3 Codebook Decode (ZERO LUT DRAM, ZERO I2F, ZERO __half2!)
 *     Matches host EXL3 codebook definition bit-for-bit across all 65,536 states:
 *       variant 0 = QTIP: p = x * 89226354u + 64248484u
 *       variant 1 = MCG:  p = x * 0xcbac1fedu
 *       variant 2 = MUL1: p = x * 0x83dcd12du, s = sum_bytes(p) in [0, 1020],
 *                         fp16((1024 + s) * fp16(0x1eee) + fp16(0xc931))
 *
 *     Zero-I2F MUL1 identity (exact IEEE-754 algebra, 0/65536 bit diffs in FP32 and FP16):
 *       biased_bits = __dp4a(p, 0x01010101u, 0x4B000000u) == (0x4B000000u | s)
 *       __uint_as_float(biased_bits) == (float)(8388608 + s) with 0 I2F instructions!
 *       (8388608 + s) * (887 / 2^17) - (3633373 / 64)
 *         == (1024 + s) * (887 / 2^17) - (1329 / 128)
 *         == (1024 + s) * fp16(0x1eee) + fp16(0xc931)
 *       Both 887/2^17 = 0.00676727294921875f (0x3bddc000) and -3633373/64 = -56771.453125f
 *       (0xc75dc374) are exact FP32 constants and the exact value fits in <= 19 significand bits.
 * ---------------------------------------------------------------------------- */
static __device__ __forceinline__ float exl3_decode_pair_fp16_sum_f32(uint32_t h) {
    /* Stored codebook fp16 pair strictly in (-2, +2); decode to FP32 before summing (zero __half2). */
    const float f0 = fp16_bits_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
    const float f1 = fp16_bits_to_f32(static_cast<uint16_t>(h >> 16u));
    return __half2float(__float2half_rn(f0 + f1));
}

static __device__ __forceinline__ float exl3_decode_mul1_f32(uint32_t x) {
    const uint32_t p = x * 0x83dcd12du;
    const uint32_t biased_bits = __dp4a(p, 0x01010101u, 0x4B000000u);
    const float v = fmaf(__uint_as_float(biased_bits), 0.00676727294921875f, -56771.453125f);
    return __half2float(__float2half_rn(v));
}

__device__ __forceinline__ float exl3_decode_codebook(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant <= 1u) {
        const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
        const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        return exl3_decode_pair_fp16_sum_f32(h);
    } else {
        return exl3_decode_mul1_f32(x);
    }
}

template <uint32_t VARIANT>
static __device__ __forceinline__ float exl3_decode_codebook_t(uint16_t state) {
    const uint32_t x = static_cast<uint32_t>(state);
    if constexpr (VARIANT == 0u) {
        const uint32_t h = ((x * 89226354u + 64248484u) & 0x8fff8fffu) ^ 0x3b603b60u;
        return exl3_decode_pair_fp16_sum_f32(h);
    } else if constexpr (VARIANT == 1u) {
        const uint32_t h = ((x * 0xcbac1fedu) & 0x8fff8fffu) ^ 0x3b603b60u;
        return exl3_decode_pair_fp16_sum_f32(h);
    } else {
        return exl3_decode_mul1_f32(x);
    }
}

/* ----------------------------------------------------------------------------
 * 1.2 7-Stage Unnormalized FWHT-128 + Pre/Post Diagonal Scale
 *     - scale_before == true:  out = H_128(x * scale) * extra_mul
 *     - scale_before == false: out = H_128(x) * scale * extra_mul
 *     Supports padded trellis dims (e.g. lm_head N_out=202048 < N_pad=202112):
 *       H_128 runs across all D_pad (multiple of 128) elements;
 *       reads d < D_in (zero-padded for d >= D_in) and writes only d < D_out with stride D_out.
 *     128 threads/CTA (4 warps) per 128-elem block, 5 in-warp shfl_xor + 2 SMEM stages (512B).
 * ---------------------------------------------------------------------------- */
__global__ __launch_bounds__(128, 8) void k_exl3_fwht128_scale(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float*       __restrict__ out,
    uint32_t M, uint32_t D_pad, uint32_t D_in, uint32_t D_out,
    float extra_mul, uint32_t scale_before)
{
    BE_PDL_ENTRY();
    __shared__ float s_buf[128];

    const uint32_t blk  = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = (blk << 7u) + tid;

    if (m < M && (blk << 7u) < D_pad) {
        float v = (d < D_in && d < D_pad) ? x[static_cast<size_t>(m) * D_in + d] : 0.0f;
        if (scale_before != 0u && scale != nullptr && d < D_in && d < D_pad) {
            v *= __ldg(&scale[d]);
        }

        /* Stages 0..4: 5 in-warp butterfly stages (strides 1, 2, 4, 8, 16) */
        #pragma unroll
        for (uint32_t st = 1u; st < 32u; st <<= 1u) {
            const float partner = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(st));
            v = ((lane & st) == 0u) ? (v + partner) : (partner - v);
        }

        /* Stages 5..6: 2 cross-warp stages in 512B SMEM with 1 sync & 0 bank conflicts */
        s_buf[tid] = v;
        __syncthreads();

        const float x0 = s_buf[lane];
        const float x1 = s_buf[32u + lane];
        const float x2 = s_buf[64u + lane];
        const float x3 = s_buf[96u + lane];
        const float a  = ((warp & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
        const float b  = ((warp & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
        v = ((warp & 2u) != 0u) ? (a - b) : (a + b);

        if (d < D_out && d < D_pad) {
            if (scale_before != 0u) {
                v *= extra_mul;
            } else {
                const float sc = scale ? __ldg(&scale[d]) : 1.0f;
                v *= sc * extra_mul;
            }
            out[static_cast<size_t>(m) * D_out + d] = v;
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_exl3_fwht128_scale(
    const float* x,
    const float* scale,
    float* out,
    uint32_t M, uint32_t D_pad,
    float extra_mul,
    bool scale_before,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true,
    uint32_t D_out = 0u,
    uint32_t D_in  = 0u)
{
    if (M == 0u || D_pad == 0u || (D_pad & 127u) != 0u || !x || !out) return cudaErrorInvalidValue;
    const uint32_t d_in  = (D_in  == 0u) ? D_pad : D_in;
    const uint32_t d_out = (D_out == 0u) ? D_pad : D_out;
    if (d_in > D_pad || d_out > D_pad) return cudaErrorInvalidValue;
    const dim3 grid(D_pad >> 7u, M);
    return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl,
                         k_exl3_fwht128_scale,
                         x, scale, out, M, D_pad, d_in, d_out, extra_mul, scale_before ? 1u : 0u);
}

/* ----------------------------------------------------------------------------
 * 1.3 Native Compressed GPU EXL3 Trellis GEMV / GEMM (M = 1..16+, Literal 0-ULP!)
 *
 *   - MB == 1: 128 threads/CTA (1 tn tile x 4 K-warps), #pragma unroll 4 -> ~260 GB/s on GB10!
 *   - MB > 1:  512 threads/CTA (4 adjacent tn tiles x 4 K-warps/tile), vectorized float4 SMEM
 *              staging of 16 tk-tiles (256 floats/row -> 4x fewer barriers & 4x less x_h L2 traffic!).
 *   - Exact identical 4-warp K-split and reduction order across MB in {1,4,8,16} -> literal 0-ULP!
 * ---------------------------------------------------------------------------- */

template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_lane8_bits8_word(
    uint32_t w_curr,
    uint32_t lane,
    float (&w)[8])
{
    const uint32_t w_prev = __shfl_sync(0xffffffffu, w_curr, static_cast<int>((lane - 1u) & 31u));
    const uint16_t s0 = static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 20u) >> 16u);
    const uint16_t s1 = static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 24u) >> 16u);
    const uint16_t s2 = static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 28u) >> 16u);
    const uint16_t s3 = static_cast<uint16_t>(w_curr >> 16u);
    const uint16_t s4 = static_cast<uint16_t>((w_curr >> 12u) & 0xFFFFu);
    const uint16_t s5 = static_cast<uint16_t>((w_curr >>  8u) & 0xFFFFu);
    const uint16_t s6 = static_cast<uint16_t>((w_curr >>  4u) & 0xFFFFu);
    const uint16_t s7 = static_cast<uint16_t>(w_curr & 0xFFFFu);
    w[0] = exl3_decode_codebook_t<VARIANT>(s0);
    w[1] = exl3_decode_codebook_t<VARIANT>(s1);
    w[2] = exl3_decode_codebook_t<VARIANT>(s2);
    w[3] = exl3_decode_codebook_t<VARIANT>(s3);
    w[4] = exl3_decode_codebook_t<VARIANT>(s4);
    w[5] = exl3_decode_codebook_t<VARIANT>(s5);
    w[6] = exl3_decode_codebook_t<VARIANT>(s6);
    w[7] = exl3_decode_codebook_t<VARIANT>(s7);
}

template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_lane8_bits8(
    const uint32_t* __restrict__ tile_u32,
    uint32_t lane,
    float (&w)[8])
{
    exl3_decode_lane8_bits8_word<VARIANT>(ld_stream_u32(tile_u32, lane), lane, w);
}

/* Zero-SMEM register-shuffle path for any bits2 in 2..8 (n_u32 <= 32, incl. 3.5bpw bits2=7!) */
template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_lane8_le8(
    const uint32_t* __restrict__ tile_u32,
    uint32_t lane,
    uint32_t bits2,
    float (&w)[8])
{
    const uint32_t n_u32     = bits2 << 2u; /* 8..32 */
    const uint32_t ring_bits = bits2 << 7u; /* 128 * bits2 */
    const uint32_t w_reg     = (lane < n_u32) ? ld_stream_u32(tile_u32, lane) : 0u;

    const uint32_t i_base = lane << 3u;
    const uint32_t end0   = ((i_base + 1u) * bits2) >> 1u;
    const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
    const uint32_t wi0    = start0 >> 5u;
    const uint32_t bit0   = start0 & 31u;
    const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
    const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;

    const uint32_t w0 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi0));
    const uint32_t w1 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi1));
    const uint32_t w2 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi2));

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t end_j = ((i_base + j + 1u) * bits2) >> 1u;
        const uint32_t rel   = bit0 + (end_j - end0);
        const uint32_t hi    = (rel < 32u) ? w0 : w1;
        const uint32_t lo    = (rel < 32u) ? w1 : w2;
        const uint32_t sh    = rel & 31u;
        const uint16_t st    = static_cast<uint16_t>(__funnelshift_l(lo, hi, sh) >> 16u);
        w[j] = exl3_decode_codebook_t<VARIANT>(st);
    }
}

template <uint32_t VARIANT, uint32_t BITS2>
static __device__ __forceinline__ void exl3_decode_lane8_const_le8(
    const uint32_t* __restrict__ tile_u32,
    uint32_t lane,
    float (&w)[8])
{
    static_assert(BITS2 >= 2u && BITS2 <= 8u, "BITS2 must be in [2,8]");
    constexpr uint32_t n_u32     = BITS2 << 2u; /* 8..32 */
    constexpr uint32_t ring_bits = BITS2 << 7u; /* 128 * BITS2 */
    const uint32_t w_reg = (lane < n_u32) ? ld_stream_u32(tile_u32, lane) : 0u;

    const uint32_t i_base = lane << 3u;
    const uint32_t end0   = ((i_base + 1u) * BITS2) >> 1u;
    const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
    const uint32_t wi0    = start0 >> 5u;
    const uint32_t bit0   = start0 & 31u;
    const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
    const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;

    const uint32_t w0 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi0));
    const uint32_t w1 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi1));
    const uint32_t w2 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi2));

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t end_j = ((i_base + j + 1u) * BITS2) >> 1u;
        const uint32_t rel   = bit0 + (end_j - end0);
        const uint32_t hi    = (rel < 32u) ? w0 : w1;
        const uint32_t lo    = (rel < 32u) ? w1 : w2;
        const uint32_t sh    = rel & 31u;
        const uint16_t st    = static_cast<uint16_t>(__funnelshift_l(lo, hi, sh) >> 16u);
        w[j] = exl3_decode_codebook_t<VARIANT>(st);
    }
}

/* Zero-SMEM, zero-__syncwarp() 2-register shuffle decoder for 9 <= BITS2 <= 16 (e.g. 6.0 bpw & 8.0 bpw!) */
template <uint32_t VARIANT, uint32_t BITS2>
static __device__ __forceinline__ void exl3_decode_lane8_const_2reg(
    const uint32_t* __restrict__ tile_u32,
    uint32_t lane,
    float (&w)[8])
{
    static_assert(BITS2 >= 9u && BITS2 <= 16u, "BITS2 must be in [9,16]");
    constexpr uint32_t n_u32     = BITS2 << 2u; /* 36..64 */
    constexpr uint32_t ring_bits = BITS2 << 7u; /* 128 * BITS2 */
    const uint32_t w_lo = ld_stream_u32(tile_u32, lane);
    const uint32_t w_hi = (lane + 32u < n_u32) ? ld_stream_u32(tile_u32, lane + 32u) : 0u;

    const uint32_t i_base = lane << 3u;
    const uint32_t end0   = ((i_base + 1u) * BITS2) >> 1u;
    const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
    const uint32_t wi0    = start0 >> 5u;
    const uint32_t bit0   = start0 & 31u;
    const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
    const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
    const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

    auto fetch = [&](uint32_t wi) -> uint32_t {
        const uint32_t a = __shfl_sync(0xffffffffu, w_lo, static_cast<int>(wi & 31u));
        const uint32_t b = __shfl_sync(0xffffffffu, w_hi, static_cast<int>(wi & 31u));
        return (wi < 32u) ? a : b;
    };
    const uint32_t w0 = fetch(wi0);
    const uint32_t w1 = fetch(wi1);
    const uint32_t w2 = fetch(wi2);
    const uint32_t w3 = fetch(wi3);

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t end_j = ((i_base + j + 1u) * BITS2) >> 1u;
        const uint32_t rel   = bit0 + (end_j - end0);
        const uint32_t widx  = rel >> 5u;
        const uint32_t hi    = (widx == 0u) ? w0 : ((widx == 1u) ? w1 : w2);
        const uint32_t lo    = (widx == 0u) ? w1 : ((widx == 1u) ? w2 : w3);
        const uint32_t sh    = rel & 31u;
        const uint16_t st    = static_cast<uint16_t>(__funnelshift_l(lo, hi, sh) >> 16u);
        w[j] = exl3_decode_codebook_t<VARIANT>(st);
    }
}

template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_lane8_generic(
    const uint16_t* __restrict__ tile_u16,
    uint32_t*       __restrict__ s_ring, /* 65 uint32s private to this warp */
    uint32_t lane,
    uint32_t bits2,
    float (&w)[8])
{
    if (bits2 <= 8u && ((reinterpret_cast<uintptr_t>(tile_u16) & 3ULL) == 0ULL)) {
        exl3_decode_lane8_le8<VARIANT>(reinterpret_cast<const uint32_t*>(tile_u16), lane, bits2, w);
        return;
    }
    const uint32_t n_u32 = bits2 << 2u; /* 8..64 */
    const uint32_t ring_bits = bits2 << 7u; /* 128 * bits2 */
    const bool vec16_ok = ((reinterpret_cast<uintptr_t>(tile_u16) & 15ULL) == 0ULL);
    if (vec16_ok) {
        if (lane < bits2) {
            const uint4 v = ld_stream_u4(reinterpret_cast<const uint4*>(tile_u16), lane);
            const uint32_t o = lane << 2u;
            s_ring[o + 0u] = v.x;
            s_ring[o + 1u] = v.y;
            s_ring[o + 2u] = v.z;
            s_ring[o + 3u] = v.w;
        }
    } else if ((reinterpret_cast<uintptr_t>(tile_u16) & 3ULL) == 0ULL) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(tile_u16);
        for (uint32_t i = lane; i < n_u32; i += 32u) {
            s_ring[i] = ld_stream_u32(p32, i);
        }
    } else {
        for (uint32_t i = lane; i < n_u32; i += 32u) {
            const uint32_t lo = static_cast<uint32_t>(ld_stream_u16(tile_u16, (i << 1u) + 0u));
            const uint32_t hi = static_cast<uint32_t>(ld_stream_u16(tile_u16, (i << 1u) + 1u));
            s_ring[i] = lo | (hi << 16u);
        }
    }
    __syncwarp();
    if (lane == 0u) s_ring[n_u32] = s_ring[0];
    __syncwarp();

    const uint32_t i_base = lane << 3u;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t end = ((i_base + j + 1u) * bits2) >> 1u;
        const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
        const uint32_t wi  = start >> 5u;
        const uint32_t bit = start & 31u;
        const uint32_t hi  = s_ring[wi];
        const uint32_t lo  = s_ring[wi + 1u];
        const uint16_t st  = static_cast<uint16_t>(__funnelshift_l(lo, hi, bit) >> 16u);
        w[j] = exl3_decode_codebook_t<VARIANT>(st);
    }
    __syncwarp();
}

/* M == 1 Ultra-High-BW Kernel (128 threads = 4 K-warps x multi-tn 100%-LDG.128.NA + L2::256B!).
 * - BITS2_SPEC == 0: 1-tn generic fallback for arbitrary bits2 in [2..16] or non-16B-aligned pointers.
 * - BITS2_SPEC in {4, 6, 7, 8, 12, 16}: software-pipelined 512B contiguous LDG.128.NA + L2::256B
 *   across adjacent tn tiles (TN_CTA=8 for b4, TN_CTA=4 for b6/b7/b8/b12, TN_CTA=2 for b16) ->
 *   saturates GB10 LPDDR5X (~250 GB/s = >91% peak on 4bpw) with literal 0-ULP invariance! */
template <uint32_t BITS2_SPEC>
struct Exl3M1Cfg {
    static constexpr uint32_t kTnCta =
        (BITS2_SPEC == 0u) ? 1u :
        (BITS2_SPEC == 4u) ? 8u : 4u;
    static constexpr int kMinBlocks =
        (BITS2_SPEC == 4u || BITS2_SPEC == 6u || BITS2_SPEC == 7u || BITS2_SPEC == 8u) ? 6 : 4;
    static constexpr bool kUseL256 = (BITS2_SPEC == 8u);
};

template <uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(128, Exl3M1Cfg<BITS2_SPEC>::kMinBlocks) void k_exl3_trellis_gemv_m1(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ x_h,
    float*          __restrict__ y_h,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K, uint32_t bits2)
{
    BE_PDL_ENTRY();
    constexpr uint32_t TN_CTA   = Exl3M1Cfg<BITS2_SPEC>::kTnCta;
    constexpr bool     USE_L256 = Exl3M1Cfg<BITS2_SPEC>::kUseL256;
    const uint32_t tn_base = blockIdx.x * TN_CTA;
    const uint32_t m0      = blockIdx.y;
    const uint32_t tk      = K >> 4u;
    const uint32_t tn      = N_pad >> 4u;

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ float    s_red[4][17];
        __shared__ uint32_t s_ring[4][65];
        if ((tn_base << 4u) < N_out && tn_base < tn && m0 < M) {
            const uint32_t tid   = threadIdx.x;
            const uint32_t warp  = tid >> 5u;
            const uint32_t lane  = tid & 31u;
            const uint32_t words = bits2 << 3u;
            const uint32_t k_off = (lane & 3u) << 1u;
            const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
            const uint16_t* base_trel = trellis + static_cast<size_t>(tn_base) * words;
            const float* xm = x_h + static_cast<size_t>(m0) * K;
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll 2
            for (uint32_t tk_idx = warp; tk_idx < tk; tk_idx += 4u) {
                float w[8];
                exl3_decode_lane8_generic<VARIANT>(
                    base_trel + static_cast<size_t>(tk_idx) * tile_stride_u16, s_ring[warp], lane, bits2, w);
                const uint32_t kb = (tk_idx << 4u) + k_off;
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                acc0 = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0))));
                acc1 = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1))));
            }
            const uint32_t tc0 = lane >> 2u;
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
            if ((lane & 3u) == 0u) {
                s_red[warp][tc0]      = acc0;
                s_red[warp][tc0 + 8u] = acc1;
            }
            __syncthreads();
            if (tid < 16u) {
                const uint32_t n_col = (tn_base << 4u) + tid;
                if (n_col < N_out) {
                    y_h[static_cast<size_t>(m0) * N_out + n_col] =
                        ((s_red[0][tid] + s_red[1][tid]) + s_red[2][tid]) + s_red[3][tid];
                }
            }
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = TN_CTA * n_u32;
        constexpr uint32_t max_u4    = TN_CTA * BITS2_SPEC;
        __shared__ __align__(16) uint32_t s_tile[4][slab_u32];
        __shared__ float s_red[TN_CTA][4][17];
        (void)bits2;

        if ((tn_base << 4u) < N_out && tn_base < tn && m0 < M) {
            const uint32_t tid   = threadIdx.x;
            const uint32_t warp  = tid >> 5u;
            const uint32_t lane  = tid & 31u;
            const uint32_t k_off = (lane & 3u) << 1u;
            const uint32_t n_tn  = min(TN_CTA, tn - tn_base);
            const uint32_t n_u4  = n_tn * BITS2_SPEC;
            const bool full_tn   = (n_tn == TN_CTA);
            const uint4* base_u4 = reinterpret_cast<const uint4*>(
                trellis + static_cast<size_t>(tn_base) * (BITS2_SPEC << 3u));
            const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;
            const float* xm = x_h + static_cast<size_t>(m0) * K;
            float a0[TN_CTA], a1[TN_CTA];
            #pragma unroll
            for (uint32_t t = 0u; t < TN_CTA; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

            const uint32_t i_base = lane << 3u;
            const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
            const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
            const uint32_t wi0    = start0 >> 5u;
            const uint32_t bit0   = start0 & 31u;
            const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
            const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
            const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

            auto ld_u4_sel = [&](const uint4* p, size_t idx) -> uint4 {
                if constexpr (USE_L256) return ld_stream_u4_l256(p, idx);
                else                    return ld_stream_u4(p, idx);
            };
            auto ld_slab = [&](uint32_t tki, uint4& va, uint4& vb) {
                const uint4* p = base_u4 + static_cast<size_t>(tki) * stride_u4;
                if constexpr (max_u4 == 32u) {
                    va = (full_tn || lane < n_u4) ? ld_u4_sel(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    va = (lane < n_u4) ? ld_u4_sel(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                }
                if constexpr (max_u4 > 32u) {
                    vb = (lane + 32u < n_u4) ? ld_u4_sel(p, lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
                }
            };

            auto decode_t = [&](uint32_t t, float2 xa, float2 xb) {
                float w[8];
                if constexpr (BITS2_SPEC == 8u) {
                    exl3_decode_lane8_bits8_word<VARIANT>(s_tile[warp][(t << 5u) + lane], lane, w);
                } else {
                    const uint32_t* st_p = &s_tile[warp][t * n_u32];
                    const uint32_t w0 = st_p[wi0];
                    const uint32_t w1 = st_p[wi1];
                    const uint32_t w2 = st_p[wi2];
                    const uint32_t w3 = (BITS2_SPEC > 8u) ? st_p[wi3] : 0u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t end_j = ((i_base + j + 1u) * BITS2_SPEC) >> 1u;
                        const uint32_t rel   = bit0 + (end_j - end0);
                        uint32_t hi, lo;
                        if constexpr (BITS2_SPEC <= 8u) {
                            hi = (rel < 32u) ? w0 : w1;
                            lo = (rel < 32u) ? w1 : w2;
                        } else {
                            const uint32_t widx = rel >> 5u;
                            hi = (widx == 0u) ? w0 : ((widx == 1u) ? w1 : w2);
                            lo = (widx == 0u) ? w1 : ((widx == 1u) ? w2 : w3);
                        }
                        const uint16_t state = static_cast<uint16_t>(__funnelshift_l(lo, hi, rel & 31u) >> 16u);
                        w[j] = exl3_decode_codebook_t<VARIANT>(state);
                    }
                }
                a0[t] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[t]))));
                a1[t] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[t]))));
            };

            auto proc_slab = [&](uint4 va, uint4 vb, uint32_t tki) {
                if constexpr (max_u4 == 32u) {
                    *reinterpret_cast<uint4*>(&s_tile[warp][lane << 2u]) = va;
                } else {
                    if (lane < max_u4) *reinterpret_cast<uint4*>(&s_tile[warp][lane << 2u]) = va;
                }
                if constexpr (max_u4 > 32u) {
                    if (lane + 32u < max_u4) *reinterpret_cast<uint4*>(&s_tile[warp][(lane + 32u) << 2u]) = vb;
                }
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + (tki << 4u) + k_off));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + (tki << 4u) + k_off + 8u));
                __syncwarp();
                #pragma unroll
                for (uint32_t t = 0u; t < TN_CTA; ++t) decode_t(t, xa, xb);
                __syncwarp();
            };

            if (warp < tk) {
                uint4 va_cur{}, vb_cur{};
                ld_slab(warp, va_cur, vb_cur);
                for (uint32_t tk_idx = warp; tk_idx < tk; tk_idx += 4u) {
                    uint4 va_nxt{}, vb_nxt{};
                    if (tk_idx + 4u < tk) ld_slab(tk_idx + 4u, va_nxt, vb_nxt);
                    proc_slab(va_cur, vb_cur, tk_idx);
                    va_cur = va_nxt; vb_cur = vb_nxt;
                }
            }

            const uint32_t tc0 = lane >> 2u;
            #pragma unroll
            for (uint32_t t = 0u; t < TN_CTA; ++t) {
                a0[t] += __shfl_xor_sync(0xffffffffu, a0[t], 1);
                a0[t] += __shfl_xor_sync(0xffffffffu, a0[t], 2);
                a1[t] += __shfl_xor_sync(0xffffffffu, a1[t], 1);
                a1[t] += __shfl_xor_sync(0xffffffffu, a1[t], 2);
                if ((lane & 3u) == 0u) {
                    s_red[t][warp][tc0]      = a0[t];
                    s_red[t][warp][tc0 + 8u] = a1[t];
                }
            }
            __syncthreads();
            if (tid < TN_CTA * 16u) {
                const uint32_t t     = tid >> 4u;
                const uint32_t tc    = tid & 15u;
                const uint32_t n_col = ((tn_base + t) << 4u) + tc;
                if (t < n_tn && n_col < N_out) {
                    y_h[static_cast<size_t>(m0) * N_out + n_col] =
                        ((s_red[t][0][tc] + s_red[t][1][tc]) + s_red[t][2][tc]) + s_red[t][3][tc];
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* M > 1 Multi-Row Kernel (MB in {4, 8, 16}, 4 adjacent tn tiles = 64 output cols/CTA, 512t = 16 warps).
 * - For BITS2_SPEC in {4, 6, 7, 8, 12, 16}: software-pipelined 100%-LDG.128.NA + L2::256B across
 *   all 16 warps (warp (tn_grp, kw) stages 4 contiguous tn tiles for step=tn_grp while prefetching
 *   the next 16-tk chunk into registers -> overlaps DRAM latency with FMA compute!).
 * - For BITS2_SPEC == 0: generic fallback for arbitrary bits2 or non-16B-aligned pointers.
 * - Preserves the EXACT 4-warp K-split and reduction order of M=1 -> literal 0-ULP! */
template <int MB, uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(512, ((BITS2_SPEC == 8u) || (BITS2_SPEC == 6u && MB == 4) || (BITS2_SPEC == 4u && MB == 4)) ? 2 : 1)
void k_exl3_trellis_gemv_mb(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ x_h,
    float*          __restrict__ y_h,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K, uint32_t bits2)
{
    static_assert(MB == 4 || MB == 8 || MB == 16, "MB must be in {4,8,16}");
    BE_PDL_ENTRY();

    const uint32_t tn_base = blockIdx.x << 2u; /* 4 adjacent tn tiles = 64 output cols/CTA */
    const uint32_t m0      = blockIdx.y * static_cast<uint32_t>(MB);
    const uint32_t tk      = K >> 4u;
    const uint32_t tn      = N_pad >> 4u;

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ __align__(16) union {
            float x[MB][16][16];
            float red[4][4][MB][16];
        } s_buf;
        __shared__ uint32_t s_ring[16][65];

        if ((tn_base << 4u) < N_out && tn_base < tn && m0 < M) {
            const uint32_t tid    = threadIdx.x;
            const uint32_t warp   = tid >> 5u;
            const uint32_t tn_grp = warp >> 2u;
            const uint32_t kw     = warp & 3u;
            const uint32_t lane   = tid & 31u;
            const uint32_t words  = bits2 << 3u;
            const uint32_t m_cnt  = min(static_cast<uint32_t>(MB), M - m0);
            const uint32_t k_off  = (lane & 3u) << 1u;
            const size_t   tile_stride_u16 = static_cast<size_t>(tn) * words;
            const uint32_t tni0   = tn_base + tn_grp;
            const bool     ok0    = (tni0 < tn) && ((tni0 << 4u) < N_out);
            const uint16_t* base_trel = trellis + static_cast<size_t>(ok0 ? tni0 : (tn - 1u)) * words;

            float acc0[MB], acc1[MB];
            #pragma unroll
            for (int u = 0; u < MB; ++u) { acc0[u] = 0.0f; acc1[u] = 0.0f; }

            const uint32_t f4_idx = tid & 63u;
            const uint32_t r_off  = tid >> 6u;
            const uint32_t s_tk   = f4_idx >> 2u;
            const uint32_t s_c4   = (f4_idx & 3u) << 2u;

            if (m_cnt < static_cast<uint32_t>(MB)) {
                for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 8u) {
                    const uint32_t u = ub + r_off;
                    if (u < static_cast<uint32_t>(MB)) {
                        *reinterpret_cast<float4*>(&s_buf.x[u][s_tk][s_c4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }

            for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                const bool k_ok = (g_k < K);
                for (uint32_t ub = 0u; ub < m_cnt; ub += 8u) {
                    const uint32_t u = ub + r_off;
                    if (u < m_cnt) {
                        float4 v4 = k_ok
                            ? __ldg(reinterpret_cast<const float4*>(x_h + static_cast<size_t>(m0 + u) * K + g_k))
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4*>(&s_buf.x[u][s_tk][s_c4]) = v4;
                    }
                }
                __syncthreads();

                if (ok0) {
                    #pragma unroll
                    for (uint32_t step = 0u; step < 4u; ++step) {
                        const uint32_t loc_tk = (step << 2u) + kw;
                        const uint32_t tk_idx = tk0 + loc_tk;
                        if (tk_idx < tk) {
                            float w[8];
                            exl3_decode_lane8_generic<VARIANT>(
                                base_trel + static_cast<size_t>(tk_idx) * tile_stride_u16, s_ring[warp], lane, bits2, w);
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float2 xa = *reinterpret_cast<const float2*>(&s_buf.x[u][loc_tk][k_off]);
                                const float2 xb = *reinterpret_cast<const float2*>(&s_buf.x[u][loc_tk][k_off + 8u]);
                                acc0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[u]))));
                                acc1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[u]))));
                            }
                        }
                    }
                }
                __syncthreads();
            }

            const uint32_t tc0 = lane >> 2u;
            if (ok0) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 1);
                    acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 2);
                    acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 1);
                    acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 2);
                    if ((lane & 3u) == 0u) {
                        s_buf.red[tn_grp][kw][u][tc0]      = acc0[u];
                        s_buf.red[tn_grp][kw][u][tc0 + 8u] = acc1[u];
                    }
                }
            }
            __syncthreads();

            const uint32_t tot_out = 4u * static_cast<uint32_t>(MB) * 16u;
            for (uint32_t idx = tid; idx < tot_out; idx += 512u) {
                const uint32_t tc    = idx & 15u;
                const uint32_t tmp   = idx >> 4u;
                const uint32_t u     = tmp % static_cast<uint32_t>(MB);
                const uint32_t tl    = tmp / static_cast<uint32_t>(MB);
                const uint32_t tni   = tn_base + tl;
                const uint32_t n_col = (tni << 4u) + tc;
                if (u < m_cnt && tni < tn && n_col < N_out) {
                    y_h[static_cast<size_t>(m0 + u) * N_out + n_col] =
                        ((s_buf.red[tl][0][u][tc] + s_buf.red[tl][1][u][tc])
                         + s_buf.red[tl][2][u][tc]) + s_buf.red[tl][3][u][tc];
                }
            }
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = 4u * n_u32;
        (void)bits2;

        __shared__ __align__(16) union {
            struct {
                float    x[MB][16][16];
                uint32_t t[4][4][slab_u32];
            } stage;
            float red[4][4][MB][16];
        } s_buf;

        if ((tn_base << 4u) < N_out && tn_base < tn && m0 < M) {
            const uint32_t tid    = threadIdx.x;
            const uint32_t warp   = tid >> 5u;
            const uint32_t tn_grp = warp >> 2u;
            const uint32_t kw     = warp & 3u;
            const uint32_t lane   = tid & 31u;
            const uint32_t m_cnt  = min(static_cast<uint32_t>(MB), M - m0);
            const uint32_t k_off  = (lane & 3u) << 1u;
            const uint32_t n_tn   = min(4u, tn - tn_base);
            const uint32_t n_u4   = n_tn * BITS2_SPEC;
            const uint4* base_u4  = reinterpret_cast<const uint4*>(
                trellis + static_cast<size_t>(tn_base) * (BITS2_SPEC << 3u));
            const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;

            float acc0[MB], acc1[MB];
            #pragma unroll
            for (int u = 0; u < MB; ++u) { acc0[u] = 0.0f; acc1[u] = 0.0f; }

            const uint32_t f4_idx = tid & 63u;
            const uint32_t r_off  = tid >> 6u;
            const uint32_t s_tk   = f4_idx >> 2u;
            const uint32_t s_c4   = (f4_idx & 3u) << 2u;

            if (m_cnt < static_cast<uint32_t>(MB)) {
                for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 8u) {
                    const uint32_t u = ub + r_off;
                    if (u < static_cast<uint32_t>(MB)) {
                        *reinterpret_cast<float4*>(&s_buf.stage.x[u][s_tk][s_c4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }

            auto ld_u4_mb = [&](const uint4* p, size_t idx) -> uint4 {
                if constexpr (BITS2_SPEC == 8u) return ld_stream_u4_l256(p, idx);
                else                            return ld_stream_u4(p, idx);
            };
            auto ld_t = [&](uint32_t tk_base, uint4& va, uint4& vb) {
                const uint32_t ld_tk = tk_base + (tn_grp << 2u) + kw;
                if (ld_tk < tk) {
                    const uint4* p = base_u4 + static_cast<size_t>(ld_tk) * stride_u4;
                    va = (lane < n_u4) ? ld_u4_mb(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (4u * BITS2_SPEC > 32u) {
                        vb = (lane + 32u < n_u4) ? ld_u4_mb(p, lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            uint4 va_cur{}, vb_cur{};
            ld_t(0u, va_cur, vb_cur);

            for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                const uint32_t ld_tk = tk0 + (tn_grp << 2u) + kw;
                if (ld_tk < tk) {
                    if (lane < n_u4) {
                        *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][lane << 2u]) = va_cur;
                    }
                    if constexpr (4u * BITS2_SPEC > 32u) {
                        if (lane + 32u < n_u4) {
                            *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][(lane + 32u) << 2u]) = vb_cur;
                        }
                    }
                }
                const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                const bool k_ok = (g_k < K);
                for (uint32_t ub = 0u; ub < m_cnt; ub += 8u) {
                    const uint32_t u = ub + r_off;
                    if (u < m_cnt) {
                        float4 v4 = k_ok
                            ? __ldg(reinterpret_cast<const float4*>(x_h + static_cast<size_t>(m0 + u) * K + g_k))
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4*>(&s_buf.stage.x[u][s_tk][s_c4]) = v4;
                    }
                }
                __syncthreads();

                uint4 va_nxt{}, vb_nxt{};
                if (tk0 + 16u < tk) ld_t(tk0 + 16u, va_nxt, vb_nxt);

                if (tn_grp < n_tn && ((tn_base + tn_grp) << 4u) < N_out) {
                    const uint32_t i_base = lane << 3u;
                    const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
                    const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
                    const uint32_t wi0    = start0 >> 5u;
                    const uint32_t bit0   = start0 & 31u;
                    const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
                    const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
                    const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;
                    auto do_step = [&](uint32_t step) {
                        const uint32_t loc_tk = (step << 2u) + kw;
                        if (tk0 + loc_tk < tk) {
                            float w[8];
                            if constexpr (BITS2_SPEC == 8u) {
                                const uint32_t wc = s_buf.stage.t[step][kw][(tn_grp << 5u) + lane];
                                exl3_decode_lane8_bits8_word<VARIANT>(wc, lane, w);
                            } else {
                                const uint32_t* st_p = &s_buf.stage.t[step][kw][tn_grp * n_u32];
                                const uint32_t w0 = st_p[wi0];
                                const uint32_t w1 = st_p[wi1];
                                const uint32_t w2 = st_p[wi2];
                                const uint32_t w3 = (BITS2_SPEC > 8u) ? st_p[wi3] : 0u;
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const uint32_t end_j = ((i_base + j + 1u) * BITS2_SPEC) >> 1u;
                                    const uint32_t rel   = bit0 + (end_j - end0);
                                    uint32_t hi, lo;
                                    if constexpr (BITS2_SPEC <= 8u) {
                                        hi = (rel < 32u) ? w0 : w1;
                                        lo = (rel < 32u) ? w1 : w2;
                                    } else {
                                        const uint32_t widx = rel >> 5u;
                                        hi = (widx == 0u) ? w0 : ((widx == 1u) ? w1 : w2);
                                        lo = (widx == 0u) ? w1 : ((widx == 1u) ? w2 : w3);
                                    }
                                    const uint16_t state = static_cast<uint16_t>(__funnelshift_l(lo, hi, rel & 31u) >> 16u);
                                    w[j] = exl3_decode_codebook_t<VARIANT>(state);
                                }
                            }
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                                const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                                acc0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[u]))));
                                acc1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[u]))));
                            }
                        }
                    };
                    if constexpr (MB == 16 && BITS2_SPEC == 8u) {
                        #pragma unroll 1
                        for (uint32_t step = 0u; step < 4u; ++step) do_step(step);
                    } else {
                        #pragma unroll
                        for (uint32_t step = 0u; step < 4u; ++step) do_step(step);
                    }
                }
                va_cur = va_nxt; vb_cur = vb_nxt;
                __syncthreads();
            }

            const uint32_t tc0 = lane >> 2u;
            if (tn_grp < n_tn && ((tn_base + tn_grp) << 4u) < N_out) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 1);
                    acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 2);
                    acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 1);
                    acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 2);
                    if ((lane & 3u) == 0u) {
                        s_buf.red[tn_grp][kw][u][tc0]      = acc0[u];
                        s_buf.red[tn_grp][kw][u][tc0 + 8u] = acc1[u];
                    }
                }
            }
            __syncthreads();

            const uint32_t tot_out = 4u * static_cast<uint32_t>(MB) * 16u;
            for (uint32_t idx = tid; idx < tot_out; idx += 512u) {
                const uint32_t tc    = idx & 15u;
                const uint32_t tmp   = idx >> 4u;
                const uint32_t u     = tmp % static_cast<uint32_t>(MB);
                const uint32_t tl    = tmp / static_cast<uint32_t>(MB);
                const uint32_t tni   = tn_base + tl;
                const uint32_t n_col = (tni << 4u) + tc;
                if (u < m_cnt && tni < tn && n_col < N_out) {
                    y_h[static_cast<size_t>(m0 + u) * N_out + n_col] =
                        ((s_buf.red[tl][0][u][tc] + s_buf.red[tl][1][u][tc])
                         + s_buf.red[tl][2][u][tc]) + s_buf.red[tl][3][u][tc];
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_exl3_trellis_gemv(
    const uint16_t* trellis,
    const float* x_h,
    float* y_h,
    uint32_t M, uint32_t N_pad, uint32_t K,
    uint32_t bits2, uint32_t variant,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true,
    uint32_t N_out = 0u)
{
    if (M == 0u || N_pad == 0u || K == 0u || (N_pad & 15u) != 0u || (K & 15u) != 0u) return cudaErrorInvalidValue;
    if (bits2 < 2u || bits2 > 16u || variant > 2u || !trellis || !x_h || !y_h) return cudaErrorInvalidValue;
    const uint32_t n_out = (N_out == 0u) ? N_pad : N_out;
    if (n_out > N_pad) return cudaErrorInvalidValue;

    const uint32_t tn_grid  = (n_out + 15u) >> 4u;
    const bool     aligned16 = ((reinterpret_cast<uintptr_t>(trellis) & 15ULL) == 0ULL);

    if (M == 1u) {
        auto launch_m1 = [&](auto b2_tag) -> cudaError_t {
            constexpr uint32_t B2     = decltype(b2_tag)::value;
            constexpr uint32_t TN_CTA = Exl3M1Cfg<B2>::kTnCta;
            const dim3 grid((tn_grid + TN_CTA - 1u) / TN_CTA, 1u);
            if (variant == 0u) return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl, k_exl3_trellis_gemv_m1<0u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
            if (variant == 1u) return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl, k_exl3_trellis_gemv_m1<1u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
            return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl, k_exl3_trellis_gemv_m1<2u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
        };
        if (aligned16) {
            if (bits2 == 8u)  return launch_m1(std::integral_constant<uint32_t, 8u>{});
            if (bits2 == 6u)  return launch_m1(std::integral_constant<uint32_t, 6u>{});
            if (bits2 == 7u)  return launch_m1(std::integral_constant<uint32_t, 7u>{});
            if (bits2 == 4u)  return launch_m1(std::integral_constant<uint32_t, 4u>{});
            if (bits2 == 12u) return launch_m1(std::integral_constant<uint32_t, 12u>{});
            if (bits2 == 16u) return launch_m1(std::integral_constant<uint32_t, 16u>{});
        }
        return launch_m1(std::integral_constant<uint32_t, 0u>{});
    }

    auto dispatch_mb_b2 = [&](auto mb_tag, auto b2_tag) -> cudaError_t {
        constexpr int      MB = decltype(mb_tag)::value;
        constexpr uint32_t B2 = decltype(b2_tag)::value;
        const dim3 grid((tn_grid + 3u) >> 2u, (M + static_cast<uint32_t>(MB) - 1u) / static_cast<uint32_t>(MB));
        if (variant == 0u) return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl, k_exl3_trellis_gemv_mb<MB, 0u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
        if (variant == 1u) return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl, k_exl3_trellis_gemv_mb<MB, 1u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
        return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl, k_exl3_trellis_gemv_mb<MB, 2u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
    };
    auto dispatch_mb = [&](auto mb_tag) -> cudaError_t {
        if (aligned16) {
            if (bits2 == 8u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 8u>{});
            if (bits2 == 6u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 6u>{});
            if (bits2 == 7u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 7u>{});
            if (bits2 == 4u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 4u>{});
            if (bits2 == 12u) return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 12u>{});
            if (bits2 == 16u) return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 16u>{});
        }
        return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 0u>{});
    };

    if (M <= 4u)      return dispatch_mb(std::integral_constant<int, 4>{});
    else if (M <= 8u) return dispatch_mb(std::integral_constant<int, 8>{});
    else              return dispatch_mb(std::integral_constant<int, 16>{});
}

/* ----------------------------------------------------------------------------
 * 1.4 GPU EXL3 Superblock 128x128 Decoder (BF16 Tile + Zero-Scratch Row-FP8!)
 *     512 threads/CTA (16 warps) for 2x SM occupancy on 68.6 KiB dynamic SMEM,
 *     0 bank conflicts across decode, column FWHT, row FWHT, AND output stores!
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ void exl3_warp_fwht128_strided32(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane)
{
    #pragma unroll
    for (uint32_t st = 1u; st < 32u; st <<= 1u) {
        const bool hi = ((lane & st) != 0u);
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(st));
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(st));
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(st));
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(st));
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    const float a0 = v0 + v1, b0 = v0 - v1;
    const float a1 = v2 + v3, b1 = v2 - v3;
    v0 = a0 + a1;
    v1 = b0 + b1;
    v2 = a0 - a1;
    v3 = b0 - b1;
}

template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_superblock_128x128_smem(
    const uint16_t* __restrict__ trellis,
    float*          __restrict__ s_blk,  /* [128 * 129] floats */
    uint32_t*       __restrict__ s_ring, /* [16 * 65] uint32s */
    uint32_t bk, uint32_t bn, uint32_t tn, uint32_t bits2)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u; /* 0..15 */
    const uint32_t lane  = tid & 31u;
    const uint32_t words = bits2 << 3u;
    uint32_t* my_ring    = s_ring + warp * 65u;

    /* Step 1: 16 warps decode 64 subtiles (4 subtiles per warp) */
    const uint32_t tr_base = (lane & 3u) << 1u;
    const uint32_t tc0     = lane >> 2u;
    const uint32_t tc1     = tc0 + 8u;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(trellis) & 3ULL) == 0ULL);

    for (uint32_t st = warp; st < 64u; st += 16u) {
        const uint32_t sk = st >> 3u;
        const uint32_t sn = st & 7u;
        const size_t tile_idx = static_cast<size_t>(bk * 8u + sk) * tn + (bn * 8u + sn);
        const uint16_t* pk = trellis + tile_idx * words;
        float w[8];
        if (aligned4 && bits2 == 8u) {
            exl3_decode_lane8_bits8<VARIANT>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 7u) {
            exl3_decode_lane8_const_le8<VARIANT, 7u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 12u) {
            exl3_decode_lane8_const_2reg<VARIANT, 12u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 16u) {
            exl3_decode_lane8_const_2reg<VARIANT, 16u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else {
            exl3_decode_lane8_generic<VARIANT>(pk, my_ring, lane, bits2, w);
        }
        const uint32_t r0 = sk * 16u + tr_base;
        const uint32_t c0 = sn * 16u + tc0;
        const uint32_t c1 = sn * 16u + tc1;
        s_blk[(r0 + 0u) * 129u + c0] = w[0];
        s_blk[(r0 + 1u) * 129u + c0] = w[1];
        s_blk[(r0 + 8u) * 129u + c0] = w[2];
        s_blk[(r0 + 9u) * 129u + c0] = w[3];
        s_blk[(r0 + 0u) * 129u + c1] = w[4];
        s_blk[(r0 + 1u) * 129u + c1] = w[5];
        s_blk[(r0 + 8u) * 129u + c1] = w[6];
        s_blk[(r0 + 9u) * 129u + c1] = w[7];
    }
    __syncthreads();

    /* Step 2: Column-wise FWHT-128 (16 warps x 8 cols, 0 bank conflicts!) */
    for (uint32_t nl = warp; nl < 128u; nl += 16u) {
        float v0 = s_blk[(lane +  0u) * 129u + nl];
        float v1 = s_blk[(lane + 32u) * 129u + nl];
        float v2 = s_blk[(lane + 64u) * 129u + nl];
        float v3 = s_blk[(lane + 96u) * 129u + nl];
        exl3_warp_fwht128_strided32(v0, v1, v2, v3, lane);
        s_blk[(lane +  0u) * 129u + nl] = v0;
        s_blk[(lane + 32u) * 129u + nl] = v1;
        s_blk[(lane + 64u) * 129u + nl] = v2;
        s_blk[(lane + 96u) * 129u + nl] = v3;
    }
    __syncthreads();

    /* Step 3: Row-wise FWHT-128 (16 warps x 8 rows, 0 bank conflicts!) */
    for (uint32_t kl = warp; kl < 128u; kl += 16u) {
        float* row = s_blk + kl * 129u;
        float v0 = row[lane +  0u];
        float v1 = row[lane + 32u];
        float v2 = row[lane + 64u];
        float v3 = row[lane + 96u];
        exl3_warp_fwht128_strided32(v0, v1, v2, v3, lane);
        row[lane +  0u] = v0;
        row[lane + 32u] = v1;
        row[lane + 64u] = v2;
        row[lane + 96u] = v3;
    }
    __syncthreads();
}

static constexpr size_t kExl3SuperblockSmemBytes = (128u * 129u + 16u * 65u) * sizeof(uint32_t); /* 70,208 bytes */

template <uint32_t VARIANT>
__global__ __launch_bounds__(512, 1) void k_exl3_decode_tile_bf16(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ su,
    const float*    __restrict__ sv,
    __nv_bfloat16*  __restrict__ dst_bf16,
    uint32_t N, uint32_t K, uint32_t n_off, uint32_t n_cnt, uint32_t bits2)
{
    BE_PDL_ENTRY();
    extern __shared__ uint32_t s_dyn[];
    float*    s_blk  = reinterpret_cast<float*>(s_dyn);
    uint32_t* s_ring = s_dyn + 128u * 129u;

    const uint32_t bn = (n_off >> 7u) + blockIdx.x;
    const uint32_t bk = blockIdx.y;
    const uint32_t n0 = bn << 7u;
    const uint32_t k0 = bk << 7u;
    if (n0 < N && k0 < K) {
        exl3_decode_superblock_128x128_smem<VARIANT>(trellis, s_blk, s_ring, bk, bn, N >> 4u, bits2);

        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const float su0 = su ? __ldg(&su[k0 + lane +  0u]) : 1.0f;
        const float su1 = su ? __ldg(&su[k0 + lane + 32u]) : 1.0f;
        const float su2 = su ? __ldg(&su[k0 + lane + 64u]) : 1.0f;
        const float su3 = su ? __ldg(&su[k0 + lane + 96u]) : 1.0f;

        /* 0-bank-conflict SMEM reads at lane + {0,32,64,96} + coalesced 64B BF16 stores! */
        for (uint32_t nl = warp; nl < 128u; nl += 16u) {
            const uint32_t gn = n0 + nl;
            if (gn >= n_off && gn < n_off + n_cnt) {
                const float sv_v = (sv ? __ldg(&sv[gn]) : 1.0f) * (1.0f / 128.0f);
                __nv_bfloat16* drow = dst_bf16 + static_cast<size_t>(gn - n_off) * K + k0;
                drow[lane +  0u] = __float2bfloat16_rn(s_blk[(lane +  0u) * 129u + nl] * su0 * sv_v);
                drow[lane + 32u] = __float2bfloat16_rn(s_blk[(lane + 32u) * 129u + nl] * su1 * sv_v);
                drow[lane + 64u] = __float2bfloat16_rn(s_blk[(lane + 64u) * 129u + nl] * su2 * sv_v);
                drow[lane + 96u] = __float2bfloat16_rn(s_blk[(lane + 96u) * 129u + nl] * su3 * sv_v);
            }
        }
    }
    BE_PDL_TAIL();
}

template <uint32_t VARIANT>
__global__ __launch_bounds__(512, 1) void k_exl3_fp8_pass1_amax(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ su,
    const float*    __restrict__ sv,
    float*          __restrict__ row_amax,
    uint32_t N, uint32_t K, uint32_t n_off, uint32_t n_cnt, uint32_t bits2)
{
    BE_PDL_ENTRY();
    extern __shared__ uint32_t s_dyn[];
    float*    s_blk  = reinterpret_cast<float*>(s_dyn);
    uint32_t* s_ring = s_dyn + 128u * 129u;

    const uint32_t bn = (n_off >> 7u) + blockIdx.x;
    const uint32_t bk = blockIdx.y;
    const uint32_t n0 = bn << 7u;
    const uint32_t k0 = bk << 7u;
    if (n0 < N && k0 < K) {
        exl3_decode_superblock_128x128_smem<VARIANT>(trellis, s_blk, s_ring, bk, bn, N >> 4u, bits2);

        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const float su0 = su ? __ldg(&su[k0 + lane +  0u]) : 1.0f;
        const float su1 = su ? __ldg(&su[k0 + lane + 32u]) : 1.0f;
        const float su2 = su ? __ldg(&su[k0 + lane + 64u]) : 1.0f;
        const float su3 = su ? __ldg(&su[k0 + lane + 96u]) : 1.0f;

        for (uint32_t nl = warp; nl < 128u; nl += 16u) {
            const uint32_t gn = n0 + nl;
            if (gn >= n_off && gn < n_off + n_cnt) {
                const float sv_v = (sv ? __ldg(&sv[gn]) : 1.0f) * (1.0f / 128.0f);
                const float a0 = fabsf(s_blk[(lane +  0u) * 129u + nl] * su0 * sv_v);
                const float a1 = fabsf(s_blk[(lane + 32u) * 129u + nl] * su1 * sv_v);
                const float a2 = fabsf(s_blk[(lane + 64u) * 129u + nl] * su2 * sv_v);
                const float a3 = fabsf(s_blk[(lane + 96u) * 129u + nl] * su3 * sv_v);
                const float mx = warp_max_f32(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
                if (lane == 0u && mx > 0.0f) {
                    atomicMax(reinterpret_cast<uint32_t*>(&row_amax[gn - n_off]), __float_as_uint(mx));
                }
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_exl3_fp8_finalize_sw(
    float* __restrict__ sw, uint32_t n_cnt)
{
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n_cnt) {
        const float amax = sw[i];
        sw[i] = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    }
    BE_PDL_TAIL();
}

template <uint32_t VARIANT>
__global__ __launch_bounds__(512, 1) void k_exl3_fp8_pass2_quant(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ su,
    const float*    __restrict__ sv,
    const float*    __restrict__ sw,
    __nv_fp8_e4m3*  __restrict__ w_fp8,
    uint32_t N, uint32_t K, uint32_t n_off, uint32_t n_cnt, uint32_t bits2)
{
    BE_PDL_ENTRY();
    extern __shared__ uint32_t s_dyn[];
    float*    s_blk  = reinterpret_cast<float*>(s_dyn);
    uint32_t* s_ring = s_dyn + 128u * 129u;

    const uint32_t bn = (n_off >> 7u) + blockIdx.x;
    const uint32_t bk = blockIdx.y;
    const uint32_t n0 = bn << 7u;
    const uint32_t k0 = bk << 7u;
    if (n0 < N && k0 < K) {
        exl3_decode_superblock_128x128_smem<VARIANT>(trellis, s_blk, s_ring, bk, bn, N >> 4u, bits2);

        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const float su0 = su ? __ldg(&su[k0 + lane +  0u]) : 1.0f;
        const float su1 = su ? __ldg(&su[k0 + lane + 32u]) : 1.0f;
        const float su2 = su ? __ldg(&su[k0 + lane + 64u]) : 1.0f;
        const float su3 = su ? __ldg(&su[k0 + lane + 96u]) : 1.0f;

        auto pack_warp32_bytes = [&](uint32_t b, uint32_t* dst_u32) {
            const uint32_t sh = (lane & 3u) << 3u;
            uint32_t p = b << sh;
            p |= __shfl_xor_sync(0xffffffffu, p, 1);
            p |= __shfl_xor_sync(0xffffffffu, p, 2);
            if ((lane & 3u) == 0u) dst_u32[lane >> 2u] = p;
        };

        for (uint32_t nl = warp; nl < 128u; nl += 16u) {
            const uint32_t gn = n0 + nl;
            if (gn >= n_off && gn < n_off + n_cnt) {
                const float sc     = __ldg(&sw[gn - n_off]);
                const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                const float factor = (sv ? __ldg(&sv[gn]) : 1.0f) * (1.0f / 128.0f) * inv_sc;
                uint32_t* drow = reinterpret_cast<uint32_t*>(
                    reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(gn - n_off) * K + k0);
                pack_warp32_bytes(f32_to_fp8_e4m3_u32(s_blk[(lane +  0u) * 129u + nl] * su0 * factor), drow +  0u);
                pack_warp32_bytes(f32_to_fp8_e4m3_u32(s_blk[(lane + 32u) * 129u + nl] * su1 * factor), drow +  8u);
                pack_warp32_bytes(f32_to_fp8_e4m3_u32(s_blk[(lane + 64u) * 129u + nl] * su2 * factor), drow + 16u);
                pack_warp32_bytes(f32_to_fp8_e4m3_u32(s_blk[(lane + 96u) * 129u + nl] * su3 * factor), drow + 24u);
            }
        }
    }
    BE_PDL_TAIL();
}

template <typename KernelFn>
inline cudaError_t exl3_set_dyn_smem_once(KernelFn fn) {
    return cudaFuncSetAttribute(
        reinterpret_cast<const void*>(fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kExl3SuperblockSmemBytes));
}

inline cudaError_t launch_exl3_decode_tile_bf16(
    const uint16_t* trellis,
    const float* su,
    const float* sv,
    __nv_bfloat16* dst_bf16,
    uint32_t N, uint32_t K,
    uint32_t n_off, uint32_t n_cnt,
    uint32_t bits2, uint32_t variant,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (N == 0u || K == 0u || (N & 127u) != 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    if (n_cnt == 0u || n_off + n_cnt > N || bits2 < 2u || bits2 > 16u || variant > 2u) return cudaErrorInvalidValue;
    if (!trellis || !dst_bf16) return cudaErrorInvalidValue;

    const uint32_t bn_start = n_off >> 7u;
    const uint32_t bn_end   = (n_off + n_cnt + 127u) >> 7u;
    const dim3 grid(bn_end - bn_start, K >> 7u);

    auto launch_v = [&](auto var_tag) -> cudaError_t {
        constexpr uint32_t V = decltype(var_tag)::value;
        static bool attr_set = false;
        if (!attr_set) {
            cudaError_t err = exl3_set_dyn_smem_once(k_exl3_decode_tile_bf16<V>);
            if (err != cudaSuccess) return err;
            attr_set = true;
        }
        return be_launch_pdl(stream, grid, dim3(512u), kExl3SuperblockSmemBytes, enable_pdl,
                             k_exl3_decode_tile_bf16<V>,
                             trellis, su, sv, dst_bf16, N, K, n_off, n_cnt, bits2);
    };

    if (variant == 0u) return launch_v(std::integral_constant<uint32_t, 0u>{});
    if (variant == 1u) return launch_v(std::integral_constant<uint32_t, 1u>{});
    return launch_v(std::integral_constant<uint32_t, 2u>{});
}

inline cudaError_t launch_exl3_precompute_sw(
    const uint16_t* trellis,
    const float* su,
    const float* sv,
    float* sw_out,
    uint32_t N, uint32_t K,
    uint32_t n_cnt,
    uint32_t bits2, uint32_t variant,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (N == 0u || K == 0u || (N & 127u) != 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    if (n_cnt == 0u || n_cnt > N || bits2 < 2u || bits2 > 16u || variant > 2u) return cudaErrorInvalidValue;
    if (!trellis || !sw_out) return cudaErrorInvalidValue;

    const dim3 grid((n_cnt + 127u) >> 7u, K >> 7u);
    cudaError_t err = cudaMemsetAsync(sw_out, 0, static_cast<size_t>(n_cnt) * sizeof(float), stream);
    if (err != cudaSuccess) return err;

    auto run_v = [&](auto var_tag) -> cudaError_t {
        constexpr uint32_t V = decltype(var_tag)::value;
        static bool attr_set = false;
        if (!attr_set) {
            cudaError_t e1 = exl3_set_dyn_smem_once(k_exl3_fp8_pass1_amax<V>);
            if (e1 != cudaSuccess) return e1;
            attr_set = true;
        }
        cudaError_t e = be_launch_pdl(stream, grid, dim3(512u), kExl3SuperblockSmemBytes, enable_pdl,
                                      k_exl3_fp8_pass1_amax<V>,
                                      trellis, su, sv, sw_out, N, K, 0u, n_cnt, bits2);
        if (e != cudaSuccess) return e;
        return be_launch_pdl(stream, dim3((n_cnt + 255u) >> 8u), dim3(256u), 0, enable_pdl,
                             k_exl3_fp8_finalize_sw, sw_out, n_cnt);
    };
    if (variant == 0u) return run_v(std::integral_constant<uint32_t, 0u>{});
    if (variant == 1u) return run_v(std::integral_constant<uint32_t, 1u>{});
    return run_v(std::integral_constant<uint32_t, 2u>{});
}

inline cudaError_t launch_exl3_dequant_to_fp8(
    const uint16_t* trellis,
    const float* su,
    const float* sv,
    __nv_fp8_e4m3* w_fp8,
    float* sw,
    uint32_t N, uint32_t K,
    uint32_t n_off, uint32_t n_cnt,
    uint32_t bits2, uint32_t variant,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true,
    const float* precomputed_sw = nullptr)
{
    if (N == 0u || K == 0u || (N & 127u) != 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    if (n_cnt == 0u || n_off + n_cnt > N || bits2 < 2u || bits2 > 16u || variant > 2u) return cudaErrorInvalidValue;
    if (!trellis || !w_fp8 || !sw) return cudaErrorInvalidValue;

    const uint32_t bn_start = n_off >> 7u;
    const uint32_t bn_end   = (n_off + n_cnt + 127u) >> 7u;
    const dim3 grid(bn_end - bn_start, K >> 7u);

    if (precomputed_sw) {
        cudaError_t err = cudaMemcpyAsync(sw, precomputed_sw + n_off, static_cast<size_t>(n_cnt) * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return err;
        auto run_p2 = [&](auto var_tag) -> cudaError_t {
            constexpr uint32_t V = decltype(var_tag)::value;
            static bool attr_set = false;
            if (!attr_set) {
                cudaError_t e2 = exl3_set_dyn_smem_once(k_exl3_fp8_pass2_quant<V>);
                if (e2 != cudaSuccess) return e2;
                attr_set = true;
            }
            return be_launch_pdl(stream, grid, dim3(512u), kExl3SuperblockSmemBytes, enable_pdl,
                                 k_exl3_fp8_pass2_quant<V>,
                                 trellis, su, sv, sw, w_fp8, N, K, n_off, n_cnt, bits2);
        };
        if (variant == 0u) return run_p2(std::integral_constant<uint32_t, 0u>{});
        if (variant == 1u) return run_p2(std::integral_constant<uint32_t, 1u>{});
        return run_p2(std::integral_constant<uint32_t, 2u>{});
    }

    cudaError_t err = cudaMemsetAsync(sw, 0, static_cast<size_t>(n_cnt) * sizeof(float), stream);
    if (err != cudaSuccess) return err;

    auto run_v = [&](auto var_tag) -> cudaError_t {
        constexpr uint32_t V = decltype(var_tag)::value;
        static bool attr_set = false;
        if (!attr_set) {
            cudaError_t e1 = exl3_set_dyn_smem_once(k_exl3_fp8_pass1_amax<V>);
            if (e1 != cudaSuccess) return e1;
            cudaError_t e2 = exl3_set_dyn_smem_once(k_exl3_fp8_pass2_quant<V>);
            if (e2 != cudaSuccess) return e2;
            attr_set = true;
        }
        cudaError_t e = be_launch_pdl(stream, grid, dim3(512u), kExl3SuperblockSmemBytes, enable_pdl,
                                      k_exl3_fp8_pass1_amax<V>,
                                      trellis, su, sv, sw, N, K, n_off, n_cnt, bits2);
        if (e != cudaSuccess) return e;
        e = be_launch_pdl(stream, dim3((n_cnt + 255u) >> 8u), dim3(256u), 0, enable_pdl,
                          k_exl3_fp8_finalize_sw, sw, n_cnt);
        if (e != cudaSuccess) return e;
        return be_launch_pdl(stream, grid, dim3(512u), kExl3SuperblockSmemBytes, enable_pdl,
                             k_exl3_fp8_pass2_quant<V>,
                             trellis, su, sv, sw, w_fp8, N, K, n_off, n_cnt, bits2);
    };

    if (variant == 0u) return run_v(std::integral_constant<uint32_t, 0u>{});
    if (variant == 1u) return run_v(std::integral_constant<uint32_t, 1u>{});
    return run_v(std::integral_constant<uint32_t, 2u>{});
}

} // namespace bloodengine::spark::exl3

/* ============================================================================
 * SUBSYSTEM 2: High-Speed M=1..16+ DP4A GGUF Decode (`namespace bloodengine::spark::gguf_dp4a`)
 * ============================================================================ */

namespace bloodengine::spark::gguf_dp4a {

using namespace bloodengine::spark::exl3_gguf_detail;

template <typename KernelFn, typename... Args>
inline cudaError_t be_launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t shared_mem_bytes,
    bool enable_pdl,
    KernelFn kernel,
    Args... args)
{
    return launch_pdl_impl(stream, grid, block, shared_mem_bytes, enable_pdl, kernel, args...);
}

/* Self-contained GGUF block layouts (byte-identical to spark_engine_kernels.cuh::EngGguf* & be_gguf_iq_grids.h) */
struct GgufQ40   { uint16_t d; uint8_t qs[16]; };
struct GgufQ41   { uint16_t d; uint16_t m; uint8_t qs[16]; };
struct GgufQ50   { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct GgufQ51   { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; };
struct GgufQ80   { uint16_t d; int8_t  qs[32]; };
struct GgufIQ4NL { uint16_t d; uint8_t qs[16]; };
struct GgufMXFP4 { uint8_t  e; uint8_t qs[16]; };
struct GgufQ2K   { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };
struct GgufQ3K   { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct GgufIQ3S  { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
struct GgufIQ4XS { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct GgufQ4K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct GgufQ5K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct GgufQ6K   { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };

static_assert(sizeof(GgufQ40)   ==  18, "GgufQ40 must be 18 bytes");
static_assert(sizeof(GgufQ41)   ==  20, "GgufQ41 must be 20 bytes");
static_assert(sizeof(GgufQ50)   ==  22, "GgufQ50 must be 22 bytes");
static_assert(sizeof(GgufQ51)   ==  24, "GgufQ51 must be 24 bytes");
static_assert(sizeof(GgufQ80)   ==  34, "GgufQ80 must be 34 bytes");
static_assert(sizeof(GgufIQ4NL) ==  18, "GgufIQ4NL must be 18 bytes");
static_assert(sizeof(GgufMXFP4) ==  17, "GgufMXFP4 must be 17 bytes");
static_assert(sizeof(GgufQ2K)   ==  84, "GgufQ2K must be 84 bytes");
static_assert(sizeof(GgufQ3K)   == 110, "GgufQ3K must be 110 bytes");
static_assert(sizeof(GgufIQ3S)  == 110, "GgufIQ3S must be 110 bytes");
static_assert(sizeof(GgufIQ4XS) == 136, "GgufIQ4XS must be 136 bytes");
static_assert(sizeof(GgufQ4K)   == 144, "GgufQ4K must be 144 bytes");
static_assert(sizeof(GgufQ5K)   == 176, "GgufQ5K must be 176 bytes");
static_assert(sizeof(GgufQ6K)   == 210, "GgufQ6K must be 210 bytes");

__host__ __device__ __forceinline__ uint32_t gguf_q8_g32_groups(uint32_t K) {
    return (K + 31u) >> 5u;
}

__host__ __device__ __forceinline__ uint32_t gguf_q8_g32_row_bytes(uint32_t K) {
    return (K + 31u) & ~31u;
}

/* ----------------------------------------------------------------------------
 * 2.0 Activation Quantizer: F32 [M, K] -> Q8-g32 (x_q8, x_sc, x_sum)
 * ---------------------------------------------------------------------------- */
static __device__ __forceinline__ void gguf_warp_quant_g32_store(
    float v,
    int32_t* __restrict__ x_q8_g_i32,
    float*   __restrict__ x_sc_ptr,
    float*   __restrict__ x_sum_ptr,
    uint32_t lane)
{
    const float amax   = warp_max_f32(fabsf(v));
    const float sc     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int   q      = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_sc, -127.0f), 127.0f)) : 0;
    const int   sum_q  = warp_sum_i32(q);

    const uint32_t sh = (lane & 3u) << 3u;
    uint32_t p = (static_cast<uint32_t>(q) & 0xFFu) << sh;
    p |= __shfl_xor_sync(0xffffffffu, p, 1);
    p |= __shfl_xor_sync(0xffffffffu, p, 2);

    if ((lane & 3u) == 0u) {
        x_q8_g_i32[lane >> 2u] = static_cast<int32_t>(p);
    }
    if (lane == 0u) {
        *x_sc_ptr  = sc;
        *x_sum_ptr = sc * static_cast<float>(sum_q);
    }
}

__global__ __launch_bounds__(256, 4) void k_gguf_quant_x_q8_g32(
    const float* __restrict__ x_f32,
    int8_t*      __restrict__ x_q8,
    float*       __restrict__ x_sc,
    float*       __restrict__ x_sum,
    uint32_t M, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t m     = blockIdx.y;
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n_g32 = (K + 31u) >> 5u;
    const uint32_t g     = blockIdx.x * 8u + warp;

    if (m < M && g < n_g32) {
        const uint32_t c = (g << 5u) + lane;
        const float v = (c < K) ? x_f32[static_cast<size_t>(m) * K + c] : 0.0f;
        int32_t* xq_row = reinterpret_cast<int32_t*>(x_q8) + (static_cast<size_t>(m) * n_g32 + g) * 8ULL;
        gguf_warp_quant_g32_store(
            v, xq_row,
            &x_sc[static_cast<size_t>(m) * n_g32 + g],
            &x_sum[static_cast<size_t>(m) * n_g32 + g],
            lane);
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_quant_x_q8_g32(
    const float* x_f32,
    int8_t* x_q8,
    float* x_sc,
    float* x_sum,
    uint32_t M, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || K == 0u || !x_f32 || !x_q8 || !x_sc || !x_sum) return cudaErrorInvalidValue;
    const uint32_t n_g32 = gguf_q8_g32_groups(K);
    const dim3 grid((n_g32 + 7u) >> 3u, M);
    return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                         k_gguf_quant_x_q8_g32, x_f32, x_q8, x_sc, x_sum, M, K);
}

/* ----------------------------------------------------------------------------
 * Shared DP4A Helpers & Vectorized int4 Bank-Conflict-Free SMEM Staging
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ int gguf_dp4a_4(
    int32_t q0, int32_t q1, int32_t q2, int32_t q3, int4 x)
{
    int d = 0;
    d = __dp4a(q0, x.x, d);
    d = __dp4a(q1, x.y, d);
    d = __dp4a(q2, x.z, d);
    d = __dp4a(q3, x.w, d);
    return d;
}

static __device__ __forceinline__ void gguf_k45_unpack_scales(
    uint4 hdr, uint32_t grp, uint32_t half,
    float& sc0, float& sc1, float& mn0_eff, float& mn1_eff)
{
    const float d    = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16u));

    const uint32_t sc_lo4 = hdr.y & 0x3F3F3F3Fu;
    const uint32_t mn_lo4 = hdr.z & 0x3F3F3F3Fu;
    const uint32_t sc_hi4 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2u) & 0x30303030u);
    const uint32_t mn_hi4 = ((hdr.w >> 4u) & 0x0F0F0F0Fu) | ((hdr.z >> 2u) & 0x30303030u);

    const uint32_t sc_w = (grp < 2u) ? sc_lo4 : sc_hi4;
    const uint32_t mn_w = (grp < 2u) ? mn_lo4 : mn_hi4;
    const uint32_t sh   = (grp & 1u) << 4u;
    const uint32_t s0   = (sc_w >> sh) & 0xFFu;
    const uint32_t s1   = (sc_w >> (sh + 8u)) & 0xFFu;
    const uint32_t m0   = (mn_w >> sh) & 0xFFu;
    const uint32_t m1   = (mn_w >> (sh + 8u)) & 0xFFu;

    sc0 = d * static_cast<float>(s0);
    sc1 = d * static_cast<float>(s1);
    const float neg_mask = (half == 0u) ? -dmin : 0.0f;
    mn0_eff = neg_mask * static_cast<float>(m0);
    mn1_eff = neg_mask * static_cast<float>(m1);
}

/* Pure-register PRMT+LOP3 IQ4_NL 4-nibble LUT lookup (ZERO memory LUT access!) */
static __device__ __forceinline__ int32_t gguf_iq4nl_lut4(uint32_t nib4_in_bytes) {
    constexpr uint32_t kL0 = 0xBFAD9881u; /* -127, -104, -83, -65 */
    constexpr uint32_t kL1 = 0xF6EADDCFu; /*  -49,  -35, -22, -10 */
    constexpr uint32_t kL2 = 0x26190D01u; /*    1,   13,  25,  38 */
    constexpr uint32_t kL3 = 0x71594535u; /*   53,   69,  89, 113 */
    uint32_t t = nib4_in_bytes & 0x07070707u;
    t |= (t >> 4u);
    const uint32_t sel = __byte_perm(t, 0u, 0x7720u);
    const uint32_t lo8 = __byte_perm(kL0, kL1, sel);
    const uint32_t hi8 = __byte_perm(kL2, kL3, sel);
    const uint32_t hi_mask = ((nib4_in_bytes & 0x08080808u) >> 3u) * 0xFFu;
    return static_cast<int32_t>((lo8 & ~hi_mask) | (hi8 & hi_mask));
}

/* Pure-register PRMT+LOP3 OCP MXFP4 (2x E2M1 integer LUT: {0,1,2,3,4,6,8,12} & negatives) */
static __device__ __forceinline__ int32_t gguf_mxfp4_lut4(uint32_t nib4_in_bytes) {
    constexpr uint32_t kL0 = 0x03020100u; /*  0,  1,  2,   3 */
    constexpr uint32_t kL1 = 0x0C080604u; /*  4,  6,  8,  12 */
    constexpr uint32_t kL2 = 0xFDFEFF00u; /*  0, -1, -2,  -3 */
    constexpr uint32_t kL3 = 0xF4F8FAFCu; /* -4, -6, -8, -12 */
    uint32_t t = nib4_in_bytes & 0x07070707u;
    t |= (t >> 4u);
    const uint32_t sel = __byte_perm(t, 0u, 0x7720u);
    const uint32_t lo8 = __byte_perm(kL0, kL1, sel);
    const uint32_t hi8 = __byte_perm(kL2, kL3, sel);
    const uint32_t hi_mask = ((nib4_in_bytes & 0x08080808u) >> 3u) * 0xFFu;
    return static_cast<int32_t>((lo8 & ~hi_mask) | (hi8 & hi_mask));
}

/* Expand 4 high bits (b0..b3 in nib4) into bit-4 (0x10) of 4 bytes in 2 instructions (Q5_0 / Q5_1) */
static __device__ __forceinline__ uint32_t gguf_expand_4bits_to_b4(uint32_t nib4) {
    return ((nib4 & 0x0Fu) * 0x02040810u) & 0x10101010u;
}

/* Apply 4 sign bits (1 = negate, 0 = keep) to 4 non-zero odd magnitudes {1..15} packed in uint32 (IQ3_S) */
static __device__ __forceinline__ int32_t gguf_iq3s_apply_signs(uint32_t mag4, uint32_t sn4) {
    const uint32_t m_bit = ((sn4 & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m_neg = m_bit * 0xFFu;
    return static_cast<int32_t>((mag4 ^ m_neg) + m_bit);
}

/* Standard IQ3_S 512-entry magnitude lattice table (bit-exact with be_gguf_iq_grids.h::iq3s) */
[[maybe_unused]] static __device__ __constant__ uint32_t kGgufIq3sGrid[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

template <int MB>
struct GgufK45Smem {
    int32_t xq_lo[MB][16][8]; /* even g32 -> 0 LDS.128 bank conflicts */
    int32_t xq_hi[MB][16][8]; /* odd  g32 -> 0 LDS.128 bank conflicts */
    float   xsc[MB][32];
    float   xsum[MB][32];
};

template <int MB>
static __device__ __forceinline__ void gguf_k45_zero_unused(
    GgufK45Smem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t i4_idx = tid & 63u;
        const uint32_t r_off  = tid >> 6u; /* 0..3 */
        const uint32_t lg     = i4_idx >> 1u;
        const uint32_t lh     = (i4_idx & 1u) << 2u;
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 4u) {
            const uint32_t u = ub + r_off;
            if (u < static_cast<uint32_t>(MB)) {
                if ((lg & 1u) != 0u) *reinterpret_cast<int4*>(&sm.xq_hi[u][lg >> 1u][lh]) = make_int4(0, 0, 0, 0);
                else                 *reinterpret_cast<int4*>(&sm.xq_lo[u][lg >> 1u][lh]) = make_int4(0, 0, 0, 0);
                if (lh == 0u) { sm.xsc[u][lg] = 0.0f; sm.xsum[u][lg] = 0.0f; }
            }
        }
    }
}

/* Vectorized 128-bit int4 cooperative SMEM load: 256 threads load 4 rows simultaneously! */
template <int MB>
static __device__ __forceinline__ void gguf_k45_load_smem(
    GgufK45Smem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g32_0, uint32_t tid)
{
    const uint32_t i4_idx = tid & 63u;    /* 0..63 int4 within 32 g32 groups */
    const uint32_t r_off  = tid >> 6u;    /* 0..3 rows in parallel */
    const uint32_t lg     = i4_idx >> 1u; /* 0..31 */
    const uint32_t lh     = (i4_idx & 1u) << 2u; /* 0 or 4 */
    const uint32_t gg     = g32_0 + lg;
    const bool     ok     = (gg < n_g32);
    const uint32_t pair   = lg >> 1u;
    const bool     is_hi  = ((lg & 1u) != 0u);

    for (uint32_t ub = 0u; ub < m_cnt; ub += 4u) {
        const uint32_t u = ub + r_off;
        if (u < m_cnt) {
            const size_t r_g = static_cast<size_t>(m0 + u) * n_g32 + gg;
            const int4 xv = ok
                ? __ldg(reinterpret_cast<const int4*>(x_i32 + r_g * 8ULL + lh))
                : make_int4(0, 0, 0, 0);
            if (is_hi) *reinterpret_cast<int4*>(&sm.xq_hi[u][pair][lh]) = xv;
            else       *reinterpret_cast<int4*>(&sm.xq_lo[u][pair][lh]) = xv;
            if (lh == 0u) {
                sm.xsc[u][lg]  = ok ? __ldg(&x_sc[r_g])  : 0.0f;
                sm.xsum[u][lg] = ok ? __ldg(&x_sum[r_g]) : 0.0f;
            }
        }
    }
}

template <int MB>
struct GgufK6Smem {
    int32_t xq_a[MB][16][8]; /* (g32 & 2) == 0 */
    int32_t xq_b[MB][16][8]; /* (g32 & 2) != 0 */
    float   xsc[MB][32];
};

template <int MB>
static __device__ __forceinline__ void gguf_k6_zero_unused(
    GgufK6Smem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t i4_idx = tid & 63u;
        const uint32_t r_off  = tid >> 6u;
        const uint32_t lg     = i4_idx >> 1u;
        const uint32_t lh     = (i4_idx & 1u) << 2u;
        const uint32_t slot   = ((lg >> 2u) << 1u) | (lg & 1u);
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 4u) {
            const uint32_t u = ub + r_off;
            if (u < static_cast<uint32_t>(MB)) {
                if ((lg & 2u) != 0u) *reinterpret_cast<int4*>(&sm.xq_b[u][slot][lh]) = make_int4(0, 0, 0, 0);
                else                 *reinterpret_cast<int4*>(&sm.xq_a[u][slot][lh]) = make_int4(0, 0, 0, 0);
                if (lh == 0u) sm.xsc[u][lg] = 0.0f;
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_k6_load_smem(
    GgufK6Smem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g32_0, uint32_t tid)
{
    const uint32_t i4_idx = tid & 63u;
    const uint32_t r_off  = tid >> 6u;
    const uint32_t lg     = i4_idx >> 1u;
    const uint32_t lh     = (i4_idx & 1u) << 2u;
    const uint32_t gg     = g32_0 + lg;
    const bool     ok     = (gg < n_g32);
    const uint32_t slot   = ((lg >> 2u) << 1u) | (lg & 1u);
    const bool     is_b   = ((lg & 2u) != 0u);

    for (uint32_t ub = 0u; ub < m_cnt; ub += 4u) {
        const uint32_t u = ub + r_off;
        if (u < m_cnt) {
            const size_t r_g = static_cast<size_t>(m0 + u) * n_g32 + gg;
            const int4 xv = ok
                ? __ldg(reinterpret_cast<const int4*>(x_i32 + r_g * 8ULL + lh))
                : make_int4(0, 0, 0, 0);
            if (is_b) *reinterpret_cast<int4*>(&sm.xq_b[u][slot][lh]) = xv;
            else      *reinterpret_cast<int4*>(&sm.xq_a[u][slot][lh]) = xv;
            if (lh == 0u) sm.xsc[u][lg] = ok ? __ldg(&x_sc[r_g]) : 0.0f;
        }
    }
}

template <int MB>
struct GgufB32Smem {
    int32_t xq_lo[MB][32][4];
    int32_t xq_hi[MB][32][4];
    float   xsc[MB][32];
};

template <int MB>
struct GgufB32MinSmem {
    int32_t xq_lo[MB][32][4];
    int32_t xq_hi[MB][32][4];
    float   xsc[MB][32];
    float   xsum[MB][32];
};

template <int MB>
static __device__ __forceinline__ void gguf_b32_min_zero_unused(
    GgufB32MinSmem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t i4_idx = tid & 63u;
        const uint32_t r_off  = tid >> 6u;
        const uint32_t lg     = i4_idx >> 1u;
        const bool     is_hi  = ((i4_idx & 1u) != 0u);
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 4u) {
            const uint32_t u = ub + r_off;
            if (u < static_cast<uint32_t>(MB)) {
                if (is_hi) *reinterpret_cast<int4*>(&sm.xq_hi[u][lg][0]) = make_int4(0, 0, 0, 0);
                else       *reinterpret_cast<int4*>(&sm.xq_lo[u][lg][0]) = make_int4(0, 0, 0, 0);
                if (!is_hi) { sm.xsc[u][lg] = 0.0f; sm.xsum[u][lg] = 0.0f; }
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_b32_min_load_smem(
    GgufB32MinSmem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g32_0, uint32_t tid)
{
    const uint32_t i4_idx = tid & 63u;
    const uint32_t r_off  = tid >> 6u;
    const uint32_t lg     = i4_idx >> 1u;
    const uint32_t lh     = (i4_idx & 1u) << 2u;
    const uint32_t gg     = g32_0 + lg;
    const bool     ok     = (gg < n_g32);

    for (uint32_t ub = 0u; ub < m_cnt; ub += 4u) {
        const uint32_t u = ub + r_off;
        if (u < m_cnt) {
            const size_t r_g = static_cast<size_t>(m0 + u) * n_g32 + gg;
            const int4 xv = ok
                ? __ldg(reinterpret_cast<const int4*>(x_i32 + r_g * 8ULL + lh))
                : make_int4(0, 0, 0, 0);
            if (lh == 0u) {
                *reinterpret_cast<int4*>(&sm.xq_lo[u][lg][0]) = xv;
                sm.xsc[u][lg]  = ok ? __ldg(&x_sc[r_g])  : 0.0f;
                sm.xsum[u][lg] = ok ? __ldg(&x_sum[r_g]) : 0.0f;
            } else {
                *reinterpret_cast<int4*>(&sm.xq_hi[u][lg][0]) = xv;
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_b32_zero_unused(
    GgufB32Smem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t i4_idx = tid & 63u;
        const uint32_t r_off  = tid >> 6u;
        const uint32_t lg     = i4_idx >> 1u;
        const bool     is_hi  = ((i4_idx & 1u) != 0u);
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 4u) {
            const uint32_t u = ub + r_off;
            if (u < static_cast<uint32_t>(MB)) {
                if (is_hi) *reinterpret_cast<int4*>(&sm.xq_hi[u][lg][0]) = make_int4(0, 0, 0, 0);
                else       *reinterpret_cast<int4*>(&sm.xq_lo[u][lg][0]) = make_int4(0, 0, 0, 0);
                if (!is_hi) sm.xsc[u][lg] = 0.0f;
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_b32_load_smem(
    GgufB32Smem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g32_0, uint32_t tid)
{
    const uint32_t i4_idx = tid & 63u;
    const uint32_t r_off  = tid >> 6u;
    const uint32_t lg     = i4_idx >> 1u;
    const uint32_t lh     = (i4_idx & 1u) << 2u;
    const uint32_t gg     = g32_0 + lg;
    const bool     ok     = (gg < n_g32);

    for (uint32_t ub = 0u; ub < m_cnt; ub += 4u) {
        const uint32_t u = ub + r_off;
        if (u < m_cnt) {
            const size_t r_g = static_cast<size_t>(m0 + u) * n_g32 + gg;
            const int4 xv = ok
                ? __ldg(reinterpret_cast<const int4*>(x_i32 + r_g * 8ULL + lh))
                : make_int4(0, 0, 0, 0);
            if (lh == 0u) {
                *reinterpret_cast<int4*>(&sm.xq_lo[u][lg][0]) = xv;
                sm.xsc[u][lg] = ok ? __ldg(&x_sc[r_g]) : 0.0f;
            } else {
                *reinterpret_cast<int4*>(&sm.xq_hi[u][lg][0]) = xv;
            }
        }
    }
}

/* Coalesced 128-bit streaming load of 4 consecutive Q4_K blocks (576B = 36 uint4s) into
 * warp-private SMEM (152 uint32s = 608B, 16B aligned). Eliminates split-sector hdr+qs L2 overfetch
 * and handles both 16B-aligned and arbitrary 2B-aligned GGUF pointers in one fast path! */
static __device__ __forceinline__ uint32_t gguf_q4_k_stage4_smem(
    const GgufQ4K* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf) /* 152 uint32s (608B, 16B aligned) private to this warp */
{
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + b0);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (always even) */
    const uint32_t  n_u4   = (lead_b + n_blks * 144u + 15u) >> 4u;  /* <= 37 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = ld_stream_u4(src4, lane);
    }
    if (lane + 32u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 32u) << 2u]) = ld_stream_u4(src4, lane + 32u);
    }
    __syncwarp();
    return lead_b;
}

/* Coalesced 128-bit streaming load of 4 consecutive Q5_K blocks (704B = 44 uint4s) into
 * warp-private SMEM (184 uint32s = 736B, 16B aligned). */
static __device__ __forceinline__ uint32_t gguf_q5_k_stage4_smem(
    const GgufQ5K* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf) /* 184 uint32s (736B, 16B aligned) private to this warp */
{
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + b0);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (always even) */
    const uint32_t  n_u4   = (lead_b + n_blks * 176u + 15u) >> 4u;  /* <= 45 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = ld_stream_u4(src4, lane);
    }
    if (lane + 32u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 32u) << 2u]) = ld_stream_u4(src4, lane + 32u);
    }
    __syncwarp();
    return lead_b;
}

/* Coalesced 128-bit streaming load of 4 consecutive Q6_K blocks (840B) into warp-private SMEM
 * (224 uint32s = 896B). Eliminates ALL 2-byte unaligned loads & separate scales/d DRAM reads! */
static __device__ __forceinline__ uint32_t gguf_q6_k_stage4_smem(
    const GgufQ6K* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf) /* 224 uint32s private to this warp */
{
    const uint32_t n_blks  = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + b0);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (always even) */
    const uint32_t  n_u4   = (lead_b + n_blks * 210u + 15u) >> 4u;  /* <= 54 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        const uint4 v = ld_stream_u4(src4, lane);
        const uint32_t o = lane << 2u;
        s_buf[o + 0u] = v.x;
        s_buf[o + 1u] = v.y;
        s_buf[o + 2u] = v.z;
        s_buf[o + 3u] = v.w;
    }
    if (lane + 32u < n_u4) {
        const uint4 v = ld_stream_u4(src4, lane + 32u);
        const uint32_t o = (lane + 32u) << 2u;
        s_buf[o + 0u] = v.x;
        s_buf[o + 1u] = v.y;
        s_buf[o + 2u] = v.z;
        s_buf[o + 3u] = v.w;
    }
    __syncwarp();
    return lead_b;
}

/* ----------------------------------------------------------------------------
 * 2.1 Q4_K DP4A Kernel (M = 1..16+, Coalesced 128-bit Warp Staging, Literal 0-ULP!)
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ void gguf_q4_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w,
    uint32_t s, uint32_t grp, uint32_t half,
    int32_t (&ql)[4], int32_t (&qh)[4],
    float& sc0, float& sc1, float& mn0_eff, float& mn1_eff)
{
    const uint32_t blk_off = lead_b + blk_in_w * 144u;
    uint4 hdr, qs4;
    if (lead_b == 0u) {
        const uint4* b4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(s_buf) + blk_off);
        hdr = b4[0];
        qs4 = b4[1u + s];
    } else {
        hdr = smem_read_u4_align2(s_buf, blk_off);
        qs4 = smem_read_u4_align2(s_buf, blk_off + 16u + (s << 4u));
    }
    gguf_k45_unpack_scales(hdr, grp, half, sc0, sc1, mn0_eff, mn1_eff);
    ql[0] = static_cast<int32_t>(qs4.x & 0x0F0F0F0Fu);
    ql[1] = static_cast<int32_t>(qs4.y & 0x0F0F0F0Fu);
    ql[2] = static_cast<int32_t>(qs4.z & 0x0F0F0F0Fu);
    ql[3] = static_cast<int32_t>(qs4.w & 0x0F0F0F0Fu);
    qh[0] = static_cast<int32_t>((qs4.x >> 4u) & 0x0F0F0F0Fu);
    qh[1] = static_cast<int32_t>((qs4.y >> 4u) & 0x0F0F0F0Fu);
    qh[2] = static_cast<int32_t>((qs4.z >> 4u) & 0x0F0F0F0Fu);
    qh[3] = static_cast<int32_t>((qs4.w >> 4u) & 0x0F0F0F0Fu);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q4_k(
    const GgufQ4K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t s        = lane & 7u;
    const uint32_t grp      = s >> 1u;
    const uint32_t half     = s & 1u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q4[8][152]; /* 4,864B warp-private 128-bit coalesced staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const GgufQ4K* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            const float*   x_sum_m0 = x_sum + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc_lo = 0.0f, xsc_hi = 0.0f, xsum_lo = 0.0f, xsum_hi = 0.0f;
                if (b_ok) {
                    const uint32_t g32_lo = (b << 3u) + (grp << 1u);
                    const uint32_t g32_hi = g32_lo + 1u;
                    x_lo    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (half << 2u)));
                    x_hi    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (half << 2u)));
                    xsc_lo  = __ldg(&x_sc_m0[g32_lo]);
                    xsc_hi  = __ldg(&x_sc_m0[g32_hi]);
                    xsum_lo = __ldg(&x_sum_m0[g32_lo]);
                    xsum_hi = __ldg(&x_sum_m0[g32_hi]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q4_k_stage4_smem(wr[r], b0, bpr, lane, s_q4[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1, mn0_eff, mn1_eff;
                        gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, ql, qh, sc0, sc1, mn0_eff, mn1_eff);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        acc[r][0] = fmaf(static_cast<float>(dot_lo), sc0 * xsc_lo,
                                    fmaf(static_cast<float>(dot_hi), sc1 * xsc_hi,
                                    fmaf(mn0_eff, xsum_lo, fmaf(mn1_eff, xsum_hi, acc[r][0]))));
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufK45Smem<MB> sm;
            gguf_k45_zero_unused<MB>(sm, m_cnt, tid);
            const uint32_t pair_loc = (blk_in_w << 2u) + grp;
            const uint32_t g32_lo_l = pair_loc << 1u;
            const uint32_t g32_hi_l = g32_lo_l + 1u;
            const uint32_t h_off    = half << 2u;

            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_k45_load_smem<MB>(sm, x_i32, x_sc, x_sum, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float sc0[RPW], sc1[RPW], mn0_eff[RPW], mn1_eff[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q4_k_stage4_smem(wr[r], b0, bpr, lane, s_q4[warp]);
                    if (b_ok) {
                        gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half,
                                                   ql[r], qh[r], sc0[r], sc1[r], mn0_eff[r], mn1_eff[r]);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][pair_loc][h_off]);
                        const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][pair_loc][h_off]);
                        const float xsc_lo  = sm.xsc[u][g32_lo_l];
                        const float xsc_hi  = sm.xsc[u][g32_hi_l];
                        const float xsum_lo = sm.xsum[u][g32_lo_l];
                        const float xsum_hi = sm.xsum[u][g32_hi_l];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            const int dot_lo = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            const int dot_hi = gguf_dp4a_4(qh[r][0], qh[r][1], qh[r][2], qh[r][3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(dot_lo), sc0[r] * xsc_lo,
                                        fmaf(static_cast<float>(dot_hi), sc1[r] * xsc_hi,
                                        fmaf(mn0_eff[r], xsum_lo, fmaf(mn1_eff[r], xsum_hi, acc[r][u]))));
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q4_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !x_sum || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ4K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q4_k<1, 4>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q4_k<4, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q4_k<8, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q4_k<16, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.2 Q5_K DP4A Kernel (M = 1..16+, Coalesced 128-bit Warp Staging, Literal 0-ULP!)
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ void gguf_q5_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w,
    uint32_t s, uint32_t grp, uint32_t half,
    int32_t (&ql)[4], int32_t (&qh)[4],
    float& sc0, float& sc1, float& mn0_eff, float& mn1_eff)
{
    const uint32_t blk_off = lead_b + blk_in_w * 176u;
    uint4 hdr, qh4, qs4;
    if (lead_b == 0u) {
        const uint4* b4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(s_buf) + blk_off);
        hdr = b4[0];
        qh4 = b4[1u + half];
        qs4 = b4[3u + s];
    } else {
        hdr = smem_read_u4_align2(s_buf, blk_off);
        qh4 = smem_read_u4_align2(s_buf, blk_off + 16u + (half << 4u));
        qs4 = smem_read_u4_align2(s_buf, blk_off + 48u + (s << 4u));
    }
    gguf_k45_unpack_scales(hdr, grp, half, sc0, sc1, mn0_eff, mn1_eff);
    const uint32_t sh_lo = grp << 1u;
    const uint32_t sh_hi = sh_lo + 1u;
    ql[0] = static_cast<int32_t>((qs4.x & 0x0F0F0F0Fu) | (((qh4.x >> sh_lo) & 0x01010101u) << 4u));
    ql[1] = static_cast<int32_t>((qs4.y & 0x0F0F0F0Fu) | (((qh4.y >> sh_lo) & 0x01010101u) << 4u));
    ql[2] = static_cast<int32_t>((qs4.z & 0x0F0F0F0Fu) | (((qh4.z >> sh_lo) & 0x01010101u) << 4u));
    ql[3] = static_cast<int32_t>((qs4.w & 0x0F0F0F0Fu) | (((qh4.w >> sh_lo) & 0x01010101u) << 4u));
    qh[0] = static_cast<int32_t>(((qs4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> sh_hi) & 0x01010101u) << 4u));
    qh[1] = static_cast<int32_t>(((qs4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> sh_hi) & 0x01010101u) << 4u));
    qh[2] = static_cast<int32_t>(((qs4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> sh_hi) & 0x01010101u) << 4u));
    qh[3] = static_cast<int32_t>(((qs4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> sh_hi) & 0x01010101u) << 4u));
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q5_k(
    const GgufQ5K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t s        = lane & 7u;
    const uint32_t grp      = s >> 1u;
    const uint32_t half     = s & 1u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q5[8][184]; /* 5,888B warp-private 128-bit coalesced staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const GgufQ5K* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            const float*   x_sum_m0 = x_sum + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc_lo = 0.0f, xsc_hi = 0.0f, xsum_lo = 0.0f, xsum_hi = 0.0f;
                if (b_ok) {
                    const uint32_t g32_lo = (b << 3u) + (grp << 1u);
                    const uint32_t g32_hi = g32_lo + 1u;
                    x_lo    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (half << 2u)));
                    x_hi    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (half << 2u)));
                    xsc_lo  = __ldg(&x_sc_m0[g32_lo]);
                    xsc_hi  = __ldg(&x_sc_m0[g32_hi]);
                    xsum_lo = __ldg(&x_sum_m0[g32_lo]);
                    xsum_hi = __ldg(&x_sum_m0[g32_hi]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q5_k_stage4_smem(wr[r], b0, bpr, lane, s_q5[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1, mn0_eff, mn1_eff;
                        gguf_q5_k_unpack_from_smem(s_q5[warp], lead, blk_in_w, s, grp, half, ql, qh, sc0, sc1, mn0_eff, mn1_eff);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        acc[r][0] = fmaf(static_cast<float>(dot_lo), sc0 * xsc_lo,
                                    fmaf(static_cast<float>(dot_hi), sc1 * xsc_hi,
                                    fmaf(mn0_eff, xsum_lo, fmaf(mn1_eff, xsum_hi, acc[r][0]))));
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufK45Smem<MB> sm;
            gguf_k45_zero_unused<MB>(sm, m_cnt, tid);
            const uint32_t pair_loc = (blk_in_w << 2u) + grp;
            const uint32_t g32_lo_l = pair_loc << 1u;
            const uint32_t g32_hi_l = g32_lo_l + 1u;
            const uint32_t h_off    = half << 2u;

            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_k45_load_smem<MB>(sm, x_i32, x_sc, x_sum, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float sc0[RPW], sc1[RPW], mn0_eff[RPW], mn1_eff[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q5_k_stage4_smem(wr[r], b0, bpr, lane, s_q5[warp]);
                    if (b_ok) {
                        gguf_q5_k_unpack_from_smem(s_q5[warp], lead, blk_in_w, s, grp, half,
                                                   ql[r], qh[r], sc0[r], sc1[r], mn0_eff[r], mn1_eff[r]);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][pair_loc][h_off]);
                        const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][pair_loc][h_off]);
                        const float xsc_lo  = sm.xsc[u][g32_lo_l];
                        const float xsc_hi  = sm.xsc[u][g32_hi_l];
                        const float xsum_lo = sm.xsum[u][g32_lo_l];
                        const float xsum_hi = sm.xsum[u][g32_hi_l];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            const int dot_lo = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            const int dot_hi = gguf_dp4a_4(qh[r][0], qh[r][1], qh[r][2], qh[r][3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(dot_lo), sc0[r] * xsc_lo,
                                        fmaf(static_cast<float>(dot_hi), sc1[r] * xsc_hi,
                                        fmaf(mn0_eff[r], xsum_lo, fmaf(mn1_eff[r], xsum_hi, acc[r][u]))));
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q5_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !x_sum || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ5K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q5_k<1, 4>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q5_k<4, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q5_k<8, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q5_k<16, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.3 Q6_K DP4A Kernel (M = 1..16+, Coalesced 128-bit Warp Staging, Literal 0-ULP!)
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ void gguf_q6_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t blk_byte_off,
    uint32_t s, uint32_t h, uint32_t pair, uint32_t is,
    int32_t (&ql)[4], int32_t (&qh)[4], float& sc0, float& sc1)
{
    const uint4 ql4 = smem_read_u4_align2(s_buf, blk_byte_off + (s << 4u));
    const uint4 qh4 = smem_read_u4_align2(s_buf, blk_byte_off + 128u + (h << 5u) + (is << 4u));
    const uint8_t* sb = reinterpret_cast<const uint8_t*>(s_buf) + blk_byte_off;
    uint16_t d_bits = 0u;
    memcpy(&d_bits, sb + 208u, 2);
    const float d = fp16_bits_to_f32(d_bits);
    const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(sb + 192u);
    sc0 = d * static_cast<float>(sc_ptr[(h << 3u) + (pair << 1u) + is]);
    sc1 = d * static_cast<float>(sc_ptr[(h << 3u) + ((pair + 2u) << 1u) + is]);

    const uint32_t sh_lo = pair << 1u;
    const uint32_t sh_hi = sh_lo + 4u;
    auto unpack6_lo = [&](uint32_t wl, uint32_t wh) -> int32_t {
        const uint32_t u = (wl & 0x0F0F0F0Fu) | (((wh >> sh_lo) & 0x03030303u) << 4u);
        return static_cast<int32_t>((u + 0x60606060u) ^ 0x80808080u);
    };
    auto unpack6_hi = [&](uint32_t wl, uint32_t wh) -> int32_t {
        const uint32_t u = ((wl >> 4u) & 0x0F0F0F0Fu) | (((wh >> sh_hi) & 0x03030303u) << 4u);
        return static_cast<int32_t>((u + 0x60606060u) ^ 0x80808080u);
    };
    ql[0] = unpack6_lo(ql4.x, qh4.x); ql[1] = unpack6_lo(ql4.y, qh4.y);
    ql[2] = unpack6_lo(ql4.z, qh4.z); ql[3] = unpack6_lo(ql4.w, qh4.w);
    qh[0] = unpack6_hi(ql4.x, qh4.x); qh[1] = unpack6_hi(ql4.y, qh4.y);
    qh[2] = unpack6_hi(ql4.z, qh4.z); qh[3] = unpack6_hi(ql4.w, qh4.w);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB <= 4 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q6_k(
    const GgufQ6K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t s        = lane & 7u;
    const uint32_t h        = s >> 2u;
    const uint32_t pair     = (s >> 1u) & 1u;
    const uint32_t is       = s & 1u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q6[8][224]; /* 7,168B warp-private 128-bit coalesced staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const GgufQ6K* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc_lo = 0.0f, xsc_hi = 0.0f;
                if (b_ok) {
                    const uint32_t g32_lo = (b << 3u) + (h << 2u) + pair;
                    const uint32_t g32_hi = g32_lo + 2u;
                    x_lo   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (is << 2u)));
                    x_hi   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (is << 2u)));
                    xsc_lo = __ldg(&x_sc_m0[g32_lo]);
                    xsc_hi = __ldg(&x_sc_m0[g32_hi]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q6_k_stage4_smem(wr[r], b0, bpr, lane, s_q6[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1;
                        gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, ql, qh, sc0, sc1);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        acc[r][0] = fmaf(static_cast<float>(dot_lo), sc0 * xsc_lo,
                                    fmaf(static_cast<float>(dot_hi), sc1 * xsc_hi, acc[r][0]));
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufK6Smem<MB> sm;
            gguf_k6_zero_unused<MB>(sm, m_cnt, tid);
            const uint32_t slot     = (blk_in_w << 2u) + (h << 1u) + pair;
            const uint32_t g32_lo_l = (blk_in_w << 3u) + (h << 2u) + pair;
            const uint32_t g32_hi_l = g32_lo_l + 2u;
            const uint32_t is_off   = is << 2u;

            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_k6_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float sc0[RPW], sc1[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q6_k_stage4_smem(wr[r], b0, bpr, lane, s_q6[warp]);
                    if (b_ok) {
                        gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, ql[r], qh[r], sc0[r], sc1[r]);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_a[u][slot][is_off]);
                        const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_b[u][slot][is_off]);
                        const float xsc_lo = sm.xsc[u][g32_lo_l];
                        const float xsc_hi = sm.xsc[u][g32_hi_l];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            const int dot_lo = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            const int dot_hi = gguf_dp4a_4(qh[r][0], qh[r][1], qh[r][2], qh[r][3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(dot_lo), sc0[r] * xsc_lo,
                                        fmaf(static_cast<float>(dot_hi), sc1[r] * xsc_hi, acc[r][u]));
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q6_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ6K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q6_k<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q6_k<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q6_k<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q6_k<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.4 Block-32 GGUF DP4A Kernels:
 *     Q4_0 (18B), Q4_1 (20B), Q5_0 (22B), Q5_1 (24B), Q8_0 (34B), IQ4_NL (18B), MXFP4 (17B)
 *     1 lane = 1 block of 32 elements -> 1 warp = 32 blocks (1024 K-elems)/step!
 *     100% coalesced LDG.128.NA + L2::256B warp-private SMEM staging (handles arbitrary +1B/+2B
 *     unaligned pointers, incl. 17B MXFP4!), shared-X across RPW={4,2}, literal 0-ULP M=1..16+!
 * ---------------------------------------------------------------------------- */

enum GgufB32Kind : uint32_t {
    GGUF_B32_Q4_0   = 0u,
    GGUF_B32_Q8_0   = 1u,
    GGUF_B32_IQ4_NL = 2u,
    GGUF_B32_Q4_1   = 3u,
    GGUF_B32_Q5_0   = 4u,
    GGUF_B32_Q5_1   = 5u,
    GGUF_B32_MXFP4  = 6u,
};

template <uint32_t KIND>
struct GgufB32Traits {
    static constexpr size_t kBlkBytes =
        (KIND == GGUF_B32_Q4_0)   ? sizeof(GgufQ40)   :
        (KIND == GGUF_B32_Q4_1)   ? sizeof(GgufQ41)   :
        (KIND == GGUF_B32_Q5_0)   ? sizeof(GgufQ50)   :
        (KIND == GGUF_B32_Q5_1)   ? sizeof(GgufQ51)   :
        (KIND == GGUF_B32_Q8_0)   ? sizeof(GgufQ80)   :
        (KIND == GGUF_B32_IQ4_NL) ? sizeof(GgufIQ4NL) : sizeof(GgufMXFP4);
    static constexpr bool kHasMin = (KIND == GGUF_B32_Q4_1 || KIND == GGUF_B32_Q5_1);
    static constexpr uint32_t kMaxStageU4 = (15u + 32u * static_cast<uint32_t>(kBlkBytes) + 15u) >> 4u;
    static constexpr uint32_t kStageU32   = (kMaxStageU4 + 1u) << 2u; /* +4 u32 margin for unaligned tail */
};

template <size_t BLK_BYTES>
static __device__ __forceinline__ uint32_t gguf_b32_stage32_smem(
    const uint8_t* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf)
{
    const uint32_t  n_blks = min(32u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + static_cast<size_t>(b0) * BLK_BYTES);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..15 */
    const uint32_t  n_u4   = (lead_b + n_blks * static_cast<uint32_t>(BLK_BYTES) + 15u) >> 4u;
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = ld_stream_u4_l256(src4, lane);
    }
    if (lane + 32u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 32u) << 2u]) = ld_stream_u4_l256(src4, lane + 32u);
    }
    if constexpr (BLK_BYTES > 30u) {
        if (lane + 64u < n_u4) {
            *reinterpret_cast<uint4*>(&s_buf[(lane + 64u) << 2u]) = ld_stream_u4_l256(src4, lane + 64u);
        }
    }
    __syncwarp();
    return lead_b;
}

template <uint32_t KIND>
static __device__ __forceinline__ void gguf_b32_unpack_smem(
    const uint32_t* __restrict__ s_buf, uint32_t lead_b, uint32_t lane,
    int32_t (&ql)[4], int32_t (&qh)[4], float& d, float& m_val)
{
    constexpr uint32_t kBlkBytes = static_cast<uint32_t>(GgufB32Traits<KIND>::kBlkBytes);
    const uint32_t off = lead_b + lane * kBlkBytes;
    m_val = 0.0f;

    if constexpr (KIND == GGUF_B32_Q4_0) {
        d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, off));
        const uint4 qs4 = smem_read_u4_align2(s_buf, off + 2u);
        ql[0] = static_cast<int32_t>(((qs4.x & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        ql[1] = static_cast<int32_t>(((qs4.y & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        ql[2] = static_cast<int32_t>(((qs4.z & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        ql[3] = static_cast<int32_t>(((qs4.w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        qh[0] = static_cast<int32_t>((((qs4.x >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        qh[1] = static_cast<int32_t>((((qs4.y >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        qh[2] = static_cast<int32_t>((((qs4.z >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        qh[3] = static_cast<int32_t>((((qs4.w >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
    } else if constexpr (KIND == GGUF_B32_Q4_1) {
        const uint32_t dm = smem_read_u32_align2(s_buf, off);
        d     = fp16_bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        m_val = fp16_bits_to_f32(static_cast<uint16_t>(dm >> 16u));
        const uint4 qs4 = smem_read_u4_align2(s_buf, off + 4u);
        ql[0] = static_cast<int32_t>(qs4.x & 0x0F0F0F0Fu);
        ql[1] = static_cast<int32_t>(qs4.y & 0x0F0F0F0Fu);
        ql[2] = static_cast<int32_t>(qs4.z & 0x0F0F0F0Fu);
        ql[3] = static_cast<int32_t>(qs4.w & 0x0F0F0F0Fu);
        qh[0] = static_cast<int32_t>((qs4.x >> 4u) & 0x0F0F0F0Fu);
        qh[1] = static_cast<int32_t>((qs4.y >> 4u) & 0x0F0F0F0Fu);
        qh[2] = static_cast<int32_t>((qs4.z >> 4u) & 0x0F0F0F0Fu);
        qh[3] = static_cast<int32_t>((qs4.w >> 4u) & 0x0F0F0F0Fu);
    } else if constexpr (KIND == GGUF_B32_Q5_0) {
        d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, off));
        const uint32_t qh_bits = smem_read_u32_align2(s_buf, off + 2u);
        const uint4    qs4     = smem_read_u4_align2(s_buf, off + 6u);
        auto upk5s = [](uint32_t nib4, uint32_t hb4) -> int32_t {
            const uint32_t u = nib4 | gguf_expand_4bits_to_b4(hb4);
            return static_cast<int32_t>((u + 0x70707070u) ^ 0x80808080u);
        };
        ql[0] = upk5s(qs4.x & 0x0F0F0F0Fu, qh_bits >>  0u);
        ql[1] = upk5s(qs4.y & 0x0F0F0F0Fu, qh_bits >>  4u);
        ql[2] = upk5s(qs4.z & 0x0F0F0F0Fu, qh_bits >>  8u);
        ql[3] = upk5s(qs4.w & 0x0F0F0F0Fu, qh_bits >> 12u);
        qh[0] = upk5s((qs4.x >> 4u) & 0x0F0F0F0Fu, qh_bits >> 16u);
        qh[1] = upk5s((qs4.y >> 4u) & 0x0F0F0F0Fu, qh_bits >> 20u);
        qh[2] = upk5s((qs4.z >> 4u) & 0x0F0F0F0Fu, qh_bits >> 24u);
        qh[3] = upk5s((qs4.w >> 4u) & 0x0F0F0F0Fu, qh_bits >> 28u);
    } else if constexpr (KIND == GGUF_B32_Q5_1) {
        const uint32_t dm = smem_read_u32_align2(s_buf, off);
        d     = fp16_bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        m_val = fp16_bits_to_f32(static_cast<uint16_t>(dm >> 16u));
        const uint32_t qh_bits = smem_read_u32_align2(s_buf, off + 4u);
        const uint4    qs4     = smem_read_u4_align2(s_buf, off + 8u);
        ql[0] = static_cast<int32_t>((qs4.x & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >>  0u));
        ql[1] = static_cast<int32_t>((qs4.y & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >>  4u));
        ql[2] = static_cast<int32_t>((qs4.z & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >>  8u));
        ql[3] = static_cast<int32_t>((qs4.w & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 12u));
        qh[0] = static_cast<int32_t>(((qs4.x >> 4u) & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 16u));
        qh[1] = static_cast<int32_t>(((qs4.y >> 4u) & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 20u));
        qh[2] = static_cast<int32_t>(((qs4.z >> 4u) & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 24u));
        qh[3] = static_cast<int32_t>(((qs4.w >> 4u) & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 28u));
    } else if constexpr (KIND == GGUF_B32_Q8_0) {
        d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, off));
        const uint4 qlo = smem_read_u4_align2(s_buf, off + 2u);
        const uint4 qhi = smem_read_u4_align2(s_buf, off + 18u);
        ql[0] = static_cast<int32_t>(qlo.x); ql[1] = static_cast<int32_t>(qlo.y);
        ql[2] = static_cast<int32_t>(qlo.z); ql[3] = static_cast<int32_t>(qlo.w);
        qh[0] = static_cast<int32_t>(qhi.x); qh[1] = static_cast<int32_t>(qhi.y);
        qh[2] = static_cast<int32_t>(qhi.z); qh[3] = static_cast<int32_t>(qhi.w);
    } else if constexpr (KIND == GGUF_B32_IQ4_NL) {
        d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, off));
        const uint4 qs4 = smem_read_u4_align2(s_buf, off + 2u);
        ql[0] = gguf_iq4nl_lut4(qs4.x);
        ql[1] = gguf_iq4nl_lut4(qs4.y);
        ql[2] = gguf_iq4nl_lut4(qs4.z);
        ql[3] = gguf_iq4nl_lut4(qs4.w);
        qh[0] = gguf_iq4nl_lut4(qs4.x >> 4u);
        qh[1] = gguf_iq4nl_lut4(qs4.y >> 4u);
        qh[2] = gguf_iq4nl_lut4(qs4.z >> 4u);
        qh[3] = gguf_iq4nl_lut4(qs4.w >> 4u);
    } else {
        /* GGUF_B32_MXFP4 (17B: uint8 e + 16B packed E2M1 nibbles -> exact 2x E2M1 LUT * e8m0_half) */
        const uint32_t e  = (s_buf[off >> 2u] >> ((off & 3u) << 3u)) & 0xFFu;
        const uint32_t db = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23u);
        d = __uint_as_float(db);
        const uint4 qs4 = smem_read_u4_align1(s_buf, off + 1u);
        ql[0] = gguf_mxfp4_lut4(qs4.x);
        ql[1] = gguf_mxfp4_lut4(qs4.y);
        ql[2] = gguf_mxfp4_lut4(qs4.z);
        ql[3] = gguf_mxfp4_lut4(qs4.w);
        qh[0] = gguf_mxfp4_lut4(qs4.x >> 4u);
        qh[1] = gguf_mxfp4_lut4(qs4.y >> 4u);
        qh[2] = gguf_mxfp4_lut4(qs4.z >> 4u);
        qh[3] = gguf_mxfp4_lut4(qs4.w >> 4u);
    }
}

template <uint32_t KIND, int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_b32(
    const uint8_t* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    constexpr size_t   kBlkBytes = GgufB32Traits<KIND>::kBlkBytes;
    constexpr bool     kHasMin   = GgufB32Traits<KIND>::kHasMin;
    constexpr uint32_t kStageU32 = GgufB32Traits<KIND>::kStageU32;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_stage[8][kStageU32];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr * kBlkBytes;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * bpr * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * bpr;
            const float*   x_sum_m0 = kHasMin ? (x_sum + static_cast<size_t>(m0) * bpr) : nullptr;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 32u) {
                const uint32_t b = b0 + lane;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f, xsum = 0.0f;
                if (b_ok) {
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(b) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(b) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[b]);
                    if constexpr (kHasMin) xsum = __ldg(&x_sum_m0[b]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b32_stage32_smem<kBlkBytes>(wr[r], b0, bpr, lane, s_stage[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float d, mv;
                        gguf_b32_unpack_smem<KIND>(s_stage[warp], lead, lane, ql, qh, d, mv);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        if constexpr (kHasMin) {
                            acc[r][0] = fmaf(static_cast<float>(dot), d * xsc, fmaf(mv, xsum, acc[r][0]));
                        } else {
                            acc[r][0] = fmaf(static_cast<float>(dot), d * xsc, acc[r][0]);
                        }
                    }
                    __syncwarp();
                }
            }
        } else if constexpr (kHasMin) {
            __shared__ __align__(16) GgufB32MinSmem<MB> sm;
            gguf_b32_min_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 32u) {
                gguf_b32_min_load_smem<MB>(sm, x_i32, x_sc, x_sum, m0, m_cnt, bpr, b0, tid);
                __syncthreads();
                const uint32_t b = b0 + lane;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float d[RPW], mv[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b32_stage32_smem<kBlkBytes>(wr[r], b0, bpr, lane, s_stage[warp]);
                    if (b_ok) gguf_b32_unpack_smem<KIND>(s_stage[warp], lead, lane, ql[r], qh[r], d[r], mv[r]);
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                        const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                        const float xsc  = sm.xsc[u][lane];
                        const float xsum = sm.xsum[u][lane];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            int dot = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            dot = __dp4a(qh[r][0], x_hi.x, dot);
                            dot = __dp4a(qh[r][1], x_hi.y, dot);
                            dot = __dp4a(qh[r][2], x_hi.z, dot);
                            dot = __dp4a(qh[r][3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), d[r] * xsc, fmaf(mv[r], xsum, acc[r][u]));
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 32u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, bpr, b0, tid);
                __syncthreads();
                const uint32_t b = b0 + lane;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float d[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b32_stage32_smem<kBlkBytes>(wr[r], b0, bpr, lane, s_stage[warp]);
                    if (b_ok) {
                        float mv_unused;
                        gguf_b32_unpack_smem<KIND>(s_stage[warp], lead, lane, ql[r], qh[r], d[r], mv_unused);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                        const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                        const float xsc  = sm.xsc[u][lane];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            int dot = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            dot = __dp4a(qh[r][0], x_hi.x, dot);
                            dot = __dp4a(qh[r][1], x_hi.y, dot);
                            dot = __dp4a(qh[r][2], x_hi.z, dot);
                            dot = __dp4a(qh[r][3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), d[r] * xsc, acc[r][u]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

template <uint32_t KIND>
inline cudaError_t launch_gguf_dp4a_b32_impl(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream,
    bool enable_pdl)
{
    if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    if constexpr (GgufB32Traits<KIND>::kHasMin) {
        if (!x_sum) return cudaErrorInvalidValue;
    }
    const auto* wb = reinterpret_cast<const uint8_t*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_b32<KIND, 1, 4>, wb, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_b32<KIND, 4, 2>, wb, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_b32<KIND, 8, 2>, wb, x_q8, x_sc, x_sum, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_b32<KIND, 16, 2>, wb, x_q8, x_sc, x_sum, y, M, N, K);
    }
}

inline cudaError_t launch_gguf_dp4a_q4_0(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    (void)x_sum;
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q4_0>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_q4_1(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q4_1>(w, x_q8, x_sc, x_sum, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_q5_0(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q5_0>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_q5_1(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q5_1>(w, x_q8, x_sc, x_sum, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_q8_0(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q8_0>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_iq4_nl(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_IQ4_NL>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_mxfp4(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_MXFP4>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

/* ----------------------------------------------------------------------------
 * 2.4a Block-256 GGUF Q2_K (84B), Q3_K (110B), & IQ3_S (110B) DP4A Kernels
 *      1 warp = 4 consecutive superblocks (32 g32 groups = 1024 K-elems/step)
 *      100% coalesced 1-shot LDG.128.NA + L2::256B warp staging (<= 29 uint4s/warp!),
 *      pure register math, Law-7 0-ULP M=1..16+, safe for +2B unaligned weight pointers!
 * ---------------------------------------------------------------------------- */

template <size_t BLK_BYTES>
static __device__ __forceinline__ uint4 gguf_b256_prefetch4_u4(
    const uint8_t* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t& lead_b)
{
    static_assert(BLK_BYTES <= 120u, "4 blocks must fit in 32 uint4s (<=512B)");
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + static_cast<size_t>(b0) * BLK_BYTES);
    const uintptr_t base_a = raw_a & ~15ULL;
    lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (even) */
    const uint32_t  n_u4   = (lead_b + n_blks * static_cast<uint32_t>(BLK_BYTES) + 15u) >> 4u; /* <= 29 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);
    if (lane < n_u4) {
        if constexpr (BLK_BYTES == 84u) return ld_stream_u4_l256(src4, lane);
        else                            return ld_stream_u4(src4, lane);
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

template <size_t BLK_BYTES>
static __device__ __forceinline__ uint32_t gguf_b256_stage4_smem_1shot(
    const uint8_t* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf)
{
    uint32_t lead_b = 0u;
    const uint4 v = gguf_b256_prefetch4_u4<BLK_BYTES>(row_ptr, b0, bpr, lane, lead_b);
    constexpr uint32_t kMaxU4 = (14u + 4u * static_cast<uint32_t>(BLK_BYTES) + 15u) >> 4u;
    if (lane < kMaxU4) *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = v;
    __syncwarp();
    return lead_b;
}

template <int MB>
struct GgufQ2KSmem {
    int32_t xq_lo[MB][32][4];
    int32_t xq_hi[MB][32][4];
    float   xsc[MB][32];
    int32_t xsum_lo[MB][32];
    int32_t xsum_hi[MB][32];
};

template <int MB>
static __device__ __forceinline__ void gguf_q2k_zero_unused(
    GgufQ2KSmem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t g = tid & 31u;
        const uint32_t r = tid >> 5u;
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 8u) {
            const uint32_t u = ub + r;
            if (u < static_cast<uint32_t>(MB)) {
                *reinterpret_cast<int4*>(&sm.xq_lo[u][g][0]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sm.xq_hi[u][g][0]) = make_int4(0, 0, 0, 0);
                sm.xsc[u][g]     = 0.0f;
                sm.xsum_lo[u][g] = 0;
                sm.xsum_hi[u][g] = 0;
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_q2k_load_smem(
    GgufQ2KSmem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g0, uint32_t tid)
{
    const uint32_t g_loc = tid & 31u;
    const uint32_t r     = tid >> 5u;
    const uint32_t g     = g0 + g_loc;
    const bool     g_ok  = (g < n_g32);
    for (uint32_t ub = 0u; ub < m_cnt; ub += 8u) {
        const uint32_t u = ub + r;
        if (u < m_cnt) {
            if (g_ok) {
                const size_t base = (static_cast<size_t>(m0 + u) * n_g32 + g) * 8ULL;
                const int4 xl = __ldg(reinterpret_cast<const int4*>(x_i32 + base));
                const int4 xh = __ldg(reinterpret_cast<const int4*>(x_i32 + base + 4ULL));
                *reinterpret_cast<int4*>(&sm.xq_lo[u][g_loc][0]) = xl;
                *reinterpret_cast<int4*>(&sm.xq_hi[u][g_loc][0]) = xh;
                sm.xsc[u][g_loc]     = __ldg(&x_sc[static_cast<size_t>(m0 + u) * n_g32 + g]);
                sm.xsum_lo[u][g_loc] = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, xl);
                sm.xsum_hi[u][g_loc] = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, xh);
            } else {
                *reinterpret_cast<int4*>(&sm.xq_lo[u][g_loc][0]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sm.xq_hi[u][g_loc][0]) = make_int4(0, 0, 0, 0);
                sm.xsc[u][g_loc]     = 0.0f;
                sm.xsum_lo[u][g_loc] = 0;
                sm.xsum_hi[u][g_loc] = 0;
            }
        }
    }
}

/* --- Q2_K (84B) --- */
static __device__ __forceinline__ void gguf_q2_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g32_in_blk,
    int32_t (&ql)[4], int32_t (&qh)[4],
    uint32_t& sc_pair, float& d, float& dmin)
{
    const uint32_t blk_off = lead_b + blk_in_w * 84u;
    const uint32_t half128 = g32_in_blk >> 2u; /* 0 or 1 */
    const uint32_t s       = g32_in_blk & 3u;  /* 0..3 */
    const uint32_t sh_q    = s << 1u;          /* 0, 2, 4, 6 */
    const uint32_t sb0     = (half128 << 3u) + (s << 1u);

    sc_pair = static_cast<uint32_t>(smem_read_u16_align2(s_buf, blk_off + sb0));
    const uint32_t dm = smem_read_u32_align2(s_buf, blk_off + 80u);
    d    = fp16_bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
    dmin = fp16_bits_to_f32(static_cast<uint16_t>(dm >> 16u));

    const uint4 q_lo4 = smem_read_u4_align2(s_buf, blk_off + 16u + (half128 << 5u));
    const uint4 q_hi4 = smem_read_u4_align2(s_buf, blk_off + 32u + (half128 << 5u));
    ql[0] = static_cast<int32_t>((q_lo4.x >> sh_q) & 0x03030303u);
    ql[1] = static_cast<int32_t>((q_lo4.y >> sh_q) & 0x03030303u);
    ql[2] = static_cast<int32_t>((q_lo4.z >> sh_q) & 0x03030303u);
    ql[3] = static_cast<int32_t>((q_lo4.w >> sh_q) & 0x03030303u);
    qh[0] = static_cast<int32_t>((q_hi4.x >> sh_q) & 0x03030303u);
    qh[1] = static_cast<int32_t>((q_hi4.y >> sh_q) & 0x03030303u);
    qh[2] = static_cast<int32_t>((q_hi4.z >> sh_q) & 0x03030303u);
    qh[3] = static_cast<int32_t>((q_hi4.w >> sh_q) & 0x03030303u);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q2_k(
    const GgufQ2K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t blk_in_w   = lane >> 3u;
    const uint32_t g32_in_blk = lane & 7u;
    const uint32_t row0       = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0         = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q2[8][96]; /* 3,072B warp-private 128-bit staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufQ2K);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b      = b0 + blk_in_w;
                const bool     b_ok   = (b < bpr);
                const uint32_t n_blks = min(4u, bpr - b0);
                uint4 v[RPW];
                uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(wr[r] + static_cast<size_t>(b0) * sizeof(GgufQ2K));
                    const uintptr_t base_a = raw_a & ~15ULL;
                    lead[r] = static_cast<uint32_t>(raw_a - base_a);
                    const uint32_t n_u4 = (lead[r] + n_blks * static_cast<uint32_t>(sizeof(GgufQ2K)) + 15u) >> 4u;
                    v[r] = (lane < n_u4)
                        ? ld_stream_u4_l256(reinterpret_cast<const uint4*>(base_a), lane)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                int sum_x_lo = 0, sum_x_hi = 0;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g32_in_blk;
                    x_lo     = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi     = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc      = __ldg(&x_sc_m0[g32]);
                    sum_x_lo = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, x_lo);
                    sum_x_hi = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, x_hi);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 24u) *reinterpret_cast<uint4*>(&s_q2[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        uint32_t sc_pair;
                        float d, dmin;
                        gguf_q2_k_unpack_from_smem(s_q2[warp], lead[r], blk_in_w, g32_in_blk, ql, qh, sc_pair, d, dmin);
                        const uint32_t sc0 = sc_pair & 0xFFu;
                        const uint32_t sc1 = sc_pair >> 8u;
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        const int q_term = static_cast<int>(sc0 & 15u) * dot_lo + static_cast<int>(sc1 & 15u) * dot_hi;
                        const int m_term = static_cast<int>(sc0 >> 4u) * sum_x_lo + static_cast<int>(sc1 >> 4u) * sum_x_hi;
                        acc[r][0] = fmaf(static_cast<float>(q_term), d * xsc,
                                    fmaf(static_cast<float>(m_term), -dmin * xsc, acc[r][0]));
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufQ2KSmem<MB> sm;
            gguf_q2k_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_q2k_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW];
                uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    v[r] = gguf_b256_prefetch4_u4<sizeof(GgufQ2K)>(wr[r], b0, bpr, lane, lead[r]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 24u) *reinterpret_cast<uint4*>(&s_q2[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        uint32_t sc_pair;
                        float d, dmin;
                        gguf_q2_k_unpack_from_smem(s_q2[warp], lead[r], blk_in_w, g32_in_blk, ql, qh, sc_pair, d, dmin);
                        const uint32_t sc0 = sc_pair & 0xFFu;
                        const uint32_t sc1 = sc_pair >> 8u;
                        const int s0  = static_cast<int>(sc0 & 15u);
                        const int s1  = static_cast<int>(sc1 & 15u);
                        const int ms0 = static_cast<int>(sc0 >> 4u);
                        const int ms1 = static_cast<int>(sc1 >> 4u);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            const int q_term = s0 * gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)
                                             + s1 * gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                            const int m_term = ms0 * sm.xsum_lo[u][lane] + ms1 * sm.xsum_hi[u][lane];
                            acc[r][u] = fmaf(static_cast<float>(q_term), d * xsc,
                                        fmaf(static_cast<float>(m_term), -dmin * xsc, acc[r][u]));
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q2_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ2K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q2_k<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q2_k<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q2_k<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q2_k<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

inline cudaError_t launch_gguf_dp4a_q2_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    (void)x_sum;
    return launch_gguf_dp4a_q2_k(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
}

/* --- Q3_K (110B) --- */
static __device__ __forceinline__ void gguf_q3_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g32_in_blk,
    int32_t (&ql)[4], int32_t (&qh)[4],
    int32_t& sc0, int32_t& sc1, float& d)
{
    const uint32_t blk_off = lead_b + blk_in_w * 110u;
    const uint32_t half128 = g32_in_blk >> 2u; /* 0 or 1 */
    const uint32_t s       = g32_in_blk & 3u;  /* 0..3 */
    const uint32_t sh_q    = s << 1u;          /* 0, 2, 4, 6 */
    const uint32_t hm_bit  = g32_in_blk;       /* 4 * half128 + s in 0..7 */

    const uint4 hm_lo = smem_read_u4_align2(s_buf, blk_off + 0u);
    const uint4 hm_hi = smem_read_u4_align2(s_buf, blk_off + 16u);
    const uint4 qs_lo = smem_read_u4_align2(s_buf, blk_off + 32u + (half128 << 5u));
    const uint4 qs_hi = smem_read_u4_align2(s_buf, blk_off + 48u + (half128 << 5u));

    auto upk3 = [&](uint32_t wq, uint32_t wh) -> int32_t {
        const uint32_t u = ((wq >> sh_q) & 0x03030303u) | (((wh >> hm_bit) & 0x01010101u) << 2u);
        return static_cast<int32_t>((u + 0x7C7C7C7Cu) ^ 0x80808080u);
    };
    ql[0] = upk3(qs_lo.x, hm_lo.x); ql[1] = upk3(qs_lo.y, hm_lo.y);
    ql[2] = upk3(qs_lo.z, hm_lo.z); ql[3] = upk3(qs_lo.w, hm_lo.w);
    qh[0] = upk3(qs_hi.x, hm_hi.x); qh[1] = upk3(qs_hi.y, hm_hi.y);
    qh[2] = upk3(qs_hi.z, hm_hi.z); qh[3] = upk3(qs_hi.w, hm_hi.w);

    const uint32_t sc_w0 = smem_read_u32_align2(s_buf, blk_off + 96u);
    const uint32_t sc_w1 = smem_read_u32_align2(s_buf, blk_off + 100u);
    const uint32_t sc_w2 = smem_read_u32_align2(s_buf, blk_off + 104u);
    d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off + 108u));

    const uint32_t is0     = g32_in_blk << 1u;
    const uint32_t q_idx   = (is0 >> 2u) & 1u;
    const uint32_t sub2    = is0 & 2u;
    const uint32_t lo_word = (q_idx == 0u) ? sc_w0 : sc_w1;
    const uint32_t lo_pair = lo_word >> (sub2 << 3u);
    const uint32_t low4_0  = (half128 ? (lo_pair >> 4u)  : lo_pair) & 0x0Fu;
    const uint32_t low4_1  = (half128 ? (lo_pair >> 12u) : (lo_pair >> 8u)) & 0x0Fu;

    const uint32_t hi_sh   = (is0 >> 2u) << 1u;
    const uint32_t hi_pair = sc_w2 >> (sub2 << 3u);
    const uint32_t hi2_0   = (hi_pair >> hi_sh) & 0x03u;
    const uint32_t hi2_1   = (hi_pair >> (8u + hi_sh)) & 0x03u;

    sc0 = static_cast<int32_t>(low4_0 | (hi2_0 << 4u)) - 32;
    sc1 = static_cast<int32_t>(low4_1 | (hi2_1 << 4u)) - 32;
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q3_k(
    const GgufQ3K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t blk_in_w   = lane >> 3u;
    const uint32_t g32_in_blk = lane & 7u;
    const uint32_t row0       = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0         = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q3[8][124]; /* 3,968B warp-private 128-bit staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufQ3K);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g32_in_blk;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b256_stage4_smem_1shot<sizeof(GgufQ3K)>(wr[r], b0, bpr, lane, s_q3[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        int32_t sc0, sc1;
                        float d;
                        gguf_q3_k_unpack_from_smem(s_q3[warp], lead, blk_in_w, g32_in_blk, ql, qh, sc0, sc1, d);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        const int total  = sc0 * dot_lo + sc1 * dot_hi;
                        acc[r][0] = fmaf(static_cast<float>(total), d * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW];
                uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    v[r] = gguf_b256_prefetch4_u4<sizeof(GgufQ3K)>(wr[r], b0, bpr, lane, lead[r]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 30u) *reinterpret_cast<uint4*>(&s_q3[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        int32_t sc0, sc1;
                        float d;
                        gguf_q3_k_unpack_from_smem(s_q3[warp], lead[r], blk_in_w, g32_in_blk, ql, qh, sc0, sc1, d);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            const int total  = sc0 * gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)
                                             + sc1 * gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(total), d * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q3_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ3K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q3_k<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q3_k<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q3_k<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q3_k<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

/* --- IQ3_S (110B, exact 512-entry lattice grid staged in 2 KiB SMEM -> zero LDC replay!) --- */
static __device__ __forceinline__ void gguf_iq3_s_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    const uint32_t* __restrict__ s_grid,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& sc)
{
    const uint32_t blk_off = lead_b + blk_in_w * 110u;
    const float    d       = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off));
    const uint32_t qs_w0   = smem_read_u32_align2(s_buf, blk_off + 2u + (g << 3u));
    const uint32_t qs_w1   = smem_read_u32_align2(s_buf, blk_off + 6u + (g << 3u));
    const uint32_t qh_off  = blk_off + 66u + g;
    const uint32_t qh_b    = (s_buf[qh_off >> 2u] >> ((qh_off & 3u) << 3u)) & 0xFFu;
    const uint32_t sgns    = smem_read_u32_align2(s_buf, blk_off + 74u + (g << 2u));
    const uint32_t sc_off  = blk_off + 106u + (g >> 1u);
    const uint32_t sc_b    = (s_buf[sc_off >> 2u] >> ((sc_off & 3u) << 3u)) & 0xFFu;
    const uint32_t sc_n    = (g & 1u) ? (sc_b >> 4u) : (sc_b & 0x0Fu);
    sc = d * static_cast<float>(1u + (sc_n << 1u));

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t idx_l = ((qs_w0 >> (k << 3u)) & 0xFFu) | (((qh_b >> k) & 1u) << 8u);
        const uint32_t idx_h = ((qs_w1 >> (k << 3u)) & 0xFFu) | (((qh_b >> (k + 4u)) & 1u) << 8u);
        ql[k] = gguf_iq3s_apply_signs(s_grid[idx_l], sgns >> (k << 2u));
        qh[k] = gguf_iq3s_apply_signs(s_grid[idx_h], sgns >> ((k + 4u) << 2u));
    }
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq3_s(
    const GgufIQ3S* __restrict__ w,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_grid[512];    /* 2,048B lattice table in SMEM (0 LDC replay) */
    __shared__ __align__(16) uint32_t s_iq3[8][124];  /* 3,968B warp-private 128-bit staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        s_grid[tid]        = kGgufIq3sGrid[tid];
        s_grid[tid + 256u] = kGgufIq3sGrid[tid + 256u];
        __syncthreads();

        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufIQ3S);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b256_stage4_smem_1shot<sizeof(GgufIQ3S)>(wr[r], b0, bpr, lane, s_iq3[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc;
                        gguf_iq3_s_unpack_from_smem(s_iq3[warp], s_grid, lead, blk_in_w, g, ql, qh, sc);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW];
                uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    v[r] = gguf_b256_prefetch4_u4<sizeof(GgufIQ3S)>(wr[r], b0, bpr, lane, lead[r]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 30u) *reinterpret_cast<uint4*>(&s_iq3[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc;
                        gguf_iq3_s_unpack_from_smem(s_iq3[warp], s_grid, lead[r], blk_in_w, g, ql, qh, sc);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            dot = __dp4a(qh[0], x_hi.x, dot);
                            dot = __dp4a(qh[1], x_hi.y, dot);
                            dot = __dp4a(qh[2], x_hi.z, dot);
                            dot = __dp4a(qh[3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq3_s(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufIQ3S*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq3_s<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq3_s<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq3_s<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq3_s<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.4b Block-256 GGUF IQ4_XS (136B) DP4A Kernel (M = 1..16+, Coalesced 128-bit Staging, 0-ULP!)
 *      1 warp = 4 consecutive IQ4_XS blocks (4 x 8 = 32 sub-blocks of 32 elems = 1024 K/step)
 *      Uses pure-register PRMT+LOP3 `gguf_iq4nl_lut4` (ZERO LUT DRAM, ZERO spills, ZERO __half2!)
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ uint32_t gguf_iq4_xs_stage4_smem(
    const GgufIQ4XS* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf) /* 144 uint32s (576B, 16B aligned) private to this warp */
{
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + b0);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (always even) */
    const uint32_t  n_u4   = (lead_b + n_blks * 136u + 15u) >> 4u;  /* <= 35 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = ld_stream_u4(src4, lane);
    }
    if (lane + 32u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 32u) << 2u]) = ld_stream_u4(src4, lane + 32u);
    }
    __syncwarp();
    return lead_b;
}

static __device__ __forceinline__ void gguf_iq4_xs_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& sc)
{
    const uint32_t blk_off = lead_b + blk_in_w * 136u;
    const uint32_t wi = blk_off >> 2u;
    uint32_t h0, h1;
    if ((blk_off & 2u) == 0u) {
        h0 = s_buf[wi + 0u];
        h1 = s_buf[wi + 1u];
    } else {
        const uint32_t w0 = s_buf[wi + 0u];
        const uint32_t w1 = s_buf[wi + 1u];
        const uint32_t w2 = s_buf[wi + 2u];
        h0 = __byte_perm(w0, w1, 0x5432u);
        h1 = __byte_perm(w1, w2, 0x5432u);
    }
    const float    d     = fp16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
    const uint32_t sh    = h0 >> 16u;
    const uint32_t sc_lo = (h1 >> (g << 2u)) & 0x0Fu;
    const uint32_t sc_hi = (sh >> (g << 1u)) & 0x03u;
    sc = d * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4u)) - 32);

    const uint4 qs4 = smem_read_u4_align2(s_buf, blk_off + 8u + (g << 4u));
    ql[0] = gguf_iq4nl_lut4(qs4.x & 0x0F0F0F0Fu);
    ql[1] = gguf_iq4nl_lut4(qs4.y & 0x0F0F0F0Fu);
    ql[2] = gguf_iq4nl_lut4(qs4.z & 0x0F0F0F0Fu);
    ql[3] = gguf_iq4nl_lut4(qs4.w & 0x0F0F0F0Fu);
    qh[0] = gguf_iq4nl_lut4((qs4.x >> 4u) & 0x0F0F0F0Fu);
    qh[1] = gguf_iq4nl_lut4((qs4.y >> 4u) & 0x0F0F0F0Fu);
    qh[2] = gguf_iq4nl_lut4((qs4.z >> 4u) & 0x0F0F0F0Fu);
    qh[3] = gguf_iq4nl_lut4((qs4.w >> 4u) & 0x0F0F0F0Fu);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq4_xs(
    const GgufIQ4XS* __restrict__ w,
    const int8_t*    __restrict__ x_q8,
    const float*     __restrict__ x_sc,
    float*           __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_iq4[8][144]; /* 4,608B warp-private 128-bit coalesced staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const GgufIQ4XS* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_iq4_xs_stage4_smem(wr[r], b0, bpr, lane, s_iq4[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc;
                        gguf_iq4_xs_unpack_from_smem(s_iq4[warp], lead, blk_in_w, g, ql, qh, sc);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float sc[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_iq4_xs_stage4_smem(wr[r], b0, bpr, lane, s_iq4[warp]);
                    if (b_ok) {
                        gguf_iq4_xs_unpack_from_smem(s_iq4[warp], lead, blk_in_w, g, ql[r], qh[r], sc[r]);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                        const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                        const float xsc = sm.xsc[u][lane];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            int dot = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            dot = __dp4a(qh[r][0], x_hi.x, dot);
                            dot = __dp4a(qh[r][1], x_hi.y, dot);
                            dot = __dp4a(qh[r][2], x_hi.z, dot);
                            dot = __dp4a(qh[r][3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), sc[r] * xsc, acc[r][u]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq4_xs(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufIQ4XS*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq4_xs<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq4_xs<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq4_xs<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq4_xs<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.5 Fused Gate + Up + SwiGLU/GeGLU + Direct SMEM Q8-g32 Output (Q4_K & Q6_K)
 *     32 output cols / CTA = 1 complete Q8-g32 group -> ZERO intermediate DRAM bounce!
 *     Shares x SMEM reads across Gate & Up in ONE u-loop -> 2x less SMEM traffic!
 *     Literal 0-ULP across M = 1..16+!
 * ---------------------------------------------------------------------------- */

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB <= 4 ? 2 : 1)) void k_gguf_dp4a_fused_gu_swiglu_q4_k(
    const GgufQ4K* __restrict__ wg,
    const GgufQ4K* __restrict__ wu,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    float*         __restrict__ act_f32,
    int8_t*        __restrict__ act_q8,
    float*         __restrict__ act_sc,
    float*         __restrict__ act_sum,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t act_kind, float clamp_limit)
{
    static_assert(RPW == 1 || RPW == 2 || RPW == 4, "RPW must divide 4");
    BE_PDL_ENTRY();
    constexpr uint32_t kSubC = 8u * static_cast<uint32_t>(RPW);
    constexpr uint32_t kSubs = 32u / kSubC;

    const uint32_t bn = blockIdx.x << 5u;
    const uint32_t m0 = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) float    s_act[MB][32];
    __shared__ __align__(16) uint32_t s_q4[8][152];

    if (bn < N && m0 < M) {
        const uint32_t tid      = threadIdx.x;
        const uint32_t warp     = tid >> 5u;
        const uint32_t lane     = tid & 31u;
        const uint32_t blk_in_w = lane >> 3u;
        const uint32_t s        = lane & 7u;
        const uint32_t grp      = s >> 1u;
        const uint32_t half     = s & 1u;
        const uint32_t bpr      = K >> 8u;
        const uint32_t n_g32    = K >> 5u;
        const uint32_t m_cnt    = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32    = reinterpret_cast<const int32_t*>(x_q8);

        for (uint32_t sub = 0u; sub < kSubs; ++sub) {
            const uint32_t row0 = bn + sub * kSubC + warp * static_cast<uint32_t>(RPW);
            const GgufQ4K* wgr[RPW];
            const GgufQ4K* wur[RPW];
            float ag[RPW][MB];
            float au[RPW][MB];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
                wgr[r] = wg + static_cast<size_t>(rr) * bpr;
                wur[r] = wu + static_cast<size_t>(rr) * bpr;
                #pragma unroll
                for (int u = 0; u < MB; ++u) { ag[r][u] = 0.0f; au[r][u] = 0.0f; }
            }

            if constexpr (MB == 1) {
                const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
                const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
                const float*   x_sum_m0 = x_sum + static_cast<size_t>(m0) * n_g32;
                for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                    const uint32_t b = b0 + blk_in_w;
                    const bool b_ok = (b < bpr);
                    int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                    float xsc_lo = 0.0f, xsc_hi = 0.0f, xsum_lo = 0.0f, xsum_hi = 0.0f;
                    if (b_ok) {
                        const uint32_t g32_lo = (b << 3u) + (grp << 1u);
                        const uint32_t g32_hi = g32_lo + 1u;
                        x_lo    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (half << 2u)));
                        x_hi    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (half << 2u)));
                        xsc_lo  = __ldg(&x_sc_m0[g32_lo]);
                        xsc_hi  = __ldg(&x_sc_m0[g32_hi]);
                        xsum_lo = __ldg(&x_sum_m0[g32_lo]);
                        xsum_hi = __ldg(&x_sum_m0[g32_hi]);
                    }
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1, mn0, mn1;
                        uint32_t lead = gguf_q4_k_stage4_smem(wgr[r], b0, bpr, lane, s_q4[warp]);
                        if (b_ok) {
                            gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, ql, qh, sc0, sc1, mn0, mn1);
                            ag[r][0] = fmaf(static_cast<float>(gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)), sc0 * xsc_lo,
                                       fmaf(static_cast<float>(gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi)), sc1 * xsc_hi,
                                       fmaf(mn0, xsum_lo, fmaf(mn1, xsum_hi, ag[r][0]))));
                        }
                        __syncwarp();
                        lead = gguf_q4_k_stage4_smem(wur[r], b0, bpr, lane, s_q4[warp]);
                        if (b_ok) {
                            gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, ql, qh, sc0, sc1, mn0, mn1);
                            au[r][0] = fmaf(static_cast<float>(gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)), sc0 * xsc_lo,
                                       fmaf(static_cast<float>(gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi)), sc1 * xsc_hi,
                                       fmaf(mn0, xsum_lo, fmaf(mn1, xsum_hi, au[r][0]))));
                        }
                        __syncwarp();
                    }
                }
            } else {
                __shared__ __align__(16) GgufK45Smem<MB> sm;
                gguf_k45_zero_unused<MB>(sm, m_cnt, tid);
                const uint32_t pair_loc = (blk_in_w << 2u) + grp;
                const uint32_t g32_lo_l = pair_loc << 1u;
                const uint32_t g32_hi_l = g32_lo_l + 1u;
                const uint32_t h_off    = half << 2u;

                for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                    gguf_k45_load_smem<MB>(sm, x_i32, x_sc, x_sum, m0, m_cnt, n_g32, b0 << 3u, tid);
                    __syncthreads();
                    const uint32_t b = b0 + blk_in_w;
                    const bool b_ok = (b < bpr);
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        int32_t qlg[4], qhg[4], qlu[4], qhu[4];
                        float sc0g, sc1g, mn0g, mn1g, sc0u, sc1u, mn0u, mn1u;
                        uint32_t lead = gguf_q4_k_stage4_smem(wgr[r], b0, bpr, lane, s_q4[warp]);
                        if (b_ok) gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, qlg, qhg, sc0g, sc1g, mn0g, mn1g);
                        __syncwarp();
                        lead = gguf_q4_k_stage4_smem(wur[r], b0, bpr, lane, s_q4[warp]);
                        if (b_ok) gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, qlu, qhu, sc0u, sc1u, mn0u, mn1u);
                        __syncwarp();
                        if (b_ok) {
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][pair_loc][h_off]);
                                const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][pair_loc][h_off]);
                                const float xsc_lo  = sm.xsc[u][g32_lo_l];
                                const float xsc_hi  = sm.xsc[u][g32_hi_l];
                                const float xsum_lo = sm.xsum[u][g32_lo_l];
                                const float xsum_hi = sm.xsum[u][g32_hi_l];
                                ag[r][u] = fmaf(static_cast<float>(gguf_dp4a_4(qlg[0], qlg[1], qlg[2], qlg[3], x_lo)), sc0g * xsc_lo,
                                           fmaf(static_cast<float>(gguf_dp4a_4(qhg[0], qhg[1], qhg[2], qhg[3], x_hi)), sc1g * xsc_hi,
                                           fmaf(mn0g, xsum_lo, fmaf(mn1g, xsum_hi, ag[r][u]))));
                                au[r][u] = fmaf(static_cast<float>(gguf_dp4a_4(qlu[0], qlu[1], qlu[2], qlu[3], x_lo)), sc0u * xsc_lo,
                                           fmaf(static_cast<float>(gguf_dp4a_4(qhu[0], qhu[1], qhu[2], qhu[3], x_hi)), sc1u * xsc_hi,
                                           fmaf(mn0u, xsum_lo, fmaf(mn1u, xsum_hi, au[r][u]))));
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t out_col   = row0 + static_cast<uint32_t>(r);
                const uint32_t local_col = out_col - bn;
                const bool     col_ok    = (out_col < N);
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float gv = warp_sum_f32(ag[r][u]);
                        const float uv = warp_sum_f32(au[r][u]);
                        if (lane == 0u) {
                            const float av = col_ok ? eval_mlp_act(gv, uv, act_kind, clamp_limit) : 0.0f;
                            if (act_q8 != nullptr) {
                                s_act[u][local_col] = av;
                            } else if (col_ok && act_f32 != nullptr) {
                                act_f32[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_col] = av;
                            }
                        }
                    }
                }
            }
        }

        if (act_q8 != nullptr) {
            __syncthreads();
            const uint32_t out_g     = blockIdx.x;
            const uint32_t n_out_g32 = (N + 31u) >> 5u;
            int32_t* act_q8_i32      = reinterpret_cast<int32_t*>(act_q8);
            for (uint32_t u = warp; u < m_cnt; u += 8u) {
                const float v = s_act[u][lane];
                if (act_f32 != nullptr && bn + lane < N) {
                    act_f32[static_cast<size_t>(m0 + u) * N + bn + lane] = v;
                }
                const size_t dst_g = static_cast<size_t>(m0 + u) * n_out_g32 + out_g;
                gguf_warp_quant_g32_store(v, act_q8_i32 + dst_g * 8ULL, &act_sc[dst_g], &act_sum[dst_g], lane);
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_fused_gu_swiglu_q4_k(
    const void* wg,
    const void* wu,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* act_f32,
    int8_t* act_q8,
    float* act_sc,
    float* act_sum,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t act_kind = 0u,
    float clamp_limit = 10.0f,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !wg || !wu || !x_q8 || !x_sc || !x_sum) {
        return cudaErrorInvalidValue;
    }
    if (!act_f32 && !act_q8) return cudaErrorInvalidValue;
    if (act_q8 && (!act_sc || !act_sum)) return cudaErrorInvalidValue;

    const auto* wgk = reinterpret_cast<const GgufQ4K*>(wg);
    const auto* wuk = reinterpret_cast<const GgufQ4K*>(wu);
    const uint32_t gx = (N + 31u) >> 5u;

    if (M == 1u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q4_k<1, 2>,
                             wgk, wuk, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q4_k<4, 2>,
                             wgk, wuk, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q4_k<8, 1>,
                             wgk, wuk, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else {
        return be_launch_pdl(stream, dim3(gx, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q4_k<16, 1>,
                             wgk, wuk, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    }
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB <= 4 ? 2 : 1)) void k_gguf_dp4a_fused_gu_swiglu_q6_k(
    const GgufQ6K* __restrict__ wg,
    const GgufQ6K* __restrict__ wu,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ act_f32,
    int8_t*        __restrict__ act_q8,
    float*         __restrict__ act_sc,
    float*         __restrict__ act_sum,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t act_kind, float clamp_limit)
{
    static_assert(RPW == 1 || RPW == 2 || RPW == 4, "RPW must divide 4");
    BE_PDL_ENTRY();
    constexpr uint32_t kSubC = 8u * static_cast<uint32_t>(RPW);
    constexpr uint32_t kSubs = 32u / kSubC;

    const uint32_t bn = blockIdx.x << 5u;
    const uint32_t m0 = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) float    s_act[MB][32];
    __shared__ __align__(16) uint32_t s_q6[8][224];

    if (bn < N && m0 < M) {
        const uint32_t tid      = threadIdx.x;
        const uint32_t warp     = tid >> 5u;
        const uint32_t lane     = tid & 31u;
        const uint32_t blk_in_w = lane >> 3u;
        const uint32_t s        = lane & 7u;
        const uint32_t h        = s >> 2u;
        const uint32_t pair     = (s >> 1u) & 1u;
        const uint32_t is       = s & 1u;
        const uint32_t bpr      = K >> 8u;
        const uint32_t n_g32    = K >> 5u;
        const uint32_t m_cnt    = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32    = reinterpret_cast<const int32_t*>(x_q8);

        for (uint32_t sub = 0u; sub < kSubs; ++sub) {
            const uint32_t row0 = bn + sub * kSubC + warp * static_cast<uint32_t>(RPW);
            const GgufQ6K* wgr[RPW];
            const GgufQ6K* wur[RPW];
            float ag[RPW][MB];
            float au[RPW][MB];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
                wgr[r] = wg + static_cast<size_t>(rr) * bpr;
                wur[r] = wu + static_cast<size_t>(rr) * bpr;
                #pragma unroll
                for (int u = 0; u < MB; ++u) { ag[r][u] = 0.0f; au[r][u] = 0.0f; }
            }

            if constexpr (MB == 1) {
                const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
                const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
                for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                    const uint32_t b = b0 + blk_in_w;
                    const bool b_ok = (b < bpr);
                    int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                    float xsc_lo = 0.0f, xsc_hi = 0.0f;
                    if (b_ok) {
                        const uint32_t g32_lo = (b << 3u) + (h << 2u) + pair;
                        const uint32_t g32_hi = g32_lo + 2u;
                        x_lo   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (is << 2u)));
                        x_hi   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (is << 2u)));
                        xsc_lo = __ldg(&x_sc_m0[g32_lo]);
                        xsc_hi = __ldg(&x_sc_m0[g32_hi]);
                    }
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1;
                        uint32_t lead = gguf_q6_k_stage4_smem(wgr[r], b0, bpr, lane, s_q6[warp]);
                        if (b_ok) {
                            gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, ql, qh, sc0, sc1);
                            ag[r][0] = fmaf(static_cast<float>(gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)), sc0 * xsc_lo,
                                       fmaf(static_cast<float>(gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi)), sc1 * xsc_hi, ag[r][0]));
                        }
                        __syncwarp();
                        lead = gguf_q6_k_stage4_smem(wur[r], b0, bpr, lane, s_q6[warp]);
                        if (b_ok) {
                            gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, ql, qh, sc0, sc1);
                            au[r][0] = fmaf(static_cast<float>(gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)), sc0 * xsc_lo,
                                       fmaf(static_cast<float>(gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi)), sc1 * xsc_hi, au[r][0]));
                        }
                        __syncwarp();
                    }
                }
            } else {
                __shared__ __align__(16) GgufK6Smem<MB> sm;
                gguf_k6_zero_unused<MB>(sm, m_cnt, tid);
                const uint32_t slot     = (blk_in_w << 2u) + (h << 1u) + pair;
                const uint32_t g32_lo_l = (blk_in_w << 3u) + (h << 2u) + pair;
                const uint32_t g32_hi_l = g32_lo_l + 2u;
                const uint32_t is_off   = is << 2u;

                for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                    gguf_k6_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                    __syncthreads();
                    const uint32_t b = b0 + blk_in_w;
                    const bool b_ok = (b < bpr);
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        int32_t qlg[4], qhg[4], qlu[4], qhu[4];
                        float sc0g, sc1g, sc0u, sc1u;
                        uint32_t lead = gguf_q6_k_stage4_smem(wgr[r], b0, bpr, lane, s_q6[warp]);
                        if (b_ok) gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, qlg, qhg, sc0g, sc1g);
                        __syncwarp();
                        lead = gguf_q6_k_stage4_smem(wur[r], b0, bpr, lane, s_q6[warp]);
                        if (b_ok) gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, qlu, qhu, sc0u, sc1u);
                        __syncwarp();
                        if (b_ok) {
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_a[u][slot][is_off]);
                                const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_b[u][slot][is_off]);
                                const float xsc_lo = sm.xsc[u][g32_lo_l];
                                const float xsc_hi = sm.xsc[u][g32_hi_l];
                                ag[r][u] = fmaf(static_cast<float>(gguf_dp4a_4(qlg[0], qlg[1], qlg[2], qlg[3], x_lo)), sc0g * xsc_lo,
                                           fmaf(static_cast<float>(gguf_dp4a_4(qhg[0], qhg[1], qhg[2], qhg[3], x_hi)), sc1g * xsc_hi, ag[r][u]));
                                au[r][u] = fmaf(static_cast<float>(gguf_dp4a_4(qlu[0], qlu[1], qlu[2], qlu[3], x_lo)), sc0u * xsc_lo,
                                           fmaf(static_cast<float>(gguf_dp4a_4(qhu[0], qhu[1], qhu[2], qhu[3], x_hi)), sc1u * xsc_hi, au[r][u]));
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t out_col   = row0 + static_cast<uint32_t>(r);
                const uint32_t local_col = out_col - bn;
                const bool     col_ok    = (out_col < N);
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float gv = warp_sum_f32(ag[r][u]);
                        const float uv = warp_sum_f32(au[r][u]);
                        if (lane == 0u) {
                            const float av = col_ok ? eval_mlp_act(gv, uv, act_kind, clamp_limit) : 0.0f;
                            if (act_q8 != nullptr) {
                                s_act[u][local_col] = av;
                            } else if (col_ok && act_f32 != nullptr) {
                                act_f32[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_col] = av;
                            }
                        }
                    }
                }
            }
        }

        if (act_q8 != nullptr) {
            __syncthreads();
            const uint32_t out_g     = blockIdx.x;
            const uint32_t n_out_g32 = (N + 31u) >> 5u;
            int32_t* act_q8_i32      = reinterpret_cast<int32_t*>(act_q8);
            for (uint32_t u = warp; u < m_cnt; u += 8u) {
                const float v = s_act[u][lane];
                if (act_f32 != nullptr && bn + lane < N) {
                    act_f32[static_cast<size_t>(m0 + u) * N + bn + lane] = v;
                }
                const size_t dst_g = static_cast<size_t>(m0 + u) * n_out_g32 + out_g;
                gguf_warp_quant_g32_store(v, act_q8_i32 + dst_g * 8ULL, &act_sc[dst_g], &act_sum[dst_g], lane);
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_fused_gu_swiglu_q6_k(
    const void* wg,
    const void* wu,
    const int8_t* x_q8,
    const float* x_sc,
    float* act_f32,
    int8_t* act_q8,
    float* act_sc,
    float* act_sum,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t act_kind = 0u,
    float clamp_limit = 10.0f,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !wg || !wu || !x_q8 || !x_sc) {
        return cudaErrorInvalidValue;
    }
    if (!act_f32 && !act_q8) return cudaErrorInvalidValue;
    if (act_q8 && (!act_sc || !act_sum)) return cudaErrorInvalidValue;

    const auto* wgk = reinterpret_cast<const GgufQ6K*>(wg);
    const auto* wuk = reinterpret_cast<const GgufQ6K*>(wu);
    const uint32_t gx = (N + 31u) >> 5u;

    if (M == 1u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q6_k<1, 2>,
                             wgk, wuk, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q6_k<4, 2>,
                             wgk, wuk, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q6_k<8, 1>,
                             wgk, wuk, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else {
        return be_launch_pdl(stream, dim3(gx, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q6_k<16, 1>,
                             wgk, wuk, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    }
}

} // namespace bloodengine::spark::gguf_dp4a
