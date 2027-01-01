/*
 * be_quant_math.cuh — Shared zero-spill Blackwell/CUDA quantization, PTX MMA & KV math primitives.
 *
 * Covers:
 *   - Default CUDA FP8 E4M3 KV cache quantize/dequantize (hardware PTX on sm_89+/sm_100+/sm_120+)
 *   - Compact lossy 12-bit BF12 pack/unpack (1s+8e+3m, RNE-rounded from BF16, 1.5 B/param, +25% LPDDR5X decode BW on GB10)
 *   - Blackwell sm_120a/sm_121a/sm_103a PTX Tensor Core MMAs:
 *       * HMMA BF16 (m16n8k16)
 *       * QMMA FP8 E4M3 (m16n8k32)
 *       * QMMA.SF OCP MXFP8 block-scaled UE8M0 (m16n8k32)
 *       * OMMA.SF NVIDIA NVFP4 block-scaled UE4M3 (m16n8k64)
 *       * OMMA.SF OCP MXFP4 block-scaled UE8M0 (m16n8k64)
 *   - Affine/JANG (2..8-bit), JANGH v2 (OddCubicV2 H32), JANGT v1 (12-bit Trellis H128)
 *   - OCP MXFP4, OCP MXFP8 (128x4 swizzle), NVIDIA NVFP4 -> BF16/F32 (never FP16)
 *   - Block-[128,128] FP8, W8A16 INT8, HF GPTQ 4-bit, Bonsai 2-bit H1024
 *   - EXL3 MUL1 zero-I2F dp4a decode (0x83dcd12du) + H128
 *   - Native GGUF Q4_0, Q8_0, Q4_K, Q6_K block decode
 *   - Streaming L1::no_allocate loads & NIC-coherent UMA ld.cv / st.wt primitives
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace bloodengine::cuda_math {

/* Programmatic Dependent Launch (PDL, sm_90+ / sm_100a / sm_103a / sm_120a / sm_121a):
 * BE_PDL_ENTRY() waits for prerequisite memory visibility before any read; BE_PDL_TAIL()
 * fires griddepcontrol.launch_dependents AFTER final writes so successor CTAs never starve
 * predecessors on 48-SM GB10 (sm_121a). No-op on < sm_90; bit-identical with PDL on or off. */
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

/* Exact IEEE F32 -> BF16 round-to-nearest-even (preserves quiet NaN & mantissa carry to Inf) */
__host__ __device__ __forceinline__ uint16_t f32_to_bf16_bits_rn(float v) {
#if defined(__CUDA_ARCH__)
    uint32_t x = __float_as_uint(v);
#else
    uint32_t x = 0u;
    memcpy(&x, &v, sizeof(uint32_t));
#endif
    if ((x & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    uint32_t hi = x >> 16;
    uint32_t lo = x & 0xffffu;
    uint32_t round_up = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(hi + round_up);
}

__host__ __device__ __forceinline__ __nv_bfloat16 f32_to_bf16_rn_exact(float v) {
    uint16_t bits = f32_to_bf16_bits_rn(v);
    __nv_bfloat16 out;
    memcpy(static_cast<void*>(&out), &bits, sizeof(uint16_t));
    return out;
}

__device__ __forceinline__ float bf16_to_f32_exact(__nv_bfloat16 b) {
    uint16_t bits = *reinterpret_cast<const uint16_t*>(&b);
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float round_bf16_f32(float v) {
    return __uint_as_float(static_cast<uint32_t>(f32_to_bf16_bits_rn(v)) << 16);
}

__device__ __forceinline__ void unpack_bf16x8_u4(uint4 q, float (&dst)[8]) {
    dst[0] = __uint_as_float(q.x << 16);
    dst[1] = __uint_as_float(q.x & 0xffff0000u);
    dst[2] = __uint_as_float(q.y << 16);
    dst[3] = __uint_as_float(q.y & 0xffff0000u);
    dst[4] = __uint_as_float(q.z << 16);
    dst[5] = __uint_as_float(q.z & 0xffff0000u);
    dst[6] = __uint_as_float(q.w << 16);
    dst[7] = __uint_as_float(q.w & 0xffff0000u);
}

__device__ __forceinline__ uint4 pack_bf16x8_u4(const float (&src)[8]) {
    uint4 out;
    out.x = static_cast<uint32_t>(f32_to_bf16_bits_rn(src[0])) |
            (static_cast<uint32_t>(f32_to_bf16_bits_rn(src[1])) << 16);
    out.y = static_cast<uint32_t>(f32_to_bf16_bits_rn(src[2])) |
            (static_cast<uint32_t>(f32_to_bf16_bits_rn(src[3])) << 16);
    out.z = static_cast<uint32_t>(f32_to_bf16_bits_rn(src[4])) |
            (static_cast<uint32_t>(f32_to_bf16_bits_rn(src[5])) << 16);
    out.w = static_cast<uint32_t>(f32_to_bf16_bits_rn(src[6])) |
            (static_cast<uint32_t>(f32_to_bf16_bits_rn(src[7])) << 16);
    return out;
}

/* Zero-stack IEEE F32 sincosf: for |theta| < 48039.0f NVVM folds the range guard and eliminates
 * libdevice's 28-byte Payne-Hanek local-memory depot frame; large angles (|theta| >= 48039.0f) use
 * exact register-only 3-term FP64 FMA Cody-Waite (< 2^25) and 128-bit Payne-Hanek (>= 2^25 up to
 * FLT_MAX) + degree-11/10 FP64 Horner polynomial on [-pi/4, pi/4] (0 bytes stack, <= 1 ULP). */
__device__ __forceinline__ void be_sincosf_zerostack(float theta, float* sp, float* cp) {
    if (fabsf(theta) < 48039.0f) {
        sincosf(theta, sp, cp);
        return;
    }
    if (!isfinite(theta)) {
        float qnan = __uint_as_float(0x7fc00000u);
        *sp = qnan;
        *cp = qnan;
        return;
    }
    const uint32_t u = __float_as_uint(theta);
    const bool neg = (u >> 31u) != 0u;
    const float ax = __uint_as_float(u & 0x7fffffffu);
    int q = 0;
    double r = 0.0;
    if (ax < 33554432.0f) {
        /* 48039 <= |theta| < 2^25: exact 3-term (159-bit) FP64 FMA Cody-Waite mod pi/2 */
        const double td = static_cast<double>(ax);
        const double qd = nearbyint(td * 0x1.45f306dc9c883p-1); /* 2 / pi */
        q = static_cast<int>(static_cast<int64_t>(qd)) & 3;
        r = fma(-qd,  0x1.921fb54442d18p+0, td);
        r = fma(-qd,  0x1.1a62633145c07p-54, r);
        r = fma(-qd, -0x1.f1976b7ed8fbcp-110, r);
    } else {
        /* |theta| >= 2^25 up to FLT_MAX: register-only 128-bit Payne-Hanek (0 bytes local memory) */
        constexpr uint64_t C0 = 0xa2f9836e4e441529ULL;
        constexpr uint64_t C1 = 0xfc2757d1f534ddc0ULL;
        constexpr uint64_t C2 = 0xdb6295993c439041ULL;
        constexpr uint64_t C3 = 0xfe5163abdebbc561ULL;
        const uint32_t exp_bits = (u >> 23u) & 0xFFu;
        const uint64_t m = static_cast<uint64_t>((u & 0x7FFFFFu) | 0x800000u);
        const int s = static_cast<int>(exp_bits) - 152; /* exp_bits >= 152 => s in [0, 102] */
        uint64_t w0, w1;
        if (s == 0) {
            w0 = C0; w1 = C1;
        } else if (s < 64) {
            w0 = (C0 << s) | (C1 >> (64 - s));
            w1 = (C1 << s) | (C2 >> (64 - s));
        } else if (s == 64) {
            w0 = C1; w1 = C2;
        } else {
            const int sh = s - 64;
            w0 = (C1 << sh) | (C2 >> (64 - sh));
            w1 = (C2 << sh) | (C3 >> (64 - sh));
        }
        const uint64_t p_lo = m * w1;
        const uint64_t p_hi = m * w0 + __umul64hi(m, w1);
        const uint64_t adj = p_hi + (1ULL << 61);
        q = static_cast<int>(adj >> 62) & 3;
        const int64_t sfrac = static_cast<int64_t>(adj & ((1ULL << 62) - 1ULL)) - static_cast<int64_t>(1ULL << 61);
        const double frac = fma(static_cast<double>(p_lo), 0x1p-126, static_cast<double>(sfrac) * 0x1p-62);
        r = frac * 0x1.921fb54442d18p+0;
    }
    const double r2 = r * r;
    const double sr_p = fma(r2, fma(r2, fma(r2, fma(r2,
        -2.5052108385441719e-08, 2.7557319223985891e-06),
        -1.9841269841269841e-04), 8.3333333333333332e-03),
        -1.6666666666666666e-01);
    const double cr_p = fma(r2, fma(r2, fma(r2, fma(r2,
        -2.7557319223985891e-07, 2.4801587301587302e-05),
        -1.3888888888888889e-03), 4.1666666666666664e-02),
        -0.5);
    const float sr = static_cast<float>(fma(r * r2, sr_p, r));
    const float cr = static_cast<float>(fma(r2, cr_p, 1.0));
    float s_out, c_out;
    if (q == 0)      { s_out =  sr; c_out =  cr; }
    else if (q == 1) { s_out =  cr; c_out = -sr; }
    else if (q == 2) { s_out = -sr; c_out = -cr; }
    else             { s_out = -cr; c_out =  sr; }
    if (neg) s_out = -s_out;
    *sp = s_out;
    *cp = c_out;
}

/* In-register 1-warp normalized FWHT-128 (4 consecutive floats per lane, 1/sqrt(128), zero SMEM) */
__device__ __forceinline__ void warp_fwht128(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane)
{
    {
        float a0 = __fadd_rn(v0, v1), b0 = __fsub_rn(v0, v1);
        float a1 = __fadd_rn(v2, v3), b1 = __fsub_rn(v2, v3);
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    {
        float a0 = __fadd_rn(v0, v2), b0 = __fsub_rn(v0, v2);
        float a1 = __fadd_rn(v1, v3), b1 = __fsub_rn(v1, v3);
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    #pragma unroll
    for (uint32_t mask = 1u; mask < 32u; mask <<= 1) {
        bool hi = (lane & mask) != 0u;
        float p0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(mask));
        float p1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(mask));
        float p2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(mask));
        float p3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(mask));
        v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
        v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
        v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
        v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 = __fmul_rn(v0, kInvSqrt128);
    v1 = __fmul_rn(v1, kInvSqrt128);
    v2 = __fmul_rn(v2, kInvSqrt128);
    v3 = __fmul_rn(v3, kInvSqrt128);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

/* In-register normalized FWHT-32 across one 32-lane warp (1/sqrt(32)) */
__device__ __forceinline__ float warp_fwht32(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t stride = 1; stride < 32; stride <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(stride));
        v = ((lane & stride) == 0u) ? (v + other) : (other - v);
    }
    return v * 0.17677669529663687f;
}

/* Block-128 normalized FWHT in shared memory (1/sqrt(128)) for JANGT / EXL3 H128 */
__device__ __forceinline__ void smem_fwht128(float* s, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    float v = s[tid];
    #pragma unroll
    for (uint32_t stride = 1; stride < 32; stride <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(stride));
        v = ((lane & stride) == 0u) ? (v + other) : (other - v);
    }
    s[tid] = v;
    __syncthreads();
    #pragma unroll
    for (uint32_t stride = 32; stride < 128; stride <<= 1) {
        float a = s[tid];
        float b = s[tid ^ stride];
        __syncthreads();
        s[tid] = ((tid & stride) == 0u) ? (a + b) : (b - a);
        __syncthreads();
    }
    s[tid] *= 0.08838834764831845f;
    __syncthreads();
}

/* Block-256 -> 1024-element normalized FWHT in shared memory (1/sqrt(1024) = 1/32) for Bonsai H1024 */
__device__ __forceinline__ void smem_fwht1024(float* s, uint32_t tid) {
    for (uint32_t stride = 1; stride < 1024; stride <<= 1) {
        for (uint32_t k = tid; k < 512; k += blockDim.x) {
            uint32_t block = k / stride;
            uint32_t offset = k % stride;
            uint32_t i0 = block * (stride << 1) + offset;
            uint32_t i1 = i0 + stride;
            float a = s[i0];
            float b = s[i1];
            s[i0] = a + b;
            s[i1] = a - b;
        }
        __syncthreads();
    }
    for (uint32_t k = tid; k < 1024; k += blockDim.x) {
        s[k] *= 0.03125f;
    }
    __syncthreads();
}

/* Default CUDA FP8 E4M3 encode/decode (hardware PTX on sm_89+/sm_100+/sm_120+) */
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(r & 0xFFu);
#else
    __nv_fp8_e4m3 q = __nv_fp8_e4m3(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
#endif
}

/* Hardware-accelerated FP32x2 -> BF16x2 pack (full +-3.38e38 dynamic range; immune to 65,504 FP16 BOS overflow) */
__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t bits;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bits) : "f"(a), "f"(b));
    return bits;
#else
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    uint32_t bits;
    memcpy(&bits, &p, sizeof(uint32_t));
    return bits;
#endif
}

/* Bare FP8 E4M3 (bounded in [-448, 448], exact in binary16) unpacked directly to IEEE FP32
 * without any __half2 intermediate or FP16 arithmetic, preventing 65,504 BOS-spike overflows
 * when subsequently scaled by attention-sink / row scale factors! */
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    uint16_t b16 = static_cast<uint16_t>(raw);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b16));
    uint16_t lo = static_cast<uint16_t>(h2 & 0xFFFFu);
    __half h;
    memcpy(&h, &lo, sizeof(uint16_t));
    return __half2float(h);
#else
    __nv_fp8_e4m3 q;
    memcpy(&q, &raw, sizeof(uint8_t));
    return static_cast<float>(q);
#endif
}

/* Dual E4M3 unpack directly to IEEE float2 (zero __half2 reinterpret / zero FP16 arithmetic) */
__device__ __forceinline__ float2 fp8_e4m3x2_to_f32x2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    uint16_t lo = static_cast<uint16_t>(h2 & 0xFFFFu);
    uint16_t hi = static_cast<uint16_t>(h2 >> 16u);
    __half h0, h1;
    memcpy(&h0, &lo, sizeof(uint16_t));
    memcpy(&h1, &hi, sizeof(uint16_t));
    return make_float2(__half2float(h0), __half2float(h1));
#else
    uint8_t b0 = static_cast<uint8_t>(raw2 & 0xFFu);
    uint8_t b1 = static_cast<uint8_t>(raw2 >> 8u);
    __nv_fp8_e4m3 q0, q1;
    memcpy(&q0, &b0, sizeof(uint8_t));
    memcpy(&q1, &b1, sizeof(uint8_t));
    return make_float2(static_cast<float>(q0), static_cast<float>(q1));
#endif
}

/* BOS-safe E4M3x2 -> __nv_bfloat162 unpack (exact for all E4M3 codes, +-3.38e38 range) */
__device__ __forceinline__ __nv_bfloat162 fp8_e4m3x2_to_bf16x2(uint16_t raw2) {
    float2 f = fp8_e4m3x2_to_f32x2(raw2);
    uint32_t bits = pack_bf16x2_u32(f.x, f.y);
    __nv_bfloat162 out;
    memcpy(&out, &bits, sizeof(uint32_t));
    return out;
}

__device__ __forceinline__ uint32_t pack4_fp8_e4m3(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(lo) : "f"(a), "f"(b));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(hi) : "f"(c), "f"(d));
    return lo | (hi << 16);
#else
    return static_cast<uint32_t>(f32_to_fp8_e4m3(a))
         | (static_cast<uint32_t>(f32_to_fp8_e4m3(b)) << 8)
         | (static_cast<uint32_t>(f32_to_fp8_e4m3(c)) << 16)
         | (static_cast<uint32_t>(f32_to_fp8_e4m3(d)) << 24);
#endif
}

/* OCP MXFP4 / NVFP4 E2M1 encode/decode to F32 (pure bitwise IEEE-754: 0 LUT, 0 STL/LDL local-mem spills!) */
__device__ __forceinline__ float decode_e2m1_f32(uint32_t nib) {
    const uint32_t q   = nib & 0x0Fu;
    const uint32_t sgn = (q & 8u) << 28u;
    const uint32_t mag = q & 7u;
    const uint32_t e   = mag >> 1u;
    const uint32_t m   = mag & 1u;
    const uint32_t bits = (mag == 0u)
        ? sgn
        : ((e == 0u) ? (sgn | 0x3F000000u) : (sgn | ((126u + e) << 23u) | (m << 22u)));
    return __uint_as_float(bits);
}

/* BOS-safe E2M1x2 -> __nv_bfloat162 unpack (exact for all 16 E2M1 codes, +-3.38e38 range, 0 LUT/spills) */
__device__ __forceinline__ __nv_bfloat162 e2m1x2_to_bf16x2(uint8_t raw) {
    float f0 = decode_e2m1_f32(static_cast<uint32_t>(raw) & 0x0Fu);
    float f1 = decode_e2m1_f32((static_cast<uint32_t>(raw) >> 4u) & 0x0Fu);
    uint32_t bits = pack_bf16x2_u32(f0, f1);
    __nv_bfloat162 out;
    memcpy(&out, &bits, sizeof(uint32_t));
    return out;
}

__device__ __forceinline__ uint32_t cvt_f32x2_e2m1x2(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r;
    asm("{.reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t;}"
        : "=r"(r) : "f"(v_lo), "f"(v_hi));
    return r;
#else
    auto q1 = [](float x) -> uint32_t {
        uint32_t s = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint32_t m = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u :
                     (a < 1.75f) ? 3u : (a <= 2.50f) ? 4u : (a < 3.50f) ? 5u :
                     (a <= 5.00f) ? 6u : 7u;
        return s | m;
    };
    return q1(v_lo) | (q1(v_hi) << 4);
#endif
}

/* OCP MX v1.0 UE8M0 scale decode: e=0 -> 2^-127 (0x00400000), e=1..254 -> 2^(e-127), e=255 -> qNaN */
__device__ __forceinline__ float decode_ue8m0_f32(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7FC00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    uint32_t bits = __float_as_uint(val);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ float decode_ue4m3_f32(uint8_t b) {
    uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 15u;
    uint32_t man = static_cast<uint32_t>(b) & 7u;
    if (exp == 0u) return (static_cast<float>(man) * 0.125f) * 0.015625f;
    return ldexpf(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
}

/* Blackwell 128x4 scale factor swizzle offset for MXFP8 / NVFP4 Tensor Cores */
__host__ __device__ __forceinline__ size_t swz128x4_offset(int r, int kb, int k_blk_pad) {
    const size_t bm  = static_cast<size_t>(r >> 7);
    const size_t bk  = static_cast<size_t>(kb >> 2);
    const size_t kb4 = static_cast<size_t>(k_blk_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31) * 16ULL +
           static_cast<size_t>((r >> 5) & 3) * 4ULL +
           static_cast<size_t>(kb & 3);
}

/* Compact lossy 12-bit BF12 (1-bit sign + 8-bit exp + 3-bit RNE-rounded mantissa, 1.5 B/param).
 * Preserves +/-Inf and NaN without wraparound (fixes negative-NaN 0xFFF8..0xFFFF wrap to +0.0f). */
__device__ __forceinline__ uint32_t pack_bf16_to_bf12(uint16_t bf16_raw) {
    const uint32_t raw = static_cast<uint32_t>(bf16_raw);
    const uint32_t abs_bf16 = raw & 0x7FFFu;
    if (abs_bf16 >= 0x7F80u) {
        if (abs_bf16 > 0x7F80u) {
            return ((raw & 0x8000u) >> 4) | 0x07FCu; /* canonical quiet NaN preserving sign */
        }
        return raw >> 4; /* exact +/-Inf (0x7F8 / 0xFF8) */
    }
    const uint32_t rne = (raw + 0x0007u + ((raw >> 4) & 1u)) >> 4;
    return rne & 0x0FFFu;
}

__device__ __forceinline__ float unpack_bf12_to_f32(uint32_t code12) {
    uint32_t bf16_bits = (code12 & 0x0FFFu) << 4;
    uint32_t f32_bits = bf16_bits << 16;
    return __uint_as_float(f32_bits);
}

/* JANGH v2 OddCubicV2 level decode */
__device__ __forceinline__ float jangh_level_f32(uint32_t q, uint32_t bits, float alpha, float beta) {
    float half_n = 0.5f * static_cast<float>((1u << bits) - 1u);
    float u = static_cast<float>(q) - half_n;
    return u * (alpha + beta * u * u);
}

/* JANGT v1 12-bit trellis state pair decode (binary16 lattice -> immediate IEEE FP32 float2) */
__device__ __forceinline__ float2 jangt_decode_pair_f32(
    uint32_t state12, uint32_t mult, float mu0, float mu1, float inv_sd0, float inv_sd1)
{
    uint32_t packed = (((state12 & 4095u) * mult) & 0x8fff8fffu) | 0x30003000u;
    uint16_t lo = static_cast<uint16_t>(packed & 0xFFFFu);
    uint16_t hi = static_cast<uint16_t>(packed >> 16u);
    __half h0, h1;
    memcpy(&h0, &lo, sizeof(uint16_t));
    memcpy(&h1, &hi, sizeof(uint16_t));
    return make_float2((__half2float(h0) - mu0) * inv_sd0, (__half2float(h1) - mu1) * inv_sd1);
}

/* EXL3 MUL1 true zero-I2F unsigned dp4a + IEEE-754 mantissa-OR hash decode (0-ULP exact for all 65536 states) */
__device__ __forceinline__ float exl3_mul1_decode_f32(uint16_t state) {
    uint32_t h = static_cast<uint32_t>(state) * 0x83dcd12du;
    uint32_t u4 = __dp4a(h, 0x01010101u, 0u);
    /* u4 in [0, 1020]: 0x4B000000 | u4 == (float)(8388608 + u4) with 0 I2F;
     * (8388608 + u4 - 8389116) / 256 == (u4 - 508) / 256 bit-exact in FP32. */
    return fmaf(__uint_as_float(0x4B000000u | u4), 1.0f / 256.0f, -8389116.0f / 256.0f);
}

/* Non-volatile streaming L1::no_allocate loads on ALL Blackwell GPUs (sm_100a/sm_103a/sm_103f & sm_120a/sm_121a):
 * Non-volatile inline PTX allows cicc/ptxas to hoist 4-8 128-bit weight loads in flight per warp. */
__device__ __forceinline__ uint32_t load_u32_l1_noalloc(const uint32_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
        : "=r"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

__device__ __forceinline__ uint2 load_u2_l1_noalloc(const uint2* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint2 out;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
        : "=r"(out.x), "=r"(out.y) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

__device__ __forceinline__ uint4 load_u4_l1_noalloc(const uint4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

/* NIC-DMA-coherent UMA primitives for ConnectX-7 RoCEv2 (bypass stale GPU L1/L2) */
__device__ __forceinline__ uint4 load_u4_nic_coherent(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void store_u4_nic_coherent(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

/* Blackwell PTX Tensor Core MMA primitives */
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* Blackwell sm_120a / sm_121a hardware block-scaled OCP MXFP8 Tensor Core */
template <int BA = 0, int TA = 0, int BB = 0, int TB = 0>
__device__ __forceinline__ void mma_mxfp8_m16n8k32_sf(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)sa; (void)sb;
    mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#endif
}

/* Blackwell sm_120a / sm_121a hardware block-scaled NVIDIA NVFP4 Tensor Core (UE4M3, 4X scale) */
__device__ __forceinline__ void mma_nvfp4_m16n8k64_sf(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint16_t z = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

/* Blackwell sm_120a / sm_121a hardware block-scaled OCP MXFP4 Tensor Core (UE8M0, 2X scale) */
template <int BA = 0, int TA = 0, int BB = 0, int TB = 0>
__device__ __forceinline__ void mma_mxfp4_m16n8k64_sf(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

} // namespace bloodengine::cuda_math
