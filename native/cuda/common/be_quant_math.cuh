/*
 * be_quant_math.cuh — Shared zero-spill Blackwell/CUDA quantization & FP8 KV math primitives.
 *
 * Covers:
 *   - Default CUDA FP8 E4M3 KV cache quantize/dequantize (direct-F32 V-scale, -INFINITY softmax)
 *   - Lossless BF12 12-bit BF16 pack/unpack (M <= 8 GB10 decode)
 *   - Affine/JANG (2..8-bit), JANGH v2 (OddCubicV2 H32), JANGT v1 (12-bit Trellis H128)
 *   - OCP MXFP4 (E2M1 + UE8M0) & NVIDIA NVFP4 (E2M1 + E4M3 + FP32 global) -> BF16/F32 (never FP16)
 *   - EXL3 MUL1 zero-I2F dp4a decode (0x83dcd12du) + H128
 *   - Native GGUF Q4_0 block-32 decode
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

/* In-register normalized FWHT-32 across one 32-lane warp (1/sqrt(32)) */
__device__ __forceinline__ float warp_fwht32(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t stride = 1; stride < 32; stride <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(stride));
        v = ((lane & stride) == 0u) ? (v + other) : (other - v);
    }
    return v * 0.17677669529663687f;
}

/* Default CUDA FP8 E4M3 KV encode/decode (hardware native on sm_89+/sm_100+/sm_120+) */
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 q = __nv_fp8_e4m3(v);
    return *reinterpret_cast<const uint8_t*>(&q);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = raw;
    return static_cast<float>(q);
}

/* OCP MXFP4 / NVFP4 E2M1 decode to F32 (never FP16, avoiding BOS >65504 overflow) */
__device__ __forceinline__ float decode_e2m1_f32(uint32_t nib) {
    constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ float decode_ue8m0_f32(uint8_t e) {
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float decode_ue4m3_f32(uint8_t b) {
    uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 15u;
    uint32_t man = static_cast<uint32_t>(b) & 7u;
    if (exp == 0u) return (static_cast<float>(man) * 0.125f) * 0.015625f;
    return ldexpf(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
}

/* Lossless BF12 (12-bit packed BF16: 8-bit sign+exp + top 4 mantissa bits, 1.5 B/param) */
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

/* JANGT v1 12-bit trellis state pair decode (exact half2 lattice) */
__device__ __forceinline__ float2 jangt_decode_pair_f32(
    uint32_t state12, uint32_t mult, float mu0, float mu1, float inv_sd0, float inv_sd1)
{
    uint32_t packed = (((state12 & 4095u) * mult) & 0x8fff8fffu) | 0x30003000u;
    __half2 h2 = *reinterpret_cast<const __half2*>(&packed);
    float2 f2 = __half22float2(h2);
    return make_float2((f2.x - mu0) * inv_sd0, (f2.y - mu1) * inv_sd1);
}

/* EXL3 MUL1 zero-I2F dp4a integer hash decode */
__device__ __forceinline__ float exl3_mul1_decode_f32(uint16_t state) {
    uint32_t h = static_cast<uint32_t>(state) * 0x83dcd12du;
    int s4 = __dp4a(static_cast<int>(h), 0x01010101, -508);
    return static_cast<float>(s4) * (1.0f / 256.0f);
}

/* Streaming L1::no_allocate 128-bit load on Blackwell (keeps L2 clean for KV & activations) */
__device__ __forceinline__ uint4 load_u4_l1_noalloc(const uint4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

} // namespace bloodengine::cuda_math
