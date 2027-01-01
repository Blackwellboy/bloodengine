/*
 * spark_strata_pager.cuh — Live GPU Strata 3-Tier NVMe Expert Pager for Blackwell GB10
 *                          (Bridges `be_expert_strata.h` to Zero-Sync CUDA MoE Execution).
 *
 * Clean-room dual-compile C++17 / CUDA (sm_121a) header (`namespace bloodengine::spark::strata_gpu`):
 *   1. Universal 10-Codec GPU Metadata Bridge (`SparkStrataQuantCodec`, `SparkStrataExpertLayout`):
 *        NVFP4, MXFP8, BlockFP8, JANG_AFFINE, JANGH2, JANGT, EXL3, GGUF_Q4_K, GGUF_Q6_K, BF16.
 *      Maps losslessly onto `be_expert_strata.h`'s `BeStrataCodec` and multi-tensor extent
 *      descriptors while preserving exact GPU weight/scale/bias/aux slot layouts.
 *   2. Fixed-Ceiling Zero-Explosion GPU Expert Slot Pool (`SparkStrataGpuPool`):
 *      - Allocates ONE contiguous 4096-aligned GPU buffer `d_slot_pool` of
 *        `num_vram_slots * slot_stride_bytes` (advisory VRAM budget; NEVER refuses load,
 *        clamping gracefully to minimal streaming `>= top_k` slots!).
 *      - Allocates ONE tiny pinned double-buffered DMA transfer staging ring
 *        (`2 * top_k * slot_stride_bytes`, `cudaHostAlloc` on CUDA / 4K-aligned prefaulted
 *        on host) registered with Linux raw `io_uring` (`IORING_OP_READ_FIXED`)!
 *      - Maintains GPU-resident `d_slot_table[L * E]` mapping `(layer, expert) -> slot_idx`
 *        (`-1` if cold on NVMe) plus compact async-uploaded `d_active_ptrs[M * top_k]`.
 *      - Strict GB10 UMA Rule: when `is_uma = true` (default), `ram_tier_bytes = 0` — ZERO
 *        duplicate host RAM tier; NVMe `O_DIRECT` reads directly into pinned staging ->
 *        `cudaMemcpyAsync` into `d_slot_pool[slot]` on dedicated `dma_stream`!
 *   3. Zero-Sync `L+1` & `L+2` Async Prefetch Overlap + Prefill Histogram Warmup:
 *      - `warm_from_prefill(...)` drives `be_expert_strata.h` prefill histogram ranking & CMS
 *        seeding to populate hot GPU slots BEFORE decode token 0 (`0` cold misses on token 0!).
 *      - `resolve_layer_batch(...)` resolves active experts via `BeStrataPolicy` (Global Shared
 *        W-TinyLFU + GDSF pool), streams cold misses through the double-buffered pinned staging
 *        ring on `dma_stream` + `cudaEventRecord` + `cudaStreamWaitEvent(compute_stream, ev)`
 *        (ZERO `cudaDeviceSynchronize()`!), uploads `d_active_ptrs[M * top_k]`, and enqueues
 *        deterministic `L+1` and `L+2` dual-stage async NVMe prefetches.
 *   4. Blackwell PDL GPU Slot-Indirection MoE Verify Kernel (`k_strata_gpu_slot_gemv_verify`):
 *      - Strict single-exit `BE_PDL_ENTRY()` / `BE_PDL_TAIL()`, non-volatile
 *        `ld.global.nc.L1::no_allocate.v4.u32` streaming loads, 0 spills, 0 stack frame,
 *        0 `__half` / `__half2` math, 0 `--use_fast_math`.
 *      - Supports FP8 E4M3, BF16, and INT4 slot-indirect MoE projections through
 *        `d_active_ptrs[m * top_k + k]` with exact 0-ULP parity between VRAM-resident and
 *        NVMe-streamed experts.
 *
 * Licensed under the MIT License.
 */
#pragma once

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#if defined(__linux__)
#  include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__has_include)
#  if __has_include("be_expert_strata.h")
#    include "be_expert_strata.h"
#  else
#    include "../../include/be_expert_strata.h"
#  endif
#else
#  include "be_expert_strata.h"
#endif

#if defined(__CUDACC__)
#  include <cuda_runtime.h>
#  define BE_STRATA_GPU_HAS_CUDA 1
#  define BE_STRATA_GPU_HD __host__ __device__ __forceinline__
#  define BE_STRATA_GPU_D  __device__ __forceinline__
#else
#  define BE_STRATA_GPU_HAS_CUDA 0
#  define BE_STRATA_GPU_HD inline
#endif

#ifndef BE_PDL_ENTRY
#  if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#    define BE_PDL_ENTRY()                                              \
        do {                                                            \
            asm volatile("griddepcontrol.wait;" ::: "memory");          \
        } while (0)
#  else
#    define BE_PDL_ENTRY() do {} while (0)
#  endif
#endif

#ifndef BE_PDL_TAIL
#  if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#    define BE_PDL_TAIL()                                               \
        do {                                                            \
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
        } while (0)
#  else
#    define BE_PDL_TAIL() do {} while (0)
#  endif
#endif

namespace bloodengine::spark::strata_gpu {

#if BE_STRATA_GPU_HAS_CUDA
using SparkStrataStream = cudaStream_t;
#else
using SparkStrataStream = void*;
#endif

/* ============================================================================
 * 1. Universal 10-Codec GPU Metadata Bridge
 * ============================================================================ */

enum class SparkStrataQuantCodec : uint8_t {
    NVFP4       = 0u, /* 4-bit E2M1 + UE4M3 block-16 scales + FP32 tensor scale2 */
    MXFP8       = 1u, /* 8-bit E4M3 + UE8M0 block-32 scales */
    BlockFP8    = 2u, /* 8-bit E4M3 + [128, 128] FP32 weight_scale_inv */
    JANG_AFFINE = 3u, /* 2/3/4/5/6/8-bit packed U32 + BF16 scales & biases */
    JANGH2      = 4u, /* 2/3/4-bit OddCubicV2 H32 packed U32 + row scales */
    JANGT       = 5u, /* 12-bit trellis H128 packed U32 + su/scale/cs */
    EXL3        = 6u, /* MUL1 16-bit trellis state H128 packed U32 */
    GGUF_Q4_K   = 7u, /* GGUF Q4_K 256-elem 144 B superblock */
    GGUF_Q6_K   = 8u, /* GGUF Q6_K 256-elem 210 B superblock */
    BF16        = 9u, /* Dense 16-bit BF16 weights */
    COUNT       = 10u
};

struct SparkStrataCodecInfo {
    SparkStrataQuantCodec codec           = SparkStrataQuantCodec::BF16;
    BeStrataCodec         strata_codec    = BeStrataCodec::BF16;
    const char*           name            = "BF16";
    uint16_t              nominal_bpw_x10 = 160u;
    uint16_t              group_size      = 1u;
    uint16_t              block_bytes     = 2u;
    uint16_t              row_align_bytes = 16u;
    bool                  has_scales      = false;
    bool                  has_biases      = false;
    bool                  has_hadamard    = false;
};

inline bool spark_codec_valid(SparkStrataQuantCodec c) noexcept {
    return static_cast<uint8_t>(c) < static_cast<uint8_t>(SparkStrataQuantCodec::COUNT);
}

inline BeStrataCodec spark_codec_to_strata_codec(SparkStrataQuantCodec c) noexcept {
    switch (c) {
        case SparkStrataQuantCodec::NVFP4:       return BeStrataCodec::NVFP4;
        case SparkStrataQuantCodec::MXFP8:       return BeStrataCodec::MXFP8;
        case SparkStrataQuantCodec::BlockFP8:    return BeStrataCodec::FP8_PB;
        case SparkStrataQuantCodec::JANG_AFFINE: return BeStrataCodec::AFFINE;
        case SparkStrataQuantCodec::JANGH2:      return BeStrataCodec::JANGH2;
        case SparkStrataQuantCodec::JANGT:       return BeStrataCodec::JANGT;
        case SparkStrataQuantCodec::EXL3:        return BeStrataCodec::EXL3;
        case SparkStrataQuantCodec::GGUF_Q4_K:   return BeStrataCodec::GGUF_K;
        case SparkStrataQuantCodec::GGUF_Q6_K:   return BeStrataCodec::GGUF_K;
        case SparkStrataQuantCodec::BF16:        return BeStrataCodec::BF16;
        default:                                 return BeStrataCodec::BF16;
    }
}

inline SparkStrataCodecInfo spark_codec_info(SparkStrataQuantCodec c) noexcept {
    switch (c) {
        case SparkStrataQuantCodec::NVFP4:
            return SparkStrataCodecInfo{c, BeStrataCodec::NVFP4,  "NVFP4",       45u,  16u,  9u, 16u, true,  false, false};
        case SparkStrataQuantCodec::MXFP8:
            return SparkStrataCodecInfo{c, BeStrataCodec::MXFP8,  "MXFP8",       83u,  32u, 33u, 16u, true,  false, false};
        case SparkStrataQuantCodec::BlockFP8:
            return SparkStrataCodecInfo{c, BeStrataCodec::FP8_PB, "BlockFP8",    80u, 128u, 128u, 16u, true, false, false};
        case SparkStrataQuantCodec::JANG_AFFINE:
            return SparkStrataCodecInfo{c, BeStrataCodec::AFFINE, "JANG_AFFINE", 45u,  64u,  36u, 16u, true,  true,  false};
        case SparkStrataQuantCodec::JANGH2:
            return SparkStrataCodecInfo{c, BeStrataCodec::JANGH2, "JANGH2",      25u,  32u,  18u, 16u, true,  false, true};
        case SparkStrataQuantCodec::JANGT:
            return SparkStrataCodecInfo{c, BeStrataCodec::JANGT,  "JANGT",       30u, 128u,  48u, 16u, true,  false, true};
        case SparkStrataQuantCodec::EXL3:
            return SparkStrataCodecInfo{c, BeStrataCodec::EXL3,   "EXL3",        40u, 128u,  64u, 16u, true,  false, true};
        case SparkStrataQuantCodec::GGUF_Q4_K:
            return SparkStrataCodecInfo{c, BeStrataCodec::GGUF_K, "GGUF_Q4_K",   45u, 256u, 144u, 16u, true,  true,  false};
        case SparkStrataQuantCodec::GGUF_Q6_K:
            return SparkStrataCodecInfo{c, BeStrataCodec::GGUF_K, "GGUF_Q6_K",   66u, 256u, 210u, 16u, true,  false, false};
        case SparkStrataQuantCodec::BF16:
        default:
            return SparkStrataCodecInfo{SparkStrataQuantCodec::BF16, BeStrataCodec::BF16,
                                        "BF16", 160u, 1u, 2u, 16u, false, false, false};
    }
}

inline const char* spark_codec_name(SparkStrataQuantCodec c) noexcept {
    return spark_codec_info(c).name;
}

/* Exact projection byte-size estimator supporting odd unaligned (N, K) across all 10 codecs. */
inline uint32_t spark_codec_estimate_proj_bytes(
    SparkStrataQuantCodec c, uint32_t N, uint32_t K
) noexcept {
    if (N == 0u || K == 0u) return 0u;
    switch (c) {
        case SparkStrataQuantCodec::NVFP4: {
            const uint32_t row_w = be_strata_align_up_u32((K + 1u) / 2u, 16u);
            const uint32_t row_s = be_strata_align_up_u32((K + 15u) / 16u, 16u);
            return N * (row_w + row_s) + 16u; /* + FP32 scale2 */
        }
        case SparkStrataQuantCodec::MXFP8: {
            const uint32_t row_w = be_strata_align_up_u32(K, 16u);
            const uint32_t row_s = be_strata_align_up_u32((K + 31u) / 32u, 16u);
            return N * (row_w + row_s);
        }
        case SparkStrataQuantCodec::BlockFP8: {
            const uint32_t row_w  = be_strata_align_up_u32(K, 16u);
            const uint32_t nb_n   = (N + 127u) / 128u;
            const uint32_t nb_k   = (K + 127u) / 128u;
            const uint32_t sc_len = be_strata_align_up_u32(nb_n * nb_k * 4u, 16u);
            return N * row_w + sc_len;
        }
        case SparkStrataQuantCodec::JANG_AFFINE: {
            const uint32_t row_w  = be_strata_align_up_u32(((K * 4u + 31u) / 32u) * 4u, 16u);
            const uint32_t row_sb = be_strata_align_up_u32(((K + 63u) / 64u) * 4u, 16u);
            return N * (row_w + row_sb);
        }
        case SparkStrataQuantCodec::JANGH2: {
            const uint32_t row_w = be_strata_align_up_u32(((K * 2u + 31u) / 32u) * 4u, 16u);
            const uint32_t sc    = be_strata_align_up_u32(N * 2u, 16u);
            return N * row_w + sc;
        }
        case SparkStrataQuantCodec::JANGT: {
            const uint32_t row_w = be_strata_align_up_u32(((K * 3u + 31u) / 32u) * 4u, 16u);
            const uint32_t aux   = be_strata_align_up_u32((N + K) * 4u, 16u);
            return N * row_w + aux;
        }
        case SparkStrataQuantCodec::EXL3: {
            const uint32_t row_w = be_strata_align_up_u32(((K * 4u + 31u) / 32u) * 4u, 16u);
            const uint32_t aux   = be_strata_align_up_u32((N + K) * 4u, 16u);
            return N * row_w + aux;
        }
        case SparkStrataQuantCodec::GGUF_Q4_K: {
            const uint32_t nb = (K + 255u) / 256u;
            return N * be_strata_align_up_u32(nb * 144u, 16u);
        }
        case SparkStrataQuantCodec::GGUF_Q6_K: {
            const uint32_t nb = (K + 255u) / 256u;
            return N * be_strata_align_up_u32(nb * 210u, 16u);
        }
        case SparkStrataQuantCodec::BF16:
        default: {
            const uint32_t row_w = be_strata_align_up_u32(K * 2u, 16u);
            return N * row_w;
        }
    }
}

enum class SparkStrataVerifyMode : uint32_t {
    FP8_E4M3 = 0u, /* [N, align16(K)] FP8 E4M3 weights + [N] FP32 row scales */
    BF16     = 1u, /* [N, align16(2*K)] BF16 weights + optional [N] FP32 row scales */
    INT4     = 2u  /* [N, align16((K+1)/2)] packed signed INT4 (q-8) + [N, (K+31)/32] FP32 scales */
};

struct SparkStrataExpertLayout {
    SparkStrataQuantCodec quant_codec        = SparkStrataQuantCodec::BF16;
    SparkStrataVerifyMode verify_mode        = SparkStrataVerifyMode::BF16;
    uint32_t              N                  = 0u;
    uint32_t              K                  = 0u;
    uint32_t              group_size         = 32u;
    uint32_t              weight_offset      = 0u;
    uint32_t              weight_row_bytes   = 0u;
    uint32_t              scale_offset       = UINT32_MAX;
    uint32_t              scale_stride_elems = 0u;
    uint32_t              bias_offset        = UINT32_MAX;
    uint32_t              aux_offset         = UINT32_MAX;
    uint32_t              payload_bytes      = 0u;
    uint32_t              slab_bytes         = 0u;

    static SparkStrataExpertLayout make_verify_layout(
        SparkStrataQuantCodec codec,
        SparkStrataVerifyMode mode,
        uint32_t rows_N,
        uint32_t cols_K
    ) noexcept {
        SparkStrataExpertLayout lay{};
        const SparkStrataCodecInfo ci = spark_codec_info(codec);
        lay.quant_codec   = codec;
        lay.verify_mode   = mode;
        lay.N             = rows_N;
        lay.K             = cols_K;
        lay.group_size    = ci.group_size;
        lay.weight_offset = 0u;

        if (mode == SparkStrataVerifyMode::FP8_E4M3) {
            lay.weight_row_bytes   = be_strata_align_up_u32(cols_K, 16u);
            const uint32_t w_bytes = rows_N * lay.weight_row_bytes;
            lay.scale_offset       = be_strata_align_up_u32(w_bytes, 16u);
            lay.scale_stride_elems = 1u;
            lay.payload_bytes      = lay.scale_offset + rows_N * static_cast<uint32_t>(sizeof(float));
        } else if (mode == SparkStrataVerifyMode::BF16) {
            lay.weight_row_bytes   = be_strata_align_up_u32(cols_K * 2u, 16u);
            const uint32_t w_bytes = rows_N * lay.weight_row_bytes;
            lay.scale_offset       = be_strata_align_up_u32(w_bytes, 16u);
            lay.scale_stride_elems = 1u;
            lay.payload_bytes      = lay.scale_offset + rows_N * static_cast<uint32_t>(sizeof(float));
        } else {
            /* INT4: 2 nibbles/byte, 16B-aligned rows so each uint4 = 32 nibbles = 1 group! */
            lay.weight_row_bytes   = be_strata_align_up_u32((cols_K + 1u) / 2u, 16u);
            const uint32_t w_bytes = rows_N * lay.weight_row_bytes;
            lay.scale_offset       = be_strata_align_up_u32(w_bytes, 16u);
            lay.scale_stride_elems = (cols_K + 31u) / 32u;
            lay.payload_bytes      = lay.scale_offset +
                                     rows_N * lay.scale_stride_elems * static_cast<uint32_t>(sizeof(float));
        }
        lay.slab_bytes = be_strata_align_up_u32(lay.payload_bytes, BE_STRATA_PAGE_ALIGN);
        return lay;
    }
};

/* ============================================================================
 * 2. Pure-Bitwise IEEE-754 Primitives (ZERO __half / __half2, ZERO LUT/Spills)
 * ============================================================================ */

BE_STRATA_GPU_HD float strata_u32_to_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

BE_STRATA_GPU_HD uint32_t strata_f32_to_u32(float f) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
#endif
}

BE_STRATA_GPU_HD float strata_fmaf_exact(float a, float b, float c) noexcept {
#if defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

BE_STRATA_GPU_HD float strata_bf16_bits_to_f32(uint16_t bits) noexcept {
    return strata_u32_to_f32(static_cast<uint32_t>(bits) << 16u);
}

BE_STRATA_GPU_HD uint16_t strata_f32_to_bf16_bits_rn(float v) noexcept {
    const uint32_t x = strata_f32_to_u32(v);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16u) | 0x0040u);
    }
    const uint32_t hi       = x >> 16u;
    const uint32_t lo       = x & 0xFFFFu;
    const uint32_t round_up = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(hi + round_up);
}

/* Exact pure-bitwise OCP FP8 E4M3FN -> IEEE FP32 (0 __half2, 0 LUT, 0-ULP host == sm_121a). */
BE_STRATA_GPU_HD float strata_fp8_e4m3_to_f32(uint8_t raw) noexcept {
    const uint32_t s = (static_cast<uint32_t>(raw) & 0x80u) << 24u;
    const uint32_t a = static_cast<uint32_t>(raw) & 0x7Fu;
    uint32_t bits = 0u;
    if (a == 0x7Fu) {
        bits = s | 0x7FC00000u; /* canonical qNaN */
    } else if (a == 0u) {
        bits = s; /* exact +/-0.0f */
    } else if (a < 8u) {
        const uint32_t lz  = (a >= 4u) ? 0u : ((a >= 2u) ? 1u : 2u);
        const uint32_t exp = 120u - lz;
        const uint32_t man = ((a << (lz + 1u)) & 7u) << 20u;
        bits = s | (exp << 23u) | man;
    } else {
        const uint32_t exp = (a >> 3u) + 120u;
        const uint32_t man = (a & 7u) << 20u;
        bits = s | (exp << 23u) | man;
    }
    return strata_u32_to_f32(bits);
}

BE_STRATA_GPU_HD float strata_int4_nibble_to_f32(uint32_t nib) noexcept {
    return static_cast<float>(static_cast<int32_t>(nib & 0x0Fu) - 8);
}

BE_STRATA_GPU_HD float strata_dot_fp8_u32(
    uint32_t w_u32, float x0, float x1, float x2, float x3, float acc
) noexcept {
    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(static_cast<uint8_t>( w_u32         & 0xFFu)), x0, acc);
    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(static_cast<uint8_t>((w_u32 >>  8u) & 0xFFu)), x1, acc);
    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(static_cast<uint8_t>((w_u32 >> 16u) & 0xFFu)), x2, acc);
    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(static_cast<uint8_t>((w_u32 >> 24u) & 0xFFu)), x3, acc);
    return acc;
}

BE_STRATA_GPU_HD float strata_dot_bf16_u32(
    uint32_t w_u32, float x0, float x1, float acc
) noexcept {
    acc = strata_fmaf_exact(strata_u32_to_f32(w_u32 << 16u),        x0, acc);
    acc = strata_fmaf_exact(strata_u32_to_f32(w_u32 & 0xFFFF0000u), x1, acc);
    return acc;
}

BE_STRATA_GPU_HD float strata_dot_int4_u32(
    uint32_t w_u32, const float* x_ptr, float acc
) noexcept {
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32( w_u32         & 0x0Fu), x_ptr[0], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >>  4u) & 0x0Fu), x_ptr[1], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >>  8u) & 0x0Fu), x_ptr[2], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 12u) & 0x0Fu), x_ptr[3], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 16u) & 0x0Fu), x_ptr[4], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 20u) & 0x0Fu), x_ptr[5], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 24u) & 0x0Fu), x_ptr[6], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 28u) & 0x0Fu), x_ptr[7], acc);
    return acc;
}

/* ============================================================================
 * 3. Blackwell PDL GPU Slot-Indirection MoE Verify Kernel
 *    - Strict single-exit `BE_PDL_ENTRY()` / `BE_PDL_TAIL()`
 *    - Non-volatile `ld.global.nc.L1::no_allocate.v4.u32` streaming loads
 *    - 0 register spills, 0 bytes stack frame, 0 `__half` / `__half2`
 * ============================================================================ */

#if BE_STRATA_GPU_HAS_CUDA

/* Non-volatile 128-bit streaming global load (enables ptxas multi-load hoisting on sm_100+/sm_121a). */
BE_STRATA_GPU_D uint4 strata_load_u4_l1_noalloc(const uint4* base, size_t idx) noexcept {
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

BE_STRATA_GPU_D float strata_warp_reduce_sum(float v) noexcept {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

/*
 * k_strata_gpu_slot_gemv_verify:
 *   Slot-indirect MoE projection executing directly through `d_active_ptrs[m * top_k + k_slot]`
 *   with ZERO extra weight copies. Supports FP8_E4M3 (mode=0), BF16 (mode=1), and INT4 (mode=2),
 *   including odd unaligned N (e.g. 317) and arbitrary K (aligned 256 or odd 137).
 *
 * Grid:  dim3((N + 7u) / 8u, M, top_k)   (8 warps per CTA, 1 warp per output row)
 * Block: dim3(256, 1, 1)
 */
__global__ __launch_bounds__(256, 2) void k_strata_gpu_slot_gemv_verify(
    const uint8_t* const* __restrict__ d_active_ptrs,   /* [M * top_k] live VRAM slot pointers */
    const float*          __restrict__ d_x,             /* [M, K] input activations */
    const float*          __restrict__ d_topk_weights,  /* optional [M * top_k] router weights */
    float*                __restrict__ d_out,           /* [M * top_k, N] output projections */
    uint32_t M,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t mode,
    uint32_t weight_offset,
    uint32_t weight_row_bytes,
    uint32_t scale_offset,
    uint32_t scale_stride_elems)
{
    BE_PDL_ENTRY();

    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t n      = blockIdx.x * 8u + warp;
    const uint32_t m      = blockIdx.y;
    const uint32_t k_slot = blockIdx.z;

    if (m < M && k_slot < top_k && n < N) {
        const uint32_t mk       = m * top_k + k_slot;
        const uint8_t* exp_base = d_active_ptrs[mk];
        float result            = 0.0f;

        if (exp_base != nullptr && K > 0u) {
            const uint8_t* w_row = exp_base + static_cast<size_t>(weight_offset) +
                                   static_cast<size_t>(n) * weight_row_bytes;
            const float*   x_row = d_x + static_cast<size_t>(m) * K;
            const float*   s_ptr = (scale_offset != UINT32_MAX)
                ? reinterpret_cast<const float*>(exp_base + static_cast<size_t>(scale_offset))
                : nullptr;
            const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w_row) & 15ULL) == 0ULL);
            const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x_row) & 15ULL) == 0ULL);

            float acc = 0.0f;

            if (mode == static_cast<uint32_t>(SparkStrataVerifyMode::FP8_E4M3)) {
                const uint32_t n_vec16 = w_aligned16 ? (K >> 4u) : 0u;
                const uint4*   w4p     = reinterpret_cast<const uint4*>(w_row);
                for (uint32_t v = lane; v < n_vec16; v += 32u) {
                    const uint4    w4 = strata_load_u4_l1_noalloc(w4p, v);
                    const uint32_t kb = v << 4u;
                    if (x_aligned16) {
                        const float4* x4p = reinterpret_cast<const float4*>(x_row + kb);
                        const float4  x0  = __ldg(x4p + 0u);
                        const float4  x1  = __ldg(x4p + 1u);
                        const float4  x2  = __ldg(x4p + 2u);
                        const float4  x3  = __ldg(x4p + 3u);
                        acc = strata_dot_fp8_u32(w4.x, x0.x, x0.y, x0.z, x0.w, acc);
                        acc = strata_dot_fp8_u32(w4.y, x1.x, x1.y, x1.z, x1.w, acc);
                        acc = strata_dot_fp8_u32(w4.z, x2.x, x2.y, x2.z, x2.w, acc);
                        acc = strata_dot_fp8_u32(w4.w, x3.x, x3.y, x3.z, x3.w, acc);
                    } else {
                        acc = strata_dot_fp8_u32(w4.x, x_row[kb + 0u],  x_row[kb + 1u],  x_row[kb + 2u],  x_row[kb + 3u],  acc);
                        acc = strata_dot_fp8_u32(w4.y, x_row[kb + 4u],  x_row[kb + 5u],  x_row[kb + 6u],  x_row[kb + 7u],  acc);
                        acc = strata_dot_fp8_u32(w4.z, x_row[kb + 8u],  x_row[kb + 9u],  x_row[kb + 10u], x_row[kb + 11u], acc);
                        acc = strata_dot_fp8_u32(w4.w, x_row[kb + 12u], x_row[kb + 13u], x_row[kb + 14u], x_row[kb + 15u], acc);
                    }
                }
                const uint32_t tail_k = n_vec16 << 4u;
                for (uint32_t k = tail_k + lane; k < K; k += 32u) {
                    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(w_row[k]), x_row[k], acc);
                }
                acc = strata_warp_reduce_sum(acc);
                const float sc = (s_ptr != nullptr && scale_stride_elems > 0u) ? s_ptr[n] : 1.0f;
                result = acc * sc;
            } else if (mode == static_cast<uint32_t>(SparkStrataVerifyMode::BF16)) {
                const uint32_t n_vec8 = w_aligned16 ? (K >> 3u) : 0u;
                const uint4*   w4p    = reinterpret_cast<const uint4*>(w_row);
                for (uint32_t v = lane; v < n_vec8; v += 32u) {
                    const uint4    w4 = strata_load_u4_l1_noalloc(w4p, v);
                    const uint32_t kb = v << 3u;
                    if (x_aligned16) {
                        const float4* x4p = reinterpret_cast<const float4*>(x_row + kb);
                        const float4  x0  = __ldg(x4p + 0u);
                        const float4  x1  = __ldg(x4p + 1u);
                        acc = strata_dot_bf16_u32(w4.x, x0.x, x0.y, acc);
                        acc = strata_dot_bf16_u32(w4.y, x0.z, x0.w, acc);
                        acc = strata_dot_bf16_u32(w4.z, x1.x, x1.y, acc);
                        acc = strata_dot_bf16_u32(w4.w, x1.z, x1.w, acc);
                    } else {
                        acc = strata_dot_bf16_u32(w4.x, x_row[kb + 0u], x_row[kb + 1u], acc);
                        acc = strata_dot_bf16_u32(w4.y, x_row[kb + 2u], x_row[kb + 3u], acc);
                        acc = strata_dot_bf16_u32(w4.z, x_row[kb + 4u], x_row[kb + 5u], acc);
                        acc = strata_dot_bf16_u32(w4.w, x_row[kb + 6u], x_row[kb + 7u], acc);
                    }
                }
                const uint32_t tail_k = n_vec8 << 3u;
                const uint16_t* w16p  = reinterpret_cast<const uint16_t*>(w_row);
                for (uint32_t k = tail_k + lane; k < K; k += 32u) {
                    acc = strata_fmaf_exact(strata_bf16_bits_to_f32(w16p[k]), x_row[k], acc);
                }
                acc = strata_warp_reduce_sum(acc);
                const float sc = (s_ptr != nullptr && scale_stride_elems > 0u) ? s_ptr[n] : 1.0f;
                result = acc * sc;
            } else {
                /* INT4: 1 uint4 == 32 nibbles == 1 scale group (32 weights). */
                const uint32_t n_vec32 = w_aligned16 ? (K >> 5u) : 0u;
                const uint4*   w4p     = reinterpret_cast<const uint4*>(w_row);
                const float*   s_row   = (s_ptr != nullptr && scale_stride_elems > 0u)
                    ? (s_ptr + static_cast<size_t>(n) * scale_stride_elems)
                    : nullptr;
                for (uint32_t v = lane; v < n_vec32; v += 32u) {
                    const uint4    w4 = strata_load_u4_l1_noalloc(w4p, v);
                    const uint32_t kb = v << 5u;
                    float g_acc = 0.0f;
                    g_acc = strata_dot_int4_u32(w4.x, x_row + kb + 0u,  g_acc);
                    g_acc = strata_dot_int4_u32(w4.y, x_row + kb + 8u,  g_acc);
                    g_acc = strata_dot_int4_u32(w4.z, x_row + kb + 16u, g_acc);
                    g_acc = strata_dot_int4_u32(w4.w, x_row + kb + 24u, g_acc);
                    const float gsc = (s_row != nullptr) ? s_row[v] : 1.0f;
                    acc = strata_fmaf_exact(g_acc, gsc, acc);
                }
                const uint32_t tail_k = n_vec32 << 5u;
                for (uint32_t k = tail_k + lane; k < K; k += 32u) {
                    const uint8_t  b   = w_row[k >> 1u];
                    const uint32_t nib = ((k & 1u) == 0u) ? (b & 0x0Fu) : ((b >> 4u) & 0x0Fu);
                    const float    gsc = (s_row != nullptr) ? s_row[k >> 5u] : 1.0f;
                    acc = strata_fmaf_exact(strata_int4_nibble_to_f32(nib) * gsc, x_row[k], acc);
                }
                result = strata_warp_reduce_sum(acc);
            }

            if (d_topk_weights != nullptr) {
                result *= d_topk_weights[mk];
            }
        }

        if (lane == 0u) {
            d_out[static_cast<size_t>(mk) * N + n] = result;
        }
    }

    BE_PDL_TAIL();
}

inline cudaError_t launch_strata_slot_gemv_verify(
    const uint8_t* const* d_active_ptrs,
    const float*          d_x,
    const float*          d_topk_weights,
    float*                d_out,
    uint32_t              M,
    uint32_t              top_k,
    uint32_t              N,
    uint32_t              K,
    SparkStrataVerifyMode mode,
    uint32_t              weight_offset,
    uint32_t              weight_row_bytes,
    uint32_t              scale_offset,
    uint32_t              scale_stride_elems,
    cudaStream_t          stream     = nullptr,
    bool                  enable_pdl = true
) noexcept {
    if (M == 0u || top_k == 0u || N == 0u) return cudaSuccess;
    const dim3 grid((N + 7u) / 8u, M, top_k);
    const dim3 block(256u, 1u, 1u);
    const uint32_t mode_u32 = static_cast<uint32_t>(mode);

    if (!enable_pdl) {
        k_strata_gpu_slot_gemv_verify<<<grid, block, 0, stream>>>(
            d_active_ptrs, d_x, d_topk_weights, d_out,
            M, top_k, N, K, mode_u32,
            weight_offset, weight_row_bytes, scale_offset, scale_stride_elems
        );
        return cudaGetLastError();
    }

    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = 0u;
    cfg.stream           = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs    = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(
        &cfg, k_strata_gpu_slot_gemv_verify,
        d_active_ptrs, d_x, d_topk_weights, d_out,
        M, top_k, N, K, mode_u32,
        weight_offset, weight_row_bytes, scale_offset, scale_stride_elems
    );
}

#endif /* BE_STRATA_GPU_HAS_CUDA */

/* Exact 32-lane warp-butterfly host mirror of `k_strata_gpu_slot_gemv_verify`
 * (bit-identical FMA & reduction order across macOS/Linux host C++17 and Blackwell sm_121a). */
inline void strata_slot_gemv_verify_host(
    const uint8_t* const* active_ptrs,
    const float*          x,
    const float*          topk_weights,
    float*                out,
    uint32_t              M,
    uint32_t              top_k,
    uint32_t              N,
    uint32_t              K,
    SparkStrataVerifyMode mode,
    uint32_t              weight_offset,
    uint32_t              weight_row_bytes,
    uint32_t              scale_offset,
    uint32_t              scale_stride_elems
) noexcept {
    if (!active_ptrs || !x || !out || M == 0u || top_k == 0u || N == 0u) return;

    auto warp_reduce_butterfly = [](float lane_vals[32]) -> float {
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float next[32];
            for (uint32_t l = 0u; l < 32u; ++l) {
                next[l] = lane_vals[l] + lane_vals[l ^ off];
            }
            for (uint32_t l = 0u; l < 32u; ++l) {
                lane_vals[l] = next[l];
            }
        }
        return lane_vals[0];
    };

    for (uint32_t m = 0u; m < M; ++m) {
        const float* x_row = x + static_cast<size_t>(m) * K;
        for (uint32_t k_slot = 0u; k_slot < top_k; ++k_slot) {
            const uint32_t mk       = m * top_k + k_slot;
            const uint8_t* exp_base = active_ptrs[mk];
            float*         out_row  = out + static_cast<size_t>(mk) * N;

            if (!exp_base || K == 0u) {
                std::memset(out_row, 0, static_cast<size_t>(N) * sizeof(float));
                continue;
            }

            const float* s_ptr = (scale_offset != UINT32_MAX)
                ? reinterpret_cast<const float*>(exp_base + static_cast<size_t>(scale_offset))
                : nullptr;
            const float r_wt = topk_weights ? topk_weights[mk] : 1.0f;

            for (uint32_t n = 0u; n < N; ++n) {
                const uint8_t* w_row = exp_base + static_cast<size_t>(weight_offset) +
                                       static_cast<size_t>(n) * weight_row_bytes;
                const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w_row) & 15ULL) == 0ULL);
                float lane_acc[32];
                for (uint32_t l = 0u; l < 32u; ++l) lane_acc[l] = 0.0f;

                float result = 0.0f;
                if (mode == SparkStrataVerifyMode::FP8_E4M3) {
                    const uint32_t n_vec16 = w_aligned16 ? (K >> 4u) : 0u;
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        float acc = 0.0f;
                        for (uint32_t v = l; v < n_vec16; v += 32u) {
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                            const uint8_t* p = w_row + static_cast<size_t>(v) * 16u;
                            std::memcpy(&w0, p + 0u,  4u);
                            std::memcpy(&w1, p + 4u,  4u);
                            std::memcpy(&w2, p + 8u,  4u);
                            std::memcpy(&w3, p + 12u, 4u);
                            const uint32_t kb = v << 4u;
                            acc = strata_dot_fp8_u32(w0, x_row[kb + 0u],  x_row[kb + 1u],  x_row[kb + 2u],  x_row[kb + 3u],  acc);
                            acc = strata_dot_fp8_u32(w1, x_row[kb + 4u],  x_row[kb + 5u],  x_row[kb + 6u],  x_row[kb + 7u],  acc);
                            acc = strata_dot_fp8_u32(w2, x_row[kb + 8u],  x_row[kb + 9u],  x_row[kb + 10u], x_row[kb + 11u], acc);
                            acc = strata_dot_fp8_u32(w3, x_row[kb + 12u], x_row[kb + 13u], x_row[kb + 14u], x_row[kb + 15u], acc);
                        }
                        const uint32_t tail_k = n_vec16 << 4u;
                        for (uint32_t k = tail_k + l; k < K; k += 32u) {
                            acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(w_row[k]), x_row[k], acc);
                        }
                        lane_acc[l] = acc;
                    }
                    const float sum = warp_reduce_butterfly(lane_acc);
                    const float sc  = (s_ptr != nullptr && scale_stride_elems > 0u) ? s_ptr[n] : 1.0f;
                    result = sum * sc;
                } else if (mode == SparkStrataVerifyMode::BF16) {
                    const uint32_t n_vec8 = w_aligned16 ? (K >> 3u) : 0u;
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        float acc = 0.0f;
                        for (uint32_t v = l; v < n_vec8; v += 32u) {
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                            const uint8_t* p = w_row + static_cast<size_t>(v) * 16u;
                            std::memcpy(&w0, p + 0u,  4u);
                            std::memcpy(&w1, p + 4u,  4u);
                            std::memcpy(&w2, p + 8u,  4u);
                            std::memcpy(&w3, p + 12u, 4u);
                            const uint32_t kb = v << 3u;
                            acc = strata_dot_bf16_u32(w0, x_row[kb + 0u], x_row[kb + 1u], acc);
                            acc = strata_dot_bf16_u32(w1, x_row[kb + 2u], x_row[kb + 3u], acc);
                            acc = strata_dot_bf16_u32(w2, x_row[kb + 4u], x_row[kb + 5u], acc);
                            acc = strata_dot_bf16_u32(w3, x_row[kb + 6u], x_row[kb + 7u], acc);
                        }
                        const uint32_t tail_k = n_vec8 << 3u;
                        for (uint32_t k = tail_k + l; k < K; k += 32u) {
                            uint16_t b16 = 0u;
                            std::memcpy(&b16, w_row + static_cast<size_t>(k) * 2u, 2u);
                            acc = strata_fmaf_exact(strata_bf16_bits_to_f32(b16), x_row[k], acc);
                        }
                        lane_acc[l] = acc;
                    }
                    const float sum = warp_reduce_butterfly(lane_acc);
                    const float sc  = (s_ptr != nullptr && scale_stride_elems > 0u) ? s_ptr[n] : 1.0f;
                    result = sum * sc;
                } else {
                    const uint32_t n_vec32 = w_aligned16 ? (K >> 5u) : 0u;
                    const float*   s_row   = (s_ptr != nullptr && scale_stride_elems > 0u)
                        ? (s_ptr + static_cast<size_t>(n) * scale_stride_elems)
                        : nullptr;
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        float acc = 0.0f;
                        for (uint32_t v = l; v < n_vec32; v += 32u) {
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                            const uint8_t* p = w_row + static_cast<size_t>(v) * 16u;
                            std::memcpy(&w0, p + 0u,  4u);
                            std::memcpy(&w1, p + 4u,  4u);
                            std::memcpy(&w2, p + 8u,  4u);
                            std::memcpy(&w3, p + 12u, 4u);
                            const uint32_t kb = v << 5u;
                            float g_acc = 0.0f;
                            g_acc = strata_dot_int4_u32(w0, x_row + kb + 0u,  g_acc);
                            g_acc = strata_dot_int4_u32(w1, x_row + kb + 8u,  g_acc);
                            g_acc = strata_dot_int4_u32(w2, x_row + kb + 16u, g_acc);
                            g_acc = strata_dot_int4_u32(w3, x_row + kb + 24u, g_acc);
                            const float gsc = (s_row != nullptr) ? s_row[v] : 1.0f;
                            acc = strata_fmaf_exact(g_acc, gsc, acc);
                        }
                        const uint32_t tail_k = n_vec32 << 5u;
                        for (uint32_t k = tail_k + l; k < K; k += 32u) {
                            const uint8_t  b   = w_row[k >> 1u];
                            const uint32_t nib = ((k & 1u) == 0u) ? (b & 0x0Fu) : ((b >> 4u) & 0x0Fu);
                            const float    gsc = (s_row != nullptr) ? s_row[k >> 5u] : 1.0f;
                            acc = strata_fmaf_exact(strata_int4_nibble_to_f32(nib) * gsc, x_row[k], acc);
                        }
                        lane_acc[l] = acc;
                    }
                    result = warp_reduce_butterfly(lane_acc);
                }

                if (topk_weights) result *= r_wt;
                out_row[n] = result;
            }
        }
    }
}

/* ============================================================================
 * 4. Configuration, Telemetry & Resolution Results
 * ============================================================================ */

struct SparkStrataGpuConfig {
    uint32_t num_layers            = 0u;
    uint32_t experts_per_layer     = 0u;
    uint32_t top_k                 = 1u;
    uint32_t max_batch_tokens      = 16u;
    uint32_t max_expert_bytes      = BE_STRATA_PAGE_ALIGN;
    uint64_t total_expert_bytes    = 0u;
    uint64_t vram_budget_bytes     = 0u;   /* Advisory VRAM budget (--expert-vram-mb); never refuses load */
    uint64_t opt_in_ram_bytes      = 0u;   /* Ignored on GB10 UMA unless allow_ram_on_uma is explicitly set */
    bool     is_uma                = true; /* Strict GB10 UMA default: ram_tier_bytes == 0! */
    bool     allow_ram_on_uma      = false;
    bool     global_shared_pool    = true; /* Cross-layer/cross-request W-TinyLFU + GDSF hot pool */
    bool     enable_async_prefetch = true; /* Async L+1 & L+2 prefetch via io_uring / pread worker */
    bool     enable_pdl            = true; /* Blackwell PDL launch serialization */
};

struct SparkStrataGpuTelemetry {
    uint64_t vram_pool_bytes      = 0u;
    uint64_t staging_ring_bytes   = 0u;
    uint64_t ram_tier_bytes       = 0u;  /* STRICTLY 0 on GB10 UMA! */
    uint64_t lookups              = 0u;
    uint64_t vram_hits            = 0u;
    uint64_t prefetch_hits        = 0u;
    uint64_t nvme_misses          = 0u;
    uint64_t nvme_read_bytes      = 0u;
    uint64_t nvme_logical_bytes   = 0u;
    double   read_amp             = 1.0; /* nvme_read_bytes / nvme_logical_bytes (1.0000 target!) */
    double   page_cache_delta_mb  = 0.0; /* Linux /proc/meminfo Cached delta (0.0 MB target!) */
    uint32_t l2_overlap_layers    = 2u;
    uint64_t l1_prefetches_enq    = 0u;
    uint64_t l2_prefetches_enq    = 0u;
    uint64_t l2_overlap_steps     = 0u;
    uint64_t prefill_warmed_slots = 0u;
    uint64_t h2d_transfers        = 0u;
    uint64_t h2d_bytes            = 0u;
    uint64_t evictions            = 0u;
    uint64_t rejections           = 0u;
    uint64_t uring_batches        = 0u;
    uint32_t num_vram_slots       = 0u;
    uint32_t num_staging_slots    = 0u;
    uint32_t slot_stride_bytes    = BE_STRATA_PAGE_ALIGN;
    uint32_t dio_align            = BE_STRATA_DEFAULT_DIO_ALIGN;
    bool     is_uma               = true;
    bool     uring_enabled        = false;
    bool     direct_io_enabled    = false;
    bool     advisory_clamped     = false;
    bool     all_resident_vram    = false;
    bool     using_cuda_device    = false;

    double hit_rate() const noexcept {
        return lookups ? (static_cast<double>(vram_hits) / static_cast<double>(lookups)) : 0.0;
    }
};

struct SparkStrataWarmupResult {
    uint32_t candidates_considered = 0u;
    uint32_t warmed_slots          = 0u;
    uint32_t already_resident      = 0u;
    uint32_t uring_batched_reads   = 0u;
    uint64_t bytes_loaded          = 0u;
};

struct SparkStrataResolveResult {
    int                   status                   = 0;
    uint32_t              layer_idx                = 0u;
    uint32_t              batch_M                  = 0u;
    uint32_t              top_k                    = 0u;
    uint32_t              unique_experts           = 0u;
    uint32_t              vram_hits                = 0u;
    uint32_t              prefetch_hits            = 0u;
    uint32_t              nvme_misses              = 0u;
    uint32_t              h2d_transfers            = 0u;
    uint32_t              l1_prefetches_enq        = 0u;
    uint32_t              l2_prefetches_enq        = 0u;
    bool                  all_resident_single_wave = true;
    const uint8_t* const* d_active_ptrs            = nullptr;
    const int32_t*        d_active_slots           = nullptr;
};

/* ============================================================================
 * 5. Direct-I/O Aligned Fast-Path Helper (Zero Bounce Copy on 4K-Aligned Slabs)
 * ============================================================================ */

inline bool strata_gpu_read_expert_direct(
    const std::vector<BeStrataShardFile>& shards,
    const BeStrataExpertDesc&             desc,
    uint8_t*                              dst,
    size_t                                dst_cap,
    uint8_t*                              unaligned_bounce,
    size_t                                bounce_cap,
    uint64_t*                             out_reads_issued = nullptr,
    uint64_t*                             out_bytes_read   = nullptr
) noexcept {
    if (!dst || desc.extent_count == 0u || desc.total_bytes > dst_cap) return false;
    uint32_t prev_end = 0u;
    for (uint16_t k = 0u; k < desc.extent_count; ++k) {
        const BeStrataDiskExtent& ext = desc.extents[k];
        if (ext.file_idx >= shards.size()) return false;
        if (ext.slot_offset > prev_end) {
            std::memset(dst + prev_end, 0, ext.slot_offset - prev_end);
        }

        const BeStrataShardFile& sh = shards[ext.file_idx];
        if (sh.fd < 0 || ext.file_offset > sh.file_bytes || ext.byte_length > sh.file_bytes - ext.file_offset) {
            return false;
        }

        uint8_t* const ext_dst = dst + ext.slot_offset;
        const uint64_t align   = (sh.dio_align >= 512u) ? static_cast<uint64_t>(sh.dio_align) : 512ULL;
        const uint64_t mask    = align - 1ULL;
        const bool direct_fast =
            ((ext.file_offset & mask) == 0ULL) &&
            ((ext.byte_length & mask) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(ext_dst) & mask) == 0ULL);

        if (direct_fast) {
            /* Zero-bounce single-shot Direct-I/O read straight into pinned staging slot -> read_amp == 1.0000! */
            size_t got = 0u;
            while (got < static_cast<size_t>(ext.byte_length)) {
                ssize_t n = 0;
                do {
                    n = ::pread(sh.fd, ext_dst + got,
                                static_cast<size_t>(ext.byte_length) - got,
                                static_cast<off_t>(ext.file_offset + got));
                } while (n < 0 && errno == EINTR);
                if (n <= 0) return false;
                got += static_cast<size_t>(n);
                if (out_reads_issued) ++(*out_reads_issued);
                if (out_bytes_read)   (*out_bytes_read) += static_cast<uint64_t>(n);
            }
#if defined(__linux__)
            if (!sh.direct_io) {
                (void)posix_fadvise(sh.fd, static_cast<off_t>(ext.file_offset),
                                    static_cast<off_t>(ext.byte_length), POSIX_FADV_DONTNEED);
            }
#endif
        } else {
            if (!be_strata_pread_exact(
                    sh, ext.file_offset, ext.byte_length,
                    ext_dst, unaligned_bounce, bounce_cap,
                    out_reads_issued, out_bytes_read)) {
                return false;
            }
        }
        prev_end = ext.slot_offset + static_cast<uint32_t>(ext.byte_length);
    }
    return true;
}

/* ============================================================================
 * 6. Fixed-Ceiling Zero-Explosion GPU Expert Slot Pool (`SparkStrataGpuPool`)
 * ============================================================================ */

class SparkStrataGpuPool {
public:
    enum class StagingState : uint8_t {
        FREE             = 0u,
        IN_FLIGHT_WORKER = 1u,
        IN_FLIGHT_URING  = 2u,
        READY_PREFETCH   = 3u,
        DMA_IN_FLIGHT    = 4u,
        RESERVED_DEMAND  = 5u
    };

    struct StagingSlot {
        StagingState       state        = StagingState::FREE;
        uint32_t           layer_idx    = 0u;
        uint32_t           expert_idx   = 0u;
        BeStrataExpertDesc desc{};
        uint64_t           head_pad     = 0u;
        uint64_t           expected_len = 0u;
        uint64_t           reads_issued = 0u;
        uint64_t           bytes_read   = 0u;
        bool               io_ok        = false;
#if BE_STRATA_GPU_HAS_CUDA
        cudaEvent_t        dma_event    = nullptr;
#endif
    };

    /* RAII lock guard preventing intra-batch self-eviction across active GPU slots. */
    struct BatchLockGuard {
        BeStrataPolicy*        policy = nullptr;
        std::vector<uint32_t>* locked = nullptr;

        BatchLockGuard(BeStrataPolicy* pol, std::vector<uint32_t>* scratch) noexcept
            : policy(pol), locked(scratch) {
            if (locked) locked->clear();
        }

        void lock(int32_t slot_idx) noexcept {
            if (!policy || !locked || slot_idx < 0) return;
            const uint32_t u = static_cast<uint32_t>(slot_idx);
            if (u < policy->slots.size() && !policy->slots[u].batch_locked) {
                policy->slots[u].batch_locked = true;
                if (locked->size() < locked->capacity()) {
                    locked->push_back(u);
                }
            }
        }

        ~BatchLockGuard() noexcept {
            if (policy && locked) {
                for (uint32_t u : *locked) {
                    if (u < policy->slots.size()) {
                        policy->slots[u].batch_locked = false;
                    }
                }
                locked->clear();
            }
        }
    };

    SparkStrataGpuPool() = default;
    SparkStrataGpuPool(const SparkStrataGpuPool&) = delete;
    SparkStrataGpuPool& operator=(const SparkStrataGpuPool&) = delete;
    ~SparkStrataGpuPool() { close(); }

    /* Advisory init: NEVER refuses load. Clamps tiny/zero VRAM budgets cleanly to minimal
     * streaming (`>= top_k` slots), and strictly enforces `ram_tier_bytes == 0` on GB10 UMA! */
    int init(const SparkStrataGpuConfig& cfg) {
        close();
        if (cfg.num_layers == 0u || cfg.experts_per_layer == 0u) return -1;

        cfg_                  = cfg;
        num_layers_           = cfg.num_layers;
        experts_per_layer_    = cfg.experts_per_layer;
        eff_top_k_            = (cfg.top_k > 0u) ? cfg.top_k : 1u;
        async_worker_enabled_ = cfg.enable_async_prefetch;
        telemetry_            = SparkStrataGpuTelemetry{};
        init_cached_mb_       = be_strata_linux_cached_mb();

        const uint64_t total_exp_u64 =
            static_cast<uint64_t>(num_layers_) * static_cast<uint64_t>(experts_per_layer_);
        if (total_exp_u64 == 0u || total_exp_u64 > static_cast<uint64_t>(UINT32_MAX)) return -1;
        const uint32_t total_experts = static_cast<uint32_t>(total_exp_u64);

        /* Run `be_expert_strata.h` advisory 3-tier memory planner. */
        BeStrataBudgetRequest breq{};
        breq.host_arch          = cfg.is_uma ? BeStrataHostArch::GB10_UMA : BeStrataHostArch::DISCRETE_GPU;
        breq.num_layers         = num_layers_;
        breq.experts_per_layer  = experts_per_layer_;
        breq.top_k              = eff_top_k_;
        breq.total_expert_bytes = cfg.total_expert_bytes;
        breq.max_expert_bytes   = std::max<uint32_t>(cfg.max_expert_bytes, BE_STRATA_PAGE_ALIGN);
        breq.vram_budget_bytes  = cfg.vram_budget_bytes;
        breq.opt_in_ram_bytes   = (cfg.is_uma && !cfg.allow_ram_on_uma) ? 0u : cfg.opt_in_ram_bytes;
        breq.allow_ram_on_uma   = cfg.allow_ram_on_uma;
        breq.prefetch_slots     = 2u * eff_top_k_;
        breq.global_shared_pool = cfg.global_shared_pool;
        budget_plan_            = be_strata_plan_budget(breq);

        slot_stride_bytes_ = budget_plan_.slot_stride_bytes;
        const uint32_t streaming_min = std::min<uint32_t>(total_experts, eff_top_k_);
        const uint64_t raw_budget_slots = cfg.vram_budget_bytes / static_cast<uint64_t>(slot_stride_bytes_);

        if (raw_budget_slots >= static_cast<uint64_t>(total_experts)) {
            num_vram_slots_              = total_experts;
            telemetry_.all_resident_vram = true;
            telemetry_.advisory_clamped  = false;
        } else if (raw_budget_slots < static_cast<uint64_t>(streaming_min)) {
            /* Advisory only: tiny/0 budget clamps cleanly to minimal streaming (`>= top_k`)! */
            num_vram_slots_              = streaming_min;
            telemetry_.all_resident_vram = false;
            telemetry_.advisory_clamped  = true;
        } else {
            num_vram_slots_ = std::max<uint32_t>(streaming_min, static_cast<uint32_t>(raw_budget_slots));
            if (num_vram_slots_ > total_experts) num_vram_slots_ = total_experts;
            telemetry_.all_resident_vram = (num_vram_slots_ == total_experts);
            telemetry_.advisory_clamped  = budget_plan_.strict_minimal_mode;
        }

        /* Double-buffered DMA transfer + L+1/L+2 prefetch staging ring: `2 * top_k * slot_stride`. */
        num_staging_slots_ = std::max<uint32_t>(2u, 2u * eff_top_k_);

        const size_t total_exp_sz   = static_cast<size_t>(total_experts);
        const size_t vram_bytes     = static_cast<size_t>(num_vram_slots_) * slot_stride_bytes_;
        const size_t staging_bytes  = static_cast<size_t>(num_staging_slots_) * slot_stride_bytes_;
        const size_t table_bytes    = total_exp_sz * sizeof(int32_t);
        const uint32_t max_m        = std::max<uint32_t>(cfg.max_batch_tokens, 1u);
        active_ptr_cap_             = static_cast<size_t>(max_m) * eff_top_k_;

        /* Initialize W-TinyLFU + GDSF Global Shared Pool & L+1/L+2 LookaheadRouter from `be_expert_strata.h`. */
        uint32_t prot_slots = 0u;
        if (num_vram_slots_ > 1u) {
            prot_slots = std::max<uint32_t>(1u, (num_vram_slots_ * 80u) / 100u);
            if (prot_slots >= num_vram_slots_) prot_slots = num_vram_slots_ - 1u;
        } else {
            prot_slots = num_vram_slots_;
        }
        evict_policy_.init(num_layers_, experts_per_layer_, num_vram_slots_, prot_slots, cfg.global_shared_pool);
        lookahead_router_.init(nullptr, num_layers_, experts_per_layer_, 2u);

        descriptors_.assign(total_exp_sz, BeStrataExpertDesc{});
        layouts_.assign(total_exp_sz, SparkStrataExpertLayout{});
        has_descriptor_.assign(total_exp_sz, 0u);

        /* Detect active CUDA device if compiled with NVCC. */
        use_cuda_device_ = false;
#if BE_STRATA_GPU_HAS_CUDA
        {
            int dev_cnt = 0;
            if (cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
                use_cuda_device_ = true;
            }
        }
#endif

        /* Allocate ONE contiguous GPU buffer `d_slot_pool`, `d_slot_table[L*E]`, pinned DMA staging
         * ring (`2 * top_k * slot_stride`), and compact `d_active_ptrs[max_M * top_k]`. */
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            if (cudaStreamCreateWithFlags(&dma_stream_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&dma_layer_event_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&compute_done_event_, cudaEventDisableTiming) != cudaSuccess) {
                close();
                return -2;
            }
            if (cudaMalloc(&d_slot_pool_, vram_bytes) != cudaSuccess ||
                cudaMalloc(&d_slot_table_, table_bytes) != cudaSuccess ||
                cudaHostAlloc(&h_slot_table_, table_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&h_dma_staging_, staging_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_active_ptrs_, active_ptr_cap_ * sizeof(const uint8_t*)) != cudaSuccess ||
                cudaHostAlloc(&h_active_ptrs_, active_ptr_cap_ * sizeof(const uint8_t*), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_active_slots_, active_ptr_cap_ * sizeof(int32_t)) != cudaSuccess ||
                cudaHostAlloc(&h_active_slots_, active_ptr_cap_ * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                close();
                return -3;
            }
            h_dma_staging_bytes_ = staging_bytes;
            for (size_t i = 0u; i < total_exp_sz; ++i) h_slot_table_[i] = BE_STRATA_SLOT_MISS;
            if (cudaMemcpyAsync(d_slot_table_, h_slot_table_, table_bytes,
                                cudaMemcpyHostToDevice, dma_stream_) != cudaSuccess) {
                close();
                return -4;
            }
        }
#endif
        if (!use_cuda_device_) {
            d_slot_pool_ = static_cast<uint8_t*>(
                be_strata_alloc_prefaulted(vram_bytes, &d_slot_pool_mapped_));
            h_slot_table_ = static_cast<int32_t*>(
                be_strata_alloc_prefaulted(table_bytes, &h_slot_table_mapped_));
            d_slot_table_ = static_cast<int32_t*>(
                be_strata_alloc_prefaulted(table_bytes, &d_slot_table_mapped_));
            h_dma_staging_ = static_cast<uint8_t*>(
                be_strata_alloc_prefaulted(staging_bytes, &h_dma_staging_mapped_));
            h_active_ptrs_ = static_cast<const uint8_t**>(
                be_strata_alloc_prefaulted(active_ptr_cap_ * sizeof(const uint8_t*), &h_active_ptrs_mapped_));
            d_active_ptrs_ = static_cast<const uint8_t**>(
                be_strata_alloc_prefaulted(active_ptr_cap_ * sizeof(const uint8_t*), &d_active_ptrs_mapped_));
            h_active_slots_ = static_cast<int32_t*>(
                be_strata_alloc_prefaulted(active_ptr_cap_ * sizeof(int32_t), &h_active_slots_mapped_));
            d_active_slots_ = static_cast<int32_t*>(
                be_strata_alloc_prefaulted(active_ptr_cap_ * sizeof(int32_t), &d_active_slots_mapped_));
            h_dma_staging_bytes_ = staging_bytes;

            if (!d_slot_pool_ || !h_slot_table_ || !d_slot_table_ || !h_dma_staging_ ||
                !h_active_ptrs_ || !d_active_ptrs_ || !h_active_slots_ || !d_active_slots_) {
                close();
                return -3;
            }
            for (size_t i = 0u; i < total_exp_sz; ++i) {
                h_slot_table_[i] = BE_STRATA_SLOT_MISS;
                d_slot_table_[i] = BE_STRATA_SLOT_MISS;
            }
        }

        staging_slots_.assign(num_staging_slots_, StagingSlot{});
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (cudaEventCreateWithFlags(&staging_slots_[s].dma_event, cudaEventDisableTiming) != cudaSuccess) {
                    close();
                    return -5;
                }
            }
        }
#endif

        worker_ring_.assign(num_staging_slots_ + 1u, 0u);
        wq_head_ = wq_tail_ = wq_count_ = 0u;

        /* Pre-allocate all hot-path scratch buffers once in `init()` -> ZERO heap allocs during decode! */
        scratch_unique_eids_.clear();      scratch_unique_eids_.reserve(experts_per_layer_);
        scratch_unique_seen_.assign(experts_per_layer_, 0u);
        scratch_promoted_pf_.assign(experts_per_layer_, 0u);
        scratch_ready_stg_.clear();        scratch_ready_stg_.reserve(num_staging_slots_);
        scratch_miss_eids_.clear();        scratch_miss_eids_.reserve(experts_per_layer_);
        scratch_locked_slots_.clear();     scratch_locked_slots_.reserve(num_vram_slots_);
        scratch_temp_prot_locks_.clear();  scratch_temp_prot_locks_.reserve(num_vram_slots_);
        scratch_l1_pred_.clear();          scratch_l1_pred_.reserve(experts_per_layer_);
        scratch_l2_pred_.clear();          scratch_l2_pred_.reserve(experts_per_layer_);
        scratch_pred_seen_.assign(experts_per_layer_, 0u);
        scratch_markov_scores_.assign(experts_per_layer_, 0u);
        scratch_markov_touched_.clear();   scratch_markov_touched_.reserve(experts_per_layer_);
        scratch_markov_ranked_.clear();    scratch_markov_ranked_.reserve(experts_per_layer_);
        scratch_dirty_flat_.clear();       scratch_dirty_flat_.reserve(static_cast<size_t>(num_vram_slots_) * 2u + 32u);

        /* Populate fixed telemetry metadata. Strict GB10 UMA Rule: ram_tier_bytes == 0! */
        telemetry_.vram_pool_bytes    = static_cast<uint64_t>(vram_bytes);
        telemetry_.staging_ring_bytes = static_cast<uint64_t>(staging_bytes);
        telemetry_.ram_tier_bytes     = 0u; /* Zero host RAM tier duplication on UMA! */
        telemetry_.l2_overlap_layers  = 2u;
        telemetry_.num_vram_slots     = num_vram_slots_;
        telemetry_.num_staging_slots  = num_staging_slots_;
        telemetry_.slot_stride_bytes  = slot_stride_bytes_;
        telemetry_.is_uma             = cfg.is_uma;
        telemetry_.using_cuda_device  = use_cuda_device_;
        return 0;
    }

    void close() {
        drain_async_io();
        stop_worker();

        bool skip_staging_free = false;
#if defined(BE_STRATA_HAS_RAW_URING)
        skip_staging_free = uring_.retired;
        uring_.destroy();
#endif

        for (auto& sh : shards_) {
            if (sh.fd >= 0) {
#if defined(__linux__)
                (void)posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                ::close(sh.fd);
                sh.fd = -1;
            }
        }
        shards_.clear();

#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            if (dma_stream_) {
                (void)cudaStreamSynchronize(dma_stream_);
            }
            for (auto& st : staging_slots_) {
                if (st.dma_event) {
                    (void)cudaEventDestroy(st.dma_event);
                    st.dma_event = nullptr;
                }
            }
            if (compute_done_event_) { (void)cudaEventDestroy(compute_done_event_); compute_done_event_ = nullptr; }
            if (dma_layer_event_)    { (void)cudaEventDestroy(dma_layer_event_);    dma_layer_event_    = nullptr; }
            if (dma_stream_)      { (void)cudaStreamDestroy(dma_stream_);     dma_stream_      = nullptr; }
            if (d_slot_pool_)     { (void)cudaFree(d_slot_pool_);             d_slot_pool_     = nullptr; }
            if (d_slot_table_)    { (void)cudaFree(d_slot_table_);            d_slot_table_    = nullptr; }
            if (h_slot_table_)    { (void)cudaFreeHost(h_slot_table_);        h_slot_table_    = nullptr; }
            if (h_dma_staging_ && !skip_staging_free) {
                (void)cudaFreeHost(h_dma_staging_);
            }
            h_dma_staging_ = nullptr;
            if (d_active_ptrs_)   { (void)cudaFree(d_active_ptrs_);           d_active_ptrs_   = nullptr; }
            if (h_active_ptrs_)   { (void)cudaFreeHost(h_active_ptrs_);       h_active_ptrs_   = nullptr; }
            if (d_active_slots_)  { (void)cudaFree(d_active_slots_);          d_active_slots_  = nullptr; }
            if (h_active_slots_)  { (void)cudaFreeHost(h_active_slots_);      h_active_slots_  = nullptr; }
        }
#endif
        if (!use_cuda_device_) {
            if (d_slot_pool_)    { be_strata_free_prefaulted(d_slot_pool_,    d_slot_pool_mapped_);    d_slot_pool_    = nullptr; d_slot_pool_mapped_    = 0u; }
            if (h_slot_table_)   { be_strata_free_prefaulted(h_slot_table_,   h_slot_table_mapped_);   h_slot_table_   = nullptr; h_slot_table_mapped_   = 0u; }
            if (d_slot_table_)   { be_strata_free_prefaulted(d_slot_table_,   d_slot_table_mapped_);   d_slot_table_   = nullptr; d_slot_table_mapped_   = 0u; }
            if (h_dma_staging_ && !skip_staging_free) {
                be_strata_free_prefaulted(h_dma_staging_, h_dma_staging_mapped_);
            }
            h_dma_staging_ = nullptr; h_dma_staging_mapped_ = 0u;
            if (h_active_ptrs_)  { be_strata_free_prefaulted(h_active_ptrs_,  h_active_ptrs_mapped_);  h_active_ptrs_  = nullptr; h_active_ptrs_mapped_  = 0u; }
            if (d_active_ptrs_)  { be_strata_free_prefaulted(d_active_ptrs_,  d_active_ptrs_mapped_);  d_active_ptrs_  = nullptr; d_active_ptrs_mapped_  = 0u; }
            if (h_active_slots_) { be_strata_free_prefaulted(h_active_slots_, h_active_slots_mapped_); h_active_slots_ = nullptr; h_active_slots_mapped_ = 0u; }
            if (d_active_slots_) { be_strata_free_prefaulted(d_active_slots_, d_active_slots_mapped_); d_active_slots_ = nullptr; d_active_slots_mapped_ = 0u; }
        }

        staging_slots_.clear();
        descriptors_.clear();
        layouts_.clear();
        has_descriptor_.clear();
        use_cuda_device_     = false;
        num_layers_          = 0u;
        experts_per_layer_   = 0u;
        num_vram_slots_      = 0u;
        num_staging_slots_   = 0u;
        active_ptr_cap_      = 0u;
        h_dma_staging_bytes_ = 0u;
    }

    /* Register an NVMe/filesystem shard file with O_DIRECT + STATX_DIOALIGN (Linux) or
     * F_NOCACHE + F_RDAHEAD=0 (macOS), and attach Linux raw io_uring fixed buffers directly
     * to our pinned DMA staging ring (`h_dma_staging_`)! */
    int32_t register_shard_file(const char* path_str) {
        if (!path_str || !path_str[0]) return -1;
        drain_async_io();

        struct stat st;
        std::memset(&st, 0, sizeof(st));
        if (::stat(path_str, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return -1;

        BeStrataShardFile sh{};
        sh.path       = path_str;
        sh.file_bytes = static_cast<uint64_t>(st.st_size);
        sh.dio_align  = BE_STRATA_DEFAULT_DIO_ALIGN;

#if defined(__linux__) && defined(O_DIRECT)
        sh.fd = ::open(path_str, O_RDONLY | O_DIRECT);
        if (sh.fd >= 0) {
            sh.dio_align = be_strata_query_dio_align(sh.fd);
            void* probe = nullptr;
            const size_t palign = (sh.dio_align > BE_STRATA_PAGE_ALIGN) ? sh.dio_align : BE_STRATA_PAGE_ALIGN;
            bool dio_ok = false;
            if (posix_memalign(&probe, palign, sh.dio_align) == 0 && probe) {
                const ssize_t pr = ::pread(sh.fd, probe, sh.dio_align, 0);
                dio_ok = (pr > 0);
                free(probe);
            }
            if (dio_ok) {
                sh.direct_io = true;
            } else {
                ::close(sh.fd);
                sh.fd        = ::open(path_str, O_RDONLY);
                sh.direct_io = false;
                sh.dio_align = 512u;
            }
        } else {
            sh.fd        = ::open(path_str, O_RDONLY);
            sh.direct_io = false;
            sh.dio_align = 512u;
        }
#else
        sh.fd        = ::open(path_str, O_RDONLY);
        sh.direct_io = false;
        sh.dio_align = 512u;
#ifdef F_NOCACHE
        if (sh.fd >= 0) (void)::fcntl(sh.fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        if (sh.fd >= 0) (void)::fcntl(sh.fd, F_RDAHEAD, 0);
#endif
#endif
        if (sh.fd < 0) return -1;

        const int32_t file_idx = static_cast<int32_t>(shards_.size());
        shards_.push_back(std::move(sh));
        init_shard_cached_mb_ = measure_shards_page_cache_mb();
        if (file_idx == 0) {
            telemetry_.dio_align         = shards_[0].dio_align;
            telemetry_.direct_io_enabled = shards_[0].direct_io;
        }

#if defined(BE_STRATA_HAS_RAW_URING)
        if (!telemetry_.uring_enabled && shards_.back().direct_io && h_dma_staging_ &&
            h_dma_staging_bytes_ > 0u && !be_strata_env_truthy("BE_STRATA_NO_URING")) {
            const uint32_t qd = std::max<uint32_t>(32u, num_staging_slots_ * 2u);
            if (uring_.init(qd, h_dma_staging_, h_dma_staging_bytes_, nullptr, 0u)) {
                telemetry_.uring_enabled = true;
            }
        }
#endif
        return file_idx;
    }

    bool register_expert(
        const BeStrataExpertDesc&      desc,
        const SparkStrataExpertLayout& layout = SparkStrataExpertLayout{}
    ) noexcept {
        if (!valid_coords(desc.layer_idx, desc.expert_idx)) return false;
        if (!be_strata_codec_valid(desc.codec) || desc.extent_count == 0u) return false;
        if (desc.total_bytes > slot_stride_bytes_) return false;
        const size_t flat = flat_index(desc.layer_idx, desc.expert_idx);
        descriptors_[flat]    = desc;
        layouts_[flat]        = layout;
        has_descriptor_[flat] = 1u;
        if ((desc.flags & BE_STRATA_FLAG_PINNED) != 0u) {
            evict_policy_.pin_expert(desc.layer_idx, desc.expert_idx, h_slot_table_);
        }
        return true;
    }

    void pin_expert(uint32_t layer_idx, uint32_t expert_idx) noexcept {
        evict_policy_.pin_expert(layer_idx, expert_idx, h_slot_table_);
    }

    void pin_layer(uint32_t layer_idx) noexcept {
        evict_policy_.pin_layer(layer_idx, h_slot_table_);
    }

    /* Preload ALL registered experts when running in all-resident VRAM mode (reference baseline). */
    uint32_t preload_all_resident(SparkStrataStream compute_stream = nullptr) {
        if (!telemetry_.all_resident_vram || !d_slot_pool_ || !h_slot_table_) return 0u;
        drain_async_io();

        uint32_t loaded = 0u;
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            for (uint32_t e = 0u; e < experts_per_layer_; ++e) {
                const size_t flat = flat_index(l, e);
                if (!has_descriptor_[flat] || h_slot_table_[flat] >= 0) continue;
                const BeStrataExpertDesc& desc = descriptors_[flat];
                const BeStrataAdmitResult adm  = evict_policy_.decide_admission(
                    l, e, desc.total_bytes, desc.effective_load_cost_us(), false, true
                );
                if (!adm.admitted || adm.slot_idx < 0) continue;
                const int32_t stg_idx = acquire_staging_slot_blocking(l);
                if (stg_idx < 0) continue;
                uint8_t* stg_buf = staging_slot_ptr(static_cast<uint32_t>(stg_idx));
                uint64_t reads = 0u, bytes = 0u;
                if (!strata_gpu_read_expert_direct(
                        shards_, desc, stg_buf, slot_stride_bytes_,
                        demand_unaligned_bounce_, sizeof(demand_unaligned_bounce_),
                        &reads, &bytes)) {
                    set_staging_state(static_cast<uint32_t>(stg_idx), StagingState::FREE);
                    continue;
                }
                telemetry_.nvme_read_bytes    += bytes;
                telemetry_.nvme_logical_bytes += desc.total_bytes;
                copy_staging_to_gpu_slot(static_cast<uint32_t>(stg_idx),
                                         static_cast<uint32_t>(adm.slot_idx), desc.total_bytes);
                set_host_slot_entry(l, e, adm.slot_idx);
                ++loaded;
            }
        }
        sync_full_slot_table_and_handoff(compute_stream);
        refresh_telemetry();
        return loaded;
    }

    /* Prefill Histogram Warmup: ranks all `(layer, expert)` counts using `be_expert_strata.h`
     * GDSF value-density tie-breaking & W-TinyLFU CMS seeding, streams the hottest slots via
     * batched `IORING_OP_READ_FIXED` / Direct-I/O into the pinned double-buffered DMA ring ->
     * `cudaMemcpyAsync` into `d_slot_pool` BEFORE decode token 0 (`0` cold misses on token 0!). */
    SparkStrataWarmupResult warm_from_prefill(
        const uint32_t*   layer_histograms,
        size_t            histogram_len,
        SparkStrataStream compute_stream    = nullptr,
        uint32_t          max_slots_to_warm = 0u
    ) {
        SparkStrataWarmupResult res{};
        if (!layer_histograms || histogram_len == 0u || !h_slot_table_ || !d_slot_pool_) return res;
        drain_async_io();

        const size_t total_exp = static_cast<size_t>(num_layers_) * experts_per_layer_;
        const size_t lim       = std::min(histogram_len, total_exp);

        struct HistCand {
            uint32_t count;
            double   density;
            uint32_t layer;
            uint32_t expert;
        };
        std::vector<HistCand> cands;
        cands.reserve(std::min<size_t>(lim, static_cast<size_t>(num_vram_slots_) * 4u + 32u));
        for (size_t flat = 0u; flat < lim; ++flat) {
            const uint32_t cnt = layer_histograms[flat];
            if (cnt == 0u || !has_descriptor_[flat]) continue;
            const BeStrataExpertDesc& d = descriptors_[flat];
            const double size_kb = std::max(static_cast<double>(d.total_bytes) / 1024.0, 1.0);
            cands.push_back(HistCand{cnt, d.effective_load_cost_us() / size_kb, d.layer_idx, d.expert_idx});
        }
        res.candidates_considered = static_cast<uint32_t>(cands.size());
        if (cands.empty()) return res;

        std::sort(cands.begin(), cands.end(), [](const HistCand& a, const HistCand& b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.density != b.density) return a.density > b.density;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        });

        const uint32_t unpinned_cap = (num_vram_slots_ > evict_policy_.pinned_count)
            ? (num_vram_slots_ - evict_policy_.pinned_count)
            : 0u;
        const uint32_t warm_cap = (max_slots_to_warm > 0u)
            ? std::min(max_slots_to_warm, unpinned_cap)
            : unpinned_cap;
        if (warm_cap == 0u) return res;

        std::vector<uint32_t> layer_budget;
        if (!evict_policy_.global_shared_pool) {
            layer_budget.resize(num_layers_, 0u);
            for (uint32_t l = 0u; l < num_layers_; ++l) {
                uint32_t pinned_l = 0u;
                for (uint32_t e = 0u; e < experts_per_layer_; ++e) {
                    if (evict_policy_.is_pinned(l, e)) ++pinned_l;
                }
                const uint32_t part_cap = evict_policy_.layer_partition_capacity(l);
                layer_budget[l] = (part_cap > pinned_l) ? (part_cap - pinned_l) : 0u;
            }
        }

        std::vector<HistCand> selected;
        selected.reserve(warm_cap);
        for (const auto& c : cands) {
            if (selected.size() >= warm_cap) break;
            if (evict_policy_.is_pinned(c.layer, c.expert)) continue;
            if (!evict_policy_.global_shared_pool) {
                if (layer_budget[c.layer] == 0u) continue;
                --layer_budget[c.layer];
            }
            selected.push_back(c);
        }

        BatchLockGuard lease(&evict_policy_, &scratch_locked_slots_);
        for (const auto& c : selected) {
            const int32_t cur = h_slot_table_[flat_index(c.layer, c.expert)];
            if (cur >= 0) lease.lock(cur);
        }

        struct WarmJob {
            uint32_t layer;
            uint32_t expert;
            uint32_t gpu_slot;
            uint32_t count;
        };
        std::vector<WarmJob> jobs;
        jobs.reserve(selected.size());

        for (const auto& c : selected) {
            const size_t flat  = flat_index(c.layer, c.expert);
            const uint64_t key = be_strata_make_key(c.layer, c.expert);
            const int32_t cur  = h_slot_table_[flat];
            if (cur >= 0) {
                (void)evict_policy_.record_hit(static_cast<uint32_t>(cur), false, nullptr);
                ++res.already_resident;
                continue;
            }
            const uint32_t seed_inc = (c.count >= 4u) ? 2u : ((c.count >= 2u) ? 1u : 0u);
            for (uint32_t s = 0u; s < seed_inc; ++s) {
                (void)evict_policy_.cms.increment(key);
            }
            const BeStrataExpertDesc& desc = descriptors_[flat];
            const BeStrataAdmitResult adm  = evict_policy_.decide_admission(
                c.layer, c.expert, desc.total_bytes, desc.effective_load_cost_us(), false, true
            );
            if (!adm.admitted || adm.slot_idx < 0) continue;
            if (adm.evicted) handle_evicted(adm);
            lease.lock(adm.slot_idx);
            jobs.push_back(WarmJob{c.layer, c.expert, static_cast<uint32_t>(adm.slot_idx), c.count});
        }

        if (jobs.empty()) {
            refresh_telemetry();
            return res;
        }

        /* Double-buffered wave streaming through pinned staging ring (`IORING_OP_READ_FIXED` on
         * Linux O_DIRECT, zero-bounce `pread` on macOS/fallback) -> async H2D into `d_slot_pool`! */
        const uint32_t bank_sz = std::max<uint32_t>(1u, num_staging_slots_ / 2u);
        size_t ji = 0u;
        uint32_t bank = 0u;
        while (ji < jobs.size()) {
            const uint32_t wave_n   = static_cast<uint32_t>(std::min<size_t>(bank_sz, jobs.size() - ji));
            const uint32_t stg_base = (bank & 1u) * bank_sz;
            for (uint32_t w = 0u; w < wave_n; ++w) {
                wait_staging_slot_dma_done(stg_base + w);
            }

            std::vector<uint8_t> done_uring(wave_n, 0u);
#if defined(BE_STRATA_HAS_RAW_URING)
            if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
                uint32_t queued = 0u;
                uint32_t q_widx[64];
                uint64_t q_pad[64];
                uint64_t q_len[64];
                for (uint32_t w = 0u; w < wave_n && queued < 64u; ++w) {
                    const WarmJob& job             = jobs[ji + w];
                    const BeStrataExpertDesc& desc = descriptors_[flat_index(job.layer, job.expert)];
                    if (desc.extent_count != 1u) continue;
                    const BeStrataDiskExtent& ext = desc.extents[0];
                    if (ext.file_idx >= shards_.size() || !shards_[ext.file_idx].direct_io) continue;
                    const BeStrataShardFile& sh = shards_[ext.file_idx];
                    const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                    const uint64_t mask  = align - 1ULL;
                    const uint64_t a_off = ext.file_offset & ~mask;
                    const uint64_t pad   = ext.file_offset - a_off;
                    const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                    const uint64_t a_len = a_end - a_off;
                    if (a_len > slot_stride_bytes_) continue;
                    if (uring_.queue_read_sqe(
                            sh.fd, a_off, static_cast<uint32_t>(a_len),
                            staging_slot_ptr(stg_base + w), URING_TAG_WARM | static_cast<uint64_t>(queued))) {
                        q_widx[queued] = w;
                        q_pad[queued]  = pad;
                        q_len[queued]  = ext.byte_length;
                        ++queued;
                    }
                }
                if (queued > 0u) {
                    if (uring_.submit_queued_sqes(queued)) {
                        telemetry_.uring_batches++;
                        uint32_t reaped = 0u;
                        while (reaped < queued) {
                            const bool ok = uring_.reap_completions(true, [&](uint64_t raw_tag, int32_t cres) {
                                const uint64_t domain = raw_tag & URING_TAG_MASK;
                                const uint64_t tag    = raw_tag & URING_IDX_MASK;
                                if (domain == URING_TAG_PREFETCH) {
                                    this->finish_uring_cqe(raw_tag, cres);
                                    return;
                                }
                                if (domain != URING_TAG_WARM) return;
                                ++reaped;
                                if (tag >= queued) return;
                                const uint32_t w   = q_widx[tag];
                                const uint32_t sid = stg_base + w;
                                if (cres > 0 && static_cast<uint64_t>(cres) >= q_pad[tag] + q_len[tag]) {
                                    uint8_t* buf = staging_slot_ptr(sid);
                                    if (q_pad[tag] > 0u) {
                                        std::memmove(buf, buf + q_pad[tag], static_cast<size_t>(q_len[tag]));
                                    }
                                    done_uring[w]                 = 1u;
                                    telemetry_.nvme_read_bytes   += static_cast<uint64_t>(cres);
                                    telemetry_.nvme_logical_bytes += q_len[tag];
                                    res.uring_batched_reads++;
                                }
                            });
                            if (!ok) {
                                telemetry_.uring_enabled = false;
                                break;
                            }
                        }
                    } else {
                        telemetry_.uring_enabled = false;
                    }
                }
            }
#endif
            for (uint32_t w = 0u; w < wave_n; ++w) {
                const WarmJob& job             = jobs[ji + w];
                const BeStrataExpertDesc& desc = descriptors_[flat_index(job.layer, job.expert)];
                const uint32_t sid             = stg_base + w;
                bool io_ok                     = (done_uring[w] != 0u);
                if (!io_ok) {
                    uint64_t reads = 0u, bytes = 0u;
                    io_ok = strata_gpu_read_expert_direct(
                        shards_, desc, staging_slot_ptr(sid), slot_stride_bytes_,
                        demand_unaligned_bounce_, sizeof(demand_unaligned_bounce_),
                        &reads, &bytes);
                    if (io_ok) {
                        telemetry_.nvme_read_bytes    += bytes;
                        telemetry_.nvme_logical_bytes += desc.total_bytes;
                    }
                }
                if (io_ok) {
                    copy_staging_to_gpu_slot(sid, job.gpu_slot, desc.total_bytes);
                    set_host_slot_entry(job.layer, job.expert, static_cast<int32_t>(job.gpu_slot));
                    if (job.count >= 2u) {
                        (void)evict_policy_.record_hit(job.gpu_slot, false, nullptr);
                    }
                    res.warmed_slots++;
                    res.bytes_loaded += desc.total_bytes;
                }
            }
            ji += wave_n;
            ++bank;
        }

        telemetry_.prefill_warmed_slots += res.warmed_slots;
        sync_full_slot_table_and_handoff(compute_stream);
        refresh_telemetry();
        return res;
    }

    SparkStrataWarmupResult warm_from_prefill(
        const std::vector<uint32_t>& layer_histograms,
        SparkStrataStream            compute_stream    = nullptr,
        uint32_t                     max_slots_to_warm = 0u
    ) {
        return warm_from_prefill(layer_histograms.data(), layer_histograms.size(),
                                 compute_stream, max_slots_to_warm);
    }

    SparkStrataWarmupResult warm_from_prefill(
        const std::vector<std::vector<uint32_t>>& per_layer_histograms,
        SparkStrataStream                         compute_stream    = nullptr,
        uint32_t                                  max_slots_to_warm = 0u
    ) {
        std::vector<uint32_t> flat(static_cast<size_t>(num_layers_) * experts_per_layer_, 0u);
        const uint32_t l_lim = std::min<uint32_t>(num_layers_, static_cast<uint32_t>(per_layer_histograms.size()));
        for (uint32_t l = 0u; l < l_lim; ++l) {
            const uint32_t e_lim = std::min<uint32_t>(
                experts_per_layer_, static_cast<uint32_t>(per_layer_histograms[l].size()));
            for (uint32_t e = 0u; e < e_lim; ++e) {
                flat[flat_index(l, e)] = per_layer_histograms[l][e];
            }
        }
        return warm_from_prefill(flat.data(), flat.size(), compute_stream, max_slots_to_warm);
    }

    /* Resolve active unique experts for `(layer_idx, topk_ids[M * top_k])`:
     *   - Reaps & promotes ready L+1/L+2 prefetches for `layer_idx` into `d_slot_pool` (0 extra NVMe reads),
     *   - Streams cold misses via O_DIRECT / io_uring -> pinned double-buffered staging -> async
     *     `cudaMemcpyAsync` on `dma_stream_` + `cudaEventRecord` + `cudaStreamWaitEvent(compute_stream, ev)`
     *     (ZERO `cudaDeviceSynchronize()`!),
     *   - Uploads compact GPU `d_active_ptrs[M * top_k]` and `d_active_slots[M * top_k]` asynchronously,
     *   - Enqueues deterministic `L+1` (direct hint + co-activation) & `L+2` dual-stage async NVMe prefetches! */
    SparkStrataResolveResult resolve_layer_batch(
        uint32_t          layer_idx,
        const uint32_t*   topk_ids,
        uint32_t          M,
        uint32_t          top_k,
        SparkStrataStream compute_stream = nullptr,
        const uint32_t*   l1_hint_ids    = nullptr,
        uint32_t          l1_hint_count  = 0u,
        const uint32_t*   l2_hint_ids    = nullptr,
        uint32_t          l2_hint_count  = 0u
    ) {
        SparkStrataResolveResult res{};
        res.layer_idx = layer_idx;
        res.batch_M   = M;
        res.top_k     = top_k;

        if (!topk_ids || M == 0u || top_k == 0u || layer_idx >= num_layers_ || !d_slot_pool_ || !h_slot_table_) {
            res.status = -1;
            return res;
        }

        const size_t n_mk = static_cast<size_t>(M) * top_k;
        if (n_mk > active_ptr_cap_) {
            if (!grow_active_ptr_buffers(n_mk)) {
                res.status = -2;
                return res;
            }
        }

        /* 0. Deduplicate active expert IDs for this layer batch (0 heap allocs!). */
        scratch_unique_eids_.clear();
        for (size_t i = 0u; i < n_mk; ++i) {
            const uint32_t eid = topk_ids[i];
            if (eid >= experts_per_layer_ || !has_descriptor_[flat_index(layer_idx, eid)]) {
                for (uint32_t u : scratch_unique_eids_) scratch_unique_seen_[u] = 0u;
                res.status = -3;
                return res;
            }
            if (!scratch_unique_seen_[eid]) {
                scratch_unique_seen_[eid] = 1u;
                scratch_unique_eids_.push_back(eid);
            }
        }
        res.unique_experts = static_cast<uint32_t>(scratch_unique_eids_.size());

        if (res.unique_experts > num_vram_slots_) {
            for (uint32_t u : scratch_unique_eids_) scratch_unique_seen_[u] = 0u;
            res.status                   = -10;
            res.all_resident_single_wave = false;
            return res;
        }

        scratch_dirty_flat_.clear();
        eviction_guard_issued_ = false;
        BatchLockGuard lease(&evict_policy_, &scratch_locked_slots_);

        /* Lock already-resident active experts in this batch so no prefetch/miss evicts them. */
        for (uint32_t eid : scratch_unique_eids_) {
            const int32_t cur = h_slot_table_[flat_index(layer_idx, eid)];
            if (cur >= 0) lease.lock(cur);
        }

        /* 1. Reap & promote any in-flight / ready async prefetches targeting `layer_idx` (0 extra NVMe reads!). */
        wait_inflight_prefetches_for_layer(layer_idx);
        reclaim_completed_dma_slots();

        scratch_ready_stg_.clear();
        {
            std::lock_guard<std::mutex> lk(worker_mu_);
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (staging_slots_[s].state == StagingState::READY_PREFETCH &&
                    staging_slots_[s].layer_idx == layer_idx) {
                    scratch_ready_stg_.push_back(s);
                }
            }
        }

        for (uint32_t s : scratch_ready_stg_) {
            StagingSlot& st = staging_slots_[s];
            account_prefetch_slot_io(st);

            if (!st.io_ok || st.expert_idx >= experts_per_layer_ || !scratch_unique_seen_[st.expert_idx]) {
                set_staging_state(s, StagingState::FREE);
                continue;
            }

            const size_t flat = flat_index(layer_idx, st.expert_idx);
            if (h_slot_table_[flat] >= 0) {
                lease.lock(h_slot_table_[flat]);
                scratch_promoted_pf_[st.expert_idx] = 1u;
                set_staging_state(s, StagingState::FREE);
                continue;
            }

            const BeStrataExpertDesc& desc = descriptors_[flat];
            bool did_evict = false;
            const int32_t slot_idx = admit_gpu_slot_preserving_protected(layer_idx, st.expert_idx, desc, &did_evict);
            if (slot_idx < 0) {
                set_staging_state(s, StagingState::FREE);
                continue;
            }
            if (did_evict) {
                guard_eviction_against_compute_stream(compute_stream);
            }

            copy_staging_to_gpu_slot(s, static_cast<uint32_t>(slot_idx), desc.total_bytes);
            res.h2d_transfers++;
            set_host_slot_entry_tracked(layer_idx, st.expert_idx, slot_idx);
            lease.lock(slot_idx);
            scratch_promoted_pf_[st.expert_idx] = 1u;
        }

        /* 2. Collect remaining cold demand misses & stream via double-buffered pinned DMA staging ring! */
        scratch_miss_eids_.clear();
        for (uint32_t eid : scratch_unique_eids_) {
            const int32_t cur = h_slot_table_[flat_index(layer_idx, eid)];
            if (cur < 0) {
                scratch_miss_eids_.push_back(eid);
            }
        }

        if (!scratch_miss_eids_.empty()) {
            const int dm_rc = stream_demand_misses_to_gpu(layer_idx, compute_stream, lease, res.h2d_transfers);
            if (dm_rc != 0) {
                for (uint32_t u : scratch_unique_eids_) {
                    scratch_unique_seen_[u] = 0u;
                    scratch_promoted_pf_[u] = 0u;
                }
                res.status = dm_rc;
                return res;
            }
        }

        /* 3. Account lookups/hits/misses & fill pinned `h_active_ptrs[M * top_k]` + `h_active_slots[M * top_k]`. */
        for (size_t i = 0u; i < n_mk; ++i) {
            const uint32_t eid  = topk_ids[i];
            const size_t   flat = flat_index(layer_idx, eid);
            const int32_t  slot = h_slot_table_[flat];
            telemetry_.lookups++;

            if (scratch_unique_seen_[eid] == 2u) {
                /* Already accounted cold miss for an earlier token in this batch -> coalesced VRAM hit! */
                telemetry_.vram_hits++;
                res.vram_hits++;
                if (slot >= 0) {
                    (void)evict_policy_.record_hit(static_cast<uint32_t>(slot), false, nullptr);
                }
            } else if (scratch_promoted_pf_[eid] != 0u) {
                telemetry_.vram_hits++;
                telemetry_.prefetch_hits++;
                res.vram_hits++;
                res.prefetch_hits++;
                if (slot >= 0) {
                    (void)evict_policy_.record_hit(static_cast<uint32_t>(slot), false, nullptr);
                }
                scratch_unique_seen_[eid] = 2u;
            } else if (was_demand_miss(eid)) {
                telemetry_.nvme_misses++;
                res.nvme_misses++;
                scratch_unique_seen_[eid] = 2u;
            } else {
                telemetry_.vram_hits++;
                res.vram_hits++;
                if (slot >= 0) {
                    (void)evict_policy_.record_hit(static_cast<uint32_t>(slot), false, nullptr);
                }
                scratch_unique_seen_[eid] = 2u;
            }

            h_active_slots_[i] = slot;
            h_active_ptrs_[i]  = (slot >= 0)
                ? (d_slot_pool_ + static_cast<size_t>(slot) * slot_stride_bytes_)
                : nullptr;
        }

        /* 4. Async H2D upload of dirty `d_slot_table` entries + `d_active_ptrs` + event handshake
         *    on `dma_stream_` -> `compute_stream` (ZERO `cudaDeviceSynchronize()`!). */
        upload_active_ptrs_and_handoff(n_mk, compute_stream);

        /* 5. Train online L+1 & L+2 co-activation tables and enqueue async L+1 & L+2 NVMe prefetches! */
        lookahead_router_.observe_routing(
            layer_idx, scratch_unique_eids_.data(), static_cast<uint32_t>(scratch_unique_eids_.size()));

        if (cfg_.enable_async_prefetch && num_staging_slots_ > 0u) {
            if (layer_idx + 1u < num_layers_) {
                res.l1_prefetches_enq = enqueue_lookahead_stage(
                    layer_idx, layer_idx + 1u, l1_hint_ids, l1_hint_count, /*is_l2=*/false);
                telemetry_.l1_prefetches_enq += res.l1_prefetches_enq;
            }
            if (layer_idx + 2u < num_layers_) {
                res.l2_prefetches_enq = enqueue_lookahead_stage(
                    layer_idx, layer_idx + 2u, l2_hint_ids, l2_hint_count, /*is_l2=*/true);
                telemetry_.l2_prefetches_enq += res.l2_prefetches_enq;
                if (res.l2_prefetches_enq > 0u || has_staged_for_layer(layer_idx + 2u)) {
                    telemetry_.l2_overlap_steps++;
                }
            }
        }

        /* Clear O(unique) scratch markers (zero heap allocs!). */
        for (uint32_t u : scratch_unique_eids_) {
            scratch_unique_seen_[u] = 0u;
            scratch_promoted_pf_[u] = 0u;
        }

        refresh_telemetry();
        res.d_active_ptrs  = d_active_ptrs_;
        res.d_active_slots = d_active_slots_;
        res.status         = 0;
        return res;
    }

    /* Resolve + execute `k_strata_gpu_slot_gemv_verify` for an entire layer batch `[M, top_k]`.
     * Automatically handles single-wave fast path AND tiny-budget microbatching (when
     * `unique_experts > num_vram_slots`, slicing tokens into waves whose unique experts fit
     * cleanly in `num_vram_slots`, guaranteeing 0-ULP exact output even under 0 B / 64 KiB budget!). */
    int execute_layer_gemv_verify(
        uint32_t              layer_idx,
        const uint32_t*       topk_ids,        /* [M * top_k] */
        const float*          x_in,            /* [M, K] (device ptr on CUDA, host ptr on host) */
        const float*          topk_weights,    /* optional [M * top_k] (device ptr on CUDA, host on host) */
        float*                out_buf,         /* [M * top_k, N] (device ptr on CUDA, host on host) */
        uint32_t              M,
        uint32_t              top_k,
        uint32_t              N,
        uint32_t              K,
        SparkStrataVerifyMode mode,
        uint32_t              weight_offset,
        uint32_t              weight_row_bytes,
        uint32_t              scale_offset,
        uint32_t              scale_stride_elems,
        SparkStrataStream     compute_stream   = nullptr,
        const uint32_t*       l1_hint_ids      = nullptr,
        uint32_t              l1_hint_count    = 0u,
        const uint32_t*       l2_hint_ids      = nullptr,
        uint32_t              l2_hint_count    = 0u,
        SparkStrataResolveResult* out_resolve  = nullptr
    ) {
        if (!topk_ids || !x_in || !out_buf || M == 0u || top_k == 0u || N == 0u) return -1;

        /* Fast path: try full batch in a single wave. */
        SparkStrataResolveResult r0 = resolve_layer_batch(
            layer_idx, topk_ids, M, top_k, compute_stream,
            l1_hint_ids, l1_hint_count, l2_hint_ids, l2_hint_count);

        if (r0.status == 0) {
            if (out_resolve) *out_resolve = r0;
            return dispatch_gemv_verify(
                r0.d_active_ptrs, x_in, topk_weights, out_buf,
                M, top_k, N, K, mode,
                weight_offset, weight_row_bytes, scale_offset, scale_stride_elems,
                compute_stream);
        }
        if (r0.status != -10) {
            if (out_resolve) *out_resolve = r0;
            return r0.status;
        }

        /* Tiny-budget microbatch path (`unique_experts > num_vram_slots >= top_k`):
         * pack maximal consecutive tokens whose combined unique experts fit in `num_vram_slots_`. */
        SparkStrataResolveResult agg{};
        agg.layer_idx                = layer_idx;
        agg.batch_M                  = M;
        agg.top_k                    = top_k;
        agg.all_resident_single_wave = false;

        std::vector<uint8_t> wave_seen(experts_per_layer_, 0u);
        std::vector<uint32_t> wave_list;
        wave_list.reserve(num_vram_slots_);

        uint32_t m_cur = 0u;
        while (m_cur < M) {
            wave_list.clear();
            uint32_t m_end = m_cur;
            while (m_end < M) {
                uint32_t add_new = 0u;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t eid = topk_ids[static_cast<size_t>(m_end) * top_k + k];
                    if (eid >= experts_per_layer_) return -3;
                    if (!wave_seen[eid]) {
                        wave_seen[eid] = 2u; /* tentative mark for this token */
                        ++add_new;
                    }
                }
                const bool fits = (wave_list.size() + add_new <= num_vram_slots_);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t eid = topk_ids[static_cast<size_t>(m_end) * top_k + k];
                    if (wave_seen[eid] == 2u) {
                        if (fits) {
                            wave_seen[eid] = 1u;
                            wave_list.push_back(eid);
                        } else {
                            wave_seen[eid] = 0u;
                        }
                    }
                }
                if (!fits) {
                    if (m_end == m_cur) return -11; /* Single token exceeds num_vram_slots */
                    break;
                }
                ++m_end;
            }
            for (uint32_t u : wave_list) wave_seen[u] = 0u;

            const uint32_t m_chunk = m_end - m_cur;
            const bool     is_last = (m_end == M);
            SparkStrataResolveResult rc = resolve_layer_batch(
                layer_idx,
                topk_ids + static_cast<size_t>(m_cur) * top_k,
                m_chunk, top_k, compute_stream,
                is_last ? l1_hint_ids : nullptr, is_last ? l1_hint_count : 0u,
                is_last ? l2_hint_ids : nullptr, is_last ? l2_hint_count : 0u);
            if (rc.status != 0) return rc.status;

            const int exec_rc = dispatch_gemv_verify(
                rc.d_active_ptrs,
                x_in + static_cast<size_t>(m_cur) * K,
                topk_weights ? (topk_weights + static_cast<size_t>(m_cur) * top_k) : nullptr,
                out_buf + static_cast<size_t>(m_cur) * top_k * N,
                m_chunk, top_k, N, K, mode,
                weight_offset, weight_row_bytes, scale_offset, scale_stride_elems,
                compute_stream);
            if (exec_rc != 0) return exec_rc;

            /* On CUDA, ensure compute_stream consumes this microbatch's slots before next microbatch
             * overwrites `d_slot_pool` slots via `dma_stream_` (event-only, ZERO cudaDeviceSynchronize!). */
#if BE_STRATA_GPU_HAS_CUDA
            if (use_cuda_device_ && !is_last) {
                if (cudaEventRecord(compute_done_event_, compute_stream) != cudaSuccess ||
                    cudaStreamWaitEvent(dma_stream_, compute_done_event_, 0u) != cudaSuccess) {
                    return -12;
                }
            }
#endif
            agg.unique_experts    += rc.unique_experts;
            agg.vram_hits         += rc.vram_hits;
            agg.prefetch_hits     += rc.prefetch_hits;
            agg.nvme_misses       += rc.nvme_misses;
            agg.h2d_transfers     += rc.h2d_transfers;
            agg.l1_prefetches_enq += rc.l1_prefetches_enq;
            agg.l2_prefetches_enq += rc.l2_prefetches_enq;
            agg.d_active_ptrs      = rc.d_active_ptrs;
            agg.d_active_slots     = rc.d_active_slots;
            m_cur = m_end;
        }
        agg.status = 0;
        if (out_resolve) *out_resolve = agg;
        return 0;
    }

    void reset_sequence() noexcept {
        lookahead_router_.reset_sequence();
    }

    void drain_async_io() {
#if defined(BE_STRATA_HAS_RAW_URING)
        if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
            while (uring_.inflight_ops > 0u) {
                const bool ok = uring_.reap_completions(true, [this](uint64_t tag, int32_t res) {
                    this->finish_uring_cqe(tag, res);
                });
                if (!ok) {
                    telemetry_.uring_enabled = false;
                    break;
                }
            }
        }
#endif
        if (worker_started_) {
            std::unique_lock<std::mutex> lk(worker_mu_);
            done_cv_.wait(lk, [this]() {
                if (wq_count_ > 0u) return false;
                for (const auto& st : staging_slots_) {
                    if (st.state == StagingState::IN_FLIGHT_WORKER) return false;
                }
                return true;
            });
        }
    }

    /* Accessors */
    uint8_t*                       device_slot_pool() const noexcept { return d_slot_pool_; }
    int32_t*                       device_slot_table() const noexcept { return d_slot_table_; }
    const int32_t*                 host_slot_table() const noexcept { return h_slot_table_; }
    const uint8_t* const*          device_active_ptrs() const noexcept { return d_active_ptrs_; }
    const uint8_t* const*          host_active_ptrs() const noexcept { return h_active_ptrs_; }
    const int32_t*                 device_active_slots() const noexcept { return d_active_slots_; }
    const int32_t*                 host_active_slots() const noexcept { return h_active_slots_; }
    const SparkStrataGpuTelemetry& telemetry() const noexcept { return telemetry_; }
    const BeStrataBudgetPlan&      budget_plan() const noexcept { return budget_plan_; }
    const BeStrataPolicy&          policy() const noexcept { return evict_policy_; }
    BeStrataLookaheadRouter&       lookahead_router() noexcept { return lookahead_router_; }
    const BeStrataLookaheadRouter& lookahead_router() const noexcept { return lookahead_router_; }
    bool                           using_cuda_device() const noexcept { return use_cuda_device_; }

    const SparkStrataExpertLayout* expert_layout(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        if (!valid_coords(layer_idx, expert_idx)) return nullptr;
        const size_t flat = flat_index(layer_idx, expert_idx);
        return has_descriptor_[flat] ? &layouts_[flat] : nullptr;
    }

    uint32_t layer_resident_count(uint32_t layer_idx) const noexcept {
        return evict_policy_.layer_resident_count(layer_idx);
    }

private:
    size_t flat_index(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        return static_cast<size_t>(layer_idx) * experts_per_layer_ + expert_idx;
    }

    bool valid_coords(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        return layer_idx < num_layers_ && expert_idx < experts_per_layer_;
    }

    uint8_t* staging_slot_ptr(uint32_t sidx) noexcept {
        return h_dma_staging_ + static_cast<size_t>(sidx) * slot_stride_bytes_;
    }

    bool was_demand_miss(uint32_t eid) const noexcept {
        for (uint32_t m : scratch_miss_eids_) {
            if (m == eid) return true;
        }
        return false;
    }

    void account_prefetch_slot_io(StagingSlot& st) noexcept {
        if (st.bytes_read > 0u) {
            telemetry_.nvme_read_bytes += st.bytes_read;
            if (st.io_ok && st.desc.total_bytes > 0u) {
                telemetry_.nvme_logical_bytes += st.desc.total_bytes;
            }
        }
        st.reads_issued = 0u;
        st.bytes_read   = 0u;
    }

    double measure_shards_page_cache_mb() const noexcept {
#if defined(__linux__)
        if (!shards_.empty()) {
            const long ps = ::sysconf(_SC_PAGESIZE);
            const size_t page_sz = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
            uint64_t resident_bytes = 0u;
            bool all_checked = true;
            for (const auto& sh : shards_) {
                if (sh.fd < 0 || sh.file_bytes == 0u) continue;
                const size_t len = static_cast<size_t>(sh.file_bytes);
                void* map_ptr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, sh.fd, 0);
                if (map_ptr == MAP_FAILED) {
                    all_checked = false;
                    break;
                }
                const size_t npages = (len + page_sz - 1u) / page_sz;
                std::vector<unsigned char> vec(npages, 0u);
                if (::mincore(map_ptr, len, vec.data()) == 0) {
                    uint64_t res_pages = 0u;
                    for (size_t p = 0u; p < npages; ++p) {
                        if ((vec[p] & 1u) != 0u) ++res_pages;
                    }
                    resident_bytes += res_pages * static_cast<uint64_t>(page_sz);
                } else {
                    all_checked = false;
                }
                (void)::munmap(map_ptr, len);
                if (!all_checked) break;
            }
            if (all_checked) {
                return static_cast<double>(resident_bytes) / (1024.0 * 1024.0);
            }
        }
#endif
        return be_strata_linux_cached_mb();
    }

    void refresh_telemetry() noexcept {
        telemetry_.read_amp = (telemetry_.nvme_logical_bytes > 0u)
            ? (static_cast<double>(telemetry_.nvme_read_bytes) /
               static_cast<double>(telemetry_.nvme_logical_bytes))
            : 1.0;
        if (!shards_.empty()) {
            const double cur = measure_shards_page_cache_mb();
            telemetry_.page_cache_delta_mb =
                (cur > init_shard_cached_mb_) ? (cur - init_shard_cached_mb_) : 0.0;
        } else {
            const double cur = be_strata_linux_cached_mb();
            telemetry_.page_cache_delta_mb = (cur > init_cached_mb_) ? (cur - init_cached_mb_) : 0.0;
        }
        telemetry_.ram_tier_bytes      = 0u; /* Strict GB10 UMA invariant */
    }

    void set_staging_state(uint32_t sidx, StagingState st_val) {
        std::lock_guard<std::mutex> lk(worker_mu_);
        staging_slots_[sidx].state = st_val;
    }

    void handle_evicted(const BeStrataAdmitResult& adm) noexcept {
        telemetry_.evictions++;
        if (valid_coords(adm.evicted_layer, adm.evicted_expert)) {
            set_host_slot_entry_tracked(adm.evicted_layer, adm.evicted_expert, BE_STRATA_SLOT_MISS);
        }
    }

    void set_host_slot_entry(uint32_t layer_idx, uint32_t expert_idx, int32_t slot_val) noexcept {
        if (!h_slot_table_ || !valid_coords(layer_idx, expert_idx)) return;
        const size_t flat = flat_index(layer_idx, expert_idx);
        h_slot_table_[flat] = slot_val;
        if (!use_cuda_device_ && d_slot_table_) {
            d_slot_table_[flat] = slot_val;
        }
    }

    void set_host_slot_entry_tracked(uint32_t layer_idx, uint32_t expert_idx, int32_t slot_val) {
        if (!h_slot_table_ || !valid_coords(layer_idx, expert_idx)) return;
        const size_t flat = flat_index(layer_idx, expert_idx);
        h_slot_table_[flat] = slot_val;
        if (!use_cuda_device_ && d_slot_table_) {
            d_slot_table_[flat] = slot_val;
        } else if (use_cuda_device_) {
            if (scratch_dirty_flat_.size() < scratch_dirty_flat_.capacity()) {
                scratch_dirty_flat_.push_back(flat);
            }
        }
    }

    void guard_eviction_against_compute_stream(SparkStrataStream compute_stream) noexcept {
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_ && !eviction_guard_issued_ && compute_done_event_ && dma_stream_) {
            (void)cudaEventRecord(compute_done_event_, compute_stream);
            (void)cudaStreamWaitEvent(dma_stream_, compute_done_event_, 0u);
            eviction_guard_issued_ = true;
        }
#else
        (void)compute_stream;
#endif
    }

    /* Admit into `d_slot_pool` via `BeStrataPolicy` while keeping W-TinyLFU scan resistance intact:
     * if W-TinyLFU rejects a 1-hit cold scan, stream it through the weakest unlocked PROBATION slot
     * so hot PROTECTED working sets are NEVER evicted by cold tail misses! */
    int32_t admit_gpu_slot_preserving_protected(
        uint32_t layer_idx, uint32_t expert_idx, const BeStrataExpertDesc& desc, bool* out_evicted = nullptr
    ) {
        if (out_evicted) *out_evicted = false;
        BeStrataAdmitResult adm = evict_policy_.decide_admission(
            layer_idx, expert_idx, desc.total_bytes, desc.effective_load_cost_us(), false, false
        );
        if (adm.admitted && adm.slot_idx >= 0) {
            if (adm.evicted) {
                if (out_evicted) *out_evicted = true;
                handle_evicted(adm);
            }
            return adm.slot_idx;
        }

        /* W-TinyLFU rejected from evicting hotter residents: protect PROTECTED slots if any
         * unlocked PROBATION slot is available to stream this cold expert! */
        telemetry_.rejections++;
        const int32_t prob_vic = evict_policy_.global_shared_pool
            ? evict_policy_.peek_victim_in(BeStrataSegment::PROBATION)
            : evict_policy_.find_partition_victim(layer_idx, BeStrataSegment::PROBATION);

        scratch_temp_prot_locks_.clear();
        if (prob_vic != BE_STRATA_SLOT_MISS) {
            for (uint32_t s = 0u; s < num_vram_slots_; ++s) {
                if (evict_policy_.slots[s].occupied &&
                    evict_policy_.slots[s].segment == BeStrataSegment::PROTECTED &&
                    !evict_policy_.slots[s].batch_locked) {
                    evict_policy_.slots[s].batch_locked = true;
                    scratch_temp_prot_locks_.push_back(s);
                }
            }
        }

        BeStrataAdmitResult forced = evict_policy_.decide_admission(
            layer_idx, expert_idx, desc.total_bytes, desc.effective_load_cost_us(), true, true
        );

        for (uint32_t s : scratch_temp_prot_locks_) {
            evict_policy_.slots[s].batch_locked = false;
        }
        scratch_temp_prot_locks_.clear();

        if (!forced.admitted || forced.slot_idx < 0) return BE_STRATA_SLOT_MISS;
        if (forced.evicted) {
            if (out_evicted) *out_evicted = true;
            handle_evicted(forced);
        }
        return forced.slot_idx;
    }

    void wait_staging_slot_dma_done(uint32_t sidx) {
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            bool need_wait = false;
            {
                std::lock_guard<std::mutex> lk(worker_mu_);
                need_wait = (staging_slots_[sidx].state == StagingState::DMA_IN_FLIGHT);
            }
            if (need_wait && staging_slots_[sidx].dma_event) {
                (void)cudaEventSynchronize(staging_slots_[sidx].dma_event);
            }
        }
#endif
        set_staging_state(sidx, StagingState::FREE);
    }

    void reclaim_completed_dma_slots() {
#if BE_STRATA_GPU_HAS_CUDA
        if (!use_cuda_device_) return;
        std::lock_guard<std::mutex> lk(worker_mu_);
        for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
            if (staging_slots_[s].state == StagingState::DMA_IN_FLIGHT) {
                if (!staging_slots_[s].dma_event ||
                    cudaEventQuery(staging_slots_[s].dma_event) == cudaSuccess) {
                    staging_slots_[s].state = StagingState::FREE;
                }
            }
        }
#endif
    }

    void copy_staging_to_gpu_slot(uint32_t staging_idx, uint32_t gpu_slot, uint32_t copy_bytes) {
        const uint8_t* src = staging_slot_ptr(staging_idx);
        uint8_t*       dst = d_slot_pool_ + static_cast<size_t>(gpu_slot) * slot_stride_bytes_;
        telemetry_.h2d_transfers++;
        telemetry_.h2d_bytes += copy_bytes;

#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            (void)cudaMemcpyAsync(dst, src, copy_bytes, cudaMemcpyHostToDevice, dma_stream_);
            if (staging_slots_[staging_idx].dma_event) {
                (void)cudaEventRecord(staging_slots_[staging_idx].dma_event, dma_stream_);
            }
            set_staging_state(staging_idx, StagingState::DMA_IN_FLIGHT);
            return;
        }
#endif
        std::memcpy(dst, src, copy_bytes);
        set_staging_state(staging_idx, StagingState::FREE);
    }

    void sync_full_slot_table_and_handoff(SparkStrataStream compute_stream) {
        const size_t table_bytes = static_cast<size_t>(num_layers_) * experts_per_layer_ * sizeof(int32_t);
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            (void)cudaMemcpyAsync(d_slot_table_, h_slot_table_, table_bytes,
                                  cudaMemcpyHostToDevice, dma_stream_);
            (void)cudaEventRecord(dma_layer_event_, dma_stream_);
            (void)cudaStreamWaitEvent(compute_stream, dma_layer_event_, 0u);
            return;
        }
#endif
        (void)compute_stream;
        if (d_slot_table_ && h_slot_table_) {
            std::memcpy(d_slot_table_, h_slot_table_, table_bytes);
        }
    }

    void upload_active_ptrs_and_handoff(size_t n_mk, SparkStrataStream compute_stream) {
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            if (!scratch_dirty_flat_.empty()) {
                if (scratch_dirty_flat_.size() <= 16u) {
                    for (size_t flat : scratch_dirty_flat_) {
                        (void)cudaMemcpyAsync(d_slot_table_ + flat, h_slot_table_ + flat,
                                              sizeof(int32_t), cudaMemcpyHostToDevice, dma_stream_);
                    }
                } else {
                    size_t mn = scratch_dirty_flat_[0];
                    size_t mx = scratch_dirty_flat_[0];
                    for (size_t flat : scratch_dirty_flat_) {
                        if (flat < mn) mn = flat;
                        if (flat > mx) mx = flat;
                    }
                    (void)cudaMemcpyAsync(d_slot_table_ + mn, h_slot_table_ + mn,
                                          (mx - mn + 1u) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, dma_stream_);
                }
                scratch_dirty_flat_.clear();
            }
            (void)cudaMemcpyAsync(d_active_ptrs_, h_active_ptrs_,
                                  n_mk * sizeof(const uint8_t*), cudaMemcpyHostToDevice, dma_stream_);
            (void)cudaMemcpyAsync(d_active_slots_, h_active_slots_,
                                  n_mk * sizeof(int32_t), cudaMemcpyHostToDevice, dma_stream_);
            (void)cudaEventRecord(dma_layer_event_, dma_stream_);
            (void)cudaStreamWaitEvent(compute_stream, dma_layer_event_, 0u);
            return;
        }
#endif
        (void)compute_stream;
        std::memcpy(d_active_ptrs_,  h_active_ptrs_,  n_mk * sizeof(const uint8_t*));
        std::memcpy(d_active_slots_, h_active_slots_, n_mk * sizeof(int32_t));
    }

    int dispatch_gemv_verify(
        const uint8_t* const* active_ptrs,
        const float*          x_in,
        const float*          topk_weights,
        float*                out_buf,
        uint32_t              M,
        uint32_t              top_k,
        uint32_t              N,
        uint32_t              K,
        SparkStrataVerifyMode mode,
        uint32_t              weight_offset,
        uint32_t              weight_row_bytes,
        uint32_t              scale_offset,
        uint32_t              scale_stride_elems,
        SparkStrataStream     compute_stream
    ) noexcept {
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            const cudaError_t err = launch_strata_slot_gemv_verify(
                active_ptrs, x_in, topk_weights, out_buf,
                M, top_k, N, K, mode,
                weight_offset, weight_row_bytes, scale_offset, scale_stride_elems,
                compute_stream, cfg_.enable_pdl);
            return (err == cudaSuccess) ? 0 : -20;
        }
#endif
        (void)compute_stream;
        strata_slot_gemv_verify_host(
            active_ptrs, x_in, topk_weights, out_buf,
            M, top_k, N, K, mode,
            weight_offset, weight_row_bytes, scale_offset, scale_stride_elems);
        return 0;
    }

    int32_t alloc_staging_slot_for_prefetch_locked(uint32_t target_layer) noexcept {
        for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
            if (staging_slots_[s].state == StagingState::FREE) return static_cast<int32_t>(s);
        }
        /* Reclaim stale past-layer READY_PREFETCH slots only (`layer_idx < target_layer`). */
        for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
            if (staging_slots_[s].state == StagingState::READY_PREFETCH &&
                staging_slots_[s].layer_idx < target_layer) {
                account_prefetch_slot_io(staging_slots_[s]);
                staging_slots_[s].state      = StagingState::FREE;
                return static_cast<int32_t>(s);
            }
        }
        return -1;
    }

    /* Claims a staging slot atomically as RESERVED_DEMAND so concurrent acquires in the same wave
     * never collide. Never waits on cudaDeviceSynchronize() — at most waits on one slot's dma_event. */
    int32_t acquire_staging_slot_blocking(uint32_t current_layer) {
        reclaim_completed_dma_slots();
        int32_t dma_wait_slot = -1;
        {
            std::unique_lock<std::mutex> lk(worker_mu_);
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (staging_slots_[s].state == StagingState::FREE) {
                    staging_slots_[s].state = StagingState::RESERVED_DEMAND;
                    return static_cast<int32_t>(s);
                }
            }
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (staging_slots_[s].state == StagingState::DMA_IN_FLIGHT) {
                    staging_slots_[s].state = StagingState::RESERVED_DEMAND;
                    dma_wait_slot = static_cast<int32_t>(s);
                    break;
                }
            }
            if (dma_wait_slot < 0) {
                for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                    if (staging_slots_[s].state == StagingState::READY_PREFETCH &&
                        staging_slots_[s].layer_idx != current_layer + 1u) {
                        account_prefetch_slot_io(staging_slots_[s]);
                        staging_slots_[s].state      = StagingState::RESERVED_DEMAND;
                        return static_cast<int32_t>(s);
                    }
                }
                for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                    if (staging_slots_[s].state == StagingState::READY_PREFETCH) {
                        account_prefetch_slot_io(staging_slots_[s]);
                        staging_slots_[s].state      = StagingState::RESERVED_DEMAND;
                        return static_cast<int32_t>(s);
                    }
                }
            }
        }
        if (dma_wait_slot >= 0) {
#if BE_STRATA_GPU_HAS_CUDA
            if (use_cuda_device_ && staging_slots_[static_cast<size_t>(dma_wait_slot)].dma_event) {
                (void)cudaEventSynchronize(staging_slots_[static_cast<size_t>(dma_wait_slot)].dma_event);
            }
#endif
            return dma_wait_slot;
        }
        /* Last resort: drain async prefetch I/O and claim first non-RESERVED_DEMAND slot. */
        drain_async_io();
        {
            std::lock_guard<std::mutex> lk(worker_mu_);
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (staging_slots_[s].state != StagingState::RESERVED_DEMAND) {
                    if (staging_slots_[s].state == StagingState::READY_PREFETCH) {
                        account_prefetch_slot_io(staging_slots_[s]);
                    }
                    staging_slots_[s].state = StagingState::RESERVED_DEMAND;
                    return static_cast<int32_t>(s);
                }
            }
        }
        return -1;
    }

    int stream_demand_misses_to_gpu(
        uint32_t          layer_idx,
        SparkStrataStream compute_stream,
        BatchLockGuard&   lease,
        uint32_t&         out_h2d_count
    ) {
        const size_t total_misses = scratch_miss_eids_.size();
        size_t mi = 0u;
        const uint32_t max_wave = std::max<uint32_t>(1u, num_staging_slots_ / 2u);

        while (mi < total_misses) {
            const uint32_t wave_n   = static_cast<uint32_t>(std::min<size_t>(max_wave, total_misses - mi));
            const uint32_t capped_n = std::min<uint32_t>(wave_n, 64u);
            uint32_t wave_stg[64];
            uint32_t actual_n = 0u;

            for (uint32_t w = 0u; w < capped_n; ++w) {
                const int32_t sid = acquire_staging_slot_blocking(layer_idx);
                if (sid < 0) {
                    for (uint32_t k = 0u; k < actual_n; ++k) set_staging_state(wave_stg[k], StagingState::FREE);
                    return -4;
                }
                wave_stg[actual_n++] = static_cast<uint32_t>(sid);
            }

            uint8_t done_uring[64] = {};
#if defined(BE_STRATA_HAS_RAW_URING)
            if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
                uint32_t queued = 0u;
                uint32_t q_widx[64];
                uint64_t q_pad[64];
                uint64_t q_len[64];
                for (uint32_t w = 0u; w < actual_n; ++w) {
                    const uint32_t eid = scratch_miss_eids_[mi + w];
                    const BeStrataExpertDesc& desc = descriptors_[flat_index(layer_idx, eid)];
                    if (desc.extent_count != 1u) continue;
                    const BeStrataDiskExtent& ext = desc.extents[0];
                    if (ext.file_idx >= shards_.size() || !shards_[ext.file_idx].direct_io) continue;
                    const BeStrataShardFile& sh = shards_[ext.file_idx];
                    const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                    const uint64_t mask  = align - 1ULL;
                    const uint64_t a_off = ext.file_offset & ~mask;
                    const uint64_t pad   = ext.file_offset - a_off;
                    const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                    const uint64_t a_len = a_end - a_off;
                    if (a_len > slot_stride_bytes_) continue;
                    if (uring_.queue_read_sqe(
                            sh.fd, a_off, static_cast<uint32_t>(a_len),
                            staging_slot_ptr(wave_stg[w]), URING_TAG_DEMAND | static_cast<uint64_t>(queued))) {
                        q_widx[queued] = w;
                        q_pad[queued]  = pad;
                        q_len[queued]  = ext.byte_length;
                        ++queued;
                    }
                }
                if (queued > 0u) {
                    if (uring_.submit_queued_sqes(queued)) {
                        telemetry_.uring_batches++;
                        uint32_t reaped = 0u;
                        while (reaped < queued) {
                            const bool ok = uring_.reap_completions(true, [&](uint64_t raw_tag, int32_t cres) {
                                const uint64_t domain = raw_tag & URING_TAG_MASK;
                                const uint64_t tag    = raw_tag & URING_IDX_MASK;
                                if (domain == URING_TAG_PREFETCH) {
                                    this->finish_uring_cqe(raw_tag, cres);
                                    return;
                                }
                                if (domain != URING_TAG_DEMAND) return;
                                ++reaped;
                                if (tag >= queued) return;
                                const uint32_t w   = q_widx[tag];
                                const uint32_t sid = wave_stg[w];
                                if (cres > 0 && static_cast<uint64_t>(cres) >= q_pad[tag] + q_len[tag]) {
                                    uint8_t* buf = staging_slot_ptr(sid);
                                    if (q_pad[tag] > 0u) {
                                        std::memmove(buf, buf + q_pad[tag], static_cast<size_t>(q_len[tag]));
                                    }
                                    done_uring[w]                  = 1u;
                                    telemetry_.nvme_read_bytes    += static_cast<uint64_t>(cres);
                                    telemetry_.nvme_logical_bytes += q_len[tag];
                                }
                            });
                            if (!ok) {
                                telemetry_.uring_enabled = false;
                                break;
                            }
                        }
                    } else {
                        telemetry_.uring_enabled = false;
                    }
                }
            }
#endif
            for (uint32_t w = 0u; w < actual_n; ++w) {
                const uint32_t eid             = scratch_miss_eids_[mi + w];
                const uint32_t sid             = wave_stg[w];
                const BeStrataExpertDesc& desc = descriptors_[flat_index(layer_idx, eid)];
                bool io_ok = (done_uring[w] != 0u);
                if (!io_ok) {
                    uint64_t reads = 0u, bytes = 0u;
                    io_ok = strata_gpu_read_expert_direct(
                        shards_, desc, staging_slot_ptr(sid), slot_stride_bytes_,
                        demand_unaligned_bounce_, sizeof(demand_unaligned_bounce_),
                        &reads, &bytes);
                    if (io_ok) {
                        telemetry_.nvme_read_bytes    += bytes;
                        telemetry_.nvme_logical_bytes += desc.total_bytes;
                    }
                }
                if (!io_ok) {
                    for (uint32_t k = w; k < actual_n; ++k) set_staging_state(wave_stg[k], StagingState::FREE);
                    return -4;
                }

                bool did_evict = false;
                const int32_t gpu_slot = admit_gpu_slot_preserving_protected(layer_idx, eid, desc, &did_evict);
                if (gpu_slot < 0) {
                    for (uint32_t k = w; k < actual_n; ++k) set_staging_state(wave_stg[k], StagingState::FREE);
                    return -5;
                }
                if (did_evict) {
                    guard_eviction_against_compute_stream(compute_stream);
                }

                copy_staging_to_gpu_slot(sid, static_cast<uint32_t>(gpu_slot), desc.total_bytes);
                out_h2d_count++;
                set_host_slot_entry_tracked(layer_idx, eid, gpu_slot);
                lease.lock(gpu_slot);
            }

            mi += actual_n;
        }
        return 0;
    }

    uint32_t enqueue_lookahead_stage(
        uint32_t        current_layer,
        uint32_t        target_layer,
        const uint32_t* direct_hints,
        uint32_t        direct_count,
        bool            is_l2
    ) {
        std::vector<uint32_t>& pred = is_l2 ? scratch_l2_pred_ : scratch_l1_pred_;
        pred.clear();

        /* 1. Direct router hints (deduplicated, 0 heap allocs). */
        if (direct_hints && direct_count > 0u) {
            for (uint32_t i = 0u; i < direct_count && pred.size() < eff_top_k_; ++i) {
                const uint32_t eid = direct_hints[i];
                if (eid >= experts_per_layer_ || scratch_pred_seen_[eid]) continue;
                scratch_pred_seen_[eid] = 1u;
                pred.push_back(eid);
            }
        }

        /* 2. Online co-activation transition predictions (`L -> L+1` or `L -> L+2`, 0 heap allocs). */
        if (pred.size() < eff_top_k_ && !scratch_unique_eids_.empty()) {
            const uint32_t want = eff_top_k_ - static_cast<uint32_t>(pred.size());
            const auto& table   = is_l2 ? lookahead_router_.transitions_l2 : lookahead_router_.transitions;
            const size_t row_base = static_cast<size_t>(current_layer) * experts_per_layer_;
            if (row_base + experts_per_layer_ <= table.size()) {
                scratch_markov_touched_.clear();
                for (uint32_t src_e : scratch_unique_eids_) {
                    if (src_e >= experts_per_layer_) continue;
                    const auto& row = table[row_base + src_e];
                    for (uint8_t k = 0u; k < row.used; ++k) {
                        const uint32_t dst_e = row.next_expert[k];
                        if (dst_e >= experts_per_layer_) continue;
                        if (scratch_markov_scores_[dst_e] == 0u) {
                            scratch_markov_touched_.push_back(dst_e);
                        }
                        scratch_markov_scores_[dst_e] += row.counts[k];
                    }
                }
                scratch_markov_ranked_.clear();
                for (uint32_t dst_e : scratch_markov_touched_) {
                    scratch_markov_ranked_.push_back({scratch_markov_scores_[dst_e], dst_e});
                    scratch_markov_scores_[dst_e] = 0u;
                }
                std::sort(scratch_markov_ranked_.begin(), scratch_markov_ranked_.end(),
                          [](const std::pair<uint32_t, uint32_t>& a,
                             const std::pair<uint32_t, uint32_t>& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
                uint32_t added = 0u;
                for (const auto& kv : scratch_markov_ranked_) {
                    if (added >= want) break;
                    const uint32_t eid = kv.second;
                    if (scratch_pred_seen_[eid]) continue;
                    scratch_pred_seen_[eid] = 1u;
                    pred.push_back(eid);
                    ++added;
                }
            }
        }

        for (uint32_t eid : pred) scratch_pred_seen_[eid] = 0u;
        if (pred.empty()) return 0u;

        reclaim_completed_dma_slots();
        uint32_t enqueued = 0u;

#if defined(BE_STRATA_HAS_RAW_URING)
        uint32_t uring_queued = 0u;
        uint32_t uring_slots[64];
#endif
        for (uint32_t eid : pred) {
            const size_t flat = flat_index(target_layer, eid);
            if (!has_descriptor_[flat] || h_slot_table_[flat] >= 0) continue;

            int32_t sidx = -1;
            {
                std::lock_guard<std::mutex> lk(worker_mu_);
                bool already_staged = false;
                for (const auto& st : staging_slots_) {
                    if ((st.state == StagingState::IN_FLIGHT_WORKER ||
                         st.state == StagingState::IN_FLIGHT_URING ||
                         st.state == StagingState::READY_PREFETCH) &&
                        st.layer_idx == target_layer && st.expert_idx == eid) {
                        already_staged = true;
                        break;
                    }
                }
                if (already_staged) continue;
                sidx = alloc_staging_slot_for_prefetch_locked(target_layer);
                if (sidx < 0) continue;
                StagingSlot& st = staging_slots_[static_cast<size_t>(sidx)];
                st.layer_idx    = target_layer;
                st.expert_idx   = eid;
                st.desc         = descriptors_[flat];
                st.reads_issued = 0u;
                st.bytes_read   = 0u;
                st.io_ok        = false;
                st.state        = StagingState::IN_FLIGHT_WORKER; /* Claim slot atomically under lock */
            }

#if defined(BE_STRATA_HAS_RAW_URING)
            StagingSlot& st                = staging_slots_[static_cast<size_t>(sidx)];
            const BeStrataExpertDesc& desc = st.desc;
            if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0 &&
                desc.extent_count == 1u && uring_queued < 64u) {
                const BeStrataDiskExtent& ext = desc.extents[0];
                if (ext.file_idx < shards_.size() && shards_[ext.file_idx].direct_io) {
                    const BeStrataShardFile& sh = shards_[ext.file_idx];
                    const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                    const uint64_t mask  = align - 1ULL;
                    const uint64_t a_off = ext.file_offset & ~mask;
                    const uint64_t pad   = ext.file_offset - a_off;
                    const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                    const uint64_t a_len = a_end - a_off;
                    if (a_len <= slot_stride_bytes_) {
                        st.head_pad     = pad;
                        st.expected_len = ext.byte_length;
                        set_staging_state(static_cast<uint32_t>(sidx), StagingState::IN_FLIGHT_URING);
                        if (uring_.queue_read_sqe(
                                sh.fd, a_off, static_cast<uint32_t>(a_len),
                                staging_slot_ptr(static_cast<uint32_t>(sidx)),
                                URING_TAG_PREFETCH | static_cast<uint64_t>(sidx))) {
                            uring_slots[uring_queued++] = static_cast<uint32_t>(sidx);
                            continue;
                        }
                        set_staging_state(static_cast<uint32_t>(sidx), StagingState::IN_FLIGHT_WORKER);
                    }
                }
            }
#endif
            start_worker_if_needed();
            {
                std::lock_guard<std::mutex> lk(worker_mu_);
                worker_push_locked(static_cast<uint32_t>(sidx));
            }
            worker_cv_.notify_one();
            ++enqueued;
        }

#if defined(BE_STRATA_HAS_RAW_URING)
        if (uring_queued > 0u) {
            if (uring_.submit_queued_sqes(uring_queued)) {
                telemetry_.uring_batches++;
                enqueued += uring_queued;
            } else {
                telemetry_.uring_enabled = false;
                start_worker_if_needed();
                for (uint32_t k = 0u; k < uring_queued; ++k) {
                    const uint32_t sidx = uring_slots[k];
                    {
                        std::lock_guard<std::mutex> lk(worker_mu_);
                        staging_slots_[sidx].state = StagingState::IN_FLIGHT_WORKER;
                        worker_push_locked(sidx);
                    }
                    worker_cv_.notify_one();
                    ++enqueued;
                }
            }
        }
#endif
        return enqueued;
    }

    bool has_staged_for_layer(uint32_t layer_idx) {
        std::lock_guard<std::mutex> lk(worker_mu_);
        for (const auto& st : staging_slots_) {
            if ((st.state == StagingState::IN_FLIGHT_WORKER ||
                 st.state == StagingState::IN_FLIGHT_URING ||
                 st.state == StagingState::READY_PREFETCH) &&
                st.layer_idx == layer_idx) {
                return true;
            }
        }
        return false;
    }

    void wait_inflight_prefetches_for_layer(uint32_t layer_idx) {
#if defined(BE_STRATA_HAS_RAW_URING)
        if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
            while (true) {
                bool pending = false;
                for (const auto& st : staging_slots_) {
                    if (st.state == StagingState::IN_FLIGHT_URING && st.layer_idx == layer_idx) {
                        pending = true;
                        break;
                    }
                }
                if (!pending) break;
                if (uring_.inflight_ops == 0u) {
                    (void)uring_.reap_completions(false, [this](uint64_t tag, int32_t res) {
                        this->finish_uring_cqe(tag, res);
                    });
                    std::lock_guard<std::mutex> lk(worker_mu_);
                    for (auto& st : staging_slots_) {
                        if (st.state == StagingState::IN_FLIGHT_URING && st.layer_idx == layer_idx) {
                            st.io_ok = false;
                            st.state = StagingState::FREE;
                        }
                    }
                    break;
                }
                const bool ok = uring_.reap_completions(true, [this](uint64_t tag, int32_t res) {
                    this->finish_uring_cqe(tag, res);
                });
                if (!ok) {
                    telemetry_.uring_enabled = false;
                    std::lock_guard<std::mutex> lk(worker_mu_);
                    for (auto& st : staging_slots_) {
                        if (st.state == StagingState::IN_FLIGHT_URING) st.state = StagingState::FREE;
                    }
                    break;
                }
            }
        }
#endif
        if (worker_started_) {
            std::unique_lock<std::mutex> lk(worker_mu_);
            done_cv_.wait(lk, [this, layer_idx]() {
                for (const auto& st : staging_slots_) {
                    if (st.state == StagingState::IN_FLIGHT_WORKER && st.layer_idx == layer_idx) {
                        return false;
                    }
                }
                return true;
            });
        }
    }

    static constexpr uint64_t URING_TAG_MASK     = (3ULL << 62u);
    static constexpr uint64_t URING_IDX_MASK     = 0xFFFFFFFFULL;
    static constexpr uint64_t URING_TAG_PREFETCH = (1ULL << 62u);
    static constexpr uint64_t URING_TAG_DEMAND   = (2ULL << 62u);
    static constexpr uint64_t URING_TAG_WARM     = (3ULL << 62u);

#if defined(BE_STRATA_HAS_RAW_URING)
    void finish_uring_cqe(uint64_t raw_tag, int32_t res) noexcept {
        if ((raw_tag & URING_TAG_MASK) != URING_TAG_PREFETCH) return;
        const uint64_t tag = raw_tag & URING_IDX_MASK;
        if (tag >= staging_slots_.size()) return;
        StagingSlot& st = staging_slots_[static_cast<size_t>(tag)];
        if (st.state != StagingState::IN_FLIGHT_URING) return;
        uint8_t* buf = staging_slot_ptr(static_cast<uint32_t>(tag));
        if (res > 0 && static_cast<uint64_t>(res) >= st.head_pad + st.expected_len) {
            if (st.head_pad > 0u) {
                std::memmove(buf, buf + st.head_pad, static_cast<size_t>(st.expected_len));
            }
            st.io_ok        = true;
            st.reads_issued = 1u;
            st.bytes_read   = static_cast<uint64_t>(res);
        } else {
            st.io_ok        = false;
            st.reads_issued = 1u;
            st.bytes_read   = (res > 0) ? static_cast<uint64_t>(res) : 0u;
        }
        st.state = StagingState::READY_PREFETCH;
    }
#endif

    bool grow_active_ptr_buffers(size_t new_cap) {
        if (new_cap <= active_ptr_cap_) return true;
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            if (dma_stream_) (void)cudaStreamSynchronize(dma_stream_);
            if (d_active_ptrs_)  { (void)cudaFree(d_active_ptrs_);      d_active_ptrs_  = nullptr; }
            if (h_active_ptrs_)  { (void)cudaFreeHost(h_active_ptrs_);  h_active_ptrs_  = nullptr; }
            if (d_active_slots_) { (void)cudaFree(d_active_slots_);     d_active_slots_ = nullptr; }
            if (h_active_slots_) { (void)cudaFreeHost(h_active_slots_); h_active_slots_ = nullptr; }
            if (cudaMalloc(&d_active_ptrs_, new_cap * sizeof(const uint8_t*)) != cudaSuccess ||
                cudaHostAlloc(&h_active_ptrs_, new_cap * sizeof(const uint8_t*), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_active_slots_, new_cap * sizeof(int32_t)) != cudaSuccess ||
                cudaHostAlloc(&h_active_slots_, new_cap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                active_ptr_cap_ = 0u;
                return false;
            }
            active_ptr_cap_ = new_cap;
            return true;
        }
#endif
        if (h_active_ptrs_)  be_strata_free_prefaulted(h_active_ptrs_,  h_active_ptrs_mapped_);
        if (d_active_ptrs_)  be_strata_free_prefaulted(d_active_ptrs_,  d_active_ptrs_mapped_);
        if (h_active_slots_) be_strata_free_prefaulted(h_active_slots_, h_active_slots_mapped_);
        if (d_active_slots_) be_strata_free_prefaulted(d_active_slots_, d_active_slots_mapped_);
        h_active_ptrs_  = static_cast<const uint8_t**>(be_strata_alloc_prefaulted(new_cap * sizeof(const uint8_t*), &h_active_ptrs_mapped_));
        d_active_ptrs_  = static_cast<const uint8_t**>(be_strata_alloc_prefaulted(new_cap * sizeof(const uint8_t*), &d_active_ptrs_mapped_));
        h_active_slots_ = static_cast<int32_t*>(be_strata_alloc_prefaulted(new_cap * sizeof(int32_t), &h_active_slots_mapped_));
        d_active_slots_ = static_cast<int32_t*>(be_strata_alloc_prefaulted(new_cap * sizeof(int32_t), &d_active_slots_mapped_));
        if (!h_active_ptrs_ || !d_active_ptrs_ || !h_active_slots_ || !d_active_slots_) {
            active_ptr_cap_ = 0u;
            return false;
        }
        active_ptr_cap_ = new_cap;
        return true;
    }

    void start_worker_if_needed() {
        if (!async_worker_enabled_ || worker_started_ || num_staging_slots_ == 0u) return;
        worker_stop_    = false;
        worker_started_ = true;
        worker_thread_  = std::thread([this]() { this->worker_loop(); });
    }

    void stop_worker() {
        if (!worker_started_) return;
        {
            std::lock_guard<std::mutex> lk(worker_mu_);
            worker_stop_ = true;
        }
        worker_cv_.notify_all();
        if (worker_thread_.joinable()) worker_thread_.join();
        worker_started_ = false;
        worker_stop_    = false;
        wq_head_ = wq_tail_ = wq_count_ = 0u;
    }

    void worker_push_locked(uint32_t sidx) noexcept {
        if (worker_ring_.empty() || wq_count_ >= worker_ring_.size()) return;
        worker_ring_[wq_tail_] = sidx;
        wq_tail_ = (wq_tail_ + 1u) % static_cast<uint32_t>(worker_ring_.size());
        ++wq_count_;
    }

    void worker_loop() {
        while (true) {
            uint32_t sidx = 0u;
            {
                std::unique_lock<std::mutex> lk(worker_mu_);
                worker_cv_.wait(lk, [this]() { return worker_stop_ || wq_count_ > 0u; });
                if (worker_stop_ && wq_count_ == 0u) return;
                sidx     = worker_ring_[wq_head_];
                wq_head_ = (wq_head_ + 1u) % static_cast<uint32_t>(worker_ring_.size());
                --wq_count_;
            }

            StagingSlot& slot = staging_slots_[sidx];
            uint64_t reads = 0u, bytes = 0u;
            const bool ok = strata_gpu_read_expert_direct(
                shards_, slot.desc, staging_slot_ptr(sidx), slot_stride_bytes_,
                worker_unaligned_bounce_, sizeof(worker_unaligned_bounce_),
                &reads, &bytes);

            {
                std::lock_guard<std::mutex> lk(worker_mu_);
                slot.io_ok        = ok;
                slot.reads_issued = reads;
                slot.bytes_read   = bytes;
                slot.state        = StagingState::READY_PREFETCH;
            }
            done_cv_.notify_all();
        }
    }

    SparkStrataGpuConfig                  cfg_{};
    uint32_t                              num_layers_          = 0u;
    uint32_t                              experts_per_layer_   = 0u;
    uint32_t                              eff_top_k_           = 1u;
    uint32_t                              num_vram_slots_      = 0u;
    uint32_t                              num_staging_slots_   = 0u;
    uint32_t                              slot_stride_bytes_   = BE_STRATA_PAGE_ALIGN;
    bool                                  use_cuda_device_      = false;
    double                                init_cached_mb_       = 0.0;
    double                                init_shard_cached_mb_ = 0.0;

    BeStrataBudgetPlan                    budget_plan_{};
    BeStrataPolicy                        evict_policy_{};
    BeStrataLookaheadRouter               lookahead_router_{};
    SparkStrataGpuTelemetry               telemetry_{};

    std::vector<BeStrataShardFile>        shards_;
    std::vector<BeStrataExpertDesc>       descriptors_;
    std::vector<SparkStrataExpertLayout>  layouts_;
    std::vector<uint8_t>                  has_descriptor_;

    /* Contiguous GPU pool, GPU/host residency tables, pinned DMA staging ring, active ptrs. */
    uint8_t*                              d_slot_pool_           = nullptr;
    size_t                                d_slot_pool_mapped_    = 0u;
    int32_t*                              h_slot_table_          = nullptr;
    size_t                                h_slot_table_mapped_   = 0u;
    int32_t*                              d_slot_table_          = nullptr;
    size_t                                d_slot_table_mapped_   = 0u;
    uint8_t*                              h_dma_staging_         = nullptr;
    size_t                                h_dma_staging_mapped_  = 0u;
    size_t                                h_dma_staging_bytes_   = 0u;
    const uint8_t**                       h_active_ptrs_         = nullptr;
    size_t                                h_active_ptrs_mapped_  = 0u;
    const uint8_t**                       d_active_ptrs_         = nullptr;
    size_t                                d_active_ptrs_mapped_  = 0u;
    int32_t*                              h_active_slots_        = nullptr;
    size_t                                h_active_slots_mapped_ = 0u;
    int32_t*                              d_active_slots_        = nullptr;
    size_t                                d_active_slots_mapped_ = 0u;
    size_t                                active_ptr_cap_        = 0u;

    std::vector<StagingSlot>              staging_slots_;
    alignas(4096) uint8_t                 demand_unaligned_bounce_[16384] = {};
    alignas(4096) uint8_t                 worker_unaligned_bounce_[16384] = {};

#if BE_STRATA_GPU_HAS_CUDA
    cudaStream_t                          dma_stream_            = nullptr;
    cudaEvent_t                           dma_layer_event_       = nullptr;
    cudaEvent_t                           compute_done_event_    = nullptr;
#endif
    bool                                  eviction_guard_issued_ = false;

#if defined(BE_STRATA_HAS_RAW_URING)
    BeStrataUringCtx                      uring_{};
#endif

    /* Async pread worker for macOS / non-uring / multi-extent fallback. */
    bool                                  async_worker_enabled_  = true;
    bool                                  worker_started_        = false;
    bool                                  worker_stop_           = false;
    std::mutex                            worker_mu_;
    std::condition_variable               worker_cv_;
    std::condition_variable               done_cv_;
    std::vector<uint32_t>                 worker_ring_;
    uint32_t                              wq_head_               = 0u;
    uint32_t                              wq_tail_               = 0u;
    uint32_t                              wq_count_              = 0u;
    std::thread                           worker_thread_;

    /* Pre-allocated zero-heap-alloc hot-path scratch buffers. */
    std::vector<uint32_t>                 scratch_unique_eids_;
    std::vector<uint8_t>                  scratch_unique_seen_;
    std::vector<uint8_t>                  scratch_promoted_pf_;
    std::vector<uint32_t>                 scratch_ready_stg_;
    std::vector<uint32_t>                 scratch_miss_eids_;
    std::vector<uint32_t>                 scratch_locked_slots_;
    std::vector<uint32_t>                 scratch_temp_prot_locks_;
    std::vector<uint32_t>                 scratch_l1_pred_;
    std::vector<uint32_t>                 scratch_l2_pred_;
    std::vector<uint8_t>                  scratch_pred_seen_;
    std::vector<uint32_t>                 scratch_markov_scores_;
    std::vector<uint32_t>                 scratch_markov_touched_;
    std::vector<std::pair<uint32_t, uint32_t>> scratch_markov_ranked_;
    std::vector<size_t>                   scratch_dirty_flat_;
};

} /* namespace bloodengine::spark::strata_gpu */
