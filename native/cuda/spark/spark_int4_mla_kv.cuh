/*
 * spark_int4_mla_kv.cuh — Zero-Spill Blackwell GB10 (sm_121a) WHT-Rotated + In-Register
 *                         MSE-Scaled INT4 MLA KV Cache & Pipelined `prmt.b32` MLA Attention.
 *
 * Components (`namespace bloodengine::spark::int4_mla_kv`):
 *   A. Compact 16B-Aligned MLA INT4 KV Row Format (`MlaInt4CkvRow`, `MlaInt8KpeRow`):
 *        - Compressed latent `c_kv` (512 dims): 256 B packed signed INT4 nibbles (offset-8,
 *          `q in [-8, +7]`, 2 nibbles/byte) + 32 B BF16 per-32-dim scales (16 groups)
 *          = 288 B/token vs 544 B/token FP8 (1.89x c_kv KV RAM reduction).
 *        - RoPE key `k_pe` (64 dims): lossless BF16 (128 B/token, default) or optional
 *          high-precision symmetric INT8 per-32 (80 B/token, 2 BF16 scales).
 *   B. Fused Orthogonal WHT (`H_64` / `H_128`) + Warp-Cooperative In-Register MSE-Scaled
 *      INT4 KV Scatter Kernel (`k_mla_wht_mse_int4_kv_write`):
 *        - Zero standalone Hadamard launches, zero shared memory, zero register spills.
 *        - Scale-normalized 6-point MSE grid search (`{0.70, 0.78, 0.85, 0.90, 0.95, 1.00}
 *          * absmax / 7.0f`) per 32-element group via 8-lane `__shfl_xor_sync` butterflies;
 *          immune to BOS spikes up to 1e35 and subnormal underflow.
 *        - Arbitrary paged KV / VMM slab table addressing (`page_table`, `page_size`) and
 *          `M = 1..2048` rows (plus CUDA-graph device `d_start_pos` and explicit `slot_ids`).
 *   C. Pipelined `sm_121a` `prmt.b32` + `fmaf` INT4 MLA Split-KV Decode/Verify Attention
 *      (`k_mla_int4_splitkv_part` + `k_mla_int4_splitkv_merge`):
 *        - Supports dense causal KV (`0..q_pos`), token-level sparse top-K, and block-level
 *          sparse top-K (`c2` block-sparse with optional causal tail) + paged KV / VMM slabs.
 *        - Fuses orthogonal `H_64` / `H_128` WHT onto `q_nope` ONCE in registers before the
 *          KV loop and applies inverse WHT onto `o_nope` ONCE in `k_mla_int4_splitkv_merge`.
 *        - Non-volatile 128-bit streaming prefetch (`load_u4_l1_noalloc`) + zero-I2F
 *          `prmt.b32` IEEE-754 magic-bias nibble unpack + FP32 `fmaf` accumulation.
 *        - ZERO `__half`/`__half2`, ZERO `--use_fast_math`, strict single-exit PDL
 *          (`BE_PDL_ENTRY()` / `BE_PDL_TAIL()`), 0 spills, 0 stack, and strict Law-7
 *          0-ULP bit-exact parity across `M = 1` vs `M = 2..16`.
 *   D. Dual Host+CUDA Mathematical Reference Helpers (compiles cleanly under both
 *      macOS/Linux `clang++ -std=c++17 -Wall -Wextra -Werror` and Linux
 *      `nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 -Werror=all-warnings`).
 *
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define BE_MLA_INT4_HAS_CUDA 1
#define BE_MLA_HD __host__ __device__ __forceinline__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if defined(__has_include)
#if __has_include("be_quant_math.cuh")
#include "be_quant_math.cuh"
#else
#include "../common/be_quant_math.cuh"
#endif
#else
#include "../common/be_quant_math.cuh"
#endif
#else
#define BE_MLA_INT4_HAS_CUDA 0
#define BE_MLA_HD inline
#endif

namespace bloodengine::spark::int4_mla_kv {

/* ============================================================================
 * 0. Architectural Constants & 16-Byte Aligned KV Layouts
 * ============================================================================ */

inline constexpr uint32_t kMlaKvLoraRank     = 512u;
inline constexpr uint32_t kMlaQkRopeDim      = 64u;
inline constexpr uint32_t kMlaGroupSize      = 32u;
inline constexpr uint32_t kMlaNumGroups      = kMlaKvLoraRank / kMlaGroupSize; /* 16 */
inline constexpr uint32_t kMlaPayloadWords   = kMlaKvLoraRank / 8u;            /* 64 x u32 = 256 B */
inline constexpr uint32_t kMlaPayloadBytes   = kMlaPayloadWords * 4u;          /* 256 B */
inline constexpr uint32_t kMlaScaleBytes     = kMlaNumGroups * 2u;             /* 32 B (16 x BF16) */
inline constexpr uint32_t kMlaCkvRowBytes    = kMlaPayloadBytes + kMlaScaleBytes; /* 288 B */
inline constexpr uint32_t kMlaFp8CkvRowBytes = kMlaKvLoraRank + kMlaScaleBytes;   /* 544 B */
inline constexpr uint32_t kMlaMaxSplits      = 32u;
inline constexpr uint32_t kMlaMseGridCount   = 6u;

inline constexpr float kMlaMseGrid[kMlaMseGridCount] = {
    0.70f, 0.78f, 0.85f, 0.90f, 0.95f, 1.00f
};

inline constexpr uint32_t kMlaInt4MagicBits  = 0x4B000000u; /* (float)8388608.0f = 2^23 */
inline constexpr float    kMlaInt4MagicSub   = 8388616.0f;  /* 2^23 + 8.0f: maps [0..15] -> [-8..+7] */
inline constexpr float    kMlaInvSqrt64      = 0.125f;
inline constexpr float    kMlaInvSqrt128     = 0.08838834764831845f;

enum class MlaWhtBlockSize : uint32_t {
    H64  = 64u,
    H128 = 128u
};

enum class MlaKpeFormat : uint32_t {
    BF16 = 0u, /* Lossless BF16: 64 x 2 B = 128 B/token (8 x uint4) */
    INT8 = 1u  /* High-precision symmetric INT8 per-32: 64 B + 4 B scales + 12 B pad = 80 B/token */
};

/* 288-byte packed WHT-rotated MSE-INT4 c_kv record (18 x uint4, 16-byte aligned).
 * Nibble layout: byte b holds dim (2*b) in [3:0] and dim (2*b+1) in [7:4],
 * encoded as offset-8 unsigned nibble u4 = q + 8 in [0..15] for signed q in [-8..+7]. */
struct alignas(16) MlaInt4CkvRow {
    uint32_t q4[kMlaPayloadWords];  /* 256 B: 512 packed signed INT4 nibbles */
    uint16_t scales[kMlaNumGroups]; /*  32 B: 16 IEEE BF16 per-32-element scales */
};
static_assert(sizeof(MlaInt4CkvRow) == kMlaCkvRowBytes,
              "MlaInt4CkvRow must be exactly 288 bytes (256 B payload + 32 B BF16 scales)");
static_assert(alignof(MlaInt4CkvRow) == 16u,
              "MlaInt4CkvRow must be 16-byte aligned for uint4 streaming");

/* 80-byte high-precision symmetric INT8 RoPE key record (5 x uint4, 16-byte aligned). */
struct alignas(16) MlaInt8KpeRow {
    int8_t   q8[kMlaQkRopeDim]; /* 64 B: 2 groups of 32 symmetric INT8 values in [-127, +127] */
    uint16_t scales[2];         /*  4 B: 2 IEEE BF16 scales (absmax / 127.0f) */
    uint16_t pad[6];            /* 12 B: 16-byte alignment padding */
};
static_assert(sizeof(MlaInt8KpeRow) == 80u, "MlaInt8KpeRow must be exactly 80 bytes");
static_assert(alignof(MlaInt8KpeRow) == 16u, "MlaInt8KpeRow must be 16-byte aligned");

/* ============================================================================
 * 1. Exact Host+Device Bit Conversion & `prmt.b32` INT4 Unpack Primitives
 * ============================================================================ */

BE_MLA_HD uint32_t mla_f32_to_u32(float v) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
#endif
}

BE_MLA_HD float mla_u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(float));
    return v;
#endif
}

/* Exact IEEE-754 FP32 -> BF16 round-to-nearest-even (preserves quiet NaN and Inf carry). */
BE_MLA_HD uint16_t mla_f32_to_bf16_bits_rn(float v) {
    const uint32_t x = mla_f32_to_u32(v);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16u) | 0x0040u);
    }
    const uint32_t hi = x >> 16u;
    const uint32_t lo = x & 0xFFFFu;
    const uint32_t round_up = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(hi + round_up);
}

BE_MLA_HD float mla_bf16_bits_to_f32(uint16_t bits) {
    return mla_u32_to_f32(static_cast<uint32_t>(bits) << 16u);
}

BE_MLA_HD int32_t mla_f32_to_i32_rn(float v) {
#if defined(__CUDA_ARCH__)
    return __float2int_rn(v);
#else
    return static_cast<int32_t>(std::nearbyintf(v));
#endif
}

BE_MLA_HD float mla_fmaf(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

BE_MLA_HD float mla_fmaxf(float a, float b) {
#if defined(__CUDA_ARCH__)
    return fmaxf(a, b);
#else
    return std::fmaxf(a, b);
#endif
}

BE_MLA_HD float mla_fminf(float a, float b) {
#if defined(__CUDA_ARCH__)
    return fminf(a, b);
#else
    return std::fminf(a, b);
#endif
}

BE_MLA_HD float mla_fabsf(float a) {
#if defined(__CUDA_ARCH__)
    return fabsf(a);
#else
    return std::fabs(a);
#endif
}

BE_MLA_HD bool mla_isfinite(float a) {
#if defined(__CUDA_ARCH__)
    return isfinite(a);
#else
    return std::isfinite(a);
#endif
}

/* Hardware PTX `prmt.b32` (default byte-permute mode) with bit-exact host C++ model. */
BE_MLA_HD uint32_t mla_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
#else
    uint32_t out = 0u;
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        const uint32_t code = (sel >> (lane * 4u)) & 0xFu;
        const uint32_t idx  = code & 7u;
        const uint32_t src  = (idx < 4u) ? a : b;
        uint32_t byte_val   = (src >> ((idx & 3u) * 8u)) & 0xFFu;
        if ((code & 8u) != 0u) {
            byte_val = ((byte_val & 0x80u) != 0u) ? 0xFFu : 0x00u;
        }
        out |= (byte_val << (lane * 8u));
    }
    return out;
#endif
}

/* Zero-I2F, zero-FP16 `prmt.b32` unpack of 4 offset-8 nibbles (h16) -> 4 exact FP32 values in [-8, +7]. */
BE_MLA_HD void mla_prmt_unpack_h16_to_f32x4(
    uint16_t h16, float& f0, float& f1, float& f2, float& f3)
{
    const uint32_t ev = static_cast<uint32_t>(h16) & 0x0F0Fu;
    const uint32_t od = (static_cast<uint32_t>(h16) >> 4u) & 0x0F0Fu;
    f0 = mla_u32_to_f32(mla_prmt_b32(ev, kMlaInt4MagicBits, 0x7440u)) - kMlaInt4MagicSub;
    f1 = mla_u32_to_f32(mla_prmt_b32(od, kMlaInt4MagicBits, 0x7440u)) - kMlaInt4MagicSub;
    f2 = mla_u32_to_f32(mla_prmt_b32(ev, kMlaInt4MagicBits, 0x7441u)) - kMlaInt4MagicSub;
    f3 = mla_u32_to_f32(mla_prmt_b32(od, kMlaInt4MagicBits, 0x7441u)) - kMlaInt4MagicSub;
}

/* Dual-row `prmt.b32` unpack: 8 offset-8 nibbles in one uint32_t (lo16 = row A, hi16 = row B)
 * -> exact FP32 [-8, +7] using all 4 byte-select lanes (0x7440..0x7443) in 2 mask ops + 8 PRMTs. */
BE_MLA_HD void mla_prmt_unpack_u32_to_f32x8(
    uint32_t h01,
    float& a0, float& a1, float& a2, float& a3,
    float& b0, float& b1, float& b2, float& b3)
{
    const uint32_t ev = h01 & 0x0F0F0F0Fu;
    const uint32_t od = (h01 >> 4u) & 0x0F0F0F0Fu;
    a0 = mla_u32_to_f32(mla_prmt_b32(ev, kMlaInt4MagicBits, 0x7440u)) - kMlaInt4MagicSub;
    a1 = mla_u32_to_f32(mla_prmt_b32(od, kMlaInt4MagicBits, 0x7440u)) - kMlaInt4MagicSub;
    a2 = mla_u32_to_f32(mla_prmt_b32(ev, kMlaInt4MagicBits, 0x7441u)) - kMlaInt4MagicSub;
    a3 = mla_u32_to_f32(mla_prmt_b32(od, kMlaInt4MagicBits, 0x7441u)) - kMlaInt4MagicSub;
    b0 = mla_u32_to_f32(mla_prmt_b32(ev, kMlaInt4MagicBits, 0x7442u)) - kMlaInt4MagicSub;
    b1 = mla_u32_to_f32(mla_prmt_b32(od, kMlaInt4MagicBits, 0x7442u)) - kMlaInt4MagicSub;
    b2 = mla_u32_to_f32(mla_prmt_b32(ev, kMlaInt4MagicBits, 0x7443u)) - kMlaInt4MagicSub;
    b3 = mla_u32_to_f32(mla_prmt_b32(od, kMlaInt4MagicBits, 0x7443u)) - kMlaInt4MagicSub;
}

BE_MLA_HD uint32_t mla_compute_pow2_shift(uint32_t page_size) {
    if (page_size < 2u || (page_size & (page_size - 1u)) != 0u) {
        return 0u;
    }
    uint32_t sh = 0u;
    while ((1u << sh) < page_size) {
        ++sh;
    }
    return sh;
}

BE_MLA_HD uint32_t mla_resolve_phys_slot_host_or_dev(
    uint32_t tok,
    const int32_t* page_table,
    uint32_t page_size,
    uint32_t page_shift)
{
    if (page_table == nullptr) {
        return tok;
    }
    uint32_t pg  = 0u;
    uint32_t off = 0u;
    if (page_shift != 0u) {
        pg  = tok >> page_shift;
        off = tok & (page_size - 1u);
    } else if (page_size == 1u) {
        pg  = tok;
        off = 0u;
    } else {
        pg  = tok / page_size;
        off = tok - pg * page_size;
    }
#if defined(__CUDA_ARCH__)
    const uint32_t phys_pg = static_cast<uint32_t>(__ldg(&page_table[pg]));
#else
    const uint32_t phys_pg = static_cast<uint32_t>(page_table[pg]);
#endif
    return (page_shift != 0u) ? ((phys_pg << page_shift) | off)
                              : (phys_pg * page_size + off);
}

/* ============================================================================
 * 2. Scratch Sizing Helper
 * ============================================================================ */

struct MlaSplitKvScratchLayout {
    size_t split_o_floats;
    size_t split_m_floats;
    size_t split_l_floats;
};

inline MlaSplitKvScratchLayout mla_int4_splitkv_scratch_layout(
    uint32_t M, uint32_t H_loc, uint32_t n_splits)
{
    const size_t mhs = static_cast<size_t>(M) * H_loc * n_splits;
    return MlaSplitKvScratchLayout{
        mhs * kMlaKvLoraRank,
        mhs,
        mhs
    };
}

/* ============================================================================
 * 3. Exact Host Mathematical Reference (WHT, MSE-INT4, FP8 E4M3, Split-KV MLA)
 * ============================================================================ */

/* Exact IEEE FP8 E4M3 (1s+4e+3m, bias=7, max=448, no Inf, 0x7F/0xFF=NaN) host encode/decode
 * for clean-room apples-to-apples SQNR / KL divergence comparisons against INT4 MLA KV. */
inline uint8_t host_f32_to_fp8_e4m3_rn(float v) {
    const uint32_t bits = mla_f32_to_u32(v);
    const uint8_t  sign = static_cast<uint8_t>((bits >> 24u) & 0x80u);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu); /* NaN */
    }
    const float av = mla_fabsf(v);
    if (av >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu); /* Saturate to +/-448.0 */
    }
    if (av == 0.0f) {
        return sign;
    }
    /* Subnormals in E4M3: e=0, value = m * 2^-9 for m in 0..7 (step 2^-9 = 1/512). */
    if (av < 0.015625f) { /* < 2^-6 */
        const float scaled = av * 512.0f;
        const uint32_t m = static_cast<uint32_t>(std::nearbyintf(scaled));
        if (m >= 8u) {
            return static_cast<uint8_t>(sign | 0x08u); /* Carry to smallest normal 2^-6 */
        }
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    /* Normal E4M3: unbiased exponent in [-6..8] -> biased e in [1..15], mantissa m in [0..7]. */
    const int32_t f32_exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
    const uint32_t f32_man = bits & 0x7FFFFFu;
    /* Round 23-bit mantissa to 3 bits (round-to-nearest-even at bit 20). */
    const uint32_t hi  = f32_man >> 20u;
    const uint32_t rem = f32_man & 0xFFFFFu;
    const uint32_t inc = (rem > 0x80000u || (rem == 0x80000u && (hi & 1u) != 0u)) ? 1u : 0u;
    uint32_t m = hi + inc;
    int32_t  e = f32_exp + 7;
    if (m >= 8u) {
        m = 0u;
        e += 1;
    }
    if (e > 15 || (e == 15 && m >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu); /* Saturate to 448.0 (0x7F is NaN) */
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3u) | static_cast<uint8_t>(m));
}

inline float host_fp8_e4m3_to_f32(uint8_t raw) {
    const float    sgn = ((raw & 0x80u) != 0u) ? -1.0f : 1.0f;
    const uint32_t e   = (static_cast<uint32_t>(raw) >> 3u) & 0xFu;
    const uint32_t m   = static_cast<uint32_t>(raw) & 0x7u;
    if (e == 15u && m == 7u) {
        return mla_u32_to_f32(0x7FC00000u); /* NaN */
    }
    if (e == 0u) {
        return sgn * (static_cast<float>(m) * (1.0f / 512.0f));
    }
    const float val = std::ldexp(1.0f + static_cast<float>(m) * 0.125f,
                                 static_cast<int>(e) - 7);
    return sgn * val;
}

/* Exact normalized Sylvester FWHT of size N in {64, 128} (orthogonal & self-inverse). */
inline void host_fwht_block_f32(float* x, uint32_t N) {
    for (uint32_t stride = 1u; stride < N; stride <<= 1u) {
        const uint32_t step = stride << 1u;
        for (uint32_t base = 0u; base < N; base += step) {
            for (uint32_t j = 0u; j < stride; ++j) {
                const float a = x[base + j];
                const float b = x[base + j + stride];
                x[base + j]          = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    const float inv_sqrt_n = (N == 64u) ? kMlaInvSqrt64 : kMlaInvSqrt128;
    for (uint32_t i = 0u; i < N; ++i) {
        x[i] *= inv_sqrt_n;
    }
}

/* Block-diagonal normalized WHT across 512 latent dims (`8 x H_64` or `4 x H_128`). */
inline void host_fwht_512_f32(float* x, MlaWhtBlockSize blk) {
    const uint32_t B = static_cast<uint32_t>(blk);
    for (uint32_t off = 0u; off < kMlaKvLoraRank; off += B) {
        host_fwht_block_f32(x + off, B);
    }
}

/* Host reference for fused WHT + MSE-scaled INT4 MLA KV scatter (bit-compatible with CUDA). */
inline void host_mla_wht_mse_int4_kv_write(
    const float*    c_kv,           /* [M, c_kv_stride] */
    const float*    k_pe,           /* nullable: [M, k_pe_stride] */
    MlaInt4CkvRow*  kv_c,           /* [num_slots] */
    uint16_t*       kv_kpe_bf16,    /* nullable when kpe_fmt == INT8: [num_slots, 64] */
    MlaInt8KpeRow*  kv_kpe_i8,      /* nullable when kpe_fmt == BF16: [num_slots] */
    const int32_t*  slot_ids,       /* nullable: [M] logical token IDs */
    const int32_t*  page_table,     /* nullable: [num_logical_pages] */
    uint32_t        M,
    uint32_t        start_pos,
    uint32_t        page_size,
    MlaWhtBlockSize wht_blk      = MlaWhtBlockSize::H128,
    MlaKpeFormat    kpe_fmt      = MlaKpeFormat::BF16,
    uint32_t        c_kv_stride  = kMlaKvLoraRank,
    uint32_t        k_pe_stride  = kMlaQkRopeDim)
{
    const uint32_t page_shift = (page_table != nullptr) ? mla_compute_pow2_shift(page_size) : 0u;
    float rot[kMlaKvLoraRank];

    for (uint32_t m = 0u; m < M; ++m) {
        const int32_t tok_i = (slot_ids != nullptr)
            ? slot_ids[m]
            : static_cast<int32_t>(start_pos + m);
        if (tok_i < 0) continue;

        const uint32_t phys_slot = mla_resolve_phys_slot_host_or_dev(
            static_cast<uint32_t>(tok_i), page_table, page_size, page_shift);

        const float* src_c = c_kv + static_cast<size_t>(m) * c_kv_stride;
        for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
            rot[d] = src_c[d];
        }
        host_fwht_512_f32(rot, wht_blk);

        MlaInt4CkvRow& dst = kv_c[phys_slot];
        for (uint32_t g = 0u; g < kMlaNumGroups; ++g) {
            const float* grp = rot + g * kMlaGroupSize;
            float amax = 0.0f;
            for (uint32_t j = 0u; j < kMlaGroupSize; ++j) {
                amax = mla_fmaxf(amax, mla_fabsf(grp[j]));
            }

            uint16_t best_sc_bits = 0u;
            int32_t  best_q[kMlaGroupSize];
            for (uint32_t j = 0u; j < kMlaGroupSize; ++j) best_q[j] = 0;

            if (amax > 1e-30f && mla_isfinite(amax)) {
                const float inv_amax = 1.0f / amax;
                float u[kMlaGroupSize];
                for (uint32_t j = 0u; j < kMlaGroupSize; ++j) {
                    u[j] = grp[j] * inv_amax;
                }

                float best_mse = 3.402823466e+38f;
                for (uint32_t gi = 0u; gi < kMlaMseGridCount; ++gi) {
                    const float    cand_sc  = (amax * kMlaMseGrid[gi]) * (1.0f / 7.0f);
                    const uint16_t sc_bits  = mla_f32_to_bf16_bits_rn(cand_sc);
                    const float    sc_eff   = mla_bf16_bits_to_f32(sc_bits);
                    const float    sc_norm  = sc_eff * inv_amax;
                    if (!(sc_norm > 0.0f) || !mla_isfinite(sc_norm)) continue;
                    const float    inv_sc_n = 1.0f / sc_norm;

                    float   lane_err[8];
                    int32_t cur_q[kMlaGroupSize];
                    for (uint32_t l = 0u; l < 8u; ++l) {
                        const uint32_t j0 = l * 4u;
                        const int32_t q0 = mla_f32_to_i32_rn(mla_fminf(mla_fmaxf(u[j0 + 0u] * inv_sc_n, -8.0f), 7.0f));
                        const int32_t q1 = mla_f32_to_i32_rn(mla_fminf(mla_fmaxf(u[j0 + 1u] * inv_sc_n, -8.0f), 7.0f));
                        const int32_t q2 = mla_f32_to_i32_rn(mla_fminf(mla_fmaxf(u[j0 + 2u] * inv_sc_n, -8.0f), 7.0f));
                        const int32_t q3 = mla_f32_to_i32_rn(mla_fminf(mla_fmaxf(u[j0 + 3u] * inv_sc_n, -8.0f), 7.0f));
                        cur_q[j0 + 0u] = q0;
                        cur_q[j0 + 1u] = q1;
                        cur_q[j0 + 2u] = q2;
                        cur_q[j0 + 3u] = q3;
                        const float d0 = mla_fmaf(static_cast<float>(q0), -sc_norm, u[j0 + 0u]);
                        const float d1 = mla_fmaf(static_cast<float>(q1), -sc_norm, u[j0 + 1u]);
                        const float d2 = mla_fmaf(static_cast<float>(q2), -sc_norm, u[j0 + 2u]);
                        const float d3 = mla_fmaf(static_cast<float>(q3), -sc_norm, u[j0 + 3u]);
                        lane_err[l] = mla_fmaf(d0, d0, mla_fmaf(d1, d1, mla_fmaf(d2, d2, d3 * d3)));
                    }
                    const float s01 = lane_err[0] + lane_err[1];
                    const float s23 = lane_err[2] + lane_err[3];
                    const float s45 = lane_err[4] + lane_err[5];
                    const float s67 = lane_err[6] + lane_err[7];
                    const float mse = (s01 + s23) + (s45 + s67);
                    if (mse < best_mse) {
                        best_mse     = mse;
                        best_sc_bits = sc_bits;
                        for (uint32_t j = 0u; j < kMlaGroupSize; ++j) best_q[j] = cur_q[j];
                    }
                }
            }

            dst.scales[g] = best_sc_bits;
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t word = 0u;
                for (uint32_t nib = 0u; nib < 8u; ++nib) {
                    const uint32_t u4 = static_cast<uint32_t>(best_q[w * 8u + nib] + 8) & 0xFu;
                    word |= (u4 << (nib * 4u));
                }
                dst.q4[g * 4u + w] = word;
            }
        }

        if (k_pe != nullptr) {
            const float* src_pe = k_pe + static_cast<size_t>(m) * k_pe_stride;
            if (kpe_fmt == MlaKpeFormat::BF16) {
                if (kv_kpe_bf16 != nullptr) {
                    uint16_t* dst_pe = kv_kpe_bf16 + static_cast<size_t>(phys_slot) * kMlaQkRopeDim;
                    for (uint32_t d = 0u; d < kMlaQkRopeDim; ++d) {
                        dst_pe[d] = mla_f32_to_bf16_bits_rn(src_pe[d]);
                    }
                }
            } else {
                if (kv_kpe_i8 != nullptr) {
                    MlaInt8KpeRow& dst_pe = kv_kpe_i8[phys_slot];
                    for (uint32_t p = 0u; p < 6u; ++p) dst_pe.pad[p] = 0u;
                    for (uint32_t g = 0u; g < 2u; ++g) {
                        float amax = 0.0f;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            amax = mla_fmaxf(amax, mla_fabsf(src_pe[g * 32u + j]));
                        }
                        uint16_t sc_bits = 0u;
                        float    inv_sc  = 0.0f;
                        if (amax > 1e-30f && mla_isfinite(amax)) {
                            sc_bits = mla_f32_to_bf16_bits_rn(amax * (1.0f / 127.0f));
                            const float sc_eff = mla_bf16_bits_to_f32(sc_bits);
                            if (sc_eff > 1e-30f && mla_isfinite(sc_eff)) {
                                inv_sc = 1.0f / sc_eff;
                            } else {
                                sc_bits = 0u;
                            }
                        }
                        dst_pe.scales[g] = sc_bits;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const float cl = mla_fminf(mla_fmaxf(src_pe[g * 32u + j] * inv_sc, -127.0f), 127.0f);
                            dst_pe.q8[g * 32u + j] = static_cast<int8_t>(mla_f32_to_i32_rn(cl));
                        }
                    }
                }
            }
        }
    }
}

/* Host dequantize of a single MlaInt4CkvRow back to unrotated 512-dim FP32 latent. */
inline void host_mla_int4_dequant_ckv(
    const MlaInt4CkvRow& row,
    float*               out_512,
    MlaWhtBlockSize      wht_blk = MlaWhtBlockSize::H128)
{
    for (uint32_t g = 0u; g < kMlaNumGroups; ++g) {
        const float sc = mla_bf16_bits_to_f32(row.scales[g]);
        for (uint32_t w = 0u; w < 4u; ++w) {
            const uint32_t word = row.q4[g * 4u + w];
            float a0, a1, a2, a3, b0, b1, b2, b3;
            mla_prmt_unpack_u32_to_f32x8(word, a0, a1, a2, a3, b0, b1, b2, b3);
            const uint32_t base = g * kMlaGroupSize + w * 8u;
            out_512[base + 0u] = a0 * sc;
            out_512[base + 1u] = a1 * sc;
            out_512[base + 2u] = a2 * sc;
            out_512[base + 3u] = a3 * sc;
            out_512[base + 4u] = b0 * sc;
            out_512[base + 5u] = b1 * sc;
            out_512[base + 6u] = b2 * sc;
            out_512[base + 7u] = b3 * sc;
        }
    }
    host_fwht_512_f32(out_512, wht_blk);
}

/* Exact host simulation of split-KV INT4 MLA attention (supports dense, sparse token/block c2,
 * paged KV, WHT H_64/H_128, BF16/INT8 k_pe, and deterministic Law-7 M=1 == M=2..16 parity). */
inline void host_mla_int4_splitkv(
    const float*          q_nope,             /* [M, H_loc, 512] */
    const float*          q_pe,               /* nullable: [M, H_loc, q_pe_stride] */
    const MlaInt4CkvRow*  kv_c,               /* [num_slots] */
    const uint16_t*       kv_kpe_bf16,        /* nullable when kpe_fmt == INT8 */
    const MlaInt8KpeRow*  kv_kpe_i8,          /* nullable when kpe_fmt == BF16 */
    const int32_t*        page_table,         /* nullable */
    const int32_t*        topk_indices,       /* nullable: [M, top_k] */
    float*                o_nope,             /* [M, H_loc, 512] */
    uint32_t              M,
    uint32_t              H_loc,
    uint32_t              n_splits,
    uint32_t              start_pos,
    uint32_t              page_size,
    uint32_t              top_k,
    uint32_t              sparse_threshold,
    uint32_t              sparse_block_size,
    bool                  include_block_tail,
    float                 attn_scale,
    MlaWhtBlockSize       wht_blk     = MlaWhtBlockSize::H128,
    MlaKpeFormat          kpe_fmt     = MlaKpeFormat::BF16,
    uint32_t              q_pe_stride = kMlaQkRopeDim)
{
    const uint32_t page_shift = (page_table != nullptr) ? mla_compute_pow2_shift(page_size) : 0u;
    const uint32_t blk_sz = (sparse_block_size > 1u) ? sparse_block_size : 1u;

    float q_rot[kMlaKvLoraRank];
    float sp_o[kMlaMaxSplits][kMlaKvLoraRank];
    float sp_m[kMlaMaxSplits];
    float sp_l[kMlaMaxSplits];
    float k_dec[kMlaKvLoraRank];

    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t q_pos      = start_pos + m;
        const uint32_t kv_len     = q_pos + 1u;
        const bool     use_sparse = (topk_indices != nullptr) && (kv_len > sparse_threshold);
        const uint32_t n_blk_toks = top_k * blk_sz;
        const uint32_t tail_start = (blk_sz > 1u) ? ((kv_len / blk_sz) * blk_sz) : kv_len;
        const uint32_t tail_len   = (use_sparse && blk_sz > 1u && include_block_tail)
            ? (kv_len - tail_start)
            : 0u;
        const uint32_t num_items  = use_sparse ? (n_blk_toks + tail_len) : kv_len;
        const uint32_t chunk      = (num_items + n_splits - 1u) / n_splits;
        const int32_t* tk_row     = use_sparse ? (topk_indices + static_cast<size_t>(m) * top_k) : nullptr;

        for (uint32_t h = 0u; h < H_loc; ++h) {
            const size_t mh = static_cast<size_t>(m) * H_loc + h;
            const float* qn = q_nope + mh * kMlaKvLoraRank;
            const float* qp = (q_pe != nullptr) ? (q_pe + mh * q_pe_stride) : nullptr;

            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) q_rot[d] = qn[d];
            host_fwht_512_f32(q_rot, wht_blk);

            for (uint32_t s = 0u; s < n_splits; ++s) {
                const uint32_t i_beg = s * chunk;
                const uint32_t i_end = (i_beg + chunk < num_items) ? (i_beg + chunk) : num_items;

                float m_val = -3.402823466e+38f;
                float l_val = 0.0f;
                for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) sp_o[s][d] = 0.0f;

                for (uint32_t it = i_beg; it < i_end; ++it) {
                    int32_t tok_i = -1;
                    if (!use_sparse) {
                        tok_i = static_cast<int32_t>(it);
                    } else if (blk_sz == 1u) {
                        tok_i = tk_row[it];
                    } else if (it < n_blk_toks) {
                        const uint32_t bi = it / blk_sz;
                        const uint32_t bo = it - bi * blk_sz;
                        const int32_t  b  = tk_row[bi];
                        if (b >= 0) {
                            tok_i = static_cast<int32_t>(static_cast<uint32_t>(b) * blk_sz + bo);
                        }
                    } else {
                        tok_i = static_cast<int32_t>(tail_start + (it - n_blk_toks));
                    }
                    if (tok_i < 0 || static_cast<uint32_t>(tok_i) > q_pos) continue;

                    const uint32_t phys_slot = mla_resolve_phys_slot_host_or_dev(
                        static_cast<uint32_t>(tok_i), page_table, page_size, page_shift);
                    const MlaInt4CkvRow& crow = kv_c[phys_slot];

                    float dot_w[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    for (uint32_t tid = 0u; tid < 128u; ++tid) {
                        const uint32_t grp  = tid >> 3u;
                        const float    sc   = mla_bf16_bits_to_f32(crow.scales[grp]);
                        const uint32_t word = crow.q4[tid >> 1u];
                        const uint16_t h16  = ((tid & 1u) == 0u)
                            ? static_cast<uint16_t>(word & 0xFFFFu)
                            : static_cast<uint16_t>(word >> 16u);
                        float f0, f1, f2, f3;
                        mla_prmt_unpack_h16_to_f32x4(h16, f0, f1, f2, f3);
                        const uint32_t c0 = tid * 4u;
                        k_dec[c0 + 0u] = f0 * sc;
                        k_dec[c0 + 1u] = f1 * sc;
                        k_dec[c0 + 2u] = f2 * sc;
                        k_dec[c0 + 3u] = f3 * sc;

                        float part = mla_fmaf(
                            q_rot[c0 + 0u], f0,
                            mla_fmaf(q_rot[c0 + 1u], f1,
                                     mla_fmaf(q_rot[c0 + 2u], f2, q_rot[c0 + 3u] * f3))) * sc;
                        if (tid < kMlaQkRopeDim && qp != nullptr) {
                            float kpe_v = 0.0f;
                            if (kpe_fmt == MlaKpeFormat::BF16 && kv_kpe_bf16 != nullptr) {
                                kpe_v = mla_bf16_bits_to_f32(
                                    kv_kpe_bf16[static_cast<size_t>(phys_slot) * kMlaQkRopeDim + tid]);
                            } else if (kpe_fmt == MlaKpeFormat::INT8 && kv_kpe_i8 != nullptr) {
                                const MlaInt8KpeRow& prow = kv_kpe_i8[phys_slot];
                                kpe_v = static_cast<float>(prow.q8[tid]) *
                                        mla_bf16_bits_to_f32(prow.scales[tid >> 5u]);
                            }
                            part = mla_fmaf(qp[tid], kpe_v, part);
                        }
                        dot_w[tid >> 5u] += part;
                    }

                    const float score = ((dot_w[0] + dot_w[1]) + (dot_w[2] + dot_w[3])) * attn_scale;
                    const float new_m = (l_val > 0.0f) ? mla_fmaxf(m_val, score) : score;
                    const float alpha = (l_val > 0.0f) ? std::exp(m_val - new_m) : 0.0f;
                    const float p     = std::exp(score - new_m);
                    for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                        sp_o[s][d] = mla_fmaf(p, k_dec[d], sp_o[s][d] * alpha);
                    }
                    l_val = mla_fmaf(l_val, alpha, p);
                    m_val = new_m;
                }
                sp_m[s] = m_val;
                sp_l[s] = l_val;
            }

            float gm = 0.0f;
            bool  has_any = false;
            for (uint32_t s = 0u; s < n_splits; ++s) {
                if (sp_l[s] > 0.0f) {
                    gm = has_any ? mla_fmaxf(gm, sp_m[s]) : sp_m[s];
                    has_any = true;
                }
            }
            float out_rot[kMlaKvLoraRank];
            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) out_rot[d] = 0.0f;
            float gl = 0.0f;
            if (has_any) {
                for (uint32_t s = 0u; s < n_splits; ++s) {
                    if (sp_l[s] <= 0.0f) continue;
                    const float w = std::exp(sp_m[s] - gm);
                    gl = mla_fmaf(sp_l[s], w, gl);
                    for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                        out_rot[d] = mla_fmaf(sp_o[s][d], w, out_rot[d]);
                    }
                }
                const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                    out_rot[d] *= inv_l;
                }
            }
            host_fwht_512_f32(out_rot, wht_blk);
            float* dst = o_nope + mh * kMlaKvLoraRank;
            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                dst[d] = out_rot[d];
            }
        }
    }
}

/* Exact CPU FP64 unquantized absorbed MLA reference (dense + sparse token/block c2). */
inline void host_mla_fp64_reference(
    const float*   q_nope,             /* [M, H_loc, 512] */
    const float*   q_pe,               /* nullable: [M, H_loc, q_pe_stride] */
    const float*   c_kv_full,          /* [total_kv, 512] */
    const float*   k_pe_full,          /* nullable: [total_kv, 64] */
    const int32_t* topk_indices,       /* nullable: [M, top_k] */
    double*        o_nope_f64,         /* [M, H_loc, 512] */
    uint32_t       M,
    uint32_t       H_loc,
    uint32_t       start_pos,
    uint32_t       top_k,
    uint32_t       sparse_threshold,
    uint32_t       sparse_block_size,
    bool           include_block_tail,
    double         attn_scale,
    uint32_t       q_pe_stride = kMlaQkRopeDim)
{
    const uint32_t blk_sz = (sparse_block_size > 1u) ? sparse_block_size : 1u;

    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t q_pos      = start_pos + m;
        const uint32_t kv_len     = q_pos + 1u;
        const bool     use_sparse = (topk_indices != nullptr) && (kv_len > sparse_threshold);
        const uint32_t n_blk_toks = top_k * blk_sz;
        const uint32_t tail_start = (blk_sz > 1u) ? ((kv_len / blk_sz) * blk_sz) : kv_len;
        const uint32_t tail_len   = (use_sparse && blk_sz > 1u && include_block_tail)
            ? (kv_len - tail_start)
            : 0u;
        const uint32_t num_items  = use_sparse ? (n_blk_toks + tail_len) : kv_len;
        const int32_t* tk_row     = use_sparse ? (topk_indices + static_cast<size_t>(m) * top_k) : nullptr;

        for (uint32_t h = 0u; h < H_loc; ++h) {
            const size_t mh = static_cast<size_t>(m) * H_loc + h;
            const float* qn = q_nope + mh * kMlaKvLoraRank;
            const float* qp = (q_pe != nullptr) ? (q_pe + mh * q_pe_stride) : nullptr;

            double  acc[kMlaKvLoraRank];
            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) acc[d] = 0.0;
            double  m_val = 0.0;
            double  l_val = 0.0;

            for (uint32_t it = 0u; it < num_items; ++it) {
                int32_t tok_i = -1;
                if (!use_sparse) {
                    tok_i = static_cast<int32_t>(it);
                } else if (blk_sz == 1u) {
                    tok_i = tk_row[it];
                } else if (it < n_blk_toks) {
                    const uint32_t bi = it / blk_sz;
                    const uint32_t bo = it - bi * blk_sz;
                    const int32_t  b  = tk_row[bi];
                    if (b >= 0) {
                        tok_i = static_cast<int32_t>(static_cast<uint32_t>(b) * blk_sz + bo);
                    }
                } else {
                    tok_i = static_cast<int32_t>(tail_start + (it - n_blk_toks));
                }
                if (tok_i < 0 || static_cast<uint32_t>(tok_i) > q_pos) continue;

                const uint32_t t = static_cast<uint32_t>(tok_i);
                const float*   ck = c_kv_full + static_cast<size_t>(t) * kMlaKvLoraRank;
                double dot = 0.0;
                for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                    dot += static_cast<double>(qn[d]) * static_cast<double>(ck[d]);
                }
                if (qp != nullptr && k_pe_full != nullptr) {
                    const float* kp = k_pe_full + static_cast<size_t>(t) * kMlaQkRopeDim;
                    for (uint32_t d = 0u; d < kMlaQkRopeDim; ++d) {
                        dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                    }
                }
                const double score = dot * attn_scale;
                const double new_m = (l_val > 0.0) ? ((score > m_val) ? score : m_val) : score;
                const double alpha = (l_val > 0.0) ? std::exp(m_val - new_m) : 0.0;
                const double p     = std::exp(score - new_m);
                for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                    acc[d] = acc[d] * alpha + p * static_cast<double>(ck[d]);
                }
                l_val = l_val * alpha + p;
                m_val = new_m;
            }

            double* dst = o_nope_f64 + mh * kMlaKvLoraRank;
            const double inv_l = (l_val > 0.0) ? (1.0 / l_val) : 0.0;
            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                dst[d] = acc[d] * inv_l;
            }
        }
    }
}

/* ============================================================================
 * 4. Blackwell sm_121a Zero-Spill CUDA Device Primitives & Kernels
 * ============================================================================ */

#if BE_MLA_INT4_HAS_CUDA

using bloodengine::cuda_math::be_launch_pdl;
using bloodengine::cuda_math::load_u4_l1_noalloc;
using bloodengine::cuda_math::warp_reduce_max;
using bloodengine::cuda_math::warp_reduce_sum;

/* In-register normalized Sylvester FWHT-64 across two independent 16-lane half-warps
 * (4 consecutive floats/lane -> 64 elements/half-warp, 128 elements/warp; 0 SMEM, 0 spills). */
__device__ __forceinline__ void mla_warp_fwht64(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane)
{
    {
        const float a0 = __fadd_rn(v0, v1), b0 = __fsub_rn(v0, v1);
        const float a1 = __fadd_rn(v2, v3), b1 = __fsub_rn(v2, v3);
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    {
        const float a0 = __fadd_rn(v0, v2), b0 = __fsub_rn(v0, v2);
        const float a1 = __fadd_rn(v1, v3), b1 = __fsub_rn(v1, v3);
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    #pragma unroll
    for (uint32_t mask = 1u; mask < 16u; mask <<= 1u) {
        const bool  hi = (lane & mask) != 0u;
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(mask));
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(mask));
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(mask));
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(mask));
        v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
        v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
        v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
        v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
    }
    v0 = __fmul_rn(v0, kMlaInvSqrt64);
    v1 = __fmul_rn(v1, kMlaInvSqrt64);
    v2 = __fmul_rn(v2, kMlaInvSqrt64);
    v3 = __fmul_rn(v3, kMlaInvSqrt64);
}

/* In-register normalized Sylvester FWHT-128 across 1 full 32-lane warp
 * (4 consecutive floats/lane -> 128 elements/warp; 0 SMEM, 0 spills). */
__device__ __forceinline__ void mla_warp_fwht128(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane)
{
    {
        const float a0 = __fadd_rn(v0, v1), b0 = __fsub_rn(v0, v1);
        const float a1 = __fadd_rn(v2, v3), b1 = __fsub_rn(v2, v3);
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    {
        const float a0 = __fadd_rn(v0, v2), b0 = __fsub_rn(v0, v2);
        const float a1 = __fadd_rn(v1, v3), b1 = __fsub_rn(v1, v3);
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    #pragma unroll
    for (uint32_t mask = 1u; mask < 32u; mask <<= 1u) {
        const bool  hi = (lane & mask) != 0u;
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(mask));
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(mask));
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(mask));
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(mask));
        v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
        v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
        v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
        v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
    }
    v0 = __fmul_rn(v0, kMlaInvSqrt128);
    v1 = __fmul_rn(v1, kMlaInvSqrt128);
    v2 = __fmul_rn(v2, kMlaInvSqrt128);
    v3 = __fmul_rn(v3, kMlaInvSqrt128);
}

template <uint32_t WHT_BLK>
__device__ __forceinline__ void mla_warp_fwht(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane)
{
    if constexpr (WHT_BLK == 64u) {
        mla_warp_fwht64(v0, v1, v2, v3, lane);
    } else {
        mla_warp_fwht128(v0, v1, v2, v3, lane);
    }
}

/* 8-lane sub-warp reductions (8 lanes x 4 floats = group_size 32, 0 SMEM). */
__device__ __forceinline__ float mla_sub8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

__device__ __forceinline__ float mla_sub8_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v;
}

/* Evaluate one MSE grid candidate in registers across an 8-lane (32-dim) sub-warp.
 * Always executes warp shuffles unconditionally across all 32 lanes (0xffffffffu safe even
 * when some 8-lane groups in the same warp are all-zero). */
__device__ __forceinline__ void mla_eval_mse_candidate(
    bool group_nonzero,
    float alpha, float amax, float inv_amax,
    float u0, float u1, float u2, float u3,
    float& best_mse, uint16_t& best_sc_bits,
    int32_t& best_q0, int32_t& best_q1, int32_t& best_q2, int32_t& best_q3)
{
    const float    cand_sc  = group_nonzero ? ((amax * alpha) * (1.0f / 7.0f)) : 0.0f;
    const uint16_t sc_bits  = group_nonzero ? mla_f32_to_bf16_bits_rn(cand_sc) : 0u;
    const float    sc_eff   = group_nonzero ? mla_bf16_bits_to_f32(sc_bits) : 0.0f;
    const float    sc_norm  = sc_eff * inv_amax;
    const bool     valid    = group_nonzero && (sc_norm > 0.0f) && isfinite(sc_norm);
    const float    inv_sc_n = valid ? (1.0f / sc_norm) : 0.0f;

    const int32_t q0 = valid ? __float2int_rn(fminf(fmaxf(u0 * inv_sc_n, -8.0f), 7.0f)) : 0;
    const int32_t q1 = valid ? __float2int_rn(fminf(fmaxf(u1 * inv_sc_n, -8.0f), 7.0f)) : 0;
    const int32_t q2 = valid ? __float2int_rn(fminf(fmaxf(u2 * inv_sc_n, -8.0f), 7.0f)) : 0;
    const int32_t q3 = valid ? __float2int_rn(fminf(fmaxf(u3 * inv_sc_n, -8.0f), 7.0f)) : 0;

    const float d0 = fmaf(static_cast<float>(q0), -sc_norm, u0);
    const float d1 = fmaf(static_cast<float>(q1), -sc_norm, u1);
    const float d2 = fmaf(static_cast<float>(q2), -sc_norm, u2);
    const float d3 = fmaf(static_cast<float>(q3), -sc_norm, u3);
    const float local_err = valid
        ? fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))
        : 0.0f;
    const float group_mse = mla_sub8_reduce_sum(local_err);

    if (valid && group_mse < best_mse) {
        best_mse     = group_mse;
        best_sc_bits = sc_bits;
        best_q0      = q0;
        best_q1      = q1;
        best_q2      = q2;
        best_q3      = q3;
    }
}

/* ============================================================================
 * A. Fused Orthogonal WHT (`H_64` / `H_128`) + Warp-Cooperative In-Register
 *    MSE-Scaled INT4 MLA KV Scatter Kernel
 *    Grid: dim3(M), Block: 128 (4 warps x 32 lanes), SMEM: 0 B, Spills: 0 B.
 * ============================================================================ */

template <uint32_t WHT_BLK, MlaKpeFormat KPE_FMT>
__global__ __launch_bounds__(128, 6)
void k_mla_wht_mse_int4_kv_write(
    const float*   __restrict__ d_c_kv,        /* [M, c_kv_stride] FP32 */
    const float*   __restrict__ d_k_pe,        /* nullable: [M, k_pe_stride] FP32 */
    MlaInt4CkvRow* __restrict__ d_kv_c,        /* [num_slots] 288 B/slot */
    uint16_t*      __restrict__ d_kv_kpe_bf16, /* nullable when KPE_FMT==INT8: [num_slots, 64] */
    MlaInt8KpeRow* __restrict__ d_kv_kpe_i8,   /* nullable when KPE_FMT==BF16: [num_slots] */
    const int32_t* __restrict__ d_slot_ids,    /* nullable: [M] logical token IDs */
    const int32_t* __restrict__ d_page_table,  /* nullable: [num_logical_pages] */
    uint32_t M,
    uint32_t start_pos,
    const int32_t* __restrict__ d_start_pos,   /* nullable: device-side start_pos for CUDA Graphs */
    uint32_t page_size,
    uint32_t page_shift,
    uint32_t c_kv_stride,
    uint32_t k_pe_stride)
{
    BE_PDL_ENTRY();
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;

    if (m < M && tid < 128u) {
        const uint32_t pos0  = (d_start_pos != nullptr)
            ? static_cast<uint32_t>(__ldg(d_start_pos))
            : start_pos;
        const int32_t  tok_i = (d_slot_ids != nullptr)
            ? __ldg(&d_slot_ids[m])
            : static_cast<int32_t>(pos0 + m);

        if (tok_i >= 0) {
            const uint32_t phys_slot = mla_resolve_phys_slot_host_or_dev(
                static_cast<uint32_t>(tok_i), d_page_table, page_size, page_shift);

            /* 1. Coalesced load of 4 latent floats per thread (512 dims across 128 threads) */
            const float* src_row = d_c_kv + static_cast<size_t>(m) * c_kv_stride;
            float v0, v1, v2, v3;
            const bool aligned4 = ((c_kv_stride & 3u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(src_row) & 15ULL) == 0ULL);
            if (aligned4) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(src_row) + tid);
                v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
            } else {
                const uint32_t c0 = tid << 2u;
                v0 = __ldg(src_row + c0 + 0u);
                v1 = __ldg(src_row + c0 + 1u);
                v2 = __ldg(src_row + c0 + 2u);
                v3 = __ldg(src_row + c0 + 3u);
            }

            /* 2. In-register orthogonal WHT (8 x H_64 or 4 x H_128), zero SMEM */
            mla_warp_fwht<WHT_BLK>(v0, v1, v2, v3, lane);

            /* 3. Per-32-element (8-lane sub-warp) absmax + scale-normalized 6-point MSE grid search.
             *    Unconditional across all 32 warp lanes so partial-zero warps never diverge on shuffles. */
            const float local_max     = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            const float amax          = mla_sub8_reduce_max(local_max);
            const bool  group_nonzero = (amax > 1e-30f) && isfinite(amax);
            const float inv_amax      = group_nonzero ? (1.0f / amax) : 0.0f;
            const float u0            = group_nonzero ? (v0 * inv_amax) : 0.0f;
            const float u1            = group_nonzero ? (v1 * inv_amax) : 0.0f;
            const float u2            = group_nonzero ? (v2 * inv_amax) : 0.0f;
            const float u3            = group_nonzero ? (v3 * inv_amax) : 0.0f;

            uint16_t best_sc_bits = 0u;
            int32_t  best_q0 = 0, best_q1 = 0, best_q2 = 0, best_q3 = 0;
            float    best_mse = 3.402823466e+38f;

            mla_eval_mse_candidate(group_nonzero, 0.70f, amax, inv_amax, u0, u1, u2, u3,
                                   best_mse, best_sc_bits, best_q0, best_q1, best_q2, best_q3);
            mla_eval_mse_candidate(group_nonzero, 0.78f, amax, inv_amax, u0, u1, u2, u3,
                                   best_mse, best_sc_bits, best_q0, best_q1, best_q2, best_q3);
            mla_eval_mse_candidate(group_nonzero, 0.85f, amax, inv_amax, u0, u1, u2, u3,
                                   best_mse, best_sc_bits, best_q0, best_q1, best_q2, best_q3);
            mla_eval_mse_candidate(group_nonzero, 0.90f, amax, inv_amax, u0, u1, u2, u3,
                                   best_mse, best_sc_bits, best_q0, best_q1, best_q2, best_q3);
            mla_eval_mse_candidate(group_nonzero, 0.95f, amax, inv_amax, u0, u1, u2, u3,
                                   best_mse, best_sc_bits, best_q0, best_q1, best_q2, best_q3);
            mla_eval_mse_candidate(group_nonzero, 1.00f, amax, inv_amax, u0, u1, u2, u3,
                                   best_mse, best_sc_bits, best_q0, best_q1, best_q2, best_q3);

            /* 4. Pack 4 signed nibbles (offset-8) -> combine lane pair into uint32_t -> coalesced store */
            const uint32_t h16 =
                (static_cast<uint32_t>(best_q0 + 8) & 0xFu) |
                ((static_cast<uint32_t>(best_q1 + 8) & 0xFu) << 4u) |
                ((static_cast<uint32_t>(best_q2 + 8) & 0xFu) << 8u) |
                ((static_cast<uint32_t>(best_q3 + 8) & 0xFu) << 12u);
            const uint32_t peer_h16 = __shfl_xor_sync(0xffffffffu, h16, 1);

            MlaInt4CkvRow* dst_row = d_kv_c + phys_slot;
            if ((lane & 1u) == 0u) {
                dst_row->q4[tid >> 1u] = h16 | (peer_h16 << 16u);
            }
            if ((lane & 7u) == 0u) {
                dst_row->scales[tid >> 3u] = best_sc_bits;
            }

            /* 5. Store 64-dim RoPE key k_pe (lossless BF16 or symmetric INT8 per-32) */
            if constexpr (KPE_FMT == MlaKpeFormat::BF16) {
                (void)d_kv_kpe_i8;
            } else {
                (void)d_kv_kpe_bf16;
            }
            if (d_k_pe != nullptr && tid < kMlaQkRopeDim) {
                const float kp = __ldg(d_k_pe + static_cast<size_t>(m) * k_pe_stride + tid);
                if constexpr (KPE_FMT == MlaKpeFormat::BF16) {
                    if (d_kv_kpe_bf16 != nullptr) {
                        d_kv_kpe_bf16[static_cast<size_t>(phys_slot) * kMlaQkRopeDim + tid] =
                            mla_f32_to_bf16_bits_rn(kp);
                    }
                } else {
                    if (d_kv_kpe_i8 != nullptr) {
                        const float k_amax = warp_reduce_max(fabsf(kp));
                        uint16_t k_sc_bits = 0u;
                        float    k_inv_sc  = 0.0f;
                        if (k_amax > 1e-30f && isfinite(k_amax)) {
                            k_sc_bits = mla_f32_to_bf16_bits_rn(k_amax * (1.0f / 127.0f));
                            const float sc_eff = mla_bf16_bits_to_f32(k_sc_bits);
                            if (sc_eff > 1e-30f && isfinite(sc_eff)) {
                                k_inv_sc = 1.0f / sc_eff;
                            } else {
                                k_sc_bits = 0u;
                            }
                        }
                        const int32_t q8 = __float2int_rn(fminf(fmaxf(kp * k_inv_sc, -127.0f), 127.0f));
                        MlaInt8KpeRow* dst_pe = d_kv_kpe_i8 + phys_slot;
                        dst_pe->q8[tid] = static_cast<int8_t>(q8);
                        if (lane == 0u) {
                            dst_pe->scales[tid >> 5u] = k_sc_bits;
                        }
                        if (tid < 6u) {
                            dst_pe->pad[tid] = 0u;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * B. Pipelined sm_121a `prmt.b32` + `fmaf` INT4 MLA Split-KV Attention
 *    Stage 1 (`k_mla_int4_splitkv_part`):
 *      - Grid: dim3(H_loc, n_splits, M), Block: 128 (4 warps x 32 lanes)
 *      - SMEM: 1,732 B (4 KV rows x {256 B q4 + 32 B scales + 128 B k_pe} + 64 B wdot + 4 B ok)
 *      - Non-volatile 128-bit `load_u4_l1_noalloc` 1-stage register prefetch overlapping
 *        4-row `prmt.b32` unpack + FP32 `fmaf` + online softmax!
 *      - Strict Law-7 0-ULP parity across M = 1 vs M = 2..16!
 * ============================================================================ */

union alignas(16) MlaSplitKvKpeU {
    uint16_t      bf16[4][64]; /*   512 B (4 rows x  8 uint4) */
    MlaInt8KpeRow i8[4];       /*   320 B (4 rows x  5 uint4) */
};

struct MlaSplitKvSmem {
    alignas(16) uint16_t q4[4][128]; /* 1,024 B (4 rows x 16 uint4) */
    alignas(16) uint16_t sc[4][16];  /*   128 B (4 rows x  2 uint4) */
    MlaSplitKvKpeU       kpe;        /*   512 B */
    float                wdot[4][4]; /*    64 B (4 rows x 4 warps) */
    uint8_t              ok[4];      /*     4 B */
};

__device__ __forceinline__ int32_t mla_resolve_logical_tok(
    uint32_t it,
    uint32_t q_pos,
    bool     use_sparse,
    const int32_t* __restrict__ tk_row,
    uint32_t blk_sz,
    uint32_t n_blk_toks,
    uint32_t tail_start)
{
    int32_t tok_i = -1;
    if (!use_sparse) {
        tok_i = static_cast<int32_t>(it);
    } else if (blk_sz == 1u) {
        tok_i = __ldg(&tk_row[it]);
    } else if (it < n_blk_toks) {
        const uint32_t bi = it / blk_sz;
        const uint32_t bo = it - bi * blk_sz;
        const int32_t  b  = __ldg(&tk_row[bi]);
        if (b >= 0) {
            tok_i = static_cast<int32_t>(static_cast<uint32_t>(b) * blk_sz + bo);
        }
    } else {
        tok_i = static_cast<int32_t>(tail_start + (it - n_blk_toks));
    }
    if (tok_i < 0 || static_cast<uint32_t>(tok_i) > q_pos) {
        return -1;
    }
    return tok_i;
}

template <MlaKpeFormat KPE_FMT>
__device__ __forceinline__ void mla_prefetch_tile_u4(
    uint32_t tid,
    uint32_t ib,
    uint32_t i_end,
    uint32_t q_pos,
    bool     use_sparse,
    const int32_t*       __restrict__ tk_row,
    uint32_t blk_sz,
    uint32_t n_blk_toks,
    uint32_t tail_start,
    const MlaInt4CkvRow* __restrict__ d_kv_c,
    const uint16_t*      __restrict__ d_kv_kpe_bf16,
    const MlaInt8KpeRow* __restrict__ d_kv_kpe_i8,
    const int32_t*       __restrict__ d_page_table,
    uint32_t page_size,
    uint32_t page_shift,
    uint4&   out_u4,
    uint8_t& out_ok)
{
    out_u4 = make_uint4(0u, 0u, 0u, 0u);
    out_ok = 0u;

    if (tid < 64u) {
        const uint32_t r  = tid >> 4u;
        const uint32_t v  = tid & 15u;
        const uint32_t it = ib + r;
        if (it < i_end) {
            const int32_t tok_i = mla_resolve_logical_tok(
                it, q_pos, use_sparse, tk_row, blk_sz, n_blk_toks, tail_start);
            if (tok_i >= 0) {
                out_ok = 1u;
                const uint32_t phys = mla_resolve_phys_slot_host_or_dev(
                    static_cast<uint32_t>(tok_i), d_page_table, page_size, page_shift);
                out_u4 = load_u4_l1_noalloc(
                    reinterpret_cast<const uint4*>(d_kv_c[phys].q4), v);
            }
        }
    } else if (tid < 72u) {
        const uint32_t r  = (tid - 64u) >> 1u;
        const uint32_t v  = (tid - 64u) & 1u;
        const uint32_t it = ib + r;
        if (it < i_end) {
            const int32_t tok_i = mla_resolve_logical_tok(
                it, q_pos, use_sparse, tk_row, blk_sz, n_blk_toks, tail_start);
            if (tok_i >= 0) {
                const uint32_t phys = mla_resolve_phys_slot_host_or_dev(
                    static_cast<uint32_t>(tok_i), d_page_table, page_size, page_shift);
                out_u4 = load_u4_l1_noalloc(
                    reinterpret_cast<const uint4*>(d_kv_c[phys].scales), v);
            }
        }
    } else if constexpr (KPE_FMT == MlaKpeFormat::BF16) {
        (void)d_kv_kpe_i8;
        if (tid < 104u && d_kv_kpe_bf16 != nullptr) {
            const uint32_t r  = (tid - 72u) >> 3u;
            const uint32_t v  = (tid - 72u) & 7u;
            const uint32_t it = ib + r;
            if (it < i_end) {
                const int32_t tok_i = mla_resolve_logical_tok(
                    it, q_pos, use_sparse, tk_row, blk_sz, n_blk_toks, tail_start);
                if (tok_i >= 0) {
                    const uint32_t phys = mla_resolve_phys_slot_host_or_dev(
                        static_cast<uint32_t>(tok_i), d_page_table, page_size, page_shift);
                    out_u4 = load_u4_l1_noalloc(
                        reinterpret_cast<const uint4*>(
                            d_kv_kpe_bf16 + static_cast<size_t>(phys) * kMlaQkRopeDim),
                        v);
                }
            }
        }
    } else {
        (void)d_kv_kpe_bf16;
        if (tid < 88u && d_kv_kpe_i8 != nullptr) {
            const uint32_t r  = (tid - 72u) >> 2u;
            const uint32_t v  = (tid - 72u) & 3u;
            const uint32_t it = ib + r;
            if (it < i_end) {
                const int32_t tok_i = mla_resolve_logical_tok(
                    it, q_pos, use_sparse, tk_row, blk_sz, n_blk_toks, tail_start);
                if (tok_i >= 0) {
                    const uint32_t phys = mla_resolve_phys_slot_host_or_dev(
                        static_cast<uint32_t>(tok_i), d_page_table, page_size, page_shift);
                    out_u4 = load_u4_l1_noalloc(
                        reinterpret_cast<const uint4*>(d_kv_kpe_i8 + phys), v);
                }
            }
        } else if (tid < 92u && d_kv_kpe_i8 != nullptr) {
            const uint32_t r  = tid - 88u;
            const uint32_t it = ib + r;
            if (it < i_end) {
                const int32_t tok_i = mla_resolve_logical_tok(
                    it, q_pos, use_sparse, tk_row, blk_sz, n_blk_toks, tail_start);
                if (tok_i >= 0) {
                    const uint32_t phys = mla_resolve_phys_slot_host_or_dev(
                        static_cast<uint32_t>(tok_i), d_page_table, page_size, page_shift);
                    out_u4 = load_u4_l1_noalloc(
                        reinterpret_cast<const uint4*>(d_kv_kpe_i8 + phys), 4u);
                }
            }
        }
    }
}

template <MlaKpeFormat KPE_FMT>
__device__ __forceinline__ void mla_commit_tile_u4_to_smem(
    uint32_t        tid,
    const uint4&    val_u4,
    uint8_t         val_ok,
    MlaSplitKvSmem& smem)
{
    if (tid < 64u) {
        const uint32_t r = tid >> 4u;
        const uint32_t v = tid & 15u;
        reinterpret_cast<uint4*>(&smem.q4[r][0])[v] = val_u4;
        if (v == 0u) {
            smem.ok[r] = val_ok;
        }
    } else if (tid < 72u) {
        const uint32_t r = (tid - 64u) >> 1u;
        const uint32_t v = (tid - 64u) & 1u;
        reinterpret_cast<uint4*>(&smem.sc[r][0])[v] = val_u4;
    } else if constexpr (KPE_FMT == MlaKpeFormat::BF16) {
        if (tid < 104u) {
            const uint32_t r = (tid - 72u) >> 3u;
            const uint32_t v = (tid - 72u) & 7u;
            reinterpret_cast<uint4*>(&smem.kpe.bf16[r][0])[v] = val_u4;
        }
    } else {
        if (tid < 88u) {
            const uint32_t r = (tid - 72u) >> 2u;
            const uint32_t v = (tid - 72u) & 3u;
            reinterpret_cast<uint4*>(&smem.kpe.i8[r])[v] = val_u4;
        } else if (tid < 92u) {
            const uint32_t r = tid - 88u;
            reinterpret_cast<uint4*>(&smem.kpe.i8[r])[4u] = val_u4;
        }
    }
}

__device__ __forceinline__ void mla_online_softmax_update(
    float score, float sc,
    float f0, float f1, float f2, float f3,
    float& m_val, float& l_val,
    float& o0, float& o1, float& o2, float& o3)
{
    const float new_m = (l_val > 0.0f) ? fmaxf(m_val, score) : score;
    const float alpha = (l_val > 0.0f) ? expf(m_val - new_m) : 0.0f;
    const float p     = expf(score - new_m);
    const float p_sc  = p * sc;
    o0 = fmaf(p_sc, f0, o0 * alpha);
    o1 = fmaf(p_sc, f1, o1 * alpha);
    o2 = fmaf(p_sc, f2, o2 * alpha);
    o3 = fmaf(p_sc, f3, o3 * alpha);
    l_val = fmaf(l_val, alpha, p);
    m_val = new_m;
}

template <uint32_t WHT_BLK, MlaKpeFormat KPE_FMT>
__global__ __launch_bounds__(128, 4)
void k_mla_int4_splitkv_part(
    const float*         __restrict__ d_q_nope,       /* [M, H_loc, 512] FP32 */
    const float*         __restrict__ d_q_pe,         /* nullable: [M, H_loc, q_pe_stride] FP32 */
    const MlaInt4CkvRow* __restrict__ d_kv_c,         /* [num_slots] 288 B/slot */
    const uint16_t*      __restrict__ d_kv_kpe_bf16,  /* nullable when KPE_FMT==INT8 */
    const MlaInt8KpeRow* __restrict__ d_kv_kpe_i8,    /* nullable when KPE_FMT==BF16 */
    const int32_t*       __restrict__ d_page_table,   /* nullable: [num_logical_pages] */
    const int32_t*       __restrict__ d_topk_indices, /* nullable: [M, top_k] */
    float*               __restrict__ d_split_o,      /* [M, H_loc, n_splits, 512] FP32 */
    float*               __restrict__ d_split_m,      /* [M, H_loc, n_splits] FP32 */
    float*               __restrict__ d_split_l,      /* [M, H_loc, n_splits] FP32 */
    uint32_t M,
    uint32_t H_loc,
    uint32_t n_splits,
    uint32_t start_pos,
    const int32_t*       __restrict__ d_start_pos,    /* nullable: device-side start_pos */
    uint32_t page_size,
    uint32_t page_shift,
    uint32_t top_k,
    uint32_t sparse_threshold,
    uint32_t sparse_block_size,
    uint32_t include_block_tail,
    uint32_t q_pe_stride,
    float    attn_scale)
{
    BE_PDL_ENTRY();
    __shared__ MlaSplitKvSmem smem;

    const uint32_t h   = blockIdx.x;
    const uint32_t s   = blockIdx.y;
    const uint32_t m   = blockIdx.z;
    const uint32_t tid = threadIdx.x;

    if (h < H_loc && s < n_splits && m < M && tid < 128u) {
        const uint32_t wid  = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t grp  = tid >> 3u;

        /* Strict Law-7: q_pos, use_sparse, and num_items depend ONLY on pos0 + m (never on M!) */
        const uint32_t pos0       = (d_start_pos != nullptr)
            ? static_cast<uint32_t>(__ldg(d_start_pos))
            : start_pos;
        const uint32_t q_pos      = pos0 + m;
        const uint32_t kv_len     = q_pos + 1u;
        const uint32_t blk_sz     = (sparse_block_size > 1u) ? sparse_block_size : 1u;
        const bool     use_sparse = (d_topk_indices != nullptr) && (kv_len > sparse_threshold);
        const uint32_t n_blk_toks = top_k * blk_sz;
        const uint32_t tail_start = (blk_sz > 1u) ? ((kv_len / blk_sz) * blk_sz) : kv_len;
        const uint32_t tail_len   = (use_sparse && blk_sz > 1u && include_block_tail != 0u)
            ? (kv_len - tail_start)
            : 0u;
        const uint32_t num_items  = use_sparse ? (n_blk_toks + tail_len) : kv_len;

        const uint32_t chunk = (num_items + n_splits - 1u) / n_splits;
        const uint32_t i_beg = s * chunk;
        const uint32_t i_end = (i_beg + chunk < num_items) ? (i_beg + chunk) : num_items;

        const size_t sp_idx = (static_cast<size_t>(m) * H_loc + h) * n_splits + s;
        float* dst_o = d_split_o + sp_idx * kMlaKvLoraRank;

        if (i_beg >= i_end) {
            *reinterpret_cast<float4*>(dst_o + (tid << 2u)) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tid == 0u) {
                d_split_m[sp_idx] = -3.402823466e+38f;
                d_split_l[sp_idx] = 0.0f;
            }
        } else {
            /* 1. Load q_nope and fuse orthogonal WHT (H_64 / H_128) ONCE in registers */
            const size_t mh = static_cast<size_t>(m) * H_loc + h;
            const float4 qv = __ldg(
                reinterpret_cast<const float4*>(d_q_nope + mh * kMlaKvLoraRank) + tid);
            float q0 = qv.x, q1 = qv.y, q2 = qv.z, q3 = qv.w;
            mla_warp_fwht<WHT_BLK>(q0, q1, q2, q3, lane);

            bool has_kpe = false;
            if constexpr (KPE_FMT == MlaKpeFormat::BF16) {
                has_kpe = (d_q_pe != nullptr) && (d_kv_kpe_bf16 != nullptr);
            } else {
                has_kpe = (d_q_pe != nullptr) && (d_kv_kpe_i8 != nullptr);
            }
            const float qr = (tid < kMlaQkRopeDim && has_kpe)
                ? __ldg(d_q_pe + mh * q_pe_stride + tid)
                : 0.0f;

            const int32_t* tk_row = use_sparse
                ? (d_topk_indices + static_cast<size_t>(m) * top_k)
                : nullptr;

            /* 2. Prologue: stream first 4-row KV tile into SMEM via load_u4_l1_noalloc */
            uint4   init_u4;
            uint8_t init_ok;
            mla_prefetch_tile_u4<KPE_FMT>(
                tid, i_beg, i_end, q_pos, use_sparse, tk_row, blk_sz, n_blk_toks, tail_start,
                d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8, d_page_table, page_size, page_shift,
                init_u4, init_ok);
            mla_commit_tile_u4_to_smem<KPE_FMT>(tid, init_u4, init_ok, smem);
            __syncthreads();

            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            float m_val = -3.402823466e+38f;
            float l_val = 0.0f;

            /* 3. Pipelined 4-row KV loop: prefetch tile t+1 into registers while computing tile t */
            for (uint32_t ib = i_beg; ib < i_end; ib += 4u) {
                const bool has_next = (ib + 4u < i_end);
                uint4   pref_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint8_t pref_ok = 0u;
                if (has_next) {
                    mla_prefetch_tile_u4<KPE_FMT>(
                        tid, ib + 4u, i_end, q_pos, use_sparse, tk_row, blk_sz, n_blk_toks, tail_start,
                        d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8, d_page_table, page_size, page_shift,
                        pref_u4, pref_ok);
                }

                /* Read current 4-row tile from SMEM into scalar registers (0 local arrays!) */
                const uint8_t ok0 = smem.ok[0];
                const uint8_t ok1 = smem.ok[1];
                const uint8_t ok2 = smem.ok[2];
                const uint8_t ok3 = smem.ok[3];

                const uint16_t h0 = (ok0 != 0u) ? smem.q4[0][tid] : 0x8888u;
                const uint16_t h1 = (ok1 != 0u) ? smem.q4[1][tid] : 0x8888u;
                const uint16_t h2 = (ok2 != 0u) ? smem.q4[2][tid] : 0x8888u;
                const uint16_t h3 = (ok3 != 0u) ? smem.q4[3][tid] : 0x8888u;
                const uint32_t h01 = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u);
                const uint32_t h23 = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16u);

                const float sc0 = (ok0 != 0u) ? mla_bf16_bits_to_f32(smem.sc[0][grp]) : 0.0f;
                const float sc1 = (ok1 != 0u) ? mla_bf16_bits_to_f32(smem.sc[1][grp]) : 0.0f;
                const float sc2 = (ok2 != 0u) ? mla_bf16_bits_to_f32(smem.sc[2][grp]) : 0.0f;
                const float sc3 = (ok3 != 0u) ? mla_bf16_bits_to_f32(smem.sc[3][grp]) : 0.0f;

                float kpe0 = 0.0f, kpe1 = 0.0f, kpe2 = 0.0f, kpe3 = 0.0f;
                if (tid < kMlaQkRopeDim && has_kpe) {
                    if constexpr (KPE_FMT == MlaKpeFormat::BF16) {
                        if (ok0 != 0u) kpe0 = mla_bf16_bits_to_f32(smem.kpe.bf16[0][tid]);
                        if (ok1 != 0u) kpe1 = mla_bf16_bits_to_f32(smem.kpe.bf16[1][tid]);
                        if (ok2 != 0u) kpe2 = mla_bf16_bits_to_f32(smem.kpe.bf16[2][tid]);
                        if (ok3 != 0u) kpe3 = mla_bf16_bits_to_f32(smem.kpe.bf16[3][tid]);
                    } else {
                        const uint32_t kg = tid >> 5u;
                        if (ok0 != 0u) {
                            kpe0 = static_cast<float>(smem.kpe.i8[0].q8[tid]) *
                                   mla_bf16_bits_to_f32(smem.kpe.i8[0].scales[kg]);
                        }
                        if (ok1 != 0u) {
                            kpe1 = static_cast<float>(smem.kpe.i8[1].q8[tid]) *
                                   mla_bf16_bits_to_f32(smem.kpe.i8[1].scales[kg]);
                        }
                        if (ok2 != 0u) {
                            kpe2 = static_cast<float>(smem.kpe.i8[2].q8[tid]) *
                                   mla_bf16_bits_to_f32(smem.kpe.i8[2].scales[kg]);
                        }
                        if (ok3 != 0u) {
                            kpe3 = static_cast<float>(smem.kpe.i8[3].q8[tid]) *
                                   mla_bf16_bits_to_f32(smem.kpe.i8[3].scales[kg]);
                        }
                    }
                }

                /* Dual-row prmt.b32 unpack + FP32 fmaf QK dot products for all 4 rows */
                float a0, a1, a2, a3, b0, b1, b2, b3;
                mla_prmt_unpack_u32_to_f32x8(h01, a0, a1, a2, a3, b0, b1, b2, b3);
                float p0 = (ok0 != 0u)
                    ? fmaf(q0, a0, fmaf(q1, a1, fmaf(q2, a2, q3 * a3))) * sc0
                    : 0.0f;
                float p1 = (ok1 != 0u)
                    ? fmaf(q0, b0, fmaf(q1, b1, fmaf(q2, b2, q3 * b3))) * sc1
                    : 0.0f;
                if (tid < kMlaQkRopeDim && has_kpe) {
                    if (ok0 != 0u) p0 = fmaf(qr, kpe0, p0);
                    if (ok1 != 0u) p1 = fmaf(qr, kpe1, p1);
                }
                const float ws0 = warp_reduce_sum(p0);
                const float ws1 = warp_reduce_sum(p1);
                if (lane == 0u) {
                    smem.wdot[0][wid] = ws0;
                    smem.wdot[1][wid] = ws1;
                }

                mla_prmt_unpack_u32_to_f32x8(h23, a0, a1, a2, a3, b0, b1, b2, b3);
                float p2 = (ok2 != 0u)
                    ? fmaf(q0, a0, fmaf(q1, a1, fmaf(q2, a2, q3 * a3))) * sc2
                    : 0.0f;
                float p3 = (ok3 != 0u)
                    ? fmaf(q0, b0, fmaf(q1, b1, fmaf(q2, b2, q3 * b3))) * sc3
                    : 0.0f;
                if (tid < kMlaQkRopeDim && has_kpe) {
                    if (ok2 != 0u) p2 = fmaf(qr, kpe2, p2);
                    if (ok3 != 0u) p3 = fmaf(qr, kpe3, p3);
                }
                const float ws2 = warp_reduce_sum(p2);
                const float ws3 = warp_reduce_sum(p3);
                if (lane == 0u) {
                    smem.wdot[2][wid] = ws2;
                    smem.wdot[3][wid] = ws3;
                }

                /* Barrier 1: all threads finished reading tile SMEM & writing wdot */
                __syncthreads();

                /* Online softmax + PV fmaf updates from register-cached h01/h23 & sc0..sc3 */
                if (ok0 != 0u || ok1 != 0u) {
                    mla_prmt_unpack_u32_to_f32x8(h01, a0, a1, a2, a3, b0, b1, b2, b3);
                    if (ok0 != 0u) {
                        const float score0 =
                            ((smem.wdot[0][0] + smem.wdot[0][1]) +
                             (smem.wdot[0][2] + smem.wdot[0][3])) * attn_scale;
                        mla_online_softmax_update(
                            score0, sc0, a0, a1, a2, a3, m_val, l_val, o0, o1, o2, o3);
                    }
                    if (ok1 != 0u) {
                        const float score1 =
                            ((smem.wdot[1][0] + smem.wdot[1][1]) +
                             (smem.wdot[1][2] + smem.wdot[1][3])) * attn_scale;
                        mla_online_softmax_update(
                            score1, sc1, b0, b1, b2, b3, m_val, l_val, o0, o1, o2, o3);
                    }
                }
                if (ok2 != 0u || ok3 != 0u) {
                    mla_prmt_unpack_u32_to_f32x8(h23, a0, a1, a2, a3, b0, b1, b2, b3);
                    if (ok2 != 0u) {
                        const float score2 =
                            ((smem.wdot[2][0] + smem.wdot[2][1]) +
                             (smem.wdot[2][2] + smem.wdot[2][3])) * attn_scale;
                        mla_online_softmax_update(
                            score2, sc2, a0, a1, a2, a3, m_val, l_val, o0, o1, o2, o3);
                    }
                    if (ok3 != 0u) {
                        const float score3 =
                            ((smem.wdot[3][0] + smem.wdot[3][1]) +
                             (smem.wdot[3][2] + smem.wdot[3][3])) * attn_scale;
                        mla_online_softmax_update(
                            score3, sc3, b0, b1, b2, b3, m_val, l_val, o0, o1, o2, o3);
                    }
                }

                /* Commit prefetched tile t+1 into SMEM (safe: SMEM tile read ended before Barrier 1) */
                if (has_next) {
                    mla_commit_tile_u4_to_smem<KPE_FMT>(tid, pref_u4, pref_ok, smem);
                }
                /* Barrier 2: tile t+1 visible in SMEM & all threads done reading wdot */
                __syncthreads();
            }

            *reinterpret_cast<float4*>(dst_o + (tid << 2u)) = make_float4(o0, o1, o2, o3);
            if (tid == 0u) {
                d_split_m[sp_idx] = m_val;
                d_split_l[sp_idx] = l_val;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * C. Split-KV Merge + Fused Epilogue Inverse WHT (`H_64` / `H_128`)
 *    Grid: dim3(H_loc, M), Block: 128 (4 warps x 32 lanes).
 * ============================================================================ */

template <uint32_t WHT_BLK>
__global__ __launch_bounds__(128, 4)
void k_mla_int4_splitkv_merge(
    const float* __restrict__ d_split_o, /* [M, H_loc, n_splits, 512] FP32 */
    const float* __restrict__ d_split_m, /* [M, H_loc, n_splits] FP32 */
    const float* __restrict__ d_split_l, /* [M, H_loc, n_splits] FP32 */
    float*       __restrict__ d_o_nope,  /* [M, H_loc, 512] FP32 */
    uint32_t M,
    uint32_t H_loc,
    uint32_t n_splits)
{
    BE_PDL_ENTRY();
    __shared__ float s_w[kMlaMaxSplits];
    __shared__ float s_inv_l;

    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    if (h < H_loc && m < M && tid < 128u) {
        const uint32_t lane    = tid & 31u;
        const size_t   mh      = static_cast<size_t>(m) * H_loc + h;
        const size_t   sp_base = mh * n_splits;

        if (tid < 32u) {
            const bool     active   = (tid < n_splits);
            const float    lv       = active ? __ldg(&d_split_l[sp_base + tid]) : 0.0f;
            const bool     has      = (lv > 0.0f);
            const uint32_t any_mask = __ballot_sync(0xffffffffu, has);
            if (any_mask != 0u) {
                const float mv = has ? __ldg(&d_split_m[sp_base + tid]) : -3.402823466e+38f;
                const float gm = warp_reduce_max(mv);
                const float w  = has ? expf(mv - gm) : 0.0f;
                const float gl = warp_reduce_sum(lv * w);
                s_w[tid] = w;
                if (tid == 0u) {
                    s_inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                }
            } else {
                s_w[tid] = 0.0f;
                if (tid == 0u) {
                    s_inv_l = 0.0f;
                }
            }
        }
        __syncthreads();

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float w = s_w[s];
            if (w > 0.0f) {
                const float4 pv = __ldg(
                    reinterpret_cast<const float4*>(
                        d_split_o + (sp_base + s) * kMlaKvLoraRank) + tid);
                a0 = fmaf(w, pv.x, a0);
                a1 = fmaf(w, pv.y, a1);
                a2 = fmaf(w, pv.z, a2);
                a3 = fmaf(w, pv.w, a3);
            }
        }

        const float inv_l = s_inv_l;
        a0 *= inv_l;
        a1 *= inv_l;
        a2 *= inv_l;
        a3 *= inv_l;

        /* Epilogue inverse WHT (H_64 or H_128, self-inverse) in registers, zero extra launches */
        mla_warp_fwht<WHT_BLK>(a0, a1, a2, a3, lane);

        float* dst = d_o_nope + mh * kMlaKvLoraRank;
        *reinterpret_cast<float4*>(dst + (tid << 2u)) = make_float4(a0, a1, a2, a3);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * D. Host+CUDA Launcher Functions
 * ============================================================================ */

inline cudaError_t launch_mla_wht_mse_int4_kv_write(
    const float*    d_c_kv,
    const float*    d_k_pe,
    MlaInt4CkvRow*  d_kv_c,
    uint16_t*       d_kv_kpe_bf16,
    MlaInt8KpeRow*  d_kv_kpe_i8,
    const int32_t*  d_slot_ids,
    const int32_t*  d_page_table,
    uint32_t        M,
    uint32_t        start_pos,
    const int32_t*  d_start_pos  = nullptr,
    uint32_t        page_size    = 0u,
    MlaWhtBlockSize wht_blk      = MlaWhtBlockSize::H128,
    MlaKpeFormat    kpe_fmt      = MlaKpeFormat::BF16,
    uint32_t        c_kv_stride  = kMlaKvLoraRank,
    uint32_t        k_pe_stride  = kMlaQkRopeDim,
    cudaStream_t    stream       = nullptr,
    bool            enable_pdl   = true)
{
    if (M == 0u) return cudaSuccess;
    if (d_c_kv == nullptr || d_kv_c == nullptr || c_kv_stride < kMlaKvLoraRank) {
        return cudaErrorInvalidValue;
    }
    if (d_page_table != nullptr && page_size == 0u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t page_shift = (d_page_table != nullptr) ? mla_compute_pow2_shift(page_size) : 0u;
    const dim3 grid(M);
    const dim3 block(128u);

    if (wht_blk == MlaWhtBlockSize::H64) {
        if (kpe_fmt == MlaKpeFormat::BF16) {
            return be_launch_pdl(
                stream, grid, block, 0u, enable_pdl,
                k_mla_wht_mse_int4_kv_write<64u, MlaKpeFormat::BF16>,
                d_c_kv, d_k_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8,
                d_slot_ids, d_page_table, M, start_pos, d_start_pos,
                page_size, page_shift, c_kv_stride, k_pe_stride);
        }
        return be_launch_pdl(
            stream, grid, block, 0u, enable_pdl,
            k_mla_wht_mse_int4_kv_write<64u, MlaKpeFormat::INT8>,
            d_c_kv, d_k_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8,
            d_slot_ids, d_page_table, M, start_pos, d_start_pos,
            page_size, page_shift, c_kv_stride, k_pe_stride);
    }

    if (kpe_fmt == MlaKpeFormat::BF16) {
        return be_launch_pdl(
            stream, grid, block, 0u, enable_pdl,
            k_mla_wht_mse_int4_kv_write<128u, MlaKpeFormat::BF16>,
            d_c_kv, d_k_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8,
            d_slot_ids, d_page_table, M, start_pos, d_start_pos,
            page_size, page_shift, c_kv_stride, k_pe_stride);
    }
    return be_launch_pdl(
        stream, grid, block, 0u, enable_pdl,
        k_mla_wht_mse_int4_kv_write<128u, MlaKpeFormat::INT8>,
        d_c_kv, d_k_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8,
        d_slot_ids, d_page_table, M, start_pos, d_start_pos,
        page_size, page_shift, c_kv_stride, k_pe_stride);
}

inline cudaError_t launch_mla_int4_splitkv(
    const float*         d_q_nope,
    const float*         d_q_pe,
    const MlaInt4CkvRow* d_kv_c,
    const uint16_t*      d_kv_kpe_bf16,
    const MlaInt8KpeRow* d_kv_kpe_i8,
    const int32_t*       d_page_table,
    const int32_t*       d_topk_indices,
    float*               d_split_o,
    float*               d_split_m,
    float*               d_split_l,
    float*               d_o_nope,
    uint32_t             M,
    uint32_t             H_loc,
    uint32_t             n_splits,
    uint32_t             start_pos,
    const int32_t*       d_start_pos        = nullptr,
    uint32_t             page_size          = 0u,
    uint32_t             top_k              = 0u,
    uint32_t             sparse_threshold   = 0u,
    uint32_t             sparse_block_size  = 1u,
    bool                 include_block_tail = false,
    float                attn_scale         = 0.07216878364870322f, /* 1 / sqrt(192) */
    MlaWhtBlockSize      wht_blk            = MlaWhtBlockSize::H128,
    MlaKpeFormat         kpe_fmt            = MlaKpeFormat::BF16,
    uint32_t             q_pe_stride        = kMlaQkRopeDim,
    cudaStream_t         stream             = nullptr,
    bool                 enable_pdl         = true)
{
    if (M == 0u || H_loc == 0u) return cudaSuccess;
    if (d_q_nope == nullptr || d_kv_c == nullptr || d_o_nope == nullptr ||
        d_split_o == nullptr || d_split_m == nullptr || d_split_l == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (n_splits == 0u || n_splits > kMlaMaxSplits) {
        return cudaErrorInvalidValue;
    }
    if (d_page_table != nullptr && page_size == 0u) {
        return cudaErrorInvalidValue;
    }

    const uint32_t page_shift = (d_page_table != nullptr) ? mla_compute_pow2_shift(page_size) : 0u;
    const uint32_t tail_flag  = include_block_tail ? 1u : 0u;
    const dim3 part_grid(H_loc, n_splits, M);
    const dim3 merge_grid(H_loc, M);
    const dim3 block(128u);

    cudaError_t err = cudaSuccess;
    if (wht_blk == MlaWhtBlockSize::H64) {
        if (kpe_fmt == MlaKpeFormat::BF16) {
            err = be_launch_pdl(
                stream, part_grid, block, 0u, enable_pdl,
                k_mla_int4_splitkv_part<64u, MlaKpeFormat::BF16>,
                d_q_nope, d_q_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8,
                d_page_table, d_topk_indices, d_split_o, d_split_m, d_split_l,
                M, H_loc, n_splits, start_pos, d_start_pos, page_size, page_shift,
                top_k, sparse_threshold, sparse_block_size, tail_flag,
                q_pe_stride, attn_scale);
        } else {
            err = be_launch_pdl(
                stream, part_grid, block, 0u, enable_pdl,
                k_mla_int4_splitkv_part<64u, MlaKpeFormat::INT8>,
                d_q_nope, d_q_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8,
                d_page_table, d_topk_indices, d_split_o, d_split_m, d_split_l,
                M, H_loc, n_splits, start_pos, d_start_pos, page_size, page_shift,
                top_k, sparse_threshold, sparse_block_size, tail_flag,
                q_pe_stride, attn_scale);
        }
        if (err != cudaSuccess) return err;
        return be_launch_pdl(
            stream, merge_grid, block, 0u, enable_pdl,
            k_mla_int4_splitkv_merge<64u>,
            d_split_o, d_split_m, d_split_l, d_o_nope, M, H_loc, n_splits);
    }

    if (kpe_fmt == MlaKpeFormat::BF16) {
        err = be_launch_pdl(
            stream, part_grid, block, 0u, enable_pdl,
            k_mla_int4_splitkv_part<128u, MlaKpeFormat::BF16>,
            d_q_nope, d_q_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8,
            d_page_table, d_topk_indices, d_split_o, d_split_m, d_split_l,
            M, H_loc, n_splits, start_pos, d_start_pos, page_size, page_shift,
            top_k, sparse_threshold, sparse_block_size, tail_flag,
            q_pe_stride, attn_scale);
    } else {
        err = be_launch_pdl(
            stream, part_grid, block, 0u, enable_pdl,
            k_mla_int4_splitkv_part<128u, MlaKpeFormat::INT8>,
            d_q_nope, d_q_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8,
            d_page_table, d_topk_indices, d_split_o, d_split_m, d_split_l,
            M, H_loc, n_splits, start_pos, d_start_pos, page_size, page_shift,
            top_k, sparse_threshold, sparse_block_size, tail_flag,
            q_pe_stride, attn_scale);
    }
    if (err != cudaSuccess) return err;
    return be_launch_pdl(
        stream, merge_grid, block, 0u, enable_pdl,
        k_mla_int4_splitkv_merge<128u>,
        d_split_o, d_split_m, d_split_l, d_o_nope, M, H_loc, n_splits);
}

#endif /* BE_MLA_INT4_HAS_CUDA */

} // namespace bloodengine::spark::int4_mla_kv
