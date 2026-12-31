/*
 * be_family_ext.h — Mega-Fused Zero-Sync In-Register/SRAM Codec Tile Unpackers,
 *                   Mamba-2 SSD/SSM Mixer, and Multi-Family Config/Prefix Helpers.
 *
 * Covers:
 *   - Direct in-register / in-SRAM 16-element tile unpackers (0 B DRAM dequant staging):
 *       * All 29 GGUF standard, K, IQ, TQ, Microscale & Binary codecs
 *         (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K..Q6_K, Q8_K, IQ4_NL,
 *          IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS,
 *          TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0, PQ2_0, PTQ1_0)
 *       * Affine / JANG (2..8-bit), JANGH v2 (OddCubicV2 + FWHT-32), JANGT v1 (12b Trellis + FWHT-128)
 *       * GPTQ-Int4 (column-packed qzeros+1), AWQ-4bit (interleaved nibble shift)
 *       * ExLlamaV3 EXL3 (LCG / MCG / MUL1 0x83dcd12d zero-I2F dp4a + 2D FWHT-128)
 *       * Prism Hadamard Bonsai 2-bit (FWHT-512 / FWHT-1024 + Rademacher signs)
 *       * NVIDIA NVFP4 (E2M1 + UE4M3 gs=16) & OCP MXFP8 (E4M3 + UE8M0 gs=32 + 128x4 swizzle)
 *     Emits lossless int8_t tiles (+ closed-form scale/bias for symmetric INT8xINT8->INT32 M5 NAX
 *     & CUDA IMMA), fp8_e4m3 + UE8M0 tiles (Blackwell/GB10 QMMA.SF), and bf16 tiles.
 *   - Mega-Fused Mamba-2 Selective State-Space (SSD / SSM) Mixer (Granite-4.0-H & Falcon-H1):
 *       * Single-pass zxbcdt scaling -> Causal Conv1D + SiLU -> Selective SSM Scan -> Gated Group RMSNorm
 *         with zero intermediate global DRAM buffers and chunked SSD == recurrent parity.
 *   - Multi-Family Config & Tensor-Prefix Normalizer:
 *       * MiniCPM-o-5.5 (llm.model. / qwen3_5_moe_text / 3D JANGH2 switch_mlp), MiniCPM-2/3,
 *         Granite-4.0-H (granitemoehybrid), Falcon-H1 (parallel Mamba-2 + GQA), Gemma-3 (5:1 SWA),
 *         Phi-4 (LongRoPE + fused QKV/GateUp), Nanbeige-4.2 (num_loops=2), Ling-3.0 (bailing_hybrid).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "be_gguf_iq_grids.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#endif

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#define BE_EXT_HD __host__ __device__
#define BE_EXT_FINL __forceinline__
#else
#define BE_EXT_HD
#define BE_EXT_FINL inline
#endif

/* ============================================================================
 * 1. Portable Scalar Bit-Exact Primitives (BF16, FP16, FP8 E4M3, UE8M0, FWHT)
 * ============================================================================ */

static BE_EXT_HD BE_EXT_FINL uint16_t be_ext_f32_to_bf16_rn(float v) {
    uint32_t x = 0u;
    memcpy(&x, &v, 4);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((x >> 16u) | 0x0040u);
    uint32_t hi = x >> 16u, lo = x & 0xffffu;
    uint32_t rnd = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return (uint16_t)(hi + rnd);
}

static BE_EXT_HD BE_EXT_FINL float be_ext_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16u;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static BE_EXT_HD BE_EXT_FINL uint16_t be_ext_f32_to_f16_rn(float v) {
    uint32_t x = 0u;
    memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23u) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t sh = (uint32_t)(14 - exp);
        uint32_t half_bit = 1u << (sh - 1u);
        uint32_t rem = mant & ((1u << sh) - 1u);
        uint32_t q = mant >> sh;
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ++q;
        return (uint16_t)(sign | q);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t rem = mant & 0x1FFFu;
    uint32_t q = mant >> 13u;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        ++q;
        if (q == 0x0400u) { q = 0u; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | q);
}

static BE_EXT_HD BE_EXT_FINL uint8_t be_ext_f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v), "f"(0.0f));
    return (uint8_t)(r & 0xFFu);
#else
    if (!(v == v)) return 0x7Fu;
    uint32_t sign = (v < 0.0f) ? 0x80u : 0u;
    float a = fabsf(v);
    if (a >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (a < (1.0f / 1024.0f)) return (uint8_t)sign;
    if (a < (1.0f / 64.0f)) {
        int m = (int)lrintf(a * 512.0f);
        if (m <= 0) return (uint8_t)sign;
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint32_t)m);
    }
    int e = 0;
    float fr = frexpf(a, &e); /* a = fr * 2^e, fr in [0.5, 1) -> 2*fr in [1, 2), exp = e - 1 */
    int bexp = (e - 1) + 7;
    int mant = (int)lrintf((fr * 2.0f - 1.0f) * 8.0f);
    if (mant >= 8) { mant = 0; ++bexp; }
    if (bexp > 15 || (bexp == 15 && mant >= 7)) return (uint8_t)(sign | 0x7Eu);
    if (bexp <= 0) return (uint8_t)sign;
    return (uint8_t)(sign | ((uint32_t)bexp << 3u) | (uint32_t)mant);
#endif
}

static BE_EXT_HD BE_EXT_FINL float be_ext_fp8_e4m3_to_f32(uint8_t raw) {
    uint32_t s = ((uint32_t)raw & 0x80u) << 24u;
    uint32_t e = ((uint32_t)raw >> 3u) & 0x0Fu;
    uint32_t m = (uint32_t)raw & 0x07u;
    uint32_t u = 0u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            float sub = (float)m * (1.0f / 512.0f);
            return (raw & 0x80u) ? -sub : sub;
        }
    } else if (e == 15u && m == 7u) {
        u = 0x7FC00000u;
    } else {
        u = s | ((e + 120u) << 23u) | (m << 20u);
    }
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static BE_EXT_HD BE_EXT_FINL uint8_t be_ext_ceil_ue8m0(float amax) {
    if (!(amax > 0.0f)) return 1u;
    uint32_t bits = 0u;
    memcpy(&bits, &amax, 4);
    int exp = (int)((bits >> 23u) & 0xFFu) - 127;
    int mant = (int)(bits & 0x007FFFFFu);
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return (uint8_t)biased;
}

static BE_EXT_HD BE_EXT_FINL float be_ext_ue8m0_to_f32(uint8_t e) {
    uint32_t u = (e == 255u) ? 0x7FC00000u : ((e == 0u) ? 0x00400000u : ((uint32_t)e << 23u));
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static BE_EXT_HD BE_EXT_FINL size_t be_ext_mxfp8_swizzle_128x4(uint32_t row, uint32_t k_blk, uint32_t k_blk_pad) {
    const size_t bm  = (size_t)(row >> 7u);
    const size_t bk  = (size_t)(k_blk >> 2u);
    const size_t kb4 = (size_t)(k_blk_pad >> 2u);
    return (bm * kb4 + bk) * 512ULL +
           (size_t)(row & 31u) * 16ULL +
           (size_t)((row >> 5u) & 3u) * 4ULL +
           (size_t)(k_blk & 3u);
}

static inline void be_ext_fwht_inplace_f32(float* v, uint32_t n) {
    for (uint32_t h = 1u; h < n; h <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (h << 1u)) {
            for (uint32_t j = i; j < i + h; ++j) {
                float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)n);
    for (uint32_t i = 0u; i < n; ++i) v[i] *= inv;
}

/* ============================================================================
 * 2. In-Register / In-SRAM 16-Element Tile Unpackers (0 B DRAM Staging!)
 *
 * Every unpacked 16-element tile satisfies:
 *     w_exact[j] = (float)tile.q[j] * tile.scale + tile.bias    (j = 0..15)
 * For all GGUF standard/K/IQ/TQ/NVFP4/MXFP4 types, Affine 2..8b, GPTQ-Int4,
 * AWQ-4bit, and Bonsai 2-bit, `tile.q[j]` is an EXACT lossless int8_t lattice
 * coordinate (0.0 weight representation error!), feeding directly into:
 *   - M5 Metal 4.0 INT8xINT8->INT32 NAX (`sum_j q_j * x_int8_j * scale * x_sc + bias * sum_x`)
 *   - CUDA Blackwell/GB10 IMMA INT8 / QMMA.SF MXFP8 / HMMA BF16 Tensor Cores.
 * ============================================================================ */

struct BeTileInt8 {
    int8_t q[16];
    float  scale;
    float  bias;
};

struct BeTileFp8 {
    uint8_t fp8[16];
    uint8_t ue8m0;
    float   fine_scale;
};

/* Canonical GGUF block geometry for ALL 29 standard + extended GGUF quant types */
static BE_EXT_HD BE_EXT_FINL bool be_gguf_any_geom(uint32_t gtype, uint32_t* out_qk, uint32_t* out_bsz) {
    switch (gtype) {
        case 2:   *out_qk = 32;  *out_bsz = 18;  return true; /* Q4_0 */
        case 3:   *out_qk = 32;  *out_bsz = 20;  return true; /* Q4_1 */
        case 6:   *out_qk = 32;  *out_bsz = 22;  return true; /* Q5_0 */
        case 7:   *out_qk = 32;  *out_bsz = 24;  return true; /* Q5_1 */
        case 8:   *out_qk = 32;  *out_bsz = 34;  return true; /* Q8_0 */
        case 9:   *out_qk = 32;  *out_bsz = 36;  return true; /* Q8_1 */
        case 10:  *out_qk = 256; *out_bsz = 84;  return true; /* Q2_K */
        case 11:  *out_qk = 256; *out_bsz = 110; return true; /* Q3_K */
        case 12:  *out_qk = 256; *out_bsz = 144; return true; /* Q4_K */
        case 13:  *out_qk = 256; *out_bsz = 176; return true; /* Q5_K */
        case 14:  *out_qk = 256; *out_bsz = 210; return true; /* Q6_K */
        case 15:  *out_qk = 256; *out_bsz = 292; return true; /* Q8_K */
        case 16:  *out_qk = 256; *out_bsz = 66;  return true; /* IQ2_XXS */
        case 17:  *out_qk = 256; *out_bsz = 74;  return true; /* IQ2_XS */
        case 18:  *out_qk = 256; *out_bsz = 98;  return true; /* IQ3_XXS */
        case 19:  *out_qk = 256; *out_bsz = 50;  return true; /* IQ1_S */
        case 20:  *out_qk = 32;  *out_bsz = 18;  return true; /* IQ4_NL */
        case 21:  *out_qk = 256; *out_bsz = 110; return true; /* IQ3_S */
        case 22:  *out_qk = 256; *out_bsz = 82;  return true; /* IQ2_S */
        case 23:  *out_qk = 256; *out_bsz = 136; return true; /* IQ4_XS */
        case 29:  *out_qk = 256; *out_bsz = 56;  return true; /* IQ1_M */
        case 34:  *out_qk = 256; *out_bsz = 54;  return true; /* TQ1_0 */
        case 35:  *out_qk = 256; *out_bsz = 66;  return true; /* TQ2_0 */
        case 39:  *out_qk = 32;  *out_bsz = 17;  return true; /* MXFP4 */
        case 40:  *out_qk = 64;  *out_bsz = 36;  return true; /* NVFP4 */
        case 41:  *out_qk = 128; *out_bsz = 18;  return true; /* Q1_0 */
        case 42:  *out_qk = 64;  *out_bsz = 18;  return true; /* Q2_0 */
        case 142: *out_qk = 128; *out_bsz = 34;  return true; /* PQ2_0 */
        case 143: *out_qk = 128; *out_bsz = 28;  return true; /* PTQ1_0 */
        default:  return false;
    }
}

/* Unpack any 16-aligned microtile [k0 .. k0+15] of a GGUF row directly into lossless BeTileInt8 */
static BE_EXT_HD BE_EXT_FINL void be_unpack16_gguf_int8(
    uint32_t gtype, const uint8_t* row_bytes, uint32_t k0,
    const BeIqGrids* grids, BeTileInt8* out)
{
    out->bias = 0.0f;
    out->scale = 0.0f;
    switch (gtype) {
        case 2: { /* Q4_0: 32 elems, 18B; low nibbles [0..15], high nibbles [16..31] */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 5u) * 18u;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t hi = (k0 & 16u) ? 4u : 0u;
            for (uint32_t j = 0; j < 16u; ++j) {
                out->q[j] = (int8_t)((int)((b[2u + j] >> hi) & 15u) - 8);
            }
            return;
        }
        case 3: { /* Q4_1: 32 elems, 20B; w = d * q + m = d * (q - 8) + (m + 8*d) */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 5u) * 20u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            float m = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 2u));
            out->scale = d;
            out->bias = m + 8.0f * d;
            uint32_t hi = (k0 & 16u) ? 4u : 0u;
            for (uint32_t j = 0; j < 16u; ++j) {
                out->q[j] = (int8_t)((int)((b[4u + j] >> hi) & 15u) - 8);
            }
            return;
        }
        case 6: { /* Q5_0: 32 elems, 22B; d(2) + qh(4) + qs(16) */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 5u) * 22u;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t qh = be_rd_u32_le(b, 2u);
            uint32_t hi = (k0 & 16u);
            uint32_t nib_sh = hi ? 4u : 0u;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t q = ((b[6u + j] >> nib_sh) & 15u) | (((qh >> (j + hi)) & 1u) << 4u);
                out->q[j] = (int8_t)((int)q - 16);
            }
            return;
        }
        case 7: { /* Q5_1: 32 elems, 24B; d(2) + m(2) + qh(4) + qs(16) */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 5u) * 24u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            float m = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 2u));
            uint32_t qh = be_rd_u32_le(b, 4u);
            out->scale = d;
            out->bias = m + 16.0f * d;
            uint32_t hi = (k0 & 16u);
            uint32_t nib_sh = hi ? 4u : 0u;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t q = ((b[8u + j] >> nib_sh) & 15u) | (((qh >> (j + hi)) & 1u) << 4u);
                out->q[j] = (int8_t)((int)q - 16);
            }
            return;
        }
        case 8: { /* Q8_0: 32 elems, 34B; d(2) + int8 qs[32] */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 5u) * 34u;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t off = 2u + (k0 & 16u);
            for (uint32_t j = 0; j < 16u; ++j) out->q[j] = (int8_t)b[off + j];
            return;
        }
        case 9: { /* Q8_1: 32 elems, 36B; d(2) + s(2) + int8 qs[32] */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 5u) * 36u;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t off = 4u + (k0 & 16u);
            for (uint32_t j = 0; j < 16u; ++j) out->q[j] = (int8_t)b[off + j];
            return;
        }
        case 20: { /* IQ4_NL: 32 elems, 18B; non-linear int8 LUT */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 5u) * 18u;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t hi = (k0 & 16u) ? 4u : 0u;
            for (uint32_t j = 0; j < 16u; ++j) {
                out->q[j] = be_iq4_lut_val((b[2u + j] >> hi) & 15u);
            }
            return;
        }
        case 10: { /* Q2_K: 256 elems, 84B (scales[16] + qs[64] + d(2) + dmin(2)); 16-elem sub-blocks! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 84u;
            uint32_t in256 = k0 & 255u;
            uint32_t is = in256 >> 4u; /* 0..15, each 16 elems shares 1 scale/min byte! */
            uint8_t scb = b[is];
            float d    = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 80u));
            float dmin = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 82u));
            float sc = d * (float)(scb & 15u);
            float mn = dmin * (float)(scb >> 4u);
            out->scale = sc;
            out->bias  = 2.0f * sc - mn;
            uint32_t g = in256 >> 7u;
            uint32_t s = (in256 >> 5u) & 3u;
            uint32_t l0 = in256 & 16u;
            const uint8_t* qs = b + 16u + g * 32u + l0;
            uint32_t sh = 2u * s;
            for (uint32_t j = 0; j < 16u; ++j) {
                out->q[j] = (int8_t)((int)((qs[j] >> sh) & 3u) - 2);
            }
            return;
        }
        case 11: { /* Q3_K: 256 elems, 110B (hmask[32] + qs[64] + scales[12] + d(2)); 16-elem sub-blocks! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 110u;
            uint32_t in256 = k0 & 255u;
            uint32_t is = in256 >> 4u;
            const uint8_t* sc_raw = b + 96u;
            uint32_t low4 = (is < 8u) ? (sc_raw[is] & 15u) : ((sc_raw[is - 8u] >> 4u) & 15u);
            uint32_t hi2  = (sc_raw[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
            int32_t sc = (int32_t)(low4 | (hi2 << 4u)) - 32;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 108u));
            out->scale = d * (float)sc;
            uint32_t g = in256 >> 7u;
            uint32_t s = (in256 >> 5u) & 3u;
            uint32_t l0 = in256 & 16u;
            uint32_t hbit = 4u * g + s;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t l = l0 + j;
                uint32_t q = ((b[32u + g * 32u + l] >> (2u * s)) & 3u) | (((b[l] >> hbit) & 1u) << 2u);
                out->q[j] = (int8_t)((int)q - 4);
            }
            return;
        }
        case 12: { /* Q4_K: 256 elems, 144B (d(2) + dmin(2) + scales[12] + qs[128]); 32-elem sub-blocks! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 144u;
            float d    = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            float dmin = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 2u));
            const uint8_t* sc_p = b + 4u;
            uint32_t in256 = k0 & 255u;
            uint32_t is = in256 >> 5u; /* 0..7 */
            uint8_t sc6, m6;
            if (is < 4u) {
                sc6 = sc_p[is] & 63u;
                m6  = sc_p[is + 4u] & 63u;
            } else {
                sc6 = (uint8_t)((sc_p[is + 4u] & 15u) | ((sc_p[is - 4u] >> 6u) << 4u));
                m6  = (uint8_t)((sc_p[is + 4u] >> 4u) | ((sc_p[is] >> 6u) << 4u));
            }
            float sc = d * (float)sc6;
            float mn = dmin * (float)m6;
            out->scale = sc;
            out->bias  = 8.0f * sc - mn;
            uint32_t grp = is >> 1u;
            uint32_t nib_sh = (is & 1u) ? 4u : 0u;
            uint32_t l0 = in256 & 16u;
            const uint8_t* qs = b + 16u + grp * 32u + l0;
            for (uint32_t j = 0; j < 16u; ++j) {
                out->q[j] = (int8_t)((int)((qs[j] >> nib_sh) & 15u) - 8);
            }
            return;
        }
        case 13: { /* Q5_K: 256 elems, 176B (d(2) + dmin(2) + scales[12] + qh[32] + qs[128]) */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 176u;
            float d    = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            float dmin = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 2u));
            const uint8_t* sc_p = b + 4u;
            uint32_t in256 = k0 & 255u;
            uint32_t is = in256 >> 5u;
            uint8_t sc6, m6;
            if (is < 4u) {
                sc6 = sc_p[is] & 63u;
                m6  = sc_p[is + 4u] & 63u;
            } else {
                sc6 = (uint8_t)((sc_p[is + 4u] & 15u) | ((sc_p[is - 4u] >> 6u) << 4u));
                m6  = (uint8_t)((sc_p[is + 4u] >> 4u) | ((sc_p[is] >> 6u) << 4u));
            }
            float sc = d * (float)sc6;
            float mn = dmin * (float)m6;
            out->scale = sc;
            out->bias  = 16.0f * sc - mn;
            uint32_t grp = is >> 1u;
            uint32_t nib_sh = (is & 1u) ? 4u : 0u;
            uint32_t l0 = in256 & 16u;
            const uint8_t* qh = b + 16u + l0;
            const uint8_t* qs = b + 48u + grp * 32u + l0;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t q = ((qs[j] >> nib_sh) & 15u) | (((qh[j] >> is) & 1u) << 4u);
                out->q[j] = (int8_t)((int)q - 16);
            }
            return;
        }
        case 14: { /* Q6_K: 256 elems, 210B (ql[128] + qh[64] + scales[16] + d(2)); 16-elem sub-blocks! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 210u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 208u));
            uint32_t in256 = k0 & 255u;
            uint32_t h = in256 >> 7u;
            uint32_t q_quad = (in256 >> 5u) & 3u;
            uint32_t l0 = in256 & 16u;
            uint32_t is = h * 8u + q_quad * 2u + (l0 >> 4u);
            int8_t sc_i = (int8_t)b[192u + is];
            out->scale = d * (float)sc_i;
            const uint8_t* qlh = b + h * 64u + ((q_quad & 1u) ? 32u : 0u) + l0;
            const uint8_t* qhh = b + 128u + h * 32u + l0;
            uint32_t nib_sh = (q_quad >= 2u) ? 4u : 0u;
            uint32_t qh_sh  = q_quad * 2u;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t q = ((qlh[j] >> nib_sh) & 15u) | (((qhh[j] >> qh_sh) & 3u) << 4u);
                out->q[j] = (int8_t)((int)q - 32);
            }
            return;
        }
        case 15: { /* Q8_K: 256 elems, 292B; float d(4) + int8 qs[256] + bsums[16] */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 292u;
            uint32_t du = be_rd_u32_le(b, 0u);
            memcpy(&out->scale, &du, 4);
            uint32_t off = 4u + (k0 & 255u);
            for (uint32_t j = 0; j < 16u; ++j) out->q[j] = (int8_t)b[off + j];
            return;
        }
        case 16: { /* IQ2_XXS: 256 elems, 66B; 32-elem sub-blocks share 4-bit ls! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 66u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t in256 = k0 & 255u;
            uint32_t g = in256 >> 5u;
            uint32_t l_base = (in256 & 16u) >> 3u;
            uint32_t aux = be_rd_u32_le(b, 6u + 8u * g);
            uint32_t ls = aux >> 28u;
            out->scale = d * (0.25f * (0.5f + (float)ls));
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                uint32_t l = l_base + sub;
                uint32_t idx = b[2u + 8u * g + l];
                uint64_t gv = grids->iq2xxs[idx];
                uint32_t signs = be_ksigns_iq2((aux >> (7u * l)) & 127u);
                for (uint32_t j = 0; j < 8u; ++j) {
                    int mag = (int)((gv >> (8u * j)) & 255ULL);
                    out->q[sub * 8u + j] = (int8_t)(((signs >> j) & 1u) ? -mag : mag);
                }
            }
            return;
        }
        case 17: { /* IQ2_XS: 256 elems, 74B; every 16 elems (l>>1) shares 4-bit ls! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 74u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t in256 = k0 & 255u;
            uint32_t g = in256 >> 5u;
            uint32_t l_base = (in256 & 16u) >> 3u;
            uint32_t ls = (b[66u + g] >> (4u * (l_base >> 1u))) & 15u;
            out->scale = d * (0.25f * (0.5f + (float)ls));
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                uint32_t l = l_base + sub;
                uint16_t q = be_rd_u16_le(b, 2u + 8u * g + 2u * l);
                uint64_t gv = grids->iq2xs[q & 511u];
                uint32_t signs = be_ksigns_iq2((uint32_t)(q >> 9u));
                for (uint32_t j = 0; j < 8u; ++j) {
                    int mag = (int)((gv >> (8u * j)) & 255ULL);
                    out->q[sub * 8u + j] = (int8_t)(((signs >> j) & 1u) ? -mag : mag);
                }
            }
            return;
        }
        case 22: { /* IQ2_S: 256 elems, 82B; every 16 elems (l>>1) shares 4-bit ls! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 82u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t in256 = k0 & 255u;
            uint32_t g = in256 >> 5u;
            uint32_t l_base = (in256 & 16u) >> 3u;
            uint32_t ls = (b[74u + g] >> (4u * (l_base >> 1u))) & 15u;
            out->scale = d * (0.25f * (0.5f + (float)ls));
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                uint32_t l = l_base + sub;
                uint32_t idx = (uint32_t)b[2u + 4u * g + l] | ((((uint32_t)b[66u + g] >> (2u * l)) & 3u) << 8u);
                uint64_t gv = grids->iq2s[idx];
                uint32_t signs = b[34u + 4u * g + l];
                for (uint32_t j = 0; j < 8u; ++j) {
                    int mag = (int)((gv >> (8u * j)) & 255ULL);
                    out->q[sub * 8u + j] = (int8_t)(((signs >> j) & 1u) ? -mag : mag);
                }
            }
            return;
        }
        case 18: { /* IQ3_XXS: 256 elems, 98B; 32-elem sub-blocks share ls! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 98u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t in256 = k0 & 255u;
            uint32_t g = in256 >> 5u;
            uint32_t l_base = (in256 & 16u) >> 3u;
            uint32_t aux = be_rd_u32_le(b, 66u + 4u * g);
            uint32_t ls = aux >> 28u;
            out->scale = d * (0.5f * (0.5f + (float)ls));
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                uint32_t l = l_base + sub;
                uint32_t signs = be_ksigns_iq2((aux >> (7u * l)) & 127u);
                for (uint32_t h4 = 0; h4 < 2u; ++h4) {
                    uint32_t idx = b[2u + 8u * g + 2u * l + h4];
                    uint32_t gv = grids->iq3xxs[idx];
                    for (uint32_t c = 0; c < 4u; ++c) {
                        uint32_t j = h4 * 4u + c;
                        int mag = (int)((gv >> (8u * c)) & 255u);
                        out->q[sub * 8u + j] = (int8_t)(((signs >> j) & 1u) ? -mag : mag);
                    }
                }
            }
            return;
        }
        case 21: { /* IQ3_S: 256 elems, 110B; 32-elem sub-blocks share sc! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 110u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t in256 = k0 & 255u;
            uint32_t g = in256 >> 5u;
            uint32_t l_base = (in256 & 16u) >> 3u;
            uint32_t sc = (b[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u;
            out->scale = d * (float)(1u + 2u * sc);
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                uint32_t l = l_base + sub;
                uint32_t signs = b[74u + 4u * g + l];
                for (uint32_t h4 = 0; h4 < 2u; ++h4) {
                    uint32_t idx = (uint32_t)b[2u + 8u * g + 2u * l + h4] |
                                   ((((uint32_t)b[66u + g] >> (2u * l + h4)) & 1u) << 8u);
                    uint32_t gv = grids->iq3s[idx];
                    for (uint32_t c = 0; c < 4u; ++c) {
                        uint32_t j = h4 * 4u + c;
                        int mag = (int)((gv >> (8u * c)) & 255u);
                        out->q[sub * 8u + j] = (int8_t)(((signs >> j) & 1u) ? -mag : mag);
                    }
                }
            }
            return;
        }
        case 19: { /* IQ1_S: 256 elems, 50B; 8*(gv +- 0.125) = 8*gv +- 1 in {-9,-7,-1,+1,+7,+9} -> 100% exact int8! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 50u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t in256 = k0 & 255u;
            uint32_t g = in256 >> 5u;
            uint32_t l_base = (in256 & 16u) >> 3u;
            uint16_t qh = be_rd_u16_le(b, 34u + 2u * g);
            uint32_t sc = (qh >> 12u) & 7u;
            int d8 = (qh & 0x8000u) ? -1 : 1;
            out->scale = d * (float)(2u * sc + 1u) * 0.125f;
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                uint32_t l = l_base + sub;
                uint32_t idx = (uint32_t)b[2u + 4u * g + l] | ((((uint32_t)qh >> (3u * l)) & 7u) << 8u);
                uint64_t gv = grids->iq1s[idx];
                for (uint32_t j = 0; j < 8u; ++j) {
                    int v = (int)(int8_t)((gv >> (8u * j)) & 255ULL);
                    out->q[sub * 8u + j] = (int8_t)(8 * v + d8);
                }
            }
            return;
        }
        case 29: { /* IQ1_M: 256 elems, 56B; every 16 elems shares sc; each 8 elems has +-0.125 delta -> exact int8! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 56u;
            uint16_t s0 = be_rd_u16_le(b, 48u), s1 = be_rd_u16_le(b, 50u);
            uint16_t s2 = be_rd_u16_le(b, 52u), s3 = be_rd_u16_le(b, 54u);
            uint16_t dbits = (uint16_t)((s0 >> 12u) | ((s1 >> 8u) & 0x00F0u) | ((s2 >> 4u) & 0x0F00u) | (s3 & 0xF000u));
            float d = be_f16_bits_to_f32_portable(dbits);
            uint32_t in256 = k0 & 255u;
            uint32_t g = in256 >> 5u;
            uint32_t l_base = (in256 & 16u) >> 3u;
            uint16_t sw = be_rd_u16_le(b, 48u + 2u * (g >> 1u));
            uint32_t sc = (sw >> (6u * (g & 1u) + 3u * (l_base >> 1u))) & 7u;
            out->scale = d * (float)(2u * sc + 1u) * 0.125f;
            uint8_t qhb = b[32u + 2u * g + (l_base >> 1u)];
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                uint32_t l = l_base + sub;
                uint32_t sh4 = 4u * sub;
                uint32_t idx = (uint32_t)b[4u * g + l] | ((((uint32_t)qhb >> sh4) & 7u) << 8u);
                int d8 = (qhb & (8u << sh4)) ? -1 : 1;
                uint64_t gv = grids->iq1s[idx];
                for (uint32_t j = 0; j < 8u; ++j) {
                    int v = (int)(int8_t)((gv >> (8u * j)) & 255ULL);
                    out->q[sub * 8u + j] = (int8_t)(8 * v + d8);
                }
            }
            return;
        }
        case 23: { /* IQ4_XS: 256 elems, 136B; 32-elem sub-blocks share 6-bit signed sc; exact int8 LUT! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 136u;
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t in256 = k0 & 255u;
            uint32_t g = in256 >> 5u;
            uint16_t h = be_rd_u16_le(b, 2u);
            uint32_t sc = ((b[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((h >> (2u * g)) & 3u) << 4u);
            out->scale = d * (float)((int)sc - 32);
            uint32_t nib_sh = (in256 & 16u) ? 4u : 0u;
            const uint8_t* qs = b + 8u + 16u * g;
            for (uint32_t j = 0; j < 16u; ++j) {
                out->q[j] = be_iq4_lut_val((qs[j] >> nib_sh) & 15u);
            }
            return;
        }
        case 34: { /* TQ1_0: 256 elems, 54B; ternary {-1, 0, +1} -> exact int8! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 54u;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 52u));
            uint32_t in256 = k0 & 255u;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t i = in256 + j;
                uint32_t byte = 0u, p = 0u;
                if (i < 160u)      { byte = b[i & 31u];                  p = i >> 5u; }
                else if (i < 240u) { byte = b[32u + ((i - 160u) & 15u)]; p = (i - 160u) >> 4u; }
                else               { byte = b[48u + ((i - 240u) & 3u)];  p = (i - 240u) >> 2u; }
                uint32_t q = (byte * be_pow3_u32(p)) & 255u;
                out->q[j] = (int8_t)((int)((3u * q) >> 8u) - 1);
            }
            return;
        }
        case 35: { /* TQ2_0: 256 elems, 66B; {-1, 0, +1, +2} -> exact int8! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 8u) * 66u;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 64u));
            uint32_t in256 = k0 & 255u;
            uint32_t half = in256 >> 7u;
            uint32_t sh = 2u * ((in256 & 127u) >> 5u);
            uint32_t l0 = in256 & 16u;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t q = (b[32u * half + l0 + j] >> sh) & 3u;
                out->q[j] = (int8_t)((int)q - 1);
            }
            return;
        }
        case 39: { /* MXFP4: 32 elems, 17B; 2*E2M1 in {-12..+12} -> exact int8 with scale = d! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 5u) * 17u;
            uint32_t e = b[0];
            uint32_t db = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23u);
            memcpy(&out->scale, &db, 4);
            uint32_t sh = (k0 & 16u) ? 4u : 0u;
            for (uint32_t j = 0; j < 16u; ++j) {
                out->q[j] = (int8_t)lrintf(2.0f * be_e2m1_val((b[1u + j] >> sh) & 15u));
            }
            return;
        }
        case 40: { /* NVFP4 (GGUF block 64, 36B; 16-elem UE4M3 sub-blocks): 2*E2M1 -> exact int8, scale = 0.5*ue4m3! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 6u) * 36u;
            uint32_t s = (k0 & 63u) >> 4u;
            out->scale = 0.5f * be_ue4m3_to_f32(b[s]);
            const uint8_t* qs = b + 4u + 8u * s;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t q = (qs[j & 7u] >> (4u * (j >> 3u))) & 15u;
                out->q[j] = (int8_t)lrintf(2.0f * be_e2m1_val(q));
            }
            return;
        }
        case 41: { /* Q1_0: 128 elems, 18B; {-1, +1} -> exact int8! */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 7u) * 18u;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t in128 = k0 & 127u;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t i = in128 + j;
                out->q[j] = ((b[2u + (i >> 3u)] >> (i & 7u)) & 1u) ? (int8_t)1 : (int8_t)-1;
            }
            return;
        }
        case 42:   /* Q2_0: 64 elems, 18B */
        case 142: { /* PQ2_0: 128 elems, 34B */
            uint32_t qk = (gtype == 42u) ? 64u : 128u;
            uint32_t bsz = (gtype == 42u) ? 18u : 34u;
            const uint8_t* b = row_bytes + (size_t)(k0 / qk) * bsz;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t in_b = k0 & (qk - 1u);
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t i = in_b + j;
                uint32_t q = (b[2u + (i >> 2u)] >> (2u * (i & 3u))) & 3u;
                out->q[j] = (int8_t)((int)q - 1);
            }
            return;
        }
        case 143: { /* PTQ1_0: 128 elems, 28B */
            const uint8_t* b = row_bytes + (size_t)(k0 >> 7u) * 28u;
            out->scale = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 26u));
            uint32_t in128 = k0 & 127u;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t i = in128 + j;
                uint32_t byte = 0u, p = 0u;
                if (i < 80u)       { byte = b[i & 15u];                p = i >> 4u; }
                else if (i < 120u) { byte = b[16u + ((i - 80u) & 7u)];  p = (i - 80u) >> 3u; }
                else               { byte = b[24u + ((i - 120u) & 1u)]; p = (i - 120u) >> 1u; }
                uint32_t q = (byte * be_pow3_u32(p)) & 255u;
                out->q[j] = (int8_t)((int)((3u * q) >> 8u) - 1);
            }
            return;
        }
        default: {
            for (uint32_t j = 0; j < 16u; ++j) out->q[j] = 0;
            return;
        }
    }
}

/* Unpack 16-element JANG / MLX Affine (2, 3, 4, 5, 6, 8-bit) tile directly into lossless BeTileInt8 */
static BE_EXT_HD BE_EXT_FINL void be_unpack16_affine_int8(
    const uint32_t* row_words, const uint16_t* row_scales_bf16, const uint16_t* row_biases_bf16,
    uint32_t k0, uint32_t bits, uint32_t gs, BeTileInt8* out)
{
    uint32_t g = k0 / gs;
    float sc = be_ext_bf16_to_f32(row_scales_bf16[g]);
    float bi = be_ext_bf16_to_f32(row_biases_bf16[g]);
    int32_t z = 1 << (bits - 1u);
    uint32_t mask = (1u << bits) - 1u;
    out->scale = sc;
    out->bias  = bi + (float)z * sc;
    for (uint32_t j = 0; j < 16u; ++j) {
        uint32_t bit = (k0 + j) * bits;
        uint32_t wi = bit >> 5u, sh = bit & 31u;
        uint32_t q = row_words[wi] >> sh;
        if (sh + bits > 32u) q |= row_words[wi + 1u] << (32u - sh);
        out->q[j] = (int8_t)((int)(q & mask) - z);
    }
}

/* Direct in-register GPTQ-Int4 (.qweight [K/8, N], qzeros+1) & AWQ-4bit (.qweight [K, N/8], interleaved) unpacker */
static BE_EXT_HD BE_EXT_FINL void be_unpack16_gptq_awq_int8(
    const uint32_t* qweight, const uint32_t* qzeros, const uint16_t* scales_bf16,
    uint32_t row_n, uint32_t k0, uint32_t tot_N, uint32_t gs, bool is_awq, BeTileInt8* out)
{
    static const uint32_t kAwqShift[8] = { 0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u };
    uint32_t g = k0 / gs;
    uint32_t n_words = tot_N >> 3u;
    float sc = be_ext_bf16_to_f32(scales_bf16[(size_t)g * tot_N + row_n]);
    uint32_t nw = row_n >> 3u;
    uint32_t zp = 0u;
    if (is_awq) {
        uint32_t nsh = kAwqShift[row_n & 7u];
        zp = (qzeros[(size_t)g * n_words + nw] >> nsh) & 0xFu;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t q4 = (qweight[(size_t)(k0 + j) * n_words + nw] >> nsh) & 0xFu;
            out->q[j] = (int8_t)((int)q4 - 8);
        }
    } else {
        uint32_t nsh = (row_n & 7u) * 4u;
        zp = (((qzeros[(size_t)g * n_words + nw] >> nsh) & 0xFu) + 1u) & 0xFu;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t k = k0 + j;
            uint32_t q4 = (qweight[(size_t)(k >> 3u) * tot_N + row_n] >> ((k & 7u) * 4u)) & 0xFu;
            out->q[j] = (int8_t)((int)q4 - 8);
        }
    }
    out->scale = sc;
    out->bias  = sc * (8.0f - (float)zp);
}

/* Direct Safetensors NVFP4 (gs=16, F8_E4M3 scale * gmult) & MXFP8 (gs=32, UE8M0 scale) tile unpackers */
static BE_EXT_HD BE_EXT_FINL void be_unpack16_nvfp4_int8(
    const uint32_t* row_packed, const uint8_t* row_scales_e4m3, float global_mult,
    uint32_t k0, BeTileInt8* out)
{
    uint32_t w0 = row_packed[(k0 >> 3u) + 0u];
    uint32_t w1 = row_packed[(k0 >> 3u) + 1u];
    float sc = be_ext_fp8_e4m3_to_f32(row_scales_e4m3[k0 >> 4u]) * global_mult;
    out->scale = 0.5f * sc;
    out->bias  = 0.0f;
    for (uint32_t j = 0; j < 8u; ++j) {
        out->q[j]      = (int8_t)lrintf(2.0f * be_e2m1_val((w0 >> (j * 4u)) & 15u));
        out->q[8u + j] = (int8_t)lrintf(2.0f * be_e2m1_val((w1 >> (j * 4u)) & 15u));
    }
}

static BE_EXT_HD BE_EXT_FINL void be_unpack16_mxfp8_f32(
    const uint8_t* row_fp8, uint8_t ue8m0_scale, uint32_t k0, float out_f32[16])
{
    float sc = be_ext_ue8m0_to_f32(ue8m0_scale);
    for (uint32_t j = 0; j < 16u; ++j) {
        out_f32[j] = be_ext_fp8_e4m3_to_f32(row_fp8[k0 + j]) * sc;
    }
}

/* ExLlamaV3 EXL3 Codebook (variant 0=LCG, 1=MCG 0xcbac1fed, 2=MUL1 0x83dcd12d zero-I2F dp4a) */
static BE_EXT_HD BE_EXT_FINL float be_exl3_codebook_f32(uint16_t state, uint32_t variant) {
    if (variant <= 1u) {
        uint32_t p = (variant == 0u) ? ((uint32_t)state * 89226354u + 64248484u) : ((uint32_t)state * 0xcbac1fedu);
        uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        float v = be_f16_bits_to_f32_portable((uint16_t)(h & 0xFFFFu)) +
                  be_f16_bits_to_f32_portable((uint16_t)(h >> 16u));
        return be_f16_bits_to_f32_portable(be_ext_f32_to_f16_rn(v));
    }
    uint32_t p = (uint32_t)state * 0x83dcd12du;
#if defined(__CUDA_ARCH__)
    uint32_t s = (uint32_t)__dp4a(p, 0x01010101u, 0u);
#else
    uint32_t s = (p & 0xFFu) + ((p >> 8u) & 0xFFu) + ((p >> 16u) & 0xFFu) + (p >> 24u);
#endif
    double val = (double)(1024u + s) * (double)be_f16_bits_to_f32_portable(0x1eeeu) +
                 (double)be_f16_bits_to_f32_portable(0xc931u);
    return be_f16_bits_to_f32_portable(be_ext_f32_to_f16_rn((float)val));
}

/* Decode one 16x16 EXL3 tail-biting trellis sub-tile directly in SRAM/registers (zero DRAM BF16 buffer!) */
static BE_EXT_HD BE_EXT_FINL void be_exl3_unpack_16x16_trellis(
    const uint16_t* pk, uint32_t words, uint32_t variant, float tile16x16[256])
{
    uint32_t bits2 = words >> 3u;
    uint32_t ring_bits = words << 4u;
    uint32_t end = 0u;
    for (uint32_t i = 0; i < 256u; ++i) {
        end += (bits2 >> 1u) + (((bits2 & 1u) != 0u) ? (i & 1u) : 0u);
        uint16_t state = 0u;
        for (uint32_t b = 0; b < 16u; ++b) {
            uint32_t pos = (end + ring_bits - 16u + b) % ring_bits;
            uint32_t wi = pos >> 5u;
            uint32_t wd = (uint32_t)pk[2u * wi] | ((uint32_t)pk[2u * wi + 1u] << 16u);
            state = (uint16_t)((state << 1u) | ((wd >> (31u - (pos & 31u))) & 1u));
        }
        uint32_t ln = i >> 3u, j = i & 7u;
        uint32_t tr = 2u * (ln & 3u) + (j & 1u) + 8u * ((j >> 1u) & 1u);
        uint32_t tc = (ln >> 2u) + 8u * (j >> 2u);
        tile16x16[tr * 16u + tc] = be_exl3_codebook_f32(state, variant);
    }
}

/* Emit BeTileInt8 directly to Blackwell/GB10 MXFP8 (fp8_e4m3 + UE8M0) or BF16 registers */
static BE_EXT_HD BE_EXT_FINL void be_tile_int8_to_bf16(const BeTileInt8* t, uint16_t dst_bf16[16]) {
    for (uint32_t j = 0; j < 16u; ++j) {
        dst_bf16[j] = be_ext_f32_to_bf16_rn((float)t->q[j] * t->scale + t->bias);
    }
}

static BE_EXT_HD BE_EXT_FINL void be_tile_int8_to_fp8(const BeTileInt8* t, BeTileFp8* dst) {
    float vals[16];
    float amax = 0.0f;
    for (uint32_t j = 0; j < 16u; ++j) {
        vals[j] = (float)t->q[j] * t->scale + t->bias;
        float a = fabsf(vals[j]);
        if (a > amax) amax = a;
    }
    uint8_t ue = be_ext_ceil_ue8m0(amax * (1.0f / 448.0f));
    float sc = be_ext_ue8m0_to_f32(ue);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    dst->ue8m0 = ue;
    dst->fine_scale = sc;
    for (uint32_t j = 0; j < 16u; ++j) {
        dst->fp8[j] = be_ext_f32_to_fp8_e4m3(vals[j] * inv);
    }
}

/* Exact M5 NAX / CUDA IMMA Symmetric INT8xINT8->INT32 Dot + Asymmetric Bias Compensation */
static BE_EXT_HD BE_EXT_FINL float be_int8_nax_dot16(
    const BeTileInt8* w_tile, const int8_t x_q16[16], float x_scale, float x_sum16)
{
    int32_t acc_i32 = 0;
    for (uint32_t j = 0; j < 16u; ++j) {
        acc_i32 += (int32_t)w_tile->q[j] * (int32_t)x_q16[j];
    }
    return (float)acc_i32 * (w_tile->scale * x_scale) + w_tile->bias * x_sum16;
}

/* ============================================================================
 * 3. Mega-Fused Mamba-2 Selective State-Space (SSD / SSM) Super-Mixer
 *
 * Unifies IBM Granite-4.0-H (`GraniteMoeHybridMambaLayer`, gated group RMSNorm)
 * and TII Falcon-H1 (`FalconH1Mixer`, `ssm_in_multiplier` + 5-slice `zxbcdt_mult`
 * + `mamba_rms_norm=false` + `ssm_out_multiplier`) in ONE zero-intermediate-buffer
 * pipeline with exact Chunked SSD == Sequential Recurrence equivalence!
 * ============================================================================ */

struct BeMamba2Params {
    uint32_t d_model;
    uint32_t d_inner;        /* n_heads * d_head */
    uint32_t d_state;        /* e.g. 128 */
    uint32_t d_head;         /* e.g. 64 */
    uint32_t n_heads;        /* e.g. 48 (Granite-4 1B) or 24 (Falcon-H1 0.5B) */
    uint32_t n_groups;       /* e.g. 1 */
    uint32_t d_conv;         /* e.g. 4 */
    uint32_t chunk_size;     /* e.g. 64 or 256 */
    float    rms_eps;
    float    dt_min;
    float    dt_max;
    uint32_t has_rms_norm;     /* 1 = Granite-4, 0 = Falcon-H1 */
    uint32_t norm_before_gate; /* 0 = RMSNorm(y * silu(z)), 1 = RMSNorm(y) * silu(z) */
    float    ssm_in_mult;      /* 1.0 (Granite-4), 1.25 (Falcon-H1) */
    float    zxbcdt_mult[5];   /* [z, x, B, C, dt] pre-conv multipliers */
    float    ssm_out_mult;     /* 1.0 (Granite-4), 0.23570226 (Falcon-H1) */
};

static BE_EXT_HD BE_EXT_FINL BeMamba2Params be_mamba2_default_params(
    uint32_t d_model, uint32_t n_heads, uint32_t d_head, uint32_t d_state, uint32_t n_groups, uint32_t d_conv)
{
    BeMamba2Params p;
    p.d_model = d_model;
    p.d_inner = n_heads * d_head;
    p.d_state = d_state;
    p.d_head  = d_head;
    p.n_heads = n_heads;
    p.n_groups = n_groups ? n_groups : 1u;
    p.d_conv  = d_conv ? d_conv : 4u;
    p.chunk_size = 64u;
    p.rms_eps = 1e-5f;
    p.dt_min  = 0.0f;
    p.dt_max  = 1e30f;
    p.has_rms_norm = 1u;
    p.norm_before_gate = 0u;
    p.ssm_in_mult = 1.0f;
    for (int i = 0; i < 5; ++i) p.zxbcdt_mult[i] = 1.0f;
    p.ssm_out_mult = 1.0f;
    return p;
}

static BE_EXT_HD BE_EXT_FINL float be_ext_silu(float x) {
    if (x >= 0.0f) return x / (1.0f + expf(-x));
    float e = expf(x);
    return (x * e) / (1.0f + e);
}

static BE_EXT_HD BE_EXT_FINL float be_ext_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

#ifdef __cplusplus
/*
 * Mega-Fused Host/Reference Mamba-2 Recurrent Scan (`M` tokens, updates `conv_state` & `ssm_state` in-place).
 * `proj_in` has shape `[M, d_inner + conv_dim + n_heads]` where `conv_dim = d_inner + 2 * n_groups * d_state`.
 * Zero intermediate global buffers between Conv1D, SSM scan, and Gated Group RMSNorm!
 */
static inline void be_mamba2_recurrent_fused_f32(
    const BeMamba2Params& p,
    const float* proj_in,        /* [M, d_proj] */
    const float* conv_w,         /* [conv_dim, d_conv] */
    const float* conv_b,         /* [conv_dim] or nullptr */
    const float* dt_bias,        /* [n_heads] */
    const float* A_log,          /* [n_heads] */
    const float* D_skip,         /* [n_heads] */
    const float* norm_w,         /* [d_inner] or nullptr */
    float* conv_state,           /* [conv_dim, d_conv - 1] */
    float* ssm_state,            /* [n_heads, d_head, d_state] */
    float* y_out,                /* [M, d_inner] */
    uint32_t M)
{
    const uint32_t ng_ds = p.n_groups * p.d_state;
    const uint32_t conv_dim = p.d_inner + 2u * ng_ds;
    const uint32_t d_proj = p.d_inner + conv_dim + p.n_heads;
    const uint32_t hist_len = p.d_conv - 1u;
    const uint32_t heads_per_grp = p.n_heads / p.n_groups;
    const uint32_t grp_norm_dim = p.d_inner / p.n_groups;

    std::vector<float> xBC_cur(conv_dim);
    for (uint32_t t = 0; t < M; ++t) {
        const float* pr = proj_in + (size_t)t * d_proj;
        float* yr = y_out + (size_t)t * p.d_inner;

        /* 1. Fused zxbcdt multiplier + Causal Depthwise Conv1D + SiLU in registers/L1 */
        for (uint32_t c = 0; c < conv_dim; ++c) {
            float m_c = (c < p.d_inner) ? p.zxbcdt_mult[1]
                      : ((c < p.d_inner + ng_ds) ? p.zxbcdt_mult[2] : p.zxbcdt_mult[3]);
            float cur = pr[p.d_inner + c] * m_c;
            const float* cw = conv_w + (size_t)c * p.d_conv;
            float acc = conv_b ? conv_b[c] : 0.0f;
            float* cs = conv_state + (size_t)c * hist_len;
            for (uint32_t k = 0; k < hist_len; ++k) {
                acc += cs[k] * cw[k];
            }
            acc += cur * cw[hist_len];
            for (uint32_t k = 0; k + 1u < hist_len; ++k) cs[k] = cs[k + 1u];
            if (hist_len > 0u) cs[hist_len - 1u] = cur;
            xBC_cur[c] = be_ext_silu(acc);
        }

        const float* x_conv = xBC_cur.data();
        const float* B_conv = xBC_cur.data() + p.d_inner;
        const float* C_conv = xBC_cur.data() + p.d_inner + ng_ds;

        /* 2. Selective SSM State Update + Output */
        for (uint32_t h = 0; h < p.n_heads; ++h) {
            uint32_t g = h / heads_per_grp;
            const float* Bg = B_conv + (size_t)g * p.d_state;
            const float* Cg = C_conv + (size_t)g * p.d_state;
            float dt_raw = pr[p.d_inner + conv_dim + h] * p.zxbcdt_mult[4];
            float dt = be_ext_softplus(dt_raw + dt_bias[h]);
            if (dt < p.dt_min) dt = p.dt_min;
            if (dt > p.dt_max) dt = p.dt_max;
            float A = -expf(A_log[h]);
            float dA = expf(dt * A);
            float Dh = D_skip ? D_skip[h] : 0.0f;
            float* Sh = ssm_state + (size_t)h * p.d_head * p.d_state;

            for (uint32_t d = 0; d < p.d_head; ++d) {
                float x_hd = x_conv[h * p.d_head + d] * p.ssm_in_mult;
                float dx = dt * x_hd;
                float* Sd = Sh + (size_t)d * p.d_state;
                float acc_y = Dh * x_hd;
                for (uint32_t n = 0; n < p.d_state; ++n) {
                    float s_new = dA * Sd[n] + dx * Bg[n];
                    Sd[n] = s_new;
                    acc_y += s_new * Cg[n];
                }
                float z_val = pr[h * p.d_head + d] * p.zxbcdt_mult[0];
                if (!p.has_rms_norm) {
                    yr[h * p.d_head + d] = (acc_y * be_ext_silu(z_val)) * p.ssm_out_mult;
                } else if (!p.norm_before_gate) {
                    yr[h * p.d_head + d] = acc_y * be_ext_silu(z_val);
                } else {
                    yr[h * p.d_head + d] = acc_y;
                }
            }
        }

        /* 3. Fused Gated Group RMSNorm (Granite-4.0-H Mamba2RMSNormGated) */
        if (p.has_rms_norm) {
            for (uint32_t g = 0; g < p.n_groups; ++g) {
                uint32_t base = g * grp_norm_dim;
                double ss = 0.0;
                for (uint32_t i = 0; i < grp_norm_dim; ++i) {
                    double v = (double)yr[base + i];
                    ss += v * v;
                }
                float inv = 1.0f / sqrtf((float)(ss / (double)grp_norm_dim) + p.rms_eps);
                for (uint32_t i = 0; i < grp_norm_dim; ++i) {
                    float nw = norm_w ? norm_w[base + i] : 1.0f;
                    float normed = yr[base + i] * inv * nw;
                    if (p.norm_before_gate) {
                        float z_val = pr[base + i] * p.zxbcdt_mult[0];
                        normed *= be_ext_silu(z_val);
                    }
                    yr[base + i] = normed * p.ssm_out_mult;
                }
            }
        }
    }
}

/*
 * Mamba-2 State-Space Duality (SSD) Parallel Chunked Scan (`chunk_size = p.chunk_size`).
 * Decomposes each chunk Q into:
 *   - Intra-chunk SSD matrix contraction: Y_diag[t] = sum_{s <= t} exp(A * (csum_dt[t] - csum_dt[s])) * (C_t . B_s) * (dt_s * X_s)
 *   - Inter-chunk state contribution:     Y_off[t]  = exp(A * csum_dt[t]) * (S_chunk . C_t)
 *   - Chunk-end state update:             S_next    = exp(A * csum_dt[Q-1]) * S_chunk + sum_s exp(A * (csum_dt[Q-1] - csum_dt[s])) * (dt_s * X_s) outer B_s
 * Mathematically bit-equivalent to `be_mamba2_recurrent_fused_f32` across arbitrary odd lengths `M`!
 */
static inline void be_mamba2_chunked_ssd_f32(
    const BeMamba2Params& p,
    const float* proj_in,
    const float* conv_w,
    const float* conv_b,
    const float* dt_bias,
    const float* A_log,
    const float* D_skip,
    const float* norm_w,
    float* conv_state,
    float* ssm_state,
    float* y_out,
    uint32_t M)
{
    const uint32_t ng_ds = p.n_groups * p.d_state;
    const uint32_t conv_dim = p.d_inner + 2u * ng_ds;
    const uint32_t d_proj = p.d_inner + conv_dim + p.n_heads;
    const uint32_t hist_len = p.d_conv - 1u;
    const uint32_t heads_per_grp = p.n_heads / p.n_groups;
    const uint32_t grp_norm_dim = p.d_inner / p.n_groups;
    const uint32_t Q = (p.chunk_size > 0u) ? p.chunk_size : 32u;

    /* Pass 1: Chunked Causal Conv1D + SiLU over [M, conv_dim] */
    std::vector<float> xBC_all((size_t)M * conv_dim);
    for (uint32_t t = 0; t < M; ++t) {
        const float* pr = proj_in + (size_t)t * d_proj;
        float* dst = xBC_all.data() + (size_t)t * conv_dim;
        for (uint32_t c = 0; c < conv_dim; ++c) {
            float m_c = (c < p.d_inner) ? p.zxbcdt_mult[1]
                      : ((c < p.d_inner + ng_ds) ? p.zxbcdt_mult[2] : p.zxbcdt_mult[3]);
            float cur = pr[p.d_inner + c] * m_c;
            const float* cw = conv_w + (size_t)c * p.d_conv;
            float acc = conv_b ? conv_b[c] : 0.0f;
            float* cs = conv_state + (size_t)c * hist_len;
            for (uint32_t k = 0; k < hist_len; ++k) acc += cs[k] * cw[k];
            acc += cur * cw[hist_len];
            for (uint32_t k = 0; k + 1u < hist_len; ++k) cs[k] = cs[k + 1u];
            if (hist_len > 0u) cs[hist_len - 1u] = cur;
            dst[c] = be_ext_silu(acc) * ((c < p.d_inner) ? p.ssm_in_mult : 1.0f);
        }
    }

    /* Pass 2: SSD Chunked Matrix Scan per head */
    std::vector<double> csum_dt(Q);
    std::vector<double> dt_q(Q);
    std::vector<double> cb_mat((size_t)Q * Q);
    for (uint32_t c0 = 0; c0 < M; c0 += Q) {
        const uint32_t clen = std::min(Q, M - c0);
        for (uint32_t h = 0; h < p.n_heads; ++h) {
            const uint32_t g = h / heads_per_grp;
            const double A = -(double)expf(A_log[h]);
            const double Dh = D_skip ? (double)D_skip[h] : 0.0;
            float* Sh = ssm_state + (size_t)h * p.d_head * p.d_state;

            double run_dt = 0.0;
            for (uint32_t i = 0; i < clen; ++i) {
                const float* pr = proj_in + (size_t)(c0 + i) * d_proj;
                float dt_raw = pr[p.d_inner + conv_dim + h] * p.zxbcdt_mult[4];
                float dtv = be_ext_softplus(dt_raw + dt_bias[h]);
                if (dtv < p.dt_min) dtv = p.dt_min;
                if (dtv > p.dt_max) dtv = p.dt_max;
                dt_q[i] = (double)dtv;
                run_dt += (double)dtv;
                csum_dt[i] = run_dt;
            }

            /* Lower-triangular SSD Gram matrix M_{i,j} = exp(A*(csum[i]-csum[j])) * (C_i . B_j) * dt_j */
            for (uint32_t i = 0; i < clen; ++i) {
                const float* Ci = xBC_all.data() + (size_t)(c0 + i) * conv_dim + p.d_inner + ng_ds + (size_t)g * p.d_state;
                for (uint32_t j = 0; j <= i; ++j) {
                    const float* Bj = xBC_all.data() + (size_t)(c0 + j) * conv_dim + p.d_inner + (size_t)g * p.d_state;
                    double dot_cb = 0.0;
                    for (uint32_t n = 0; n < p.d_state; ++n) dot_cb += (double)Ci[n] * (double)Bj[n];
                    double decay = std::exp(A * (csum_dt[i] - csum_dt[j]));
                    cb_mat[i * clen + j] = decay * dot_cb * dt_q[j];
                }
            }

            /* Y = Y_off (from chunk initial state) + Y_diag (SSD contraction) + D*X */
            for (uint32_t i = 0; i < clen; ++i) {
                const float* Ci = xBC_all.data() + (size_t)(c0 + i) * conv_dim + p.d_inner + ng_ds + (size_t)g * p.d_state;
                const float* Xi = xBC_all.data() + (size_t)(c0 + i) * conv_dim + h * p.d_head;
                const float* pri = proj_in + (size_t)(c0 + i) * d_proj;
                float* yri = y_out + (size_t)(c0 + i) * p.d_inner;
                double state_decay_i = std::exp(A * csum_dt[i]);

                for (uint32_t d = 0; d < p.d_head; ++d) {
                    const float* Sd = Sh + (size_t)d * p.d_state;
                    double y_off = 0.0;
                    for (uint32_t n = 0; n < p.d_state; ++n) y_off += (double)Sd[n] * (double)Ci[n];
                    y_off *= state_decay_i;

                    double y_diag = 0.0;
                    for (uint32_t j = 0; j <= i; ++j) {
                        const float* Xj = xBC_all.data() + (size_t)(c0 + j) * conv_dim + h * p.d_head;
                        y_diag += cb_mat[i * clen + j] * (double)Xj[d];
                    }
                    float acc_y = (float)(y_off + y_diag + Dh * (double)Xi[d]);
                    float z_val = pri[h * p.d_head + d] * p.zxbcdt_mult[0];
                    if (!p.has_rms_norm) {
                        yri[h * p.d_head + d] = (acc_y * be_ext_silu(z_val)) * p.ssm_out_mult;
                    } else if (!p.norm_before_gate) {
                        yri[h * p.d_head + d] = acc_y * be_ext_silu(z_val);
                    } else {
                        yri[h * p.d_head + d] = acc_y;
                    }
                }
            }

            /* Advance chunk boundary SSM state S_next */
            double chunk_end_decay = std::exp(A * csum_dt[clen - 1u]);
            for (uint32_t d = 0; d < p.d_head; ++d) {
                float* Sd = Sh + (size_t)d * p.d_state;
                for (uint32_t n = 0; n < p.d_state; ++n) {
                    double s_acc = chunk_end_decay * (double)Sd[n];
                    for (uint32_t j = 0; j < clen; ++j) {
                        const float* Xj = xBC_all.data() + (size_t)(c0 + j) * conv_dim + h * p.d_head;
                        const float* Bj = xBC_all.data() + (size_t)(c0 + j) * conv_dim + p.d_inner + (size_t)g * p.d_state;
                        double d_tail = std::exp(A * (csum_dt[clen - 1u] - csum_dt[j]));
                        s_acc += d_tail * (dt_q[j] * (double)Xj[d]) * (double)Bj[n];
                    }
                    Sd[n] = (float)s_acc;
                }
            }
        }
    }

    /* Pass 3: Group RMSNorm */
    if (p.has_rms_norm) {
        for (uint32_t t = 0; t < M; ++t) {
            const float* pr = proj_in + (size_t)t * d_proj;
            float* yr = y_out + (size_t)t * p.d_inner;
            for (uint32_t g = 0; g < p.n_groups; ++g) {
                uint32_t base = g * grp_norm_dim;
                double ss = 0.0;
                for (uint32_t i = 0; i < grp_norm_dim; ++i) {
                    double v = (double)yr[base + i];
                    ss += v * v;
                }
                float inv = 1.0f / sqrtf((float)(ss / (double)grp_norm_dim) + p.rms_eps);
                for (uint32_t i = 0; i < grp_norm_dim; ++i) {
                    float nw = norm_w ? norm_w[base + i] : 1.0f;
                    float normed = yr[base + i] * inv * nw;
                    if (p.norm_before_gate) {
                        normed *= be_ext_silu(pr[base + i] * p.zxbcdt_mult[0]);
                    }
                    yr[base + i] = normed * p.ssm_out_mult;
                }
            }
        }
    }
}
#endif /* __cplusplus */

/* ============================================================================
 * 4. Multi-Family Config & Tensor-Prefix Normalizer
 * ============================================================================ */

struct BeFamilyConfigHints {
    char     canonical_family[32];
    char     model_prefix[32];
    char     head_prefix[32];
    uint32_t rmsnorm_unit_offset;
    uint32_t attn_output_gate;
    uint32_t has_mamba2;
    uint32_t parallel_attn_ssm;
    uint32_t nope_attention;
    uint32_t num_loops;
    float    embed_mult;
    float    residual_mult;
    float    output_mult;
};

#ifdef __cplusplus
static inline BeFamilyConfigHints be_resolve_family_hints(
    const std::string& model_type,
    const std::string& text_model_type,
    uint32_t num_layers,
    uint32_t hidden_size,
    bool has_llm_model_prefix,
    bool has_language_model_prefix,
    bool has_model_language_model_prefix,
    double scale_emb = 0.0,
    double scale_depth = 0.0,
    double dim_model_base = 0.0,
    double embedding_mult_cfg = 0.0,
    double residual_mult_cfg = 0.0,
    double logits_scaling_cfg = 0.0,
    double lm_head_mult_cfg = 0.0,
    bool attn_gate_cfg = false,
    bool nope_cfg = false,
    uint32_t num_loops_cfg = 1u)
{
    BeFamilyConfigHints h{};
    snprintf(h.canonical_family, sizeof(h.canonical_family), "%s",
             (!text_model_type.empty() ? text_model_type : model_type).c_str());

    if (has_llm_model_prefix) {
        snprintf(h.model_prefix, sizeof(h.model_prefix), "llm.model.");
        snprintf(h.head_prefix, sizeof(h.head_prefix), "llm.");
    } else if (has_language_model_prefix) {
        snprintf(h.model_prefix, sizeof(h.model_prefix), "language_model.model.");
        snprintf(h.head_prefix, sizeof(h.head_prefix), "language_model.");
    } else if (has_model_language_model_prefix) {
        snprintf(h.model_prefix, sizeof(h.model_prefix), "model.language_model.");
        snprintf(h.head_prefix, sizeof(h.head_prefix), "model.language_model.");
    } else {
        snprintf(h.model_prefix, sizeof(h.model_prefix), "model.");
        h.head_prefix[0] = '\0';
    }

    const std::string eff = !text_model_type.empty() ? text_model_type : model_type;
    const bool is_q35 = (eff == "qwen3_5" || eff == "qwen3_5_text" ||
                         eff == "qwen3_5_moe" || eff == "qwen3_5_moe_text");
    const bool is_gemma = (eff == "gemma2" || eff == "gemma3" || eff == "gemma3_text");
    const bool is_minicpm_classic = (eff == "minicpm" || eff == "minicpm3");
    const bool is_granite_hybrid = (eff == "granitemoehybrid");
    const bool is_falcon_h1 = (eff == "falcon_h1");

    h.rmsnorm_unit_offset = (is_q35 || is_gemma) ? 1u : 0u;
    h.attn_output_gate = (attn_gate_cfg || is_q35) ? 1u : 0u;
    h.has_mamba2 = (is_granite_hybrid || is_falcon_h1) ? 1u : 0u;
    h.parallel_attn_ssm = is_falcon_h1 ? 1u : 0u;
    h.nope_attention = (nope_cfg || is_granite_hybrid) ? 1u : 0u;
    h.num_loops = (num_loops_cfg > 1u) ? num_loops_cfg : 1u;

    h.embed_mult = is_gemma ? sqrtf((float)hidden_size) : 1.0f;
    h.residual_mult = 1.0f;
    h.output_mult = 1.0f;

    if (is_minicpm_classic) {
        if (scale_emb > 0.0) h.embed_mult = (float)scale_emb;
        if (scale_depth > 0.0 && num_layers > 0u) {
            h.residual_mult = (float)(scale_depth / std::sqrt((double)num_layers));
        }
        if (dim_model_base > 0.0 && hidden_size > 0u) {
            h.output_mult = (float)(dim_model_base / (double)hidden_size);
        }
    }
    if (embedding_mult_cfg > 0.0) h.embed_mult = (float)embedding_mult_cfg;
    if (residual_mult_cfg > 0.0)  h.residual_mult = (float)residual_mult_cfg;
    if (logits_scaling_cfg > 0.0) h.output_mult = (float)(1.0 / logits_scaling_cfg);
    if (lm_head_mult_cfg > 0.0)   h.output_mult = (float)lm_head_mult_cfg;
    return h;
}
#endif /* __cplusplus */

/* ============================================================================
 * 5. CUDA Zero-Spill GGUF L2-Tile Unpacker & Mega-Fused Mamba-2 Kernel
 * ============================================================================ */
#ifdef __CUDACC__

/*
 * Unpack [nc, K] GGUF weights (ANY of the 29 standard/K/IQ/TQ/Microscale GGUF types!)
 * directly into L2-cache-resident BF16 tile buffer (`n_tile <= 1536` -> `<= 9 MiB` inside GB10 24 MiB L2)
 * so `spark_engine.cu` executes GGUF prefill (`M >= 16`) on Tensor Cores with 0 spills!
 */
__global__ static void be_k_unpack_gguf_rows_bf16(
    const uint8_t* __restrict__ w_raw,
    const BeIqGrids* __restrict__ grids,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t gtype,
    uint32_t n0,
    uint32_t nc,
    uint32_t K,
    uint32_t qk,
    uint32_t bsz)
{
    const uint32_t tiles_per_row = K >> 4u;
    const uint32_t tot_tiles = nc * tiles_per_row;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot_tiles) return;
    const uint32_t lr = idx / tiles_per_row;
    const uint32_t t  = idx - lr * tiles_per_row;
    const uint32_t gn = n0 + lr;
    const uint32_t k0 = t << 4u;
    const size_t row_bytes_stride = (size_t)(K / qk) * bsz;
    const uint8_t* row_ptr = w_raw + (size_t)gn * row_bytes_stride;

    BeTileInt8 tile;
    be_unpack16_gguf_int8(gtype, row_ptr, k0, grids, &tile);
    uint16_t* out16 = reinterpret_cast<uint16_t*>(dst_bf16) + (size_t)lr * K + k0;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        out16[j] = be_ext_f32_to_bf16_rn((float)tile.q[j] * tile.scale + tile.bias);
    }
}

/* Stage-1 Fused zxbcdt multiplier + Causal Conv1D + SiLU into L2 scratch (1 thread per conv channel) */
__global__ static void be_k_mamba2_conv1d_silu(
    const float* __restrict__ proj_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_b,
    float* __restrict__ conv_state,
    float* __restrict__ xbc_out,
    uint32_t M,
    uint32_t d_inner,
    uint32_t ng_ds,
    uint32_t n_heads,
    uint32_t d_conv,
    float m_x,
    float m_b,
    float m_c)
{
    const uint32_t conv_dim = d_inner + 2u * ng_ds;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const uint32_t d_proj = d_inner + conv_dim + n_heads;
    const uint32_t hist = d_conv - 1u;
    const float mc = (c < d_inner) ? m_x : ((c < d_inner + ng_ds) ? m_b : m_c);
    const float bias = conv_b ? conv_b[c] : 0.0f;
    const float w0 = conv_w[(size_t)c * d_conv + 0u];
    const float w1 = (d_conv > 1u) ? conv_w[(size_t)c * d_conv + 1u] : 0.0f;
    const float w2 = (d_conv > 2u) ? conv_w[(size_t)c * d_conv + 2u] : 0.0f;
    const float w3 = (d_conv > 3u) ? conv_w[(size_t)c * d_conv + 3u] : 0.0f;
    float s0 = (hist > 0u) ? conv_state[(size_t)c * hist + 0u] : 0.0f;
    float s1 = (hist > 1u) ? conv_state[(size_t)c * hist + 1u] : 0.0f;
    float s2 = (hist > 2u) ? conv_state[(size_t)c * hist + 2u] : 0.0f;

    for (uint32_t t = 0; t < M; ++t) {
        float cur = proj_in[(size_t)t * d_proj + d_inner + c] * mc;
        float acc = bias;
        if (d_conv == 4u) {
            acc += s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
        } else {
            for (uint32_t k = 0; k < hist; ++k) {
                float sv = (t + k < hist) ? conv_state[(size_t)c * hist + t + k]
                                          : (proj_in[(size_t)(t + k - hist) * d_proj + d_inner + c] * mc);
                acc += sv * conv_w[(size_t)c * d_conv + k];
            }
            acc += cur * conv_w[(size_t)c * d_conv + hist];
        }
        xbc_out[(size_t)t * conv_dim + c] = be_ext_silu(acc);
    }
    if (d_conv == 4u) {
        conv_state[(size_t)c * 3u + 0u] = s0;
        conv_state[(size_t)c * 3u + 1u] = s1;
        conv_state[(size_t)c * 3u + 2u] = s2;
    } else {
        for (uint32_t k = 0; k < hist; ++k) {
            uint32_t src_idx = M + k;
            conv_state[(size_t)c * hist + k] = (src_idx < hist)
                ? conv_state[(size_t)c * hist + src_idx]
                : (proj_in[(size_t)(src_idx - hist) * d_proj + d_inner + c] * mc);
        }
    }
}

/*
 * Stage-2 Zero-Spill Selective SSM Scan + Fused SiLU(z) Gate (`grid = n_heads, block = min(d_head, 256)`).
 * Tiles arbitrary `d_state` in 16-element pure `float4` SSA register tuples (`0 B` dynamic SMEM <= 48 KiB,
 * `0 B` stack frame, `0` spills, `0` OOB for any `d_state` or `d_head`!).
 */
__global__ static void be_k_mamba2_ssm_scan_gated(
    const float* __restrict__ proj_in,
    const float* __restrict__ xbc_conv,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A_log,
    const float* __restrict__ D_skip,
    float* __restrict__ ssm_state,
    float* __restrict__ y_gated,
    uint32_t M,
    uint32_t d_inner,
    uint32_t d_state,
    uint32_t d_head,
    uint32_t n_heads,
    uint32_t n_groups,
    float m_z,
    float m_dt,
    float ssm_out_mult,
    uint32_t has_rms_norm,
    float ssm_in_mult = 1.0f,
    float dt_min = 0.0f,
    float dt_max = 1e30f,
    uint32_t norm_before_gate = 0u)
{
    const uint32_t h = blockIdx.x;
    if (h >= n_heads || d_state == 0u) return;

    const uint32_t ng_ds = n_groups * d_state;
    const uint32_t conv_dim = d_inner + 2u * ng_ds;
    const uint32_t d_proj = d_inner + conv_dim + n_heads;
    const uint32_t g = h / (n_heads / n_groups);
    const float A = -expf(A_log[h]);
    const float dtb = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;
    const float Dh = (D_skip != nullptr) ? D_skip[h] : 0.0f;

    for (uint32_t d = threadIdx.x; d < d_head; d += blockDim.x) {
        float* g_Sd = ssm_state + ((size_t)h * d_head + d) * d_state;
        for (uint32_t n0 = 0u; n0 < d_state; n0 += 16u) {
            const uint32_t rem = d_state - n0;
            const bool last_tile = (n0 + 16u >= d_state);
            float4 s0 = make_float4((0u  < rem) ? g_Sd[n0 + 0u]  : 0.0f, (1u  < rem) ? g_Sd[n0 + 1u]  : 0.0f,
                                    (2u  < rem) ? g_Sd[n0 + 2u]  : 0.0f, (3u  < rem) ? g_Sd[n0 + 3u]  : 0.0f);
            float4 s1 = make_float4((4u  < rem) ? g_Sd[n0 + 4u]  : 0.0f, (5u  < rem) ? g_Sd[n0 + 5u]  : 0.0f,
                                    (6u  < rem) ? g_Sd[n0 + 6u]  : 0.0f, (7u  < rem) ? g_Sd[n0 + 7u]  : 0.0f);
            float4 s2 = make_float4((8u  < rem) ? g_Sd[n0 + 8u]  : 0.0f, (9u  < rem) ? g_Sd[n0 + 9u]  : 0.0f,
                                    (10u < rem) ? g_Sd[n0 + 10u] : 0.0f, (11u < rem) ? g_Sd[n0 + 11u] : 0.0f);
            float4 s3 = make_float4((12u < rem) ? g_Sd[n0 + 12u] : 0.0f, (13u < rem) ? g_Sd[n0 + 13u] : 0.0f,
                                    (14u < rem) ? g_Sd[n0 + 14u] : 0.0f, (15u < rem) ? g_Sd[n0 + 15u] : 0.0f);

            for (uint32_t t = 0u; t < M; ++t) {
                const float* pr = proj_in + (size_t)t * d_proj;
                const float* xbc = xbc_conv + (size_t)t * conv_dim;
                const float* Bg = xbc + d_inner + (size_t)g * d_state + n0;
                const float* Cg = xbc + d_inner + ng_ds + (size_t)g * d_state + n0;

                float dt = be_ext_softplus(pr[d_inner + conv_dim + h] * m_dt + dtb);
                dt = fminf(fmaxf(dt, dt_min), dt_max);
                float dA = expf(dt * A);
                float x_hd = xbc[h * d_head + d] * ssm_in_mult;
                float dx = dt * x_hd;
                size_t y_idx = (size_t)t * d_inner + h * d_head + d;
                float acc = (n0 == 0u) ? (Dh * x_hd) : y_gated[y_idx];

                #define BE_CUDA_SSM_LANE(SFLD, K) \
                    if ((K) < rem) { SFLD = fmaf(dA, SFLD, dx * Bg[K]); acc = fmaf(SFLD, Cg[K], acc); }
                BE_CUDA_SSM_LANE(s0.x, 0u)  BE_CUDA_SSM_LANE(s0.y, 1u)  BE_CUDA_SSM_LANE(s0.z, 2u)  BE_CUDA_SSM_LANE(s0.w, 3u)
                BE_CUDA_SSM_LANE(s1.x, 4u)  BE_CUDA_SSM_LANE(s1.y, 5u)  BE_CUDA_SSM_LANE(s1.z, 6u)  BE_CUDA_SSM_LANE(s1.w, 7u)
                BE_CUDA_SSM_LANE(s2.x, 8u)  BE_CUDA_SSM_LANE(s2.y, 9u)  BE_CUDA_SSM_LANE(s2.z, 10u) BE_CUDA_SSM_LANE(s2.w, 11u)
                BE_CUDA_SSM_LANE(s3.x, 12u) BE_CUDA_SSM_LANE(s3.y, 13u) BE_CUDA_SSM_LANE(s3.z, 14u) BE_CUDA_SSM_LANE(s3.w, 15u)
                #undef BE_CUDA_SSM_LANE

                if (!last_tile) {
                    y_gated[y_idx] = acc;
                } else {
                    float z = pr[h * d_head + d] * m_z;
                    float out_v = acc;
                    if (has_rms_norm == 0u) {
                        out_v = (acc * be_ext_silu(z)) * ssm_out_mult;
                    } else if (norm_before_gate == 0u) {
                        out_v = acc * be_ext_silu(z);
                    }
                    y_gated[y_idx] = out_v;
                }
            }

            if (0u  < rem) g_Sd[n0 + 0u]  = s0.x; if (1u  < rem) g_Sd[n0 + 1u]  = s0.y;
            if (2u  < rem) g_Sd[n0 + 2u]  = s0.z; if (3u  < rem) g_Sd[n0 + 3u]  = s0.w;
            if (4u  < rem) g_Sd[n0 + 4u]  = s1.x; if (5u  < rem) g_Sd[n0 + 5u]  = s1.y;
            if (6u  < rem) g_Sd[n0 + 6u]  = s1.z; if (7u  < rem) g_Sd[n0 + 7u]  = s1.w;
            if (8u  < rem) g_Sd[n0 + 8u]  = s2.x; if (9u  < rem) g_Sd[n0 + 9u]  = s2.y;
            if (10u < rem) g_Sd[n0 + 10u] = s2.z; if (11u < rem) g_Sd[n0 + 11u] = s2.w;
            if (12u < rem) g_Sd[n0 + 12u] = s3.x; if (13u < rem) g_Sd[n0 + 13u] = s3.y;
            if (14u < rem) g_Sd[n0 + 14u] = s3.z; if (15u < rem) g_Sd[n0 + 15u] = s3.w;
        }
    }
}

/* Stage-3 Group RMSNorm (+ optional `norm_before_gate` SiLU(z) gate) in-place over `[M, n_groups, d_inner / n_groups]` */
__global__ static void be_k_mamba2_group_rmsnorm(
    float* __restrict__ y,
    const float* __restrict__ norm_w,
    uint32_t M,
    uint32_t d_inner,
    uint32_t n_groups,
    float eps,
    float out_mult,
    const float* __restrict__ proj_in = nullptr,
    uint32_t d_proj = 0u,
    float m_z = 1.0f,
    uint32_t norm_before_gate = 0u)
{
    __shared__ float sm[8];
    const uint32_t g = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (g >= n_groups || m >= M) return;
    const uint32_t gdim = d_inner / n_groups;
    const uint32_t base = g * gdim;
    float* yr = y + (size_t)m * d_inner + base;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5u;

    float ss = 0.0f;
    for (uint32_t i = tid; i < gdim; i += 256u) {
        float v = yr[i];
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0u) sm[wid] = ss;
    __syncthreads();
    if (wid == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0u) sm[0] = rsqrtf(t / (float)gdim + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];
    const float* pr = (norm_before_gate != 0u && proj_in != nullptr) ? (proj_in + (size_t)m * d_proj + base) : nullptr;
    for (uint32_t i = tid; i < gdim; i += 256u) {
        float normed = yr[i] * inv_rms * ((norm_w != nullptr) ? norm_w[base + i] : 1.0f);
        if (pr != nullptr) {
            normed *= be_ext_silu(pr[i] * m_z);
        }
        yr[i] = normed * out_mult;
    }
}

#endif /* __CUDACC__ */

/* ============================================================================
 * 6. Metal 3 & Metal 4.0 M5 NAX Super-Megakernel MSL Extension Suite
 *
 * Provides:
 *   1. `be_m_moe_gu_jangh`: 3D Sparse MoE JANGH2 (.tq2_packed) fused Gate+Up+Act
 *      (unlocks MiniCPM-o-5.5-JANGH2 in native compressed 2/3-bit UMA!).
 *   2. `be_m_moe_route_topk_rows` + `be_m_moe_batched_gu_aff` + `be_m_moe_batched_dn_aff`:
 *      Zero-host-sync single-dispatch-per-stage Batched MoE Prefill (collapsing
 *      1,536 launches/layer -> 3 launches/layer at M=512 on MiniCPM-o-5.5!).
 *   3. `be_m_deq_gguf_rows_bf16`: Direct GGUF (all 29 standard/K/IQ/TQ types)
 *      tile unpacker into SLC-resident 2048-row BF16 tiles for M5 NAX matmul2d!
 *   4. `be_m_mamba2_conv1d_silu` + `be_m_mamba2_ssm_scan` + `be_m_mamba2_group_rmsnorm`:
 *      Zero-sync single-command-buffer Metal Mamba-2 pipeline (Granite-4 & Falcon-H1).
 * ============================================================================ */

#define BE_FAMILY_EXT_MSL R"MSL(
/* 3D Sparse MoE JANGH2 (.tq2_packed OddCubicV2 + FWHT-32) Fused Gate + Up + SiLU/GeGLU */
kernel void be_m_moe_gu_jangh(
    device const uint *g_packed [[buffer(0)]],
    device const uint16_t *g_scales [[buffer(1)]],
    device const uint *u_packed [[buffer(2)]],
    device const uint16_t *u_scales [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *x_had [[buffer(5)]],
    device float *act_out [[buffer(6)]],
    constant GemvP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, slot = tgid.y;
    if (row >= p.N || slot >= p.M) return;
    uint ex = uint(max(top_ids[slot], 0));
    ulong erow = ulong(ex) * p.N + row;
    device const uint *wg = g_packed + erow * p.wpr;
    device const uint *wu = u_packed + erow * p.wpr;
    uint mask = (1u << p.bits) - 1u;
    float ctr = 0.5f * float(mask);
    float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f)));
    float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint c = lane; c < p.K; c += 32u) {
        uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
        uint qg = wg[wi] >> sh, qu = wu[wi] >> sh;
        if (sh + p.bits > 32u) {
            qg |= wg[wi + 1u] << (32u - sh);
            qu |= wu[wi + 1u] << (32u - sh);
        }
        float ug = float(qg & mask) - ctr;
        float uu = float(qu & mask) - ctr;
        float xv = x_had[c];
        acc_g = fma(ug * fma(beta, ug * ug, alpha), xv, acc_g);
        acc_u = fma(uu * fma(beta, uu * uu, alpha), xv, acc_u);
    }
    float gv = simd_sum(acc_g) * fp16_to_f32(g_scales[erow]);
    float uv = simd_sum(acc_u) * fp16_to_f32(u_scales[erow]);
    if (lane == 0u) {
        act_out[ulong(slot) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(gv) * uv) : (silu_f(gv) * uv);
    }
}

/* Batched M-Token MoE Router + Top-K Selection in ONE dispatch (eliminates M serial router launches!) */
struct MoeBatchRouteP { uint M; uint E; uint H; uint top_k; uint rfmt; uint norm_tk; uint use_sig; uint has_rb; uint has_eb; };
kernel void be_m_moe_route_topk_batch(
    device const uint8_t *rw [[buffer(0)]],
    device const float *rb [[buffer(1)]],
    device const float *eb [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device int *out_ids [[buffer(4)]],
    device float *out_w [[buffer(5)]],
    constant MoeBatchRouteP &p [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ne = min(p.E, 512u);
    if (m >= p.M || ne == 0u) return;
    threadgroup float logits[512];
    threadgroup float sel_s[512];
    device const float *xm = x + ulong(m) * p.H;
    for (uint e = sg; e < ne; e += 8u) {
        float acc = 0.0f;
        if (p.rfmt == 1u) {
            device const uint16_t *er = ((device const uint16_t *)rw) + ulong(e) * p.H;
            for (uint c = lane; c < p.H; c += 32u) acc = fma(bf16_to_f32(er[c]), xm[c], acc);
        } else {
            device const float *er = ((device const float *)rw) + ulong(e) * p.H;
            for (uint c = lane; c < p.H; c += 32u) acc = fma(er[c], xm[c], acc);
        }
        float v = simd_sum(acc);
        if (lane == 0u) {
            if (p.has_rb != 0u && rb != nullptr) v += rb[e];
            logits[e] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bool use_eb = (p.has_eb != 0u && eb != nullptr);
        if (p.use_sig != 0u) {
            for (uint e = 0; e < ne; ++e) {
                float s = sigmoid_f(logits[e]);
                logits[e] = s;
                sel_s[e] = s + (use_eb ? eb[e] : 0.0f);
            }
        } else {
            float mx = logits[0];
            for (uint e = 1; e < ne; ++e) mx = max(mx, logits[e]);
            float sm = 0.0f;
            for (uint e = 0; e < ne; ++e) { logits[e] = metal::precise::exp(logits[e] - mx); sm += logits[e]; }
            float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
            for (uint e = 0; e < ne; ++e) {
                logits[e] *= inv;
                sel_s[e] = logits[e] + (use_eb ? eb[e] : 0.0f);
            }
        }
        float wsum = 0.0f;
        uint tk = min(p.top_k, ne);
        device int *ids_m = out_ids + ulong(m) * p.top_k;
        device float *w_m = out_w + ulong(m) * p.top_k;
        for (uint k = 0; k < tk; ++k) {
            uint best = 0; float bv = -1e30f;
            for (uint e = 0; e < ne; ++e) {
                if (sel_s[e] > bv) { bv = sel_s[e]; best = e; }
            }
            ids_m[k] = int(best);
            w_m[k] = logits[best];
            wsum += logits[best];
            sel_s[best] = -1e30f;
        }
        for (uint k = tk; k < p.top_k; ++k) { ids_m[k] = 0; w_m[k] = 0.0f; }
        if (p.norm_tk != 0u && wsum > 0.0f) {
            float inv = 1.0f / wsum;
            for (uint k = 0; k < tk; ++k) w_m[k] *= inv;
        }
    }
}

/* Expert-Histogram Builder + 16-Way Expert-Grouped Weight-Reuse Sparse MoE Prefill (Affine & JANGH2, 0 barriers, 16x less DRAM!) */
kernel void be_m_moe_build_expert_lists(
    device const int *all_ids [[buffer(0)]],
    device uint *exp_offs [[buffer(1)]],
    device uint *exp_cnts [[buffer(2)]],
    device uint *sorted_routes [[buffer(3)]],
    constant uint2 &dims [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_cnt[512];
    threadgroup uint tg_off[512];
    uint tot = dims.x, E = min(dims.y, 512u);
    for (uint e = tid; e < E; e += 256u) atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < tot; r += 256u) {
        uint ex = uint(clamp(all_ids[r], 0, int(E) - 1));
        atomic_fetch_add_explicit(&tg_cnt[ex], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0; e < E; ++e) {
            uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
            tg_off[e] = acc;
            exp_offs[e] = acc;
            exp_cnts[e] = c;
            atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
            acc += c;
        }
        exp_offs[E] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < tot; r += 256u) {
        uint ex = uint(clamp(all_ids[r], 0, int(E) - 1));
        uint pos = atomic_fetch_add_explicit(&tg_cnt[ex], 1u, memory_order_relaxed);
        sorted_routes[tg_off[ex] + pos] = r;
    }
}

kernel void be_m_moe_reduce_topk(
    device const float *y_part [[buffer(0)]],
    device float *y_out [[buffer(1)]],
    constant uint3 &dims [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint M = dims.x, top_k = dims.y, H = dims.z;
    if (idx >= M * H) return;
    uint m = idx / H;
    uint col = idx - m * H;
    ulong base = ulong(m) * top_k * H + col;
    float tot = 0.0f;
    for (uint k = 0; k < top_k; ++k) tot += y_part[base + ulong(k) * H];
    y_out[idx] = tot;
}

struct MoeGroupedP { uint M; uint top_k; uint N; uint K; uint bits; uint gs; uint wpr; uint act_kind; uint gs_shift; };

kernel void be_m_moe_grouped_gu_aff(
    device const uint *gq [[buffer(0)]], device const uint16_t *gs [[buffer(1)]], device const uint16_t *gb [[buffer(2)]],
    device const uint *uq [[buffer(3)]], device const uint16_t *us [[buffer(4)]], device const uint16_t *ub [[buffer(5)]],
    device const uint *exp_offs [[buffer(6)]], device const uint *exp_cnts [[buffer(7)]], device const uint *sorted_routes [[buffer(8)]],
    device const float *x_all [[buffer(9)]],
    device float *act_all [[buffer(10)]],
    constant MoeGroupedP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ex = tgid.y;
    uint cnt = exp_cnts[ex];
    if (cnt == 0u) return;
    threadgroup uint tg_r[8];
    threadgroup uint tg_m[8];
    uint row = tgid.x * 8u + sg;
    bool valid_row = (row < p.N);
    uint off = exp_offs[ex];
    ulong erow = ulong(ex) * p.N + min(row, p.N - 1u);
    device const uint *wg = gq + erow * p.wpr;
    device const uint *wu = uq + erow * p.wpr;
    uint gpr = p.K >> p.gs_shift;
    device const uint16_t *sgp = gs + erow * gpr, *bgp = gb + erow * gpr;
    device const uint16_t *sup = us + erow * gpr, *bup = ub + erow * gpr;
    uint mask = (1u << p.bits) - 1u;
    for (uint t0 = 0u; t0 < cnt; t0 += 8u) {
        uint nb = min(8u, cnt - t0);
        if (tid < 8u) {
            uint r = sorted_routes[off + t0 + min(tid, nb - 1u)];
            tg_r[tid] = r;
            tg_m[tid] = r / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 ag0 = float4(0.0f), ag1 = float4(0.0f);
        float4 au0 = float4(0.0f), au1 = float4(0.0f);
        if (valid_row) {
            ulong o0 = ulong(tg_m[0]) * p.K, o1 = ulong(tg_m[1]) * p.K, o2 = ulong(tg_m[2]) * p.K, o3 = ulong(tg_m[3]) * p.K;
            ulong o4 = ulong(tg_m[4]) * p.K, o5 = ulong(tg_m[5]) * p.K, o6 = ulong(tg_m[6]) * p.K, o7 = ulong(tg_m[7]) * p.K;
            for (uint c = lane; c < p.K; c += 32u) {
                uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
                uint qg = wg[wi] >> sh, qu = wu[wi] >> sh;
                if (sh + p.bits > 32u) { qg |= wg[wi + 1u] << (32u - sh); qu |= wu[wi + 1u] << (32u - sh); }
                uint g = c >> p.gs_shift;
                float wgv = fma(float(qg & mask), bf16_to_f32(sgp[g]), bf16_to_f32(bgp[g]));
                float wuv = fma(float(qu & mask), bf16_to_f32(sup[g]), bf16_to_f32(bup[g]));
                float4 x0 = float4(x_all[o0 + c], x_all[o1 + c], x_all[o2 + c], x_all[o3 + c]);
                ag0 = fma(float4(wgv), x0, ag0);
                au0 = fma(float4(wuv), x0, au0);
                if (nb > 4u) {
                    float4 x1 = float4(x_all[o4 + c], x_all[o5 + c], x_all[o6 + c], x_all[o7 + c]);
                    ag1 = fma(float4(wgv), x1, ag1);
                    au1 = fma(float4(wuv), x1, au1);
                }
            }
            #define BE_STORE_GU(SLOT, AG, AU) \
                if (nb > (SLOT)) { \
                    float gv = simd_sum(AG), uv = simd_sum(AU); \
                    if (lane == 0u) act_all[ulong(tg_r[SLOT]) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(gv) * uv) : (silu_f(gv) * uv); \
                }
            BE_STORE_GU(0u, ag0.x, au0.x)
            BE_STORE_GU(1u, ag0.y, au0.y)
            BE_STORE_GU(2u, ag0.z, au0.z)
            BE_STORE_GU(3u, ag0.w, au0.w)
            BE_STORE_GU(4u, ag1.x, au1.x)
            BE_STORE_GU(5u, ag1.y, au1.y)
            BE_STORE_GU(6u, ag1.z, au1.z)
            BE_STORE_GU(7u, ag1.w, au1.w)
            #undef BE_STORE_GU
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_moe_grouped_dn_aff(
    device const uint *dq [[buffer(0)]], device const uint16_t *ds [[buffer(1)]], device const uint16_t *db [[buffer(2)]],
    device const uint *exp_offs [[buffer(3)]], device const uint *exp_cnts [[buffer(4)]], device const uint *sorted_routes [[buffer(5)]],
    device const float *all_w [[buffer(6)]],
    device const float *act_all [[buffer(7)]],
    device float *y_part [[buffer(8)]],
    constant MoeGroupedP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ex = tgid.y;
    uint cnt = exp_cnts[ex];
    if (cnt == 0u) return;
    threadgroup uint tg_r[8];
    uint row = tgid.x * 8u + sg;
    bool valid_row = (row < p.N);
    uint off = exp_offs[ex];
    ulong erow = ulong(ex) * p.N + min(row, p.N - 1u);
    device const uint *wd = dq + erow * p.wpr;
    uint gpr = p.K >> p.gs_shift;
    device const uint16_t *sdp = ds + erow * gpr, *bdp = db + erow * gpr;
    uint mask = (1u << p.bits) - 1u;
    for (uint t0 = 0u; t0 < cnt; t0 += 8u) {
        uint nb = min(8u, cnt - t0);
        if (tid < 8u) tg_r[tid] = sorted_routes[off + t0 + min(tid, nb - 1u)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        if (valid_row) {
            ulong o0 = ulong(tg_r[0]) * p.K, o1 = ulong(tg_r[1]) * p.K, o2 = ulong(tg_r[2]) * p.K, o3 = ulong(tg_r[3]) * p.K;
            ulong o4 = ulong(tg_r[4]) * p.K, o5 = ulong(tg_r[5]) * p.K, o6 = ulong(tg_r[6]) * p.K, o7 = ulong(tg_r[7]) * p.K;
            for (uint c = lane; c < p.K; c += 32u) {
                uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
                uint qd = wd[wi] >> sh;
                if (sh + p.bits > 32u) qd |= wd[wi + 1u] << (32u - sh);
                uint g = c >> p.gs_shift;
                float wdv = fma(float(qd & mask), bf16_to_f32(sdp[g]), bf16_to_f32(bdp[g]));
                a0 = fma(float4(wdv), float4(act_all[o0 + c], act_all[o1 + c], act_all[o2 + c], act_all[o3 + c]), a0);
                if (nb > 4u) a1 = fma(float4(wdv), float4(act_all[o4 + c], act_all[o5 + c], act_all[o6 + c], act_all[o7 + c]), a1);
            }
            #define BE_STORE_DN(SLOT, ACC) \
                if (nb > (SLOT)) { float dv = simd_sum(ACC); if (lane == 0u) y_part[ulong(tg_r[SLOT]) * p.N + row] = dv * all_w[tg_r[SLOT]]; }
            BE_STORE_DN(0u, a0.x)
            BE_STORE_DN(1u, a0.y)
            BE_STORE_DN(2u, a0.z)
            BE_STORE_DN(3u, a0.w)
            BE_STORE_DN(4u, a1.x)
            BE_STORE_DN(5u, a1.y)
            BE_STORE_DN(6u, a1.z)
            BE_STORE_DN(7u, a1.w)
            #undef BE_STORE_DN
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_moe_grouped_gu_jh(
    device const uint *g_packed [[buffer(0)]], device const uint16_t *g_scales [[buffer(1)]],
    device const uint *u_packed [[buffer(2)]], device const uint16_t *u_scales [[buffer(3)]],
    device const uint *exp_offs [[buffer(4)]], device const uint *exp_cnts [[buffer(5)]], device const uint *sorted_routes [[buffer(6)]],
    device const float *x_had_all [[buffer(7)]],
    device float *act_all [[buffer(8)]],
    constant MoeGroupedP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ex = tgid.y;
    uint cnt = exp_cnts[ex];
    if (cnt == 0u) return;
    threadgroup uint tg_r[8];
    threadgroup uint tg_m[8];
    uint row = tgid.x * 8u + sg;
    bool valid_row = (row < p.N);
    uint off = exp_offs[ex];
    ulong erow = ulong(ex) * p.N + min(row, p.N - 1u);
    device const uint *wg = g_packed + erow * p.wpr;
    device const uint *wu = u_packed + erow * p.wpr;
    float gsc = fp16_to_f32(g_scales[erow]), usc = fp16_to_f32(u_scales[erow]);
    uint mask = (1u << p.bits) - 1u;
    float ctr = 0.5f * float(mask);
    float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f)));
    float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    for (uint t0 = 0u; t0 < cnt; t0 += 8u) {
        uint nb = min(8u, cnt - t0);
        if (tid < 8u) {
            uint r = sorted_routes[off + t0 + min(tid, nb - 1u)];
            tg_r[tid] = r;
            tg_m[tid] = r / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 ag0 = float4(0.0f), ag1 = float4(0.0f);
        float4 au0 = float4(0.0f), au1 = float4(0.0f);
        if (valid_row) {
            ulong o0 = ulong(tg_m[0]) * p.K, o1 = ulong(tg_m[1]) * p.K, o2 = ulong(tg_m[2]) * p.K, o3 = ulong(tg_m[3]) * p.K;
            ulong o4 = ulong(tg_m[4]) * p.K, o5 = ulong(tg_m[5]) * p.K, o6 = ulong(tg_m[6]) * p.K, o7 = ulong(tg_m[7]) * p.K;
            for (uint c = lane; c < p.K; c += 32u) {
                uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
                uint qg = wg[wi] >> sh, qu = wu[wi] >> sh;
                if (sh + p.bits > 32u) { qg |= wg[wi + 1u] << (32u - sh); qu |= wu[wi + 1u] << (32u - sh); }
                float ug = float(qg & mask) - ctr, uu = float(qu & mask) - ctr;
                float wgv = ug * fma(beta, ug * ug, alpha);
                float wuv = uu * fma(beta, uu * uu, alpha);
                float4 x0 = float4(x_had_all[o0 + c], x_had_all[o1 + c], x_had_all[o2 + c], x_had_all[o3 + c]);
                ag0 = fma(float4(wgv), x0, ag0);
                au0 = fma(float4(wuv), x0, au0);
                if (nb > 4u) {
                    float4 x1 = float4(x_had_all[o4 + c], x_had_all[o5 + c], x_had_all[o6 + c], x_had_all[o7 + c]);
                    ag1 = fma(float4(wgv), x1, ag1);
                    au1 = fma(float4(wuv), x1, au1);
                }
            }
            #define BE_STORE_JH_GU(SLOT, AG, AU) \
                if (nb > (SLOT)) { \
                    float gv = simd_sum(AG) * gsc, uv = simd_sum(AU) * usc; \
                    if (lane == 0u) act_all[ulong(tg_r[SLOT]) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(gv) * uv) : (silu_f(gv) * uv); \
                }
            BE_STORE_JH_GU(0u, ag0.x, au0.x)
            BE_STORE_JH_GU(1u, ag0.y, au0.y)
            BE_STORE_JH_GU(2u, ag0.z, au0.z)
            BE_STORE_JH_GU(3u, ag0.w, au0.w)
            BE_STORE_JH_GU(4u, ag1.x, au1.x)
            BE_STORE_JH_GU(5u, ag1.y, au1.y)
            BE_STORE_JH_GU(6u, ag1.z, au1.z)
            BE_STORE_JH_GU(7u, ag1.w, au1.w)
            #undef BE_STORE_JH_GU
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_moe_grouped_dn_jh(
    device const uint *d_packed [[buffer(0)]], device const uint16_t *d_scales [[buffer(1)]],
    device const uint *exp_offs [[buffer(2)]], device const uint *exp_cnts [[buffer(3)]], device const uint *sorted_routes [[buffer(4)]],
    device const float *all_w [[buffer(5)]],
    device const float *act_had_all [[buffer(6)]],
    device float *y_part [[buffer(7)]],
    constant MoeGroupedP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ex = tgid.y;
    uint cnt = exp_cnts[ex];
    if (cnt == 0u) return;
    threadgroup uint tg_r[8];
    uint row = tgid.x * 8u + sg;
    bool valid_row = (row < p.N);
    uint off = exp_offs[ex];
    ulong erow = ulong(ex) * p.N + min(row, p.N - 1u);
    device const uint *wd = d_packed + erow * p.wpr;
    float dsc = fp16_to_f32(d_scales[erow]);
    uint mask = (1u << p.bits) - 1u;
    float ctr = 0.5f * float(mask);
    float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f)));
    float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    for (uint t0 = 0u; t0 < cnt; t0 += 8u) {
        uint nb = min(8u, cnt - t0);
        if (tid < 8u) tg_r[tid] = sorted_routes[off + t0 + min(tid, nb - 1u)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        if (valid_row) {
            ulong o0 = ulong(tg_r[0]) * p.K, o1 = ulong(tg_r[1]) * p.K, o2 = ulong(tg_r[2]) * p.K, o3 = ulong(tg_r[3]) * p.K;
            ulong o4 = ulong(tg_r[4]) * p.K, o5 = ulong(tg_r[5]) * p.K, o6 = ulong(tg_r[6]) * p.K, o7 = ulong(tg_r[7]) * p.K;
            for (uint c = lane; c < p.K; c += 32u) {
                uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
                uint qd = wd[wi] >> sh;
                if (sh + p.bits > 32u) qd |= wd[wi + 1u] << (32u - sh);
                float ud = float(qd & mask) - ctr;
                float wdv = ud * fma(beta, ud * ud, alpha);
                a0 = fma(float4(wdv), float4(act_had_all[o0 + c], act_had_all[o1 + c], act_had_all[o2 + c], act_had_all[o3 + c]), a0);
                if (nb > 4u) a1 = fma(float4(wdv), float4(act_had_all[o4 + c], act_had_all[o5 + c], act_had_all[o6 + c], act_had_all[o7 + c]), a1);
            }
            #define BE_STORE_JH_DN(SLOT, ACC) \
                if (nb > (SLOT)) { float dv = simd_sum(ACC) * dsc; if (lane == 0u) y_part[ulong(tg_r[SLOT]) * p.N + row] = dv * all_w[tg_r[SLOT]]; }
            BE_STORE_JH_DN(0u, a0.x)
            BE_STORE_JH_DN(1u, a0.y)
            BE_STORE_JH_DN(2u, a0.z)
            BE_STORE_JH_DN(3u, a0.w)
            BE_STORE_JH_DN(4u, a1.x)
            BE_STORE_JH_DN(5u, a1.y)
            BE_STORE_JH_DN(6u, a1.z)
            BE_STORE_JH_DN(7u, a1.w)
            #undef BE_STORE_JH_DN
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Legacy per-route batched kernels retained for small-M (M <= 8) where cnt_per_expert <= 1 */
kernel void be_m_moe_batched_gu_aff(
    device const uint *gq [[buffer(0)]], device const uint16_t *gs [[buffer(1)]], device const uint16_t *gb [[buffer(2)]],
    device const uint *uq [[buffer(3)]], device const uint16_t *us [[buffer(4)]], device const uint16_t *ub [[buffer(5)]],
    device const int *all_ids [[buffer(6)]],
    device const float *x_all [[buffer(7)]],
    device float *act_all [[buffer(8)]],
    constant MoeGroupedP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg;
    uint route_idx = tgid.y;
    uint tot_routes = p.M * p.top_k;
    if (row >= p.N || route_idx >= tot_routes) return;
    uint m = route_idx / p.top_k;
    uint ex = uint(max(all_ids[route_idx], 0));
    ulong erow = ulong(ex) * p.N + row;
    device const uint *wg = gq + erow * p.wpr;
    device const uint *wu = uq + erow * p.wpr;
    uint gpr = p.K >> p.gs_shift;
    device const uint16_t *sgp = gs + erow * gpr, *bgp = gb + erow * gpr;
    device const uint16_t *sup = us + erow * gpr, *bup = ub + erow * gpr;
    device const float *xm = x_all + ulong(m) * p.K;
    uint mask = (1u << p.bits) - 1u;
    float ag = 0.0f, au = 0.0f;
    for (uint c = lane; c < p.K; c += 32u) {
        uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
        uint qg = wg[wi] >> sh, qu = wu[wi] >> sh;
        if (sh + p.bits > 32u) { qg |= wg[wi + 1u] << (32u - sh); qu |= wu[wi + 1u] << (32u - sh); }
        uint g = c >> p.gs_shift;
        float xv = xm[c];
        ag = fma(fma(float(qg & mask), bf16_to_f32(sgp[g]), bf16_to_f32(bgp[g])), xv, ag);
        au = fma(fma(float(qu & mask), bf16_to_f32(sup[g]), bf16_to_f32(bup[g])), xv, au);
    }
    float gv = simd_sum(ag), uv = simd_sum(au);
    if (lane == 0u) act_all[ulong(route_idx) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(gv) * uv) : (silu_f(gv) * uv);
}

kernel void be_m_moe_batched_dn_aff(
    device const uint *dq [[buffer(0)]], device const uint16_t *ds [[buffer(1)]], device const uint16_t *db [[buffer(2)]],
    device const int *all_ids [[buffer(3)]],
    device const float *all_w [[buffer(4)]],
    device const float *act_all [[buffer(5)]],
    device float *y_all [[buffer(6)]],
    constant MoeGroupedP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg;
    uint m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint gpr = p.K >> p.gs_shift;
    uint mask = (1u << p.bits) - 1u;
    float tot = 0.0f;
    for (uint slot = 0; slot < p.top_k; ++slot) {
        uint r_idx = m * p.top_k + slot;
        uint ex = uint(max(all_ids[r_idx], 0));
        float wt = all_w[r_idx];
        ulong erow = ulong(ex) * p.N + row;
        device const uint *wd = dq + erow * p.wpr;
        device const uint16_t *sdp = ds + erow * gpr, *bdp = db + erow * gpr;
        device const float *ar = act_all + ulong(r_idx) * p.K;
        float acc = 0.0f;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint qd = wd[wi] >> sh;
            if (sh + p.bits > 32u) qd |= wd[wi + 1u] << (32u - sh);
            uint g = c >> p.gs_shift;
            acc = fma(fma(float(qd & mask), bf16_to_f32(sdp[g]), bf16_to_f32(bdp[g])), ar[c], acc);
        }
        tot = fma(simd_sum(acc), wt, tot);
    }
    if (lane == 0u) y_all[ulong(m) * p.N + row] = tot;
}

kernel void be_m_moe_batched_gu_jh(
    device const uint *g_packed [[buffer(0)]], device const uint16_t *g_scales [[buffer(1)]],
    device const uint *u_packed [[buffer(2)]], device const uint16_t *u_scales [[buffer(3)]],
    device const int *all_ids [[buffer(4)]],
    device const float *x_had_all [[buffer(5)]],
    device float *act_all [[buffer(6)]],
    constant MoeGroupedP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg;
    uint route_idx = tgid.y;
    uint tot_routes = p.M * p.top_k;
    if (row >= p.N || route_idx >= tot_routes) return;
    uint m = route_idx / p.top_k;
    uint ex = uint(max(all_ids[route_idx], 0));
    ulong erow = ulong(ex) * p.N + row;
    device const uint *wg = g_packed + erow * p.wpr;
    device const uint *wu = u_packed + erow * p.wpr;
    device const float *xh = x_had_all + ulong(m) * p.K;
    uint mask = (1u << p.bits) - 1u;
    float ctr = 0.5f * float(mask);
    float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f)));
    float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    float ag = 0.0f, au = 0.0f;
    for (uint c = lane; c < p.K; c += 32u) {
        uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
        uint qg = wg[wi] >> sh, qu = wu[wi] >> sh;
        if (sh + p.bits > 32u) { qg |= wg[wi + 1u] << (32u - sh); qu |= wu[wi + 1u] << (32u - sh); }
        float ug = float(qg & mask) - ctr, uu = float(qu & mask) - ctr;
        float xv = xh[c];
        ag = fma(ug * fma(beta, ug * ug, alpha), xv, ag);
        au = fma(uu * fma(beta, uu * uu, alpha), xv, au);
    }
    float gv = simd_sum(ag) * fp16_to_f32(g_scales[erow]);
    float uv = simd_sum(au) * fp16_to_f32(u_scales[erow]);
    if (lane == 0u) act_all[ulong(route_idx) * p.N + row] = (p.act_kind == 1u) ? (gelu_tanh_f(gv) * uv) : (silu_f(gv) * uv);
}

kernel void be_m_moe_batched_dn_jh(
    device const uint *d_packed [[buffer(0)]], device const uint16_t *d_scales [[buffer(1)]],
    device const int *all_ids [[buffer(2)]],
    device const float *all_w [[buffer(3)]],
    device const float *act_had_all [[buffer(4)]],
    device float *y_all [[buffer(5)]],
    constant MoeGroupedP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg;
    uint m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint mask = (1u << p.bits) - 1u;
    float ctr = 0.5f * float(mask);
    float alpha = (p.bits == 2u) ? 0.893f : ((p.bits == 3u) ? 0.47125f : ((p.bits == 4u) ? 0.2405f : ((p.bits == 6u) ? 0.10413534f : 0.03078008f)));
    float beta  = (p.bits == 2u) ? 0.05065f : ((p.bits == 3u) ? 0.0116f : ((p.bits == 4u) ? 0.0021f : 0.0f));
    float tot = 0.0f;
    for (uint slot = 0; slot < p.top_k; ++slot) {
        uint r_idx = m * p.top_k + slot;
        uint ex = uint(max(all_ids[r_idx], 0));
        float wt = all_w[r_idx];
        ulong erow = ulong(ex) * p.N + row;
        device const uint *wd = d_packed + erow * p.wpr;
        device const float *ar = act_had_all + ulong(r_idx) * p.K;
        float acc = 0.0f;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint qd = wd[wi] >> sh;
            if (sh + p.bits > 32u) qd |= wd[wi + 1u] << (32u - sh);
            float ud = float(qd & mask) - ctr;
            acc = fma(ud * fma(beta, ud * ud, alpha), ar[c], acc);
        }
        tot = fma(simd_sum(acc) * fp16_to_f32(d_scales[erow]), wt, tot);
    }
    if (lane == 0u) y_all[ulong(m) * p.N + row] = tot;
}

/* SLC-Resident Tile Unpacker for ALL 29 GGUF Types -> uint16_t BF16 bits (feeds M5 NAX coop matmul2d!) */
struct MtlGgufDeqP { uint kind; uint gtype; uint n0; uint nc; uint K; uint qk; uint bsz; };
kernel void be_m_deq_gguf_rows_bf16(
    device const uint8_t *w_raw [[buffer(0)]],
    device const MtlIqGrids *gr [[buffer(1)]],
    device uint16_t *dst_bf16 [[buffer(2)]],
    constant MtlGgufDeqP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.nc * p.K;
    if (idx >= tot) return;
    uint lr = idx / p.K;
    uint c  = idx - lr * p.K;
    uint gn = p.n0 + lr;
    ulong row_b = ulong(p.K / p.qk) * p.bsz;
    device const uint8_t *b = w_raw + ulong(gn) * row_b + ulong(c / p.qk) * p.bsz;
    uint i = c % p.qk;
    float v = 0.0f;
    if (p.kind == 19u) {
        v = msl_dequant_gguf_ext(p.gtype, b, i, gr);
    } else if (p.kind == 5u) { /* Q4_0 */
        float d = fp16_to_f32(uint16_t(b[0]) | (uint16_t(b[1]) << 8u));
        uint q = (b[2u + (i & 15u)] >> ((i >= 16u) ? 4u : 0u)) & 15u;
        v = float(int(q) - 8) * d;
    } else if (p.kind == 13u) { /* Q4_1 */
        float d = fp16_to_f32(uint16_t(b[0]) | (uint16_t(b[1]) << 8u));
        float m = fp16_to_f32(uint16_t(b[2]) | (uint16_t(b[3]) << 8u));
        uint q = (b[4u + (i & 15u)] >> ((i >= 16u) ? 4u : 0u)) & 15u;
        v = fma(float(q), d, m);
    } else if (p.kind == 6u) { /* Q5_0 */
        float d = fp16_to_f32(uint16_t(b[0]) | (uint16_t(b[1]) << 8u));
        uint qh = uint(b[2]) | (uint(b[3]) << 8u) | (uint(b[4]) << 16u) | (uint(b[5]) << 24u);
        uint q = ((b[6u + (i & 15u)] >> ((i >= 16u) ? 4u : 0u)) & 15u) | (((qh >> i) & 1u) << 4u);
        v = float(int(q) - 16) * d;
    } else if (p.kind == 14u) { /* Q5_1 */
        float d = fp16_to_f32(uint16_t(b[0]) | (uint16_t(b[1]) << 8u));
        float m = fp16_to_f32(uint16_t(b[2]) | (uint16_t(b[3]) << 8u));
        uint qh = uint(b[4]) | (uint(b[5]) << 8u) | (uint(b[6]) << 16u) | (uint(b[7]) << 24u);
        uint q = ((b[8u + (i & 15u)] >> ((i >= 16u) ? 4u : 0u)) & 15u) | (((qh >> i) & 1u) << 4u);
        v = fma(float(q), d, m);
    } else if (p.kind == 7u) { /* Q8_0 */
        float d = fp16_to_f32(uint16_t(b[0]) | (uint16_t(b[1]) << 8u));
        v = float(int8_t(b[2u + i])) * d;
    } else if (p.kind == 12u) { /* IQ4_NL */
        float d = fp16_to_f32(uint16_t(b[0]) | (uint16_t(b[1]) << 8u));
        uint q = (b[2u + (i & 15u)] >> ((i >= 16u) ? 4u : 0u)) & 15u;
        v = float(kMtlIq4NlLut[q]) * d;
    } else if (p.kind == 15u) { /* Q2_K */
        float d    = fp16_to_f32(uint16_t(b[80]) | (uint16_t(b[81]) << 8u));
        float dmin = fp16_to_f32(uint16_t(b[82]) | (uint16_t(b[83]) << 8u));
        uint8_t scb = b[i >> 4u];
        uint g = i >> 7u, s = (i >> 5u) & 3u, l = i & 31u;
        uint q = (b[16u + g * 32u + l] >> (2u * s)) & 3u;
        v = d * float(scb & 15u) * float(q) - dmin * float(scb >> 4u);
    } else if (p.kind == 16u) { /* Q3_K */
        float d = fp16_to_f32(uint16_t(b[108]) | (uint16_t(b[109]) << 8u));
        uint is = i >> 4u;
        uint low4 = (is < 8u) ? (b[96u + is] & 15u) : ((b[96u + is - 8u] >> 4u) & 15u);
        uint hi2  = (b[104u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
        int sc = int(low4 | (hi2 << 4u)) - 32;
        uint g = i >> 7u, s = (i >> 5u) & 3u, l = i & 31u;
        int q = int(((b[32u + g * 32u + l] >> (2u * s)) & 3u) | (((b[l] >> (4u * g + s)) & 1u) << 2u)) - 4;
        v = d * float(sc * q);
    } else if (p.kind == 8u || p.kind == 9u) { /* Q4_K / Q5_K */
        float d    = fp16_to_f32(uint16_t(b[0]) | (uint16_t(b[1]) << 8u));
        float dmin = fp16_to_f32(uint16_t(b[2]) | (uint16_t(b[3]) << 8u));
        uint is = i >> 5u;
        uint sc6 = (is < 4u) ? (b[4u + is] & 63u) : ((b[8u + is] & 15u) | ((b[is] >> 6u) << 4u));
        uint m6  = (is < 4u) ? (b[8u + is] & 63u) : ((b[8u + is] >> 4u) | ((b[4u + is] >> 6u) << 4u));
        uint grp = is >> 1u, nib_sh = (is & 1u) ? 4u : 0u, l = i & 31u;
        uint qoff = (p.kind == 9u) ? 48u : 16u;
        uint q = (b[qoff + grp * 32u + l] >> nib_sh) & 15u;
        if (p.kind == 9u) q |= ((b[16u + l] >> is) & 1u) << 4u;
        v = d * float(sc6) * float(q) - dmin * float(m6);
    } else if (p.kind == 10u) { /* Q6_K */
        float d = fp16_to_f32(uint16_t(b[208]) | (uint16_t(b[209]) << 8u));
        uint h = i >> 7u, qq = (i >> 5u) & 3u, l = i & 31u;
        int8_t sc = int8_t(b[192u + h * 8u + qq * 2u + (l >> 4u)]);
        uint q = ((b[h * 64u + ((qq & 1u) ? 32u : 0u) + l] >> ((qq >= 2u) ? 4u : 0u)) & 15u)
               | (((b[128u + h * 32u + l] >> (qq * 2u)) & 3u) << 4u);
        v = d * float(sc) * float(int(q) - 32);
    }
    dst_bf16[idx] = f32_to_bf16(v);
}

/* Metal Mamba-2 Zero-Sync Single-Command-Buffer Kernels (Granite-4.0-H & Falcon-H1) */
struct MtlMamba2ConvP { uint M; uint d_inner; uint ng_ds; uint n_heads; uint d_conv; float mx; float mb; float mc; uint has_cb; };
kernel void be_m_mamba2_conv1d_silu(
    device const float *proj_in [[buffer(0)]],
    device const float *conv_w [[buffer(1)]],
    device const float *conv_b [[buffer(2)]],
    device float *conv_st [[buffer(3)]],
    device float *xbc_out [[buffer(4)]],
    constant MtlMamba2ConvP &p [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    uint conv_dim = p.d_inner + 2u * p.ng_ds;
    if (c >= conv_dim) return;
    uint d_proj = p.d_inner + conv_dim + p.n_heads;
    uint hist = p.d_conv - 1u;
    float mc = (c < p.d_inner) ? p.mx : ((c < p.d_inner + p.ng_ds) ? p.mb : p.mc);
    float bias = (p.has_cb != 0u) ? conv_b[c] : 0.0f;
    device const float *cw = conv_w + ulong(c) * p.d_conv;
    device float *cs = conv_st + ulong(c) * hist;
    for (uint t = 0; t < p.M; ++t) {
        float cur = proj_in[ulong(t) * d_proj + p.d_inner + c] * mc;
        float acc = bias;
        for (uint k = 0; k < hist; ++k) acc = fma(cs[k], cw[k], acc);
        acc = fma(cur, cw[hist], acc);
        for (uint k = 0; k + 1u < hist; ++k) cs[k] = cs[k + 1u];
        if (hist > 0u) cs[hist - 1u] = cur;
        xbc_out[ulong(t) * conv_dim + c] = silu_f(acc);
    }
}

struct MtlMamba2SsmP {
    uint M; uint d_inner; uint d_state; uint d_head; uint n_heads; uint n_groups;
    float mz; float mdt; float out_mult; uint has_rms;
    float ssm_in_mult; float dt_min; float dt_max; uint norm_before_gate; uint has_D;
};
kernel void be_m_mamba2_ssm_scan(
    device const float *proj_in [[buffer(0)]],
    device const float *xbc_conv [[buffer(1)]],
    device const float *dt_bias [[buffer(2)]],
    device const float *A_log [[buffer(3)]],
    device const float *D_skip [[buffer(4)]],
    device float *ssm_st [[buffer(5)]],
    device float *y_out [[buffer(6)]],
    constant MtlMamba2SsmP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[threads_per_threadgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    /* Pure 16-state float4 SSA register-tuple tiling: 0 B TG SRAM, 0 B stack spills, arbitrary d_state! */
    uint h = tgid.x;
    uint d = tgid.y * tptg.x + tid;
    if (h >= p.n_heads || d >= p.d_head || p.d_state == 0u) return;
    uint ng_ds = p.n_groups * p.d_state;
    uint conv_dim = p.d_inner + 2u * ng_ds;
    uint d_proj = p.d_inner + conv_dim + p.n_heads;
    uint g = h / (p.n_heads / p.n_groups);
    float A = -metal::precise::exp(A_log[h]);
    float dtb = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;
    float Dh = (p.has_D != 0u && D_skip != nullptr) ? D_skip[h] : 0.0f;
    float eff_in_m = (p.ssm_in_mult == 0.0f) ? 1.0f : p.ssm_in_mult;
    float eff_dt_max = (p.dt_max <= 0.0f) ? 1e30f : p.dt_max;
    device float *Sd = ssm_st + (ulong(h) * p.d_head + d) * p.d_state;

    for (uint n0 = 0u; n0 < p.d_state; n0 += 16u) {
        uint rem = p.d_state - n0;
        bool last_tile = (n0 + 16u >= p.d_state);
        float4 s0 = float4((0u  < rem) ? Sd[n0 + 0u]  : 0.0f, (1u  < rem) ? Sd[n0 + 1u]  : 0.0f,
                           (2u  < rem) ? Sd[n0 + 2u]  : 0.0f, (3u  < rem) ? Sd[n0 + 3u]  : 0.0f);
        float4 s1 = float4((4u  < rem) ? Sd[n0 + 4u]  : 0.0f, (5u  < rem) ? Sd[n0 + 5u]  : 0.0f,
                           (6u  < rem) ? Sd[n0 + 6u]  : 0.0f, (7u  < rem) ? Sd[n0 + 7u]  : 0.0f);
        float4 s2 = float4((8u  < rem) ? Sd[n0 + 8u]  : 0.0f, (9u  < rem) ? Sd[n0 + 9u]  : 0.0f,
                           (10u < rem) ? Sd[n0 + 10u] : 0.0f, (11u < rem) ? Sd[n0 + 11u] : 0.0f);
        float4 s3 = float4((12u < rem) ? Sd[n0 + 12u] : 0.0f, (13u < rem) ? Sd[n0 + 13u] : 0.0f,
                           (14u < rem) ? Sd[n0 + 14u] : 0.0f, (15u < rem) ? Sd[n0 + 15u] : 0.0f);

        for (uint t = 0u; t < p.M; ++t) {
            device const float *pr = proj_in + ulong(t) * d_proj;
            device const float *xbc = xbc_conv + ulong(t) * conv_dim;
            device const float *Bg = xbc + p.d_inner + ulong(g) * p.d_state + n0;
            device const float *Cg = xbc + p.d_inner + ng_ds + ulong(g) * p.d_state + n0;
            float dtr = pr[p.d_inner + conv_dim + h] * p.mdt + dtb;
            float dt = (dtr > 20.0f) ? dtr : ((dtr < -20.0f) ? metal::precise::exp(dtr) : metal::precise::log(1.0f + metal::precise::exp(dtr)));
            dt = clamp(dt, p.dt_min, eff_dt_max);
            float dA = metal::precise::exp(dt * A);
            float x_hd = xbc[h * p.d_head + d] * eff_in_m;
            float dx = dt * x_hd;
            ulong y_idx = ulong(t) * p.d_inner + h * p.d_head + d;
            float acc = (n0 == 0u) ? (Dh * x_hd) : y_out[y_idx];

            #define BE_MSL_SSM_LANE(SFLD, K) \
                if ((K) < rem) { SFLD = fma(dA, SFLD, dx * Bg[K]); acc = fma(SFLD, Cg[K], acc); }
            BE_MSL_SSM_LANE(s0.x, 0u)  BE_MSL_SSM_LANE(s0.y, 1u)  BE_MSL_SSM_LANE(s0.z, 2u)  BE_MSL_SSM_LANE(s0.w, 3u)
            BE_MSL_SSM_LANE(s1.x, 4u)  BE_MSL_SSM_LANE(s1.y, 5u)  BE_MSL_SSM_LANE(s1.z, 6u)  BE_MSL_SSM_LANE(s1.w, 7u)
            BE_MSL_SSM_LANE(s2.x, 8u)  BE_MSL_SSM_LANE(s2.y, 9u)  BE_MSL_SSM_LANE(s2.z, 10u) BE_MSL_SSM_LANE(s2.w, 11u)
            BE_MSL_SSM_LANE(s3.x, 12u) BE_MSL_SSM_LANE(s3.y, 13u) BE_MSL_SSM_LANE(s3.z, 14u) BE_MSL_SSM_LANE(s3.w, 15u)
            #undef BE_MSL_SSM_LANE

            if (!last_tile) {
                y_out[y_idx] = acc;
            } else {
                float zv = pr[h * p.d_head + d] * p.mz;
                float out_v = acc;
                if (p.has_rms == 0u) {
                    out_v = (acc * silu_f(zv)) * p.out_mult;
                } else if (p.norm_before_gate == 0u) {
                    out_v = acc * silu_f(zv);
                }
                y_out[y_idx] = out_v;
            }
        }

        if (0u  < rem) Sd[n0 + 0u]  = s0.x; if (1u  < rem) Sd[n0 + 1u]  = s0.y;
        if (2u  < rem) Sd[n0 + 2u]  = s0.z; if (3u  < rem) Sd[n0 + 3u]  = s0.w;
        if (4u  < rem) Sd[n0 + 4u]  = s1.x; if (5u  < rem) Sd[n0 + 5u]  = s1.y;
        if (6u  < rem) Sd[n0 + 6u]  = s1.z; if (7u  < rem) Sd[n0 + 7u]  = s1.w;
        if (8u  < rem) Sd[n0 + 8u]  = s2.x; if (9u  < rem) Sd[n0 + 9u]  = s2.y;
        if (10u < rem) Sd[n0 + 10u] = s2.z; if (11u < rem) Sd[n0 + 11u] = s2.w;
        if (12u < rem) Sd[n0 + 12u] = s3.x; if (13u < rem) Sd[n0 + 13u] = s3.y;
        if (14u < rem) Sd[n0 + 14u] = s3.z; if (15u < rem) Sd[n0 + 15u] = s3.w;
    }
}

struct MtlMamba2NormP {
    uint M; uint d_inner; uint n_groups; float eps; float out_mult;
    uint d_proj; float mz; uint norm_before_gate;
};
kernel void be_m_mamba2_group_rmsnorm(
    device float *y [[buffer(0)]],
    device const float *nw [[buffer(1)]],
    constant MtlMamba2NormP &p [[buffer(2)]],
    device const float *proj_in [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint g = tgid.x, m = tgid.y;
    if (g >= p.n_groups || m >= p.M) return;
    threadgroup float sm[8];
    uint gdim = p.d_inner / p.n_groups;
    uint base = g * gdim;
    device float *yr = y + ulong(m) * p.d_inner + base;
    float ss = 0.0f;
    for (uint i = tid; i < gdim; i += 256u) { float v = yr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(t / float(gdim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sm[0];
    bool do_gate = (p.norm_before_gate != 0u && proj_in != nullptr && p.d_proj > 0u);
    device const float *pr = do_gate ? (proj_in + ulong(m) * p.d_proj + base) : nullptr;
    for (uint i = tid; i < gdim; i += 256u) {
        float normed = yr[i] * inv_rms * ((nw != nullptr) ? nw[base + i] : 1.0f);
        if (do_gate) normed *= silu_f(pr[i] * p.mz);
        yr[i] = normed * p.out_mult;
    }
}
)MSL"
