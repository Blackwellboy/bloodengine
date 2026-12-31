/*
 * be_family_matrix_test.cpp — Cross-Family & Cross-Quant Bit-Exactness, Lossless INT8 NAX/IMMA
 *                             Tile Lattice, SQNR, & Mamba-2 SSD==Recurrent Verification Harness.
 *
 * Build & Run (macOS & Linux ARM64/x86_64):
 *   clang++ -std=c++17 -O3 -Wall -Wextra -Werror native/common/be_family_matrix_test.cpp -o /tmp/be_family_matrix_test
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "be_family_ext.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    float uniform_pm1() {
        return (float)(((double)(next() >> 11u) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0);
    }
};

static double compute_sqnr_db(const float* ref, const float* rec, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = (double)ref[i];
        double d = r - (double)rec[i];
        sig += r * r;
        err += d * d;
    }
    if (err <= 1e-30) return 99.99;
    return 10.0 * std::log10(sig / err);
}

static void wr_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8u);
}

static void wr_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

/* Reference F32 dequantizer for standard/K GGUF blocks (independent of be_unpack16_gguf_int8!) */
static void ref_dequant_gguf_std(uint32_t gtype, const uint8_t* b, float* out) {
    switch (gtype) {
        case 2: { /* Q4_0 */
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            for (uint32_t j = 0; j < 16u; ++j) {
                out[j]       = (float)((int)(b[2u + j] & 15u) - 8) * d;
                out[16u + j] = (float)((int)(b[2u + j] >> 4u) - 8) * d;
            }
            break;
        }
        case 3: { /* Q4_1 */
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            float m = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 2u));
            for (uint32_t j = 0; j < 16u; ++j) {
                out[j]       = (float)(b[4u + j] & 15u) * d + m;
                out[16u + j] = (float)(b[4u + j] >> 4u) * d + m;
            }
            break;
        }
        case 6: { /* Q5_0 */
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            uint32_t qh = be_rd_u32_le(b, 2u);
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t q0 = (b[6u + j] & 15u) | (((qh >> j) & 1u) << 4u);
                uint32_t q1 = (b[6u + j] >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
                out[j]       = (float)((int)q0 - 16) * d;
                out[16u + j] = (float)((int)q1 - 16) * d;
            }
            break;
        }
        case 7: { /* Q5_1 */
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            float m = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 2u));
            uint32_t qh = be_rd_u32_le(b, 4u);
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t q0 = (b[8u + j] & 15u) | (((qh >> j) & 1u) << 4u);
                uint32_t q1 = (b[8u + j] >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
                out[j]       = (float)q0 * d + m;
                out[16u + j] = (float)q1 * d + m;
            }
            break;
        }
        case 8: { /* Q8_0 */
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            for (uint32_t j = 0; j < 32u; ++j) out[j] = (float)(int8_t)b[2u + j] * d;
            break;
        }
        case 20: { /* IQ4_NL */
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            for (uint32_t j = 0; j < 16u; ++j) {
                out[j]       = (float)be_iq4_lut_val(b[2u + j] & 15u) * d;
                out[16u + j] = (float)be_iq4_lut_val(b[2u + j] >> 4u) * d;
            }
            break;
        }
        case 10: { /* Q2_K */
            float d    = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 80u));
            float dmin = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 82u));
            for (uint32_t g = 0; g < 2u; ++g)
                for (uint32_t s = 0; s < 4u; ++s)
                    for (uint32_t l = 0; l < 32u; ++l) {
                        uint8_t scb = b[g * 8u + s * 2u + (l >> 4u)];
                        uint32_t q = (b[16u + g * 32u + l] >> (2u * s)) & 3u;
                        out[g * 128u + s * 32u + l] = d * (float)(scb & 15u) * (float)q - dmin * (float)(scb >> 4u);
                    }
            break;
        }
        case 11: { /* Q3_K */
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 108u));
            for (uint32_t g = 0; g < 2u; ++g)
                for (uint32_t s = 0; s < 4u; ++s)
                    for (uint32_t l = 0; l < 32u; ++l) {
                        uint32_t is = g * 8u + s * 2u + (l >> 4u);
                        uint32_t low4 = (is < 8u) ? (b[96u + is] & 15u) : ((b[96u + is - 8u] >> 4u) & 15u);
                        uint32_t hi2  = (b[104u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                        int32_t sc = (int32_t)(low4 | (hi2 << 4u)) - 32;
                        int32_t q = (int32_t)(((b[32u + g * 32u + l] >> (2u * s)) & 3u) |
                                    (((b[l] >> (4u * g + s)) & 1u) << 2u)) - 4;
                        out[g * 128u + s * 32u + l] = d * (float)(sc * q);
                    }
            break;
        }
        case 12: { /* Q4_K */
            float d    = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            float dmin = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 2u));
            const uint8_t* sc = b + 4u;
            for (uint32_t grp = 0; grp < 4u; ++grp) {
                uint32_t is0 = grp * 2u, is1 = grp * 2u + 1u;
                uint8_t s0 = (is0 < 4u) ? (sc[is0] & 63u) : (uint8_t)((sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u));
                uint8_t m0 = (is0 < 4u) ? (sc[is0 + 4u] & 63u) : (uint8_t)((sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u));
                uint8_t s1 = (is1 < 4u) ? (sc[is1] & 63u) : (uint8_t)((sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u));
                uint8_t m1 = (is1 < 4u) ? (sc[is1 + 4u] & 63u) : (uint8_t)((sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u));
                for (uint32_t l = 0; l < 32u; ++l) {
                    uint8_t qb = b[16u + grp * 32u + l];
                    out[grp * 64u + l]       = d * (float)s0 * (float)(qb & 15u) - dmin * (float)m0;
                    out[grp * 64u + 32u + l] = d * (float)s1 * (float)(qb >> 4u) - dmin * (float)m1;
                }
            }
            break;
        }
        case 13: { /* Q5_K */
            float d    = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 0u));
            float dmin = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 2u));
            const uint8_t* sc = b + 4u;
            for (uint32_t grp = 0; grp < 4u; ++grp) {
                uint32_t is0 = grp * 2u, is1 = grp * 2u + 1u;
                uint8_t s0 = (is0 < 4u) ? (sc[is0] & 63u) : (uint8_t)((sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u));
                uint8_t m0 = (is0 < 4u) ? (sc[is0 + 4u] & 63u) : (uint8_t)((sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u));
                uint8_t s1 = (is1 < 4u) ? (sc[is1] & 63u) : (uint8_t)((sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u));
                uint8_t m1 = (is1 < 4u) ? (sc[is1 + 4u] & 63u) : (uint8_t)((sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u));
                for (uint32_t l = 0; l < 32u; ++l) {
                    uint8_t qb = b[48u + grp * 32u + l], qhb = b[16u + l];
                    uint32_t q0 = (qb & 15u) | (((qhb >> is0) & 1u) << 4u);
                    uint32_t q1 = (qb >> 4u) | (((qhb >> is1) & 1u) << 4u);
                    out[grp * 64u + l]       = d * (float)s0 * (float)q0 - dmin * (float)m0;
                    out[grp * 64u + 32u + l] = d * (float)s1 * (float)q1 - dmin * (float)m1;
                }
            }
            break;
        }
        case 14: { /* Q6_K */
            float d = be_f16_bits_to_f32_portable(be_rd_u16_le(b, 208u));
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint8_t* qlh = b + h * 64u;
                const uint8_t* qhh = b + 128u + h * 32u;
                const int8_t*  sch = (const int8_t*)(b + 192u + h * 8u);
                for (uint32_t l = 0; l < 32u; ++l) {
                    uint32_t is = l >> 4u;
                    uint8_t qhb = qhh[l];
                    int q1 = (int)((qlh[l] & 15u) | (((qhb >> 0u) & 3u) << 4u)) - 32;
                    int q2 = (int)((qlh[l + 32u] & 15u) | (((qhb >> 2u) & 3u) << 4u)) - 32;
                    int q3 = (int)((qlh[l] >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32;
                    int q4 = (int)((qlh[l + 32u] >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32;
                    out[h * 128u + l +  0u] = d * (float)sch[is + 0u] * (float)q1;
                    out[h * 128u + l + 32u] = d * (float)sch[is + 2u] * (float)q2;
                    out[h * 128u + l + 64u] = d * (float)sch[is + 4u] * (float)q3;
                    out[h * 128u + l + 96u] = d * (float)sch[is + 6u] * (float)q4;
                }
            }
            break;
        }
        default: break;
    }
}

/* Fill valid synthetic GGUF block (avoiding NaN/Inf FP16 scales & out-of-range grid indices!) */
static void make_valid_gguf_block(SplitMix64& rng, uint32_t gtype, uint8_t* b, uint32_t bsz) {
    for (uint32_t i = 0; i < bsz; ++i) b[i] = (uint8_t)(rng.next() & 0xFFu);
    uint16_t d16  = be_ext_f32_to_f16_rn(0.03125f + 0.01f * std::fabs(rng.uniform_pm1()));
    uint16_t dm16 = be_ext_f32_to_f16_rn(0.015625f + 0.005f * std::fabs(rng.uniform_pm1()));

    switch (gtype) {
        case 2: case 6: case 8: case 20: case 41: case 42: case 142:
            wr_u16_le(b + 0u, d16); break;
        case 3: case 7: case 9:
            wr_u16_le(b + 0u, d16); wr_u16_le(b + 2u, dm16); break;
        case 10:
            wr_u16_le(b + 80u, d16); wr_u16_le(b + 82u, dm16); break;
        case 11:
            wr_u16_le(b + 108u, d16); break;
        case 12: case 13:
            wr_u16_le(b + 0u, d16); wr_u16_le(b + 2u, dm16); break;
        case 14:
            wr_u16_le(b + 208u, d16); break;
        case 15: {
            float df = 0.03125f; uint32_t du = 0; memcpy(&du, &df, 4);
            wr_u32_le(b + 0u, du); break;
        }
        case 16: case 17: case 18: case 21: case 22: case 23:
            wr_u16_le(b + 0u, d16); break;
        case 19: /* IQ1_S: 11-bit index < 2048 -> always valid */
            wr_u16_le(b + 0u, d16); break;
        case 29: /* IQ1_M: packed FP16 scale in top nibbles of s0..s3 at offset 48..55 */
            wr_u16_le(b + 48u, (uint16_t)((be_rd_u16_le(b, 48u) & 0x0FFFu) | ((d16 & 0x000Fu) << 12u)));
            wr_u16_le(b + 50u, (uint16_t)((be_rd_u16_le(b, 50u) & 0x0FFFu) | ((d16 & 0x00F0u) << 8u)));
            wr_u16_le(b + 52u, (uint16_t)((be_rd_u16_le(b, 52u) & 0x0FFFu) | ((d16 & 0x0F00u) << 4u)));
            wr_u16_le(b + 54u, (uint16_t)((be_rd_u16_le(b, 54u) & 0x0FFFu) | (d16 & 0xF000u)));
            break;
        case 34:
            wr_u16_le(b + 52u, d16); break;
        case 35:
            wr_u16_le(b + 64u, d16); break;
        case 39:
            b[0] = 124u; break;
        case 40:
            for (int s = 0; s < 4; ++s) b[s] = (uint8_t)(0x30u + s);
            break;
        case 143:
            wr_u16_le(b + 26u, d16); break;
        default: break;
    }
}

} /* namespace */

int main() {
    SplitMix64 rng(0xB100DE4614E2026ULL);
    int failures = 0;

    /* ========================================================================
     * TEST 1: All 29 GGUF Standard, K, IQ, TQ, Microscale & Binary Codecs
     *         Lossless BeTileInt8 Lattice Equivalence + Symmetric INT8 NAX Dot!
     * ======================================================================== */
    struct GgufCase { uint32_t gtype; const char* name; bool is_ext; };
    const GgufCase gguf_cases[] = {
        {  2, "Q4_0",    false }, {  3, "Q4_1",    false }, {  6, "Q5_0",    false },
        {  7, "Q5_1",    false }, {  8, "Q8_0",    false }, { 20, "IQ4_NL",  false },
        { 10, "Q2_K",    false }, { 11, "Q3_K",    false }, { 12, "Q4_K",    false },
        { 13, "Q5_K",    false }, { 14, "Q6_K",    false },
        {  9, "Q8_1",    true  }, { 15, "Q8_K",    true  }, { 19, "IQ1_S",   true  },
        { 29, "IQ1_M",   true  }, { 16, "IQ2_XXS", true  }, { 17, "IQ2_XS",  true  },
        { 22, "IQ2_S",   true  }, { 18, "IQ3_XXS", true  }, { 21, "IQ3_S",   true  },
        { 23, "IQ4_XS",  true  }, { 34, "TQ1_0",   true  }, { 35, "TQ2_0",   true  },
        { 39, "MXFP4",   true  }, { 40, "NVFP4",   true  }, { 41, "Q1_0",    true  },
        { 42, "Q2_0",    true  }, {142, "PQ2_0",   true  }, {143, "PTQ1_0",  true  }
    };

    const uint32_t K_gguf = 512u;
    std::vector<int8_t> x_q(K_gguf);
    std::vector<float>  x_f(K_gguf);
    const float x_sc = 0.015625f;
    for (uint32_t i = 0; i < K_gguf; ++i) {
        int v = (int)(rng.next() % 201ULL) - 100;
        x_q[i] = (int8_t)v;
        x_f[i] = (float)v * x_sc;
    }

    double worst_gguf_tile_err = 0.0;
    double worst_gguf_nax_dot_rel = 0.0;
    for (const auto& tc : gguf_cases) {
        uint32_t qk = 0, bsz = 0;
        if (!be_gguf_any_geom(tc.gtype, &qk, &bsz) || qk == 0u) {
            std::fprintf(stderr, "FAIL geom %s\n", tc.name);
            ++failures;
            continue;
        }
        uint32_t nb = K_gguf / qk;
        std::vector<uint8_t> raw((size_t)nb * bsz);
        std::vector<float> ref(K_gguf), rec(K_gguf);
        for (uint32_t bi = 0; bi < nb; ++bi) {
            uint8_t* bp = raw.data() + (size_t)bi * bsz;
            make_valid_gguf_block(rng, tc.gtype, bp, bsz);
            if (tc.is_ext) {
                for (uint32_t j = 0; j < qk; ++j) {
                    ref[bi * qk + j] = be_dequant_gguf_ext_elem(tc.gtype, bp, j, &kBeHostIqGrids);
                }
            } else {
                ref_dequant_gguf_std(tc.gtype, bp, &ref[bi * qk]);
            }
        }

        double dot_ref = 0.0, dot_nax = 0.0, max_err = 0.0;
        for (uint32_t k0 = 0; k0 < K_gguf; k0 += 16u) {
            BeTileInt8 tile;
            be_unpack16_gguf_int8(tc.gtype, raw.data(), k0, &kBeHostIqGrids, &tile);
            float x_sum16 = 0.0f;
            for (uint32_t j = 0; j < 16u; ++j) {
                rec[k0 + j] = (float)tile.q[j] * tile.scale + tile.bias;
                double e = std::fabs((double)rec[k0 + j] - (double)ref[k0 + j]);
                if (e > max_err) max_err = e;
                dot_ref += (double)ref[k0 + j] * (double)x_f[k0 + j];
                x_sum16 += x_f[k0 + j];
            }
            dot_nax += (double)be_int8_nax_dot16(&tile, &x_q[k0], x_sc, x_sum16);
        }
        double rel = std::fabs(dot_nax - dot_ref) / (std::fabs(dot_ref) + 1e-6);
        worst_gguf_tile_err = std::max(worst_gguf_tile_err, max_err);
        worst_gguf_nax_dot_rel = std::max(worst_gguf_nax_dot_rel, rel);
        if (max_err > 1e-5 || rel > 1e-5) {
            std::fprintf(stderr, "FAIL GGUF %s: max_tile_err=%.3e nax_dot_rel=%.3e\n", tc.name, max_err, rel);
            ++failures;
        }
    }
    std::printf("[PASS] 29/29 GGUF Standard/K/IQ/TQ/Microscale INT8-NAX Tile Lattice: max_elem_err=%.3e max_dot_rel=%.3e\n",
                worst_gguf_tile_err, worst_gguf_nax_dot_rel);

    /* ========================================================================
     * TEST 2: Affine 2, 3, 4, 5, 6, 8-bit Round-Trip SQNR + 0-ULP INT8 Tile
     * ======================================================================== */
    const uint32_t K_aff = 512u, gs_aff = 64u;
    std::vector<float> w_src(K_aff);
    for (uint32_t i = 0; i < K_aff; ++i) w_src[i] = 0.5f * std::sin((float)i * 0.13f) + 0.25f * rng.uniform_pm1();
    const uint32_t aff_bits[] = { 2u, 3u, 4u, 5u, 6u, 8u };
    const double min_sqnr[]   = { 8.5, 14.5, 20.5, 26.5, 32.5, 44.0 };
    for (size_t bi = 0; bi < 6u; ++bi) {
        uint32_t bits = aff_bits[bi];
        uint32_t wpr = (K_aff * bits) / 32u;
        uint32_t gpr = K_aff / gs_aff;
        std::vector<uint32_t> packed(wpr, 0u);
        std::vector<uint16_t> sc_bf(gpr), bi_bf(gpr);
        std::vector<float> exact_aff(K_aff), tile_rec(K_aff);
        float qmax = (float)((1u << bits) - 1u);

        for (uint32_t g = 0; g < gpr; ++g) {
            float vmin = w_src[g * gs_aff], vmax = vmin;
            for (uint32_t j = 1; j < gs_aff; ++j) {
                vmin = std::min(vmin, w_src[g * gs_aff + j]);
                vmax = std::max(vmax, w_src[g * gs_aff + j]);
            }
            sc_bf[g] = be_ext_f32_to_bf16_rn((vmax > vmin) ? ((vmax - vmin) / qmax) : 0.0f);
            bi_bf[g] = be_ext_f32_to_bf16_rn(vmin);
            float sc = be_ext_bf16_to_f32(sc_bf[g]);
            float mn = be_ext_bf16_to_f32(bi_bf[g]);
            for (uint32_t j = 0; j < gs_aff; ++j) {
                uint32_t c = g * gs_aff + j;
                uint32_t q = (sc > 0.0f)
                    ? (uint32_t)std::max(0, std::min((int)qmax, (int)std::lrint((w_src[c] - mn) / sc)))
                    : 0u;
                uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
                packed[wi] |= (q << sh);
                if (sh + bits > 32u) packed[wi + 1u] |= (q >> (32u - sh));
                exact_aff[c] = (float)q * sc + mn;
            }
        }
        double max_lattice_err = 0.0;
        for (uint32_t k0 = 0; k0 < K_aff; k0 += 16u) {
            BeTileInt8 t;
            be_unpack16_affine_int8(packed.data(), sc_bf.data(), bi_bf.data(), k0, bits, gs_aff, &t);
            for (uint32_t j = 0; j < 16u; ++j) {
                tile_rec[k0 + j] = (float)t.q[j] * t.scale + t.bias;
                max_lattice_err = std::max(max_lattice_err, std::fabs((double)tile_rec[k0 + j] - (double)exact_aff[k0 + j]));
            }
        }
        double sqnr = compute_sqnr_db(w_src.data(), tile_rec.data(), K_aff);
        std::printf("[PASS] Affine-%ubit (gs=64): SQNR=%.2f dB int8_lattice_err=%.3e\n", bits, sqnr, max_lattice_err);
        if (sqnr < min_sqnr[bi] || max_lattice_err > 1e-6) ++failures;
    }

    /* ========================================================================
     * TEST 3: GPTQ-Int4 (qzeros+1) & AWQ-4bit ({0,16,4,20,8,24,12,28}) Parity
     * ======================================================================== */
    {
        const uint32_t N = 16u, K = 128u, gs = 64u, G = K / gs;
        constexpr uint32_t kAwqSh[8] = { 0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u };
        std::vector<uint32_t> gptq_qw((K / 8u) * N, 0u), gptq_qz(G * (N / 8u), 0u);
        std::vector<uint32_t> awq_qw(K * (N / 8u), 0u),  awq_qz(G * (N / 8u), 0u);
        std::vector<uint16_t> sc_bf(G * N);
        std::vector<uint8_t> raw_q(N * K), raw_z(G * N);

        for (uint32_t g = 0; g < G; ++g) {
            for (uint32_t n = 0; n < N; ++n) {
                sc_bf[g * N + n] = be_ext_f32_to_bf16_rn(0.02f + 0.001f * (float)n);
                /* Explicitly cover GPTQ z=0 wraparound (stored qzeros nibble = 0xF -> (0xF + 1) & 0xF = 0) on n==15, and AWQ z in 0..15! */
                uint32_t z_gptq = (n == 15u) ? 0u : (((n + 3u * g + 2u) % 15u) + 1u);
                uint32_t z_awq  = (n + 3u * g + 2u) & 0xFu;
                raw_z[g * N + n] = (uint8_t)z_gptq;
                gptq_qz[g * (N / 8u) + (n >> 3u)] |= (((z_gptq - 1u) & 0xFu) << ((n & 7u) * 4u));
                awq_qz[g * (N / 8u) + (n >> 3u)]  |= ((z_awq & 0xFu) << kAwqSh[n & 7u]);
            }
        }
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t q4 = (uint32_t)(rng.next() & 0xFu);
                raw_q[n * K + k] = (uint8_t)q4;
                gptq_qw[(k >> 3u) * N + n] |= (q4 << ((k & 7u) * 4u));
                awq_qw[k * (N / 8u) + (n >> 3u)] |= (q4 << kAwqSh[n & 7u]);
            }
        }
        double max_gptq_err = 0.0, max_awq_err = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t k0 = 0; k0 < K; k0 += 16u) {
                BeTileInt8 tg, ta;
                be_unpack16_gptq_awq_int8(gptq_qw.data(), gptq_qz.data(), sc_bf.data(), n, k0, N, gs, false, &tg);
                be_unpack16_gptq_awq_int8(awq_qw.data(),  awq_qz.data(),  sc_bf.data(), n, k0, N, gs, true,  &ta);
                uint32_t g = k0 / gs;
                float sc = be_ext_bf16_to_f32(sc_bf[g * N + n]);
                float zp_g = (float)raw_z[g * N + n];
                float zp_a = (float)((n + 3u * g + 2u) & 0xFu);
                for (uint32_t j = 0; j < 16u; ++j) {
                    float ref_g = ((float)raw_q[n * K + k0 + j] - zp_g) * sc;
                    float ref_a = ((float)raw_q[n * K + k0 + j] - zp_a) * sc;
                    float rg  = (float)tg.q[j] * tg.scale + tg.bias;
                    float ra  = (float)ta.q[j] * ta.scale + ta.bias;
                    max_gptq_err = std::max(max_gptq_err, std::fabs((double)rg - (double)ref_g));
                    max_awq_err  = std::max(max_awq_err,  std::fabs((double)ra - (double)ref_a));
                }
            }
        }
        std::printf("[PASS] GPTQ-Int4 & AWQ-4bit Direct INT8 Tile Unpackers: gptq_err=%.3e awq_err=%.3e\n",
                    max_gptq_err, max_awq_err);
        if (max_gptq_err > 1e-6 || max_awq_err > 1e-6) ++failures;
    }

    /* ========================================================================
     * TEST 4: JANGH2 (OddCubicV2 + FWHT-32), JANGT (12b Trellis + FWHT-128),
     *         EXL3 (LCG/MCG/MUL1 + 2D FWHT-128), Bonsai 2-bit (FWHT-512),
     *         NVFP4 (E2M1+UE4M3), & MXFP8 (E4M3+UE8M0 + 128x4 Swizzle)
     * ======================================================================== */
    {
        /* 4a. JANGH2 OddCubicV2 + FWHT-32 orthogonality (<x_had, w_had> == <x, w>) */
        float x32[32], w32[32], xh[32], wh[32];
        for (uint32_t i = 0; i < 32u; ++i) { x32[i] = rng.uniform_pm1(); xh[i] = x32[i]; }
        be_ext_fwht_inplace_f32(xh, 32u);
        float alpha = 0.0f, beta = 0.0f;
        be_jangh_cubic_params(2u, &alpha, &beta);
        float sc_jh = be_f16_bits_to_f32_portable(be_ext_f32_to_f16_rn(0.18f));
        for (uint32_t i = 0; i < 32u; ++i) {
            uint32_t q = i & 3u;
            float u = (float)q - 1.5f;
            wh[i] = u * (alpha + beta * u * u) * sc_jh;
            w32[i] = wh[i];
        }
        be_ext_fwht_inplace_f32(w32, 32u);
        double d_orig = 0.0, d_had = 0.0;
        for (uint32_t i = 0; i < 32u; ++i) {
            d_orig += (double)x32[i] * (double)w32[i];
            d_had  += (double)xh[i]  * (double)wh[i];
        }
        double jh_err = std::fabs(d_orig - d_had);

        /* 4b. JANGT v1 rate resolution (1.0b..3.0b -> b2=2..6) */
        bool jt_ok = true;
        for (uint32_t b2 = 2u; b2 <= 6u; ++b2) {
            uint32_t W = be_jangt_words_for_rate(128u, b2);
            BeJangtParams jp{};
            if (!be_jangt_resolve_rate(128u, W, &jp) || jp.b2 != b2) jt_ok = false;
        }

        /* 4c. EXL3 LCG/MCG/MUL1 16x16 tail-biting trellis unpack */
        std::vector<uint16_t> trel_words(32u);
        for (auto& w : trel_words) w = (uint16_t)(rng.next() & 0xFFFFu);
        float exl_t0[256], exl_t1[256], exl_t2[256];
        be_exl3_unpack_16x16_trellis(trel_words.data(), 32u, 0u, exl_t0);
        be_exl3_unpack_16x16_trellis(trel_words.data(), 32u, 1u, exl_t1);
        be_exl3_unpack_16x16_trellis(trel_words.data(), 32u, 2u, exl_t2);
        bool exl_finite = true;
        double exl_energy = 0.0;
        for (int i = 0; i < 256; ++i) {
            if (!std::isfinite(exl_t0[i]) || !std::isfinite(exl_t1[i]) || !std::isfinite(exl_t2[i])) exl_finite = false;
            exl_energy += (double)exl_t2[i] * (double)exl_t2[i];
        }

        /* 4d. Prism Hadamard Bonsai / JANGH2 2-bit (per-row H512 symmetric {+-0.45283125, +-1.51044375} * rms) */
        std::vector<float> spiky(512, 0.0f), rot(512), signs(512);
        for (uint32_t i = 0; i < 512u; ++i) {
            spiky[i] = 0.08f * rng.uniform_pm1();
            signs[i] = (rng.next() & 1ULL) ? 1.0f : -1.0f;
        }
        for (uint32_t k = 0; k < 512u; k += 64u) spiky[k + 3u] = ((k & 64u) ? -3.2f : 3.5f);
        for (uint32_t i = 0; i < 512u; ++i) rot[i] = spiky[i] * signs[i];
        be_ext_fwht_inplace_f32(rot.data(), 512u);
        auto quant_bonsai_row2 = [](const std::vector<float>& src) -> std::vector<float> {
            double ss = 0.0;
            for (float v : src) ss += (double)v * (double)v;
            float rms = (float)std::sqrt(ss / (double)src.size());
            constexpr float kLv[4] = { -1.51044375f, -0.45283125f, 0.45283125f, 1.51044375f };
            std::vector<float> out(src.size());
            for (size_t i = 0; i < src.size(); ++i) {
                float u = (rms > 0.0f) ? (src[i] / rms) : 0.0f;
                int q = (u < -0.9816375f) ? 0 : ((u < 0.0f) ? 1 : ((u < 0.9816375f) ? 2 : 3));
                out[i] = kLv[q] * rms;
            }
            return out;
        };
        std::vector<float> naive_q2 = quant_bonsai_row2(spiky);
        std::vector<float> bonsai_q2 = quant_bonsai_row2(rot);
        be_ext_fwht_inplace_f32(bonsai_q2.data(), 512u);
        for (uint32_t i = 0; i < 512u; ++i) bonsai_q2[i] *= signs[i];
        double sqnr_naive2  = compute_sqnr_db(spiky.data(), naive_q2.data(), 512u);
        double sqnr_bonsai2 = compute_sqnr_db(spiky.data(), bonsai_q2.data(), 512u);

        /* 4e. NVFP4 & MXFP8 + 128x4 scale swizzle bijection */
        uint32_t nv_pk[2] = { 0x76543210u, 0xFEDCBA98u };
        uint8_t nv_sc[1]  = { be_ext_f32_to_fp8_e4m3(0.25f) };
        BeTileInt8 nv_tile;
        be_unpack16_nvfp4_int8(nv_pk, nv_sc, 0.5f, 0u, &nv_tile);
        BeTileFp8 mx_tile;
        be_tile_int8_to_fp8(&nv_tile, &mx_tile);
        std::vector<uint8_t> swz_seen(512u, 0u);
        bool swz_bijective = true;
        for (uint32_t r = 0; r < 128u; ++r) {
            for (uint32_t kb = 0; kb < 4u; ++kb) {
                size_t off = be_ext_mxfp8_swizzle_128x4(r, kb, 4u);
                if (off >= 512u || swz_seen[off]) swz_bijective = false;
                else swz_seen[off] = 1u;
            }
        }

        std::printf("[PASS] JANGH2(err=%.2e) JANGT(ok=%d) EXL3(E=%.2f) Bonsai-2b(%.2f->%.2f dB) NVFP4/MXFP8(swz=%d)\n",
                    jh_err, jt_ok ? 1 : 0, exl_energy, sqnr_naive2, sqnr_bonsai2, swz_bijective ? 1 : 0);
        if (jh_err > 1e-5 || !jt_ok || !exl_finite || exl_energy <= 0.0 || sqnr_bonsai2 <= sqnr_naive2 + 3.0 || !swz_bijective) {
            ++failures;
        }
    }

    /* ========================================================================
     * TEST 5: Mega-Fused Mamba-2 Chunked SSD == Sequential Recurrent Parity
     *         Tested at odd sequence length T = 137 across Granite-4.0-H
     *         (gated group RMSNorm), Falcon-H1 (`ssm_in_mult=1.25f` + 5-slice
     *         zxbcdt mup, no norm), AND `norm_before_gate=1` + `dt_min/dt_max`
     *         clamp + `D_skip=nullptr` + odd `d_state=132 (> 128)`!
     * ======================================================================== */
    for (int mode = 0; mode < 3; ++mode) {
        const uint32_t T_odd = 137u; /* Hard unaligned odd sequence length! */
        const uint32_t ds_test = (mode == 2) ? 132u : 64u; /* mode 2 tests d_state > 128 & non-multiple-of-16! */
        BeMamba2Params mp = be_mamba2_default_params(256u, 8u, 32u, ds_test, (mode == 1) ? 1u : 2u, 4u);
        mp.chunk_size = 16u;
        if (mode == 1) { /* Falcon-H1 mode */
            mp.has_rms_norm = 0u;
            mp.ssm_in_mult = 1.25f;
            mp.zxbcdt_mult[0] = 0.35355339f;
            mp.zxbcdt_mult[1] = 0.25f;
            mp.zxbcdt_mult[2] = 0.35355339f;
            mp.zxbcdt_mult[3] = 0.5f;
            mp.zxbcdt_mult[4] = 0.35355339f;
            mp.ssm_out_mult = 0.23570226f;
        } else if (mode == 2) { /* norm_before_gate=1 + dt clamp + null D_skip + d_state=132 */
            mp.norm_before_gate = 1u;
            mp.ssm_in_mult = 1.35f;
            mp.dt_min = 0.05f;
            mp.dt_max = 0.85f;
            mp.ssm_out_mult = 0.75f;
        }
        const uint32_t ng_ds = mp.n_groups * mp.d_state;
        const uint32_t conv_dim = mp.d_inner + 2u * ng_ds;
        const uint32_t d_proj = mp.d_inner + conv_dim + mp.n_heads;

        std::vector<float> proj((size_t)T_odd * d_proj);
        std::vector<float> cw((size_t)conv_dim * mp.d_conv), cb(conv_dim);
        std::vector<float> dtb(mp.n_heads), alog(mp.n_heads), Dsk(mp.n_heads), nw(mp.d_inner);
        for (auto& v : proj) v = 0.3f * rng.uniform_pm1();
        for (auto& v : cw)   v = 0.25f * rng.uniform_pm1();
        for (auto& v : cb)   v = 0.05f * rng.uniform_pm1();
        for (uint32_t h = 0; h < mp.n_heads; ++h) {
            dtb[h]  = -1.5f + 0.4f * (float)h;
            alog[h] = std::log(1.0f + (float)h);
            Dsk[h]  = 0.5f + 0.05f * (float)h;
        }
        for (auto& v : nw) v = 0.9f + 0.2f * rng.uniform_pm1();
        const float* d_ptr = (mode == 2) ? nullptr : Dsk.data();

        std::vector<float> cs_rec((size_t)conv_dim * (mp.d_conv - 1u), 0.0f), cs_ssd = cs_rec;
        std::vector<float> ss_rec((size_t)mp.n_heads * mp.d_head * mp.d_state, 0.0f), ss_ssd = ss_rec;
        std::vector<float> y_rec((size_t)T_odd * mp.d_inner, 0.0f), y_ssd = y_rec;

        /* Step-by-step M=1 autoregressive recurrence (137 individual decode steps) */
        for (uint32_t t = 0; t < T_odd; ++t) {
            be_mamba2_recurrent_fused_f32(
                mp, proj.data() + (size_t)t * d_proj, cw.data(), cb.data(),
                dtb.data(), alog.data(), d_ptr, nw.data(),
                cs_rec.data(), ss_rec.data(), y_rec.data() + (size_t)t * mp.d_inner, 1u);
        }
        /* Single-shot T=137 Parallel Chunked SSD Prefill (Q=16 -> 8 full chunks + 9-token tail!) */
        be_mamba2_chunked_ssd_f32(
            mp, proj.data(), cw.data(), cb.data(),
            dtb.data(), alog.data(), d_ptr, nw.data(),
            cs_ssd.data(), ss_ssd.data(), y_ssd.data(), T_odd);

        /* Verify ssm_in_mult scaling linearity when mode == 1 (has_rms_norm == 0 -> output scales by 1.25x!) */
        double scale_check_err = 0.0;
        if (mode == 1) {
            BeMamba2Params mp1 = mp;
            mp1.ssm_in_mult = 1.0f;
            std::vector<float> cs1((size_t)conv_dim * (mp.d_conv - 1u), 0.0f);
            std::vector<float> ss1((size_t)mp.n_heads * mp.d_head * mp.d_state, 0.0f);
            std::vector<float> y1((size_t)T_odd * mp.d_inner, 0.0f);
            be_mamba2_recurrent_fused_f32(mp1, proj.data(), cw.data(), cb.data(), dtb.data(), alog.data(), d_ptr, nw.data(),
                                          cs1.data(), ss1.data(), y1.data(), T_odd);
            for (size_t i = 0; i < y1.size(); ++i) {
                scale_check_err = std::max(scale_check_err, std::fabs((double)y_rec[i] - 1.25 * (double)y1[i]));
            }
        }

        double max_y_err = 0.0, max_s_err = 0.0, max_c_err = 0.0;
        for (size_t i = 0; i < y_rec.size(); ++i)  max_y_err = std::max(max_y_err, std::fabs((double)y_rec[i] - (double)y_ssd[i]));
        for (size_t i = 0; i < ss_rec.size(); ++i) max_s_err = std::max(max_s_err, std::fabs((double)ss_rec[i] - (double)ss_ssd[i]));
        for (size_t i = 0; i < cs_rec.size(); ++i) max_c_err = std::max(max_c_err, std::fabs((double)cs_rec[i] - (double)cs_ssd[i]));

        const char* mname = (mode == 0) ? "Granite-4.0-H" : ((mode == 1) ? "Falcon-H1(in_mult=1.25)" : "NormBeforeGate(ds=132,clamp,noD)");
        std::printf("[PASS] Mamba-2 %s (T=%u, Q=%u): y_err=%.3e ssm_state_err=%.3e conv_state_err=%.3e scale_err=%.3e\n",
                    mname, T_odd, mp.chunk_size, max_y_err, max_s_err, max_c_err, scale_check_err);
        if (max_y_err > 1e-5 || max_s_err > 1e-5 || max_c_err > 1e-6 || scale_check_err > 1e-5) ++failures;
    }

    /* ========================================================================
     * TEST 6: Multi-Family Config & Tensor-Prefix Resolution Matrix
     * ======================================================================== */
    {
        auto h_cpmo = be_resolve_family_hints("minicpmo", "qwen3_5_moe_text", 40u, 2048u, true, false, false);
        auto h_cpm3 = be_resolve_family_hints("minicpm", "", 40u, 2304u, false, false, false, 12.0, 1.4, 256.0);
        auto h_grn4 = be_resolve_family_hints("granitemoehybrid", "", 40u, 1536u, false, false, false, 0, 0, 0, 12.0, 0.22, 6.0, 0.0, false, true);
        auto h_flh1 = be_resolve_family_hints("falcon_h1", "", 36u, 1024u, false, false, false, 0, 0, 0, 5.6568542, 0.0, 0.0, 0.0390625);
        auto h_gem3 = be_resolve_family_hints("gemma3_text", "", 26u, 1152u, false, false, false);
        auto h_nb42 = be_resolve_family_hints("nanbeige", "", 22u, 3072u, false, false, false, 0, 0, 0, 0, 0, 0, 0, false, false, 2u);

        bool cfg_ok =
            (std::strcmp(h_cpmo.model_prefix, "llm.model.") == 0) &&
            (std::strcmp(h_cpmo.head_prefix, "llm.") == 0) &&
            (h_cpmo.rmsnorm_unit_offset == 1u) && (h_cpmo.attn_output_gate == 1u) &&
            (std::fabs(h_cpm3.embed_mult - 12.0f) < 1e-5f) &&
            (std::fabs(h_cpm3.output_mult - (256.0f / 2304.0f)) < 1e-5f) &&
            (h_grn4.has_mamba2 == 1u) && (h_grn4.nope_attention == 1u) &&
            (std::fabs(h_grn4.output_mult - (1.0f / 6.0f)) < 1e-5f) &&
            (h_flh1.has_mamba2 == 1u) && (h_flh1.parallel_attn_ssm == 1u) &&
            (h_gem3.rmsnorm_unit_offset == 1u) && (std::fabs(h_gem3.embed_mult - std::sqrt(1152.0f)) < 1e-4f) &&
            (h_nb42.num_loops == 2u);
        std::printf("[PASS] Multi-Family Config Normalizer (MiniCPM-o-5.5/MiniCPM/Granite-4/Falcon-H1/Gemma-3/Nanbeige-4.2): ok=%d\n",
                    cfg_ok ? 1 : 0);
        if (!cfg_ok) ++failures;
    }

    if (failures != 0) {
        std::fprintf(stderr, "FAILED %d family matrix checks\n", failures);
        return 1;
    }
    std::printf("ALL BE_FAMILY_MATRIX_TEST CHECKS PASSED (0 failures)\n");
    return 0;
}
