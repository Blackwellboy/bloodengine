/*
 * spark_mxfp6_bonsai_tq_test.cpp — Standalone Host C++17 Reference & Parity Suite:
 *   1. OCP MXFP6 (`e2m3` 4+2b split-plane + UE8M0) exhaustive codebook & odd-shape FP64 GEMM parity
 *   2. Bonsai 1.75b (`Ternary26`, 5 trits/byte) & BitNet `PTQ1_0` exhaustive trit/bit & odd-shape FP64 parity
 *   3. Word-packed `TQ2` & `TQ4` (`INT4-WHT`) KV quant/dequant, WHT orthogonality, rotated-Q dot-product
 *      equivalence, and Direct-FP8 E4M3 attention accuracy on `d = 64, 128, 256, 512`
 *   4. `be_expert_offload.h` cross-platform C++17 linkage & UMA zero-RAM-tier invariant check
 *
 * Build & run locally:
 *   clang++ -std=c++17 -O2 -Wall -Wextra -Werror \
 *     -I../../include -I. spark_mxfp6_bonsai_tq_test.cpp -o /tmp/spark_mxfp6_bonsai_tq_test
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "spark_mxfp6_bonsai_tq.cuh"
#include "be_expert_offload.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace bloodengine::spark::quant_ext;

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    /* Approximate N(0, 1) via Bates/CLT sum of 12 uniforms - 6.0 */
    float next_gauss() {
        double acc = 0.0;
        for (int i = 0; i < 12; ++i) {
            acc += static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        }
        return static_cast<float>(acc - 6.0);
    }
};

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

double rel_l2_error(const std::vector<double>& a, const std::vector<double>& b) {
    CHECK(a.size() == b.size(), "rel_l2_error size mismatch");
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

double cosine_sim(const std::vector<double>& a, const std::vector<double>& b) {
    CHECK(a.size() == b.size(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na  += a[i] * a[i];
        nb  += b[i] * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

void gemm_f32_ref_f64(
    const std::vector<float>& w_nk, const std::vector<float>& x_mk,
    std::vector<double>& y_mn, uint32_t M, uint32_t N, uint32_t K)
{
    y_mn.assign(static_cast<size_t>(M) * N, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(w_nk[static_cast<size_t>(n) * K + k])
                     * static_cast<double>(x_mk[static_cast<size_t>(m) * K + k]);
            }
            y_mn[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

void test_mxfp6_e2m3() {
    CHECK(sizeof(Mxfp6Block32) == 25u, "Mxfp6Block32 must be 25 bytes");
    CHECK((strata_mxfp6_slot_bytes(137u, 317u) & 255u) == 0u, "MXFP6 Strata slot must be 256B aligned");

    /* 1. Exhaustive 64-code round-trip through split 4+2b packing (two 32-elem blocks). */
    for (int half = 0; half < 2; ++half) {
        float src[32]{};
        for (int i = 0; i < 32; ++i) {
            src[i] = mxfp6_e2m3_code_to_f32(static_cast<uint32_t>(half * 32 + i));
        }
        Mxfp6Block32 blk{};
        mxfp6_quantize_block_host(src, &blk);
        float dec[32]{};
        mxfp6_dequant_block_host(&blk, dec);
        for (int i = 0; i < 32; ++i) {
            CHECK(std::fabs(dec[i] - src[i]) == 0.0f,
                  "MXFP6 code %d round-trip mismatch: got %.6f want %.6f",
                  half * 32 + i, dec[i], src[i]);
        }
    }

    /* 2. All-zero block edge case. */
    {
        float zeros[32]{};
        Mxfp6Block32 blk{};
        mxfp6_quantize_block_host(zeros, &blk);
        float dec[32]{};
        mxfp6_dequant_block_host(&blk, dec);
        for (int i = 0; i < 32; ++i) {
            CHECK(dec[i] == 0.0f, "MXFP6 zero block mismatch at %d", i);
        }
    }

    /* 3. Odd, unaligned matrix shapes (137, 317, 1025) vs FP64 exact references. */
    XorShift64 rng(0xBEEF0006ULL);
    const uint32_t shapes[3][3] = {
        { 1u, 137u,  317u },
        { 5u, 317u,  137u },
        { 3u,  67u, 1025u },
    };
    for (const auto& sh : shapes) {
        const uint32_t M = sh[0], N = sh[1], K = sh[2];
        const uint32_t bpr = (K + 31u) >> 5u;
        std::vector<float> w_orig(static_cast<size_t>(N) * K);
        std::vector<float> x(static_cast<size_t>(M) * K);
        for (float& v : w_orig) v = rng.next_gauss() * 0.5f;
        for (float& v : x)      v = rng.next_gauss() * 0.5f;

        std::vector<Mxfp6Block32> w_q(static_cast<size_t>(N) * bpr);
        std::vector<float> w_deq(static_cast<size_t>(N) * K, 0.0f);
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t b = 0u; b < bpr; ++b) {
                float blk_in[32]{};
                const uint32_t k0 = b << 5u;
                const uint32_t ke = (k0 + 32u <= K) ? 32u : (K - k0);
                for (uint32_t i = 0u; i < ke; ++i) blk_in[i] = w_orig[static_cast<size_t>(n) * K + k0 + i];
                mxfp6_quantize_block_host(blk_in, &w_q[static_cast<size_t>(n) * bpr + b]);

                float blk_out[32]{};
                mxfp6_dequant_block_host(&w_q[static_cast<size_t>(n) * bpr + b], blk_out);
                for (uint32_t i = 0u; i < ke; ++i) w_deq[static_cast<size_t>(n) * K + k0 + i] = blk_out[i];
            }
        }

        std::vector<double> y_mxfp6(static_cast<size_t>(M) * N, 0.0);
        mxfp6_gemm_ref_f64(w_q.data(), x.data(), y_mxfp6.data(), M, N, K);

        std::vector<double> y_deq_f64, y_orig_f64;
        gemm_f32_ref_f64(w_deq, x, y_deq_f64, M, N, K);
        gemm_f32_ref_f64(w_orig, x, y_orig_f64, M, N, K);

        const double exact_err = rel_l2_error(y_mxfp6, y_deq_f64);
        const double quant_err = rel_l2_error(y_mxfp6, y_orig_f64);
        const double cos_s     = cosine_sim(y_mxfp6, y_orig_f64);
        CHECK(exact_err < 1e-12, "MXFP6 (%u,%u,%u) exact FP64 mismatch: %.3e", M, N, K, exact_err);
        CHECK(quant_err < 0.04,  "MXFP6 (%u,%u,%u) quant rel_l2 too high: %.4f", M, N, K, quant_err);
        CHECK(cos_s > 0.999,     "MXFP6 (%u,%u,%u) cosine sim too low: %.6f", M, N, K, cos_s);
        std::printf("  [PASS] MXFP6 (%u x %u x %u): exact_err=%.2e rel_l2=%.4f cos=%.6f\n",
                    M, N, K, exact_err, quant_err, cos_s);
    }
}

void test_bonsai_and_bitnet() {
    CHECK(sizeof(BitNetPtq10Block128) == 18u, "BitNetPtq10Block128 must be 18 bytes (1.125 bpw)");
    CHECK(sizeof(BonsaiTernary26Block128) == 28u, "BonsaiTernary26Block128 must be 28 bytes (1.750 bpw)");
    CHECK((strata_bonsai_ternary_slot_bytes(137u, 317u, BONSAI_FMT_TERNARY26) & 255u) == 0u,
          "Bonsai Strata slot must be 256B aligned");

    /* 1. Exhaustive verification of all 243 valid base-3 5-trit encodings + out-of-range fallback. */
    for (uint32_t c = 0u; c < 243u; ++c) {
        const int8_t t0 = ternary26_decode_trit(static_cast<uint8_t>(c), 0u);
        const int8_t t1 = ternary26_decode_trit(static_cast<uint8_t>(c), 1u);
        const int8_t t2 = ternary26_decode_trit(static_cast<uint8_t>(c), 2u);
        const int8_t t3 = ternary26_decode_trit(static_cast<uint8_t>(c), 3u);
        const int8_t t4 = ternary26_decode_trit(static_cast<uint8_t>(c), 4u);
        const uint32_t re = static_cast<uint32_t>(t0 + 1)
                          + 3u  * static_cast<uint32_t>(t1 + 1)
                          + 9u  * static_cast<uint32_t>(t2 + 1)
                          + 27u * static_cast<uint32_t>(t3 + 1)
                          + 81u * static_cast<uint32_t>(t4 + 1);
        CHECK(re == c, "Ternary26 base-3 round-trip failed for code %u (got %u)", c, re);
    }
    for (uint32_t c = 243u; c < 256u; ++c) {
        for (uint32_t s = 0u; s < 5u; ++s) {
            CHECK(ternary26_decode_trit(static_cast<uint8_t>(c), s) == 0,
                  "Ternary26 invalid byte %u slot %u must decode to 0", c, s);
        }
    }

    /* 2. Exact round-trip on pure ternary {-0.5, 0, +0.5} & pure binary {-0.5, +0.5} blocks. */
    {
        float t_src[128]{};
        float b_src[128]{};
        for (int i = 0; i < 128; ++i) {
            t_src[i] = static_cast<float>((i % 3) - 1) * 0.5f;
            b_src[i] = ((i & 1) ? 0.5f : -0.5f);
        }
        BonsaiTernary26Block128 tblk{};
        bonsai_ternary26_quantize_block_host(t_src, &tblk);
        float t_dec[128]{};
        bonsai_ternary26_dequant_block_host(&tblk, t_dec);
        for (int i = 0; i < 128; ++i) {
            const int expect_sign = (i % 3) - 1;
            const int got_sign = (t_dec[i] > 0.0f) ? 1 : ((t_dec[i] < 0.0f) ? -1 : 0);
            CHECK(got_sign == expect_sign, "Bonsai ternary sign mismatch at %d", i);
        }

        BitNetPtq10Block128 bblk{};
        bitnet_ptq1_0_quantize_block_host(b_src, &bblk);
        float b_dec[128]{};
        bitnet_ptq1_0_dequant_block_host(&bblk, b_dec);
        for (int i = 0; i < 128; ++i) {
            CHECK(std::fabs(b_dec[i] - b_src[i]) < 1e-4f,
                  "BitNet PTQ1_0 exact binary mismatch at %d: got %.6f want %.6f", i, b_dec[i], b_src[i]);
        }
    }

    /* 3. Odd, unaligned matrix shapes (137, 317, 1025) vs FP64 exact references. */
    XorShift64 rng(0xB045A101ULL);
    const uint32_t shapes[3][3] = {
        { 1u, 137u,  317u },
        { 5u, 317u,  137u },
        { 2u,  71u, 1025u },
    };
    for (const auto& sh : shapes) {
        const uint32_t M = sh[0], N = sh[1], K = sh[2];
        const uint32_t bpr = (K + 127u) >> 7u;
        std::vector<float> w_orig(static_cast<size_t>(N) * K);
        std::vector<float> x(static_cast<size_t>(M) * K);
        for (float& v : w_orig) v = rng.next_gauss();
        for (float& v : x)      v = rng.next_gauss();

        std::vector<BonsaiTernary26Block128> wt(static_cast<size_t>(N) * bpr);
        std::vector<BitNetPtq10Block128>     wb(static_cast<size_t>(N) * bpr);
        std::vector<float> wt_deq(static_cast<size_t>(N) * K, 0.0f);
        std::vector<float> wb_deq(static_cast<size_t>(N) * K, 0.0f);

        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t b = 0u; b < bpr; ++b) {
                float blk_in[128]{};
                const uint32_t k0 = b << 7u;
                const uint32_t ke = (k0 + 128u <= K) ? 128u : (K - k0);
                for (uint32_t i = 0u; i < ke; ++i) blk_in[i] = w_orig[static_cast<size_t>(n) * K + k0 + i];

                bonsai_ternary26_quantize_block_host(blk_in, &wt[static_cast<size_t>(n) * bpr + b]);
                bitnet_ptq1_0_quantize_block_host(blk_in, &wb[static_cast<size_t>(n) * bpr + b]);

                float dt[128]{}, db[128]{};
                bonsai_ternary26_dequant_block_host(&wt[static_cast<size_t>(n) * bpr + b], dt);
                bitnet_ptq1_0_dequant_block_host(&wb[static_cast<size_t>(n) * bpr + b], db);
                for (uint32_t i = 0u; i < ke; ++i) {
                    wt_deq[static_cast<size_t>(n) * K + k0 + i] = dt[i];
                    wb_deq[static_cast<size_t>(n) * K + k0 + i] = db[i];
                }
            }
        }

        std::vector<double> yt(static_cast<size_t>(M) * N), yb(static_cast<size_t>(M) * N);
        bonsai_ternary26_gemm_ref_f64(wt.data(), x.data(), yt.data(), M, N, K);
        bitnet_ptq1_0_gemm_ref_f64(wb.data(), x.data(), yb.data(), M, N, K);

        std::vector<double> yt_deq, yb_deq, y_orig;
        gemm_f32_ref_f64(wt_deq, x, yt_deq, M, N, K);
        gemm_f32_ref_f64(wb_deq, x, yb_deq, M, N, K);
        gemm_f32_ref_f64(w_orig, x, y_orig, M, N, K);

        const double et = rel_l2_error(yt, yt_deq);
        const double eb = rel_l2_error(yb, yb_deq);
        const double ct = cosine_sim(yt, y_orig);
        const double cb = cosine_sim(yb, y_orig);
        CHECK(et < 1e-12, "Bonsai (%u,%u,%u) exact FP64 mismatch: %.3e", M, N, K, et);
        CHECK(eb < 1e-12, "BitNet (%u,%u,%u) exact FP64 mismatch: %.3e", M, N, K, eb);
        CHECK(ct > 0.85,  "Bonsai (%u,%u,%u) cosine sim too low: %.4f", M, N, K, ct);
        CHECK(cb > 0.72,  "BitNet (%u,%u,%u) cosine sim too low: %.4f", M, N, K, cb);
        std::printf("  [PASS] Bonsai 1.75b / BitNet PTQ1_0 (%u x %u x %u): exact_t=%.2e exact_b=%.2e cos_t=%.4f cos_b=%.4f\n",
                    M, N, K, et, eb, ct, cb);
    }
}

void test_tq2_tq4_and_direct_fp8_kv() {
    XorShift64 rng(0x70240512ULL);
    const uint32_t dims[4] = { 64u, 128u, 256u, 512u };

    for (uint32_t d : dims) {
        const uint32_t wht_b = (d >= 128u) ? 128u : 64u;
        std::vector<float> q(d), k(d);
        for (uint32_t i = 0u; i < d; ++i) {
            q[i] = rng.next_gauss();
            k[i] = rng.next_gauss();
        }
        /* Inject heavy outlier channel (real LLM RoPE KV behavior) to validate WHT rotation! */
        k[3]  *= 8.0f;
        k[17] *= -6.0f;

        /* 1. Verify WHT orthogonality & involution: H(Hx) == x and (Hq).(Hk) == q.k */
        std::vector<float> qh = q, kh = k;
        for (uint32_t off = 0u; off < d; off += wht_b) {
            wht_inplace_host(qh.data() + off, wht_b);
            wht_inplace_host(kh.data() + off, wht_b);
        }
        double dot_orig = 0.0, dot_rot = 0.0;
        for (uint32_t i = 0u; i < d; ++i) {
            dot_orig += static_cast<double>(q[i])  * static_cast<double>(k[i]);
            dot_rot  += static_cast<double>(qh[i]) * static_cast<double>(kh[i]);
        }
        CHECK(std::fabs(dot_orig - dot_rot) < 1e-4 * (1.0 + std::fabs(dot_orig)),
              "WHT d=%u dot-product non-orthogonal: orig=%.6f rot=%.6f", d, dot_orig, dot_rot);

        std::vector<float> q_inv = qh;
        for (uint32_t off = 0u; off < d; off += wht_b) wht_inplace_host(q_inv.data() + off, wht_b);
        for (uint32_t i = 0u; i < d; ++i) {
            CHECK(std::fabs(q_inv[i] - q[i]) < 1e-5f, "WHT d=%u involution mismatch at %u", d, i);
        }

        /* 2. Word-packed TQ4 (8 elems/u32) + TQ2 (16 elems/u32) quant/dequant & rotated-Q dot equivalence. */
        std::vector<uint32_t> w_tq4(d >> 3u, 0u);
        std::vector<uint32_t> w_tq2(d >> 4u, 0u);
        std::vector<uint16_t> sc_tq4(d >> 5u, 0u);
        std::vector<uint16_t> sc_tq2(d >> 5u, 0u);
        std::vector<float>    k_tq4(d, 0.0f);
        std::vector<float>    k_tq2(d, 0.0f);

        tq4_wht_quant_row_host(k.data(), d, w_tq4.data(), sc_tq4.data());
        tq4_wht_dequant_row_host(w_tq4.data(), sc_tq4.data(), d, k_tq4.data());

        tq2_wht_quant_row_host(k.data(), d, w_tq2.data(), sc_tq2.data());
        tq2_wht_dequant_row_host(w_tq2.data(), sc_tq2.data(), d, k_tq2.data());

        /* Verify rotated-Q kernel dot product == unrotated dequant dot product! */
        double dot_tq4_unrot = 0.0, dot_tq4_rot = 0.0;
        double dot_tq2_unrot = 0.0, dot_tq2_rot = 0.0;
        for (uint32_t i = 0u; i < d; ++i) {
            dot_tq4_unrot += static_cast<double>(q[i]) * static_cast<double>(k_tq4[i]);
            dot_tq2_unrot += static_cast<double>(q[i]) * static_cast<double>(k_tq2[i]);

            const uint32_t g = i >> 5u;
            const uint32_t in_g = i & 31u;
            const float sc4 = qext_bf16_bits_to_f32(sc_tq4[g]);
            const uint32_t pack4 = w_tq4[(g << 2u) + (in_g >> 3u)];
            const int q4 = static_cast<int>((pack4 >> ((in_g & 7u) * 4u)) & 0x0Fu) - 8;
            dot_tq4_rot += static_cast<double>(qh[i]) * static_cast<double>(q4) * static_cast<double>(sc4);

            const float sc2 = qext_bf16_bits_to_f32(sc_tq2[g]);
            const uint32_t pack2 = w_tq2[(g << 1u) + (in_g >> 4u)];
            const uint32_t c2 = (pack2 >> ((in_g & 15u) * 2u)) & 3u;
            dot_tq2_rot += static_cast<double>(qh[i]) * static_cast<double>(kTq2Codebook[c2]) * static_cast<double>(sc2);
        }
        CHECK(std::fabs(dot_tq4_unrot - dot_tq4_rot) < 1e-4 * (1.0 + std::fabs(dot_tq4_unrot)),
              "TQ4 d=%u rotated-Q dot mismatch: unrot=%.6f rot=%.6f", d, dot_tq4_unrot, dot_tq4_rot);
        CHECK(std::fabs(dot_tq2_unrot - dot_tq2_rot) < 1e-4 * (1.0 + std::fabs(dot_tq2_unrot)),
              "TQ2 d=%u rotated-Q dot mismatch: unrot=%.6f rot=%.6f", d, dot_tq2_unrot, dot_tq2_rot);

        std::vector<double> kd(d), kd4(d), kd2(d);
        for (uint32_t i = 0u; i < d; ++i) { kd[i] = k[i]; kd4[i] = k_tq4[i]; kd2[i] = k_tq2[i]; }
        const double cos4 = cosine_sim(kd4, kd);
        const double cos2 = cosine_sim(kd2, kd);
        CHECK(cos4 > 0.990, "TQ4 d=%u cosine sim too low: %.5f", d, cos4);
        CHECK(cos2 > 0.890, "TQ2 d=%u cosine sim too low: %.5f", d, cos2);

        /* 3. Direct-FP8 E4M3 accuracy check on d=256 and d=512 (zero KV16 scratch). */
        double fp8_cos = 1.0;
        if (d == 256u || d == 512u) {
            float amax = 0.0f;
            for (float v : k) amax = std::fmax(amax, std::fabs(v));
            const float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            std::vector<double> k_fp8(d);
            for (uint32_t i = 0u; i < d; ++i) {
                const uint8_t b = qext_f32_to_e4m3_byte(k[i] / sc);
                k_fp8[i] = static_cast<double>(qext_e4m3_byte_to_f32(b)) * static_cast<double>(sc);
            }
            fp8_cos = cosine_sim(k_fp8, kd);
            CHECK(fp8_cos > 0.998, "Direct-FP8 d=%u cosine sim too low: %.6f", d, fp8_cos);
        }

        std::printf("  [PASS] WHT TQ4/TQ2 + Direct-FP8 (d=%u): cos_tq4=%.5f cos_tq2=%.5f cos_fp8=%.6f rot_eq=OK\n",
                    d, cos4, cos2, fp8_cos);
    }
}

void test_expert_offload_header_invariants() {
    const BeExpertSlotPlan p_uma = be_expert_plan_slots(128u, 8u, 50u, 1u, 1024ULL * 1024ULL, 64ULL * BE_EXPERT_GIB);
    CHECK(p_uma.gpu_slots == 64u, "UMA 50%% offload slot count mismatch");
    CHECK(p_uma.ram_slots == 0u && p_uma.ram_bytes == 0ULL, "UMA rule violated: ram_bytes must be 0");

    const BeExpertSlotPlan p_disc = be_expert_plan_slots(128u, 8u, 50u, 0u, 1024ULL * 1024ULL, 32ULL * 1024ULL * 1024ULL);
    CHECK(p_disc.ram_slots == 32u, "Discrete 32 MiB RAM tier mismatch");
    std::printf("  [PASS] be_expert_offload.h UMA/Discrete invariants OK\n");
}

} // namespace

int main() {
    std::printf("=== Wave 28E Host C++17 Reference Parity Suite ===\n");
    test_mxfp6_e2m3();
    test_bonsai_and_bitnet();
    test_tq2_tq4_and_direct_fp8_kv();
    test_expert_offload_header_invariants();
    std::printf("=== ALL HOST C++17 REFERENCE TESTS PASSED ===\n");
    return 0;
}
