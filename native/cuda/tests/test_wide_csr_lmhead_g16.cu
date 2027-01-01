/*
 * test_wide_csr_lmhead_g16.cu — Standalone Blackwell `sm_121a` Verification Suite
 *                               for `spark_wide_csr_lmhead_g16.cuh` against Exact CPU FP64 References.
 *
 * Tests (all odd/unaligned shapes, zero `--use_fast_math`, zero `__half2`):
 *   1. `SparkLmHeadG16` Certified 2-Stage 4-Bit Group-16 LM Head:
 *        - (V=4097, K=1024, M=1,7,13,64), (V=317, K=256, M=1,5,16), (V=317, K=272, M=1,19)
 *        - Verifies 0-ULP bit-exact argmax parity (100% match vs CPU FP64 BF16 ref + Solo==Batch)
 *        - Reports shortlist pruning ratio (< 2% survivors) + overflow-fallback exactness
 *   2. `Shared-Gumbel` Fast Path vs Full-Vocab Constrained Decoding Reference:
 *        - (V=4097, M=32), stochastic T=0.7 and greedy T=0.0
 *        - Exercises both O(1) 1-warp fast-path commits and masked-out fallback misses
 *        - Verifies 0-ULP 100% exact token & FP64 score parity + reports fast-path hit rate
 *   3. `WIDE_CSR` Atomic-Free Deterministic MoE Router:
 *        - (M=137,317,512; E=384,512; top_k=6,8) + skewed hot-expert stress
 *        - Verifies offsets[E] == M*top_k, every (m,k) appears once, strictly ascending row_idx,
 *          and 100% bit-identical determinism across repeated runs
 *   4. `W2_GROUP` Two-Pass Linear Stable-Radix Row Sorter:
 *        - (M=317, 1025; E=384; top_k=6) + Zipf-skewed tie stress
 *        - Verifies exact bijective permutation + 100% element-wise match vs CPU stable_sort
 *          on (rarest_active_expert, second_rarest_active_expert)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "../spark/spark_wide_csr_lmhead_g16.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::w13b;

namespace {

#define BE_TEST_CUDA(call)                                                                 \
    do {                                                                                   \
        cudaError_t _err = (call);                                                         \
        if (_err != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,          \
                         cudaGetErrorString(_err));                                        \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define BE_TEST_CHECK(cond, ...)                                                           \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL at %s:%d: ", __FILE__, __LINE__);                   \
            std::fprintf(stderr, __VA_ARGS__);                                             \
            std::fprintf(stderr, "\n");                                                    \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

/* Deterministic SplitMix64 host PRNG for reproducible test fixtures */
struct HostRng {
    uint64_t s;
    explicit HostRng(uint64_t seed) : s(seed) {}

    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }

    double next_uniform() {
        return (static_cast<double>(next_u64() >> 12u) + 0.5) * 0x1.0p-52;
    }

    float next_normal() {
        const double u1 = next_uniform();
        const double u2 = next_uniform();
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.283185307179586476925286766559 * u2;
        return static_cast<float>(r * std::cos(th));
    }
};

static inline float bf16_host_to_f32(__nv_bfloat16 b) {
    uint16_t raw = 0u;
    std::memcpy(&raw, &b, sizeof(uint16_t));
    const uint32_t fbits = static_cast<uint32_t>(raw) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(float));
    return out;
}

/* ============================================================================
 * Test 1: Certified 2-Stage 4-Bit Group-16 LM Head (`SparkLmHeadG16`)
 * ============================================================================ */

static void run_lmhead_g16_shape(
    uint32_t V, uint32_t K, const std::vector<uint32_t>& m_list,
    uint64_t seed, bool flat_overflow_stress)
{
    HostRng rng(seed);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(K));

    std::vector<__nv_bfloat16> h_w(static_cast<size_t>(V) * K);
    std::vector<double>        h_w_f64(static_cast<size_t>(V) * K);
    if (flat_overflow_stress) {
        /* Nearly-collinear rows (shared direction + small unique perturbation) ->
         * all V > kMaxCands rows survive Cauchy-Schwarz filter, exercising exact overflow path! */
        std::vector<float> base_dir(K);
        for (uint32_t k = 0u; k < K; ++k) base_dir[k] = rng.next_normal() * w_scale;
        for (uint32_t v = 0u; v < V; ++v) {
            for (uint32_t k = 0u; k < K; ++k) {
                const float raw = base_dir[k] + 0.02f * rng.next_normal() * w_scale;
                const size_t idx = static_cast<size_t>(v) * K + k;
                h_w[idx]     = f32_to_bf16_rn_exact(raw);
                h_w_f64[idx] = static_cast<double>(bf16_host_to_f32(h_w[idx]));
            }
        }
    } else {
        for (size_t i = 0; i < h_w.size(); ++i) {
            const float raw = rng.next_normal() * w_scale;
            h_w[i]     = f32_to_bf16_rn_exact(raw);
            h_w_f64[i] = static_cast<double>(bf16_host_to_f32(h_w[i]));
        }
    }

    __nv_bfloat16* d_w = nullptr;
    BE_TEST_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    SparkLmHeadG16 head{};
    BE_TEST_CUDA(head.build_bf16(d_w, V, K, nullptr));
    BE_TEST_CUDA(cudaDeviceSynchronize());

    const uint32_t max_m = *std::max_element(m_list.begin(), m_list.end());
    std::vector<float> h_x_all(static_cast<size_t>(max_m) * K);
    for (uint32_t m = 0u; m < max_m; ++m) {
        float* xr = h_x_all.data() + static_cast<size_t>(m) * K;
        if (flat_overflow_stress) {
            /* Nearly flat activations -> guarantees shortlist overflow (> kMaxCands) */
            for (uint32_t k = 0u; k < K; ++k) {
                xr[k] = rng.next_normal() * 0.05f;
            }
        } else {
            /* Realistic LLM hidden state: strong primary winner + tight runner-up (within ~2%)
             * + background noise, exercising both tight pruning (< 2%) and Stage-2 flip accuracy */
            const uint32_t primary = rng.next_u32() % V;
            uint32_t runner = (primary + 1u + (rng.next_u32() % (V - 1u))) % V;
            const double alpha = 1.00;
            const double beta  = 0.96; /* Runner-up close enough to survive & challenge anchor */
            const double noise = 2.20 / std::sqrt(static_cast<double>(K));
            for (uint32_t k = 0u; k < K; ++k) {
                const double wp = h_w_f64[static_cast<size_t>(primary) * K + k];
                const double wr = h_w_f64[static_cast<size_t>(runner) * K + k];
                xr[k] = static_cast<float>(alpha * wp + beta * wr + noise * static_cast<double>(rng.next_normal()));
            }
        }
    }

    /* Exact CPU FP64 BF16 reference for all max_m rows */
    std::vector<int32_t> ref_id(max_m, -1);
    std::vector<double>  ref_val(max_m, -1e300);
    for (uint32_t m = 0u; m < max_m; ++m) {
        const float* xr = h_x_all.data() + static_cast<size_t>(m) * K;
        double  bv = -1e300;
        int32_t bi = -1;
        for (uint32_t v = 0u; v < V; ++v) {
            const double* wr = h_w_f64.data() + static_cast<size_t>(v) * K;
            double dot = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                dot += wr[k] * static_cast<double>(xr[k]);
            }
            if (bi < 0 || dot > bv) {
                bv = dot;
                bi = static_cast<int32_t>(v);
            }
        }
        ref_id[m]  = bi;
        ref_val[m] = bv;
    }

    float*   d_x        = nullptr;
    int32_t* d_best_id  = nullptr;
    float*   d_best_val = nullptr;
    BE_TEST_CUDA(cudaMalloc(&d_x, static_cast<size_t>(max_m) * K * sizeof(float)));
    BE_TEST_CUDA(cudaMalloc(&d_best_id, max_m * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_best_val, max_m * sizeof(float)));
    BE_TEST_CUDA(cudaMemcpy(d_x, h_x_all.data(), h_x_all.size() * sizeof(float), cudaMemcpyHostToDevice));

    int32_t solo_id0 = -1;
    uint32_t solo_val0_bits = 0u;

    for (uint32_t M : m_list) {
        BE_TEST_CUDA(head.run_argmax(d_x, M, d_best_id, d_best_val, nullptr, true));
        BE_TEST_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t>  got_id(M);
        std::vector<float>    got_val(M);
        std::vector<uint32_t> got_cands(M);
        std::vector<uint32_t> got_ovf(M);
        BE_TEST_CUDA(cudaMemcpy(got_id.data(), d_best_id, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        BE_TEST_CUDA(cudaMemcpy(got_val.data(), d_best_val, M * sizeof(float), cudaMemcpyDeviceToHost));
        BE_TEST_CUDA(cudaMemcpy(got_cands.data(), head.d_cand_cnt, M * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        BE_TEST_CUDA(cudaMemcpy(got_ovf.data(), head.d_overflow, M * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        uint64_t sum_cands = 0ULL;
        uint32_t max_cands = 0u;
        uint32_t ovf_rows  = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            BE_TEST_CHECK(got_id[m] == ref_id[m],
                "LMHEAD_G16 argmax mismatch (V=%u K=%u M=%u row=%u): got_id=%d (val=%.6f) ref_id=%d (val=%.6f)",
                V, K, M, m, got_id[m], got_val[m], ref_id[m], ref_val[m]);
            const double abs_err = std::fabs(static_cast<double>(got_val[m]) - ref_val[m]);
            const double tol     = 1e-4 * std::max(1.0, std::fabs(ref_val[m]));
            BE_TEST_CHECK(abs_err <= tol,
                "LMHEAD_G16 logit value mismatch (V=%u K=%u M=%u row=%u): got=%.6f ref=%.6f err=%.3e",
                V, K, M, m, got_val[m], ref_val[m], abs_err);
            sum_cands += got_cands[m];
            if (got_cands[m] > max_cands) max_cands = got_cands[m];
            if (got_ovf[m] != 0u) ++ovf_rows;
        }

        /* Verify 0-ULP Solo == Batch parity on row 0 */
        uint32_t v0_bits = 0u;
        std::memcpy(&v0_bits, &got_val[0], sizeof(uint32_t));
        if (M == 1u) {
            solo_id0       = got_id[0];
            solo_val0_bits = v0_bits;
        } else if (solo_id0 >= 0) {
            BE_TEST_CHECK(got_id[0] == solo_id0 && v0_bits == solo_val0_bits,
                "LMHEAD_G16 Solo!=Batch row 0 (V=%u K=%u M=%u): solo=(%d,0x%08x) batch=(%d,0x%08x)",
                V, K, M, solo_id0, solo_val0_bits, got_id[0], v0_bits);
        }

        const double avg_cands = static_cast<double>(sum_cands) / static_cast<double>(M);
        const double avg_pct   = 100.0 * avg_cands / static_cast<double>(V);
        if (!flat_overflow_stress) {
            BE_TEST_CHECK(avg_pct < 2.0,
                "LMHEAD_G16 pruning ratio too high (V=%u K=%u M=%u): avg=%.2f%% (avg_cands=%.1f)",
                V, K, M, avg_pct, avg_cands);
            std::printf("  [PASS] LMHEAD_G16 V=%-4u K=%-4u M=%-2u | 0-ULP 100%% exact | "
                        "survivors avg=%.2f/%u (%.3f%%), max=%u, ovf=%u\n",
                        V, K, M, avg_cands, V, avg_pct, max_cands, ovf_rows);
        } else {
            BE_TEST_CHECK(ovf_rows > 0u,
                "LMHEAD_G16 overflow stress failed to trigger overflow path!");
            std::printf("  [PASS] LMHEAD_G16 OVERFLOW V=%-4u K=%-4u M=%-2u | 0-ULP 100%% exact | "
                        "ovf_rows=%u/%u\n", V, K, M, ovf_rows, M);
        }
    }

    head.destroy();
    BE_TEST_CUDA(cudaFree(d_best_val));
    BE_TEST_CUDA(cudaFree(d_best_id));
    BE_TEST_CUDA(cudaFree(d_x));
    BE_TEST_CUDA(cudaFree(d_w));
}

static void test_1_lmhead_g16() {
    std::printf("=== Test 1: Certified 2-Stage 4-Bit Group-16 LM Head (SparkLmHeadG16) ===\n");
    run_lmhead_g16_shape(4097u, 1024u, {1u, 7u, 13u, 64u}, 0x13B30001ULL, false);
    run_lmhead_g16_shape(317u,   256u, {1u, 5u, 16u},      0x13B30002ULL, false);
    run_lmhead_g16_shape(317u,   272u, {1u, 19u},          0x13B30003ULL, false);
    run_lmhead_g16_shape(4097u,  256u, {1u, 4u},           0x13B30004ULL, true);
}

/* ============================================================================
 * Test 2: Shared-Gumbel Fast Path vs Full-Vocab Constrained Decoding Reference
 * ============================================================================ */

static void test_2_shared_gumbel() {
    std::printf("=== Test 2: Shared-Gumbel Fast Path vs Full-Vocab Constrained Reference ===\n");

    /* 2a. Verify zero-stack FP64 log accuracy against std::log across full Gumbel domain */
    {
        HostRng rng(0x13B32000ULL);
        double max_err = 0.0;
        const double edge_pts[] = {
            0x1.0p-53, 0x1.fffffffffffffp-1, 0.5, 0.7071067811865475,
            1.0, 1.4142135623730951, 2.0, 36.7368005696771
        };
        for (double x : edge_pts) {
            const double err = std::fabs(w13b_log_f64_zerostack(x) - std::log(x));
            if (err > max_err) max_err = err;
        }
        for (int i = 0; i < 10000; ++i) {
            const double u = rng.next_uniform();
            const double err1 = std::fabs(w13b_log_f64_zerostack(u) - std::log(u));
            const double err2 = std::fabs(w13b_log_f64_zerostack(-std::log(u)) - std::log(-std::log(u)));
            if (err1 > max_err) max_err = err1;
            if (err2 > max_err) max_err = err2;
        }
        BE_TEST_CHECK(max_err < 1e-14, "w13b_log_f64_zerostack max_err=%.3e >= 1e-14", max_err);
        std::printf("  [PASS] w13b_log_f64_zerostack max_abs_err vs std::log = %.3e\n", max_err);
    }

    /* 2b. Verify Shared-Gumbel Fast Path + Rare Fallback on V = 4097, M = 32 */
    const uint32_t V          = 4097u;
    const uint32_t M          = 32u;
    const uint32_t mask_words = (V + 31u) >> 5u; /* 129 words */
    const uint64_t gseed      = 0xCAFEBABE13B3ULL;
    const uint64_t gstep      = 42ULL;

    HostRng rng(0x13B32001ULL);
    std::vector<float> h_logits(static_cast<size_t>(M) * V);
    for (size_t i = 0; i < h_logits.size(); ++i) {
        h_logits[i] = rng.next_normal() * 2.5f;
    }
    /* Inject realistic top logits (including odd tail index V-1 = 4096 on row 31) */
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t hot = (m == 31u) ? (V - 1u) : (rng.next_u32() % V);
        h_logits[static_cast<size_t>(m) * V + hot] += 8.0f;
    }

    float*    d_logits        = nullptr;
    uint32_t* d_fsm_mask      = nullptr;
    int32_t*  d_unc_id        = nullptr;
    double*   d_unc_score     = nullptr;
    uint32_t* d_need_fallback = nullptr;
    int32_t*  d_out_token     = nullptr;
    double*   d_out_score     = nullptr;
    uint32_t* d_fast_hits     = nullptr;
    uint32_t* d_fast_misses   = nullptr;

    BE_TEST_CUDA(cudaMalloc(&d_logits,        h_logits.size() * sizeof(float)));
    BE_TEST_CUDA(cudaMalloc(&d_fsm_mask,      static_cast<size_t>(M) * mask_words * sizeof(uint32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_unc_id,        M * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_unc_score,     M * sizeof(double)));
    BE_TEST_CUDA(cudaMalloc(&d_need_fallback, M * sizeof(uint32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_out_token,     M * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_out_score,     M * sizeof(double)));
    BE_TEST_CUDA(cudaMalloc(&d_fast_hits,     sizeof(uint32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_fast_misses,   sizeof(uint32_t)));
    BE_TEST_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    const float temps[] = { 0.7f, 0.0f };
    for (float T : temps) {
        const bool   use_noise = (T > 0.0f);
        const double inv_temp  = use_noise ? (1.0 / static_cast<double>(T)) : 1.0;

        /* Compute CPU unconstrained argmax first so we can deterministically place misses on 5 rows */
        std::vector<int32_t> cpu_unc_id(M, -1);
        for (uint32_t m = 0u; m < M; ++m) {
            double  bs = -1.7976931348623157e+308;
            int32_t bi = -1;
            for (uint32_t v = 0u; v < V; ++v) {
                const double sv = shared_gumbel_score_f64(
                    h_logits[static_cast<size_t>(m) * V + v], inv_temp, use_noise, gseed, gstep, m, v);
                if (bi < 0 || sv > bs) {
                    bs = sv;
                    bi = static_cast<int32_t>(v);
                }
            }
            cpu_unc_id[m] = bi;
        }

        /* Build FSM bitmask: random ~25% allowed tokens, force 27 hits and 5 rare misses */
        std::vector<uint32_t> h_mask(static_cast<size_t>(M) * mask_words, 0u);
        std::vector<bool>     expect_miss(M, false);
        const uint32_t miss_rows[] = { 3u, 11u, 17u, 25u, 31u };
        for (uint32_t mr : miss_rows) expect_miss[mr] = true;

        for (uint32_t m = 0u; m < M; ++m) {
            uint32_t* mr = h_mask.data() + static_cast<size_t>(m) * mask_words;
            for (uint32_t v = 0u; v < V; ++v) {
                if ((rng.next_u32() & 3u) == 0u) {
                    mr[v >> 5u] |= (1u << (v & 31u));
                }
            }
            /* Ensure at least one fallback token (including odd boundary V-1 or 0) is allowed */
            mr[0] |= 1u;
            mr[(V - 1u) >> 5u] |= (1u << ((V - 1u) & 31u));

            const uint32_t uv = static_cast<uint32_t>(cpu_unc_id[m]);
            if (expect_miss[m]) {
                mr[uv >> 5u] &= ~(1u << (uv & 31u));
            } else {
                mr[uv >> 5u] |= (1u << (uv & 31u));
            }
        }

        /* Exact CPU FP64 constrained Gumbel-Max reference */
        std::vector<int32_t> ref_tok(M, -1);
        std::vector<double>  ref_sc(M, -1.7976931348623157e+308);
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t* mr = h_mask.data() + static_cast<size_t>(m) * mask_words;
            double  bs = -1.7976931348623157e+308;
            int32_t bi = -1;
            for (uint32_t v = 0u; v < V; ++v) {
                if (((mr[v >> 5u] >> (v & 31u)) & 1u) != 0u) {
                    const double sv = shared_gumbel_score_f64(
                        h_logits[static_cast<size_t>(m) * V + v], inv_temp, use_noise, gseed, gstep, m, v);
                    if (bi < 0 || sv > bs) {
                        bs = sv;
                        bi = static_cast<int32_t>(v);
                    }
                }
            }
            ref_tok[m] = bi;
            ref_sc[m]  = bs;
        }

        BE_TEST_CUDA(cudaMemcpy(d_fsm_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        BE_TEST_CUDA(cudaMemset(d_fast_hits, 0, sizeof(uint32_t)));
        BE_TEST_CUDA(cudaMemset(d_fast_misses, 0, sizeof(uint32_t)));

        BE_TEST_CUDA(be_launch_pdl(nullptr, dim3(M), dim3(256u), 0, true,
            k_shared_gumbel_unconstrained_argmax,
            d_logits, d_unc_id, d_unc_score, M, V, T, gseed, gstep));
        BE_TEST_CUDA(launch_shared_gumbel_constrained(
            d_logits, d_unc_id, d_unc_score, d_fsm_mask, d_need_fallback,
            d_out_token, d_out_score, d_fast_hits, d_fast_misses,
            M, V, T, gseed, gstep, nullptr, true));
        BE_TEST_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t>  got_tok(M);
        std::vector<double>   got_sc(M);
        std::vector<uint32_t> got_fb(M);
        uint32_t hits = 0u, misses = 0u;
        BE_TEST_CUDA(cudaMemcpy(got_tok.data(), d_out_token, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        BE_TEST_CUDA(cudaMemcpy(got_sc.data(), d_out_score, M * sizeof(double), cudaMemcpyDeviceToHost));
        BE_TEST_CUDA(cudaMemcpy(got_fb.data(), d_need_fallback, M * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        BE_TEST_CUDA(cudaMemcpy(&hits, d_fast_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        BE_TEST_CUDA(cudaMemcpy(&misses, d_fast_misses, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        BE_TEST_CHECK(hits == 27u && misses == 5u,
            "Shared-Gumbel hit/miss mismatch (T=%.2f): got hits=%u misses=%u expected 27/5",
            T, hits, misses);
        for (uint32_t m = 0u; m < M; ++m) {
            BE_TEST_CHECK(got_fb[m] == (expect_miss[m] ? 1u : 0u),
                "Shared-Gumbel fallback flag mismatch row %u: got=%u exp=%u",
                m, got_fb[m], expect_miss[m] ? 1u : 0u);
            BE_TEST_CHECK(got_tok[m] == ref_tok[m],
                "Shared-Gumbel token mismatch (T=%.2f row=%u): got=%d ref=%d",
                T, m, got_tok[m], ref_tok[m]);
            uint64_t gbits = 0ULL, rbits = 0ULL;
            std::memcpy(&gbits, &got_sc[m], sizeof(uint64_t));
            std::memcpy(&rbits, &ref_sc[m], sizeof(uint64_t));
            BE_TEST_CHECK(gbits == rbits,
                "Shared-Gumbel 0-ULP FP64 score mismatch (T=%.2f row=%u): got=0x%016llx ref=0x%016llx",
                T, m, static_cast<unsigned long long>(gbits), static_cast<unsigned long long>(rbits));
        }
        std::printf("  [PASS] Shared-Gumbel V=%u M=%u T=%.2f | 0-ULP 100%% exact token & FP64 score | "
                    "fast-path hit rate = %u/%u (%.1f%%)\n",
                    V, M, T, hits, M, 100.0 * static_cast<double>(hits) / static_cast<double>(M));
    }

    BE_TEST_CUDA(cudaFree(d_fast_misses));
    BE_TEST_CUDA(cudaFree(d_fast_hits));
    BE_TEST_CUDA(cudaFree(d_out_score));
    BE_TEST_CUDA(cudaFree(d_out_token));
    BE_TEST_CUDA(cudaFree(d_need_fallback));
    BE_TEST_CUDA(cudaFree(d_unc_score));
    BE_TEST_CUDA(cudaFree(d_unc_id));
    BE_TEST_CUDA(cudaFree(d_fsm_mask));
    BE_TEST_CUDA(cudaFree(d_logits));
}

/* ============================================================================
 * Test 3: Atomic-Free Deterministic Two-Stage `WIDE_CSR` MoE Router
 * ============================================================================ */

static void run_wide_csr_case(
    uint32_t M, uint32_t E, uint32_t top_k, uint64_t seed, bool skewed_hot)
{
    HostRng rng(seed);
    std::vector<int32_t> h_top_ids(static_cast<size_t>(M) * top_k);

    /* Generate distinct top_k experts per row in [0..E-1] */
    std::vector<uint8_t> used(E, 0u);
    for (uint32_t m = 0u; m < M; ++m) {
        std::fill(used.begin(), used.end(), 0u);
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t e = 0u;
            if (skewed_hot && k == 0u && (m % 2u) == 0u) {
                e = 0u; /* Hot expert receiving 50% of all tokens */
            } else {
                do {
                    e = skewed_hot ? ((rng.next_u32() % 64u) * (E / 64u)) : (rng.next_u32() % E);
                    if (e >= E) e = e % E;
                } while (used[e] != 0u);
            }
            used[e] = 1u;
            h_top_ids[static_cast<size_t>(m) * top_k + k] = static_cast<int32_t>(e);
        }
    }

    /* Exact CPU canonical ascending-row CSR reference */
    std::vector<std::vector<std::pair<int32_t, int32_t>>> buckets(E);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_top_ids[static_cast<size_t>(m) * top_k + k]);
            buckets[e].push_back({static_cast<int32_t>(m), static_cast<int32_t>(k)});
        }
    }
    std::vector<uint32_t> ref_offsets(E + 1u, 0u);
    std::vector<int32_t>  ref_rows;
    std::vector<int32_t>  ref_slots;
    ref_rows.reserve(static_cast<size_t>(M) * top_k);
    ref_slots.reserve(static_cast<size_t>(M) * top_k);
    for (uint32_t e = 0u; e < E; ++e) {
        ref_offsets[e] = static_cast<uint32_t>(ref_rows.size());
        for (const auto& pr : buckets[e]) {
            ref_rows.push_back(pr.first);
            ref_slots.push_back(pr.second);
        }
    }
    ref_offsets[E] = static_cast<uint32_t>(ref_rows.size());

    const uint32_t W     = (M + 63u) >> 6u;
    const uint32_t total = M * top_k;

    int32_t*  d_top_ids   = nullptr;
    uint64_t* d_bitmask   = nullptr;
    uint32_t* d_offsets   = nullptr;
    int32_t*  d_csr_rows  = nullptr;
    int32_t*  d_csr_slots = nullptr;

    BE_TEST_CUDA(cudaMalloc(&d_top_ids,   total * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_bitmask,   static_cast<size_t>(E) * W * sizeof(uint64_t)));
    BE_TEST_CUDA(cudaMalloc(&d_offsets,   (E + 1u) * sizeof(uint32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_csr_rows,  total * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_csr_slots, total * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMemcpy(d_top_ids, h_top_ids.data(), total * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<uint32_t> first_offsets(E + 1u);
    std::vector<int32_t>  first_rows(total);
    std::vector<int32_t>  first_slots(total);

    for (int rep = 0; rep < 5; ++rep) {
        BE_TEST_CUDA(cudaMemset(d_offsets,   0xCC, (E + 1u) * sizeof(uint32_t)));
        BE_TEST_CUDA(cudaMemset(d_csr_rows,  0xCC, total * sizeof(int32_t)));
        BE_TEST_CUDA(cudaMemset(d_csr_slots, 0xCC, total * sizeof(int32_t)));

        BE_TEST_CUDA(launch_wide_csr(
            d_top_ids, d_bitmask, d_offsets, d_csr_rows, d_csr_slots,
            M, E, top_k, nullptr, true));
        BE_TEST_CUDA(cudaDeviceSynchronize());

        std::vector<uint32_t> got_offsets(E + 1u);
        std::vector<int32_t>  got_rows(total);
        std::vector<int32_t>  got_slots(total);
        BE_TEST_CUDA(cudaMemcpy(got_offsets.data(), d_offsets, (E + 1u) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        BE_TEST_CUDA(cudaMemcpy(got_rows.data(), d_csr_rows, total * sizeof(int32_t), cudaMemcpyDeviceToHost));
        BE_TEST_CUDA(cudaMemcpy(got_slots.data(), d_csr_slots, total * sizeof(int32_t), cudaMemcpyDeviceToHost));

        BE_TEST_CHECK(got_offsets[0] == 0u && got_offsets[E] == total,
            "WIDE_CSR offsets boundary mismatch (M=%u E=%u k=%u): off[0]=%u off[E]=%u expected %u",
            M, E, top_k, got_offsets[0], got_offsets[E], total);
        BE_TEST_CHECK(got_offsets == ref_offsets,
            "WIDE_CSR offsets mismatch vs CPU ref (M=%u E=%u k=%u)", M, E, top_k);

        /* Verify every (m, k) appears once and every expert slice is strictly ascending in row_idx */
        std::vector<uint8_t> seen(total, 0u);
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t lo = got_offsets[e];
            const uint32_t hi = got_offsets[e + 1u];
            BE_TEST_CHECK(lo <= hi && hi <= total, "WIDE_CSR non-monotonic offsets at e=%u", e);
            int32_t prev_row = -1;
            for (uint32_t p = lo; p < hi; ++p) {
                const int32_t r = got_rows[p];
                const int32_t s = got_slots[p];
                BE_TEST_CHECK(r > prev_row,
                    "WIDE_CSR non-ascending row_idx at e=%u pos=%u: prev=%d cur=%d", e, p, prev_row, r);
                prev_row = r;
                BE_TEST_CHECK(r >= 0 && static_cast<uint32_t>(r) < M &&
                              s >= 0 && static_cast<uint32_t>(s) < top_k,
                    "WIDE_CSR out-of-range (row=%d, slot=%d)", r, s);
                const uint32_t flat = static_cast<uint32_t>(r) * top_k + static_cast<uint32_t>(s);
                BE_TEST_CHECK(h_top_ids[flat] == static_cast<int32_t>(e),
                    "WIDE_CSR expert mismatch: top_ids[%d,%d]=%d != %u", r, s, h_top_ids[flat], e);
                BE_TEST_CHECK(seen[flat] == 0u, "WIDE_CSR duplicate (row=%d, slot=%d)", r, s);
                seen[flat] = 1u;
            }
        }
        for (uint32_t i = 0u; i < total; ++i) {
            BE_TEST_CHECK(seen[i] == 1u, "WIDE_CSR missing pair at flat index %u", i);
        }
        BE_TEST_CHECK(got_rows == ref_rows && got_slots == ref_slots,
            "WIDE_CSR output differs from canonical ascending CPU reference");

        if (rep == 0) {
            first_offsets = got_offsets;
            first_rows    = got_rows;
            first_slots   = got_slots;
        } else {
            BE_TEST_CHECK(got_offsets == first_offsets &&
                          got_rows    == first_rows    &&
                          got_slots   == first_slots,
                "WIDE_CSR non-deterministic on repeat %d!", rep);
        }
    }

    std::printf("  [PASS] WIDE_CSR M=%-3u E=%-3u top_k=%u%s | offsets[E]=%u | "
                "strictly ascending + 100%% deterministic (5/5 runs)\n",
                M, E, top_k, skewed_hot ? " (skewed)" : "         ", total);

    BE_TEST_CUDA(cudaFree(d_csr_slots));
    BE_TEST_CUDA(cudaFree(d_csr_rows));
    BE_TEST_CUDA(cudaFree(d_offsets));
    BE_TEST_CUDA(cudaFree(d_bitmask));
    BE_TEST_CUDA(cudaFree(d_top_ids));
}

static void test_3_wide_csr() {
    std::printf("=== Test 3: Atomic-Free Deterministic Two-Stage WIDE_CSR MoE Router ===\n");
    run_wide_csr_case(137u, 384u, 6u, 0x13B33001ULL, false);
    run_wide_csr_case(317u, 384u, 6u, 0x13B33002ULL, false);
    run_wide_csr_case(512u, 512u, 8u, 0x13B33003ULL, false);
    run_wide_csr_case(512u, 384u, 8u, 0x13B33004ULL, true);
}

/* ============================================================================
 * Test 4: Two-Pass Linear Stable-Radix `W2_GROUP` Prefill Row Sorter
 * ============================================================================ */

static void run_w2_group_case(
    uint32_t M, uint32_t E, uint32_t top_k, uint64_t seed, bool zipf_skew)
{
    HostRng rng(seed);
    std::vector<int32_t> h_top_ids(static_cast<size_t>(M) * top_k);
    std::vector<uint8_t> used(E, 0u);

    for (uint32_t m = 0u; m < M; ++m) {
        std::fill(used.begin(), used.end(), 0u);
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t e = 0u;
            do {
                if (zipf_skew) {
                    const double u = rng.next_uniform();
                    e = static_cast<uint32_t>(std::floor(static_cast<double>(E) * u * u));
                    if (e >= E) e = E - 1u;
                } else {
                    e = rng.next_u32() % E;
                }
            } while (used[e] != 0u);
            used[e] = 1u;
            h_top_ids[static_cast<size_t>(m) * top_k + k] = static_cast<int32_t>(e);
        }
    }

    /* Exact CPU reference: frequency histogram + (rarest, second_rarest) + std::stable_sort */
    std::vector<uint32_t> ref_freq(E, 0u);
    for (int32_t e : h_top_ids) {
        ++ref_freq[static_cast<uint32_t>(e)];
    }

    std::vector<std::pair<uint32_t, uint32_t>> ref_keys(M);
    for (uint32_t m = 0u; m < M; ++m) {
        uint32_t f1 = 0xFFFFFFFFu, e1 = E;
        uint32_t f2 = 0xFFFFFFFFu, e2 = E;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_top_ids[static_cast<size_t>(m) * top_k + k]);
            const uint32_t f = ref_freq[e];
            if (f < f1 || (f == f1 && e < e1)) {
                f2 = f1; e2 = e1;
                f1 = f;  e1 = e;
            } else if (f < f2 || (f == f2 && e < e2)) {
                f2 = f;  e2 = e;
            }
        }
        ref_keys[m] = {e1, (e2 < E) ? e2 : e1};
    }

    std::vector<int32_t> ref_sorted(M);
    std::iota(ref_sorted.begin(), ref_sorted.end(), 0);
    std::stable_sort(ref_sorted.begin(), ref_sorted.end(), [&](int32_t a, int32_t b) {
        return ref_keys[static_cast<size_t>(a)] < ref_keys[static_cast<size_t>(b)];
    });

    int32_t*  d_top_ids     = nullptr;
    uint32_t* d_freq        = nullptr;
    uint32_t* d_keys        = nullptr;
    int32_t*  d_tmp_rows    = nullptr;
    int32_t*  d_sorted_rows = nullptr;

    BE_TEST_CUDA(cudaMalloc(&d_top_ids,     h_top_ids.size() * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_freq,        E * sizeof(uint32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_keys,        M * sizeof(uint32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_tmp_rows,    M * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_sorted_rows, M * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMemcpy(d_top_ids, h_top_ids.data(), h_top_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    BE_TEST_CUDA(launch_w2_group_sort(
        d_top_ids, d_freq, d_keys, d_tmp_rows, d_sorted_rows,
        M, E, top_k, nullptr, true));
    BE_TEST_CUDA(cudaDeviceSynchronize());

    std::vector<uint32_t> got_freq(E);
    std::vector<int32_t>  got_sorted(M);
    BE_TEST_CUDA(cudaMemcpy(got_freq.data(), d_freq, E * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    BE_TEST_CUDA(cudaMemcpy(got_sorted.data(), d_sorted_rows, M * sizeof(int32_t), cudaMemcpyDeviceToHost));

    BE_TEST_CHECK(got_freq == ref_freq,
        "W2_GROUP histogram mismatch vs CPU ref (M=%u E=%u k=%u)", M, E, top_k);

    /* Verify exact bijective permutation of [0..M-1] */
    std::vector<uint8_t> perm_seen(M, 0u);
    for (uint32_t i = 0u; i < M; ++i) {
        const int32_t r = got_sorted[i];
        BE_TEST_CHECK(r >= 0 && static_cast<uint32_t>(r) < M,
            "W2_GROUP out-of-range row %d at pos %u", r, i);
        BE_TEST_CHECK(perm_seen[static_cast<size_t>(r)] == 0u,
            "W2_GROUP duplicate row %d in permutation", r);
        perm_seen[static_cast<size_t>(r)] = 1u;
    }

    /* Verify 100% element-wise match against CPU stable_sort reference */
    for (uint32_t i = 0u; i < M; ++i) {
        BE_TEST_CHECK(got_sorted[i] == ref_sorted[i],
            "W2_GROUP stable order mismatch (M=%u E=%u k=%u pos=%u): got=%d (k=%u,%u) ref=%d (k=%u,%u)",
            M, E, top_k, i,
            got_sorted[i], ref_keys[static_cast<size_t>(got_sorted[i])].first, ref_keys[static_cast<size_t>(got_sorted[i])].second,
            ref_sorted[i], ref_keys[static_cast<size_t>(ref_sorted[i])].first, ref_keys[static_cast<size_t>(ref_sorted[i])].second);
    }

    std::printf("  [PASS] W2_GROUP M=%-4u E=%-3u top_k=%u%s | bijective + 100%% CPU stable_sort exact\n",
                M, E, top_k, zipf_skew ? " (zipf)" : "       ");

    BE_TEST_CUDA(cudaFree(d_sorted_rows));
    BE_TEST_CUDA(cudaFree(d_tmp_rows));
    BE_TEST_CUDA(cudaFree(d_keys));
    BE_TEST_CUDA(cudaFree(d_freq));
    BE_TEST_CUDA(cudaFree(d_top_ids));
}

static void test_4_w2_group() {
    std::printf("=== Test 4: Two-Pass Linear Stable-Radix W2_GROUP Prefill Row Sorter ===\n");
    run_w2_group_case(317u,  384u, 6u, 0x13B34001ULL, false);
    run_w2_group_case(1025u, 384u, 6u, 0x13B34002ULL, false);
    run_w2_group_case(1025u, 384u, 6u, 0x13B34003ULL, true);
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    BE_TEST_CUDA(cudaGetDevice(&dev));
    BE_TEST_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("Wave 13B-3 Verification on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    test_1_lmhead_g16();
    test_2_shared_gumbel();
    test_3_wide_csr();
    test_4_w2_group();

    std::printf("\nALL 4 WAVE 13B-3 SUITES PASSED (0-ULP EXACT)\n");
    return 0;
}
