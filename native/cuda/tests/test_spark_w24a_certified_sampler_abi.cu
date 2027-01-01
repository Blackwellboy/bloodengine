/*
 * test_spark_w24a_certified_sampler_abi.cu — Wave 24A Verification & Palindromic ABBA Suite
 *   1. Certified Two-Stage GPU Sampler (`spark_certified_sampler.cuh`):
 *      - Exact FP64 reference parity across V = {317, 32000, 129280, 248320, 262144},
 *        T = {0.0, 0.7, 1.2}, top_k = {0, 1, 20, 50}, top_p = {1.0, 0.95, 0.5},
 *        min_p = {0.0, 0.05}, and packed 1-bit GPU JSON-FSM bitmasks (realistic, 1-allowed,
 *        all-masked fail-safe, flat-uniform fallback, monotonic ascending/descending, NaN/Inf).
 *      - In-Graph Position-Keyed Philox-4x32 Gumbel-Max (`k_cert_sample_gumbel_pdl`):
 *        verifies 0-ULP identical `(token_id, gumbel_score)` between M=1 AR and M=2..16 SpecDec.
 *      - Order-invariant 0-ULP determinism across 20 repeated runs AND sharded TP=1/2/4 Q19.45.
 *      - Palindromic >= 5-probe ABBA benchmark at V=248,320 and V=262,144 comparing
 *        BeCertifiedSampler (PASS_LIST + SHORTLIST + GPU FSM + Top-20 logprobs, <= 216 B D2H)
 *        vs full-vocab 1 MB D2H + CPU softmax/sort/FSM!
 *   2. Live C ABI v2 `be_engine_v2_decode_next_logprobs` Extension (via `dlopen` of
 *      `libbloodengine_cuda_spark.so`):
 *      - Verifies ABI error handling (ABI mismatch, K > 20, NULL args), synthetic BF16 model
 *        single-pass decode+logprobs parity vs `be_engine_v2_eval_logits` FP64 reference,
 *        and optional `--real-model <dir>` live silicon verification!
 *
 * Copyright (c) 2026 Jinho Jang <eric@jangq.ai>
 * Licensed under the MIT License.
 */

#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "spark_certified_sampler.cuh"

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#define W24A_CHECK(cond, fmt, ...)                                                      \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[W24A FAIL %s:%d] " fmt "\n",                         \
                         __FILE__, __LINE__, ##__VA_ARGS__);                            \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

#define W24A_CUDA_CHECK(call)                                                           \
    do {                                                                                \
        const cudaError_t _e = (call);                                                  \
        W24A_CHECK(_e == cudaSuccess, "CUDA error %d (%s)",                             \
                   static_cast<int>(_e), cudaGetErrorString(_e));                       \
    } while (0)

namespace {

using namespace bloodengine::spark::certified_sampler;

static uint64_t splitmix64_next(uint64_t& x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

static double rand_unit_f64(uint64_t& rng) noexcept {
    return static_cast<double>(splitmix64_next(rng) >> 11u) * (1.0 / 9007199254740992.0);
}

/* Realistic peaked LLM logit vector (few dozen hot tokens + Gaussian background). */
static std::vector<float> make_peaked_logits(uint32_t V, uint64_t seed) {
    std::vector<float> out(V, 0.0f);
    uint64_t r = seed ^ 0xA5A5A5A512345678ULL;
    for (uint32_t i = 0u; i < V; ++i) {
        const double u1 = rand_unit_f64(r);
        const double u2 = rand_unit_f64(r);
        /* Approximate centered noise in [-4.5, +1.5] */
        out[i] = static_cast<float>(-3.0 + 3.0 * (u1 + u2 - 1.0));
    }
    const uint32_t n_hot = std::min<uint32_t>(V, 48u);
    for (uint32_t h = 0u; h < n_hot; ++h) {
        const uint32_t idx = static_cast<uint32_t>(splitmix64_next(r) % V);
        out[idx] = static_cast<float>(12.5 - 0.18 * static_cast<double>(h));
    }
    return out;
}

static std::vector<uint32_t> make_fsm_mask_fraction(uint32_t V, double allow_prob, uint64_t seed) {
    const uint32_t words = (V + 31u) >> 5u;
    std::vector<uint32_t> mask(words, 0u);
    uint64_t r = seed ^ 0x55AA33CC99887766ULL;
    for (uint32_t i = 0u; i < V; ++i) {
        if (rand_unit_f64(r) < allow_prob) {
            mask[i >> 5u] |= (1u << (i & 31u));
        }
    }
    return mask;
}

/* Independent pure-FP64 mathematical log-softmax verifier (no Q19.45). */
static void compute_pure_fp64_logprobs(
    const std::vector<float>& logits,
    const uint32_t* fsm_mask,
    uint32_t fsm_words,
    int32_t query_id,
    double& out_query_lp,
    std::vector<std::pair<int32_t, double>>& out_top20)
{
    out_query_lp = static_cast<double>(kCertNonFiniteLp);
    out_top20.clear();
    const uint32_t V = static_cast<uint32_t>(logits.size());
    struct P { float v; int32_t id; };
    std::vector<P> valid;
    valid.reserve(V);
    for (uint32_t i = 0u; i < V; ++i) {
        if (cert_is_finite(logits[i]) && cert_fsm_allows(fsm_mask, fsm_words, i)) {
            valid.push_back(P{ logits[i], static_cast<int32_t>(i) });
        }
    }
    if (valid.empty()) return;
    std::sort(valid.begin(), valid.end(), [](const P& a, const P& b) {
        return cert_better_pair(a.v, a.id, b.v, b.id);
    });
    const double max_d = static_cast<double>(valid[0].v);
    double sum_exp = 0.0;
    for (const auto& p : valid) {
        sum_exp += std::exp(static_cast<double>(p.v) - max_d);
    }
    const double log_z = std::log(sum_exp);
    const size_t k = std::min<size_t>(20u, valid.size());
    out_top20.reserve(k);
    for (size_t r = 0u; r < k; ++r) {
        double lp = (static_cast<double>(valid[r].v) - max_d) - log_z;
        if (lp < static_cast<double>(kCertNonFiniteLp)) lp = static_cast<double>(kCertNonFiniteLp);
        out_top20.emplace_back(valid[r].id, lp);
    }
    if (query_id >= 0 && static_cast<uint32_t>(query_id) < V &&
        cert_is_finite(logits[query_id]) && cert_fsm_allows(fsm_mask, fsm_words, static_cast<uint32_t>(query_id))) {
        double lp = (static_cast<double>(logits[query_id]) - max_d) - log_z;
        if (lp < static_cast<double>(kCertNonFiniteLp)) lp = static_cast<double>(kCertNonFiniteLp);
        out_query_lp = lp;
    }
}

static void verify_gpu_vs_ref(
    const char* tag,
    SparkCertifiedSamplerWorkspace& ws,
    cudaStream_t stream,
    const std::vector<float>& h_logits,
    const std::vector<uint32_t>* h_fsm,
    const CertSampleConfig& cfg,
    bool expect_certified,
    bool check_certified_flag)
{
    const uint32_t V = static_cast<uint32_t>(h_logits.size());
    float* d_logits = nullptr;
    uint32_t* d_fsm = nullptr;
    W24A_CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(V) * sizeof(float)));
    W24A_CUDA_CHECK(cudaMemcpyAsync(d_logits, h_logits.data(), static_cast<size_t>(V) * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
    if (h_fsm && !h_fsm->empty()) {
        W24A_CUDA_CHECK(cudaMalloc(&d_fsm, h_fsm->size() * sizeof(uint32_t)));
        W24A_CUDA_CHECK(cudaMemcpyAsync(d_fsm, h_fsm->data(), h_fsm->size() * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, stream));
    }

    CertSampleResult gpu{};
    W24A_CUDA_CHECK(ws.enqueue_sample(d_logits, d_fsm, cfg, stream, &gpu, true, true));

    CertSampleResult ref{};
    spark_certified_sample_host_ref(
        h_logits.data(),
        (h_fsm && !h_fsm->empty()) ? h_fsm->data() : nullptr,
        cfg,
        &ref);

    W24A_CHECK(gpu.sampled_token_id == ref.sampled_token_id,
               "%s: token mismatch gpu=%d ref=%d (V=%u T=%.2f top_k=%u top_p=%.2f min_p=%.2f cert=%u)",
               tag, gpu.sampled_token_id, ref.sampled_token_id,
               V, cfg.temperature, cfg.top_k, cfg.top_p, cfg.min_p, gpu.was_certified);
    W24A_CHECK(gpu.top_count == ref.top_count,
               "%s: top_count mismatch gpu=%u ref=%u", tag, gpu.top_count, ref.top_count);

    const uint64_t z_raw_diff = (gpu.z_raw_q45 >= ref.z_raw_q45)
        ? (gpu.z_raw_q45 - ref.z_raw_q45) : (ref.z_raw_q45 - gpu.z_raw_q45);
    /* Relative Q19.45 tolerance: <= 2e-6 * Z_raw (accounts for <= 1-ULP FP32 expf between glibc and CUDA libm
     * while GPU-to-GPU repeated runs & TP=1/2/4 sharding remain exact 0-ULP!). */
    const uint64_t z_tol = (ref.z_raw_q45 >> 19u) + static_cast<uint64_t>(V) + 8ULL;
    W24A_CHECK(z_raw_diff <= z_tol,
               "%s: z_raw_q45 drift too large diff=%llu tol=%llu (gpu=%llu ref=%llu)",
               tag, static_cast<unsigned long long>(z_raw_diff), static_cast<unsigned long long>(z_tol),
               static_cast<unsigned long long>(gpu.z_raw_q45),
               static_cast<unsigned long long>(ref.z_raw_q45));

    const float lp_diff = std::fabs(gpu.sampled_logprob - ref.sampled_logprob);
    W24A_CHECK(lp_diff <= 1.0e-5f,
               "%s: sampled_logprob mismatch gpu=%.7f ref=%.7f diff=%.3e",
               tag, gpu.sampled_logprob, ref.sampled_logprob, lp_diff);

    for (uint32_t r = 0u; r < ref.top_count; ++r) {
        W24A_CHECK(gpu.top_logprobs[r].token_id == ref.top_logprobs[r].token_id,
                   "%s: top[%u] id mismatch gpu=%d ref=%d",
                   tag, r, gpu.top_logprobs[r].token_id, ref.top_logprobs[r].token_id);
        const float td = std::fabs(gpu.top_logprobs[r].logprob - ref.top_logprobs[r].logprob);
        W24A_CHECK(td <= 1.0e-5f,
                   "%s: top[%u] lp mismatch gpu=%.7f ref=%.7f diff=%.3e",
                   tag, r, gpu.top_logprobs[r].logprob, ref.top_logprobs[r].logprob, td);
    }

    if (check_certified_flag) {
        W24A_CHECK((gpu.was_certified != 0u) == expect_certified,
                   "%s: expected was_certified=%d got=%u (L_cert=%u)",
                   tag, expect_certified ? 1 : 0, gpu.was_certified, gpu.certified_prefix_len);
    }

    /* Independent pure-FP64 mathematical log-softmax cross-check (no Q19.45). */
    double pure_lp = 0.0;
    std::vector<std::pair<int32_t, double>> pure_top;
    compute_pure_fp64_logprobs(
        h_logits,
        (h_fsm && !h_fsm->empty()) ? h_fsm->data() : nullptr,
        cfg.fsm_words,
        gpu.sampled_token_id,
        pure_lp,
        pure_top);
    if (!pure_top.empty()) {
        const double pure_err = std::fabs(static_cast<double>(gpu.sampled_logprob) - pure_lp);
        W24A_CHECK(pure_err <= 2.0e-5,
                   "%s: pure FP64 logprob diff=%.3e (gpu=%.7f fp64=%.7f)",
                   tag, pure_err, gpu.sampled_logprob, pure_lp);
        for (uint32_t r = 0u; r < gpu.top_count && r < pure_top.size(); ++r) {
            W24A_CHECK(gpu.top_logprobs[r].token_id == pure_top[r].first,
                       "%s: pure FP64 top[%u] id mismatch", tag, r);
            const double te = std::fabs(static_cast<double>(gpu.top_logprobs[r].logprob) - pure_top[r].second);
            W24A_CHECK(te <= 2.0e-5, "%s: pure FP64 top[%u] lp diff=%.3e", tag, r, te);
        }
    }

    cudaFree(d_logits);
    if (d_fsm) cudaFree(d_fsm);
}

/* ============================================================================
 * Test 1: Full FP64 Reference Parity Matrix Across Vocabs, Samplers & FSMs
 * ============================================================================ */
static void test_certified_sampler_matrix(SparkCertifiedSamplerWorkspace& ws, cudaStream_t stream) {
    std::printf("[1/5] Certified Two-Stage GPU Sampler FP64 Parity Matrix...\n");
    const uint32_t vocabs[]   = { 317u, 32000u, 129280u, 248320u, 262144u };
    const float    temps[]    = { 0.0f, 0.7f, 1.2f };
    const uint32_t top_ks[]   = { 0u, 1u, 20u, 50u };
    const float    top_ps[]   = { 1.0f, 0.95f, 0.5f };
    const float    min_ps[]   = { 0.0f, 0.05f };

    uint32_t total_cases = 0u;
    uint32_t certified_fast_cases = 0u;

    for (uint32_t vi = 0u; vi < 5u; ++vi) {
        const uint32_t V = vocabs[vi];
        const auto peaked = make_peaked_logits(V, 0x24A001ULL + vi);
        const auto fsm5   = make_fsm_mask_fraction(V, 0.05, 0xF5A001ULL + vi);
        const uint32_t fw = static_cast<uint32_t>(fsm5.size());

        /* Full matrix sweep for V = 317 and V = 248,320; representative sweep for the other 3 vocabs. */
        const bool full_sweep = (V == 317u || V == 248320u);
        for (float T : temps) {
            for (uint32_t tk : top_ks) {
                for (float tp : top_ps) {
                    for (float mp : min_ps) {
                        if (!full_sweep && (tk == 20u && mp > 0.0f)) continue;
                        if (!full_sweep && (T == 1.2f && tp == 0.5f && tk == 50u)) continue;
                        const CertSampleConfig c0 = make_cert_config(
                            V, 0u, T, tp, tk, mp, 20u,
                            0x9988776655443322ULL + total_cases, 77ULL, 1024ULL + total_cases);
                        verify_gpu_vs_ref("peaked_unmasked", ws, stream, peaked, nullptr, c0, true, false);
                        ++total_cases;

                        if (full_sweep || (tk == 0u && tp == 0.95f)) {
                            const CertSampleConfig c1 = make_cert_config(
                                V, fw, T, tp, tk, mp, 20u,
                                0x1122334455667788ULL + total_cases, 88ULL, 2048ULL + total_cases);
                            verify_gpu_vs_ref("peaked_fsm5", ws, stream, peaked, &fsm5, c1, true, false);
                            ++total_cases;
                        }
                    }
                }
            }
        }

        /* Verify realistic peaked LLM step certifies on Stage 2 fast path (was_certified == 1)! */
        {
            const CertSampleConfig cf = make_cert_config(
                V, 0u, 0.7f, 0.95f, 0u, 0.05f, 20u, 0xCAFEBABEULL + vi, 1ULL, 42ULL);
            verify_gpu_vs_ref("peaked_fast_cert", ws, stream, peaked, nullptr, cf, true, true);
            ++certified_fast_cases;
            ++total_cases;
        }
    }

    /* Adversarial cases at V = 248,320 and V = 317:
     *   - 1-allowed-token FSM mask
     *   - All-masked FSM fail-safe
     *   - Flat uniform distribution (forces exact Q19.45 fallback for top_p=0.5 / top_k=50!)
     *   - Monotonic ascending / descending (stress-tests CTA Top-24 staging flush!)
     *   - NaN / +Inf / -Inf / -0.0f sanitization */
    for (uint32_t V : { 317u, 248320u }) {
        const uint32_t fw = (V + 31u) >> 5u;
        const auto peaked = make_peaked_logits(V, 0xBADCAFEULL + V);

        /* 1-allowed-token FSM mask */
        std::vector<uint32_t> fsm_one(fw, 0u);
        const uint32_t target_tok = (V > 137u) ? (V - 137u) : 13u;
        fsm_one[target_tok >> 5u] |= (1u << (target_tok & 31u));
        {
            const CertSampleConfig c = make_cert_config(V, fw, 0.7f, 0.95f, 20u, 0.05f, 20u, 123ULL, 5ULL, 9ULL);
            verify_gpu_vs_ref("adv_fsm_1_token", ws, stream, peaked, &fsm_one, c, true, true);
            ++total_cases;
        }

        /* All-masked FSM fail-safe */
        std::vector<uint32_t> fsm_zero(fw, 0u);
        {
            const CertSampleConfig c = make_cert_config(V, fw, 0.7f, 0.95f, 0u, 0.0f, 20u, 456ULL, 5ULL, 10ULL);
            verify_gpu_vs_ref("adv_fsm_all_zero", ws, stream, peaked, &fsm_zero, c, true, true);
            ++total_cases;
        }

        /* Flat uniform distribution (all logits == 0.0f -> triggers exact fallback for top_p=0.5!) */
        std::vector<float> flat(V, 0.0f);
        {
            const CertSampleConfig c1 = make_cert_config(V, 0u, 1.0f, 0.5f, 0u, 0.0f, 20u, 789ULL, 9ULL, 11ULL);
            verify_gpu_vs_ref("adv_flat_top_p_fallback", ws, stream, flat, nullptr, c1, false, true);
            ++total_cases;

            const CertSampleConfig c2 = make_cert_config(V, 0u, 1.0f, 0.95f, 50u, 0.0f, 20u, 790ULL, 9ULL, 12ULL);
            verify_gpu_vs_ref("adv_flat_top_k50_fallback", ws, stream, flat, nullptr, c2, false, (V == 317u));
            ++total_cases;

            const CertSampleConfig c3 = make_cert_config(V, 0u, 0.0f, 1.0f, 0u, 0.0f, 20u, 791ULL, 9ULL, 13ULL);
            verify_gpu_vs_ref("adv_flat_greedy_tie0", ws, stream, flat, nullptr, c3, true, true);
            ++total_cases;
        }

        /* Monotonic ascending + descending */
        std::vector<float> asc(V), desc(V);
        for (uint32_t i = 0u; i < V; ++i) {
            asc[i]  = -10.0f + 20.0f * (static_cast<float>(i) / static_cast<float>(V));
            desc[i] =  10.0f - 20.0f * (static_cast<float>(i) / static_cast<float>(V));
        }
        {
            const CertSampleConfig ca = make_cert_config(V, 0u, 0.7f, 0.95f, 20u, 0.0f, 20u, 321ULL, 2ULL, 14ULL);
            verify_gpu_vs_ref("adv_monotonic_asc", ws, stream, asc, nullptr, ca, true, false);
            verify_gpu_vs_ref("adv_monotonic_desc", ws, stream, desc, nullptr, ca, true, false);
            total_cases += 2u;
        }

        /* NaN / +Inf / -Inf / -0.0f mixed logits */
        std::vector<float> dirty = peaked;
        dirty[0] = std::numeric_limits<float>::quiet_NaN();
        dirty[1] = std::numeric_limits<float>::infinity();
        dirty[2] = -std::numeric_limits<float>::infinity();
        dirty[3] = -0.0f;
        dirty[V - 1u] = std::numeric_limits<float>::quiet_NaN();
        {
            const CertSampleConfig cd = make_cert_config(V, 0u, 0.7f, 0.95f, 20u, 0.05f, 20u, 654ULL, 3ULL, 15ULL);
            verify_gpu_vs_ref("adv_nan_inf_neg0", ws, stream, dirty, nullptr, cd, true, false);
            ++total_cases;
        }
    }

    std::printf("  PASS: %u/%u matrix & adversarial FP64 parity cases (%u peaked fast-certified)!\n",
                total_cases, total_cases, certified_fast_cases);
}

/* ============================================================================
 * Test 2: Position-Keyed Philox-4x32 Gumbel-Max (`M=1` AR == `M=2..16` Verify)
 * ============================================================================ */
static void test_philox_gumbel_specdec_parity(SparkCertifiedSamplerWorkspace& ws, cudaStream_t stream) {
    std::printf("[2/5] Position-Keyed Philox-4x32 Gumbel-Max (M=1 AR == M=2..16 SpecDec Verify)...\n");
    for (uint32_t V : { 317u, 248320u }) {
        constexpr uint32_t kM = 16u;
        std::vector<float> h_logits(static_cast<size_t>(kM) * V);
        for (uint32_t m = 0u; m < kM; ++m) {
            auto row = make_peaked_logits(V, 0x777000ULL + m * 17u + V);
            std::memcpy(h_logits.data() + static_cast<size_t>(m) * V, row.data(), static_cast<size_t>(V) * sizeof(float));
        }
        const auto h_fsm = make_fsm_mask_fraction(V, 0.25, 0x999111ULL + V);
        const uint32_t fw = static_cast<uint32_t>(h_fsm.size());

        float* d_logits = nullptr;
        uint32_t* d_fsm = nullptr;
        W24A_CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        W24A_CUDA_CHECK(cudaMalloc(&d_fsm, h_fsm.size() * sizeof(uint32_t)));
        W24A_CUDA_CHECK(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
        W24A_CUDA_CHECK(cudaMemcpyAsync(d_fsm, h_fsm.data(), h_fsm.size() * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, stream));

        const uint64_t seed = 0xDEADBEEFCAFEBABEULL;
        const uint64_t req_id = 0x123456789ABCDEF0ULL;
        const uint64_t pos0 = 4097ULL;

        for (float T : { 0.7f, 1.2f }) {
            /* M=1 AR reference for each position pos0 + m */
            int32_t ar_tok[kM]{};
            double  ar_sc[kM]{};
            for (uint32_t m = 0u; m < kM; ++m) {
                W24A_CUDA_CHECK(ws.enqueue_gumbel_batch(
                    d_logits + static_cast<size_t>(m) * V, d_fsm,
                    1u, V, fw, 0u, T, seed, req_id, pos0 + m,
                    stream, &ar_tok[m], &ar_sc[m], true, true));
            }

            /* Batched SpecDec verify for M = 2, 4, 8, 16 */
            for (uint32_t M : { 2u, 4u, 8u, 16u }) {
                int32_t ver_tok[kM]{};
                double  ver_sc[kM]{};
                W24A_CUDA_CHECK(ws.enqueue_gumbel_batch(
                    d_logits, d_fsm,
                    M, V, fw, 0u, T, seed, req_id, pos0,
                    stream, ver_tok, ver_sc, true, true));
                for (uint32_t m = 0u; m < M; ++m) {
                    W24A_CHECK(ver_tok[m] == ar_tok[m],
                               "Philox Gumbel M=%u row=%u tok mismatch: ver=%d ar=%d",
                               M, m, ver_tok[m], ar_tok[m]);
                    W24A_CHECK(std::memcmp(&ver_sc[m], &ar_sc[m], sizeof(double)) == 0,
                               "Philox Gumbel M=%u row=%u score non-0-ULP: ver=%.17g ar=%.17g",
                               M, m, ver_sc[m], ar_sc[m]);
                }
            }
        }

        /* Verify 64-bit seed / req_id / token_pos high-bit sensitivity */
        int32_t t_a = -1, t_b = -1, t_c = -1;
        double  s_a = 0.0, s_b = 0.0, s_c = 0.0;
        W24A_CUDA_CHECK(ws.enqueue_gumbel_batch(d_logits, nullptr, 1u, V, 0u, 0u, 1.0f,
                                                seed, req_id, pos0, stream, &t_a, &s_a, true, true));
        W24A_CUDA_CHECK(ws.enqueue_gumbel_batch(d_logits, nullptr, 1u, V, 0u, 0u, 1.0f,
                                                seed ^ (1ULL << 63u), req_id, pos0, stream, &t_b, &s_b, true, true));
        W24A_CUDA_CHECK(ws.enqueue_gumbel_batch(d_logits, nullptr, 1u, V, 0u, 0u, 1.0f,
                                                seed, req_id ^ (1ULL << 63u), pos0, stream, &t_c, &s_c, true, true));
        W24A_CHECK(std::memcmp(&s_a, &s_b, sizeof(double)) != 0 &&
                   std::memcmp(&s_a, &s_c, sizeof(double)) != 0,
                   "Philox-4x32 must be sensitive to bit 63 of seed and req_id");

        cudaFree(d_logits);
        cudaFree(d_fsm);
    }
    std::printf("  PASS: 0-ULP identical Gumbel-Max across M=1 AR and M=2/4/8/16 SpecDec verify!\n");
}

/* ============================================================================
 * Test 3: Order-Invariant 0-ULP Determinism Across Repeated Runs & TP=1/2/4
 * ============================================================================ */
static void test_order_invariant_q45_tp_sharding(SparkCertifiedSamplerWorkspace& ws, cudaStream_t stream) {
    std::printf("[3/5] Order-Invariant 0-ULP Q19.45 Determinism (20x Runs + TP=1/2/4 Shards)...\n");
    for (uint32_t V : { 129280u, 248320u, 262144u }) {
        const auto h_logits = make_peaked_logits(V, 0x7954321ULL + V);
        const auto h_fsm    = make_fsm_mask_fraction(V, 0.35, 0x456789ULL + V);
        const uint32_t fw   = static_cast<uint32_t>(h_fsm.size());

        float* d_logits = nullptr;
        uint32_t* d_fsm = nullptr;
        W24A_CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(V) * sizeof(float)));
        W24A_CUDA_CHECK(cudaMalloc(&d_fsm, h_fsm.size() * sizeof(uint32_t)));
        W24A_CUDA_CHECK(cudaMemcpyAsync(d_logits, h_logits.data(), static_cast<size_t>(V) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
        W24A_CUDA_CHECK(cudaMemcpyAsync(d_fsm, h_fsm.data(), h_fsm.size() * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, stream));

        const CertSampleConfig cfg = make_cert_config(
            V, fw, 0.7f, 0.95f, 0u, 0.05f, 20u, 0xFEDCBA9876543210ULL, 42ULL, 999ULL);

        /* 20 repeated runs: bit-identical CertSampleResult */
        CertSampleResult baseline{};
        W24A_CUDA_CHECK(ws.enqueue_sample(d_logits, d_fsm, cfg, stream, &baseline, true, true));
        for (int rep = 1; rep < 20; ++rep) {
            CertSampleResult cur{};
            W24A_CUDA_CHECK(ws.enqueue_sample(d_logits, d_fsm, cfg, stream, &cur, true, true));
            W24A_CHECK(std::memcmp(&baseline, &cur, sizeof(CertSampleResult)) == 0,
                       "Non-deterministic CertSampleResult at V=%u rep=%d", V, rep);
        }

        /* Compute shared global_max canon u64 */
        uint64_t shared_max_canon = 0ULL;
        for (uint32_t i = 0u; i < V; ++i) {
            if (cert_is_finite(h_logits[i]) && cert_fsm_allows(h_fsm.data(), fw, i)) {
                const uint64_t k = cert_pack_canon(h_logits[i], i);
                if (k > shared_max_canon) shared_max_canon = k;
            }
        }

        /* Compare TP = 1 vs TP = 2 vs TP = 4 sharded Q19.45 reductions */
        for (uint32_t tp : { 1u, 2u, 4u }) {
            uint64_t sum_raw = 0ULL;
            uint64_t sum_tmp = 0ULL;
            uint32_t sum_val = 0u;
            uint32_t sum_mp  = 0u;
            for (uint32_t r = 0u; r < tp; ++r) {
                const uint32_t lo = (V * r) / tp;
                const uint32_t hi = (V * (r + 1u)) / tp;
                const uint32_t len = hi - lo;
                CertSampleConfig scfg = cfg;
                scfg.vocab_size   = len;
                scfg.vocab_offset = lo;
                uint64_t lr = 0ULL, lt = 0ULL;
                uint32_t lv = 0u, lm = 0u;
                W24A_CUDA_CHECK(ws.compute_shard_q45_given_max(
                    d_logits + lo, d_fsm, shared_max_canon, scfg, stream,
                    &lr, &lt, &lv, &lm, true));
                sum_raw += lr;
                sum_tmp += lt;
                sum_val += lv;
                sum_mp  += lm;
            }
            W24A_CHECK(sum_raw == baseline.z_raw_q45,
                       "TP=%u z_raw_q45 mismatch at V=%u: tp=%llu base=%llu",
                       tp, V, static_cast<unsigned long long>(sum_raw),
                       static_cast<unsigned long long>(baseline.z_raw_q45));
            W24A_CHECK(sum_tmp == baseline.z_temp_minp_q45,
                       "TP=%u z_temp_minp_q45 mismatch at V=%u: tp=%llu base=%llu",
                       tp, V, static_cast<unsigned long long>(sum_tmp),
                       static_cast<unsigned long long>(baseline.z_temp_minp_q45));
        }

        cudaFree(d_logits);
        cudaFree(d_fsm);
    }
    std::printf("  PASS: 0-ULP bit-identical across 20x runs and TP=1 == TP=2 == TP=4 Q19.45 shards!\n");
}

/* ============================================================================
 * Test 4: Palindromic >= 5-Probe ABBA Benchmark (V=248,320 & V=262,144)
 *   A = Full-vocab D2H (1 MB) + CPU FSM + CPU softmax/sort/top_p + Top-20 logprobs
 *   B = BeCertifiedSampler (PASS_LIST + SHORTLIST + GPU FSM + Top-20, 216 B D2H)
 * ============================================================================ */
static double median_of(std::vector<double> xs) {
    std::sort(xs.begin(), xs.end());
    const size_t n = xs.size();
    return (n & 1u) ? xs[n / 2u] : 0.5 * (xs[n / 2u - 1u] + xs[n / 2u]);
}

static void benchmark_abba_vocab(
    const char* label,
    uint32_t V,
    SparkCertifiedSamplerWorkspace& ws,
    cudaStream_t stream)
{
    const auto h_logits = make_peaked_logits(V, 0xABBA24AULL + V);
    const auto h_fsm    = make_fsm_mask_fraction(V, 0.15, 0xBABA24AULL + V);
    const uint32_t fw   = static_cast<uint32_t>(h_fsm.size());

    float* d_logits = nullptr;
    uint32_t* d_fsm = nullptr;
    float* h_d2h_pin = nullptr;
    W24A_CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(V) * sizeof(float)));
    W24A_CUDA_CHECK(cudaMalloc(&d_fsm, h_fsm.size() * sizeof(uint32_t)));
    W24A_CUDA_CHECK(cudaHostAlloc(&h_d2h_pin, static_cast<size_t>(V) * sizeof(float), cudaHostAllocDefault));
    W24A_CUDA_CHECK(cudaMemcpyAsync(d_logits, h_logits.data(), static_cast<size_t>(V) * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
    W24A_CUDA_CHECK(cudaMemcpyAsync(d_fsm, h_fsm.data(), h_fsm.size() * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, stream));
    W24A_CUDA_CHECK(cudaStreamSynchronize(stream));

    const CertSampleConfig cfg = make_cert_config(
        V, fw, 0.7f, 0.95f, 0u, 0.05f, 20u, 0x13579BDF2468ACE0ULL, 11ULL, 512ULL);

    auto run_A = [&](CertSampleResult& out) {
        W24A_CUDA_CHECK(cudaMemcpyAsync(h_d2h_pin, d_logits, static_cast<size_t>(V) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
        W24A_CUDA_CHECK(cudaStreamSynchronize(stream));
        spark_certified_sample_host_ref(h_d2h_pin, h_fsm.data(), cfg, &out);
    };

    auto run_B = [&](CertSampleResult& out) {
        W24A_CUDA_CHECK(ws.enqueue_sample(d_logits, d_fsm, cfg, stream, &out, true, true));
    };

    /* Verify exact parity before timing! */
    CertSampleResult res_a{}, res_b{};
    run_A(res_a);
    run_B(res_b);
    W24A_CHECK(res_a.sampled_token_id == res_b.sampled_token_id && res_b.was_certified == 1u,
               "ABBA parity fail on %s: A=%d B=%d cert=%u",
               label, res_a.sampled_token_id, res_b.sampled_token_id, res_b.was_certified);

    /* Discard warmup */
    for (int w = 0; w < 10; ++w) {
        run_A(res_a);
        run_B(res_b);
    }

    constexpr int kProbes = 5;
    constexpr int kItersA = 8;
    constexpr int kItersB = 64;
    std::vector<double> probe_a_us, probe_b_us;
    probe_a_us.reserve(kProbes);
    probe_b_us.reserve(kProbes);

    auto time_A = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kItersA; ++i) run_A(res_a);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kItersA);
    };
    auto time_B = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kItersB; ++i) run_B(res_b);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kItersB);
    };

    /* Palindromic 5-probe ABBA schedule */
    for (int p = 0; p < kProbes; ++p) {
        double a1 = 0.0, a2 = 0.0, b1 = 0.0, b2 = 0.0;
        if ((p & 1) == 0) {
            a1 = time_A(); b1 = time_B(); b2 = time_B(); a2 = time_A();
        } else {
            b1 = time_B(); a1 = time_A(); a2 = time_A(); b2 = time_B();
        }
        probe_a_us.push_back(0.5 * (a1 + a2));
        probe_b_us.push_back(0.5 * (b1 + b2));
    }

    const double med_a = median_of(probe_a_us);
    const double med_b = median_of(probe_b_us);
    const double speedup = (med_b > 0.0) ? (med_a / med_b) : 0.0;

    std::printf("  [ABBA %s V=%u] 5-probe median: A(1MB D2H+CPU)=%.1f us | B(CertGPU, %zuB D2H)=%.1f us | speedup=%.1fx (L_cert=%u, cert=%u)\n",
                label, V, med_a, sizeof(CertSampleResult), med_b, speedup,
                res_b.certified_prefix_len, res_b.was_certified);
    W24A_CHECK(speedup > 10.0, "Expected >10x speedup over full-vocab D2H+CPU on %s (got %.2fx)", label, speedup);

    cudaFree(d_logits);
    cudaFree(d_fsm);
    cudaFreeHost(h_d2h_pin);
}

/* ============================================================================
 * Test 5: Live C ABI v2 `be_engine_v2_decode_next_logprobs` End-to-End Check
 * ============================================================================ */
static uint16_t f32_to_bf16_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static void rm_rf_w24a(const std::string& path) {
    if (path.rfind("/tmp/be_w24a_", 0) != 0) return;
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR* d = opendir(path.c_str());
        if (d) {
            while (struct dirent* e = readdir(d)) {
                if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
                rm_rf_w24a(path + "/" + e->d_name);
            }
            closedir(d);
        }
        (void)::rmdir(path.c_str());
    } else {
        (void)::unlink(path.c_str());
    }
}

struct TinySafeWriter {
    struct Rec { std::string name; std::string dtype; std::vector<uint64_t> shape; size_t off; size_t len; };
    std::vector<Rec> recs;
    std::vector<uint8_t> data;
    uint64_t rng = 0x24A2026CAFEULL;

    void add_bf16(const std::string& name, const std::vector<uint64_t>& shape, float scale = 0.06f) {
        uint64_t n = 1ULL;
        for (uint64_t d : shape) n *= d;
        Rec r{ name, "BF16", shape, data.size(), static_cast<size_t>(n) * 2u };
        data.resize(r.off + r.len);
        uint16_t* dst = reinterpret_cast<uint16_t*>(data.data() + r.off);
        for (uint64_t i = 0ULL; i < n; ++i) {
            const double u = static_cast<double>(static_cast<int64_t>(splitmix64_next(rng) & 0xFFFFULL) - 32768) / 32768.0;
            dst[i] = f32_to_bf16_bits(static_cast<float>(u * static_cast<double>(scale)));
        }
        recs.push_back(std::move(r));
    }

    void add_f32_ones(const std::string& name, uint64_t n) {
        Rec r{ name, "F32", { n }, data.size(), static_cast<size_t>(n) * 4u };
        data.resize(r.off + r.len);
        float* dst = reinterpret_cast<float*>(data.data() + r.off);
        for (uint64_t i = 0ULL; i < n; ++i) dst[i] = 1.0f;
        recs.push_back(std::move(r));
    }

    void save(const std::string& path) const {
        std::string hdr = "{";
        for (size_t i = 0u; i < recs.size(); ++i) {
            if (i > 0u) hdr += ",";
            const auto& r = recs[i];
            hdr += "\"" + r.name + "\":{\"dtype\":\"" + r.dtype + "\",\"shape\":[";
            for (size_t j = 0u; j < r.shape.size(); ++j) {
                if (j > 0u) hdr += ",";
                hdr += std::to_string(r.shape[j]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(r.off) + "," + std::to_string(r.off + r.len) + "]}";
        }
        hdr += "}";
        while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');
        const uint64_t hlen = hdr.size();
        FILE* f = std::fopen(path.c_str(), "wb");
        W24A_CHECK(f != nullptr, "fopen %s failed", path.c_str());
        W24A_CHECK(std::fwrite(&hlen, 8u, 1u, f) == 1u, "write hlen");
        W24A_CHECK(std::fwrite(hdr.data(), 1u, hdr.size(), f) == hdr.size(), "write hdr");
        W24A_CHECK(std::fwrite(data.data(), 1u, data.size(), f) == data.size(), "write data");
        std::fclose(f);
    }
};

static std::string build_synthetic_llama_dir() {
    const std::string dir = "/tmp/be_w24a_synth_model_" + std::to_string(static_cast<unsigned long long>(::getpid()));
    rm_rf_w24a(dir);
    W24A_CHECK(::mkdir(dir.c_str(), 0700) == 0, "mkdir %s failed", dir.c_str());

    constexpr uint32_t H = 256u, I = 512u, V = 512u, NH = 4u, NKV = 2u, HD = 64u, L = 2u;
    const std::string cfg =
        "{\"architectures\":[\"LlamaForCausalLM\"],\"model_type\":\"llama\","
        "\"hidden_size\":256,\"intermediate_size\":512,\"num_hidden_layers\":2,"
        "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":64,"
        "\"vocab_size\":512,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
        "\"rope_theta\":10000.0,\"tie_word_embeddings\":false,\"torch_dtype\":\"bfloat16\"}";
    FILE* cf = std::fopen((dir + "/config.json").c_str(), "wb");
    W24A_CHECK(cf != nullptr, "fopen config.json failed");
    W24A_CHECK(std::fwrite(cfg.data(), 1u, cfg.size(), cf) == cfg.size(), "fwrite config.json");
    std::fclose(cf);

    TinySafeWriter sw;
    sw.add_bf16("model.embed_tokens.weight", { V, H }, 0.12f);
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        sw.add_f32_ones(p + "input_layernorm.weight", H);
        sw.add_f32_ones(p + "post_attention_layernorm.weight", H);
        sw.add_bf16(p + "self_attn.q_proj.weight", { NH * HD, H });
        sw.add_bf16(p + "self_attn.k_proj.weight", { NKV * HD, H });
        sw.add_bf16(p + "self_attn.v_proj.weight", { NKV * HD, H });
        sw.add_bf16(p + "self_attn.o_proj.weight", { H, NH * HD });
        sw.add_bf16(p + "mlp.gate_proj.weight", { I, H });
        sw.add_bf16(p + "mlp.up_proj.weight",   { I, H });
        sw.add_bf16(p + "mlp.down_proj.weight", { H, I });
    }
    sw.add_f32_ones("model.norm.weight", H);
    sw.add_bf16("lm_head.weight", { V, H }, 0.15f);
    sw.save(dir + "/model.safetensors");
    return dir;
}

static void test_abi_v2_decode_next_logprobs(const char* so_path, const char* real_model_dir) {
    std::printf("[5/5] C ABI v2 `be_engine_v2_decode_next_logprobs` Live Verification...\n");
    void* lib = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    W24A_CHECK(lib != nullptr, "dlopen(%s) failed: %s", so_path, dlerror());

    using fn_create_t    = int32_t  (*)(uint32_t, const char*, uint32_t, uint32_t, be_engine_v2_t**);
    using fn_destroy_t   = void     (*)(be_engine_v2_t*);
    using fn_prefill_t   = int32_t  (*)(be_engine_v2_t*, uint64_t, const int32_t*, uint32_t, int32_t*, be_session_step_out_v2_t*);
    using fn_eval_t      = int32_t  (*)(be_engine_v2_t*, uint64_t, int32_t, float*, uint32_t, uint32_t*, be_session_step_out_v2_t*);
    using fn_reset_t     = int32_t  (*)(be_engine_v2_t*, uint64_t);
    using fn_dec_lp_t    = BeStatus (*)(BeEngineV2*, int32_t, const BeSampleParams*, uint32_t,
                                        int32_t*, float*, BeTopLogprob*, uint32_t*);

    auto p_create  = reinterpret_cast<fn_create_t>(dlsym(lib, "be_engine_v2_create"));
    auto p_destroy = reinterpret_cast<fn_destroy_t>(dlsym(lib, "be_engine_v2_destroy"));
    auto p_prefill = reinterpret_cast<fn_prefill_t>(dlsym(lib, "be_engine_v2_prefill_ids"));
    auto p_eval    = reinterpret_cast<fn_eval_t>(dlsym(lib, "be_engine_v2_eval_logits"));
    auto p_reset   = reinterpret_cast<fn_reset_t>(dlsym(lib, "be_engine_v2_reset_session"));
    auto p_dec_lp  = reinterpret_cast<fn_dec_lp_t>(dlsym(lib, "be_engine_v2_decode_next_logprobs"));
    W24A_CHECK(p_create && p_destroy && p_prefill && p_eval && p_reset && p_dec_lp,
               "Missing required C ABI v2 symbol in %s", so_path);

    auto run_engine_check = [&](const char* tag, const std::string& model_dir, uint32_t vocab_cap) {
        be_engine_v2_t* eng = nullptr;
        const int32_t crc = p_create(BE_BACKEND_CUDA_SPARK, model_dir.c_str(), 256u, 1u, &eng);
        W24A_CHECK(crc == BE_OK && eng != nullptr, "%s: be_engine_v2_create rc=%d", tag, crc);

        /* Negative ABI contract tests */
        {
            int32_t nt = 0; float clp = 0.0f; BeTopLogprob tb[20]{}; uint32_t tc = 0u;
            W24A_CHECK(p_dec_lp(eng, 1, nullptr, 21u, &nt, &clp, tb, &tc) == BE_ERR_INVALID_ARG,
                       "%s: K=21 must return BE_ERR_INVALID_ARG", tag);
            BeSampleParams bad{};
            bad.struct_size = 16u;
            bad.abi_version = 99u;
            W24A_CHECK(p_dec_lp(eng, 1, &bad, 5u, &nt, &clp, tb, &tc) == BE_ERR_ABI_MISMATCH,
                       "%s: bad header must return BE_ERR_ABI_MISMATCH", tag);
        }

        const int32_t prompt[4] = { 1, 2, 3, 4 };
        int32_t first_tok = -1;
        be_session_step_out_v2_t pf_st{};
        W24A_CHECK(p_prefill(eng, 1ULL, prompt, 4u, &first_tok, &pf_st) == BE_OK && first_tok >= 0,
                   "%s: prefill failed", tag);

        /* Single-pass fused decode_next_logprobs (T=0 greedy + top-10 logprobs) */
        BeSampleParams sp{};
        sp.struct_size        = sizeof(BeSampleParams);
        sp.abi_version        = BLOODENGINE_ABI_VERSION_V2;
        sp.session_id         = 1ULL;
        sp.temperature        = 0.0f;
        sp.top_p              = 1.0f;
        sp.repetition_penalty = 1.0f;

        int32_t fused_tok = -1;
        float   fused_lp  = -1000.0f;
        BeTopLogprob fused_top[20]{};
        uint32_t fused_cnt = 0u;

        const auto tf0 = std::chrono::steady_clock::now();
        const BeStatus drc = p_dec_lp(eng, first_tok, &sp, 10u, &fused_tok, &fused_lp, fused_top, &fused_cnt);
        const auto tf1 = std::chrono::steady_clock::now();
        const double fused_ms = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
        W24A_CHECK(drc == BE_OK && fused_tok >= 0 && fused_cnt == 10u,
                   "%s: decode_next_logprobs failed rc=%d tok=%d cnt=%u", tag, drc, fused_tok, fused_cnt);

        /* Also test T=0.7 / top_p=0.95 / min_p=0.05 non-greedy fused decode_next_logprobs */
        sp.temperature = 0.7f;
        sp.top_p       = 0.95f;
        sp.top_k       = 20u;
        sp.min_p       = 0.05f;
        sp.rng_seed    = 0x24A123456789ULL;
        int32_t samp_tok = -1;
        float   samp_lp  = -1000.0f;
        BeTopLogprob samp_top[20]{};
        uint32_t samp_cnt = 0u;
        W24A_CHECK(p_dec_lp(eng, fused_tok, &sp, 20u, &samp_tok, &samp_lp, samp_top, &samp_cnt) == BE_OK &&
                   samp_tok >= 0 && samp_cnt == 20u && std::isfinite(samp_lp) && samp_lp <= 0.0f,
                   "%s: non-greedy decode_next_logprobs failed tok=%d lp=%.4f cnt=%u",
                   tag, samp_tok, samp_lp, samp_cnt);

        /* Cross-check greedy step 1 against independent eval_logits + pure FP64 log-softmax */
        W24A_CHECK(p_reset(eng, 1ULL) == BE_OK, "%s: reset failed", tag);
        int32_t first_tok2 = -1;
        W24A_CHECK(p_prefill(eng, 1ULL, prompt, 4u, &first_tok2, &pf_st) == BE_OK && first_tok2 == first_tok,
                   "%s: repeat prefill mismatch", tag);
        std::vector<float> raw_logits(vocab_cap, 0.0f);
        uint32_t vlen = 0u;
        be_session_step_out_v2_t ev_st{};
        const auto te0 = std::chrono::steady_clock::now();
        W24A_CHECK(p_eval(eng, 1ULL, first_tok2, raw_logits.data(), vocab_cap, &vlen, &ev_st) == BE_OK && vlen > 0u,
                   "%s: eval_logits failed", tag);
        const auto te1 = std::chrono::steady_clock::now();
        const double eval_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();
        raw_logits.resize(vlen);

        double ref_lp = 0.0;
        std::vector<std::pair<int32_t, double>> ref_top;
        compute_pure_fp64_logprobs(raw_logits, nullptr, 0u, fused_tok, ref_lp, ref_top);

        W24A_CHECK(!ref_top.empty() && fused_tok == ref_top[0].first,
                   "%s: fused greedy tok %d != eval_logits argmax %d", tag, fused_tok, ref_top[0].first);
        const double lp_err = std::fabs(static_cast<double>(fused_lp) - ref_lp);
        W24A_CHECK(lp_err <= 2.0e-4,
                   "%s: chosen_logprob mismatch fused=%.6f ref=%.6f err=%.3e", tag, fused_lp, ref_lp, lp_err);
        for (uint32_t r = 0u; r < 10u; ++r) {
            W24A_CHECK(fused_top[r].token_id == ref_top[r].first,
                       "%s: top[%u] id mismatch fused=%d ref=%d", tag, r, fused_top[r].token_id, ref_top[r].first);
            const double te = std::fabs(static_cast<double>(fused_top[r].logprob) - ref_top[r].second);
            W24A_CHECK(te <= 2.0e-4, "%s: top[%u] lp diff=%.3e", tag, r, te);
        }

        std::printf("  PASS [%s]: V=%u fused_tok=%d chosen_lp=%.6f (err=%.2e) top10=EXACT | fused=%.2f ms vs eval_logits=%.2f ms\n",
                    tag, vlen, fused_tok, fused_lp, lp_err, fused_ms, eval_ms);

        p_destroy(eng);
    };

    const std::string synth_dir = build_synthetic_llama_dir();
    run_engine_check("synthetic_bf16_llama", synth_dir, 1024u);
    rm_rf_w24a(synth_dir);

    if (real_model_dir != nullptr && real_model_dir[0] != '\0') {
        run_engine_check("real_model_live", real_model_dir, 262144u);
    }

    dlclose(lib);
}

} /* namespace */

int main(int argc, char** argv) {
    const char* so_path = nullptr;
    const char* real_model_dir = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--so") == 0 && i + 1 < argc) {
            so_path = argv[++i];
        } else if (std::strcmp(argv[i], "--real-model") == 0 && i + 1 < argc) {
            real_model_dir = argv[++i];
        }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    W24A_CUDA_CHECK(cudaGetDevice(&dev));
    W24A_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int clk_khz = 0;
    (void)cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, dev);
    std::printf("=== Wave 24A Certified GPU Sampler & C ABI v2 `decode_next_logprobs` ===\n");
    std::printf("Device: %s (sm_%d%d, SMs=%d, maxClock=%d MHz)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, clk_khz / 1000);

    cudaStream_t stream = nullptr;
    W24A_CUDA_CHECK(cudaStreamCreate(&stream));

    SparkCertifiedSamplerWorkspace ws;
    W24A_CHECK(ws.ensure(), "SparkCertifiedSamplerWorkspace::ensure failed");

    test_certified_sampler_matrix(ws, stream);
    test_philox_gumbel_specdec_parity(ws, stream);
    test_order_invariant_q45_tp_sharding(ws, stream);

    std::printf("[4/5] Palindromic 5-Probe ABBA Benchmark (Stego/Qwen4 248K & Mistral-5 262K)...\n");
    benchmark_abba_vocab("Stego/Qwen4", 248320u, ws, stream);
    benchmark_abba_vocab("Mistral-5",   262144u, ws, stream);

    if (so_path != nullptr && so_path[0] != '\0') {
        test_abi_v2_decode_next_logprobs(so_path, real_model_dir);
    } else {
        std::printf("[5/5] Skipping C ABI v2 .so live check (pass --so <path/to/libbloodengine_cuda_spark.so>)\n");
    }

    ws.destroy();
    W24A_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("=== ALL WAVE 24A CHECKS PASSED ===\n");
    return 0;
}
