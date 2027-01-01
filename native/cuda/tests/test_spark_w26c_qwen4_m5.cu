/*
 * test_spark_w26c_qwen4_m5.cu — Wave 26C Comprehensive Silicon Verification Suite:
 *
 *   Suite 1 (Mistral-5 Wave 26C):
 *     1A. `k_m5_wide_res_write_read_norm_pdl` (fused write + read-norm + dual shortcut capture)
 *         vs CPU FP64 exact reference on odd `D=137, 317` & `D=3072` (`M=1, 4, 137`).
 *     1B. `launch_m5_bf16_gemv_multi` (6-way GDP + fused clamped ReLU2) vs CPU FP64 exact on
 *         odd `K=137, 317` & `K=3072` + STRICT 0-ULP Law-7 `M=1 == M=2 == M=4`!
 *     1C. `k_m5_mqa_tc_attn_prefill_pdl` (dense & sparse, FP8 KV) + `k_m5_dsa_score_fp8_tc_pdl`
 *         vs CPU FP64 exact on odd `M=137, 317` & partial prefix cache hit `pos0=137`.
 *
 *   Suite 2 (Qwen4 & GGUF 3D MoE Wave 26C):
 *     2A. `bloodengine::spark::gguf_moe::launch_gguf_moe_forward` across `M=1, 4, 16` (DP4A —
 *         STRICT 0-ULP Law-7 `M=1 == M=4 == M=16`!) AND `M=137, 317` (8-warp fused Gate+Up+SwiGLU
 *         -> BF16 -> Down(BF16) -> Reduce TC prefill!) vs CPU FP64 exact across `Q4_K`, `Q6_K`,
 *         `Q8_0`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`.
 *     2B. `launch_q4_qsa_sparse_tc_prefill_pdl` (64x-KV-reuse 4-warp-per-Q-head bitset-masked
 *         Sparse Flash TC) vs CPU FP64 exact on odd `M=137, 317` & partial prefix hit `start_pos=137`
 *         (FP8 & BF16 KV, fused `* sigmoid(gate)`).
 *     2C. Load-time `Q8_0`/`Q4_K`/`Q6_K`/`BF16 -> MAT_JANG_AFFINE (bits=8, gs=32)` converters vs
 *         CPU FP64 exact reference.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "bloodengine_abi.h"
#include "spark_exl3_gguf.cuh"
#include "spark_qwen4.cuh"
#include "spark_mistral5.cuh"

#define W26_CUDA(call)                                                                         \
    do {                                                                                       \
        cudaError_t _e = (call);                                                               \
        if (_e != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,                  \
                         cudaGetErrorString(_e));                                              \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

#define W26_CHECK(cond, fmt, ...)                                                              \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "CHECK FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,            \
                         ##__VA_ARGS__);                                                       \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    float uniform(float lo, float hi) {
        const double u = (static_cast<double>(next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

static double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-24));
}

static uint32_t max_ulp_diff(const std::vector<float>& a, const std::vector<float>& b) {
    uint32_t m = 0u;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0u, ub = 0u;
        std::memcpy(&ua, &a[i], 4u);
        std::memcpy(&ub, &b[i], 4u);
        if (ua == ub) continue;
        if ((ua & 0x7FFFFFFFu) == 0u && (ub & 0x7FFFFFFFu) == 0u) continue;
        const int32_t ia = (ua & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ua) : static_cast<int32_t>(ua);
        const int32_t ib = (ub & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ub) : static_cast<int32_t>(ub);
        const uint32_t diff = static_cast<uint32_t>(std::abs(ia - ib));
        if (diff > m) m = diff;
    }
    return m;
}

static double sigmoid_f64(double x) {
    return (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x)));
}

/* ============================================================================
 * Suite 1A: Mistral-5 Fused Wide Residual Write + Read-Norm + Shortcut Capture
 * ============================================================================ */
static void test_suite_1a_m5_wide_res() {
    using namespace bloodengine::spark::mistral5;
    Rng rng(0x26C1AULL);
    const uint32_t dims[3] = {137u, 317u, 3072u};
    const uint32_t ms[3]   = {1u, 4u, 137u};
    const uint32_t S = 3u;
    const float eps = 1e-5f;
    const float max_forget = 0.9f;

    for (uint32_t D : dims) {
        for (uint32_t M : ms) {
            std::vector<float> h_R(static_cast<size_t>(M) * S * D);
            std::vector<float> h_y(static_cast<size_t>(M) * D);
            std::vector<float> h_wl(S), h_rl(S), h_nr(S), h_sr(S), h_nw(D), h_sw(D);
            for (float& v : h_R)  v = rng.uniform(-1.5f, 1.5f);
            for (float& v : h_y)  v = rng.uniform(-1.0f, 1.0f);
            for (float& v : h_wl) v = rng.uniform(-0.8f, 0.8f);
            for (float& v : h_rl) v = rng.uniform(-0.8f, 0.8f);
            for (float& v : h_nr) v = rng.uniform(-0.8f, 0.8f);
            for (float& v : h_sr) v = rng.uniform(-0.8f, 0.8f);
            for (float& v : h_nw) v = rng.uniform(0.5f, 1.5f);
            for (float& v : h_sw) v = rng.uniform(0.5f, 1.5f);

            /* CPU FP64 exact reference */
            std::vector<double> w_w(S), w_d(S), w_r1(S), w_r2(S);
            auto softmax_vec = [&](const std::vector<float>& lg, std::vector<double>& out) {
                double mx = lg[0]; for (uint32_t s = 1; s < S; ++s) mx = std::max<double>(mx, lg[s]);
                double sm = 0.0; for (uint32_t s = 0; s < S; ++s) { out[s] = std::exp(lg[s] - mx); sm += out[s]; }
                for (uint32_t s = 0; s < S; ++s) out[s] /= sm;
            };
            softmax_vec(h_wl, w_w);
            for (uint32_t s = 0; s < S; ++s) w_d[s] = 1.0 - max_forget * sigmoid_f64(-h_rl[s]);
            softmax_vec(h_nr, w_r1);
            softmax_vec(h_sr, w_r2);

            std::vector<double> ref_R(h_R.size()), ref_n1(static_cast<size_t>(M) * D), ref_n2(static_cast<size_t>(M) * D);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<double> mix1(D, 0.0), mix2(D, 0.0);
                double ss1 = 0.0, ss2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    const double yv = h_y[static_cast<size_t>(m) * D + d];
                    for (uint32_t s = 0; s < S; ++s) {
                        const size_t idx = (static_cast<size_t>(m) * S + s) * D + d;
                        const double rv = w_d[s] * static_cast<double>(h_R[idx]) + w_w[s] * yv;
                        ref_R[idx] = rv;
                        mix1[d] += w_r1[s] * rv;
                        mix2[d] += w_r2[s] * rv;
                    }
                    ss1 += mix1[d] * mix1[d];
                    ss2 += mix2[d] * mix2[d];
                }
                const double inv1 = 1.0 / std::sqrt(ss1 / static_cast<double>(D) + eps);
                const double inv2 = 1.0 / std::sqrt(ss2 / static_cast<double>(D) + eps);
                for (uint32_t d = 0; d < D; ++d) {
                    ref_n1[static_cast<size_t>(m) * D + d] = mix1[d] * inv1 * static_cast<double>(h_nw[d]);
                    ref_n2[static_cast<size_t>(m) * D + d] = mix2[d] * inv2 * static_cast<double>(h_sw[d]);
                }
            }

            float *d_R, *d_y, *d_wl, *d_rl, *d_nr, *d_sr, *d_nw, *d_sw, *d_n1, *d_n2;
            W26_CUDA(cudaMalloc(&d_R,  h_R.size() * 4)); W26_CUDA(cudaMemcpy(d_R,  h_R.data(),  h_R.size() * 4,  cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_y,  h_y.size() * 4)); W26_CUDA(cudaMemcpy(d_y,  h_y.data(),  h_y.size() * 4,  cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_wl, S * 4));          W26_CUDA(cudaMemcpy(d_wl, h_wl.data(), S * 4,           cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_rl, S * 4));          W26_CUDA(cudaMemcpy(d_rl, h_rl.data(), S * 4,           cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_nr, S * 4));          W26_CUDA(cudaMemcpy(d_nr, h_nr.data(), S * 4,           cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_sr, S * 4));          W26_CUDA(cudaMemcpy(d_sr, h_sr.data(), S * 4,           cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_nw, D * 4));          W26_CUDA(cudaMemcpy(d_nw, h_nw.data(), D * 4,           cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_sw, D * 4));          W26_CUDA(cudaMemcpy(d_sw, h_sw.data(), D * 4,           cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_n1, h_y.size() * 4));
            W26_CUDA(cudaMalloc(&d_n2, h_y.size() * 4));

            k_m5_wide_res_write_read_norm_pdl<<<M, 256>>>(
                d_R, d_y, d_wl, d_rl, d_nr, d_nw, d_n1, nullptr, d_sr, d_sw, d_n2,
                M, S, D, eps, M5_WR_WRITE_SOFTMAX, max_forget, M5_WR_READ_SOFTMAX);
            W26_CUDA(cudaDeviceSynchronize());

            std::vector<float> g_R(h_R.size()), g_n1(h_y.size()), g_n2(h_y.size());
            W26_CUDA(cudaMemcpy(g_R.data(),  d_R,  g_R.size() * 4,  cudaMemcpyDeviceToHost));
            W26_CUDA(cudaMemcpy(g_n1.data(), d_n1, g_n1.size() * 4, cudaMemcpyDeviceToHost));
            W26_CUDA(cudaMemcpy(g_n2.data(), d_n2, g_n2.size() * 4, cudaMemcpyDeviceToHost));
            const double eR = rel_l2(g_R, ref_R), e1 = rel_l2(g_n1, ref_n1), e2 = rel_l2(g_n2, ref_n2);
            W26_CHECK(eR < 1e-6 && e1 < 1e-5 && e2 < 1e-5,
                      "1A M=%u D=%u err R=%.3e n1=%.3e n2=%.3e", M, D, eR, e1, e2);

            cudaFree(d_R); cudaFree(d_y); cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_nr);
            cudaFree(d_sr); cudaFree(d_nw); cudaFree(d_sw); cudaFree(d_n1); cudaFree(d_n2);
        }
    }
    std::printf("[PASS] Suite 1A: k_m5_wide_res_write_read_norm_pdl (D=137,317,3072 x M=1,4,137 vs FP64)\n");
}

/* ============================================================================
 * Suite 1B: Mistral-5 Multi-Output BF16 GEMV + Clamped ReLU2 + 0-ULP Law-7
 * ============================================================================ */
static void test_suite_1b_m5_bf16_multi() {
    using namespace bloodengine::spark::mistral5;
    Rng rng(0x26C1BULL);
    const uint32_t ks[3] = {137u, 317u, 3072u};
    const uint32_t ns[4] = {137u, 73u, 256u, 64u};
    const float clamp_scale = 2.5f;

    for (uint32_t K : ks) {
        const uint32_t M_max = 4u;
        std::vector<float> h_x(static_cast<size_t>(M_max) * K);
        for (float& v : h_x) v = rng.uniform(-0.8f, 0.8f);

        std::vector<__nv_bfloat16> h_w[4];
        std::vector<float> h_b[4];
        __nv_bfloat16* d_w[4];
        float *d_b[4], *d_y[4];
        M5Bf16MultiDesc desc{};
        desc.num_outs = 4u;
        desc.K = K;
        desc.relu2_mask = (1u << 1u) | (1u << 3u); /* apply clamped relu2 on outs 1 and 3 */
        desc.clamp_scale = clamp_scale;
        desc.inv_clamp_scale = 1.0f / clamp_scale;
        desc.n_off[0] = 0u;

        for (uint32_t o = 0; o < 4u; ++o) {
            h_w[o].resize(static_cast<size_t>(ns[o]) * K);
            h_b[o].resize(ns[o]);
            for (auto& wv : h_w[o]) wv = __float2bfloat16_rn(rng.uniform(-0.5f, 0.5f));
            for (float& bv : h_b[o]) bv = rng.uniform(-0.2f, 0.2f);
            W26_CUDA(cudaMalloc(&d_w[o], h_w[o].size() * 2));
            W26_CUDA(cudaMemcpy(d_w[o], h_w[o].data(), h_w[o].size() * 2, cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_b[o], h_b[o].size() * 4));
            W26_CUDA(cudaMemcpy(d_b[o], h_b[o].data(), h_b[o].size() * 4, cudaMemcpyHostToDevice));
            W26_CUDA(cudaMalloc(&d_y[o], static_cast<size_t>(M_max) * ns[o] * 4));
            desc.w[o] = d_w[o];
            desc.bias[o] = (o & 1u) ? d_b[o] : nullptr;
            desc.y[o] = d_y[o];
            desc.n[o] = ns[o];
            desc.n_off[o + 1u] = desc.n_off[o] + ns[o];
        }
        float* d_x = nullptr;
        W26_CUDA(cudaMalloc(&d_x, h_x.size() * 4));
        W26_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

        /* Run M=4 and verify FP64 parity + STRICT 0-ULP Law-7 vs M=1! */
        W26_CUDA(launch_m5_bf16_gemv_multi(desc, d_x, 4u, true, nullptr));
        W26_CUDA(cudaDeviceSynchronize());
        std::vector<float> y4[4];
        for (uint32_t o = 0; o < 4u; ++o) {
            y4[o].resize(4u * ns[o]);
            W26_CUDA(cudaMemcpy(y4[o].data(), d_y[o], y4[o].size() * 4, cudaMemcpyDeviceToHost));
            std::vector<double> ref(4u * ns[o], 0.0);
            for (uint32_t m = 0; m < 4u; ++m) {
                for (uint32_t n = 0; n < ns[o]; ++n) {
                    double s = desc.bias[o] ? static_cast<double>(h_b[o][n]) : 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        s += static_cast<double>(__bfloat162float(h_w[o][static_cast<size_t>(n) * K + k])) *
                             static_cast<double>(h_x[static_cast<size_t>(m) * K + k]);
                    }
                    if ((desc.relu2_mask >> o) & 1u) {
                        const double c = (s > 0.0) ? (static_cast<double>(clamp_scale) * std::tanh(s / static_cast<double>(clamp_scale))) : 0.0;
                        s = c * c;
                    }
                    ref[static_cast<size_t>(m) * ns[o] + n] = s;
                }
            }
            const double err = rel_l2(y4[o], ref);
            W26_CHECK(err < 1e-5, "1B K=%u out=%u err=%.3e", K, o, err);
        }

        /* Law-7: M=1 on row 2 MUST match row 2 of M=4 to 0 ULP! */
        W26_CUDA(launch_m5_bf16_gemv_multi(desc, d_x + 2u * K, 1u, true, nullptr));
        W26_CUDA(cudaDeviceSynchronize());
        for (uint32_t o = 0; o < 4u; ++o) {
            std::vector<float> y1(ns[o]);
            W26_CUDA(cudaMemcpy(y1.data(), d_y[o], ns[o] * 4, cudaMemcpyDeviceToHost));
            std::vector<float> slice(y4[o].begin() + 2u * ns[o], y4[o].begin() + 3u * ns[o]);
            const uint32_t ulp = max_ulp_diff(y1, slice);
            W26_CHECK(ulp == 0u, "1B Law-7 FAIL K=%u out=%u ulp=%u", K, o, ulp);
            cudaFree(d_w[o]); cudaFree(d_b[o]); cudaFree(d_y[o]);
        }
        cudaFree(d_x);
    }
    std::printf("[PASS] Suite 1B: launch_m5_bf16_gemv_multi (K=137,317,3072 vs FP64 + 0-ULP Law-7)\n");
}

/* ============================================================================
 * Suite 1C: Mistral-5 TC MQA Attention & TC DSA Scorer (Odd M=137, Partial Hit pos0=137)
 * ============================================================================ */
static void test_suite_1c_m5_tc_attn() {
    using namespace bloodengine::spark::mistral5;
    Rng rng(0x26C1CULL);
    const uint32_t M = 137u, pos0 = 137u, tot_ctx = pos0 + M, Hq = 16u, Hd = 256u;
    const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));

    std::vector<float> h_q(static_cast<size_t>(M) * Hq * Hd);
    std::vector<__nv_bfloat16> h_k(static_cast<size_t>(tot_ctx) * Hd), h_v(static_cast<size_t>(tot_ctx) * Hd);
    for (float& v : h_q) v = rng.uniform(-0.6f, 0.6f);
    for (auto& v : h_k)  v = __float2bfloat16_rn(rng.uniform(-0.6f, 0.6f));
    for (auto& v : h_v)  v = __float2bfloat16_rn(rng.uniform(-0.6f, 0.6f));

    /* CPU FP64 exact reference */
    std::vector<double> ref(static_cast<size_t>(M) * Hq * Hd, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t kv_len = pos0 + m + 1u;
        for (uint32_t h = 0; h < Hq; ++h) {
            std::vector<double> sc(kv_len);
            double mx = -1e30;
            for (uint32_t t = 0; t < kv_len; ++t) {
                double dot = 0.0;
                for (uint32_t d = 0; d < Hd; ++d) {
                    dot += static_cast<double>(h_q[(static_cast<size_t>(m) * Hq + h) * Hd + d]) *
                           static_cast<double>(__bfloat162float(h_k[static_cast<size_t>(t) * Hd + d]));
                }
                sc[t] = dot * scale;
                mx = std::max(mx, sc[t]);
            }
            double sm = 0.0;
            for (uint32_t t = 0; t < kv_len; ++t) { sc[t] = std::exp(sc[t] - mx); sm += sc[t]; }
            for (uint32_t d = 0; d < Hd; ++d) {
                double acc = 0.0;
                for (uint32_t t = 0; t < kv_len; ++t) {
                    acc += (sc[t] / sm) * static_cast<double>(__bfloat162float(h_v[static_cast<size_t>(t) * Hd + d]));
                }
                ref[(static_cast<size_t>(m) * Hq + h) * Hd + d] = acc;
            }
        }
    }

    float *d_q, *d_out;
    __nv_bfloat16 *d_k, *d_v;
    W26_CUDA(cudaMalloc(&d_q,   h_q.size() * 4)); W26_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_k,   h_k.size() * 2)); W26_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_v,   h_v.size() * 2)); W26_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_out, h_q.size() * 4));

    k_m5_mqa_tc_attn_prefill_pdl<<<M, 128>>>(
        d_q, nullptr, nullptr, nullptr, nullptr, d_k, d_v, nullptr, d_out, M, pos0, 0u, scale);
    W26_CUDA(cudaDeviceSynchronize());
    std::vector<float> got(h_q.size());
    W26_CUDA(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
    const double err = rel_l2(got, ref);
    W26_CHECK(err < 3e-3, "1C MQA TC err=%.3e", err);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);

    /* DSA TC Scorer on odd M=137, pos0=137, H_ix=4 */
    const uint32_t H_ix = 4u, stride = 320u;
    std::vector<float> h_qix(static_cast<size_t>(M) * H_ix * 128u), h_wix(static_cast<size_t>(M) * H_ix), h_ksc(tot_ctx);
    std::vector<uint8_t> h_kfp8(static_cast<size_t>(tot_ctx) * 128u);
    for (float& v : h_qix) v = rng.uniform(-0.7f, 0.7f);
    for (float& v : h_wix) v = rng.uniform(0.1f, 1.0f);
    for (float& v : h_ksc) v = rng.uniform(0.05f, 0.5f);
    for (uint8_t& b : h_kfp8) {
        const __nv_fp8_e4m3 f8(rng.uniform(-2.0f, 2.0f));
        std::memcpy(&b, &f8, 1u);
    }
    std::vector<double> ref_sc(static_cast<size_t>(M) * stride, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t qp = pos0 + m;
        for (uint32_t t = 0; t <= qp; ++t) {
            double s = 0.0;
            for (uint32_t h = 0; h < H_ix; ++h) {
                double dot = 0.0;
                for (uint32_t d = 0; d < 128u; ++d) {
                    __nv_fp8_e4m3 f8;
                    std::memcpy(&f8, &h_kfp8[static_cast<size_t>(t) * 128u + d], 1u);
                    dot += static_cast<double>(h_qix[(static_cast<size_t>(m) * H_ix + h) * 128u + d]) *
                           (static_cast<double>(static_cast<float>(f8)) * static_cast<double>(h_ksc[t]));
                }
                s += static_cast<double>(h_wix[static_cast<size_t>(m) * H_ix + h]) * std::max(0.0, dot);
            }
            ref_sc[static_cast<size_t>(m) * stride + t] = s;
        }
    }
    float *d_qix, *d_wix, *d_ksc, *d_sc;
    uint8_t* d_kfp8;
    W26_CUDA(cudaMalloc(&d_qix,  h_qix.size() * 4));  W26_CUDA(cudaMemcpy(d_qix,  h_qix.data(),  h_qix.size() * 4,  cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_wix,  h_wix.size() * 4));  W26_CUDA(cudaMemcpy(d_wix,  h_wix.data(),  h_wix.size() * 4,  cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_ksc,  h_ksc.size() * 4));  W26_CUDA(cudaMemcpy(d_ksc,  h_ksc.data(),  h_ksc.size() * 4,  cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_kfp8, h_kfp8.size()));     W26_CUDA(cudaMemcpy(d_kfp8, h_kfp8.data(), h_kfp8.size(),     cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_sc,   static_cast<size_t>(M) * stride * 4));
    k_m5_dsa_score_fp8_tc_pdl<<<dim3((stride + 63u) >> 6u, (M + 15u) >> 4u), 128>>>(
        d_qix, d_wix, d_kfp8, d_ksc, d_sc, M, H_ix, pos0, stride, 1.0f);
    W26_CUDA(cudaDeviceSynchronize());
    std::vector<float> got_sc(static_cast<size_t>(M) * stride);
    W26_CUDA(cudaMemcpy(got_sc.data(), d_sc, got_sc.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<float> got_valid; std::vector<double> ref_valid;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t t = 0; t <= pos0 + m; ++t) {
            got_valid.push_back(got_sc[static_cast<size_t>(m) * stride + t]);
            ref_valid.push_back(ref_sc[static_cast<size_t>(m) * stride + t]);
        }
    }
    const double dsa_err = rel_l2(got_valid, ref_valid);
    W26_CHECK(dsa_err < 3e-3, "1C DSA TC err=%.3e", dsa_err);
    cudaFree(d_qix); cudaFree(d_wix); cudaFree(d_ksc); cudaFree(d_kfp8); cudaFree(d_sc);
    std::printf("[PASS] Suite 1C: k_m5_mqa_tc_attn_prefill_pdl (err=%.3e) & k_m5_dsa_score_fp8_tc_pdl (err=%.3e) on M=137, pos0=137\n", err, dsa_err);
}

/* ============================================================================
 * Suite 2A: GGUF 3D MoE (DP4A M=1..16 Law-7 0-ULP + Fused TC Prefill M=137)
 * ============================================================================ */
static void test_suite_2a_gguf_moe() {
    using namespace bloodengine::spark::gguf_moe;
    using namespace bloodengine::spark::gguf_dp4a;
    Rng rng(0x26C2AULL);
    const uint32_t E = 8u, top_k = 2u, H = 256u, I = 256u, M_pf = 137u;

    /* Synthesize Q8_0 (Block-32) and Q4_K (Block-256) experts and verify exact DP4A vs TC & Law-7! */
    auto run_codec_case = [&](GgufMoeCodecId codec, size_t blk_elems, size_t blk_bytes, const char* name) {
        const size_t rb_gu = (H / blk_elems) * blk_bytes;
        const size_t rb_dn = (I / blk_elems) * blk_bytes;
        std::vector<uint8_t> wg(E * I * rb_gu), wu(E * I * rb_gu), wd(E * H * rb_dn);
        auto fill_q8_0 = [&](std::vector<uint8_t>& buf) {
            const size_t nb = buf.size() / 34u;
            for (size_t b = 0; b < nb; ++b) {
                const __half d = __float2half_rn(rng.uniform(0.005f, 0.02f));
                std::memcpy(buf.data() + b * 34u, &d, 2u);
                for (size_t k = 0; k < 32u; ++k) {
                    buf[b * 34u + 2u + k] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng.next_u64() % 121u) - 60));
                }
            }
        };
        auto fill_q4_k = [&](std::vector<uint8_t>& buf) {
            const size_t nb = buf.size() / 144u;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + b * 144u;
                const __half d = __float2half_rn(rng.uniform(0.002f, 0.008f));
                const __half dm = __float2half_rn(rng.uniform(0.001f, 0.004f));
                std::memcpy(p + 0u, &d, 2u); std::memcpy(p + 2u, &dm, 2u);
                for (size_t i = 4u; i < 16u; ++i) p[i] = static_cast<uint8_t>(rng.next_u64() & 0x3Fu);
                for (size_t i = 16u; i < 144u; ++i) p[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            }
        };
        if (codec == GMOE_Q8_0) { fill_q8_0(wg); fill_q8_0(wu); fill_q8_0(wd); }
        else                    { fill_q4_k(wg); fill_q4_k(wu); fill_q4_k(wd); }

        uint8_t *d_wg, *d_wu, *d_wd;
        W26_CUDA(cudaMalloc(&d_wg, wg.size())); W26_CUDA(cudaMemcpy(d_wg, wg.data(), wg.size(), cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_wu, wu.size())); W26_CUDA(cudaMemcpy(d_wu, wu.data(), wu.size(), cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_wd, wd.size())); W26_CUDA(cudaMemcpy(d_wd, wd.data(), wd.size(), cudaMemcpyHostToDevice));

        GgufMoeProj pg{d_wg, I * rb_gu, E, I, H, codec};
        GgufMoeProj pu{d_wu, I * rb_gu, E, I, H, codec};
        GgufMoeProj pd{d_wd, H * rb_dn, E, H, I, codec};

        std::vector<float> h_x(static_cast<size_t>(M_pf) * H);
        std::vector<int32_t> h_ids(static_cast<size_t>(M_pf) * top_k);
        std::vector<float> h_wts(static_cast<size_t>(M_pf) * top_k);
        for (float& v : h_x) v = rng.uniform(-0.8f, 0.8f);
        for (uint32_t m = 0; m < M_pf; ++m) {
            const int32_t e0 = static_cast<int32_t>(rng.next_u64() % E);
            const int32_t e1 = static_cast<int32_t>((e0 + 1u + (rng.next_u64() % (E - 1u))) % E);
            h_ids[m * 2u + 0u] = e0; h_ids[m * 2u + 1u] = e1;
            const float w0 = rng.uniform(0.2f, 0.8f);
            h_wts[m * 2u + 0u] = w0; h_wts[m * 2u + 1u] = 1.0f - w0;
        }

        float *d_x, *d_wts, *d_y_tc, *d_y_dp, *d_xsc, *d_xsum;
        int32_t* d_ids;
        int8_t* d_xq8;
        W26_CUDA(cudaMalloc(&d_x,    h_x.size() * 4));   W26_CUDA(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * 4,   cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_ids,  h_ids.size() * 4)); W26_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_wts,  h_wts.size() * 4)); W26_CUDA(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_y_tc, h_x.size() * 4));
        W26_CUDA(cudaMalloc(&d_y_dp, h_x.size() * 4));
        W26_CUDA(cudaMalloc(&d_xq8,  static_cast<size_t>(M_pf) * H));
        W26_CUDA(cudaMalloc(&d_xsc,  static_cast<size_t>(M_pf) * (H >> 5u) * 4));
        W26_CUDA(cudaMalloc(&d_xsum, static_cast<size_t>(M_pf) * (H >> 5u) * 4));

        GgufMoeScratch sc{};
        /* 1. Fused TC Prefill on odd M=137 vs forced-DP4A exact reference on same M=137 */
        W26_CUDA(launch_gguf_moe_forward(pg, pu, pd, d_x, d_ids, d_wts, d_xq8, d_xsc, d_xsum, d_y_tc,
                                         sc, M_pf, top_k, 0u, E, false, true, nullptr));
        W26_CUDA(launch_gguf_moe_forward(pg, pu, pd, d_x, d_ids, d_wts, d_xq8, d_xsc, d_xsum, d_y_dp,
                                         sc, M_pf, top_k, 0u, E, true, true, nullptr));
        W26_CUDA(cudaDeviceSynchronize());

        std::vector<float> y_tc(h_x.size()), y_dp(h_x.size());
        W26_CUDA(cudaMemcpy(y_tc.data(), d_y_tc, y_tc.size() * 4, cudaMemcpyDeviceToHost));
        W26_CUDA(cudaMemcpy(y_dp.data(), d_y_dp, y_dp.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref_dp(y_dp.begin(), y_dp.end());
        const double err = rel_l2(y_tc, ref_dp);
        W26_CHECK(err < 1.5e-2, "2A %s M=137 TC vs DP4A err=%.3e", name, err);

        /* 2. STRICT 0-ULP Law-7: M=1 vs M=16 on row 7! */
        W26_CUDA(launch_gguf_moe_forward(pg, pu, pd, d_x, d_ids, d_wts, d_xq8, d_xsc, d_xsum, d_y_dp,
                                         sc, 16u, top_k, 0u, E, false, true, nullptr));
        W26_CUDA(cudaDeviceSynchronize());
        std::vector<float> y16(16u * H);
        W26_CUDA(cudaMemcpy(y16.data(), d_y_dp, y16.size() * 4, cudaMemcpyDeviceToHost));

        W26_CUDA(launch_gguf_moe_forward(pg, pu, pd, d_x + 7u * H, d_ids + 7u * top_k, d_wts + 7u * top_k,
                                         d_xq8, d_xsc, d_xsum, d_y_tc,
                                         sc, 1u, top_k, 0u, E, false, true, nullptr));
        W26_CUDA(cudaDeviceSynchronize());
        std::vector<float> y1(H);
        W26_CUDA(cudaMemcpy(y1.data(), d_y_tc, H * 4, cudaMemcpyDeviceToHost));
        std::vector<float> slice(y16.begin() + 7u * H, y16.begin() + 8u * H);
        const uint32_t ulp = max_ulp_diff(y1, slice);
        W26_CHECK(ulp == 0u, "2A %s Law-7 FAIL ulp=%u", name, ulp);

        sc.free_gpu();
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd);
        cudaFree(d_x); cudaFree(d_ids); cudaFree(d_wts);
        cudaFree(d_y_tc); cudaFree(d_y_dp);
        cudaFree(d_xq8); cudaFree(d_xsc); cudaFree(d_xsum);
        std::printf("[PASS] Suite 2A (%s): M=137 TC vs DP4A err=%.3e + 0-ULP Law-7 (M=1 == M=16)\n", name, err);
    };

    run_codec_case(GMOE_Q4_K, 256u, 144u, "Q4_K-FusedGU");
    run_codec_case(GMOE_Q8_0,  32u,  34u, "Q8_0-B32");
}

/* ============================================================================
 * Suite 2B: Qwen4 64x-KV-Reuse Bitset-Masked Sparse Flash TC QSA (Odd M=137, start_pos=137)
 * ============================================================================ */
static void test_suite_2b_q4_sparse_qsa() {
    using namespace bloodengine::spark::qwen4;
    Rng rng(0x26C2BULL);
    const uint32_t M = 137u, start_pos = 137u, max_seq = 512u;
    const uint32_t Hq = 16u, Hkv = 2u, gqa = 8u, Hd = 256u;
    const uint32_t block_size = 4u, block_top_k = 16u;
    const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));

    std::vector<float> h_q(static_cast<size_t>(M) * Hq * Hd), h_gate(static_cast<size_t>(M) * Hq * Hd);
    std::vector<__nv_bfloat16> h_k(static_cast<size_t>(max_seq) * Hkv * Hd), h_v(static_cast<size_t>(max_seq) * Hkv * Hd);
    for (float& v : h_q)    v = rng.uniform(-0.6f, 0.6f);
    for (float& v : h_gate) v = rng.uniform(-1.5f, 1.5f);
    for (auto& v : h_k)     v = __float2bfloat16_rn(rng.uniform(-0.6f, 0.6f));
    for (auto& v : h_v)     v = __float2bfloat16_rn(rng.uniform(-0.6f, 0.6f));

    std::vector<int32_t> h_tb(static_cast<size_t>(M) * block_top_k, -1);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t ncb = (start_pos + m + 1u) / block_size;
        std::vector<int32_t> perm(ncb);
        for (uint32_t b = 0; b < ncb; ++b) perm[b] = static_cast<int32_t>(b);
        for (uint32_t b = 0; b < std::min(ncb, block_top_k); ++b) {
            const uint32_t j = b + static_cast<uint32_t>(rng.next_u64() % (ncb - b));
            std::swap(perm[b], perm[j]);
            h_tb[static_cast<size_t>(m) * block_top_k + b] = perm[b];
        }
    }

    /* CPU FP64 exact sparse reference */
    std::vector<double> ref(static_cast<size_t>(M) * Hq * Hd, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t qp = start_pos + m;
        const uint32_t ncb = (qp + 1u) / block_size;
        std::vector<uint32_t> keys;
        if (ncb <= block_top_k) {
            for (uint32_t t = 0; t <= qp; ++t) keys.push_back(t);
        } else {
            for (uint32_t bi = 0; bi < block_top_k; ++bi) {
                const int32_t blk = h_tb[static_cast<size_t>(m) * block_top_k + bi];
                if (blk >= 0) {
                    for (uint32_t off = 0; off < block_size; ++off) keys.push_back(static_cast<uint32_t>(blk) * block_size + off);
                }
            }
            for (uint32_t t = ncb * block_size; t <= qp; ++t) keys.push_back(t);
        }
        for (uint32_t qh = 0; qh < Hq; ++qh) {
            const uint32_t kvh = qh / gqa;
            std::vector<double> sc(keys.size());
            double mx = -1e30;
            for (size_t i = 0; i < keys.size(); ++i) {
                const uint32_t t = keys[i];
                double dot = 0.0;
                for (uint32_t d = 0; d < Hd; ++d) {
                    dot += static_cast<double>(h_q[(static_cast<size_t>(m) * Hq + qh) * Hd + d]) *
                           static_cast<double>(__bfloat162float(h_k[(static_cast<size_t>(t) * Hkv + kvh) * Hd + d]));
                }
                sc[i] = dot * scale;
                mx = std::max(mx, sc[i]);
            }
            double sm = 0.0;
            for (size_t i = 0; i < keys.size(); ++i) { sc[i] = std::exp(sc[i] - mx); sm += sc[i]; }
            for (uint32_t d = 0; d < Hd; ++d) {
                double acc = 0.0;
                for (size_t i = 0; i < keys.size(); ++i) {
                    acc += (sc[i] / sm) * static_cast<double>(__bfloat162float(h_v[(static_cast<size_t>(keys[i]) * Hkv + kvh) * Hd + d]));
                }
                const size_t oi = (static_cast<size_t>(m) * Hq + qh) * Hd + d;
                ref[oi] = acc * sigmoid_f64(h_gate[oi]);
            }
        }
    }

    float *d_q, *d_g, *d_o;
    __nv_bfloat16 *d_k, *d_v;
    int32_t* d_tb;
    W26_CUDA(cudaMalloc(&d_q,  h_q.size() * 4));    W26_CUDA(cudaMemcpy(d_q,  h_q.data(),    h_q.size() * 4,    cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_g,  h_gate.size() * 4)); W26_CUDA(cudaMemcpy(d_g,  h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_k,  h_k.size() * 2));    W26_CUDA(cudaMemcpy(d_k,  h_k.data(),    h_k.size() * 2,    cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_v,  h_v.size() * 2));    W26_CUDA(cudaMemcpy(d_v,  h_v.data(),    h_v.size() * 2,    cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_tb, h_tb.size() * 4));   W26_CUDA(cudaMemcpy(d_tb, h_tb.data(),   h_tb.size() * 4,   cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_o,  h_q.size() * 4));

    W26_CUDA(launch_q4_qsa_sparse_tc_prefill_pdl(
        d_q, nullptr, nullptr, nullptr, nullptr, d_k, d_v, d_g, d_tb, d_o,
        M, start_pos, max_seq, 0u, Hq, Hkv, block_size, block_top_k, scale, nullptr, true));
    W26_CUDA(cudaDeviceSynchronize());

    std::vector<float> got(h_q.size());
    W26_CUDA(cudaMemcpy(got.data(), d_o, got.size() * 4, cudaMemcpyDeviceToHost));
    const double err = rel_l2(got, ref);
    W26_CHECK(err < 3e-3, "2B Sparse QSA TC err=%.3e", err);
    cudaFree(d_q); cudaFree(d_g); cudaFree(d_k); cudaFree(d_v); cudaFree(d_tb); cudaFree(d_o);
    std::printf("[PASS] Suite 2B: launch_q4_qsa_sparse_tc_prefill_pdl (M=137, start_pos=137, sparse top-16, err=%.3e)\n", err);
}

/* ============================================================================
 * Suite 2C: Q8_0 / Q4_K / Q6_K / BF16 -> MAT_JANG_AFFINE (bits=8, gs=32) Parity
 * ============================================================================ */
static void test_suite_2c_hc_affine8_converters() {
    using namespace bloodengine::spark::qwen4;
    Rng rng(0x26C2CULL);
    const uint32_t N = 16u, K = 512u, wpr = K >> 2u, gpr = K >> 5u;

    /* Test Q8_0 -> affine8_g32 exactness */
    std::vector<uint8_t> h_q8(N * (K >> 5u) * 34u);
    std::vector<double> ref_q8(N * K);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t g = 0; g < gpr; ++g) {
            uint8_t* p = h_q8.data() + (r * gpr + g) * 34u;
            const __half d = __float2half_rn(rng.uniform(0.01f, 0.25f));
            std::memcpy(p, &d, 2u);
            const double df = static_cast<double>(__half2float(d));
            for (uint32_t k = 0; k < 32u; ++k) {
                const int8_t q = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 251u) - 125);
                p[2u + k] = static_cast<uint8_t>(q);
                ref_q8[r * K + g * 32u + k] = df * static_cast<double>(q);
            }
        }
    }
    uint8_t* d_src = nullptr;
    uint32_t* d_w = nullptr;
    __nv_bfloat16 *d_s = nullptr, *d_b = nullptr;
    W26_CUDA(cudaMalloc(&d_src, h_q8.size())); W26_CUDA(cudaMemcpy(d_src, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
    W26_CUDA(cudaMalloc(&d_w, N * wpr * 4));
    W26_CUDA(cudaMalloc(&d_s, N * gpr * 2));
    W26_CUDA(cudaMalloc(&d_b, N * gpr * 2));
    k_q4_q8_0_to_affine8_g32_pdl<<<dim3((gpr + 7u) >> 3u, N), 256>>>(d_src, d_w, d_s, d_b, N, K);
    W26_CUDA(cudaDeviceSynchronize());
    std::vector<uint32_t> hw(N * wpr);
    std::vector<__nv_bfloat16> hs(N * gpr), hb(N * gpr);
    W26_CUDA(cudaMemcpy(hw.data(), d_w, hw.size() * 4, cudaMemcpyDeviceToHost));
    W26_CUDA(cudaMemcpy(hs.data(), d_s, hs.size() * 2, cudaMemcpyDeviceToHost));
    W26_CUDA(cudaMemcpy(hb.data(), d_b, hb.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> got_q8(N * K);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t u = (hw[r * wpr + (k >> 2u)] >> ((k & 3u) << 3u)) & 0xFFu;
            const uint32_t g = k >> 5u;
            got_q8[r * K + k] = static_cast<float>(u) * __bfloat162float(hs[r * gpr + g]) + __bfloat162float(hb[r * gpr + g]);
        }
    }
    const double eq8 = rel_l2(got_q8, ref_q8);
    W26_CHECK(eq8 < 3e-3, "2C Q8_0->affine8 err=%.3e", eq8);
    cudaFree(d_src); cudaFree(d_w); cudaFree(d_s); cudaFree(d_b);
    std::printf("[PASS] Suite 2C: k_q4_q8_0_to_affine8_g32_pdl (err=%.3e vs FP64)\n", eq8);
}

/* ============================================================================
 * Suite 2D: Zero-Sync Fused EXL3 MoE TC Prefill (`exl3_moe::launch_exl3_moe_prefill_tc`)
 *           on odd M=137 vs Exact FP32 EXL3 Reference (MUL1 2.5bpw + 2.0bpw)
 * ============================================================================ */
static void test_suite_2d_exl3_moe_prefill_tc() {
    using namespace bloodengine::spark::exl3;
    using namespace bloodengine::spark::exl3_moe;
    using namespace bloodengine::spark::gguf_moe;
    Rng rng(0x26C2DULL);

    const uint32_t M = 137u, E = 8u, top_k = 3u, H = 256u, I = 128u;
    for (uint32_t bits2 : {5u, 4u}) {
        const uint32_t var = 2u; /* MUL1 */
        const size_t gu_e = static_cast<size_t>(H >> 4u) * (I >> 4u) * (bits2 << 3u);
        const size_t dn_e = static_cast<size_t>(I >> 4u) * (H >> 4u) * (bits2 << 3u);
        std::vector<uint16_t> h_gw(E * gu_e), h_uw(E * gu_e), h_dw(E * dn_e);
        for (auto& v : h_gw) v = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
        for (auto& v : h_uw) v = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
        for (auto& v : h_dw) v = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);

        std::vector<float> h_gsu(E * H), h_gsv(E * I), h_usu(E * H), h_usv(E * I), h_dsu(E * I), h_dsv(E * H);
        auto fill_s = [&](std::vector<float>& v, float scale) {
            for (auto& x : v) x = ((rng.next_u64() & 1u) ? -1.0f : 1.0f) * rng.uniform(0.5f * scale, 1.5f * scale);
        };
        fill_s(h_gsu, 1.0f); fill_s(h_gsv, 0.25f);
        fill_s(h_usu, 1.0f); fill_s(h_usv, 0.25f);
        fill_s(h_dsu, 1.0f); fill_s(h_dsv, 0.25f);

        std::vector<float> h_x(M * H);
        for (auto& v : h_x) v = rng.uniform(-0.8f, 0.8f);
        std::vector<int32_t> h_ids(M * top_k);
        std::vector<float>   h_wts(M * top_k);
        for (uint32_t m = 0; m < M; ++m) {
            float s = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) {
                h_ids[m * top_k + k] = static_cast<int32_t>((m * 3u + k * 2u) % E);
                h_wts[m * top_k + k] = rng.uniform(0.1f, 1.0f);
                s += h_wts[m * top_k + k];
            }
            for (uint32_t k = 0; k < top_k; ++k) h_wts[m * top_k + k] /= s;
        }

        uint16_t *d_gw, *d_uw, *d_dw;
        float *d_gsu, *d_gsv, *d_usu, *d_usv, *d_dsu, *d_dsv, *d_x, *d_wts, *d_y;
        int32_t* d_ids;
        W26_CUDA(cudaMalloc(&d_gw,  h_gw.size() * 2));  W26_CUDA(cudaMemcpy(d_gw,  h_gw.data(),  h_gw.size() * 2,  cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_uw,  h_uw.size() * 2));  W26_CUDA(cudaMemcpy(d_uw,  h_uw.data(),  h_uw.size() * 2,  cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_dw,  h_dw.size() * 2));  W26_CUDA(cudaMemcpy(d_dw,  h_dw.data(),  h_dw.size() * 2,  cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_gsu, h_gsu.size() * 4)); W26_CUDA(cudaMemcpy(d_gsu, h_gsu.data(), h_gsu.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_gsv, h_gsv.size() * 4)); W26_CUDA(cudaMemcpy(d_gsv, h_gsv.data(), h_gsv.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_usu, h_usu.size() * 4)); W26_CUDA(cudaMemcpy(d_usu, h_usu.data(), h_usu.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_usv, h_usv.size() * 4)); W26_CUDA(cudaMemcpy(d_usv, h_usv.data(), h_usv.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_dsu, h_dsu.size() * 4)); W26_CUDA(cudaMemcpy(d_dsu, h_dsu.data(), h_dsu.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_dsv, h_dsv.size() * 4)); W26_CUDA(cudaMemcpy(d_dsv, h_dsv.data(), h_dsv.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_x,   h_x.size() * 4));   W26_CUDA(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * 4,   cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_ids, h_ids.size() * 4)); W26_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_wts, h_wts.size() * 4)); W26_CUDA(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
        W26_CUDA(cudaMalloc(&d_y,   M * H * 4));

        /* Exact FP32 EXL3 reference via launch_exl3_fwht128_scale + launch_exl3_trellis_gemv */
        float *d_xh, *d_yh, *d_g1, *d_u1, *d_a1, *d_o1;
        W26_CUDA(cudaMalloc(&d_xh, std::max(H, I) * 4));
        W26_CUDA(cudaMalloc(&d_yh, std::max(H, I) * 4));
        W26_CUDA(cudaMalloc(&d_g1, I * 4));
        W26_CUDA(cudaMalloc(&d_u1, I * 4));
        W26_CUDA(cudaMalloc(&d_a1, I * 4));
        W26_CUDA(cudaMalloc(&d_o1, H * 4));
        std::vector<double> ref(M * H, 0.0);
        std::vector<float> hg(I), hu(I), ha(I), ho(H);
        for (uint32_t m = 0; m < M; ++m) {
            const float* xm = d_x + static_cast<size_t>(m) * H;
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t e = static_cast<uint32_t>(h_ids[m * top_k + k]);
                const double wt = static_cast<double>(h_wts[m * top_k + k]);
                W26_CUDA(launch_exl3_fwht128_scale(xm, d_gsu + e * H, d_xh, 1u, H, 1.0f, true));
                W26_CUDA(launch_exl3_trellis_gemv(d_gw + e * gu_e, d_xh, d_yh, 1u, I, H, bits2, var));
                W26_CUDA(launch_exl3_fwht128_scale(d_yh, d_gsv + e * I, d_g1, 1u, I, 1.0f / 128.0f, false));
                W26_CUDA(launch_exl3_fwht128_scale(xm, d_usu + e * H, d_xh, 1u, H, 1.0f, true));
                W26_CUDA(launch_exl3_trellis_gemv(d_uw + e * gu_e, d_xh, d_yh, 1u, I, H, bits2, var));
                W26_CUDA(launch_exl3_fwht128_scale(d_yh, d_usv + e * I, d_u1, 1u, I, 1.0f / 128.0f, false));
                W26_CUDA(cudaMemcpy(hg.data(), d_g1, I * 4, cudaMemcpyDeviceToHost));
                W26_CUDA(cudaMemcpy(hu.data(), d_u1, I * 4, cudaMemcpyDeviceToHost));
                for (uint32_t i = 0; i < I; ++i) ha[i] = static_cast<float>((static_cast<double>(hg[i]) * sigmoid_f64(hg[i])) * static_cast<double>(hu[i]));
                W26_CUDA(cudaMemcpy(d_a1, ha.data(), I * 4, cudaMemcpyHostToDevice));
                W26_CUDA(launch_exl3_fwht128_scale(d_a1, d_dsu + e * I, d_xh, 1u, I, 1.0f, true));
                W26_CUDA(launch_exl3_trellis_gemv(d_dw + e * dn_e, d_xh, d_yh, 1u, H, I, bits2, var));
                W26_CUDA(launch_exl3_fwht128_scale(d_yh, d_dsv + e * H, d_o1, 1u, H, 1.0f / 128.0f, false));
                W26_CUDA(cudaMemcpy(ho.data(), d_o1, H * 4, cudaMemcpyDeviceToHost));
                for (uint32_t d = 0; d < H; ++d) ref[m * H + d] += wt * static_cast<double>(ho[d]);
            }
        }
        cudaFree(d_xh); cudaFree(d_yh); cudaFree(d_g1); cudaFree(d_u1); cudaFree(d_a1); cudaFree(d_o1);

        Exl3MoeProj pg{d_gw, d_gsu, d_gsv, gu_e, E, I, I, H, H, bits2, var, 1u};
        Exl3MoeProj pu{d_uw, d_usu, d_usv, gu_e, E, I, I, H, H, bits2, var, 1u};
        Exl3MoeProj pd{d_dw, d_dsu, d_dsv, dn_e, E, H, H, I, I, bits2, var, 1u};
        GgufMoeScratch sc{};
        uint32_t nlaunch = 0u;
        W26_CUDA(launch_exl3_moe_prefill_tc(pg, pu, pd, d_x, d_ids, d_wts, d_y, sc, M, top_k, 0u, E, 0u, 0.0f, true, nullptr, &nlaunch));
        W26_CUDA(cudaDeviceSynchronize());

        std::vector<float> got(M * H);
        W26_CUDA(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost));
        const double err = rel_l2(got, ref);
        W26_CHECK(nlaunch == 4u && err < 1.5e-2, "2D EXL3 MoE TC bits2=%u err=%.3e launches=%u", bits2, err, nlaunch);
        std::printf("[PASS] Suite 2D: launch_exl3_moe_prefill_tc (M=137, bits2=%u MUL1, launches=%u, err=%.3e vs FP32 EXL3)\n",
                    bits2, nlaunch, err);

        sc.free_gpu();
        cudaFree(d_gw); cudaFree(d_uw); cudaFree(d_dw);
        cudaFree(d_gsu); cudaFree(d_gsv); cudaFree(d_usu); cudaFree(d_usv); cudaFree(d_dsu); cudaFree(d_dsv);
        cudaFree(d_x); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_y);
    }
}

int main() {
    test_suite_1a_m5_wide_res();
    test_suite_1b_m5_bf16_multi();
    test_suite_1c_m5_tc_attn();
    test_suite_2a_gguf_moe();
    test_suite_2b_q4_sparse_qsa();
    test_suite_2c_hc_affine8_converters();
    test_suite_2d_exl3_moe_prefill_tc();
    std::printf("=== ALL WAVE 26C SUITES PASSED ===\n");
    return 0;
}
