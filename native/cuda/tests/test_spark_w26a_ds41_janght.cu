/*
 * test_spark_w26a_ds41_janght.cu — Wave 26A Unit, Odd-Shape, CPU-FP64, and Strict
 *                                  Law-7 (M=1 == M=6 == M=12 0-ULP) Verification Suite
 *                                  for DS4.1 JANGHT/JANGH2, Fused Router+Grouper,
 *                                  Ds41Proxy2LmHead, Affine-6 Argmax, Batched mHC,
 *                                  Chunked MXFP8/W4 RoPE GEMV, and Overlapped PF TC.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../spark/spark_ds41.cuh"

using namespace bloodengine::spark::ds41;

#define CHECK_CUDA(expr) do {                                                        \
    cudaError_t _e = (expr);                                                         \
    if (_e != cudaSuccess) {                                                         \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,                \
                cudaGetErrorString(_e));                                             \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

static int g_fails = 0;
#define CHECK_TRUE(cond, fmt, ...) do {                                              \
    if (!(cond)) {                                                                   \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);\
        ++g_fails;                                                                   \
    }                                                                                \
} while (0)

/* CPU FP64 exact helpers */
static void cpu_fwht_f64(double* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static inline double cpu_trellis_raw_lo(uint32_t st12, uint32_t mult) {
    const uint32_t prod = st12 * mult;
    const uint32_t res  = (prod & 0x8fff8fffu) | 0x30003000u;
    const __half2 h2 = *reinterpret_cast<const __half2*>(&res);
    return static_cast<double>(__half2float(__low2half(h2)));
}

static inline double cpu_trellis_raw_hi(uint32_t st12, uint32_t mult) {
    const uint32_t prod = st12 * mult;
    const uint32_t res  = (prod & 0x8fff8fffu) | 0x30003000u;
    const __half2 h2 = *reinterpret_cast<const __half2*>(&res);
    return static_cast<double>(__half2float(__high2half(h2)));
}

static inline double cpu_swiglu_clamp(double g, double u, double limit) {
    const double gc = std::min(limit, std::max(-limit, g));
    const double uc = std::min(limit, std::max(-limit, u));
    return (gc / (1.0 + std::exp(-gc))) * uc;
}

static inline double cpu_jangh_level(int bits, uint32_t code) {
    const double half = 0.5 * static_cast<double>((1 << bits) - 1);
    const double u = static_cast<double>(code) - half;
    const double a = (bits == 2) ? 0.8930000 : ((bits == 3) ? 0.4712500 : 0.2405000);
    const double b = (bits == 2) ? 0.0506500 : ((bits == 3) ? 0.0116000 : 0.0021000);
    return u * (a + b * u * u);
}

static inline double cpu_sqrt_softplus(double z) {
    double sp;
    if (z > 20.0)       sp = z;
    else if (z < -20.0) sp = std::exp(z);
    else                sp = std::log1p(std::exp(z));
    return std::sqrt(std::max(0.0, sp));
}

/* ============================================================================
 * Test 1: Fused Router Top-K + EP-Aware Grouper (M=1, 6, 12 + EP sharding)
 * ============================================================================ */
static void test_router_topk_group_m16() {
    std::mt19937 rng(2601);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    const int E = 384, top_k = 6;
    const float rscale = kRoutedScale;

    for (int ep_case = 0; ep_case < 2; ++ep_case) {
        const int ep_s = (ep_case == 0) ? 0 : 96;
        const int ep_e = (ep_case == 0) ? 384 : 192;
        for (int M : {1, 6, 12}) {
            std::vector<float> h_logits(M * E), h_bias(E);
            for (auto& v : h_logits) v = nd(rng);
            for (auto& v : h_bias)   v = nd(rng) * 0.2f;

            float *d_logits = nullptr, *d_bias = nullptr, *d_wts = nullptr;
            int32_t *d_ids = nullptr, *d_gexp = nullptr, *d_gcnt = nullptr, *d_gslots = nullptr, *d_ng = nullptr;
            const int routes = M * top_k;
            CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_bias,   h_bias.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_ids,    routes * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_wts,    routes * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_gexp,   routes * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_gcnt,   routes * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_gslots, routes * 16 * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_ng,     sizeof(int32_t)));
            CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_bias,   h_bias.data(),   h_bias.size() * sizeof(float),   cudaMemcpyHostToDevice));

            k_ds41_moe_router_topk_group_m16<<<1, 256>>>(
                d_logits, d_bias, nullptr, nullptr, d_ids, d_wts,
                d_gexp, d_gcnt, d_gslots, d_ng, nullptr,
                M, E, top_k, rscale, ep_s, ep_e);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<int32_t> ids(routes), gexp(routes), gcnt(routes), gslots(routes * 16);
            std::vector<float> wts(routes);
            int32_t ng = 0;
            CHECK_CUDA(cudaMemcpy(ids.data(),    d_ids,    routes * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(wts.data(),    d_wts,    routes * sizeof(float),   cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gexp.data(),   d_gexp,   routes * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gcnt.data(),   d_gcnt,   routes * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gslots.data(), d_gslots, routes * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&ng,           d_ng,     sizeof(int32_t), cudaMemcpyDeviceToHost));

            /* Exact CPU FP64 reference */
            std::vector<int> exp_routes(E, 0);
            int local_routes_ref = 0;
            for (int m = 0; m < M; ++m) {
                std::vector<std::pair<double, int>> cands;
                std::vector<double> scores(E);
                for (int e = 0; e < E; ++e) {
                    const double s = cpu_sqrt_softplus(static_cast<double>(h_logits[m * E + e]));
                    scores[e] = s;
                    cands.push_back({s + static_cast<double>(h_bias[e]), e});
                }
                std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                double wsum = 0.0;
                for (int k = 0; k < top_k; ++k) wsum += scores[cands[k].second];
                for (int k = 0; k < top_k; ++k) {
                    const int eid = cands[k].second;
                    const double ew = scores[eid] * (static_cast<double>(rscale) / wsum);
                    CHECK_TRUE(ids[m * top_k + k] == eid, "router M=%d m=%d k=%d got=%d ref=%d", M, m, k, ids[m * top_k + k], eid);
                    CHECK_TRUE(std::fabs(static_cast<double>(wts[m * top_k + k]) - ew) < 1e-5,
                               "router wt mismatch M=%d m=%d k=%d", M, m, k);
                    if (eid >= ep_s && eid < ep_e) { exp_routes[eid]++; local_routes_ref++; }
                }
            }
            int local_routes_gpu = 0;
            for (int g = 0; g < ng; ++g) {
                const int le = gexp[g];
                const int c  = gcnt[g];
                CHECK_TRUE(le >= 0 && le < (ep_e - ep_s) && c >= 1 && c <= 16, "bad grp g=%d le=%d c=%d", g, le, c);
                for (int j = 0; j < c; ++j) {
                    const int sl = gslots[g * 16 + j];
                    CHECK_TRUE(sl >= 0 && sl < routes && ids[sl] == (le + ep_s), "bad slot sl=%d", sl);
                }
                local_routes_gpu += c;
            }
            CHECK_TRUE(local_routes_gpu == local_routes_ref, "EP route count %d vs %d", local_routes_gpu, local_routes_ref);

            cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_wts);
            cudaFree(d_gexp); cudaFree(d_gcnt); cudaFree(d_gslots); cudaFree(d_ng);
        }
    }
    printf("[PASS] test_router_topk_group_m16 (M=1,6,12 + EP sharding)\n");
}

/* ============================================================================
 * Test 2: Direct-Grid JANGT Gate+Up+SwiGLU & Down (normal + odd N=317 + Law-7!)
 * ============================================================================ */
static void test_jangt_v2_cpu_and_law7(int N, int K, int n_out, const char* tag) {
    constexpr int STEP_BITS = 8, SH1 = 2, SH2 = 4, SH3 = 6;
    constexpr uint32_t MULT = 590428815u;
    const int E = 4, topk = 2;
    const int W = ((K >> 3) * STEP_BITS + 31) / 32;
    const float inv_sd0 = 1.15f, inv_sd1 = 0.92f, mu0 = 0.05f, mu1 = -0.04f;
    const float b0 = -mu0 * inv_sd0, b1 = -mu1 * inv_sd1;
    const float lim = 10.0f;

    std::mt19937 rng(2602 + N + n_out);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);

    const int M_max = 12;
    std::vector<__nv_bfloat16> h_x(M_max * K);
    for (auto& v : h_x) v = __float2bfloat16(nd(rng));
    std::vector<float> h_su(K), h_gsc(E * N), h_usc(E * N);
    for (auto& v : h_su)  v = (nd(rng) >= 0.0f) ? 1.0f : -1.0f;
    for (auto& v : h_gsc) v = 0.08f + std::fabs(nd(rng)) * 0.05f;
    for (auto& v : h_usc) v = 0.08f + std::fabs(nd(rng)) * 0.05f;

    std::vector<uint32_t> h_gp(static_cast<size_t>(E) * N * W), h_up(static_cast<size_t>(E) * N * W);
    for (auto& w : h_gp) w = u32d(rng);
    for (auto& w : h_up) w = u32d(rng);

    std::vector<int32_t> h_goc(E * std::max(1, n_out), -1), h_uoc(E * std::max(1, n_out), -1);
    std::vector<__half> h_gwo(static_cast<size_t>(E) * N * std::max(1, n_out)), h_uwo(static_cast<size_t>(E) * N * std::max(1, n_out));
    if (n_out > 0) {
        for (int e = 0; e < E; ++e) {
            for (int oj = 0; oj < n_out; ++oj) {
                h_goc[e * n_out + oj] = (e * 17 + oj * 53) % K;
                h_uoc[e * n_out + oj] = h_goc[e * n_out + oj];
            }
        }
        for (auto& v : h_gwo) v = __float2half(nd(rng) * 0.25f);
        for (auto& v : h_uwo) v = __float2half(nd(rng) * 0.25f);
    }

    auto run_for_M = [&](int M, bool force_m1_only) -> std::vector<uint16_t> {
        const int routes = M * topk;
        std::vector<int32_t> h_ids(routes);
        for (int m = 0; m < M; ++m) { h_ids[m * topk + 0] = 0; h_ids[m * topk + 1] = 1; }

        __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr;
        __half2 *d_xh2 = nullptr;
        float *d_su = nullptr, *d_xsc = nullptr, *d_xb = nullptr, *d_gsc = nullptr, *d_usc = nullptr;
        float *d_xog = nullptr, *d_xou = nullptr;
        uint32_t *d_gp = nullptr, *d_up = nullptr;
        int32_t *d_ids = nullptr, *d_gexp = nullptr, *d_gcnt = nullptr, *d_gslots = nullptr, *d_ng = nullptr;
        int32_t *d_goc = nullptr, *d_uoc = nullptr;
        __half *d_gwo = nullptr, *d_uwo = nullptr;

        CHECK_CUDA(cudaMalloc(&d_x,     M * K * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_mid,   routes * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_xh2,   routes * (K / 2) * sizeof(__half2)));
        CHECK_CUDA(cudaMalloc(&d_su,    K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xsc,   routes * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xb,    routes * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xog,   routes * 4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xou,   routes * 4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_gp,    h_gp.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_up,    h_up.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_gsc,   h_gsc.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_usc,   h_usc.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ids,   routes * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_gexp,  routes * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_gcnt,  routes * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_gslots,routes * 16 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ng,    sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_goc,   h_goc.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_uoc,   h_uoc.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_gwo,   h_gwo.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_uwo,   h_uwo.size() * sizeof(__half)));

        CHECK_CUDA(cudaMemcpy(d_x,   h_x.data(),   M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_su,  h_su.data(),  K * sizeof(float),             cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gp,  h_gp.data(),  h_gp.size() * sizeof(uint32_t),cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up,  h_up.data(),  h_up.size() * sizeof(uint32_t),cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gsc, h_gsc.data(), h_gsc.size() * sizeof(float),  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_usc, h_usc.data(), h_usc.size() * sizeof(float),  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), routes * sizeof(int32_t),      cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_goc, h_goc.data(), h_goc.size() * sizeof(int32_t),cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_uoc, h_uoc.data(), h_uoc.size() * sizeof(int32_t),cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gwo, h_gwo.data(), h_gwo.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_uwo, h_uwo.data(), h_uwo.size() * sizeof(__half), cudaMemcpyHostToDevice));

        k_ds41_moe_group_m16<<<1, 256>>>(d_ids, d_gexp, d_gcnt, d_gslots, d_ng, nullptr, routes, 0, E);
        const bool per_rt = (n_out > 0);
        const int x_rows  = per_rt ? routes : M;
        const bool pre_o  = (n_out >= 1 && n_out <= 4);
        k_ds41_jangt_prep_x_fp16<8, 5><<<x_rows, 256>>>(
            d_x, d_su, nullptr, n_out > 0 ? d_goc : nullptr, pre_o ? d_uoc : nullptr,
            d_ids, d_xh2, d_xsc, d_xb, pre_o ? d_xog : nullptr, pre_o ? d_xou : nullptr,
            inv_sd0, inv_sd1, b0, b1, K, x_rows, topk, n_out, 0, E, per_rt, false);

        const dim3 grid((N + 3) / 4, routes);
        if (n_out > 0) {
            if (force_m1_only) {
                k_ds41_jangt_pair_swiglu_grouped_v2<STEP_BITS, SH1, SH2, SH3, MULT, true, true><<<grid, 64>>>(
                    d_xh2, d_xsc, d_xb, d_x, pre_o ? d_xog : nullptr, pre_o ? d_xou : nullptr,
                    d_gexp, d_gcnt, d_gslots, d_ng, d_gp, d_gsc, d_goc, d_gwo, d_up, d_usc, d_uoc, d_uwo,
                    d_mid, N, K, W, topk, n_out, lim, per_rt);
            } else {
                k_ds41_jangt_pair_swiglu_grouped_v2<STEP_BITS, SH1, SH2, SH3, MULT, true, false><<<grid, 64>>>(
                    d_xh2, d_xsc, d_xb, d_x, pre_o ? d_xog : nullptr, pre_o ? d_xou : nullptr,
                    d_gexp, d_gcnt, d_gslots, d_ng, d_gp, d_gsc, d_goc, d_gwo, d_up, d_usc, d_uoc, d_uwo,
                    d_mid, N, K, W, topk, n_out, lim, per_rt);
            }
        } else {
            if (force_m1_only) {
                k_ds41_jangt_pair_swiglu_grouped_v2<STEP_BITS, SH1, SH2, SH3, MULT, false, true><<<grid, 64>>>(
                    d_xh2, d_xsc, d_xb, d_x, nullptr, nullptr,
                    d_gexp, d_gcnt, d_gslots, d_ng, d_gp, d_gsc, nullptr, nullptr, d_up, d_usc, nullptr, nullptr,
                    d_mid, N, K, W, topk, 0, lim, per_rt);
            } else {
                k_ds41_jangt_pair_swiglu_grouped_v2<STEP_BITS, SH1, SH2, SH3, MULT, false, false><<<grid, 64>>>(
                    d_xh2, d_xsc, d_xb, d_x, nullptr, nullptr,
                    d_gexp, d_gcnt, d_gslots, d_ng, d_gp, d_gsc, nullptr, nullptr, d_up, d_usc, nullptr, nullptr,
                    d_mid, N, K, W, topk, 0, lim, per_rt);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> out(routes * N);
        CHECK_CUDA(cudaMemcpy(out.data(), d_mid, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        cudaFree(d_x); cudaFree(d_mid); cudaFree(d_xh2); cudaFree(d_su); cudaFree(d_xsc); cudaFree(d_xb);
        cudaFree(d_xog); cudaFree(d_xou); cudaFree(d_gp); cudaFree(d_up); cudaFree(d_gsc); cudaFree(d_usc);
        cudaFree(d_ids); cudaFree(d_gexp); cudaFree(d_gcnt); cudaFree(d_gslots); cudaFree(d_ng);
        cudaFree(d_goc); cudaFree(d_uoc); cudaFree(d_gwo); cudaFree(d_uwo);
        return out;
    };

    const auto out_m1  = run_for_M(1,  true);
    const auto out_m6  = run_for_M(6,  false);
    const auto out_m12 = run_for_M(12, false);

    /* Strict Law-7 0-ULP: slot 0 and 1 of M=1 must be bit-for-bit identical to M=6 and M=12! */
    int diffs_m6 = 0, diffs_m12 = 0;
    for (int i = 0; i < topk * N; ++i) {
        if (out_m1[i] != out_m6[i])  ++diffs_m6;
        if (out_m1[i] != out_m12[i]) ++diffs_m12;
    }
    CHECK_TRUE(diffs_m6 == 0 && diffs_m12 == 0,
               "JANGT pair %s Law-7 0-ULP failed: diffs_m6=%d diffs_m12=%d", tag, diffs_m6, diffs_m12);

    /* CPU FP64 exact check on token 0, expert 0 */
    std::vector<double> xrot(K);
    for (int k = 0; k < K; ++k) {
        double s = static_cast<double>(h_su[k]);
        for (int oj = 0; oj < n_out; ++oj) if (h_goc[oj] == k) s = 0.0;
        xrot[k] = static_cast<double>(__bfloat162float(h_x[k])) * s;
    }
    for (int blk = 0; blk < K; blk += 128) cpu_fwht_f64(xrot.data() + blk, 128);

    double max_rel = 0.0;
    for (int r = 0; r < N; ++r) {
        double dg = 0.0, du = 0.0;
        for (int g8 = 0; g8 < (K >> 3); ++g8) {
            const int bit = g8 * STEP_BITS;
            const int wi  = bit >> 5;
            const int sh  = bit & 31;
            auto get_b = [&](const std::vector<uint32_t>& pk) -> uint32_t {
                const size_t base = static_cast<size_t>(r) * W;
                const uint32_t w0 = pk[base + wi];
                const uint32_t w1 = (wi + 1 < W) ? pk[base + wi + 1] : 0u;
                return (sh == 0) ? w0 : ((w0 >> sh) | (w1 << (32 - sh)));
            };
            const uint32_t gb = get_b(h_gp), ub = get_b(h_up);
            const int shs[4] = {0, SH1, SH2, SH3};
            for (int p = 0; p < 4; ++p) {
                const double g0 = (cpu_trellis_raw_lo((gb >> shs[p]) & 0xFFFu, MULT) - mu0) * inv_sd0;
                const double g1 = (cpu_trellis_raw_hi((gb >> shs[p]) & 0xFFFu, MULT) - mu1) * inv_sd1;
                const double u0 = (cpu_trellis_raw_lo((ub >> shs[p]) & 0xFFFu, MULT) - mu0) * inv_sd0;
                const double u1 = (cpu_trellis_raw_hi((ub >> shs[p]) & 0xFFFu, MULT) - mu1) * inv_sd1;
                dg += g0 * xrot[g8 * 8 + p * 2 + 0] + g1 * xrot[g8 * 8 + p * 2 + 1];
                du += u0 * xrot[g8 * 8 + p * 2 + 0] + u1 * xrot[g8 * 8 + p * 2 + 1];
            }
        }
        dg *= static_cast<double>(h_gsc[r]);
        du *= static_cast<double>(h_usc[r]);
        for (int oj = 0; oj < n_out; ++oj) {
            const int c = h_goc[oj];
            const double xv = static_cast<double>(__bfloat162float(h_x[c]));
            dg += xv * static_cast<double>(__half2float(h_gwo[r * n_out + oj]));
            du += xv * static_cast<double>(__half2float(h_uwo[r * n_out + oj]));
        }
        const double ref = cpu_swiglu_clamp(dg, du, lim);
        const __nv_bfloat16 bv = *reinterpret_cast<const __nv_bfloat16*>(&out_m1[r]);
        max_rel = std::max(max_rel, std::fabs(static_cast<double>(__bfloat162float(bv)) - ref) / std::max(1.0, std::fabs(ref)));
    }
    CHECK_TRUE(max_rel < 0.02, "JANGT pair %s CPU FP64 max_rel=%.5f", tag, max_rel);
    printf("[PASS] test_jangt_v2_%s (N=%d K=%d O=%d max_rel=%.5f Law7 M1==M6==M12 0-ULP)\n", tag, N, K, n_out, max_rel);
}

/* ============================================================================
 * Test 3: Direct-Grid JANGH2 (2b/3b/4b) Down (normal + odd N=137 + Law-7!)
 * ============================================================================ */
template <int BITS>
static void test_jangh_v2_cpu_and_law7(int N, int K, const char* tag) {
    const int E = 4, topk = 2;
    const int row_words = (K >> 5) * BITS;
    std::mt19937 rng(2610 + BITS * 100 + N);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);

    const int M_max = 12;
    std::vector<__nv_bfloat16> h_mid(M_max * topk * K);
    for (auto& v : h_mid) v = __float2bfloat16(nd(rng));
    std::vector<uint32_t> h_pk(static_cast<size_t>(E) * N * row_words);
    for (auto& w : h_pk) w = u32d(rng);
    std::vector<__half> h_sc(E * N);
    for (auto& s : h_sc) s = __float2half(0.05f + std::fabs(nd(rng)) * 0.04f);

    auto run_for_M = [&](int M, bool m1_only) -> std::vector<uint16_t> {
        const int routes = M * topk;
        std::vector<int32_t> h_ids(routes);
        for (int m = 0; m < M; ++m) { h_ids[m * topk + 0] = 0; h_ids[m * topk + 1] = 1; }

        __nv_bfloat16 *d_mid = nullptr, *d_out = nullptr;
        __half2 *d_mh2 = nullptr;
        float *d_msc = nullptr;
        uint32_t *d_pk = nullptr;
        __half *d_sc = nullptr;
        int32_t *d_ids = nullptr, *d_gexp = nullptr, *d_gcnt = nullptr, *d_gslots = nullptr, *d_ng = nullptr;

        CHECK_CUDA(cudaMalloc(&d_mid,   routes * K * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out,   routes * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_mh2,   routes * (K / 2) * sizeof(__half2)));
        CHECK_CUDA(cudaMalloc(&d_msc,   routes * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pk,    h_pk.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_sc,    h_sc.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_ids,   routes * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_gexp,  routes * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_gcnt,  routes * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_gslots,routes * 16 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ng,    sizeof(int32_t)));

        CHECK_CUDA(cudaMemcpy(d_mid, h_mid.data(), routes * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pk,  h_pk.data(),  h_pk.size() * sizeof(uint32_t),    cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sc,  h_sc.data(),  h_sc.size() * sizeof(__half),      cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), routes * sizeof(int32_t),          cudaMemcpyHostToDevice));

        k_ds41_moe_group_m16<<<1, 256>>>(d_ids, d_gexp, d_gcnt, d_gslots, d_ng, nullptr, routes, 0, E);
        k_ds41_jangh_prep_x_fp16<8><<<routes, 288>>>(d_mid, d_ids, d_mh2, d_msc, K, routes, 0, E);
        const dim3 grid((N + 15) / 16, routes);
        if (m1_only) {
            k_ds41_jangh_down_grouped_v2<BITS, true><<<grid, 64>>>(
                d_mh2, d_msc, d_gexp, d_gcnt, d_gslots, d_ng, d_pk, d_sc, d_out, N, K);
        } else {
            k_ds41_jangh_down_grouped_v2<BITS, false><<<grid, 64>>>(
                d_mh2, d_msc, d_gexp, d_gcnt, d_gslots, d_ng, d_pk, d_sc, d_out, N, K);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> out(routes * N);
        CHECK_CUDA(cudaMemcpy(out.data(), d_out, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        cudaFree(d_mid); cudaFree(d_out); cudaFree(d_mh2); cudaFree(d_msc);
        cudaFree(d_pk); cudaFree(d_sc); cudaFree(d_ids); cudaFree(d_gexp); cudaFree(d_gcnt); cudaFree(d_gslots); cudaFree(d_ng);
        return out;
    };

    const auto out_m1  = run_for_M(1,  true);
    const auto out_m6  = run_for_M(6,  false);
    const auto out_m12 = run_for_M(12, false);

    int d6 = 0, d12 = 0;
    for (int i = 0; i < topk * N; ++i) {
        if (out_m1[i] != out_m6[i])  ++d6;
        if (out_m1[i] != out_m12[i]) ++d12;
    }
    CHECK_TRUE(d6 == 0 && d12 == 0, "JANGH%d %s Law-7 failed: d6=%d d12=%d", BITS, tag, d6, d12);

    std::vector<double> xrot(K);
    for (int k = 0; k < K; ++k) xrot[k] = static_cast<double>(__bfloat162float(h_mid[k]));
    for (int blk = 0; blk < K; blk += 32) cpu_fwht_f64(xrot.data() + blk, 32);

    const uint32_t mask = (1u << BITS) - 1u;
    double max_err = 0.0;
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        const size_t base = static_cast<size_t>(r) * row_words;
        for (int pc = 0; pc < (K >> 5); ++pc) {
            for (int e = 0; e < 32; ++e) {
                const int bit = e * BITS;
                const int wi  = pc * BITS + (bit >> 5);
                const int sh  = bit & 31;
                uint32_t q = h_pk[base + wi] >> sh;
                if (sh + BITS > 32) q |= h_pk[base + wi + 1] << (32 - sh);
                acc += cpu_jangh_level(BITS, q & mask) * xrot[pc * 32 + e];
            }
        }
        acc *= static_cast<double>(__half2float(h_sc[r]));
        const __nv_bfloat16 bv = *reinterpret_cast<const __nv_bfloat16*>(&out_m1[r]);
        max_err = std::max(max_err, std::fabs(static_cast<double>(__bfloat162float(bv)) - acc));
    }
    CHECK_TRUE(max_err < 0.05, "JANGH%d %s CPU FP64 max_err=%.5f", BITS, tag, max_err);
    printf("[PASS] test_jangh_v2_b%d_%s (N=%d K=%d max_err=%.5f Law7 M1==M6==M12 0-ULP)\n", BITS, tag, N, K, max_err);
}

/* ============================================================================
 * Test 4: Ds41Proxy2LmHead + Affine6-g64 Exact Argmax (Odd V=4097, M=1,6,12)
 * ============================================================================ */
static void test_proxy2_and_affine6_lmhead() {
    const uint32_t V = 4097u, K = 1024u, gs = 64u, bits = 6u;
    const uint32_t wpr = (K * bits) / 32u;
    const uint32_t gpr = K / gs;
    std::mt19937 rng(2620);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<uint32_t> h_w(static_cast<size_t>(V) * wpr, 0u);
    std::vector<__nv_bfloat16> h_s(static_cast<size_t>(V) * gpr), h_b(static_cast<size_t>(V) * gpr);
    for (uint32_t r = 0; r < V; ++r) {
        for (uint32_t g = 0; g < gpr; ++g) {
            const float sc = 0.015f + std::fabs(nd(rng)) * 0.02f;
            const float bi = -31.5f * sc + nd(rng) * 0.02f;
            h_s[r * gpr + g] = __float2bfloat16(sc);
            h_b[r * gpr + g] = __float2bfloat16(bi);
        }
        for (uint32_t c = 0; c < K; ++c) {
            const uint32_t q = static_cast<uint32_t>(rng() & 63u);
            const uint32_t bit = c * 6u;
            const uint32_t wi  = bit >> 5u;
            const uint32_t sh  = bit & 31u;
            h_w[r * wpr + wi] |= (q << sh);
            if (sh + 6u > 32u) h_w[r * wpr + wi + 1u] |= (q >> (32u - sh));
        }
    }

    const int M_max = 12;
    std::vector<float> h_x(M_max * K);
    std::vector<int32_t> ref_argmax(M_max, 0);
    for (int m = 0; m < M_max; ++m) {
        /* Construct x aligned with a distinct spiked row + noise so realistic logit gap exists */
        const uint32_t spike = (m * 317u + 137u) % V;
        for (uint32_t c = 0; c < K; ++c) {
            const uint32_t bit = c * 6u, wi = bit >> 5u, sh = bit & 31u;
            uint32_t q = h_w[spike * wpr + wi] >> sh;
            if (sh + 6u > 32u) q |= h_w[spike * wpr + wi + 1u] << (32u - sh);
            const float sc = __bfloat162float(h_s[spike * gpr + (c / gs)]);
            const float bi = __bfloat162float(h_b[spike * gpr + (c / gs)]);
            const float wv = static_cast<float>(q & 63u) * sc + bi;
            h_x[m * K + c] = wv * 0.8f + nd(rng) * 0.5f;
        }
        double best_v = -1e30;
        int32_t best_i = -1;
        for (uint32_t r = 0; r < V; ++r) {
            double dot = 0.0;
            for (uint32_t c = 0; c < K; ++c) {
                const uint32_t bit = c * 6u, wi = bit >> 5u, sh = bit & 31u;
                uint32_t q = h_w[r * wpr + wi] >> sh;
                if (sh + 6u > 32u) q |= h_w[r * wpr + wi + 1u] << (32u - sh);
                const double sc = static_cast<double>(__bfloat162float(h_s[r * gpr + (c / gs)]));
                const double bi = static_cast<double>(__bfloat162float(h_b[r * gpr + (c / gs)]));
                dot += (static_cast<double>(q & 63u) * sc + bi) * static_cast<double>(h_x[m * K + c]);
            }
            if (best_i < 0 || dot > best_v) { best_v = dot; best_i = static_cast<int32_t>(r); }
        }
        ref_argmax[m] = best_i;
    }

    uint32_t *d_w = nullptr;
    __nv_bfloat16 *d_s = nullptr, *d_b = nullptr;
    float *d_x = nullptr, *d_bv = nullptr;
    int32_t *d_arg = nullptr, *d_bid = nullptr;
    const uint32_t n_blks = (V + 3u) / 4u;
    CHECK_CUDA(cudaMalloc(&d_w,   h_w.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_s,   h_s.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_b,   h_b.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_x,   h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_arg, M_max * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bv,  M_max * n_blks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bid, M_max * n_blks * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    Ds41Proxy2LmHead p2{};
    CHECK_CUDA(p2.build(DS41_PROXY2_AFFINE, d_w, d_s, d_b, V, K, bits, gs, wpr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> p2_m1(1), p2_m6(6), p2_m12(12);
    CHECK_CUDA(p2.run_argmax(d_x, 1u,  d_arg, nullptr, 0u, 1u));
    CHECK_CUDA(cudaMemcpy(p2_m1.data(),  d_arg, 1 * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CHECK_CUDA(p2.run_argmax(d_x, 6u,  d_arg, nullptr, 0u, 1u));
    CHECK_CUDA(cudaMemcpy(p2_m6.data(),  d_arg, 6 * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CHECK_CUDA(p2.run_argmax(d_x, 12u, d_arg, nullptr, 0u, 1u));
    CHECK_CUDA(cudaMemcpy(p2_m12.data(), d_arg, 12 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(p2_m1[0] == ref_argmax[0] && p2_m1[0] == p2_m6[0] && p2_m1[0] == p2_m12[0],
               "proxy2 M1/M6/M12 mismatch: %d %d %d ref=%d", p2_m1[0], p2_m6[0], p2_m12[0], ref_argmax[0]);
    for (int m = 0; m < 12; ++m) {
        CHECK_TRUE(p2_m12[m] == ref_argmax[m], "proxy2 m=%d got=%d ref=%d", m, p2_m12[m], ref_argmax[m]);
        if (m < 6) CHECK_TRUE(p2_m6[m] == p2_m12[m], "proxy2 M6!=M12 at m=%d", m);
    }

    /* Full exact LDG.128 Affine-6 argmax for M=1, 6, 12 */
    std::vector<int32_t> a6_m1(1), a6_m12(12);
    k_ds41_affine6_g64_lmhead_argmax_p1<1><<<n_blks, 128>>>(d_w, d_s, d_b, d_x, d_bv, d_bid, 1, V, K, wpr);
    k_ds41_lmhead_blk_reduce<<<1, 256>>>(d_bv, d_bid, d_arg, nullptr, 0u, 1u, 1u, n_blks);
    CHECK_CUDA(cudaMemcpy(a6_m1.data(), d_arg, sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (uint32_t m0 = 0; m0 < 12; m0 += 8) {
        const uint32_t mc = std::min<uint32_t>(8u, 12u - m0);
        k_ds41_affine6_g64_lmhead_argmax_p1<8><<<n_blks, 128>>>(
            d_w, d_s, d_b, d_x + static_cast<size_t>(m0) * K,
            d_bv + static_cast<size_t>(m0) * n_blks, d_bid + static_cast<size_t>(m0) * n_blks,
            mc, V, K, wpr);
    }
    k_ds41_lmhead_blk_reduce<<<12, 256>>>(d_bv, d_bid, d_arg, nullptr, 0u, 1u, 12u, n_blks);
    CHECK_CUDA(cudaMemcpy(a6_m12.data(), d_arg, 12 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(a6_m1[0] == ref_argmax[0] && a6_m1[0] == a6_m12[0], "aff6 M1!=M12");
    for (int m = 0; m < 12; ++m) CHECK_TRUE(a6_m12[m] == ref_argmax[m], "aff6 m=%d got=%d ref=%d", m, a6_m12[m], ref_argmax[m]);

    p2.destroy();
    cudaFree(d_w); cudaFree(d_s); cudaFree(d_b); cudaFree(d_x); cudaFree(d_arg); cudaFree(d_bv); cudaFree(d_bid);
    printf("[PASS] test_proxy2_and_affine6_lmhead (odd V=%u K=%u 12/12 exact + Law7 M1==M6==M12 0-ULP)\n", V, K);
}

/* ============================================================================
 * Test 5: Batched mHC Split-K (odd D_flat=317 + DS4.1 20480 + Law-7 M1==M6==M12)
 * ============================================================================ */
static void test_mhc_fn_batched(int D_flat) {
    const int KS = 4, M_max = 12;
    std::mt19937 rng(2630 + D_flat);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<__nv_bfloat16> h_h4(M_max * D_flat), h_fn(24 * D_flat);
    for (auto& v : h_h4) v = __float2bfloat16(nd(rng));
    for (auto& v : h_fn) v = __float2bfloat16(nd(rng));

    __nv_bfloat16 *d_h4 = nullptr, *d_fn = nullptr;
    float *d_dot = nullptr, *d_sq = nullptr;
    CHECK_CUDA(cudaMalloc(&d_h4,  h_h4.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_fn,  h_fn.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_dot, M_max * 24 * KS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sq,  M_max * KS * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_h4, h_h4.data(), h_h4.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<float> dot_m1(24 * KS), sq_m1(KS), dot_m12(M_max * 24 * KS), sq_m12(M_max * KS);
    k_ds41_mhc_fn_bf16_splitk_batched<1><<<dim3(24, KS), 256>>>(d_h4, d_fn, d_dot, d_sq, 1, D_flat, KS);
    CHECK_CUDA(cudaMemcpy(dot_m1.data(), d_dot, 24 * KS * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sq_m1.data(),  d_sq,  KS * sizeof(float),      cudaMemcpyDeviceToHost));

    for (int m0 = 0; m0 < M_max; m0 += 8) {
        const int mc = std::min(8, M_max - m0);
        k_ds41_mhc_fn_bf16_splitk_batched<8><<<dim3(24, KS), 256>>>(
            d_h4 + static_cast<size_t>(m0) * D_flat, d_fn,
            d_dot + static_cast<size_t>(m0) * 24 * KS,
            d_sq  + static_cast<size_t>(m0) * KS, mc, D_flat, KS);
    }
    CHECK_CUDA(cudaMemcpy(dot_m12.data(), d_dot, dot_m12.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sq_m12.data(),  d_sq,  sq_m12.size() * sizeof(float),  cudaMemcpyDeviceToHost));

    /* Exact 0-ULP M=1 == M=12 */
    CHECK_TRUE(std::memcmp(dot_m1.data(), dot_m12.data(), dot_m1.size() * sizeof(float)) == 0 &&
               std::memcmp(sq_m1.data(),  sq_m12.data(),  sq_m1.size() * sizeof(float)) == 0,
               "mhc_fn_batched D=%d Law-7 0-ULP mismatch", D_flat);

    /* CPU FP64 check */
    double max_rel = 0.0;
    for (int m = 0; m < M_max; ++m) {
        double sq_ref = 0.0, sq_gpu = 0.0;
        for (int k = 0; k < D_flat; ++k) {
            const double x = static_cast<double>(__bfloat162float(h_h4[m * D_flat + k]));
            sq_ref += x * x;
        }
        for (int ks = 0; ks < KS; ++ks) sq_gpu += sq_m12[m * KS + ks];
        max_rel = std::max(max_rel, std::fabs(sq_gpu - sq_ref) / std::max(1.0, std::fabs(sq_ref)));
        for (int r = 0; r < 24; ++r) {
            double dot_ref = 0.0, dot_gpu = 0.0;
            for (int k = 0; k < D_flat; ++k) {
                dot_ref += static_cast<double>(__bfloat162float(h_h4[m * D_flat + k])) *
                           static_cast<double>(__bfloat162float(h_fn[r * D_flat + k]));
            }
            for (int ks = 0; ks < KS; ++ks) dot_gpu += dot_m12[(m * 24 + r) * KS + ks];
            max_rel = std::max(max_rel, std::fabs(dot_gpu - dot_ref) / std::max(1.0, std::fabs(dot_ref)));
        }
    }
    CHECK_TRUE(max_rel < 1e-4, "mhc_fn_batched D=%d max_rel=%.6f", D_flat, max_rel);
    cudaFree(d_h4); cudaFree(d_fn); cudaFree(d_dot); cudaFree(d_sq);
    printf("[PASS] test_mhc_fn_batched (D_flat=%d max_rel=%.2e Law7 M1==M12 0-ULP)\n", D_flat, max_rel);
}

/* ============================================================================
 * Test 6: Chunked MXFP8 & W4 Stream GEMV + RoPE (M=1 vs M=6 vs M=12 0-ULP!)
 * ============================================================================ */
static void test_mxfp8_and_w4_rope_m12_law7() {
    const int N = 1024, K = 1280, hd = 512, M_max = 12, start_pos = 137;
    std::mt19937 rng(2640);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<__nv_bfloat16> h_x(M_max * K);
    for (auto& v : h_x) v = __float2bfloat16(nd(rng));
    std::vector<uint8_t> h_w(N * K), h_s(N * (K / 32));
    for (auto& b : h_w) b = static_cast<uint8_t>(rng() & 0x7Eu);
    for (auto& b : h_s) b = static_cast<uint8_t>(124 + (rng() % 6));
    std::vector<float> h_invf(32);
    for (int i = 0; i < 32; ++i) h_invf[i] = 1.0f / std::pow(10000.0f, (2.0f * i) / 64.0f);

    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    uint8_t *d_w = nullptr, *d_s = nullptr, *d_w4s = nullptr;
    uint32_t *d_w4 = nullptr;
    float *d_invf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,    h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y,    M_max * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_w,    h_w.size()));
    CHECK_CUDA(cudaMalloc(&d_s,    h_s.size()));
    CHECK_CUDA(cudaMalloc(&d_w4,   (N * K / 8) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_w4s,  h_s.size()));
    CHECK_CUDA(cudaMalloc(&d_invf, 32 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x,    h_x.data(),    h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w,    h_w.data(),    h_w.size(),                         cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s,    h_s.data(),    h_s.size(),                         cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_invf, h_invf.data(), 32 * sizeof(float),                 cudaMemcpyHostToDevice));
    k_ds41_dense_w4_build<<<N, 256>>>(d_w, d_s, d_w4, d_w4s, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    Ds41GraphStepMeta h_meta{};
    h_meta.start_pos = start_pos;
    Ds41GraphStepMeta* d_meta = nullptr;
    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(Ds41GraphStepMeta)));
    CHECK_CUDA(cudaMemcpy(d_meta, &h_meta, sizeof(Ds41GraphStepMeta), cudaMemcpyHostToDevice));

    for (int use_w4 = 0; use_w4 <= 1; ++use_w4) {
        const uint8_t* wp = use_w4 ? reinterpret_cast<const uint8_t*>(d_w4) : d_w;
        const uint8_t* sp = use_w4 ? d_w4s : d_s;
        std::vector<uint16_t> ref_m1_all(M_max * N), out_m12(M_max * N);

        /* Run M=1 independently for every token m=0..11 */
        for (int m = 0; m < M_max; ++m) {
            if (use_w4) {
                k_ds41_mxfp8_stream_gemv_bf16<1, true, false, true><<<(N + 3) / 4, 128>>>(
                    d_x + m * K, wp, sp, nullptr, d_y + m * N, d_invf, nullptr, start_pos + m, hd, 1, N, K, 1);
            } else {
                k_ds41_mxfp8_stream_gemv_bf16<1, true, false, false><<<(N + 3) / 4, 128>>>(
                    d_x + m * K, wp, sp, nullptr, d_y + m * N, d_invf, nullptr, start_pos + m, hd, 1, N, K, 1);
            }
        }
        CHECK_CUDA(cudaMemcpy(ref_m1_all.data(), d_y, M_max * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        /* Run chunked M=12 both ungraphed (meta=nullptr, start_pos+m0) and graphed (meta=d_meta, m0) */
        for (int use_meta = 0; use_meta <= 1; ++use_meta) {
            for (int m0 = 0; m0 < M_max; m0 += 8) {
                const int mc = std::min(8, M_max - m0);
                const Ds41GraphStepMeta* mp = use_meta ? d_meta : nullptr;
                const int sp_arg = use_meta ? m0 : (start_pos + m0);
                if (use_w4) {
                    k_ds41_mxfp8_stream_gemv_bf16<8, true, false, true><<<(N + 3) / 4, 128>>>(
                        d_x + m0 * K, wp, sp, nullptr, d_y + m0 * N, d_invf, mp, sp_arg, hd, mc, N, K, 1);
                } else {
                    k_ds41_mxfp8_stream_gemv_bf16<8, true, false, false><<<(N + 3) / 4, 128>>>(
                        d_x + m0 * K, wp, sp, nullptr, d_y + m0 * N, d_invf, mp, sp_arg, hd, mc, N, K, 1);
                }
            }
            CHECK_CUDA(cudaMemcpy(out_m12.data(), d_y, M_max * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            int diffs = 0;
            for (int i = 0; i < M_max * N; ++i) if (ref_m1_all[i] != out_m12[i]) ++diffs;
            CHECK_TRUE(diffs == 0, "mxfp8_stream_gemv W4=%d meta=%d M1 vs chunked M12 diffs=%d", use_w4, use_meta, diffs);
        }
    }

    cudaFree(d_meta);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_w); cudaFree(d_s); cudaFree(d_w4); cudaFree(d_w4s); cudaFree(d_invf);
    printf("[PASS] test_mxfp8_and_w4_rope_m12_law7 (MXFP8 + W4 RoPE M=1..12 0-ULP)\n");
}

/* ============================================================================
 * 7. JANGT Prefill FP4 Prep + TC (`per_sorted_route=false` & `true`, odd M=17)
 * ============================================================================ */
static void test_jangt_pf_fp4_tc_odd_m17() {
    const int E = 4, N = 256, K = 512, M = 17, topk = 6, routes = M * topk;
    const int W = (K / 8) * 8 / 32;
    std::mt19937 rng(2650);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<__nv_bfloat16> h_x(M * K);
    for (auto& v : h_x) v = __float2bfloat16(nd(rng));
    std::vector<float> h_su(K, 1.0f);
    for (int i = 0; i < K; ++i) h_su[i] = (rng() & 1u) ? 1.0f : -1.0f;
    std::vector<uint32_t> h_g(E * N * W), h_u(E * N * W);
    for (auto& v : h_g) v = rng();
    for (auto& v : h_u) v = rng();
    std::vector<float> h_gs(E * N, 0.05f), h_us(E * N, 0.05f);
    std::vector<int32_t> h_tids(routes);
    for (int r = 0; r < routes; ++r) h_tids[r] = r % E;

    __nv_bfloat16 *d_x = nullptr, *d_mid4 = nullptr, *d_mid8 = nullptr;
    float *d_su = nullptr, *d_gs = nullptr, *d_us = nullptr, *d_xsc_f = nullptr;
    uint32_t *d_g = nullptr, *d_u = nullptr;
    int32_t *d_tids = nullptr, *d_offs = nullptr, *d_sslots = nullptr, *d_inv = nullptr;
    int32_t *d_tmeta = nullptr, *d_ntiles = nullptr, *d_tctr = nullptr;
    uint8_t *d_xfp4 = nullptr, *d_xfp8 = nullptr, *d_xsc_u8 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,      M * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_mid4,   routes * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_mid8,   routes * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_su,     K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_g,      h_g.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_u,      h_u.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_gs,     h_gs.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_us,     h_us.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tids,   routes * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_offs,   (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sslots, routes * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_inv,    routes * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tmeta,  4096 * 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ntiles, 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tctr,   16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_xfp4,   routes * (K / 2)));
    CHECK_CUDA(cudaMalloc(&d_xfp8,   routes * K));
    CHECK_CUDA(cudaMalloc(&d_xsc_u8, routes * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_xsc_f,  routes * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x,    h_x.data(),    M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_su,   h_su.data(),   K * sizeof(float),             cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_g,    h_g.data(),    h_g.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_u,    h_u.data(),    h_u.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gs,   h_gs.data(),   h_gs.size() * sizeof(float),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_us,   h_us.data(),   h_us.size() * sizeof(float),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tids, h_tids.data(), routes * sizeof(int32_t),      cudaMemcpyHostToDevice));

    const int nb0 = (N + 63) / 64, nb1 = (N + 127) / 128;
    for (int per_rt = 0; per_rt <= 1; ++per_rt) {
        const bool pr = (per_rt != 0);
        const int prep_rows = pr ? routes : M;
        CHECK_CUDA(cudaMemset(d_mid4, 0, routes * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_mid8, 0, routes * N * sizeof(__nv_bfloat16)));

        k_ds41_pf_sort_and_tile_b3<<<1, 256>>>(d_tids, d_offs, d_sslots, d_inv, d_tmeta, d_ntiles, d_tctr, routes, 0, E, nb0, nb1, nb0);
        k_ds41_pf_prep_jangt_fp4<<<(static_cast<size_t>(prep_rows) * (K >> 7) + 7) / 8, 256>>>(
            d_x, d_su, nullptr, nullptr, pr ? d_tids : nullptr, pr ? d_sslots : nullptr, pr ? d_ntiles : nullptr,
            d_xfp4, d_xsc_u8, K, prep_rows, 0, topk, 0, pr, false);
        k_ds41_jangt_pf_fp4_tc<8, 2, 4, 6, 590428815u, true, 32, 64><<<64, 256>>>(
            d_xfp4, d_xsc_u8, d_x, d_sslots, d_tmeta, d_ntiles, d_tctr,
            d_g, d_gs, nullptr, nullptr, d_u, d_us, nullptr, nullptr, d_mid4,
            1.0f, 1.0f, 0.0f, 0.0f, N, K, W, topk, 0, 10.0f, pr, 0);

        k_ds41_pf_sort_and_tile_b2<<<1, 256>>>(d_tids, d_offs, d_sslots, d_inv, d_tmeta, d_ntiles, d_tctr, routes, 0, E, nb0, nb1);
        k_ds41_pf_prep_jangt_fp8<<<prep_rows, 256>>>(
            d_x, d_su, nullptr, nullptr, pr ? d_tids : nullptr, pr ? d_sslots : nullptr, pr ? d_ntiles : nullptr,
            d_xfp8, d_xsc_f, K, prep_rows, 0, topk, 0, pr, false);
        k_ds41_jangt_pf_e4m3_tc<8, 2, 4, 6, 590428815u, true, 32, 64><<<64, 256>>>(
            d_xfp8, d_xsc_f, d_x, d_sslots, d_tmeta, d_ntiles, d_tctr,
            d_g, d_gs, nullptr, nullptr, d_u, d_us, nullptr, nullptr, d_mid8,
            1.0f, 1.0f, 0.0f, 0.0f, N, K, W, topk, 0, 10.0f, pr, 0);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h4(routes * N), h8(routes * N);
        CHECK_CUDA(cudaMemcpy(h4.data(), d_mid4, routes * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h8.data(), d_mid8, routes * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double num = 0.0, den = 0.0;
        for (int i = 0; i < routes * N; ++i) {
            const double a = __bfloat162float(h4[i]), b = __bfloat162float(h8[i]);
            num += (a - b) * (a - b); den += b * b;
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        CHECK_TRUE(rel_l2 < 0.30, "jangt_pf_fp4_tc per_rt=%d rel_l2=%.5f >= 0.30", per_rt, rel_l2);
    }

    cudaFree(d_x); cudaFree(d_mid4); cudaFree(d_mid8); cudaFree(d_su);
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_gs); cudaFree(d_us);
    cudaFree(d_tids); cudaFree(d_offs); cudaFree(d_sslots); cudaFree(d_inv);
    cudaFree(d_tmeta); cudaFree(d_ntiles); cudaFree(d_tctr);
    cudaFree(d_xfp4); cudaFree(d_xfp8); cudaFree(d_xsc_u8); cudaFree(d_xsc_f);
    printf("[PASS] test_jangt_pf_fp4_tc_odd_m17 (M=17 E=4 topk=6 per_rt=0 & per_rt=1 vs FP8 TC)\n");
}

int main() {
    test_router_topk_group_m16();
    test_jangt_v2_cpu_and_law7(2304, 5120, 0, "ds41_noout");
    test_jangt_v2_cpu_and_law7(317,  1024, 2, "odd317_out2");
    test_jangt_v2_cpu_and_law7(137,  1024, 4, "odd137_out4");
    test_jangh_v2_cpu_and_law7<2>(5120, 2304, "ds41");
    test_jangh_v2_cpu_and_law7<2>(137,  1024, "odd137");
    test_jangh_v2_cpu_and_law7<3>(317,  1024, "odd317");
    test_jangh_v2_cpu_and_law7<4>(317,  1024, "odd317");
    test_proxy2_and_affine6_lmhead();
    test_mhc_fn_batched(317);
    test_mhc_fn_batched(20480);
    test_mxfp8_and_w4_rope_m12_law7();
    test_jangt_pf_fp4_tc_odd_m17();

    if (g_fails == 0) {
        printf("ALL WAVE 26A UNIT + ODD-SHAPE + CPU-FP64 + LAW-7 0-ULP TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
    return 1;
}
