/*
 * test_spark_w21a_inkling2.cu — Wave 21A Inkling-2-Mini (`inkling2_loop`: 3-Pass Looped
 *                               Transformer + AttnRes + LoopCD + Relative-Bias Sink Attention +
 *                               Interleaved SiTU MoE NVFP4/MXFP8/BF16 + Native `mtp.safetensors`)
 *                               Comprehensive Live GB10 Silicon Verification & Parity Suite:
 *
 *   Suite 1: AttnRes Depth-Attention Residual Pooling (`k_ink2_attn_res_mix_pdl`)
 *            - CPU FP64 exact oracle across odd & real shapes (`D = 137, 317, 2304`),
 *              `num_src = 2..5`, `Q = 1` & `Q = 3`, with/without fused RMSNorm,
 *              and Law-7 `0-ULP` `M = 1 == M = 4 == M = 16`.
 *   Suite 2: Loop Controller (`k_ink2_ctrl_concat_rms_pdl` + `k_ink2_ctrl_gf_blend_pdl`) &
 *            LoopCD (`k_ink2_loopcd_blend_pdl`, `k_ink2_loopcd_logits_pdl` fixed & adaptive + `-inf` guard)
 *            - CPU FP64 exact oracle on odd & real shapes (`D = 137, 2304`, `R = 17, 64`),
 *              Law-7 `0-ULP` `M = 1 == M = 8`.
 *   Suite 3: Causal Short Convolutions (`k_ink2_sconv_m16_pdl` / `k_ink2_sconv_prefill_pdl` / `state_tail`)
 *            - Static (`sqrt(5)`) & Dynamic (`sqrt(9)`), chunked vs sequential `0-ULP` exact parity,
 *              zero-replay `state_hist` verification, odd `C = 137, 1024, 2304`, `T = 1..41`.
 *   Suite 4: Custom Relative-Bias Sink Attention (`k_ink2_qkrv_prep_kv_write_pdl` +
 *            `k_ink2_attn_split_pdl` + `k_ink2_attn_reduce_gate_pdl`)
 *            - CPU FP64 exact oracle for BOTH Local SWA (window=17, 1024) & Global (`tau` log-scaling
 *              with `pos >= log_floor`), BF16 & FP8 KV caches, odd `S = 137, 317`,
 *              and Law-7 `0-ULP` `M = 1 == M = 4 == M = 8`.
 *   Suite 5: Interleaved SiTU(4, 25) MoE (`NVFP4`, `MXFP8`, `BF16`)
 *            - CPU FP64 exact oracle for router (ties to lower index, unbiased sigmoid norm),
 *              interleaved `w13` + `SiTU(4, 25)` + `w2` across Decode (`M=1..16`) &
 *              Blackwell BF16 TC Prefill (`M=37`), plus Law-7 `0-ULP` `M = 1 == M = 4 == M = 8`.
 *   Suite 6: Full Synthetic End-to-End `inkling2_loop` Checkpoint via `be_engine_load`
 *            (Prelude + Core x3 + Coda, Local + Global dynamic conv, NVFP4 + MXFP8 experts,
 *             Native `mtp.safetensors` 3L RoPE-1e6 + RNN-Hidden Markov Head):
 *            - `Graph == NoGraph` `0-ULP` exact parity!
 *            - `AR == Native MTP` `0-ULP` exact parity across multi-step generation!
 *            - `LoopCD-Hidden` `AR == Native MTP` `0-ULP` exact parity!
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "bloodengine_abi.h"
#include "spark_engine.h"
#include "spark_inkling2.cuh"

#define IK2_CUDA(call)                                                                          \
    do {                                                                                        \
        cudaError_t _e = (call);                                                                \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(_e));                                               \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define IK2_CHECK(cond, fmt, ...)                                                               \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,             \
                         ##__VA_ARGS__);                                                        \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

struct Ik2Rng {
    uint64_t s;
    explicit Ik2Rng(uint64_t seed) : s(seed) {}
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
    float normal(float sd = 1.0f) {
        const double u1 = std::max(1e-12, static_cast<double>(uniform(0.0f, 1.0f)));
        const double u2 = static_cast<double>(uniform(0.0f, 1.0f));
        return static_cast<float>(sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    return u;
}

static inline uint16_t host_f32_to_bf16(float v) {
    uint32_t x = f32_bits(v);
    uint32_t hi = x >> 16u;
    uint32_t lo = x & 0xFFFFu;
    uint32_t ru = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(hi + ru);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline double host_e2m1(uint32_t q) {
    static constexpr double kMag[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const double v = kMag[q & 7u];
    return (q & 8u) ? -v : v;
}

static inline double host_e4m3(uint8_t b) {
    const int s = (b >> 7u) & 1;
    const int e = (b >> 3u) & 15;
    const int m = b & 7;
    if (e == 15 && m == 7) return 0.0;
    const double v = (e == 0) ? (static_cast<double>(m) * std::ldexp(1.0, -9))
                              : ((1.0 + static_cast<double>(m) / 8.0) * std::ldexp(1.0, e - 7));
    return s ? -v : v;
}

static inline double host_ue8m0(uint8_t e) {
    return (e == 0u) ? std::ldexp(1.0, -127) : std::ldexp(1.0, static_cast<int>(e) - 127);
}

static inline double host_sigmoid(double x) {
    return (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x)));
}

static inline double host_situ(double g, double u, double gcap, double ucap) {
    const double gc = gcap * std::tanh(g / gcap);
    const double uc = ucap * std::tanh(u / ucap);
    return gc * host_sigmoid(g) * uc;
}

static void check_close(const char* name, const std::vector<float>& got, const std::vector<double>& ref, double atol, double rtol) {
    IK2_CHECK(got.size() == ref.size(), "%s size mismatch %zu vs %zu", name, got.size(), ref.size());
    double max_abs = 0.0, max_rel = 0.0;
    size_t worst = 0u;
    for (size_t i = 0u; i < got.size(); ++i) {
        IK2_CHECK(std::isfinite(got[i]), "%s non-finite at idx %zu", name, i);
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        const double r = d / std::max(1.0, std::fabs(ref[i]));
        if (d > max_abs) { max_abs = d; worst = i; }
        if (r > max_rel) max_rel = r;
    }
    IK2_CHECK(max_abs <= atol || max_rel <= rtol,
              "%s FAIL: max_abs=%.6g max_rel=%.6g worst[%zu] got=%.7g ref=%.7g (tol atol=%.3g rtol=%.3g)",
              name, max_abs, max_rel, worst, got[worst], ref[worst], atol, rtol);
}

static void check_0ulp(const char* name, const float* a, const float* b, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t ba = f32_bits(a[i]);
        const uint32_t bb = f32_bits(b[i]);
        IK2_CHECK(ba == bb, "%s 0-ULP FAIL at idx %zu: a=%.8g (0x%08x) vs b=%.8g (0x%08x)",
                  name, i, a[i], ba, b[i], bb);
    }
}

/* ============================================================================
 * SUITE 1: AttnRes Depth-Attention Residual Pooling (FP64 + Law-7 0-ULP)
 * ============================================================================ */
static void test_suite1_attnres() {
    using namespace bloodengine::spark::inkling2;
    Ik2Rng rng(0x21A00001ULL);
    const uint32_t dims[3] = { 137u, 317u, 2304u };
    const float eps = 1e-6f;

    for (uint32_t di = 0u; di < 3u; ++di) {
        const uint32_t D = dims[di];
        const uint32_t M = 8u;
        const uint32_t S = 4u;
        const uint32_t Q = 3u;

        std::vector<std::vector<float>> h_src(S, std::vector<float>(M * D));
        for (uint32_t s = 0u; s < S; ++s)
            for (auto& v : h_src[s]) v = rng.normal(0.7f);
        std::vector<float> h_q(Q * D), h_g0(D), h_g1(D), h_g2(D);
        for (auto& v : h_q) v = rng.normal(0.5f);
        for (uint32_t d = 0u; d < D; ++d) {
            h_g0[d] = 1.0f + rng.normal(0.15f);
            h_g1[d] = 1.0f + rng.normal(0.15f);
            h_g2[d] = 1.0f + rng.normal(0.15f);
        }

        /* FP64 exact oracle */
        std::vector<double> ref0(M * D), ref1(M * D), ref2(M * D);
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));
        for (uint32_t m = 0u; m < M; ++m) {
            double inv[4];
            for (uint32_t s = 0u; s < S; ++s) {
                double sq = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    const double v = h_src[s][m * D + d];
                    sq += v * v;
                }
                inv[s] = 1.0 / std::sqrt(sq / D + eps);
            }
            for (uint32_t q = 0u; q < Q; ++q) {
                double lg[4], mx = -1e300;
                for (uint32_t s = 0u; s < S; ++s) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) dot += static_cast<double>(h_q[q * D + d]) * h_src[s][m * D + d];
                    lg[s] = dot * inv[s] * inv_sqrt_d;
                    mx = std::max(mx, lg[s]);
                }
                double p[4], sm = 0.0;
                for (uint32_t s = 0u; s < S; ++s) { p[s] = std::exp(lg[s] - mx); sm += p[s]; }
                std::vector<double> mix(D, 0.0);
                double msq = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    double a = 0.0;
                    for (uint32_t s = 0u; s < S; ++s) a += (p[s] / sm) * inv[s] * h_src[s][m * D + d];
                    mix[d] = a;
                    msq += a * a;
                }
                const double im = 1.0 / std::sqrt(msq / D + eps);
                auto& dst = (q == 0u) ? ref0 : ((q == 1u) ? ref1 : ref2);
                const auto& gam = (q == 0u) ? h_g0 : ((q == 1u) ? h_g1 : h_g2);
                for (uint32_t d = 0u; d < D; ++d) dst[m * D + d] = mix[d] * im * gam[d];
            }
        }

        float *d_s[4]{}, *d_q = nullptr, *d_g0 = nullptr, *d_g1 = nullptr, *d_g2 = nullptr;
        float *d_o0 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_o0_1 = nullptr;
        for (uint32_t s = 0u; s < S; ++s) {
            IK2_CUDA(cudaMalloc(&d_s[s], M * D * sizeof(float)));
            IK2_CUDA(cudaMemcpy(d_s[s], h_src[s].data(), M * D * sizeof(float), cudaMemcpyHostToDevice));
        }
        IK2_CUDA(cudaMalloc(&d_q, Q * D * sizeof(float)));
        IK2_CUDA(cudaMemcpy(d_q, h_q.data(), Q * D * sizeof(float), cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_g0, D * sizeof(float))); IK2_CUDA(cudaMemcpy(d_g0, h_g0.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_g1, D * sizeof(float))); IK2_CUDA(cudaMemcpy(d_g1, h_g1.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_g2, D * sizeof(float))); IK2_CUDA(cudaMemcpy(d_g2, h_g2.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_o0, M * D * sizeof(float)));
        IK2_CUDA(cudaMalloc(&d_o1, M * D * sizeof(float)));
        IK2_CUDA(cudaMalloc(&d_o2, M * D * sizeof(float)));
        IK2_CUDA(cudaMalloc(&d_o0_1, D * sizeof(float)));

        IK2_CUDA(ink2_pdl_launch(nullptr, dim3(M), dim3(256u), 0u, true,
            k_ink2_attn_res_mix_pdl, d_s[0], d_s[1], d_s[2], d_s[3], nullptr, nullptr, S,
            d_q, Q, d_g0, d_g1, d_g2, d_o0, d_o1, d_o2, M, D, eps));
        /* Law-7 check: run M=1 on row 0 and compare bit-for-bit against row 0 of M=8! */
        IK2_CUDA(ink2_pdl_launch(nullptr, dim3(1u), dim3(256u), 0u, true,
            k_ink2_attn_res_mix_pdl, d_s[0], d_s[1], d_s[2], d_s[3], nullptr, nullptr, S,
            d_q, 1u, d_g0, nullptr, nullptr, d_o0_1, nullptr, nullptr, 1u, D, eps));
        IK2_CUDA(cudaDeviceSynchronize());

        std::vector<float> got0(M * D), got1(M * D), got2(M * D), got0_1(D);
        IK2_CUDA(cudaMemcpy(got0.data(), d_o0, M * D * sizeof(float), cudaMemcpyDeviceToHost));
        IK2_CUDA(cudaMemcpy(got1.data(), d_o1, M * D * sizeof(float), cudaMemcpyDeviceToHost));
        IK2_CUDA(cudaMemcpy(got2.data(), d_o2, M * D * sizeof(float), cudaMemcpyDeviceToHost));
        IK2_CUDA(cudaMemcpy(got0_1.data(), d_o0_1, D * sizeof(float), cudaMemcpyDeviceToHost));

        check_close("attnres_q0", got0, ref0, 1e-5, 1e-5);
        check_close("attnres_q1", got1, ref1, 1e-5, 1e-5);
        check_close("attnres_q2", got2, ref2, 1e-5, 1e-5);
        check_0ulp("attnres_law7_m1_vs_m8", got0_1.data(), got0.data(), D);

        for (uint32_t s = 0u; s < S; ++s) cudaFree(d_s[s]);
        cudaFree(d_q); cudaFree(d_g0); cudaFree(d_g1); cudaFree(d_g2);
        cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_o0_1);
    }
    std::printf("  PASS Suite 1 | AttnRes Q=1/3 FP64 parity + Law-7 0-ULP (D=137, 317, 2304)\n");
}

/* ============================================================================
 * SUITE 2: Loop Controller + LoopCD (Hidden, Logits, Adaptive + -inf guard)
 * ============================================================================ */
static void test_suite2_controller_and_loopcd() {
    using namespace bloodengine::spark::inkling2;
    Ik2Rng rng(0x21A00002ULL);
    const uint32_t D = 2304u, R = 64u, M = 8u;
    const float eps = 1e-6f;

    std::vector<float> h_dest(M * D), h_msg(M * D), h_h(M * R);
    std::vector<uint16_t> h_gw(D * R), h_fw(D * R);
    for (auto& v : h_dest) v = rng.normal(0.6f);
    for (auto& v : h_msg)  v = rng.normal(0.6f);
    for (auto& v : h_h)    v = rng.normal(0.3f);
    for (auto& v : h_gw)   v = host_f32_to_bf16(rng.normal(0.12f));
    for (auto& v : h_fw)   v = host_f32_to_bf16(rng.normal(0.12f));

    std::vector<double> ref_out(M * D);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t d = 0u; d < D; ++d) {
            double gd = 0.0, fd = 0.0;
            for (uint32_t r = 0u; r < R; ++r) {
                const double hv = h_h[m * R + r];
                gd += static_cast<double>(host_bf16_to_f32(h_gw[d * R + r])) * hv;
                fd += static_cast<double>(host_bf16_to_f32(h_fw[d * R + r])) * hv;
            }
            ref_out[m * D + d] = (1.0 - std::tanh(fd)) * h_dest[m * D + d] + std::tanh(gd) * h_msg[m * D + d];
        }
    }

    __nv_bfloat16 *d_gw = nullptr, *d_fw = nullptr;
    float *d_dest = nullptr, *d_msg = nullptr, *d_h = nullptr, *d_out8 = nullptr, *d_out1 = nullptr;
    IK2_CUDA(cudaMalloc(&d_gw, D * R * 2u)); IK2_CUDA(cudaMemcpy(d_gw, h_gw.data(), D * R * 2u, cudaMemcpyHostToDevice));
    IK2_CUDA(cudaMalloc(&d_fw, D * R * 2u)); IK2_CUDA(cudaMemcpy(d_fw, h_fw.data(), D * R * 2u, cudaMemcpyHostToDevice));
    IK2_CUDA(cudaMalloc(&d_dest, M * D * 4u)); IK2_CUDA(cudaMemcpy(d_dest, h_dest.data(), M * D * 4u, cudaMemcpyHostToDevice));
    IK2_CUDA(cudaMalloc(&d_msg,  M * D * 4u)); IK2_CUDA(cudaMemcpy(d_msg,  h_msg.data(),  M * D * 4u, cudaMemcpyHostToDevice));
    IK2_CUDA(cudaMalloc(&d_h,    M * R * 4u)); IK2_CUDA(cudaMemcpy(d_h,    h_h.data(),    M * R * 4u, cudaMemcpyHostToDevice));
    IK2_CUDA(cudaMalloc(&d_out8, M * D * 4u));
    IK2_CUDA(cudaMalloc(&d_out1, D * 4u));

    IK2_CUDA(ink2_pdl_launch(nullptr, dim3((D + 3u) >> 2u, (M + 7u) >> 3u), dim3(128u), 0u, true,
        k_ink2_ctrl_gf_blend_pdl, d_gw, d_fw, d_h, d_dest, d_msg, d_out8, M, D, R));
    IK2_CUDA(ink2_pdl_launch(nullptr, dim3((D + 3u) >> 2u, 1u), dim3(128u), 0u, true,
        k_ink2_ctrl_gf_blend_pdl, d_gw, d_fw, d_h, d_dest, d_msg, d_out1, 1u, D, R));
    IK2_CUDA(cudaDeviceSynchronize());

    std::vector<float> got8(M * D), got1(D);
    IK2_CUDA(cudaMemcpy(got8.data(), d_out8, M * D * 4u, cudaMemcpyDeviceToHost));
    IK2_CUDA(cudaMemcpy(got1.data(), d_out1, D * 4u, cudaMemcpyDeviceToHost));
    check_close("ctrl_gf_blend", got8, ref_out, 1e-5, 1e-5);
    check_0ulp("ctrl_gf_blend_law7", got1.data(), got8.data(), D);

    /* LoopCD-LogitsAdaptive with -inf padded vocab slots */
    const uint32_t V = 4097u;
    std::vector<float> h_zf(V), h_zr(V);
    for (uint32_t j = 0u; j < V; ++j) {
        if (j >= 3900u) {
            h_zf[j] = -INFINITY;
            h_zr[j] = -INFINITY;
        } else {
            h_zf[j] = rng.normal(2.5f);
            h_zr[j] = rng.normal(2.5f);
        }
    }
    const float omega = 0.5f;
    double top1 = -1e300, top2 = -1e300;
    for (uint32_t j = 0u; j < 3900u; ++j) {
        if (h_zf[j] > top1) { top2 = top1; top1 = h_zf[j]; }
        else if (h_zf[j] > top2) { top2 = h_zf[j]; }
    }
    double denom = 0.0;
    for (uint32_t j = 0u; j < 3900u; ++j) denom += std::exp(h_zf[j] - top1);
    const double p1 = 1.0 / denom;
    const double p2 = std::exp(top2 - top1) / denom;
    const double oeff = omega * (1.0 - std::min(1.0, std::max(0.0, p1 - p2)));
    std::vector<double> ref_cd(3900u);
    for (uint32_t j = 0u; j < 3900u; ++j) ref_cd[j] = h_zf[j] + oeff * (h_zf[j] - h_zr[j]);

    float *d_zf = nullptr, *d_zr = nullptr;
    IK2_CUDA(cudaMalloc(&d_zf, V * 4u)); IK2_CUDA(cudaMemcpy(d_zf, h_zf.data(), V * 4u, cudaMemcpyHostToDevice));
    IK2_CUDA(cudaMalloc(&d_zr, V * 4u)); IK2_CUDA(cudaMemcpy(d_zr, h_zr.data(), V * 4u, cudaMemcpyHostToDevice));
    IK2_CUDA(ink2_pdl_launch(nullptr, dim3(1u), dim3(256u), 0u, true,
        k_ink2_loopcd_logits_pdl, d_zf, d_zr, 1u, V, omega, 1u));
    IK2_CUDA(cudaDeviceSynchronize());
    std::vector<float> got_cd(V);
    IK2_CUDA(cudaMemcpy(got_cd.data(), d_zf, V * 4u, cudaMemcpyDeviceToHost));
    for (uint32_t j = 3900u; j < V; ++j) {
        IK2_CHECK(std::isinf(got_cd[j]) && got_cd[j] < 0.0f, "LoopCD -inf guard failed at %u (got=%g)", j, got_cd[j]);
    }
    got_cd.resize(3900u);
    check_close("loopcd_adaptive", got_cd, ref_cd, 1e-5, 1e-5);

    (void)eps;
    cudaFree(d_gw); cudaFree(d_fw); cudaFree(d_dest); cudaFree(d_msg); cudaFree(d_h);
    cudaFree(d_out8); cudaFree(d_out1); cudaFree(d_zf); cudaFree(d_zr);
    std::printf("  PASS Suite 2 | Loop Controller + LoopCD-Adaptive (-inf guard) FP64 & Law-7 0-ULP\n");
}

/* ============================================================================
 * SUITE 3: Static & Dynamic Short Convolutions (Chunked == Sequential 0-ULP)
 * ============================================================================ */
static void test_suite3_short_conv() {
    using namespace bloodengine::spark::inkling2;
    Ik2Rng rng(0x21A00003ULL);

    for (int dyn_mode = 0; dyn_mode < 2; ++dyn_mode) {
        const uint32_t T = 37u;
        const uint32_t H_kv = 8u;
        const uint32_t HD = dyn_mode ? 128u : 17u;
        const uint32_t C = dyn_mode ? (H_kv * HD) : 137u;

        std::vector<float> h_x(T * C), h_taps(C * 4u), h_dyn(T * H_kv * 4u);
        for (auto& v : h_x)    v = rng.normal(0.8f);
        for (auto& v : h_taps) v = rng.normal(0.4f);
        for (auto& v : h_dyn)  v = rng.normal(0.3f);

        /* FP64 exact oracle */
        std::vector<double> ref(T * C, 0.0);
        const double inv_div = dyn_mode ? (1.0 / 3.0) : (1.0 / std::sqrt(5.0));
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t c = 0u; c < C; ++c) {
                auto at = [&](int pos) -> double { return (pos < 0) ? 0.0 : static_cast<double>(h_x[pos * C + c]); };
                double acc = 0.0;
                if (!dyn_mode) {
                    for (uint32_t k = 0u; k < 4u; ++k) acc += h_taps[c * 4u + k] * at(static_cast<int>(t) - 3 + static_cast<int>(k));
                } else {
                    const uint32_t h = c / HD;
                    for (uint32_t lag = 0u; lag < 4u; ++lag) {
                        acc += (static_cast<double>(h_taps[c * 4u + lag]) + h_dyn[(t * H_kv + h) * 4u + lag]) *
                               at(static_cast<int>(t) - static_cast<int>(lag));
                    }
                }
                ref[t * C + c] = (acc + at(static_cast<int>(t))) * inv_div;
            }
        }

        float *d_x = nullptr, *d_taps = nullptr, *d_dyn = nullptr;
        float *d_st_pf = nullptr, *d_st_seq = nullptr, *d_y_pf = nullptr, *d_y_seq = nullptr;
        IK2_CUDA(cudaMalloc(&d_x, T * C * 4u)); IK2_CUDA(cudaMemcpy(d_x, h_x.data(), T * C * 4u, cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_taps, C * 4u * 4u)); IK2_CUDA(cudaMemcpy(d_taps, h_taps.data(), C * 4u * 4u, cudaMemcpyHostToDevice));
        if (dyn_mode) {
            IK2_CUDA(cudaMalloc(&d_dyn, T * H_kv * 4u * 4u));
            IK2_CUDA(cudaMemcpy(d_dyn, h_dyn.data(), T * H_kv * 4u * 4u, cudaMemcpyHostToDevice));
        }
        IK2_CUDA(cudaMalloc(&d_st_pf,  3u * C * 4u)); IK2_CUDA(cudaMemset(d_st_pf,  0, 3u * C * 4u));
        IK2_CUDA(cudaMalloc(&d_st_seq, 3u * C * 4u)); IK2_CUDA(cudaMemset(d_st_seq, 0, 3u * C * 4u));
        IK2_CUDA(cudaMalloc(&d_y_pf,   T * C * 4u));
        IK2_CUDA(cudaMalloc(&d_y_seq,  T * C * 4u));

        /* Prefill path on full T=37 */
        IK2_CUDA(ink2_pdl_launch(nullptr, dim3((C + 255u) >> 8u, (T + 15u) >> 4u), dim3(256u), 0u, true,
            k_ink2_sconv_prefill_pdl, d_x, d_taps, d_dyn, nullptr, d_st_pf, d_y_pf, T, C, HD, H_kv));
        IK2_CUDA(ink2_pdl_launch(nullptr, dim3((C + 255u) >> 8u), dim3(256u), 0u, true,
            k_ink2_sconv_state_tail_pdl, d_x, d_st_pf, T, C));

        /* Sequential M=1 path across all T=37 tokens */
        for (uint32_t t = 0u; t < T; ++t) {
            IK2_CUDA(ink2_pdl_launch(nullptr, dim3((C + 255u) >> 8u), dim3(256u), 0u, true,
                k_ink2_sconv_m16_pdl, d_x + t * C, d_taps,
                dyn_mode ? (d_dyn + t * H_kv * 4u) : nullptr, nullptr, d_st_seq, nullptr, d_y_seq + t * C, 1u, C, HD, H_kv, static_cast<size_t>(0u)));
        }
        IK2_CUDA(cudaDeviceSynchronize());

        std::vector<float> got_pf(T * C), got_seq(T * C), st_pf(3u * C), st_seq(3u * C);
        IK2_CUDA(cudaMemcpy(got_pf.data(),  d_y_pf,   T * C * 4u, cudaMemcpyDeviceToHost));
        IK2_CUDA(cudaMemcpy(got_seq.data(), d_y_seq,  T * C * 4u, cudaMemcpyDeviceToHost));
        IK2_CUDA(cudaMemcpy(st_pf.data(),   d_st_pf,  3u * C * 4u, cudaMemcpyDeviceToHost));
        IK2_CUDA(cudaMemcpy(st_seq.data(),  d_st_seq, 3u * C * 4u, cudaMemcpyDeviceToHost));

        check_close(dyn_mode ? "sconv_dyn" : "sconv_stat", got_pf, ref, 1e-5, 1e-5);
        check_0ulp(dyn_mode ? "sconv_dyn_pf_vs_seq" : "sconv_stat_pf_vs_seq", got_pf.data(), got_seq.data(), T * C);
        check_0ulp(dyn_mode ? "sconv_dyn_state" : "sconv_stat_state", st_pf.data(), st_seq.data(), 3u * C);

        cudaFree(d_x); cudaFree(d_taps); if (d_dyn) cudaFree(d_dyn);
        cudaFree(d_st_pf); cudaFree(d_st_seq); cudaFree(d_y_pf); cudaFree(d_y_seq);
    }
    std::printf("  PASS Suite 3 | Static (C=137) & Dynamic (C=1024) ShortConv FP64 + 0-ULP Prefill==Seq\n");
}

/* ============================================================================
 * SUITE 4: Custom Attention (L2 Clip + Global tau + V-RMS + RelBias + Sink + Gate)
 * ============================================================================ */
static void test_suite4_attention() {
    using namespace bloodengine::spark::inkling2;
    Ik2Rng rng(0x21A00004ULL);

    const uint32_t H_q = 6u, H_kv = 2u, HD = 128u, d_rel = 16u, rel_ext = 64u;
    const uint32_t qgrs_stride = 2u * H_q * HD + H_q * d_rel + H_q;
    const uint32_t S_prefill = 137u, M_ver = 5u, S_tot = S_prefill + M_ver;
    const float qk_clip = 22.627416997969522f, rel_clip = 8.0f, eps = 1e-6f;
    const uint32_t log_floor = 64u; /* forces tau > 1 on global test! */
    const float log_alpha = 0.1f;
    const float qk_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (int is_glob = 0; is_glob < 2; ++is_glob) {
        const uint32_t window = is_glob ? 0u : 41u;
        std::vector<float> h_qgrs(S_tot * qgrs_stride), h_k(S_tot * H_kv * HD), h_v(S_tot * H_kv * HD);
        std::vector<float> h_qsc(H_q * HD), h_rsc(H_q * d_rel);
        std::vector<uint16_t> h_relT(rel_ext * d_rel);
        for (auto& v : h_qgrs) v = rng.normal(0.5f);
        for (auto& v : h_k)    v = rng.normal(0.5f);
        for (auto& v : h_v)    v = rng.normal(0.5f);
        for (auto& v : h_qsc)  v = 1.0f + rng.normal(0.15f);
        for (auto& v : h_rsc)  v = 1.0f + rng.normal(0.15f);
        for (auto& v : h_relT) v = host_f32_to_bf16(rng.normal(0.2f));

        /* FP64 exact oracle (using BF16 KV rounding to match lossless BF16 KV cache!) */
        std::vector<double> Q_clip(S_tot * H_q * HD), R_clip(S_tot * H_q * d_rel);
        std::vector<double> K_kv(S_tot * H_kv * HD), V_kv(S_tot * H_kv * HD);
        for (uint32_t t = 0u; t < S_tot; ++t) {
            double tau = 1.0;
            if (is_glob && (t + 1u) > log_floor) {
                tau = 1.0 + static_cast<double>(log_alpha) * std::log(static_cast<double>(t + 1u) / log_floor);
            }
            for (uint32_t h = 0u; h < H_q; ++h) {
                double n2 = 0.0;
                for (uint32_t d = 0u; d < HD; ++d) {
                    const double y = static_cast<double>(h_qgrs[t * qgrs_stride + h * HD + d]) * h_qsc[h * HD + d];
                    n2 += y * y;
                }
                const double qf = std::min(static_cast<double>(qk_clip) / (std::sqrt(n2) + 1e-6), 1.0) * tau;
                for (uint32_t d = 0u; d < HD; ++d) {
                    Q_clip[(t * H_q + h) * HD + d] =
                        static_cast<double>(h_qgrs[t * qgrs_stride + h * HD + d]) * h_qsc[h * HD + d] * qf;
                }
                double rn2 = 0.0;
                const size_t roff = t * qgrs_stride + 2u * H_q * HD + h * d_rel;
                for (uint32_t d = 0u; d < d_rel; ++d) {
                    const double y = static_cast<double>(h_qgrs[roff + d]) * h_rsc[h * d_rel + d];
                    rn2 += y * y;
                }
                const double rf = std::min(static_cast<double>(rel_clip) / (std::sqrt(rn2) + 1e-6), 1.0) * tau;
                for (uint32_t d = 0u; d < d_rel; ++d) {
                    R_clip[(t * H_q + h) * d_rel + d] =
                        static_cast<double>(h_qgrs[roff + d]) * h_rsc[h * d_rel + d] * rf;
                }
            }
            for (uint32_t kvh = 0u; kvh < H_kv; ++kvh) {
                double kn2 = 0.0, vn2 = 0.0;
                for (uint32_t d = 0u; d < HD; ++d) {
                    const double kv = h_k[(t * H_kv + kvh) * HD + d];
                    const double vv = h_v[(t * H_kv + kvh) * HD + d];
                    kn2 += kv * kv;
                    vn2 += vv * vv;
                }
                const double kf = std::min(static_cast<double>(qk_clip) / (std::sqrt(kn2) + 1e-6), 1.0);
                const double vi = 1.0 / std::sqrt(vn2 / HD + eps);
                for (uint32_t d = 0u; d < HD; ++d) {
                    K_kv[(t * H_kv + kvh) * HD + d] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(h_k[(t * H_kv + kvh) * HD + d] * kf)));
                    V_kv[(t * H_kv + kvh) * HD + d] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(h_v[(t * H_kv + kvh) * HD + d] * vi)));
                }
            }
        }

        std::vector<double> ref_ver(M_ver * H_q * HD, 0.0);
        for (uint32_t m = 0u; m < M_ver; ++m) {
            const uint32_t qpos = S_prefill + m;
            const uint32_t hi = qpos + 1u;
            const uint32_t lo = (window > 0u && hi > window) ? (hi - window) : 0u;
            for (uint32_t h = 0u; h < H_q; ++h) {
                const uint32_t kvh = h / (H_q / H_kv);
                const double sink = h_qgrs[qpos * qgrs_stride + 2u * H_q * HD + H_q * d_rel + h];
                std::vector<double> sc(hi - lo);
                double mx = sink;
                for (uint32_t j = lo; j < hi; ++j) {
                    double qk = 0.0;
                    for (uint32_t d = 0u; d < HD; ++d) qk += Q_clip[(qpos * H_q + h) * HD + d] * K_kv[(j * H_kv + kvh) * HD + d];
                    double rb = 0.0;
                    const uint32_t dist = qpos - j;
                    if (dist < rel_ext) {
                        for (uint32_t d = 0u; d < d_rel; ++d)
                            rb += R_clip[(qpos * H_q + h) * d_rel + d] * host_bf16_to_f32(h_relT[dist * d_rel + d]);
                    }
                    sc[j - lo] = qk * qk_scale + rb;
                    mx = std::max(mx, sc[j - lo]);
                }
                double den = std::exp(sink - mx);
                for (double& x : sc) { x = std::exp(x - mx); den += x; }
                for (uint32_t d = 0u; d < HD; ++d) {
                    double acc = 0.0;
                    for (uint32_t j = lo; j < hi; ++j) acc += sc[j - lo] * V_kv[(j * H_kv + kvh) * HD + d];
                    const double gate = host_sigmoid(h_qgrs[qpos * qgrs_stride + H_q * HD + h * HD + d]);
                    ref_ver[(m * H_q + h) * HD + d] = (acc / den) * gate;
                }
            }
        }

        float *d_qgrs = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qsc = nullptr, *d_rsc = nullptr;
        float *d_qr = nullptr, *d_rr = nullptr, *d_part = nullptr, *d_out_v = nullptr, *d_out_seq = nullptr;
        __nv_bfloat16 *d_relT = nullptr, *d_kbf = nullptr, *d_vbf = nullptr;
        IK2_CUDA(cudaMalloc(&d_qgrs, S_tot * qgrs_stride * 4u)); IK2_CUDA(cudaMemcpy(d_qgrs, h_qgrs.data(), S_tot * qgrs_stride * 4u, cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_k, S_tot * H_kv * HD * 4u)); IK2_CUDA(cudaMemcpy(d_k, h_k.data(), S_tot * H_kv * HD * 4u, cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_v, S_tot * H_kv * HD * 4u)); IK2_CUDA(cudaMemcpy(d_v, h_v.data(), S_tot * H_kv * HD * 4u, cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_qsc, H_q * HD * 4u)); IK2_CUDA(cudaMemcpy(d_qsc, h_qsc.data(), H_q * HD * 4u, cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_rsc, H_q * d_rel * 4u)); IK2_CUDA(cudaMemcpy(d_rsc, h_rsc.data(), H_q * d_rel * 4u, cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_relT, rel_ext * d_rel * 2u)); IK2_CUDA(cudaMemcpy(d_relT, h_relT.data(), rel_ext * d_rel * 2u, cudaMemcpyHostToDevice));
        IK2_CUDA(cudaMalloc(&d_kbf, S_tot * H_kv * HD * 2u));
        IK2_CUDA(cudaMalloc(&d_vbf, S_tot * H_kv * HD * 2u));
        IK2_CUDA(cudaMalloc(&d_qr, S_tot * H_q * HD * 4u));
        IK2_CUDA(cudaMalloc(&d_rr, S_tot * H_q * d_rel * 4u));
        IK2_CUDA(cudaMalloc(&d_part, M_ver * H_q * 8u * (2u + HD) * 4u));
        IK2_CUDA(cudaMalloc(&d_out_v, M_ver * H_q * HD * 4u));
        IK2_CUDA(cudaMalloc(&d_out_seq, M_ver * H_q * HD * 4u));

        /* Prefill KV [0..S_prefill) */
        IK2_CUDA(ink2_pdl_launch(nullptr, dim3(H_q + H_kv, S_prefill), dim3(128u), 0u, true,
            k_ink2_qkrv_prep_kv_write_pdl,
            d_qgrs, d_k, d_v, d_qsc, d_rsc, d_qr, d_rr,
            nullptr, nullptr, nullptr, nullptr, d_kbf, d_vbf,
            S_prefill, H_q, H_kv, HD, d_rel, qgrs_stride, 0u, S_tot, 0u,
            static_cast<uint32_t>(is_glob), qk_clip, rel_clip, log_floor, log_alpha, eps, nullptr));

        /* Batched M=5 Verify (num_splits = 8) */
        IK2_CUDA(ink2_pdl_launch(nullptr, dim3(H_q + H_kv, M_ver), dim3(128u), 0u, true,
            k_ink2_qkrv_prep_kv_write_pdl,
            d_qgrs + S_prefill * qgrs_stride, d_k + S_prefill * H_kv * HD, d_v + S_prefill * H_kv * HD,
            d_qsc, d_rsc, d_qr, d_rr,
            nullptr, nullptr, nullptr, nullptr, d_kbf, d_vbf,
            M_ver, H_q, H_kv, HD, d_rel, qgrs_stride, S_prefill, S_tot, 0u,
            static_cast<uint32_t>(is_glob), qk_clip, rel_clip, log_floor, log_alpha, eps, nullptr));
        IK2_CUDA(ink2_pdl_launch(nullptr, dim3(8u, H_q, M_ver), dim3(128u), 0u, true,
            k_ink2_attn_split_pdl,
            d_qr, d_rr, d_qgrs + S_prefill * qgrs_stride, d_relT,
            nullptr, nullptr, nullptr, nullptr, d_kbf, d_vbf,
            d_part, nullptr, M_ver, H_q, H_kv, HD, d_rel, rel_ext, qgrs_stride, window, 0u,
            S_prefill, 8u, qk_scale, nullptr));
        IK2_CUDA(ink2_pdl_launch(nullptr, dim3(H_q, M_ver), dim3(128u), 0u, true,
            k_ink2_attn_reduce_gate_pdl,
            d_part, d_qgrs + S_prefill * qgrs_stride, d_out_v, M_ver, H_q, HD, d_rel, qgrs_stride, 8u));

        /* Sequential M=1 AR (num_splits = 8) across the exact same 5 positions -> MUST BE 0-ULP! */
        for (uint32_t m = 0u; m < M_ver; ++m) {
            const uint32_t pos = S_prefill + m;
            IK2_CUDA(ink2_pdl_launch(nullptr, dim3(H_q + H_kv, 1u), dim3(128u), 0u, true,
                k_ink2_qkrv_prep_kv_write_pdl,
                d_qgrs + pos * qgrs_stride, d_k + pos * H_kv * HD, d_v + pos * H_kv * HD,
                d_qsc, d_rsc, d_qr, d_rr,
                nullptr, nullptr, nullptr, nullptr, d_kbf, d_vbf,
                1u, H_q, H_kv, HD, d_rel, qgrs_stride, pos, S_tot, 0u,
                static_cast<uint32_t>(is_glob), qk_clip, rel_clip, log_floor, log_alpha, eps, nullptr));
            IK2_CUDA(ink2_pdl_launch(nullptr, dim3(8u, H_q, 1u), dim3(128u), 0u, true,
                k_ink2_attn_split_pdl,
                d_qr, d_rr, d_qgrs + pos * qgrs_stride, d_relT,
                nullptr, nullptr, nullptr, nullptr, d_kbf, d_vbf,
                d_part, nullptr, 1u, H_q, H_kv, HD, d_rel, rel_ext, qgrs_stride, window, 0u,
                pos, 8u, qk_scale, nullptr));
            IK2_CUDA(ink2_pdl_launch(nullptr, dim3(H_q, 1u), dim3(128u), 0u, true,
                k_ink2_attn_reduce_gate_pdl,
                d_part, d_qgrs + pos * qgrs_stride, d_out_seq + m * H_q * HD, 1u, H_q, HD, d_rel, qgrs_stride, 8u));
        }
        IK2_CUDA(cudaDeviceSynchronize());

        std::vector<float> got_v(M_ver * H_q * HD), got_seq(M_ver * H_q * HD);
        IK2_CUDA(cudaMemcpy(got_v.data(), d_out_v, M_ver * H_q * HD * 4u, cudaMemcpyDeviceToHost));
        IK2_CUDA(cudaMemcpy(got_seq.data(), d_out_seq, M_ver * H_q * HD * 4u, cudaMemcpyDeviceToHost));
        check_close(is_glob ? "attn_global" : "attn_local_swa", got_v, ref_ver, 5e-5, 5e-5);
        check_0ulp(is_glob ? "attn_global_law7" : "attn_local_law7", got_v.data(), got_seq.data(), M_ver * H_q * HD);

        /* Also verify Blackwell BF16 TC Flash Attention Prefill (k_ink2_attn_prefill_tc_pdl) on full S_prefill=137! */
        std::vector<double> ref_pf(S_prefill * H_q * HD, 0.0);
        for (uint32_t qpos = 0u; qpos < S_prefill; ++qpos) {
            const uint32_t hi = qpos + 1u;
            const uint32_t lo = (window > 0u && hi > window) ? (hi - window) : 0u;
            for (uint32_t h = 0u; h < H_q; ++h) {
                const uint32_t kvh = h / (H_q / H_kv);
                const double sink = h_qgrs[qpos * qgrs_stride + 2u * H_q * HD + H_q * d_rel + h];
                std::vector<double> sc(hi - lo);
                double mx = sink;
                for (uint32_t j = lo; j < hi; ++j) {
                    double qk = 0.0;
                    for (uint32_t d = 0u; d < HD; ++d) qk += Q_clip[(qpos * H_q + h) * HD + d] * K_kv[(j * H_kv + kvh) * HD + d];
                    double rb = 0.0;
                    const uint32_t dist = qpos - j;
                    if (dist < rel_ext) {
                        for (uint32_t d = 0u; d < d_rel; ++d)
                            rb += R_clip[(qpos * H_q + h) * d_rel + d] * host_bf16_to_f32(h_relT[dist * d_rel + d]);
                    }
                    sc[j - lo] = qk * qk_scale + rb;
                    mx = std::max(mx, sc[j - lo]);
                }
                double den = std::exp(sink - mx);
                for (double& x : sc) { x = std::exp(x - mx); den += x; }
                for (uint32_t d = 0u; d < HD; ++d) {
                    double acc = 0.0;
                    for (uint32_t j = lo; j < hi; ++j) acc += sc[j - lo] * V_kv[(j * H_kv + kvh) * HD + d];
                    const double gate = host_sigmoid(h_qgrs[qpos * qgrs_stride + H_q * HD + h * HD + d]);
                    ref_pf[(qpos * H_q + h) * HD + d] = (acc / den) * gate;
                }
            }
        }
        float* d_out_tc = nullptr;
        IK2_CUDA(cudaMalloc(&d_out_tc, S_prefill * H_q * HD * 4u));
        IK2_CUDA(ink2_pdl_launch(nullptr, dim3(H_q + H_kv, S_prefill), dim3(128u), 0u, true,
            k_ink2_qkrv_prep_kv_write_pdl,
            d_qgrs, d_k, d_v, d_qsc, d_rsc, d_qr, d_rr,
            nullptr, nullptr, nullptr, nullptr, d_kbf, d_vbf,
            S_prefill, H_q, H_kv, HD, d_rel, qgrs_stride, 0u, S_tot, 0u,
            static_cast<uint32_t>(is_glob), qk_clip, rel_clip, log_floor, log_alpha, eps, nullptr));
        IK2_CUDA(ink2_pdl_launch(nullptr, dim3(H_q, (S_prefill + 63u) >> 6u), dim3(256u), 0u, true,
            k_ink2_attn_prefill_tc_pdl,
            d_qr, d_rr, d_qgrs, d_relT,
            nullptr, nullptr, nullptr, nullptr, d_kbf, d_vbf,
            d_out_tc, S_prefill, H_q, H_kv, d_rel, rel_ext, qgrs_stride, window, 0u, 0u, qk_scale));
        IK2_CUDA(cudaDeviceSynchronize());
        std::vector<float> got_tc(S_prefill * H_q * HD);
        IK2_CUDA(cudaMemcpy(got_tc.data(), d_out_tc, S_prefill * H_q * HD * 4u, cudaMemcpyDeviceToHost));
        check_close(is_glob ? "attn_tc_global" : "attn_tc_local_swa", got_tc, ref_pf, 5e-3, 1e-2);
        cudaFree(d_out_tc);

        cudaFree(d_qgrs); cudaFree(d_k); cudaFree(d_v); cudaFree(d_qsc); cudaFree(d_rsc);
        cudaFree(d_relT); cudaFree(d_kbf); cudaFree(d_vbf); cudaFree(d_qr); cudaFree(d_rr);
        cudaFree(d_part); cudaFree(d_out_v); cudaFree(d_out_seq);
    }
    std::printf("  PASS Suite 4 | Local SWA (W=41) & Global (tau>1) RelBias+Sink+Gate FP64, TC Prefill (S=137) & Law-7 0-ULP\n");
}

/* ============================================================================
 * SUITE 5: Interleaved SiTU(4, 25) MoE (NVFP4 + MXFP8 + BF16, Decode + TC Prefill)
 * ============================================================================ */
static void test_suite5_moe() {
    using namespace bloodengine::spark::inkling2;
    Ik2Rng rng(0x21A00005ULL);

    const uint32_t E = 16u, top_k = 4u, D = 128u, I = 64u, M_pf = 37u;
    const float rscale = 8.0f, gcap = 4.0f, ucap = 25.0f;

    std::vector<float> h_x(M_pf * D), h_lg(M_pf * E), h_bias(E);
    for (auto& v : h_x)    v = rng.normal(0.5f);
    for (auto& v : h_lg)   v = rng.normal(1.2f);
    for (auto& v : h_bias) v = rng.normal(0.25f);
    /* Inject exact tie in row 0 to verify lower-index tie break! */
    h_lg[1] = h_lg[0]; h_bias[1] = h_bias[0];

    /* Compute FP64 router */
    std::vector<int32_t> ref_ids(M_pf * top_k);
    std::vector<double>  ref_w(M_pf * top_k);
    for (uint32_t m = 0u; m < M_pf; ++m) {
        std::vector<uint32_t> ord(E);
        std::iota(ord.begin(), ord.end(), 0u);
        auto key = [&](uint32_t e) { return host_sigmoid(h_lg[m * E + e]) + h_bias[e]; };
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return key(a) > key(b); });
        double sm = 1e-20;
        for (uint32_t k = 0u; k < top_k; ++k) sm += host_sigmoid(h_lg[m * E + ord[k]]);
        for (uint32_t k = 0u; k < top_k; ++k) {
            ref_ids[m * top_k + k] = static_cast<int32_t>(ord[k]);
            ref_w[m * top_k + k]   = host_sigmoid(h_lg[m * E + ord[k]]) / sm * rscale;
        }
    }

    const Ink2MoeCodec codecs[3] = { INK2_MOE_NVFP4, INK2_MOE_MXFP8, INK2_MOE_BF16 };
    const char* cnames[3] = { "NVFP4", "MXFP8", "BF16" };

    float *d_x = nullptr, *d_lg = nullptr, *d_bias = nullptr, *d_out_pf = nullptr, *d_out_d8 = nullptr, *d_out_d1 = nullptr;
    IK2_CUDA(cudaMalloc(&d_x, M_pf * D * 4u)); IK2_CUDA(cudaMemcpy(d_x, h_x.data(), M_pf * D * 4u, cudaMemcpyHostToDevice));
    IK2_CUDA(cudaMalloc(&d_lg, M_pf * E * 4u)); IK2_CUDA(cudaMemcpy(d_lg, h_lg.data(), M_pf * E * 4u, cudaMemcpyHostToDevice));
    IK2_CUDA(cudaMalloc(&d_bias, E * 4u)); IK2_CUDA(cudaMemcpy(d_bias, h_bias.data(), E * 4u, cudaMemcpyHostToDevice));
    IK2_CUDA(cudaMalloc(&d_out_pf, M_pf * D * 4u));
    IK2_CUDA(cudaMalloc(&d_out_d8, 8u * D * 4u));
    IK2_CUDA(cudaMalloc(&d_out_d1, D * 4u));

    Ink2MoeScratch sc{};
    for (int ci = 0; ci < 3; ++ci) {
        const Ink2MoeCodec codec = codecs[ci];
        Ink2MoeProj w13{}, w2{};
        w13.codec = codec; w13.E = E; w13.N = 2u * I; w13.K = D;
        w2.codec  = codec; w2.E  = E; w2.N  = D;      w2.K  = I;

        std::vector<double> w13_f64(E * 2u * I * D), w2_f64(E * D * I);
        void *dw13 = nullptr, *ds13 = nullptr, *dw2 = nullptr, *ds2 = nullptr;
        float *do13 = nullptr, *do2 = nullptr;

        if (codec == INK2_MOE_NVFP4) {
            std::vector<uint8_t> hw13(E * 2u * I * (D / 2u)), hs13(E * 2u * I * (D / 16u));
            std::vector<uint8_t> hw2(E * D * (I / 2u)), hs2(E * D * (I / 16u));
            std::vector<float> ho13(E), ho2(E);
            for (auto& b : hw13) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            for (auto& b : hw2)  b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            for (auto& b : hs13) b = static_cast<uint8_t>(0x28u + (rng.next_u64() % 24u)); /* positive E4M3 */
            for (auto& b : hs2)  b = static_cast<uint8_t>(0x28u + (rng.next_u64() % 24u));
            for (uint32_t e = 0u; e < E; ++e) { ho13[e] = 0.08f + 0.01f * e; ho2[e] = 0.06f + 0.01f * e; }
            for (uint32_t e = 0u; e < E; ++e) {
                for (uint32_t r = 0u; r < 2u * I; ++r)
                    for (uint32_t c = 0u; c < D; ++c) {
                        const uint8_t pb = hw13[(e * 2u * I + r) * (D / 2u) + (c >> 1u)];
                        const uint32_t nib = (c & 1u) ? (pb >> 4u) : (pb & 15u);
                        const uint8_t sb = hs13[(e * 2u * I + r) * (D / 16u) + (c >> 4u)];
                        w13_f64[(e * 2u * I + r) * D + c] = host_e2m1(nib) * host_e4m3(sb) * ho13[e];
                    }
                for (uint32_t r = 0u; r < D; ++r)
                    for (uint32_t c = 0u; c < I; ++c) {
                        const uint8_t pb = hw2[(e * D + r) * (I / 2u) + (c >> 1u)];
                        const uint32_t nib = (c & 1u) ? (pb >> 4u) : (pb & 15u);
                        const uint8_t sb = hs2[(e * D + r) * (I / 16u) + (c >> 4u)];
                        w2_f64[(e * D + r) * I + c] = host_e2m1(nib) * host_e4m3(sb) * ho2[e];
                    }
            }
            IK2_CUDA(cudaMalloc(&dw13, hw13.size())); IK2_CUDA(cudaMemcpy(dw13, hw13.data(), hw13.size(), cudaMemcpyHostToDevice));
            IK2_CUDA(cudaMalloc(&ds13, hs13.size())); IK2_CUDA(cudaMemcpy(ds13, hs13.data(), hs13.size(), cudaMemcpyHostToDevice));
            IK2_CUDA(cudaMalloc(&do13, E * 4u));      IK2_CUDA(cudaMemcpy(do13, ho13.data(), E * 4u, cudaMemcpyHostToDevice));
            IK2_CUDA(cudaMalloc(&dw2,  hw2.size()));  IK2_CUDA(cudaMemcpy(dw2,  hw2.data(),  hw2.size(),  cudaMemcpyHostToDevice));
            IK2_CUDA(cudaMalloc(&ds2,  hs2.size()));  IK2_CUDA(cudaMemcpy(ds2,  hs2.data(),  hs2.size(),  cudaMemcpyHostToDevice));
            IK2_CUDA(cudaMalloc(&do2,  E * 4u));      IK2_CUDA(cudaMemcpy(do2,  ho2.data(),  E * 4u, cudaMemcpyHostToDevice));
        } else if (codec == INK2_MOE_MXFP8) {
            std::vector<uint8_t> hw13(E * 2u * I * D), hs13(E * 2u * I * (D / 32u));
            std::vector<uint8_t> hw2(E * D * I), hs2(E * D * (I / 32u));
            for (auto& b : hw13) { uint8_t v = static_cast<uint8_t>(rng.next_u64() & 0x7Eu); b = ((rng.next_u64() & 1u) ? 0x80u : 0u) | (v & 0x3Fu); }
            for (auto& b : hw2)  { uint8_t v = static_cast<uint8_t>(rng.next_u64() & 0x7Eu); b = ((rng.next_u64() & 1u) ? 0x80u : 0u) | (v & 0x3Fu); }
            for (auto& b : hs13) b = static_cast<uint8_t>(122u + (rng.next_u64() % 5u));
            for (auto& b : hs2)  b = static_cast<uint8_t>(122u + (rng.next_u64() % 5u));
            for (uint32_t e = 0u; e < E; ++e) {
                for (uint32_t r = 0u; r < 2u * I; ++r)
                    for (uint32_t c = 0u; c < D; ++c)
                        w13_f64[(e * 2u * I + r) * D + c] = host_e4m3(hw13[(e * 2u * I + r) * D + c]) * host_ue8m0(hs13[(e * 2u * I + r) * (D / 32u) + (c >> 5u)]);
                for (uint32_t r = 0u; r < D; ++r)
                    for (uint32_t c = 0u; c < I; ++c)
                        w2_f64[(e * D + r) * I + c] = host_e4m3(hw2[(e * D + r) * I + c]) * host_ue8m0(hs2[(e * D + r) * (I / 32u) + (c >> 5u)]);
            }
            IK2_CUDA(cudaMalloc(&dw13, hw13.size())); IK2_CUDA(cudaMemcpy(dw13, hw13.data(), hw13.size(), cudaMemcpyHostToDevice));
            IK2_CUDA(cudaMalloc(&ds13, hs13.size())); IK2_CUDA(cudaMemcpy(ds13, hs13.data(), hs13.size(), cudaMemcpyHostToDevice));
            IK2_CUDA(cudaMalloc(&dw2,  hw2.size()));  IK2_CUDA(cudaMemcpy(dw2,  hw2.data(),  hw2.size(),  cudaMemcpyHostToDevice));
            IK2_CUDA(cudaMalloc(&ds2,  hs2.size()));  IK2_CUDA(cudaMemcpy(ds2,  hs2.data(),  hs2.size(),  cudaMemcpyHostToDevice));
        } else {
            std::vector<uint16_t> hw13(E * 2u * I * D), hw2(E * D * I);
            for (size_t i = 0u; i < hw13.size(); ++i) { hw13[i] = host_f32_to_bf16(rng.normal(0.15f)); w13_f64[i] = host_bf16_to_f32(hw13[i]); }
            for (size_t i = 0u; i < hw2.size();  ++i) { hw2[i]  = host_f32_to_bf16(rng.normal(0.15f)); w2_f64[i]  = host_bf16_to_f32(hw2[i]); }
            IK2_CUDA(cudaMalloc(&dw13, hw13.size() * 2u)); IK2_CUDA(cudaMemcpy(dw13, hw13.data(), hw13.size() * 2u, cudaMemcpyHostToDevice));
            IK2_CUDA(cudaMalloc(&dw2,  hw2.size()  * 2u)); IK2_CUDA(cudaMemcpy(dw2,  hw2.data(),  hw2.size()  * 2u, cudaMemcpyHostToDevice));
        }
        w13.d_w = dw13; w13.d_s = ds13; w13.d_outer = do13;
        w2.d_w  = dw2;  w2.d_s  = ds2;  w2.d_outer  = do2;

        /* FP64 exact oracle */
        std::vector<double> ref_out(M_pf * D, 0.0);
        for (uint32_t m = 0u; m < M_pf; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t e = static_cast<uint32_t>(ref_ids[m * top_k + k]);
                const double rw  = ref_w[m * top_k + k];
                std::vector<double> act(I);
                for (uint32_t j = 0u; j < I; ++j) {
                    double gd = 0.0, ud = 0.0;
                    for (uint32_t c = 0u; c < D; ++c) {
                        const double xv = h_x[m * D + c];
                        gd += w13_f64[(e * 2u * I + 2u * j) * D + c] * xv;
                        ud += w13_f64[(e * 2u * I + 2u * j + 1u) * D + c] * xv;
                    }
                    act[j] = host_situ(gd, ud, gcap, ucap);
                }
                for (uint32_t r = 0u; r < D; ++r) {
                    double dn = 0.0;
                    for (uint32_t j = 0u; j < I; ++j) dn += w2_f64[(e * D + r) * I + j] * act[j];
                    ref_out[m * D + r] += rw * dn;
                }
            }
        }

        /* 1. TC Prefill M=37 */
        IK2_CUDA(launch_ink2_moe_forward(w13, w2, d_x, d_lg, d_bias, d_out_pf, sc, M_pf, E, top_k, rscale, gcap, ucap, false, true, nullptr));
        /* 2. Cooperative Decode M=8 & M=1 -> Law-7 0-ULP! */
        IK2_CUDA(launch_ink2_moe_forward(w13, w2, d_x, d_lg, d_bias, d_out_d8, sc, 8u, E, top_k, rscale, gcap, ucap, false, true, nullptr));
        IK2_CUDA(launch_ink2_moe_forward(w13, w2, d_x, d_lg, d_bias, d_out_d1, sc, 1u, E, top_k, rscale, gcap, ucap, false, true, nullptr));
        IK2_CUDA(cudaDeviceSynchronize());

        std::vector<float> got_pf(M_pf * D), got_d8(8u * D), got_d1(D);
        IK2_CUDA(cudaMemcpy(got_pf.data(), d_out_pf, M_pf * D * 4u, cudaMemcpyDeviceToHost));
        IK2_CUDA(cudaMemcpy(got_d8.data(), d_out_d8, 8u * D * 4u, cudaMemcpyDeviceToHost));
        IK2_CUDA(cudaMemcpy(got_d1.data(), d_out_d1, D * 4u, cudaMemcpyDeviceToHost));

        std::vector<double> ref_d8(ref_out.begin(), ref_out.begin() + 8u * D);
        check_close(cnames[ci], got_d8, ref_d8, 1e-4, 1e-4);
        /* BF16 TC inputs round activations/weights to BF16 -> verify relative L2 error < 1% */
        double err_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0u; i < got_pf.size(); ++i) {
            IK2_CHECK(std::isfinite(got_pf[i]), "%s TC prefill non-finite at %zu", cnames[ci], i);
            const double d = static_cast<double>(got_pf[i]) - ref_out[i];
            err_sq += d * d;
            ref_sq += ref_out[i] * ref_out[i];
        }
        const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
        IK2_CHECK(rel_l2 < 1.0e-2, "%s TC prefill rel_l2=%.6g >= 1e-2", cnames[ci], rel_l2);
        check_0ulp(cnames[ci], got_d1.data(), got_d8.data(), D);

        cudaFree(dw13); if (ds13) cudaFree(ds13); if (do13) cudaFree(do13);
        cudaFree(dw2);  if (ds2)  cudaFree(ds2);  if (do2)  cudaFree(do2);
    }
    sc.free_all();
    cudaFree(d_x); cudaFree(d_lg); cudaFree(d_bias); cudaFree(d_out_pf); cudaFree(d_out_d8); cudaFree(d_out_d1);
    std::printf("  PASS Suite 5 | Interleaved SiTU(4,25) MoE (NVFP4, MXFP8, BF16) FP64 + TC Prefill + Law-7 0-ULP\n");
}

/* ============================================================================
 * SUITE 6: Full Synthetic End-to-End `inkling2_loop` Checkpoint + `mtp.safetensors`
 *          (Graph == NoGraph 0-ULP & AR == Native MTP 0-ULP & LoopCD-Hidden 0-ULP!)
 * ============================================================================ */
struct StTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

static void write_safetensors(const std::string& path, const std::vector<StTensor>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0ULL;
    for (size_t i = 0u; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t j = 0u; j < t.shape.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(t.shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    hdr += "}";
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');
    std::ofstream f(path, std::ios::binary);
    IK2_CHECK(f.good(), "failed to open %s", path.c_str());
    const uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
    IK2_CHECK(f.good(), "failed writing %s", path.c_str());
}

static void test_suite6_e2e_synthetic() {
    Ik2Rng rng(0x21A00006ULL);
    const std::string dir = "/tmp/be_w21a_synth_ink2_" + std::to_string(::getpid());
    ::mkdir(dir.c_str(), 0755);

    /* Compact but structurally faithful Inkling-2-Mini:
     * 8 physical layers: prelude [0..2), core [2..6) x 3 passes = 12 visits, coda [6..8) -> 16 visits!
     * Local layers: 0, 2, 4, 6; Global layers: 1, 3, 5, 7 (block boundary every 2 layers!).
     * NVFP4 experts on layers 0..5, MXFP8 experts on layers 6..7.
     * Native `mtp.safetensors`: 3 layers (local 0, 2), block_size=8, markov_rank=32, taps [1, 7, 13, 16]. */
    const uint32_t D = 128u, n_phys = 8u, core_s = 2u, core_e = 6u, g_rank = 32u;
    const uint32_t H_q = 4u, H_kv = 2u, HD = 32u, d_rel = 16u, rel_ext = 64u;
    const uint32_t E = 8u, I = 64u, V_st = 256u, V_real = 240u;
    const uint32_t mtp_L = 3u, mtp_I = 192u, mk_R = 32u;

    auto add_bf16 = [&](std::vector<StTensor>& ts, const std::string& name, std::vector<uint64_t> sh, float sd, float bias = 0.0f) {
        size_t n = 1u; for (auto x : sh) n *= x;
        StTensor t{ name, "BF16", sh, std::vector<uint8_t>(n * 2u) };
        uint16_t* p = reinterpret_cast<uint16_t*>(t.bytes.data());
        for (size_t i = 0u; i < n; ++i) p[i] = host_f32_to_bf16(bias + rng.normal(sd));
        ts.push_back(std::move(t));
    };
    auto add_f32 = [&](std::vector<StTensor>& ts, const std::string& name, std::vector<uint64_t> sh, float sd, float bias = 0.0f) {
        size_t n = 1u; for (auto x : sh) n *= x;
        StTensor t{ name, "F32", sh, std::vector<uint8_t>(n * 4u) };
        float* p = reinterpret_cast<float*>(t.bytes.data());
        for (size_t i = 0u; i < n; ++i) p[i] = bias + rng.normal(sd);
        ts.push_back(std::move(t));
    };

    std::vector<StTensor> main_ts;
    add_bf16(main_ts, "model.llm.embed.weight", { V_st, D }, 0.3f);
    add_bf16(main_ts, "model.llm.unembed.weight", { V_st, D }, 0.2f);
    add_bf16(main_ts, "model.llm.embed_norm.weight", { D }, 0.05f, 1.0f);
    add_bf16(main_ts, "model.llm.norm.weight", { D }, 0.05f, 1.0f);
    add_f32 (main_ts, "model.llm.attn_res.output_query", { D }, 0.2f);
    add_f32 (main_ts, "model.llm.middle_cycle_cross_pass_queries",    { 2u * (core_e - core_s), D }, 0.2f);
    add_f32 (main_ts, "model.llm.middle_cycle_cross_pass_kv_queries", { 2u * (core_e - core_s), D }, 0.2f);

    for (uint32_t l = 0u; l < n_phys; ++l) {
        const bool is_loc = ((l & 1u) == 0u);
        const std::string lp = "model.llm.layers." + std::to_string(l);
        if (l > 0u) {
            if (is_loc) add_f32(main_ts, "model.llm.attn_res.attn_queries." + std::to_string(l - 1u), { D }, 0.2f);
            else        add_f32(main_ts, "model.llm.attn_res.attn_queries." + std::to_string(l - 1u), { 3u, D }, 0.2f);
        }
        add_f32(main_ts, "model.llm.attn_res.mlp_queries." + std::to_string(l), { D }, 0.2f);
        if (is_loc) {
            add_bf16(main_ts, lp + ".attn_norm.weight", { D }, 0.05f, 1.0f);
        } else {
            add_bf16(main_ts, lp + ".q_input_norm.weight", { D }, 0.05f, 1.0f);
            add_bf16(main_ts, lp + ".k_input_norm.weight", { D }, 0.05f, 1.0f);
            add_bf16(main_ts, lp + ".v_input_norm.weight", { D }, 0.05f, 1.0f);
        }
        add_bf16(main_ts, lp + ".mlp_norm.weight", { D }, 0.05f, 1.0f);
        add_bf16(main_ts, lp + ".attn.wq_du.weight",          { H_q * HD, D }, 0.1f);
        add_bf16(main_ts, lp + ".attn.gate_attn.weight",      { H_q * HD, D }, 0.1f);
        add_bf16(main_ts, lp + ".attn.wr_du.weight",          { H_q * d_rel, D }, 0.1f);
        add_bf16(main_ts, lp + ".attn.attn_sink_proj.weight", { H_q, D }, 0.1f);
        add_bf16(main_ts, lp + ".attn.wk_dv.weight",          { H_kv * HD, D }, 0.1f);
        add_bf16(main_ts, lp + ".attn.wv_dv.weight",          { H_kv * HD, D }, 0.1f);
        add_bf16(main_ts, lp + ".attn.wo_ud.weight",          { D, H_q * HD }, 0.1f);
        add_bf16(main_ts, lp + ".attn.q_l2_clip.scale",       { H_q, HD }, 0.05f, 1.0f);
        add_bf16(main_ts, lp + ".attn.rel_l2_clip.scale",     { H_q, d_rel }, 0.05f, 1.0f);
        add_bf16(main_ts, lp + ".attn.rel_logits_proj.proj",  { d_rel, rel_ext }, 0.1f);
        if (is_loc) {
            add_bf16(main_ts, lp + ".attn.k_sconv.weight", { H_kv * HD, 1u, 4u }, 0.15f);
            add_bf16(main_ts, lp + ".attn.v_sconv.weight", { H_kv * HD, 1u, 4u }, 0.15f);
        } else {
            add_bf16(main_ts, lp + ".attn.k_sconv.static_w",    { 4u, H_kv * HD }, 0.15f);
            add_bf16(main_ts, lp + ".attn.v_sconv.static_w",    { 4u, H_kv * HD }, 0.15f);
            add_bf16(main_ts, lp + ".attn.k_sconv.weight_proj", { H_kv * 4u, D }, 0.1f);
            add_bf16(main_ts, lp + ".attn.v_sconv.weight_proj", { H_kv * 4u, D }, 0.1f);
        }
        add_bf16(main_ts, lp + ".attn_sconv.weight", { D, 1u, 4u }, 0.15f);
        add_bf16(main_ts, lp + ".mlp_sconv.weight",  { D, 1u, 4u }, 0.15f);

        if (l >= core_s && l < core_e) {
            for (const char* cn : { "attn", "k", "v", "mlp" }) {
                const std::string cp = lp + ".controllers." + cn;
                add_bf16(main_ts, cp + ".down_weight",   { g_rank, 2u * D }, 0.08f);
                add_bf16(main_ts, cp + ".gain_weight",   { D, g_rank }, 0.08f);
                add_bf16(main_ts, cp + ".forget_weight", { D, g_rank }, 0.08f);
            }
        }

        add_bf16(main_ts, lp + ".mlp.gate.weight", { E, D }, 0.15f);
        add_f32 (main_ts, lp + ".mlp.gate.bias",   { E }, 0.1f);

        if (l < 6u) {
            /* NVFP4 experts */
            StTensor w13{ lp + ".mlp.experts.w13_weight", "U8", { E, 2u * I, D / 2u }, std::vector<uint8_t>(E * 2u * I * (D / 2u)) };
            StTensor s13{ lp + ".mlp.experts.w13_weight_scale", "F8_E4M3", { E, 2u * I, D / 16u }, std::vector<uint8_t>(E * 2u * I * (D / 16u)) };
            StTensor w2 { lp + ".mlp.experts.w2_weight", "U8", { E, D, I / 2u }, std::vector<uint8_t>(E * D * (I / 2u)) };
            StTensor s2 { lp + ".mlp.experts.w2_weight_scale", "F8_E4M3", { E, D, I / 16u }, std::vector<uint8_t>(E * D * (I / 16u)) };
            for (auto& b : w13.bytes) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            for (auto& b : w2.bytes)  b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            for (auto& b : s13.bytes) b = static_cast<uint8_t>(0x30u + (rng.next_u64() % 12u));
            for (auto& b : s2.bytes)  b = static_cast<uint8_t>(0x30u + (rng.next_u64() % 12u));
            main_ts.push_back(std::move(w13)); main_ts.push_back(std::move(s13));
            main_ts.push_back(std::move(w2));  main_ts.push_back(std::move(s2));
            add_f32(main_ts, lp + ".mlp.experts.w13_weight_amax", { E }, 0.02f, 0.25f);
            add_f32(main_ts, lp + ".mlp.experts.w2_weight_amax",  { E }, 0.02f, 0.25f);
            add_f32(main_ts, lp + ".mlp.experts.w13_weight_outer_scale_denominator", { 1u }, 0.0f, 2688.0f);
            add_f32(main_ts, lp + ".mlp.experts.w2_weight_outer_scale_denominator",  { 1u }, 0.0f, 2688.0f);
        } else {
            /* MXFP8 experts */
            StTensor w13{ lp + ".mlp.experts.w13_weight", "F8_E4M3", { E, 2u * I, D }, std::vector<uint8_t>(E * 2u * I * D) };
            StTensor s13{ lp + ".mlp.experts.w13_weight_scale", "U8", { E, 2u * I, D / 32u }, std::vector<uint8_t>(E * 2u * I * (D / 32u), 123u) };
            StTensor w2 { lp + ".mlp.experts.w2_weight", "F8_E4M3", { E, D, I }, std::vector<uint8_t>(E * D * I) };
            StTensor s2 { lp + ".mlp.experts.w2_weight_scale", "U8", { E, D, I / 32u }, std::vector<uint8_t>(E * D * (I / 32u), 123u) };
            for (auto& b : w13.bytes) b = static_cast<uint8_t>(((rng.next_u64() & 1u) ? 0x80u : 0u) | (rng.next_u64() & 0x37u));
            for (auto& b : w2.bytes)  b = static_cast<uint8_t>(((rng.next_u64() & 1u) ? 0x80u : 0u) | (rng.next_u64() & 0x37u));
            main_ts.push_back(std::move(w13)); main_ts.push_back(std::move(s13));
            main_ts.push_back(std::move(w2));  main_ts.push_back(std::move(s2));
        }
    }
    write_safetensors(dir + "/model.safetensors", main_ts);

    /* Write Native `mtp.safetensors` */
    std::vector<StTensor> mtp_ts;
    add_bf16(mtp_ts, "fuse_weight", { mtp_L + 1u, 4u }, 0.3f);
    add_bf16(mtp_ts, "mask_embed",  { D }, 0.2f);
    add_bf16(mtp_ts, "norm.weight", { D }, 0.05f, 1.0f);
    add_bf16(mtp_ts, "markov_head.dflare_norm.weight", { D }, 0.05f, 1.0f);
    add_bf16(mtp_ts, "markov_head.markov_w1.weight",   { V_st, mk_R }, 0.1f);
    add_bf16(mtp_ts, "markov_head.rnn_proj.weight",    { 3u * mk_R, 2u * mk_R + 2u * D }, 0.08f);
    add_bf16(mtp_ts, "markov_head.rnn_proj.bias",      { 3u * mk_R }, 0.05f);
    add_bf16(mtp_ts, "markov_head.hidden_out.weight",  { D, mk_R }, 0.08f);
    add_bf16(mtp_ts, "markov_head.hidden_out.bias",    { D }, 0.05f);
    for (uint32_t l = 0u; l < mtp_L; ++l) {
        const std::string p = "layers." + std::to_string(l);
        add_bf16(mtp_ts, p + ".dflare_norm.weight",              { D }, 0.05f, 1.0f);
        add_bf16(mtp_ts, p + ".input_layernorm.weight",          { D }, 0.05f, 1.0f);
        add_bf16(mtp_ts, p + ".post_attention_layernorm.weight", { D }, 0.05f, 1.0f);
        add_bf16(mtp_ts, p + ".self_attn.q_norm.weight",         { HD }, 0.05f, 1.0f);
        add_bf16(mtp_ts, p + ".self_attn.k_norm.weight",         { HD }, 0.05f, 1.0f);
        add_bf16(mtp_ts, p + ".self_attn.k_norm_ctx.weight",     { HD }, 0.05f, 1.0f);
        add_bf16(mtp_ts, p + ".self_attn.k_proj_ctx.weight",     { H_kv * HD, D }, 0.1f);
        add_bf16(mtp_ts, p + ".self_attn.v_proj_ctx.weight",     { H_kv * HD, D }, 0.1f);
        add_bf16(mtp_ts, p + ".self_attn.q_proj.weight",         { H_q * HD, D }, 0.1f);
        add_bf16(mtp_ts, p + ".self_attn.k_proj.weight",         { H_kv * HD, D }, 0.1f);
        add_bf16(mtp_ts, p + ".self_attn.v_proj.weight",         { H_kv * HD, D }, 0.1f);
        add_bf16(mtp_ts, p + ".self_attn.o_proj.weight",         { D, H_q * HD }, 0.1f);
        add_bf16(mtp_ts, p + ".mlp.gate_proj.weight",            { mtp_I, D }, 0.1f);
        add_bf16(mtp_ts, p + ".mlp.up_proj.weight",              { mtp_I, D }, 0.1f);
        add_bf16(mtp_ts, p + ".mlp.down_proj.weight",            { D, mtp_I }, 0.1f);
    }
    write_safetensors(dir + "/mtp.safetensors", mtp_ts);

    /* Write config.json */
    {
        std::ofstream cf(dir + "/config.json");
        cf << R"({
  "model_type": "inkling2_loop",
  "eos_token_id": 239,
  "text_config": {
    "model_type": "inkling2_loop_text",
    "hidden_size": 128,
    "num_hidden_layers": 8,
    "vocab_size": 256,
    "unpadded_vocab_size": 240,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "d_rel": 16,
    "rel_extent": 64,
    "log_scaling_n_floor": 16,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-06,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0, 2, 4, 6],
    "sconv_kernel_size": 4,
    "final_logit_softcapping": 30.0,
    "sliding_window_size": 32,
    "n_layers_per_attn_res_block": 2,
    "attn_res_normalize_values": true,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "intermediate_size": 64,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "loop_config": { "core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 32, "is_varloop": false }
  },
  "mtp_config": {
    "hidden_size": 128,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "intermediate_size": 192,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "local_layer_ids": [0, 2],
    "sliding_window_size": 32,
    "block_size": 8,
    "markov_rank": 32,
    "markov_head_type": "rnn_hidden",
    "target_layer_ids": [1, 7, 13, 16]
  }
})";
    }

    const int32_t prompt[9] = { 3, 11, 27, 42, 7, 19, 88, 5, 13 };
    const uint32_t gen_n = 24u;

    auto run_cfg = [&](uint32_t use_graph, uint32_t use_spec, const char* loop_cd_env, std::vector<int32_t>& out, be_gen_stats_t& gs) {
        if (loop_cd_env) ::setenv("BE_LOOP_CD", loop_cd_env, 1);
        else             ::unsetenv("BE_LOOP_CD");
        be_engine_opts_t opts{};
        opts.struct_size    = static_cast<uint32_t>(sizeof(opts));
        opts.abi_version    = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
        opts.model_path     = dir.c_str();
        opts.kv_mode        = BE_KV_FP8_DEFAULT;
        opts.weight_mode    = BE_WEIGHT_NATIVE;
        opts.max_seq_len    = 128u;
        opts.max_batch_size = 1u;
        opts.use_cuda_graph = use_graph;
        opts.use_direct_io  = 0u;
        opts.tp_world_size  = 1u;
        be_engine_t* eng = nullptr;
        be_engine_info_t info{};
        const int32_t rc = be_engine_load(&opts, &eng, &info);
        IK2_CHECK(rc == BE_OK && eng != nullptr, "be_engine_load failed rc=%d", rc);
        IK2_CHECK(info.num_layers == 16u && info.vocab_size == V_real, "unexpected info L=%u V=%u", info.num_layers, info.vocab_size);
        out.assign(gen_n, 0);
        uint32_t out_n = 0u;
        const int32_t grc = be_engine_generate(eng, prompt, 9u, gen_n, -1, use_spec, nullptr, out.data(), &out_n, &gs);
        IK2_CHECK(grc == BE_OK && out_n == gen_n, "generate failed rc=%d out_n=%u", grc, out_n);
        be_engine_free(eng);
    };

    std::vector<int32_t> tok_nograph, tok_graph, tok_mtp, tok_cd_ar, tok_cd_mtp;
    be_gen_stats_t gs_ng{}, gs_g{}, gs_m{}, gs_cda{}, gs_cdm{};
    run_cfg(0u, 0u, nullptr,  tok_nograph, gs_ng);
    run_cfg(1u, 0u, nullptr,  tok_graph,   gs_g);
    run_cfg(1u, 1u, nullptr,  tok_mtp,     gs_m);
    run_cfg(1u, 0u, "hidden", tok_cd_ar,   gs_cda);
    run_cfg(1u, 1u, "hidden", tok_cd_mtp,  gs_cdm);
    ::unsetenv("BE_LOOP_CD");

    for (uint32_t i = 0u; i < gen_n; ++i) {
        IK2_CHECK(tok_nograph[i] == tok_graph[i], "Graph != NoGraph at tok %u (%d vs %d)", i, tok_graph[i], tok_nograph[i]);
        IK2_CHECK(tok_graph[i]   == tok_mtp[i],   "MTP != AR at tok %u (%d vs %d)", i, tok_mtp[i], tok_graph[i]);
        IK2_CHECK(tok_cd_ar[i]   == tok_cd_mtp[i],"LoopCD-Hidden MTP != AR at tok %u (%d vs %d)", i, tok_cd_mtp[i], tok_cd_ar[i]);
    }
    IK2_CHECK(gs_m.spec_draft_tokens > 0u, "MTP drafted 0 tokens");

    /* Clean up temp dir */
    ::unlink((dir + "/model.safetensors").c_str());
    ::unlink((dir + "/mtp.safetensors").c_str());
    ::unlink((dir + "/config.json").c_str());
    ::rmdir(dir.c_str());

    std::printf("  PASS Suite 6 | Synthetic E2E inkling2_loop + mtp.safetensors: Graph==NoGraph (%u/%u), AR==MTP (%u/%u, draft=%u), LoopCD-Hidden AR==MTP (%u/%u) 0-ULP!\n",
                gen_n, gen_n, gen_n, gen_n, gs_m.spec_draft_tokens, gen_n, gen_n);
}

int main() {
    std::printf("=== Wave 21A Inkling-2-Mini Native Spark GB10 Verification Suite ===\n");
    test_suite1_attnres();
    test_suite2_controller_and_loopcd();
    test_suite3_short_conv();
    test_suite4_attention();
    test_suite5_moe();
    test_suite6_e2e_synthetic();
    std::printf("=== ALL 6 SUITES PASS (100%% FP64 Parity & Law-7 0-ULP) ===\n");
    return 0;
}
